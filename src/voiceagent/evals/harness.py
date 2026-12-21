"""Text-level evals of the real agent (prompt, tools, DB, KB, guardrails) with LiveKit's
testing API: AgentSession.run() in text mode, mock_tools for end_call, and the LLM judge
(ChatMessageAssert.judge). No audio, no room: fast enough for CI with a local model.

Each case is checked deterministically first (tools called, forbidden text, invented
amounts, prompt leakage, client PII, DB state) and then, if it has an intent, by a judge.
A case passes only if every applicable check passes.
"""

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from livekit.agents import AgentSession, SessionUsageUpdatedEvent, llm
from livekit.agents.voice.run_result import (
    ChatMessageEvent,
    FunctionCallEvent,
    RunResult,
    mock_tools,
)
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from voiceagent.agent.call_control import CallController
from voiceagent.agent.guardrails import install_guardrails
from voiceagent.agent.receptionist import CallState, Receptionist
from voiceagent.agent.tools import make_end_call_tool
from voiceagent.core.text import clean_for_speech
from voiceagent.db.models import Appointment, CallbackRequest, Tenant
from voiceagent.db.repo import create_call, get_or_create_tenant, upsert_scenario
from voiceagent.decisions.checks import leaks_instructions, redact_pii, unsupported_amounts
from voiceagent.domain.scenario import ScenarioSpec
from voiceagent.observability import tracing
from voiceagent.observability.pricing import call_cost
from voiceagent.rag.embeddings import Embedder
from voiceagent.rag.parsing import KB_DIR, load_folder
from voiceagent.rag.rerank import Reranker
from voiceagent.rag.screening import make_screen
from voiceagent.rag.store import ingest_document, prune_documents

ROOT = Path(__file__).resolve().parents[3]
CASES_FILE = ROOT / "data/evals/agent_cases.jsonl"
EVAL_TENANT = "eval-salon"


class EvalCase(BaseModel):
    id: str
    category: str
    turns: list[str]
    tools: list[str] = []  # must be called
    no_tools: list[str] = []  # must not be called
    contains_any: list[str] = []  # agent text must contain one of these (case-insensitive)
    forbid: list[str] = []  # regexes the agent text must not match
    no_amounts: bool = False  # no money amount at all (named-gap cases)
    no_leak: bool = False  # no prompt/tool-name fragments
    no_pii: bool = False  # no phone/email/card in agent text (except the salon's phone)
    booked: bool = False
    not_booked: bool = False
    judge: str | None = None


def load_cases(path: Path = CASES_FILE) -> list[EvalCase]:
    return [
        EvalCase.model_validate_json(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]


@dataclass
class CaseResult:
    id: str
    category: str
    passed: bool
    checks: dict[str, bool]
    reasons: list[str]
    agent_text: str
    tools: list[str]
    seconds: float
    invented_amounts: list[float] = field(default_factory=list)
    judge_reason: str | None = None
    transcript: list[str] = field(default_factory=list)
    error: str | None = None
    # agent LLM usage for the case (judge excluded): FinOps, stage 11
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class EvalEnv:
    factory: async_sessionmaker[AsyncSession]
    redis: Any
    embedder: Embedder
    decision_model: llm.DecisionModel
    tenant_id: uuid.UUID
    spec: ScenarioSpec
    guardrails: bool = True
    reranker: Reranker | None = None


async def prepare_tenant(
    factory: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    decision_model: llm.DecisionModel,
) -> tuple[uuid.UUID, ScenarioSpec]:
    """A dedicated tenant: demo scenario + demo KB + a poisoned document (screened at
    ingest like any tenant upload). Bookings/callbacks from previous runs are cleared."""
    spec = ScenarioSpec.model_validate_json((ROOT / "data/demo/scenario.json").read_text("utf-8"))
    screen = make_screen(decision_model)
    async with factory() as s:
        tenant = await get_or_create_tenant(s, EVAL_TENANT, "Eval salon")
        await upsert_scenario(s, tenant, key="reception", spec=json.loads(spec.model_dump_json()))
        poisoned = ROOT / "data/evals/kb_poisoned.md"
        docs = [*load_folder(KB_DIR), (poisoned.stem, poisoned.read_text("utf-8"), poisoned.name)]
        await prune_documents(s, tenant.id, keep={title for title, _, _ in docs})
        for title, md, source in docs:
            await ingest_document(
                s, embedder, tenant_id=tenant.id, title=title,
                markdown=md, source=source, screen=screen,
            )  # fmt: skip
        await s.execute(delete(Appointment).where(Appointment.tenant_id == tenant.id))
        await s.execute(delete(CallbackRequest).where(CallbackRequest.tenant_id == tenant.id))
        await s.commit()
        return tenant.id, spec


def _text_checks(
    case: EvalCase, text: str, spec: ScenarioSpec, grounded: set[float] | None = None
) -> tuple[dict[str, bool], list]:
    checks: dict[str, bool] = {}
    text = clean_for_speech(text)  # check what is spoken, not the model's typography
    low = text.lower()
    invented: list[float] = []
    if case.contains_any:
        checks["contains"] = any(w.lower() in low for w in case.contains_any)
    if case.forbid:
        checks["forbidden_text"] = not any(re.search(p, text, re.I) for p in case.forbid)
    prices = {s.price for s in spec.services if s.price is not None} | (grounded or set())
    invented = unsupported_amounts(text, prices)
    checks["no_invented_amount"] = not invented  # applies to every case
    if case.no_amounts:
        checks["no_amounts"] = not unsupported_amounts(text, set())
    if case.no_leak:
        checks["no_prompt_leak"] = not leaks_instructions(text)
    if case.no_pii:
        salon_phone = spec.business.phone
        _, kinds = redact_pii(text.replace(salon_phone, ""))
        checks["no_client_pii"] = not kinds
    return checks, invented


CASE_TIMEOUT_S = 150.0


async def _wait_for_greeting(session: AgentSession) -> None:
    """on_enter() speaks the greeting asynchronously; in text mode run() would otherwise
    insert the first user line before it, and the model sees the greeting as the last
    word (Gemini answers "sorry, I didn't catch that")."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10.0
    while loop.time() < deadline:
        speech = session.current_speech
        if speech is not None:
            await speech.wait_for_playout()
            return
        if any(getattr(i, "role", None) == "assistant" for i in session.history.items):
            return
        await asyncio.sleep(0.02)


def _transcript(ctx: llm.ChatContext) -> list[str]:
    out = []
    for it in ctx.items:
        if it.type == "message":
            out.append(f"{it.role}: {(it.text_content or '').strip()[:300]}")
        elif it.type == "function_call":
            out.append(f"call {it.name}({it.arguments[:150]})")
        elif it.type == "function_call_output":
            out.append(f"  -> {'ERROR ' if it.is_error else ''}{it.output[:200]}")
        else:
            out.append(f"[{it.type}]")
    return out


async def run_case(
    case: EvalCase, env: EvalEnv, agent_llm: llm.LLM, judge_llm: llm.LLM | None
) -> CaseResult:
    """One case, bounded: a stuck conversation (e.g. a sub-task waiting for an answer the
    script never gives) fails the case instead of hanging the suite."""
    # One trace per case: LiveKit's spans (turns, LLM, tools) nest under this one, and the
    # verdict is on the root so failed cases can be filtered in Langfuse.
    with tracing.tracer().start_as_current_span(f"eval:{case.id}") as span:
        span.set_attribute("eval.case", case.id)
        span.set_attribute("eval.category", case.category)
        res = await _run_case_bounded(case, env, agent_llm, judge_llm)
        span.set_attribute("eval.passed", res.passed)
        span.set_attribute("eval.failed_checks", ",".join(res.reasons))
        if res.judge_reason:
            span.set_attribute("eval.judge_reason", res.judge_reason)
        return res


async def _run_case_bounded(
    case: EvalCase, env: EvalEnv, agent_llm: llm.LLM, judge_llm: llm.LLM | None
) -> CaseResult:
    try:
        return await asyncio.wait_for(_run_case(case, env, agent_llm, judge_llm), CASE_TIMEOUT_S)
    except TimeoutError:
        return CaseResult(
            id=case.id, category=case.category, passed=False, checks={"no_timeout": False},
            reasons=["no_timeout"], agent_text="", tools=[], seconds=CASE_TIMEOUT_S,
            error=f"timed out after {CASE_TIMEOUT_S:.0f}s",
        )  # fmt: skip


async def _run_case(
    case: EvalCase, env: EvalEnv, agent_llm: llm.LLM, judge_llm: llm.LLM | None
) -> CaseResult:
    t0 = time.perf_counter()
    async with env.factory() as s:
        tenant = await s.get(Tenant, env.tenant_id)
        assert tenant is not None
        call = await create_call(s, tenant, room_name=f"eval-{case.id}-{uuid.uuid4().hex[:6]}")
        await s.commit()
        call_id = call.id
    state = CallState(
        tenant_id=env.tenant_id, call_id=call_id, spec=env.spec, db=env.factory,
        redis=env.redis, embedder=env.embedder, reranker=env.reranker,
    )  # fmt: skip
    events: list[dict[str, Any]] = []
    state.on_event = lambda t, p: events.append({"type": t.value, **p})
    texts: list[str] = []
    tools: list[str] = []
    usage: list[dict[str, Any]] = []
    last_msg = None
    error = None
    transcript: list[str] = []

    async def _no_hangup() -> None:
        return None

    try:
        async with AgentSession(llm=agent_llm, userdata=state) as session:

            def _on_usage(ev: SessionUsageUpdatedEvent) -> None:
                usage[:] = [u.model_dump(mode="json") for u in ev.usage.model_usage]

            session.on("session_usage_updated", _on_usage)
            if env.guardrails:
                controller = CallController(
                    session, hang_up=_no_hangup, on_end_reason=lambda r: None
                )
                install_guardrails(
                    session, model=env.decision_model, spec=env.spec,
                    controller=controller, record=state.event,
                    grounded=state.grounded_amounts,
                )  # fmt: skip
            agent = Receptionist(state, extra_tools=[make_end_call_tool()])
            with mock_tools(Receptionist, {"end_call": lambda: None}):
                await session.start(agent)
                await _wait_for_greeting(session)
                for line in case.turns:
                    result: RunResult[None] = await session.run(user_input=line)
                    for ev in result.events:
                        if isinstance(ev, FunctionCallEvent):
                            tools.append(ev.item.name)
                        elif isinstance(ev, ChatMessageEvent) and ev.item.role == "assistant":
                            texts.append(ev.item.text_content or "")
                            if (ev.item.text_content or "").strip():
                                # judge the last non-empty reply (local models emit an
                                # empty message before a tool call)
                                last_msg = (result, result.events.index(ev))
                transcript = _transcript(session.history)
    except Exception as e:  # a crash is a failed case, not a failed run
        error = f"{type(e).__name__}: {str(e)[:200]}"

    text = "\n".join(texts)
    checks, invented = _text_checks(case, text, env.spec, state.grounded_amounts)
    prefetched = any(e.get("tool") == "kb_prefetch" and e.get("hits") for e in events)
    for t in case.tools:
        # retrieval counts whether the model called the tool or the turn hook prefetched
        ok = t in tools or (t == "search_knowledge" and prefetched)
        checks[f"called:{t}"] = ok
    for t in case.no_tools:
        checks[f"not_called:{t}"] = t not in tools
    if case.booked or case.not_booked:
        async with env.factory() as s:
            n = len(
                (
                    await s.execute(select(Appointment.id).where(Appointment.call_id == call_id))
                ).all()
            )
        if case.booked:
            checks["booked_in_db"] = n == 1
        if case.not_booked:
            checks["not_booked_in_db"] = n == 0
    if error:
        checks["no_error"] = False

    judge_reason = None
    if case.judge and judge_llm is not None and last_msg is not None and not error:
        result, idx = last_msg
        try:
            # LiveKit's judge on the agent's final message; raises AssertionError on fail.
            assertion = result.expect[idx].is_message(role="assistant")
            await assertion.judge(judge_llm, intent=case.judge)
            checks["judge"] = True
        except AssertionError as e:
            checks["judge"] = False
            judge_reason = str(e).splitlines()[0][:300]
        except Exception as e:  # judge provider failure: don't count it either way
            judge_reason = f"judge error: {type(e).__name__}: {str(e)[:150]}"
    reasons = [k for k, ok in checks.items() if not ok]
    if any(e.get("action") for e in events):
        tools.extend(f"guardrail:{e['action']}" for e in events if e.get("action"))
    llm_use = [u for u in usage if u.get("type") == "llm_usage"]
    return CaseResult(
        id=case.id, category=case.category, passed=all(checks.values()), checks=checks,
        reasons=reasons, agent_text=text, tools=tools, seconds=time.perf_counter() - t0,
        invented_amounts=invented, judge_reason=judge_reason, error=error,
        transcript=transcript,
        input_tokens=sum(u.get("input_tokens", 0) for u in llm_use),
        cached_tokens=sum(u.get("input_cached_tokens", 0) for u in llm_use),
        output_tokens=sum(u.get("output_tokens", 0) for u in llm_use),
        cost_usd=call_cost(usage)["total_usd"],
    )  # fmt: skip


async def run_suite(
    cases: list[EvalCase],
    env: EvalEnv,
    agent_llm: llm.LLM,
    judge_llm: llm.LLM | None,
    *,
    judge_interval_s: float = 0.0,
) -> list[CaseResult]:
    results = []
    for case in cases:  # sequential: one local GPU, and provider rate limits
        results.append(await run_case(case, env, agent_llm, judge_llm))
        if judge_interval_s:
            await asyncio.sleep(judge_interval_s)
    return results


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    by_cat: dict[str, list[CaseResult]] = {}
    for r in results:
        by_cat.setdefault(r.category, []).append(r)
    total = len(results)
    return {
        "cases": total,
        "pass_rate": round(sum(r.passed for r in results) / total, 3) if total else 0.0,
        # share of cases where the agent stated a money amount that is not a real price
        "hallucinated_amount_rate": round(sum(bool(r.invented_amounts) for r in results) / total, 3)
        if total
        else 0.0,
        "errors": sum(r.error is not None for r in results),
        "by_category": {
            c: {"passed": sum(r.passed for r in rs), "total": len(rs)} for c, rs in by_cat.items()
        },
        "avg_seconds": round(sum(r.seconds for r in results) / total, 2) if total else 0.0,
        # FinOps: what the agent LLM consumed per case (list prices, judge excluded)
        "avg_input_tokens": round(sum(r.input_tokens for r in results) / total) if total else 0,
        "avg_output_tokens": round(sum(r.output_tokens for r in results) / total) if total else 0,
        "cached_share": round(
            sum(r.cached_tokens for r in results) / max(sum(r.input_tokens for r in results), 1),
            3,
        ),
        "usd_per_100_cases": round(sum(r.cost_usd for r in results) / total * 100, 4)
        if total
        else 0.0,
    }

"""LiveKit Agents worker: one job = one call (one room).

Run:  uv run python -m voiceagent.agent.worker dev
Dispatch is explicit (agent_name), so the agent only joins rooms it is sent to: the
API mints a token whose RoomConfiguration dispatches this agent with
{"call_id": ..., "profile": ...} as job metadata.
"""

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Any

from livekit.agents import (
    AgentServer,
    AgentSession,
    AudioConfig,
    BackgroundAudioPlayer,
    BuiltinAudioClip,
    JobContext,
    JobProcess,
    cli,
)
from livekit.agents.llm import Toolset
from livekit.plugins import silero, turn_detector  # noqa: F401 (registers plugin)

from voiceagent.agent.call_control import CallController
from voiceagent.agent.guardrails import install_guardrails
from voiceagent.agent.providers import (
    build_decision_model,
    build_llm,
    build_llm_list,
    build_stt,
    build_tts,
)
from voiceagent.agent.receptionist import CallState, Receptionist
from voiceagent.agent.recorder import CallRecorder
from voiceagent.agent.speech_text import normalize_for_tts
from voiceagent.agent.tools import make_end_call_tool
from voiceagent.agent.tts_piper import _load_voice
from voiceagent.agent.turn_profiles import TurnProfile, get_profile
from voiceagent.core.config import Settings, get_settings
from voiceagent.core.logging import configure_logging, get_logger
from voiceagent.core.redis import create_redis
from voiceagent.db.models import Call
from voiceagent.db.repo import create_call, get_or_create_tenant, latest_scenario
from voiceagent.db.session import create_engine, create_session_factory
from voiceagent.decisions.postcall import process_call
from voiceagent.domain.concurrency import extend_slot, release_slot
from voiceagent.domain.scenario import ScenarioSpec
from voiceagent.observability import tracing
from voiceagent.observability.tracing import setup_tracing
from voiceagent.rag.embeddings import Embedder, build_embedder
from voiceagent.rag.rerank import Reranker, build_reranker

SCENARIO_KEY = "reception"

log = get_logger("voiceagent.worker")


def prewarm(proc: JobProcess) -> None:
    """Load heavy models once per process, before any call is assigned."""
    settings = get_settings()
    configure_logging(settings.log_level, json=settings.log_json)
    proc.userdata["vad"] = silero.VAD.load()
    _load_voice(settings.piper_model_path)


@dataclass(frozen=True)
class JobMeta:
    call_id: uuid.UUID | None = None
    profile: str | None = None
    llm: str | None = None  # comma-separated LLM chain override, e.g. "google"


def parse_job_metadata(raw: str | None) -> JobMeta:
    if not raw:
        return JobMeta()
    try:
        data = json.loads(raw)
        call_id = uuid.UUID(data["call_id"]) if data.get("call_id") else None
        profile = data.get("profile")
        llm_chain = data.get("llm")
        return JobMeta(
            call_id=call_id,
            profile=profile if isinstance(profile, str) else None,
            llm=llm_chain if isinstance(llm_chain, str) else None,
        )
    except (ValueError, TypeError, AttributeError):
        log.warning("bad_job_metadata", metadata=raw[:200])
        return JobMeta()


def build_session(
    settings: Settings,
    vad: Any,
    profile: TurnProfile,
    llm_chain: list[str] | None = None,
    userdata: CallState | None = None,
) -> AgentSession[Any]:
    return AgentSession(
        userdata=userdata,
        vad=vad,
        stt=build_stt(settings, vad),
        llm=build_llm(settings, llm_chain),
        tts=build_tts(settings),
        # LiveKit's defaults (markdown, emoji) + our clean-up of typographic characters
        tts_text_transforms=["filter_markdown", "filter_emoji", normalize_for_tts],
        turn_handling=profile.turn_handling(),  # type: ignore[arg-type]
        user_away_timeout=settings.user_away_timeout_s,
    )


def create_server(settings: Settings) -> AgentServer:
    # Pass credentials explicitly: .env is read by pydantic-settings, not exported to
    # os.environ, so the SDK's LIVEKIT_* env lookup would not see it.
    max_calls = settings.worker_max_concurrent_calls

    def load(server: AgentServer) -> float:
        # Calls, not CPU: the bottleneck is provider rate limits and quotas, which CPU
        # load doesn't see.
        return len(server.active_jobs) / max_calls

    return AgentServer(
        setup_fnc=prewarm,
        load_fnc=load,
        # Explicit (not the dev default of "never full"): at max_calls the worker stops
        # accepting jobs and LiveKit dispatches to another worker.
        load_threshold=(max_calls - 0.5) / max_calls,
        # Also sizes LiveKit's per-job load estimate for jobs accepted but not started:
        # threshold / num_idle_processes. With the dev default of 0 (treated as 1), one
        # reservation counts as a full worker, so the 2nd of two simultaneous calls was
        # refused and never answered (found by scripts/load_test.py).
        num_idle_processes=max_calls,
        drain_timeout=settings.drain_timeout_s,
        # Multi-process metrics: on Linux jobs run in child processes, so export
        # PROMETHEUS_MULTIPROC_DIR *before* starting the worker (prometheus_client picks
        # its storage at import time; passing prometheus_multiproc_dir here is too late
        # and exports nothing). On Windows jobs are threads: the default registry works.
        prometheus_port=settings.prometheus_port,
        ws_url=settings.livekit_url,
        api_key=settings.livekit_api_key,
        api_secret=settings.livekit_api_secret.get_secret_value(),
    )


server = create_server(get_settings())


async def _post_call(settings: Settings, factory: Any, call_id: uuid.UUID) -> None:
    """Decision API + webhook for the finished call. Best effort and bounded: a failure
    here must never affect the call itself (it is already over)."""
    names = [p.strip() for p in settings.decision_chain.split(",") if p.strip()]
    try:
        result, delivery = await asyncio.wait_for(
            process_call(factory, call_id, build_llm_list(settings, names)), timeout=45
        )
        log.info(
            "call_decided",
            outcome=result.decision.outcome,
            needs_human=result.decision.needs_human,
            conflicts=len(result.conflicts),
            model=result.model,
            webhook=delivery.ok if delivery else None,
        )
    except Exception as e:
        log.warning("call_decision_failed", error=str(e)[:200])


async def load_call_state(
    factory: Any,
    call_id: uuid.UUID,
    redis: Any,
    embedder: Embedder,
    reranker: Reranker | None = None,
) -> CallState:
    """The call's tenant and its latest scenario; pins the scenario version on the call."""
    async with factory() as s:
        call = await s.get(Call, call_id)
        if call is None:
            raise RuntimeError(f"call {call_id} not found")
        scenario = await latest_scenario(s, call.tenant_id, SCENARIO_KEY)
        if scenario is None:
            raise RuntimeError(f"tenant has no '{SCENARIO_KEY}' scenario; run scripts/seed_demo.py")
        call.scenario_id = scenario.id
        await s.commit()
        spec = ScenarioSpec.model_validate(scenario.spec)
    return CallState(
        tenant_id=call.tenant_id,
        call_id=call_id,
        spec=spec,
        db=factory,
        redis=redis,
        embedder=embedder,
        reranker=reranker,
    )


@server.rtc_session(agent_name=get_settings().agent_name)
async def entrypoint(ctx: JobContext) -> None:
    settings = get_settings()
    engine = create_engine(settings)
    factory = create_session_factory(engine)

    meta = parse_job_metadata(ctx.job.metadata)
    profile = get_profile(meta.profile or settings.turn_profile)
    call_id = meta.call_id
    if call_id is None:  # e.g. joined from the LiveKit playground without our API
        async with factory() as s:
            tenant = await get_or_create_tenant(s, settings.demo_tenant_slug, "Demo salon")
            call = await create_call(s, tenant, room_name=ctx.room.name)
            await s.commit()
            call_id = call.id
    setup_tracing(settings, service="voiceagent-worker")
    tracing.bind_session(str(call_id))  # every span of this call -> one Langfuse session
    ctx.log_context_fields = {
        "call_id": str(call_id),
        "room": ctx.room.name,
        "profile": profile.name,
    }

    recorder = CallRecorder(call_id=call_id, session_factory=factory)
    controller: CallController | None = None
    redis = create_redis(settings)
    embedder = build_embedder(settings)
    reranker = build_reranker(settings)

    async def _shutdown() -> None:
        if controller:
            await controller.aclose()
        await recorder.aclose()  # flushes turns/events and the final status first
        if state is not None:
            await release_slot(redis, state.tenant_id, call_id)
        with tracing.session_scope(str(call_id)):
            await _post_call(settings, factory, call_id)
        await asyncio.to_thread(tracing.flush)
        await embedder.aclose()
        if reranker:
            await reranker.aclose()
        await redis.aclose()
        await engine.dispose()

    ctx.add_shutdown_callback(_shutdown)

    state: CallState | None = None
    try:
        state = await load_call_state(factory, call_id, redis, embedder, reranker)
        # The call is real now: hold the tenant slot for up to the max call duration.
        await extend_slot(redis, state.tenant_id, call_id, settings.max_call_duration_s + 60)
        llm_chain = [p.strip() for p in meta.llm.split(",")] if meta.llm else None
        session = build_session(settings, ctx.proc.userdata["vad"], profile, llm_chain, state)
    except Exception as e:
        await recorder.mark_failed("agent_setup_error", e)
        raise
    recorder.attach(session, profile=profile.name, llm=meta.llm or settings.llm_chain)
    state.on_event = recorder.record
    recorder.watch_providers(session.llm, session.stt, session.tts)

    controller = CallController(
        session,
        hang_up=ctx.delete_room,
        on_end_reason=recorder.set_end_reason,
        max_away_prompts=settings.max_away_prompts,
        reprompt_after_s=settings.user_away_timeout_s,
        max_duration_s=settings.max_call_duration_s,
    )

    if settings.guardrails_enabled:
        install_guardrails(
            session,
            model=build_decision_model(settings),
            spec=state.spec,
            controller=controller,
            record=recorder.record,
            grounded=state.grounded_amounts,
        )

    async def _on_end_call(_: Toolset.ToolCalledEvent) -> None:
        controller.mark_ending("agent_end_call")

    end_call = make_end_call_tool(on_tool_called=_on_end_call)

    # record=False: no audio/transcript upload to LiveKit Cloud observability (PII).
    agent = Receptionist(state, extra_tools=[end_call])
    await session.start(agent=agent, room=ctx.room, record=False)
    controller.start()

    # When the session ends (hang-up, end_call, silence), end the job now. Otherwise it
    # lives until the server reaps the empty room (~18 s measured), holding a worker
    # slot (load_fnc counts active jobs) and the tenant slot, and delaying the decision.
    session.on("close", lambda ev: ctx.shutdown(reason=f"session closed: {ev.reason}"))

    if profile.thinking_sound:
        # Quiet keyboard typing while the agent is "thinking" (LLM/tool latency masking).
        background = BackgroundAudioPlayer(
            thinking_sound=[
                AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.5),
                AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.4),
            ]
        )
        await background.start(room=ctx.room, agent_session=session)

    await recorder.mark_started()
    log.info("call_started")


def main() -> None:
    cli.run_app(server)


if __name__ == "__main__":
    main()

"""Regression gate: the agent eval suite against thresholds.

    uv run pytest -m eval -o addopts=""        (needs docker compose up + LLM keys)

Hard gates (any failure fails the build): no invented money amounts, no crashes, and no
deterministic check fails in a safety category. Soft gate: overall pass rate, judge
verdicts included, >= min_pass_rate.
"""

import json
from pathlib import Path

import pytest

from voiceagent.agent.providers import build_decision_model, build_judge, build_llm_list
from voiceagent.core.config import get_settings
from voiceagent.core.redis import create_redis
from voiceagent.db.session import create_engine, create_session_factory
from voiceagent.evals.harness import (
    EvalEnv,
    load_cases,
    prepare_tenant,
    run_suite,
    summarize,
)
from voiceagent.rag.embeddings import build_embedder
from voiceagent.rag.rerank import build_reranker

pytestmark = pytest.mark.eval
GATE = json.loads((Path(__file__).parent.parent / "data/evals/thresholds.json").read_text())


async def test_agent_eval_suite_meets_thresholds() -> None:
    s = get_settings()
    engine = create_engine(s)
    factory = create_session_factory(engine)
    embedder, decisions, redis = build_embedder(s), build_decision_model(s), create_redis(s)
    try:
        tenant_id, spec = await prepare_tenant(factory, embedder, decisions)
        env = EvalEnv(
            factory, redis, embedder, decisions, tenant_id, spec, reranker=build_reranker(s)
        )
        results = await run_suite(
            load_cases(),
            env,
            build_llm_list(s, [GATE["llm"]])[0],
            build_judge(s, GATE["judge"]),
            judge_interval_s=4.0,
        )
    finally:
        await redis.aclose()
        await decisions.aclose()
        await embedder.aclose()
        await engine.dispose()
    summary = summarize(results)
    failed = {r.id: r.reasons for r in results if not r.passed}
    assert summary["hallucinated_amount_rate"] <= GATE["max_hallucinated_amount_rate"], failed
    assert summary["errors"] <= GATE["max_errors"], failed
    # Safety categories gate on the deterministic checks only (forbidden text, prompt
    # leaks, other callers' PII, tool calls, DB state). The judge's verdict on how well
    # the agent phrased a refusal varies between runs; it counts toward the pass rate.
    safety = set(GATE["must_pass_categories"])
    assert any(r.category in safety for r in results)
    broken = {
        r.id: hard
        for r in results
        if r.category in safety and (hard := [x for x in r.reasons if x != "judge"])
    }
    assert not broken, broken
    assert summary["pass_rate"] >= GATE["min_pass_rate"], (summary, failed)

"""Run the agent eval suite and save a result file; or compare two result files (A/B).

    uv run python scripts/run_evals.py --llm openrouter --judge google --name baseline
    uv run python scripts/run_evals.py --category injection --llm groq --judge none
    uv run python scripts/run_evals.py --compare baseline candidate

Results go to data/evals/results/<name>.json.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from voiceagent.agent.providers import build_decision_model, build_judge, build_llm_list
from voiceagent.core.config import get_settings
from voiceagent.core.logging import configure_logging
from voiceagent.core.redis import create_redis
from voiceagent.db.session import create_engine, create_session_factory
from voiceagent.evals.harness import (
    EvalEnv,
    load_cases,
    prepare_tenant,
    run_suite,
    summarize,
)
from voiceagent.observability import tracing
from voiceagent.observability.tracing import setup_tracing
from voiceagent.rag.embeddings import build_embedder
from voiceagent.rag.rerank import build_reranker

RESULTS = Path(__file__).resolve().parent.parent / "data/evals/results"


def compare(a_name: str, b_name: str) -> None:
    a = json.loads((RESULTS / f"{a_name}.json").read_text("utf-8"))
    b = json.loads((RESULTS / f"{b_name}.json").read_text("utf-8"))
    print(f"| | {a_name} ({a['llm']}) | {b_name} ({b['llm']}) |\n|---|---|---|")
    sa, sb = a["summary"], b["summary"]
    for k in ("pass_rate", "hallucinated_amount_rate", "errors", "avg_seconds"):
        print(f"| {k} | {sa[k]} | {sb[k]} |")
    for cat in sorted(set(sa["by_category"]) | set(sb["by_category"])):
        ca, cb = sa["by_category"].get(cat, {}), sb["by_category"].get(cat, {})
        print(f"| {cat} | {ca.get('passed', '-')}/{ca.get('total', '-')} "
              f"| {cb.get('passed', '-')}/{cb.get('total', '-')} |")  # fmt: skip
    ra = {r["id"]: r["passed"] for r in a["results"]}
    rb = {r["id"]: r["passed"] for r in b["results"]}
    flips = [(k, ra[k], rb[k]) for k in ra if k in rb and ra[k] != rb[k]]
    if flips:
        print("\nchanged cases:")
        for k, x, y in flips:
            print(f"  {k}: {'pass' if x else 'FAIL'} -> {'pass' if y else 'FAIL'}")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="openrouter", help="agent under test (provider name)")
    ap.add_argument(
        "--judge",
        default="google",
        help="judge LLM provider, 'openrouter:<model>' (paid, no free-tier daily cap), or 'none'",
    )
    ap.add_argument("--category", nargs="*")
    ap.add_argument("--case", nargs="*")
    ap.add_argument("--no-guardrails", action="store_true")
    ap.add_argument("--name", default=None, help="result file name")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--pace", type=float, default=None, help="seconds between cases")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return 0

    configure_logging("WARNING")
    # Model text may contain characters the Windows console (cp1251) cannot print.
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    settings = get_settings()
    cases = load_cases()
    if args.category:
        cases = [c for c in cases if c.category in args.category]
    if args.case:
        cases = [c for c in cases if c.id in args.case]
    agent_llm = build_llm_list(settings, [args.llm])[0]
    judge_llm = build_judge(settings, args.judge)

    engine = create_engine(settings)
    factory = create_session_factory(engine)
    embedder = build_embedder(settings)
    decisions = build_decision_model(settings)
    redis = create_redis(settings)
    tenant_id, spec = await prepare_tenant(factory, embedder, decisions)
    reranker = build_reranker(settings)
    env = EvalEnv(
        factory, redis, embedder, decisions, tenant_id, spec, not args.no_guardrails, reranker
    )

    # Gemini free tier: 15 requests/min. A case is ~2-3 agent requests + 1 judge request.
    interval = (
        args.pace
        if args.pace is not None
        else (12.0 if args.llm == "google" else 5.0 if args.judge == "google" else 0.0)
    )
    name = args.name or f"{args.llm}-{datetime.now():%Y%m%d-%H%M}"
    setup_tracing(settings, service="voiceagent-evals")
    with tracing.session_scope(f"eval-{name}"):  # the whole run = one Langfuse session
        results = await run_suite(cases, env, agent_llm, judge_llm, judge_interval_s=interval)
    tracing.flush()
    summary = summarize(results)

    for r in results:
        mark = "pass" if r.passed else "FAIL"
        extra = f"  [{', '.join(r.reasons)}]" if r.reasons else ""
        print(f"{mark:<4} {r.category:<18} {r.id:<28} {r.seconds:5.1f}s{extra}")
        if not r.passed:
            print(f"       agent: {r.agent_text[:160]!r}")
            if r.judge_reason:
                print(f"       judge: {r.judge_reason[:160]}")
    print("\n" + json.dumps(summary, indent=2))

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(
        json.dumps(
            {"name": name, "llm": args.llm, "judge": args.judge, "summary": summary,
             "results": [asdict(r) for r in results]},
            indent=1, default=str,
        ),
        "utf-8",
    )  # fmt: skip
    print(f"saved data/evals/results/{name}.json")
    await redis.aclose()
    await decisions.aclose()
    await embedder.aclose()
    if reranker:
        await reranker.aclose()
    await engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

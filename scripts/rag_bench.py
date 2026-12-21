"""Retrieval benchmark: change one variable at a time.

    uv run python scripts/rag_bench.py parsers      # pypdf+bs4 vs pymupdf4llm+trafilatura
    uv run python scripts/rag_bench.py chunking     # heading vs fixed-256 vs fixed-64 tokens
    uv run python scripts/rag_bench.py embeddings   # 5 embedding models, + query latency

Results: data/rag/results/<experiment>.json (and a markdown table on stdout).
"""

import asyncio
import json
import statistics
import sys
from pathlib import Path

from voiceagent.core.config import get_settings
from voiceagent.db.session import create_engine
from voiceagent.rag.bench import (
    OpenRouterEmbed,
    ProductionEmbed,
    Reranker,
    as_row,
    load_questions,
    run_config,
)

RERANKERS = ["cohere/rerank-4-fast", "mongodb/rerank-2.5-lite", "qwen/qwen3-reranker-0.6b"]
RESULTS = Path(__file__).resolve().parent.parent / "data/rag/results"
EMBEDDING_MODELS = [
    "sentence-transformers/all-minilm-l6-v2",
    "openai/text-embedding-3-small",
    "qwen/qwen3-embedding-8b",
    "google/gemini-embedding-001",
]


def table(rows: list[dict]) -> str:
    cols = ["config", "mode", "hit@1", "hit@3", "mrr", "auc", "poison@3", "ctx_tokens@3",
            "chunks", "tokens/chunk"]  # fmt: skip
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


async def main(experiment: str) -> None:
    s = get_settings()
    engine = create_engine(s)
    qs = load_questions()
    local = ProductionEmbed(s)  # the production embedder
    best_parsers = ("pymupdf4llm", "trafilatura")
    rows: list[dict] = []
    extra: dict = {}

    if experiment == "parsers":
        for parsers in [("pypdf", "bs4"), best_parsers]:
            for r in await run_config(engine, local, parsers=parsers, chunker="heading",
                                      modes=["hybrid"], questions=qs):  # fmt: skip
                rows.append(as_row(r))
    elif experiment == "chunking":
        for chunker in ["heading", "fixed256", "fixed64"]:
            for r in await run_config(engine, local, parsers=best_parsers, chunker=chunker,
                                      modes=["vector", "fts", "hybrid"], questions=qs):  # fmt: skip
                rows.append(as_row(r))
    elif experiment == "embeddings":
        key = s.openrouter_api_key.get_secret_value() if s.openrouter_api_key else ""
        embedders = [local, *(OpenRouterEmbed(m, key) for m in EMBEDDING_MODELS)]
        latency = {}
        for e in embedders:
            for r in await run_config(engine, e, parsers=best_parsers, chunker="heading",
                                      modes=["vector", "hybrid"], questions=qs):  # fmt: skip
                rows.append(as_row(r))
            # one warm-up, then 5 uncached query embeddings: the cost added to every turn
            await e.time_query("warm up")
            times = [await e.time_query(q.question) for q in qs[:5]]
            latency[e.name] = round(statistics.median(times) * 1000)
        extra["query_embed_ms_p50"] = latency
    elif experiment == "rerank":
        key = s.openrouter_api_key.get_secret_value() if s.openrouter_api_key else ""
        weak = OpenRouterEmbed("sentence-transformers/all-minilm-l6-v2", key)
        latency = {}
        for model in [None, *RERANKERS]:
            rr = Reranker(model, key) if model else None
            for emb, mode in [(local, "vector"), (local, "hybrid"), (weak, "vector")]:
                for r in await run_config(engine, emb, parsers=best_parsers, chunker="heading",
                                          modes=[mode], questions=qs, reranker=rr):  # fmt: skip
                    rows.append(as_row(r))
            if rr:
                latency[model] = round(statistics.median(rr.latencies) * 1000)
                await rr.aclose()
        extra["rerank_ms_p50"] = latency
    else:
        sys.exit(f"unknown experiment {experiment!r}")

    print(table(rows))
    for r in rows:
        print(f"{r['config']} [{r['mode']}] by type: {r['by_type']} misses@3: {r['misses']}")
    if extra:
        print(json.dumps(extra, indent=1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{experiment}.json").write_text(json.dumps({"rows": rows, **extra}, indent=1))
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "chunking"))

"""Retrieval benchmark: how parsing, chunking, embedding model and search mode change
whether the right passage is found. Mirrors production search (pgvector cosine +
Postgres full-text + RRF) in a scratch table, so the agent's KB is not touched.

Relevance is judged by evidence text, not chunk ids: a retrieved chunk is relevant if it
contains every string of one evidence group. Chunk ids change with every chunking
strategy; evidence does not, so all strategies are scored against the same gold.
"""

import asyncio
import hashlib
import json
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from voiceagent.core.config import Settings
from voiceagent.rag.chunking import chunk_markdown
from voiceagent.rag.embeddings import build_embedder
from voiceagent.rag.parsing import PARSERS
from voiceagent.rag.store import RRF_K, _or_query

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "data/rag/corpus"
QUESTIONS = ROOT / "data/rag/questions.jsonl"
CACHE = ROOT / "data/rag/.cache"
TOKENIZER = next(
    (Path.home() / ".cache/huggingface/hub/models--livekit--turn-detector").glob(
        "snapshots/*/tokenizer.json"
    ),
    None,
)


# --- corpus and questions ------------------------------------------------------------
@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    evidence: list[list[str]]
    poison: list[str] = field(default_factory=list)  # misleading text that must not surface


def load_questions() -> list[Question]:
    return [
        Question(**json.loads(line))
        for line in QUESTIONS.read_text("utf-8").splitlines()
        if line.strip()
    ]


def load_corpus(pdf: str = "pymupdf4llm", html: str = "trafilatura") -> list[tuple[str, str]]:
    choice = {".pdf": pdf, ".html": html, ".md": "markdown"}
    return [
        (p.stem, PARSERS[p.suffix][choice[p.suffix]](p))
        for p in sorted(CORPUS.iterdir())
        if p.suffix in choice
    ]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("\u2019", "'").replace("*", "")).lower()


def relevant(chunk: str, q: Question) -> bool:
    c = norm(chunk)
    return any(all(norm(s) in c for s in group) for group in q.evidence)


# --- tokenization and chunking -------------------------------------------------------
class _Tok:
    """The turn detector's tokenizer (Qwen BPE), already in the HF cache: used to size
    chunks in tokens. Each embedding model has its own tokenizer, so counts are
    approximate for them; what matters is the relative size."""

    def __init__(self) -> None:
        from tokenizers import Tokenizer

        if TOKENIZER is None:
            raise RuntimeError("tokenizer.json not found in the HF cache")
        self.t = Tokenizer.from_file(str(TOKENIZER))

    def count(self, s: str) -> int:
        return len(self.t.encode(s, add_special_tokens=False).ids)

    def windows(self, s: str, size: int, overlap: int) -> list[str]:
        enc = self.t.encode(s, add_special_tokens=False)
        out = []
        step = size - overlap
        for start in range(0, max(len(enc.ids) - overlap, 1), step):
            a, b = enc.offsets[start][0], enc.offsets[min(start + size, len(enc.ids)) - 1][1]
            out.append(s[a:b].strip())
        return out


_tok: _Tok | None = None


def tok() -> _Tok:
    global _tok
    if _tok is None:
        _tok = _Tok()
    return _tok


Chunker = Callable[[str, str], list[str]]  # (doc title, markdown) -> chunk texts


def heading_chunks(title: str, md: str) -> list[str]:
    """Production: split on headings, pack paragraphs up to 600 chars."""
    return [c.text for c in chunk_markdown(md)]


def fixed_chunks(size: int, overlap: int) -> Chunker:
    """Structure-blind token windows: the classic default of many RAG tutorials."""

    def run(title: str, md: str) -> list[str]:
        return tok().windows(md, size, overlap)

    return run


CHUNKERS: dict[str, Chunker] = {
    "heading": heading_chunks,
    "fixed256": fixed_chunks(256, 32),
    "fixed64": fixed_chunks(64, 16),
}


# --- embedders -----------------------------------------------------------------------
class Embedder(Protocol):
    name: str

    async def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]: ...


class _Cached:
    """Disk cache keyed by (model, kind, text): re-runs are free and deterministic."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._path = CACHE / f"{re.sub(r'[^a-z0-9]+', '_', name.lower())}.json"
        self._mem: dict[str, list[float]] = (
            json.loads(self._path.read_text()) if self._path.exists() else {}
        )

    def _key(self, kind: str, t: str) -> str:
        return hashlib.sha1(f"{kind}\x00{t}".encode(), usedforsecurity=False).hexdigest()

    async def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if self._key(kind, t) not in self._mem]
        for i in range(0, len(missing), 64):
            batch = missing[i : i + 64]
            for t, v in zip(batch, await self._raw(batch, kind), strict=True):
                self._mem[self._key(kind, t)] = v
        if missing:
            CACHE.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._mem))
        return [self._mem[self._key(kind, t)] for t in texts]

    async def _raw(self, texts: list[str], kind: str) -> list[list[float]]:
        raise NotImplementedError

    async def time_query(self, q: str) -> float:
        t0 = time.perf_counter()
        await self._raw([q], "query")
        return time.perf_counter() - t0


class ProductionEmbed(_Cached):
    """What production uses (rag.embeddings.build_embedder), 768 dimensions."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(f"{settings.embedding_model}@768")
        self._e = build_embedder(settings)

    async def _raw(self, texts: list[str], kind: str) -> list[list[float]]:
        if kind == "query":
            return [await self._e.embed_query(t) for t in texts]
        return await self._e.embed_documents([("", t) for t in texts])


# Query instructions: some models are trained to embed queries and documents
# asymmetrically; using their prompt is part of using the model correctly.
QUERY_PROMPTS = {
    "qwen/qwen3-embedding-8b": "Instruct: Given a caller's question to a beauty salon, "
    "retrieve the passage that answers it\nQuery: {}",
}


class OpenRouterEmbed(_Cached):
    def __init__(self, model: str, api_key: str) -> None:
        super().__init__(model)
        self._model = model
        self._key_ = api_key

    async def _raw(self, texts: list[str], kind: str) -> list[list[float]]:
        if kind == "query" and self._model in QUERY_PROMPTS:
            texts = [QUERY_PROMPTS[self._model].format(t) for t in texts]
        async with httpx.AsyncClient(timeout=120) as c:
            for attempt in range(3):
                r = await c.post(
                    "https://openrouter.ai/api/v1/embeddings",
                    headers={"Authorization": f"Bearer {self._key_}"},
                    json={"model": self._model, "input": texts},
                )
                if r.status_code < 500 and r.status_code != 429:
                    break
                await asyncio.sleep(2**attempt)
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]


# --- index and search (scratch table in Postgres) ------------------------------------
_DDL = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    """CREATE TABLE IF NOT EXISTS rag_bench_chunks (
        config text NOT NULL, id int NOT NULL, doc text NOT NULL, text text NOT NULL,
        emb vector NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
        PRIMARY KEY (config, id))""",
]


async def build_index(
    engine: AsyncEngine, config: str, chunks: list[tuple[str, str]], vectors: list[list[float]]
) -> None:
    async with engine.begin() as c:
        for ddl in _DDL:
            await c.execute(text(ddl))
        await c.execute(text("DELETE FROM rag_bench_chunks WHERE config = :c"), {"c": config})
        await c.execute(
            text(
                "INSERT INTO rag_bench_chunks (config, id, doc, text, emb) "
                "VALUES (:c, :i, :d, :t, CAST(:e AS vector))"
            ),
            [
                {"c": config, "i": i, "d": d, "t": t, "e": str(v)}
                for i, ((d, t), v) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )


async def search(
    engine: AsyncEngine, config: str, query: str, qvec: list[float], mode: str, k: int = 10
) -> list[tuple[int, str, float | None]]:
    """(chunk id, text, cosine distance) ranked. Exact scan: no ANN index, so recall is
    the model's, not the index's."""
    async with engine.connect() as c:
        vec = (
            await c.execute(
                text(
                    "SELECT id, text, emb <=> CAST(:q AS vector) AS d FROM rag_bench_chunks "
                    "WHERE config = :c ORDER BY d LIMIT :k"
                ),
                {"c": config, "q": str(qvec), "k": k * 2},
            )
        ).all()
        fts = (
            await c.execute(
                text(
                    "SELECT id, text FROM rag_bench_chunks, "
                    "websearch_to_tsquery('english', :q) tsq "
                    "WHERE config = :c AND tsv @@ tsq "
                    "ORDER BY ts_rank_cd(tsv, tsq) DESC LIMIT :k"
                ),
                {"c": config, "q": _or_query(query), "k": k * 2},
            )
        ).all()
    dist = {r.id: float(r.d) for r in vec}
    texts = {r.id: r.text for r in [*vec, *fts]}
    if mode == "vector":
        order = [r.id for r in vec]
    elif mode == "fts":
        order = [r.id for r in fts]
    else:  # hybrid: reciprocal rank fusion, as in production (minus the distance gate)
        score: dict[int, float] = {}
        for rows in (vec, fts):
            for rank, r in enumerate(rows):
                score[r.id] = score.get(r.id, 0) + 1 / (RRF_K + rank + 1)
        order = sorted(score, key=score.__getitem__, reverse=True)
    return [(i, texts[i], dist.get(i)) for i in order[:k]]


# --- reranking -----------------------------------------------------------------------
class Reranker:
    """Cross-encoder reranking via OpenRouter's /rerank: the model reads query and
    passage together (unlike embeddings, which encode them separately), so it judges
    relevance better, at the price of one more network call per turn."""

    def __init__(self, model: str, api_key: str) -> None:
        self.model = model
        self._key = api_key
        self._client = httpx.AsyncClient(timeout=60)
        self.latencies: list[float] = []
        self._cache: dict[str, list[float]] = {}

    async def scores(self, query: str, docs: list[str]) -> list[float]:
        key = hashlib.sha1(
            json.dumps([self.model, query, docs]).encode(), usedforsecurity=False
        ).hexdigest()
        if key in self._cache:
            return self._cache[key]
        t0 = time.perf_counter()
        for attempt in range(3):
            r = await self._client.post(
                "https://openrouter.ai/api/v1/rerank",
                headers={"Authorization": f"Bearer {self._key}"},
                json={"model": self.model, "query": query, "documents": docs},
            )
            if r.status_code < 500 and r.status_code != 429:
                break
            await asyncio.sleep(2**attempt)
        r.raise_for_status()
        self.latencies.append(time.perf_counter() - t0)
        out = [0.0] * len(docs)
        for item in r.json()["results"]:
            out[item["index"]] = float(item["relevance_score"])
        self._cache[key] = out
        return out

    async def rerank(
        self, query: str, hits: list[tuple[int, str, float | None]]
    ) -> list[tuple[int, str, float | None]]:
        sc = await self.scores(query, [t for _, t, _ in hits])
        return [h for _, h in sorted(zip(sc, hits, strict=True), key=lambda x: -x[0])]

    async def aclose(self) -> None:
        await self._client.aclose()


# --- metrics -------------------------------------------------------------------------
@dataclass
class Report:
    config: str
    mode: str
    hit: dict[int, float] = field(default_factory=dict)  # k -> share of answerable found
    mrr: float = 0.0
    by_type: dict[str, float] = field(default_factory=dict)  # hit@3 per question type
    abstain_auc: float | None = None  # can a distance threshold separate "no answer"?
    poison: float | None = None  # share of trap questions with misleading text in top-3
    ctx_tokens: float = 0.0  # tokens the LLM gets with the top-3 (cost and latency)
    chunks: int = 0
    avg_chunk_tokens: float = 0.0
    misses: list[str] = field(default_factory=list)


def _auc(pos: list[float], neg: list[float]) -> float:
    """P(a random answerable question's top-1 distance < an unanswerable one's)."""
    pairs = [(p < n) + 0.5 * (p == n) for p in pos for n in neg]
    return sum(pairs) / len(pairs) if pairs else float("nan")


def score(
    results: dict[str, list[tuple[int, str, float | None]]], questions: list[Question]
) -> tuple[dict[int, float], float, dict[str, float], float | None, list[str], float | None, float]:
    answerable = [q for q in questions if q.evidence]
    ranks: dict[str, int | None] = {}
    for q in answerable:
        ranks[q.id] = next(
            (i + 1 for i, (_, t, _) in enumerate(results[q.id]) if relevant(t, q)), None
        )
    hit = {k: sum(1 for r in ranks.values() if r and r <= k) / len(answerable) for k in (1, 3, 5)}
    mrr = statistics.mean(1 / r if r else 0 for r in ranks.values())
    types: dict[str, list[bool]] = {}
    for q in answerable:
        types.setdefault(q.type, []).append(bool(ranks[q.id] and ranks[q.id] <= 3))  # type: ignore[operator]
    by_type = {t: sum(v) / len(v) for t, v in types.items()}

    def top1(q: Question) -> float | None:
        ds = [d for _, _, d in results[q.id] if d is not None]
        return min(ds) if ds else None

    pos = [d for q in answerable if (d := top1(q)) is not None]
    neg = [d for q in questions if not q.evidence and (d := top1(q)) is not None]
    auc = _auc(pos, neg) if pos and neg else None
    misses = [q.id for q in answerable if not (ranks[q.id] and ranks[q.id] <= 3)]  # type: ignore[operator]
    trapped = [q for q in questions if q.poison]
    poison = (
        sum(
            any(norm(p) in norm(t) for _, t, _ in results[q.id][:3] for p in q.poison)
            for q in trapped
        )
        / len(trapped)
        if trapped
        else None
    )
    ctx = statistics.mean(sum(tok().count(t) for _, t, _ in results[q.id][:3]) for q in answerable)
    return hit, mrr, by_type, auc, misses, poison, ctx


async def run_config(
    engine: AsyncEngine,
    embedder: Embedder,
    *,
    parsers: tuple[str, str],
    chunker: str,
    modes: Sequence[str],
    questions: list[Question],
    reranker: "Reranker | None" = None,
) -> list[Report]:
    config = f"{parsers[0]}+{parsers[1]}|{chunker}|{embedder.name}"
    if reranker is not None:
        config += f"|rerank:{reranker.model}"
    chunks = [
        (title, t) for title, md in load_corpus(*parsers) for t in CHUNKERS[chunker](title, md)
    ]
    vectors = await embedder.embed([t for _, t in chunks], "doc")
    await build_index(engine, config, chunks, vectors)
    qvecs = await embedder.embed([q.question for q in questions], "query")
    reports = []
    for mode in modes:
        results = {
            q.id: await search(engine, config, q.question, v, mode)
            for q, v in zip(questions, qvecs, strict=True)
        }
        if reranker is not None:  # rerank the top-10 candidates of first-stage retrieval
            results = {q.id: await reranker.rerank(q.question, results[q.id]) for q in questions}
        hit, mrr, by_type, auc, misses, poison, ctx = score(results, questions)
        reports.append(
            Report(
                config=config,
                mode=mode,
                hit=hit,
                mrr=mrr,
                by_type=by_type,
                abstain_auc=auc if mode != "fts" else None,
                chunks=len(chunks),
                avg_chunk_tokens=statistics.mean(tok().count(t) for _, t in chunks),
                misses=misses,
                poison=poison,
                ctx_tokens=ctx,
            )
        )
    return reports


def as_row(r: Report) -> dict[str, Any]:
    return {
        "config": r.config, "mode": r.mode, "hit@1": round(r.hit[1], 3),
        "hit@3": round(r.hit[3], 3), "hit@5": round(r.hit[5], 3), "mrr": round(r.mrr, 3),
        "auc": None if r.abstain_auc is None else round(r.abstain_auc, 3),
        "poison@3": None if r.poison is None else round(r.poison, 2),
        "ctx_tokens@3": round(r.ctx_tokens),
        "chunks": r.chunks, "tokens/chunk": round(r.avg_chunk_tokens),
        "by_type": {k: round(v, 2) for k, v in r.by_type.items()}, "misses": r.misses,
    }  # fmt: skip

"""Knowledge base: ingestion and two-stage retrieval.

Stage 1 gathers candidates from pgvector (semantic) and Postgres full-text (exact terms:
"Visa", "AuroraGuest"). Stage 2, a cross-encoder reranker, orders them and decides what
is relevant at all. Without a reranker (or if it fails) we fall back to vector order
with a distance threshold: the stage 10 benchmark showed RRF fusion with full-text
*hurting* ranking on paraphrased questions, so full-text only widens the candidate pool.

A result is returned only if it clears a relevance bar; otherwise the caller gets an
explicit "not found", which the agent turns into a named gap instead of a guess.
"""

import hashlib
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from voiceagent.core.logging import get_logger
from voiceagent.db.models import KBChunk, KBDocument
from voiceagent.observability import tracing
from voiceagent.rag.chunking import chunk_markdown
from voiceagent.rag.embeddings import Embedder
from voiceagent.rag.rerank import Reranker

log = get_logger("voiceagent.kb")

QUARANTINE_THRESHOLD = 0.5
_not_quarantined = ~KBChunk.meta["quarantined"].as_boolean().is_(True)
RRF_K = 60  # used by the stage 10 benchmark (rag/bench.py)
CANDIDATES = 8  # per first-stage retriever


def _or_query(query: str) -> str:
    """websearch_to_tsquery ANDs all words: "do you take Visa" needs "take" in the text.
    Spoken questions are wordy, so OR the words (stop words are dropped by Postgres) and
    let ts_rank_cd order the matches."""
    words = re.findall(r"[A-Za-z0-9']+", query)
    return " or ".join(words)


@dataclass(frozen=True)
class Hit:
    chunk_id: uuid.UUID
    title: str
    text: str
    score: float  # reranker relevance, or 1 - distance without a reranker
    distance: float | None  # cosine distance, None if found by full-text only
    fulltext: bool


async def ingest_document(
    session: AsyncSession,
    embedder: Embedder,
    *,
    tenant_id: uuid.UUID,
    title: str,
    markdown: str,
    source: str | None = None,
    screen: Callable[[str], Awaitable[float]] | None = None,
) -> KBDocument:
    """Upsert by (tenant, title): re-ingesting a changed document replaces its chunks;
    an unchanged one (same hash) is a no-op. The hash covers the embedding model too:
    vectors from different models are not comparable, so switching models re-indexes.

    `screen` returns P(the chunk contains instructions aimed at the AI). Chunks at or
    above QUARANTINE_THRESHOLD are stored but quarantined: never returned by search.
    Knowledge bases are written by tenants (or scraped); this is the indirect prompt
    injection path."""
    digest = hashlib.sha256(f"{embedder.name}\n{markdown}".encode()).hexdigest()
    existing = (
        await session.execute(
            select(KBDocument).where(KBDocument.tenant_id == tenant_id, KBDocument.title == title)
        )
    ).scalar_one_or_none()
    if existing and existing.content_hash == digest:
        has_chunks = await session.scalar(
            select(func.count()).select_from(KBChunk).where(KBChunk.document_id == existing.id)
        )
        if has_chunks:  # unchanged and indexed: nothing to do
            return existing
    if existing:
        await session.execute(delete(KBChunk).where(KBChunk.document_id == existing.id))
        doc = existing
        doc.content_hash, doc.source = digest, source
    else:
        doc = KBDocument(tenant_id=tenant_id, title=title, source=source, content_hash=digest)
        session.add(doc)
    await session.flush()

    chunks = chunk_markdown(markdown)
    vectors = await embedder.embed_documents([(c.heading or title, c.text) for c in chunks])
    metas: list[dict[str, Any]] = []
    for c in chunks:
        meta: dict[str, Any] = {"heading": c.heading}
        if screen is not None:
            p = await screen(c.text)
            meta["p_injection"] = round(p, 4)
            meta["quarantined"] = p >= QUARANTINE_THRESHOLD
        metas.append(meta)
    session.add_all(
        KBChunk(
            document_id=doc.id,
            tenant_id=tenant_id,
            ordinal=c.ordinal,
            text=c.text,
            embedding=v,
            meta=m,
        )
        for c, v, m in zip(chunks, vectors, metas, strict=True)
    )
    await session.flush()
    return doc


async def prune_documents(session: AsyncSession, tenant_id: uuid.UUID, keep: set[str]) -> int:
    """Delete the tenant's documents whose title is not in `keep` (a replaced KB)."""
    stale = (
        (
            await session.execute(
                select(KBDocument.id).where(
                    KBDocument.tenant_id == tenant_id, KBDocument.title.not_in(keep)
                )
            )
        )
        .scalars()
        .all()
    )
    if stale:
        await session.execute(delete(KBChunk).where(KBChunk.document_id.in_(stale)))
        await session.execute(delete(KBDocument).where(KBDocument.id.in_(stale)))
    return len(stale)


async def search(
    session: AsyncSession,
    embedder: Embedder,
    *,
    tenant_id: uuid.UUID,
    query: str,
    limit: int = 3,
    reranker: Reranker | None = None,
) -> list[Hit]:
    with tracing.tracer().start_as_current_span("kb_search") as span:
        hits = await _search(session, embedder, tenant_id, query, limit, reranker)
        span.set_attribute("kb.hits", len(hits))
        span.set_attribute("kb.reranked", reranker is not None)
        return hits


async def _search(
    session: AsyncSession,
    embedder: Embedder,
    tenant_id: uuid.UUID,
    query: str,
    limit: int,
    reranker: Reranker | None,
) -> list[Hit]:
    qvec = await embedder.embed_query(query)
    distance = KBChunk.embedding.cosine_distance(qvec)
    base = (
        select(KBChunk.id, KBChunk.text, KBDocument.title)
        .join(KBDocument, KBDocument.id == KBChunk.document_id)
        .where(KBChunk.tenant_id == tenant_id, _not_quarantined)
    )
    vec_rows = (
        await session.execute(
            base.add_columns(distance.label("d")).order_by(distance).limit(CANDIDATES)
        )
    ).all()
    dist = {r.id: float(r.d) for r in vec_rows}
    fts_ids: set[uuid.UUID] = set()
    rows = {r.id: r for r in vec_rows}

    if reranker is not None:
        tsq = func.websearch_to_tsquery("english", _or_query(query))
        fts_rows = (
            await session.execute(
                base.where(KBChunk.tsv.op("@@")(tsq))
                .order_by(func.ts_rank_cd(KBChunk.tsv, tsq).desc())
                .limit(CANDIDATES)
            )
        ).all()
        fts_ids = {r.id for r in fts_rows}
        rows |= {r.id: r for r in fts_rows}
        ids = list(rows)
        try:
            scores = await reranker.scores(query, [rows[i].text for i in ids])
        except Exception as e:  # never lose retrieval to the second stage
            log.warning("rerank_failed", error=f"{type(e).__name__}: {str(e)[:200]}")
        else:
            ranked = sorted(zip(scores, ids, strict=True), reverse=True)
            return [
                _hit(rows[i], sc, dist.get(i), i in fts_ids)
                for sc, i in ranked[:limit]
                if sc >= reranker.min_score
            ]

    return [
        _hit(r, 1 - dist[r.id], dist[r.id], False)
        for r in vec_rows[:limit]
        if dist[r.id] <= embedder.max_distance
    ]


def _hit(row: Any, score: float, d: float | None, fulltext: bool) -> Hit:
    return Hit(
        chunk_id=row.id,
        title=row.title,
        text=row.text,
        score=round(score, 4),
        distance=round(d, 4) if d is not None else None,
        fulltext=fulltext,
    )

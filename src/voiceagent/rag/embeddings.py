"""Embeddings. Queries and documents are embedded differently (task types): the model is
trained for asymmetric retrieval, and it measurably helps.

Each embedder carries its own `max_distance`: a cosine distance above which a vector
hit is not relevant. It is a property of the model (distances from different models
are not comparable), calibrated on data/rag/questions.jsonl.
"""

import asyncio
import math
from typing import Protocol

import httpx

from voiceagent.core.config import Settings
from voiceagent.db.models import EMBEDDING_DIM


class Embedder(Protocol):
    name: str
    max_distance: float

    async def embed_query(self, query: str) -> list[float]: ...

    async def embed_documents(self, docs: list[tuple[str, str]]) -> list[list[float]]:
        """docs: (title, text) pairs."""
        ...

    async def aclose(self) -> None: ...


_RETRY_STATUS = {429, 500, 503}


def _retry_delay(r: httpx.Response, attempt: int) -> float:
    """Retry-After if the provider sends it, else exponential backoff."""
    try:
        return float(r.headers.get("retry-after", ""))
    except ValueError:
        return 2.0**attempt


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class OpenRouterEmbedder:
    """OpenAI text-embedding-3-small through OpenRouter (OpenAI-compatible
    /embeddings): ~0.7 s per query in the benchmark, $0.02 per million tokens. The
    model is trained with Matryoshka representation learning and takes `dimensions`,
    so it returns the 768 dimensions the pgvector column stores.

    Moved here from Gemini direct (faster, ~0.3 s) because its free tier allows 1000
    requests a day per project, and every caller turn, eval case and CI run spends them.
    Ranking quality comes from the reranker; the embedder only has to put the answer in
    the top candidates."""

    # Only the fallback when the reranker is off or fails. On data/rag/questions.jsonl
    # every answerable question is in the top 3 by vector alone, its worst relevant
    # passage at 0.72; unanswerable ones start at 0.50, so like every threshold here it
    # drops only the most off-topic queries.
    max_distance = 0.75
    _URL = "https://openrouter.ai/api/v1/embeddings"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        if settings.openrouter_api_key is None:
            raise RuntimeError("OPENROUTER_API_KEY is required for knowledge base embeddings")
        self._model = settings.embedding_model
        self.name = self._model
        self._client = client or httpx.AsyncClient(
            timeout=30,
            headers={"Authorization": f"Bearer {settings.openrouter_api_key.get_secret_value()}"},
        )

    async def _embed(self, texts: list[str], max_wait_s: float) -> list[list[float]]:
        """POST with retries on rate limits and transient errors, while the total wait
        stays within max_wait_s; past that, the last error is raised."""
        body = {"model": self._model, "input": texts, "dimensions": EMBEDDING_DIM}
        waited = 0.0
        for attempt in range(8):
            r = await self._client.post(self._URL, json=body)
            if r.status_code not in _RETRY_STATUS:
                break
            delay = _retry_delay(r, attempt)
            if waited + delay > max_wait_s:
                break
            await asyncio.sleep(delay)
            waited += delay
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return [_unit(d["embedding"]) for d in data]

    async def embed_query(self, query: str) -> list[float]:
        # In a live call every second counts: wait briefly, then let retrieval fail open.
        return (await self._embed([query], max_wait_s=3))[0]

    async def embed_documents(self, docs: list[tuple[str, str]]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(docs), 100):
            # The heading goes into the text: this API has no separate title field.
            batch = [f"{t}\n\n{x}" if t else x for t, x in docs[i : i + 100]]
            out += await self._embed(batch, max_wait_s=90)  # ingest is offline
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


def build_embedder(settings: Settings) -> Embedder:
    return OpenRouterEmbedder(settings)

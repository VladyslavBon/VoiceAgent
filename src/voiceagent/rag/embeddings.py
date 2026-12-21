"""Embeddings. Queries and documents are embedded differently (task types): the model is
trained for asymmetric retrieval, and it measurably helps.

Each embedder carries its own `max_distance`: a cosine distance above which a vector
hit is not relevant. It is a property of the model (distances from different models
are not comparable), calibrated on data/rag/questions.jsonl.
"""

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


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class GeminiEmbedder:
    """gemini-embedding-001 called directly (Google AI Studio key, free tier): ~0.3 s per
    query with a kept-alive connection; through OpenRouter it was ~1.1 s.

    The model returns 3072 dimensions but is trained with Matryoshka representation
    learning: the first 768 are a usable embedding on their own (`outputDimensionality`),
    so the pgvector column stays vector(768). Truncated vectors are not unit length:
    normalize them, or cosine distances drift."""

    # Only the fallback when the reranker is off or fails. At 768-d Gemini separates
    # "no answer" worse (AUC 0.84 vs 0.98 with the reranker): keeping every answerable
    # question (worst 0.40) rejects just the most off-topic ones.
    max_distance = 0.41
    _BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        if settings.google_api_key is None:
            raise RuntimeError("GOOGLE_API_KEY is required for knowledge base embeddings")
        self._model = settings.gemini_embedding_model
        self.name = f"google/{self._model}"
        self._client = client or httpx.AsyncClient(
            timeout=30, headers={"x-goog-api-key": settings.google_api_key.get_secret_value()}
        )

    def _req(self, text: str, task: str, title: str | None = None) -> dict[str, object]:
        req: dict[str, object] = {
            "model": f"models/{self._model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task,
            "outputDimensionality": EMBEDDING_DIM,
        }
        if title:
            req["title"] = title
        return req

    async def embed_query(self, query: str) -> list[float]:
        r = await self._client.post(
            f"{self._BASE}/{self._model}:embedContent", json=self._req(query, "RETRIEVAL_QUERY")
        )
        r.raise_for_status()
        return _unit(r.json()["embedding"]["values"])

    async def embed_documents(self, docs: list[tuple[str, str]]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(docs), 100):  # batch limit
            reqs = [self._req(x, "RETRIEVAL_DOCUMENT", t) for t, x in docs[i : i + 100]]
            r = await self._client.post(
                f"{self._BASE}/{self._model}:batchEmbedContents", json={"requests": reqs}
            )
            r.raise_for_status()
            out += [_unit(e["values"]) for e in r.json()["embeddings"]]
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


def build_embedder(settings: Settings) -> Embedder:
    return GeminiEmbedder(settings)

"""Second-stage reranking with a cross-encoder (OpenRouter /rerank).

An embedding model encodes the question and each passage separately and compares two
vectors; a cross-encoder reads them together, so it judges relevance much better. It is
too slow to run over the whole KB, so it reorders the first stage's ~16 candidates.

What it buys us (stage 10 benchmark): hit@1 0.88 -> 1.0, and robustness to wording the
embedding model trips on (a question naming the salon matched the PDF's page footer).
Its score also separates "the KB has no answer" better than vector distance (AUC ~0.96
vs 0.84), but not cleanly enough for a hard threshold: the floor only drops off-domain
questions. Cost: ~0.3 s per caller turn.
"""

import httpx

from voiceagent.core.config import Settings
from voiceagent.core.logging import get_logger

log = get_logger("voiceagent.rerank")


class Reranker:
    def __init__(self, model: str, api_key: str, min_score: float, timeout: float) -> None:
        self.model = model
        self.min_score = min_score
        self._client = httpx.AsyncClient(
            timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    async def scores(self, query: str, docs: list[str]) -> list[float]:
        """Relevance in [0, 1] per document, in input order."""
        r = await self._client.post(
            "https://openrouter.ai/api/v1/rerank",
            json={"model": self.model, "query": query, "documents": docs},
        )
        r.raise_for_status()
        out = [0.0] * len(docs)
        for item in r.json()["results"]:
            out[item["index"]] = float(item["relevance_score"])
        return out

    async def aclose(self) -> None:
        await self._client.aclose()


def build_reranker(settings: Settings) -> Reranker | None:
    if not settings.rerank_model:
        return None
    if settings.openrouter_api_key is None:
        log.warning("rerank_disabled_no_openrouter_key")
        return None
    return Reranker(
        settings.rerank_model,
        settings.openrouter_api_key.get_secret_value(),
        min_score=settings.rerank_min_score,
        timeout=settings.rerank_timeout_s,
    )

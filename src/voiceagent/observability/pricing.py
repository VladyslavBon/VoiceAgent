"""Cost of a call from LiveKit's per-session usage (AgentSessionUsage.model_usage).

List prices, paid tier, USD, checked on the official pages (gpt-oss: OpenRouter's
per-provider endpoint prices, 2026-12-21; Groq serves them with a cache-read discount,
Cerebras without one):
  OpenRouter https://openrouter.ai/api/v1/models/openai/gpt-oss-120b/endpoints
  Groq    https://console.groq.com/docs/models
  Gemini  https://aistudio.google.com/docs/pricing
  Deepgram https://deepgram.com/pricing (Nova-3 streaming: promo price, was $0.0077/min)
We run on free tiers, so this is "what the call would cost in production". Local models
(Piper TTS) cost $0 here: their real cost is hardware, not per call.
"""

from dataclasses import dataclass
from typing import Any

PRICES_CHECKED_ON = "2026-12-21"


@dataclass(frozen=True)
class LLMPrice:
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float | None = None  # None: provider has no discount listed


LLM_PRICES: dict[str, LLMPrice] = {
    "qwen/qwen3.8-27b": LLMPrice(0.80, 4.00),
    "openai/gpt-oss-120b": LLMPrice(0.33, 0.71, cached_input_per_m=0.17),
    "openai/gpt-oss-20b": LLMPrice(0.17, 0.36, cached_input_per_m=0.09),
    "gemini-3.1-flash-lite": LLMPrice(0.25, 1.50),
}
STT_PER_MINUTE: dict[str, float] = {
    "nova-3": 0.0048,
    "whisper-large-v3-turbo": 0.04 / 60,
}
TTS_PER_M_CHARS: dict[str, float] = {}  # Piper is local
FREE_PROVIDERS = {"piper"}


def _is_free(provider: str) -> bool:
    p = provider.lower()
    return any(f in p for f in FREE_PROVIDERS)


def call_cost(model_usage: list[dict[str, Any]]) -> dict[str, Any]:
    """{"total_usd", "items": [...], "unpriced": [...]} from serialized ModelUsage list."""
    items: list[dict[str, Any]] = []
    unpriced: list[str] = []
    for u in model_usage:
        kind, model, provider = u.get("type", ""), u.get("model", ""), u.get("provider", "")
        usd: float | None = None
        if _is_free(provider) or _is_free(model):
            usd = 0.0
        elif kind == "llm_usage" and model in LLM_PRICES:
            p = LLM_PRICES[model]
            inp, cached = u.get("input_tokens", 0), u.get("input_cached_tokens", 0)
            cached_price = (
                p.cached_input_per_m if p.cached_input_per_m is not None else p.input_per_m
            )
            usd = (
                (inp - cached) * p.input_per_m
                + cached * cached_price
                + u.get("output_tokens", 0) * p.output_per_m
            ) / 1e6
        elif kind == "stt_usage" and model in STT_PER_MINUTE:
            usd = u.get("audio_duration", 0.0) / 60 * STT_PER_MINUTE[model]
        elif kind == "tts_usage" and model in TTS_PER_M_CHARS:
            usd = u.get("characters_count", 0) / 1e6 * TTS_PER_M_CHARS[model]
        if usd is None:
            unpriced.append(f"{kind}:{provider}/{model}")
            continue
        items.append(
            {
                "kind": kind.removesuffix("_usage"),
                "provider": provider,
                "model": model,
                "usd": round(usd, 6),
                "input_tokens": u.get("input_tokens"),
                "output_tokens": u.get("output_tokens"),
                "audio_s": u.get("audio_duration"),
                "chars": u.get("characters_count"),
            }
        )
    return {
        "total_usd": round(sum(i["usd"] for i in items), 6),
        "items": items,
        "unpriced": unpriced,
        "prices_checked_on": PRICES_CHECKED_ON,
    }

import pytest

from voiceagent.observability.pricing import call_cost


def test_call_cost_from_livekit_usage() -> None:
    usage = [
        {"type": "llm_usage", "provider": "Gemini", "model": "gemini-3.1-flash-lite",
         "input_tokens": 18681, "output_tokens": 250},
        {"type": "stt_usage", "provider": "Deepgram", "model": "nova-3", "audio_duration": 60.0},
        {"type": "tts_usage", "provider": "piper", "model": "en_US-lessac-medium",
         "characters_count": 684},
        {"type": "llm_usage", "provider": "openrouter", "model": "openai/gpt-oss-120b",
         "input_tokens": 5000, "input_cached_tokens": 4000, "output_tokens": 100},
    ]  # fmt: skip
    cost = call_cost(usage)
    by_kind = {(i["kind"], i["provider"]): i["usd"] for i in cost["items"]}
    # items are rounded to 6 decimals (micro-dollars)
    assert by_kind[("llm", "Gemini")] == pytest.approx((18681 * 0.25 + 250 * 1.50) / 1e6, abs=1e-6)
    assert by_kind[("stt", "Deepgram")] == pytest.approx(0.0048)
    assert by_kind[("tts", "piper")] == 0.0
    # cached input tokens are billed at the cache-read price
    gpt_oss = (1000 * 0.33 + 4000 * 0.17 + 100 * 0.71) / 1e6
    assert by_kind[("llm", "openrouter")] == pytest.approx(gpt_oss, abs=1e-6)
    assert cost["unpriced"] == []
    assert cost["total_usd"] == pytest.approx(sum(by_kind.values()), abs=1e-6)


def test_unknown_model_is_reported_not_guessed() -> None:
    cost = call_cost(
        [{"type": "llm_usage", "provider": "x", "model": "mystery", "input_tokens": 9}]
    )
    assert cost["total_usd"] == 0 and cost["unpriced"] == ["llm_usage:x/mystery"]

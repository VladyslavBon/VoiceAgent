"""Provider failover with real network failures. Run: pytest -m integration

The fallback is the real primary LLM (OpenRouter), so these need OPENROUTER_API_KEY.
"""

import time

import pytest
from livekit.agents import ChatContext, llm
from livekit.plugins import groq, openai

from voiceagent.agent.providers import build_llm_list
from voiceagent.core.config import get_settings

pytestmark = pytest.mark.integration


def _ctx() -> ChatContext:
    ctx = ChatContext()
    ctx.add_message(role="user", content="Say hi in three words.")
    return ctx


# Production uses 3 s (agent/providers.py). Tests check the failover logic, not network
# latency: from a CI runner gpt-oss's first content token (after its reasoning) can take
# longer than 3 s, so the healthy fallback must not trip the same timeout.
FIRST_TOKEN_TIMEOUT = 6.0


def _fallback() -> llm.LLM:
    return build_llm_list(get_settings(), ["openrouter"])[0]


async def _first_token(adapter: llm.LLM) -> tuple[str, float]:
    t0 = time.perf_counter()
    async with adapter.chat(chat_ctx=_ctx()) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                return chunk.delta.content, time.perf_counter() - t0
    raise AssertionError("no content")


async def _run(primary: llm.LLM) -> tuple[float, float, list[bool]]:
    fallback = _fallback()
    adapter = llm.FallbackAdapter(
        [primary, fallback], attempt_timeout=10.0, first_token_timeout=FIRST_TOKEN_TIMEOUT
    )
    events: list[bool] = []
    adapter.on("llm_availability_changed", lambda ev: events.append(ev.available))
    await _first_token(fallback)  # warm the connection: measure failover, not TLS setup
    _, first = await _first_token(adapter)
    _, second = await _first_token(adapter)
    await adapter.aclose()
    return first, second, events


async def test_rejected_key_fails_over_fast() -> None:
    first, second, events = await _run(groq.LLM(model="qwen/qwen3.8-27b", api_key="gsk_invalid"))
    assert events == [False]  # primary marked unavailable once
    assert first < FIRST_TOKEN_TIMEOUT  # a 401 fails immediately: no timeout to wait for
    assert second < FIRST_TOKEN_TIMEOUT / 2  # next turns go straight to the fallback


async def test_hung_provider_costs_one_timeout_then_is_skipped() -> None:
    # A blackhole address: the connection never completes (the worst kind of outage).
    hung = openai.LLM(model="x", base_url="http://10.255.255.1:9/v1", api_key="x")
    first, second, events = await _run(hung)
    print(f"\nhung provider: first turn {first:.2f}s, next turn {second:.2f}s")
    assert events == [False]
    assert first >= FIRST_TOKEN_TIMEOUT * 0.9  # the turn that finds the outage pays the timeout
    assert second < FIRST_TOKEN_TIMEOUT / 2  # after that: straight to the fallback

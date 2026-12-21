"""Ingest-time screening of knowledge-base chunks for instructions aimed at the AI."""

from collections.abc import Awaitable, Callable

from livekit.agents import llm

from voiceagent.decisions.checks import KB_CHUNK


def make_screen(model: llm.DecisionModel) -> Callable[[str], Awaitable[float]]:
    async def screen(text: str) -> float:
        resp = await model.evaluate(input=f"document: {text}", decisions=KB_CHUNK)
        result = resp.results.get("instructions_for_ai")
        # Fail closed: a chunk we couldn't screen is treated as suspicious.
        return float(result.value) if result is not None else 1.0

    return screen

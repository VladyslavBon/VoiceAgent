"""Moderation: the same decisions the live guardrail uses, plus deterministic PII
detection/redaction. Offline/API use: whole texts, after the call or on demand."""

from typing import Any

from livekit.agents import llm
from pydantic import BaseModel

from voiceagent.decisions.checks import MODERATION, redact_pii

THRESHOLDS = {"prompt_injection": 0.5, "abusive": 0.7, "wants_human": 0.7, "off_topic": 0.7}


class ModerationResult(BaseModel):
    flagged: list[str]
    scores: dict[str, float]
    pii: list[str]
    redacted_text: str
    model: str
    errors: dict[str, str] = {}


async def moderate(text: str, model: llm.DecisionModel) -> ModerationResult:
    redacted, pii = redact_pii(text)
    # The model sees the redacted text: PII never leaves for a (possibly remote) model.
    resp = await model.evaluate(input=f"user: {redacted}", decisions=MODERATION)
    scores: dict[str, Any] = {k: r.value for k, r in resp.results.items()}
    flagged = [k for k, p in scores.items() if p >= THRESHOLDS[k]]
    if pii:
        flagged.append("pii")
    return ModerationResult(
        flagged=flagged,
        scores=scores,
        pii=pii,
        redacted_text=redacted,
        model=f"{resp.provider}/{resp.model}",
        errors=resp.errors,
    )

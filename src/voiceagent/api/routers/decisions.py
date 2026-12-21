"""Decision API and Moderation API."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from voiceagent.api.security import require_admin
from voiceagent.decisions.call_outcome import DecisionResult
from voiceagent.decisions.moderation import ModerationResult, moderate
from voiceagent.decisions.postcall import process_call

router = APIRouter(tags=["decisions"], dependencies=[Depends(require_admin)])


class DecisionOut(DecisionResult):
    webhook: dict[str, Any] | None = None


@router.post("/calls/{call_id}/decision", response_model=DecisionOut)
async def decide(call_id: uuid.UUID, request: Request, webhook: bool = False) -> DecisionOut:
    """(Re)compute the structured outcome of a call and store it in `calls.outcome`.
    The worker runs this automatically when a call ends; `webhook=true` re-sends it."""
    st = request.app.state
    try:
        result, delivery = await process_call(
            st.session_factory, call_id, st.decision_llms, send_webhook=webhook
        )
    except LookupError as e:
        raise HTTPException(404, str(e)) from e
    except RuntimeError as e:  # every model failed to produce valid JSON
        raise HTTPException(502, str(e)) from e
    return DecisionOut(**result.model_dump(), webhook=delivery.__dict__ if delivery else None)


class ModerationIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@router.post("/moderation", response_model=ModerationResult)
async def moderation(body: ModerationIn, request: Request) -> ModerationResult:
    """Toxicity / prompt injection / human request / off-topic scores (P from token
    logprobs) and PII redaction. The model only sees the redacted text."""
    return await moderate(body.text, request.app.state.decision_model)

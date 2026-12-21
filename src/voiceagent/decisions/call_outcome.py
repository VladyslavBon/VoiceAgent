"""Decision API: a structured, validated outcome for a finished call.

  1. The LLM reads the transcript and returns CallOutcome via structured output
     (LiveKit LLM `response_format=<Pydantic model>`, works for OpenRouter/Groq/Gemini).
  2. Invalid JSON / schema -> one repair attempt with the validation error, then the next
     provider in the chain.
  3. The model's claims are reconciled with ground truth from the database (appointments,
     callback requests, guardrail events): the DB wins, disagreements are listed in
     `conflicts`, and any conflict means `needs_human`.

The LLM is good at intent and summary; it is not trusted for facts it can't see.
"""

import uuid
from datetime import datetime
from typing import Any, Literal

from livekit.agents import ChatContext, llm
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from voiceagent.core.logging import get_logger
from voiceagent.db.models import Appointment, Call, CallbackRequest, CallEvent, CallTurn
from voiceagent.domain.enums import AppointmentStatus, CallEventType, Speaker

log = get_logger("voiceagent.decision")

Outcome = Literal["booked", "callback_requested", "information_only", "abandoned", "failed"]
Intent = Literal[
    "book", "price_question", "policy_question", "reschedule_or_cancel", "talk_to_human", "other"
]
NextAction = Literal["none", "send_confirmation", "front_desk_callback", "review_transcript"]


class CollectedFields(BaseModel):
    customer_name: str | None = None
    customer_phone: str | None = None
    service: str | None = None
    appointment_time: str | None = Field(None, description="ISO 8601 date-time, if booked")


class CallOutcome(BaseModel):
    outcome: Outcome
    intent: Intent
    collected_fields: CollectedFields
    next_action: NextAction
    needs_human: bool
    confidence: float = Field(ge=0, le=1, description="How sure you are about outcome")
    summary: str = Field(max_length=400, description="One or two sentences for the front desk")


class DecisionResult(BaseModel):
    decision: CallOutcome
    model: str
    attempts: int
    conflicts: list[str]
    verified_at: datetime


_INSTRUCTIONS = """\
You analyze a finished phone call between a beauty salon's voice receptionist (assistant)
and a caller (user). Fill in the requested JSON exactly. Use only what is in the
transcript; when a field was not said, use null. "booked" only if the assistant confirmed
a booking. "abandoned" if the caller left or went silent before their request was handled.
"""


def _transcript(turns: list[CallTurn]) -> str:
    who = {Speaker.USER: "user", Speaker.AGENT: "assistant"}
    return "\n".join(f"{who.get(t.speaker, 'system')}: {t.text}" for t in turns if t.text)


async def _ask(model: llm.LLM, transcript: str) -> tuple[CallOutcome | None, int, str]:
    ctx = ChatContext()
    ctx.add_message(role="system", content=_INSTRUCTIONS)
    ctx.add_message(role="user", content=f"Transcript:\n{transcript}")
    error = ""
    for attempt in (1, 2):
        stream = model.chat(chat_ctx=ctx, response_format=CallOutcome)  # type: ignore[call-arg]
        text = (await stream.collect()).text
        try:
            return CallOutcome.model_validate_json(text), attempt, ""
        except ValidationError as e:
            error = str(e)[:500]
            log.warning("decision_invalid_json", model=model.model, attempt=attempt)
            ctx.add_message(role="assistant", content=text)
            ctx.add_message(
                role="user",
                content=f"That JSON is invalid:\n{error}\nReturn corrected JSON only.",
            )
    return None, 2, error


async def _ground_truth(db: AsyncSession, call_id: uuid.UUID) -> dict[str, Any]:
    appts = (
        (
            await db.execute(
                select(Appointment).where(
                    Appointment.call_id == call_id, Appointment.status == AppointmentStatus.BOOKED
                )
            )
        )
        .scalars()
        .all()
    )
    callbacks = (
        (await db.execute(select(CallbackRequest).where(CallbackRequest.call_id == call_id)))
        .scalars()
        .all()
    )
    guardrails = (
        (
            await db.execute(
                select(CallEvent.payload).where(
                    CallEvent.call_id == call_id, CallEvent.type == CallEventType.GUARDRAIL
                )
            )
        )
        .scalars()
        .all()
    )
    return {"appointments": appts, "callbacks": callbacks, "guardrails": guardrails}


def reconcile(d: CallOutcome, truth: dict[str, Any]) -> tuple[CallOutcome, list[str]]:
    d = d.model_copy(deep=True)
    conflicts: list[str] = []
    appts: list[Appointment] = truth["appointments"]
    callbacks: list[CallbackRequest] = truth["callbacks"]
    if appts:
        a = appts[-1]
        if d.outcome != "booked":
            conflicts.append(f"model said {d.outcome!r}, but an appointment exists")
        d.outcome = "booked"
        f = d.collected_fields
        for field, real in (
            ("customer_name", a.customer_name),
            ("customer_phone", a.customer_phone),
            ("service", a.service_key),
            ("appointment_time", a.starts_at.isoformat()),
        ):
            said = getattr(f, field)
            if said and field in ("customer_name", "customer_phone") and said != real:
                conflicts.append(f"{field}: model {said!r} vs booked {real!r}")
            setattr(f, field, real)
        if d.next_action == "none":
            d.next_action = "send_confirmation"
    elif d.outcome == "booked":
        conflicts.append("model said 'booked', but no appointment exists")
        d.outcome = "callback_requested" if callbacks else "information_only"
    if callbacks and d.outcome != "booked":
        d.outcome = "callback_requested"
        d.next_action = "front_desk_callback"
    if any(g.get("action") in ("hang_up", "block_warn") for g in truth["guardrails"]):
        conflicts.append("abusive caller flagged by guardrail")
    if conflicts:
        d.needs_human = True
        d.next_action = "review_transcript" if d.next_action == "none" else d.next_action
        d.confidence = min(d.confidence, 0.5)
    return d, conflicts


async def decide_call(
    db: AsyncSession, call_id: uuid.UUID, models: list[llm.LLM]
) -> DecisionResult:
    call = await db.get(Call, call_id)
    if call is None:
        raise LookupError(f"call {call_id} not found")
    turns = (
        (
            await db.execute(
                select(CallTurn).where(CallTurn.call_id == call_id).order_by(CallTurn.seq)
            )
        )
        .scalars()
        .all()
    )
    transcript = _transcript(list(turns))
    truth = await _ground_truth(db, call_id)

    decision: CallOutcome | None = None
    used, attempts, last_error = "", 0, "no model"
    if not any(t.speaker == Speaker.USER for t in turns):
        decision = CallOutcome(
            outcome="abandoned", intent="other", collected_fields=CollectedFields(),
            next_action="none", needs_human=False, confidence=1.0,
            summary="The caller did not say anything.",
        )  # fmt: skip
        used = "rule:no_user_speech"
    for model in models if decision is None else []:
        try:
            decision, n, last_error = await _ask(model, transcript)
        except Exception as e:  # provider down / quota: try the next one
            log.warning("decision_provider_failed", model=model.model, error=str(e)[:200])
            last_error, n = str(e)[:200], 1
        attempts += n
        if decision:
            used = f"{model.provider}/{model.model}"
            break
    if decision is None:
        raise RuntimeError(f"no model produced a valid decision: {last_error}")

    final, conflicts = reconcile(decision, truth)
    result = DecisionResult(
        decision=final,
        model=used,
        attempts=attempts,
        conflicts=conflicts,
        verified_at=datetime.now().astimezone(),
    )
    call.outcome = result.model_dump(mode="json")
    await db.commit()
    return result

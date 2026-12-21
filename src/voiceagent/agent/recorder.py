"""Persists a live call (turns, events, final status) to Postgres.

Session callbacks are synchronous and run on the audio event loop, so they only enqueue;
a single background task does the DB writes in order. Slow DB never delays speech.
"""

import asyncio
import contextlib
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from livekit.agents import (
    AgentFalseInterruptionEvent,
    AgentSession,
    ChatMessage,
    CloseEvent,
    ConversationItemAddedEvent,
    ErrorEvent,
    FunctionToolsExecutedEvent,
    SessionUsageUpdatedEvent,
    UserStateChangedEvent,
)
from livekit.agents.inference import OverlappingSpeechEvent
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from voiceagent.core.logging import get_logger
from voiceagent.core.pii import redact_pii
from voiceagent.db.models import Call, CallEvent, CallTurn
from voiceagent.domain.enums import CallEventType, CallStatus, Speaker
from voiceagent.observability import metrics as prom
from voiceagent.observability.pricing import call_cost

log = get_logger("voiceagent.recorder")

_ROLE_TO_SPEAKER = {"user": Speaker.USER, "assistant": Speaker.AGENT}


def _ts(epoch: float | None) -> datetime:
    return datetime.fromtimestamp(epoch, UTC) if epoch else datetime.now(UTC)


def turn_from_message(call_id: uuid.UUID, seq: int, msg: ChatMessage) -> CallTurn | None:
    speaker = _ROLE_TO_SPEAKER.get(msg.role)
    # Stored transcripts are masked (phones, emails, cards): the raw phone lives only where
    # the business needs it (the appointment row). The live session keeps the raw text.
    text, _ = redact_pii((msg.text_content or "").strip())
    if speaker is None or not text:
        return None
    m = msg.metrics or {}
    e2e = m.get("e2e_latency")
    return CallTurn(
        call_id=call_id,
        seq=seq,
        speaker=speaker,
        text=text,
        interrupted=msg.interrupted,
        started_at=_ts(m.get("started_speaking_at") or msg.created_at),
        response_latency_ms=round(e2e * 1000) if e2e is not None else None,
    )


def _latency_payload(msg: ChatMessage) -> dict[str, Any]:
    keep = (
        "transcription_delay",
        "end_of_turn_delay",
        "llm_node_ttft",
        "llm_node_ttfs",
        "tts_node_ttfb",
        "e2e_latency",
    )
    m = msg.metrics or {}
    return {"role": msg.role, **{k: round(m[k], 4) for k in keep if k in m}}  # type: ignore[literal-required]


@dataclass
class CallRecorder:
    call_id: uuid.UUID
    session_factory: async_sessionmaker[AsyncSession]
    _queue: asyncio.Queue[Any] = field(default_factory=asyncio.Queue)
    _seq: int = 0
    _task: asyncio.Task[None] | None = None
    _last_usage: dict[str, Any] = field(default_factory=dict)
    _end_reason: str | None = None

    def attach(
        self, session: AgentSession[Any], *, profile: str | None = None, llm: str | None = None
    ) -> None:
        self._task = asyncio.create_task(self._writer(), name=f"recorder-{self.call_id}")
        if profile or llm:
            self._event(CallEventType.STATE_CHANGE, {"profile": profile, "llm": llm})
        session.on("conversation_item_added", self._on_item)
        session.on("agent_false_interruption", self._on_false_interruption)
        session.on("overlapping_speech", self._on_overlap)
        session.on("user_state_changed", self._on_user_state)
        session.on("function_tools_executed", self._on_tools)
        session.on("session_usage_updated", self._on_usage)
        session.on("error", self._on_error)
        session.on("close", self._on_close)

    def watch_providers(self, *components: Any) -> None:
        """Record provider failovers from LiveKit FallbackAdapters (llm/stt/tts)."""
        for comp in components:
            for kind in ("llm", "stt", "tts"):
                if type(comp).__name__ == "FallbackAdapter" and type(comp).__module__.endswith(
                    f"{kind}.fallback_adapter"
                ):
                    comp.on(
                        f"{kind}_availability_changed",
                        lambda ev, kind=kind: self._on_availability(kind, ev),
                    )

    def _on_availability(self, kind: str, ev: Any) -> None:
        prom.FALLBACKS.labels(kind, str(ev.available).lower()).inc()
        inner = getattr(ev, kind)
        self._event(
            CallEventType.PROVIDER_FALLBACK,
            {
                "kind": kind,
                "provider": f"{inner.provider}/{inner.model}",
                "available": ev.available,
            },
        )

    def _on_error(self, ev: ErrorEvent) -> None:
        err = ev.error
        self._event(
            CallEventType.ERROR,
            {
                "source": type(ev.source).__name__,
                "recoverable": getattr(err, "recoverable", None),
                "error": str(getattr(err, "error", err))[:300],
            },
        )

    def set_end_reason(self, reason: str) -> None:
        """Precise reason (agent_end_call, user_silent, max_duration) beats the generic
        CloseEvent reason. First one wins."""
        self._end_reason = self._end_reason or reason

    # --- session callbacks (sync, must be cheap) ---------------------------------------
    def _on_item(self, ev: ConversationItemAddedEvent) -> None:
        if not isinstance(ev.item, ChatMessage):
            return
        self._seq += 1
        turn = turn_from_message(self.call_id, self._seq, ev.item)
        if turn is None:
            self._seq -= 1
            return
        self._queue.put_nowait(turn)
        if ev.item.metrics:
            self._event(CallEventType.METRICS, _latency_payload(ev.item))
            prom.observe_turn(dict(ev.item.metrics))  # type: ignore[arg-type]
        if ev.item.interrupted:
            self._event(CallEventType.INTERRUPTION, {"seq": self._seq})

    def _on_false_interruption(self, ev: AgentFalseInterruptionEvent) -> None:
        self._event(CallEventType.INTERRUPTION, {"false": True, "resumed": ev.resumed})

    def _on_overlap(self, ev: OverlappingSpeechEvent) -> None:
        # User spoke while the agent was speaking: barge-in or backchannel.
        self._event(
            CallEventType.INTERRUPTION,
            {
                "overlap": True,
                "is_interruption": ev.is_interruption,
                "agent_ended": ev.agent_ended,
                "duration_s": round(ev.total_duration, 3) if ev.total_duration else None,
                "detection_delay_s": round(ev.detection_delay, 3) if ev.detection_delay else None,
            },
        )

    def _on_user_state(self, ev: UserStateChangedEvent) -> None:
        if ev.new_state == "away":
            self._event(CallEventType.STATE_CHANGE, {"user_state": "away"})

    def _on_tools(self, ev: FunctionToolsExecutedEvent) -> None:
        for call in ev.function_calls:
            self._event(CallEventType.TOOL_CALL, {"name": call.name, "arguments": call.arguments})

    def _on_usage(self, ev: SessionUsageUpdatedEvent) -> None:
        self._last_usage = {
            "model_usage": [u.model_dump(mode="json") for u in ev.usage.model_usage]
        }

    def _on_close(self, ev: CloseEvent) -> None:
        cost = None
        if self._last_usage:
            cost = call_cost(self._last_usage["model_usage"])
            self._event(CallEventType.METRICS, {"usage": self._last_usage, "cost": cost})
            for item in cost["items"]:
                prom.CALL_COST.labels(item["kind"]).inc(item["usd"])
        failed = ev.error is not None
        if failed:
            self._event(CallEventType.ERROR, {"error": str(ev.error)[:500]})
        status = CallStatus.FAILED if failed else CallStatus.COMPLETED
        end_reason = self._end_reason or str(
            ev.reason.value if hasattr(ev.reason, "value") else ev.reason
        )
        prom.CALLS.labels(status.value, end_reason).inc()
        self._queue.put_nowait(
            {
                "status": status,
                "ended_at": datetime.now(UTC),
                "end_reason": end_reason,
                **({"cost_usd": cost["total_usd"]} if cost else {}),
            }
        )
        self._queue.put_nowait(None)

    def record(self, type_: CallEventType, payload: dict[str, Any]) -> None:
        """Public hook for other components (tools, guardrails) to log a call event."""
        if type_ is CallEventType.GUARDRAIL and payload.get("action"):
            prom.GUARDRAIL_ACTIONS.labels(payload["action"]).inc()
        self._event(type_, payload)

    def _event(self, type_: CallEventType, payload: dict[str, Any]) -> None:
        self._queue.put_nowait(CallEvent(call_id=self.call_id, type=type_, payload=payload))

    # --- writer --------------------------------------------------------------------------
    async def mark_started(self) -> None:
        await self._update_call(status=CallStatus.IN_PROGRESS, started_at=datetime.now(UTC))

    async def mark_failed(self, reason: str, error: BaseException) -> None:
        """For failures before the session starts (no session events will fire)."""
        await self._update_call(
            status=CallStatus.FAILED, ended_at=datetime.now(UTC), end_reason=reason
        )
        async with self.session_factory() as s:
            s.add(
                CallEvent(
                    call_id=self.call_id,
                    type=CallEventType.ERROR,
                    payload={"error": f"{type(error).__name__}: {error}"[:500]},
                )
            )
            await s.commit()

    async def _update_call(self, **values: Any) -> None:
        async with self.session_factory() as s:
            await s.execute(update(Call).where(Call.id == self.call_id).values(**values))
            await s.commit()

    async def _writer(self) -> None:
        while (item := await self._queue.get()) is not None:
            try:
                if isinstance(item, dict):
                    await self._update_call(**item)
                else:
                    async with self.session_factory() as s:
                        s.add(item)
                        await s.commit()
            except Exception:  # never let persistence kill the call
                log.exception("recorder_write_failed", call_id=str(self.call_id))

    async def aclose(self, drain_timeout_s: float = 5.0) -> None:
        """Drain pending writes (called from the job shutdown callback)."""
        if self._task is None:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(self._task), drain_timeout_s)
        if not self._task.done():
            self._task.cancel()

from enum import StrEnum


class CallDirection(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class CallStatus(StrEnum):
    QUEUED = "queued"
    RINGING = "ringing"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    NO_ANSWER = "no_answer"
    VOICEMAIL = "voicemail"
    TRANSFERRED = "transferred"


class Speaker(StrEnum):
    USER = "user"
    AGENT = "agent"
    SYSTEM = "system"


class CallEventType(StrEnum):
    """Non-speech events on the call timeline (interruptions, tool calls, metrics...)."""

    STATE_CHANGE = "state_change"
    INTERRUPTION = "interruption"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    METRICS = "metrics"
    PROVIDER_FALLBACK = "provider_fallback"
    GUARDRAIL = "guardrail"
    HANDOFF = "handoff"
    ERROR = "error"


class AppointmentStatus(StrEnum):
    BOOKED = "booked"
    CANCELLED = "cancelled"

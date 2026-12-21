"""OpenTelemetry traces -> Langfuse (or any OTLP backend).

LiveKit Agents already emits spans for every turn (user turn, LLM request with prompt,
tokens and TTFT, tool calls, TTS); we only give it a tracer provider with an OTLP
exporter. Plain OTLP instead of the Langfuse SDK: no extra dependency, and switching to a
self-hosted Langfuse or another backend (Phoenix, Jaeger) is a URL change.

One provider per process. On Windows the worker runs calls as threads of one process, so
per-call metadata can't live on the provider: the call id rides in a contextvar and a
span processor stamps it on every span as `langfuse.session.id` (one Langfuse session per
call, one per eval run).
"""

import base64
import contextvars
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from livekit.agents.telemetry import set_tracer_provider
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from voiceagent.core.config import Settings
from voiceagent.core.logging import get_logger

log = get_logger(__name__)

_session_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "langfuse_session_id", default=None
)
_provider: TracerProvider | None = None
_lock = threading.Lock()


class _SessionIdProcessor(SpanProcessor):
    def on_start(self, span: Span, parent_context: otel_context.Context | None = None) -> None:
        sid = _session_id.get()
        if sid:
            span.set_attribute("langfuse.session.id", sid)


def setup_tracing(settings: Settings, service: str) -> TracerProvider | None:
    """Idempotent. Returns None (tracing off) when Langfuse keys are not configured."""
    global _provider
    with _lock:
        if _provider is not None:
            return _provider
        if not (settings.langfuse_public_key and settings.langfuse_secret_key):
            log.info("tracing_disabled", reason="LANGFUSE_PUBLIC_KEY/SECRET_KEY not set")
            return None
        auth = base64.b64encode(
            f"{settings.langfuse_public_key}:"
            f"{settings.langfuse_secret_key.get_secret_value()}".encode()
        ).decode()
        exporter = OTLPSpanExporter(
            endpoint=settings.langfuse_host.rstrip("/") + "/api/public/otel/v1/traces",
            headers={"Authorization": f"Basic {auth}", "x-langfuse-ingestion-version": "4"},
        )
        provider = TracerProvider(resource=Resource.create({"service.name": service}))
        provider.add_span_processor(_SessionIdProcessor())
        provider.add_span_processor(BatchSpanProcessor(exporter))
        # allow_pii: whether conversation text (turns, prompts, tool args) goes into spans.
        # Our PII masking covers the DB and logs only; traces are governed by this flag.
        set_tracer_provider(provider, allow_pii=settings.tracing_allow_pii)
        _provider = provider
        log.info("tracing_enabled", host=settings.langfuse_host, pii=settings.tracing_allow_pii)
        return provider


@contextmanager
def session_scope(session_id: str) -> Iterator[None]:
    """Spans started inside (and in tasks created inside) belong to this session."""
    token = _session_id.set(session_id)
    try:
        yield
    finally:
        _session_id.reset(token)


def bind_session(session_id: str) -> None:
    """For a job's entrypoint: the rest of this task (and tasks it creates) is the call."""
    _session_id.set(session_id)


def tracer() -> trace.Tracer:
    """Tracer for our own spans (post-call decision, evals). A no-op when tracing is off."""
    return (_provider or trace.NoOpTracerProvider()).get_tracer("voiceagent")


def flush(timeout_ms: int = 5000) -> None:
    if _provider is not None:
        _provider.force_flush(timeout_ms)

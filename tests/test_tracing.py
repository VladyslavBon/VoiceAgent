import asyncio

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from voiceagent.observability.tracing import _SessionIdProcessor, bind_session, session_scope


def _provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    p = TracerProvider()
    p.add_span_processor(_SessionIdProcessor())
    p.add_span_processor(SimpleSpanProcessor(exporter))
    return p, exporter


def _sessions(exporter: InMemorySpanExporter) -> dict[str, object]:
    return {
        s.name: (s.attributes or {}).get("langfuse.session.id")
        for s in exporter.get_finished_spans()
    }


async def test_concurrent_calls_get_their_own_session() -> None:
    """Two calls in one process (Windows runs jobs as threads/tasks): no cross-talk."""
    provider, exporter = _provider()
    tracer = provider.get_tracer("t")

    async def call(cid: str) -> None:
        bind_session(cid)

        async def tool() -> None:  # a task created inside the call inherits its id
            with tracer.start_as_current_span(f"tool-{cid}"):
                await asyncio.sleep(0.01)

        with tracer.start_as_current_span(f"turn-{cid}"):
            await asyncio.create_task(tool())

    await asyncio.gather(asyncio.create_task(call("A")), asyncio.create_task(call("B")))
    with tracer.start_as_current_span("outside"):
        pass
    with session_scope("eval-run"), tracer.start_as_current_span("scoped"):
        pass
    assert _sessions(exporter) == {
        "tool-A": "A", "turn-A": "A", "tool-B": "B", "turn-B": "B",
        "outside": None, "scoped": "eval-run",
    }  # fmt: skip

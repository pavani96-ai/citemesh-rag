"""A streamed model call's trace span must cover the whole stream, not just its start."""

import time

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.observability import tracing

PAUSE_S = 0.2


def lasted(scope: str, got_pieces: bool = True) -> float:
    """End a span of this scope after PAUSE_S, stamped with the time it started, as the
    LlamaIndex instrumentor ends a streamed Gemini call; return the exported duration.
    It marks a span whose stream delivered text with a first-token event."""
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(tracing.StreamEndProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    span = provider.get_tracer(scope).start_span("GoogleGenAI.astream_chat")
    returned = time.time_ns()
    if got_pieces:
        span.add_event("First Token Stream Event")
    time.sleep(PAUSE_S)
    span.end(end_time=returned)
    (ended,) = exporter.get_finished_spans()
    return (ended.end_time - ended.start_time) / 1e9


def test_a_streamed_model_call_lasts_as_long_as_its_stream() -> None:
    """Only the instrumentor's spans are changed: another span keeps the end it was given."""
    assert lasted("openinference.instrumentation.llama_index") >= PAUSE_S
    assert lasted("agents.supervisor.research") < PAUSE_S


def test_an_unused_stream_span_is_not_stretched() -> None:
    """The instrumentor also opens a span that no stream feeds and closes it 60 s later."""
    assert lasted("openinference.instrumentation.llama_index", got_pieces=False) < PAUSE_S

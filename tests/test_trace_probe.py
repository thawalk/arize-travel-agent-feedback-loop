import pytest
from openinference.semconv.trace import SpanAttributes as Attr

import trace_probe


def test_one_turn_is_agent_root_with_llm_and_tool_children():
    trace_id, root_span_id, finished = trace_probe.run_offline()
    spans = {s.attributes[Attr.OPENINFERENCE_SPAN_KIND]: s for s in finished}
    assert set(spans) == {"AGENT", "LLM", "TOOL"}
    root = spans["AGENT"]
    assert root.parent is None
    assert (trace_id, root_span_id) == (
        format(root.context.trace_id, "032x"),
        format(root.context.span_id, "016x"),
    )
    for kind in ("LLM", "TOOL"):
        assert spans[kind].parent.span_id == root.context.span_id
        assert spans[kind].context.trace_id == root.context.trace_id
    assert {s.attributes[Attr.SESSION_ID] for s in spans.values()} == {trace_probe.SESSION_ID}
    assert spans["TOOL"].attributes[Attr.TOOL_NAME] == "search_flights"
    # Content-free: no message or tool payloads on any span.
    for span in spans.values():
        assert Attr.INPUT_VALUE not in span.attributes
        assert Attr.OUTPUT_VALUE not in span.attributes


def test_live_refuses_without_credentials(monkeypatch, capsys):
    for name in trace_probe.LIVE_ENV:
        monkeypatch.delenv(name, raising=False)
    assert trace_probe.main(["--live"]) == 2
    assert "ARIZE_SPACE_ID, ARIZE_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize("flag, expected", [([], "HTTP"), (["--transport", "grpc"], "GRPC")])
def test_live_transport_reaches_register(monkeypatch, flag, expected):
    from arize.otel import Endpoint, Transport
    from openinference.instrumentation import TracerProvider

    seen = {}

    def fake_register(**kwargs):
        seen.update(kwargs)
        return TracerProvider()

    monkeypatch.setattr("arize.otel.register", fake_register)
    for name in trace_probe.LIVE_ENV:
        monkeypatch.setenv(name, "dummy")
    assert trace_probe.main(["--live", *flag]) == 3
    assert seen["transport"] is Transport[expected]
    assert seen["endpoint"] is Endpoint.ARIZE


def test_live_never_reports_success_from_flush(monkeypatch, capsys):
    # SimpleSpanProcessor ignores export results, so a flush "succeeds" even when
    # every export fails. The probe must not turn that into a pass.
    from openinference.instrumentation import TracerProvider
    from opentelemetry.sdk.trace.export import (
        SimpleSpanProcessor,
        SpanExporter,
        SpanExportResult,
    )

    class FailingExporter(SpanExporter):
        def export(self, spans):
            return SpanExportResult.FAILURE

    def fake_register(**kwargs):
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(FailingExporter()))
        return provider

    monkeypatch.setattr("arize.otel.register", fake_register)
    for name in trace_probe.LIVE_ENV:
        monkeypatch.setenv(name, "dummy")
    assert trace_probe.main(["--live"]) == 3
    out = capsys.readouterr().out
    assert "delivery UNVERIFIED" in out
    assert "--trace-id " in out

"""Trace-shape probe: one synthetic agent turn as OpenInference spans.

Emits an AGENT root span with an LLM child and a TOOL child. The session id is
set once with using_session and propagates to every span, the way a real turn
will be wrapped. Attributes are synthetic constants with no user content and no
model is called.

Default: in-memory exporter, prints the span tree, no network.
--live:  sends the same synthetic spans to Arize AX through the official
         arize.otel.register, which reads ARIZE_SPACE_ID and ARIZE_API_KEY from
         the environment. Never prints their values. A successful flush only
         means the queue drained, not that Arize accepted the spans (the SDK
         span processor drops exporter failures), so --live prints the trace id
         to read back with the ax CLI and exits 3, "sent, delivery unverified".

Exit codes: 0 offline ok, 1 flush timed out, 2 missing env vars,
            3 sent, delivery unverified until ax readback.

Usage:
    uv run python scripts/trace_probe.py
    uv run python scripts/trace_probe.py --live --project travel-agent-probe
"""

import argparse
import os
import sys

from openinference.instrumentation import TracerProvider, using_session
from openinference.semconv.trace import OpenInferenceSpanKindValues as Kind
from openinference.semconv.trace import SpanAttributes as Attr
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

SESSION_ID = "probe-session-0001"
MODEL_LABEL = "claude-haiku-4-5"  # label only, matches agent/config.py default
TOOL = "search_flights"
LIVE_ENV = ("ARIZE_SPACE_ID", "ARIZE_API_KEY")


def emit_turn(tracer) -> tuple[str, str]:
    """Emit one turn and return its (trace_id, root span_id) as hex strings."""
    with (
        using_session(SESSION_ID),
        tracer.start_as_current_span(
            "agent.turn", attributes={Attr.OPENINFERENCE_SPAN_KIND: Kind.AGENT.value}
        ) as root,
    ):
        with tracer.start_as_current_span(
            "llm.messages.create",
            attributes={
                Attr.OPENINFERENCE_SPAN_KIND: Kind.LLM.value,
                Attr.LLM_MODEL_NAME: MODEL_LABEL,
            },
        ):
            pass
        with tracer.start_as_current_span(
            TOOL,
            attributes={
                Attr.OPENINFERENCE_SPAN_KIND: Kind.TOOL.value,
                Attr.TOOL_NAME: TOOL,
            },
        ):
            pass
    ctx = root.get_span_context()
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


def run_offline() -> tuple[str, str, list]:
    exporter = InMemorySpanExporter()
    # Same provider class arize.otel.register builds on, so context attributes apply.
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace_id, root_span_id = emit_turn(provider.get_tracer(__name__))
    provider.shutdown()
    return trace_id, root_span_id, list(exporter.get_finished_spans())


def run_live(project: str, transport: str = "http") -> int:
    missing = [name for name in LIVE_ENV if not os.getenv(name)]
    if missing:
        print(f"--live needs these env vars set: {', '.join(missing)}", file=sys.stderr)
        return 2
    from arize.otel import Endpoint, Transport, register

    # OTLP/HTTP is the default: the SDK's gRPC default fails behind TLS-intercepting
    # proxies. TLS verification stays on, so the CA bundle in use must trust the chain.
    provider = register(
        project_name=project,
        endpoint=Endpoint.ARIZE,
        transport=Transport.HTTP if transport == "http" else Transport.GRPC,
        batch=False,
        set_global_tracer_provider=False,
        verbose=False,
    )
    trace_id, root_span_id = emit_turn(provider.get_tracer(__name__))
    drained = provider.force_flush()
    provider.shutdown()
    print(f"trace_id={trace_id} root_span_id={root_span_id} project={project}")
    if not drained:
        print("FLUSH TIMED OUT: spans may not have been sent", file=sys.stderr)
        return 1
    print(
        "delivery UNVERIFIED: expect 3 spans (AGENT, LLM, TOOL) with "
        f"session.id={SESSION_ID}. Read back with:\n"
        f'  ax spans export {project} --space "$ARIZE_SPACE_ID" '
        f"--trace-id {trace_id} --stdout"
    )
    return 3


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="export to Arize AX (opt-in)")
    parser.add_argument("--project", default="travel-agent-probe")
    parser.add_argument("--transport", choices=["http", "grpc"], default="http")
    args = parser.parse_args(argv)
    if args.live:
        return run_live(args.project, args.transport)
    trace_id, root_span_id, spans = run_offline()
    print(f"trace_id={trace_id} root_span_id={root_span_id}")
    for span in spans:
        parent = "root" if span.parent is None else "child"
        kind = span.attributes[Attr.OPENINFERENCE_SPAN_KIND]
        print(f"{kind:<5} {parent:<5} {span.name:<20} session={span.attributes[Attr.SESSION_ID]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

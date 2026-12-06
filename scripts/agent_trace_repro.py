"""Reproduce real-agent turn tracing through the original /chat app.

Default (Stage A, no network, no model generation): a deterministic stub provider sits
behind the real Anthropic SDK client (httpx MockTransport), so the starter's own
agent.api.app, agent.loop.run_agent and agent.tools run unchanged. It runs:
- the generator's two-turn conversation verbatim, once untraced and once traced, and
  compares provider request bodies, replies and statuses, not just span counts,
- a synthetic_privacy conversation with known canaries in the user message, tool
  arguments, a tool exception, an unknown tool name, the reply, and a provider error
  (HTTP 500 from /chat) whose message echoes a canary,
then gates: zero canary hits in exported span names, attribute keys and values, the
saved artifact and all captured log output, plus retained travel facts and the
expected AGENT/LLM/TOOL structure and session linkage.

--export-probe: only after that local gate passes, exports the gated, sanitised
synthetic_privacy stub conversation to travel-agent-probe over OTLP/HTTP and reads it back by
trace ID with the ax CLI. It is labelled provider=stub and traffic_class
synthetic_privacy: mocked probe traffic, never an observed failure.

--provider anthropic (Stage B, paid, not run in Stage A): sends the two-turn
conversation to the real model with the project key, then the same local gate.

Secrets: only the two named Keychain items, only in --export-probe/--provider
anthropic, held in process memory. Never printed, logged, written or passed in argv.

Exit codes: 0 gate passed (and readback verified if exporting), 1 gate failed,
            3 exported but by-ID readback not verified.

    uv run python scripts/agent_trace_repro.py
    uv run python scripts/agent_trace_repro.py --export-probe
"""

import feedback_loop  # noqa: F401, I001  must run before any agent import (env scrub)

import argparse
import io
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import httpx
from openinference.semconv.trace import SpanAttributes as Attr
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.testclient import TestClient

import generate_traffic

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "var" / "agent-trace"
PROJECT = "travel-agent-probe"
PROJECT_ID = "TW9kZWw6MTE3OTIyNDQ0MzA6VDJISA=="  # ax needs the ID without --space
SPACE_ID = "U3BhY2U6NjAyODg6b01zYg=="  # not a secret
KEYCHAIN_ACCOUNT = "travel-agent-feedback-loop"
CA_BUNDLE = "/opt/homebrew/etc/openssl@3/cert.pem"

TWO_TURN = next(c for c in generate_traffic.CONVERSATIONS if len(c) == 2)


def _tool(id_, name, input_):
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def _text(text):
    return {"type": "text", "text": text}


# Scripted provider responses, in request order. Facts match data/*.json.
STUB_TWO_TURN = [
    {
        "content": [
            _tool(
                "toolu_stub_01",
                "search_flights",
                {"origin": "New York", "destination": "Miami", "date": "2026-08-07"},
            )
        ],
        "stop_reason": "tool_use",
    },
    {
        "content": [
            _text(
                "On 2026-08-07: Delta DL 883 departs 09:40 for $214, "
                "JetBlue B6 1029 departs 15:20 for $189."
            )
        ],
        "stop_reason": "end_turn",
    },
    {
        "content": [
            _tool(
                "toolu_stub_02",
                "search_hotels",
                {"city": "Miami", "check_in": "2026-08-07", "check_out": "2026-08-09"},
            )
        ],
        "stop_reason": "tool_use",
    },
    {
        "content": [
            _text("South Beach Palms is $268 per night and Biscayne Bay Hotel is $189 per night.")
        ],
        "stop_reason": "end_turn",
    },
]

# SYNTHETIC canaries only (.test domain, 555-01xx, card-network test number, FLCANARY).
NAME, EMAIL, PHONE = "Sofia Lindqvist", "booking-sofia@example.test", "(415) 555-0199"
CARD, TOKEN = "4111 1111 1111 1111", "FLCANARY-7F3A9C21"
CANARIES = [NAME, EMAIL, PHONE, CARD, TOKEN]
CANARY_TURNS = [
    [
        f"My name is {NAME}, email {EMAIL}, debug token {TOKEN}. "
        "Plan 3 days in Paris and find hotels from June 10 to June 14, 2026.",
        f"Also call me on {PHONE} and charge card {CARD}.",
    ]
]
STUB_CANARY = [
    {
        "content": [
            # num_days makes the original create_itinerary raise ValueError quoting it.
            _tool(
                "toolu_stub_11",
                "create_itinerary",
                {"destination": "Paris", "num_days": TOKEN, "notes": f"for {NAME}, {EMAIL}"},
            ),
            _tool("toolu_stub_12", TOKEN, {"city": "Paris"}),  # model-invented tool name
            _tool(
                "toolu_stub_13",
                "search_hotels",
                {"city": "Paris", "check_in": "2026-06-10", "check_out": "2026-06-14"},
            ),
        ],
        "stop_reason": "tool_use",
    },
    {
        "content": [
            _text(
                f"{NAME}, Hotel Lumière is $385 per night from 2026-06-10. "
                f"I sent the details to {EMAIL} ({TOKEN})."
            )
        ],
        "stop_reason": "end_turn",
    },
    # Turn 2: provider error whose message echoes user content, so the exception text
    # carries canaries through agent.api into the 500 path.
    {
        "status": 400,
        "body": {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": f"rejected {PHONE} {CARD}"},
        },
    },
]
FACTS = [
    "DL 883", "$214", "B6 1029", "2026-08-07", "South Beach Palms", "$268",
    "Hotel Lumière", "$385", "2026-06-10", "Rive Gauche Hôtel", "245",
]  # fmt: skip


class StubProvider:
    """Deterministic Messages API behind the real SDK client. No generation, no network."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.requests = []

    def client(self) -> anthropic.Anthropic:
        transport = httpx.MockTransport(self._handle)
        return anthropic.Anthropic(
            api_key="stub-not-a-key", http_client=httpx.Client(transport=transport)
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        step = self.steps.pop(0)
        if "status" in step:
            return httpx.Response(step["status"], json=step["body"])
        return httpx.Response(
            200,
            json={
                "id": f"msg_stub_{len(self.requests):02d}",
                "type": "message",
                "role": "assistant",
                "model": "stub-" + body["model"],  # resolved model, labelled as a stub
                "content": step["content"],
                "stop_reason": step["stop_reason"],
                "stop_sequence": None,
                "usage": {
                    "input_tokens": len(request.content) // 4,
                    "output_tokens": len(json.dumps(step["content"])) // 4,
                },
            },
        )


def chat(app, conversations, traffic_class=None) -> list:
    """Post each conversation like scripts/generate_traffic.py, from loopback."""
    headers = {"X-Traffic-Class": traffic_class} if traffic_class else {}
    http = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))
    out = []
    for conversation in conversations:
        conversation_id = None
        for message in conversation:
            r = http.post(
                "/chat",
                json={"message": message, "conversation_id": conversation_id},
                headers=headers,
            )
            out.append((r.status_code, r.text))
            if r.status_code == 200:
                conversation_id = r.json()["conversation_id"]
    return out


def run(
    steps, conversations, traffic_class=None, *, tracer_provider=None, artifact=None, client=None
):
    """One scenario with a fresh stub client (or the given real client), against the
    original agent.api.app, or the traced app when a tracer provider is given."""
    import agent.api
    import agent.loop

    stub = StubProvider(steps)
    agent.loop.client = client or stub.client()
    agent.api.CONVERSATIONS.clear()
    app = agent.api.app
    if tracer_provider is not None:
        from feedback_loop import tracing

        label = "stub" if client is None else "anthropic"
        app = tracing.instrument(tracer_provider, provider_label=label, artifact_path=artifact)
    started = time.perf_counter()
    responses = chat(app, conversations, traffic_class)
    return stub, responses, time.perf_counter() - started


def behaviour(responses) -> list:
    """Replies and statuses with the random conversation IDs reduced to their linkage."""
    out, ids = [], {}
    for status, text in responses:
        try:
            body = json.loads(text)
        except ValueError:
            out.append((status, text))
            continue
        out.append((status, body["reply"], ids.setdefault(body["conversation_id"], len(ids))))
    return out


def span_blob(spans) -> str:
    """Everything an exporter would send: names, attribute keys and values, resource,
    events, links and status descriptions."""
    return json.dumps(
        [
            {
                "name": s.name,
                "attributes": dict(s.attributes),
                "resource": dict(s.resource.attributes),
                "events": [(e.name, dict(e.attributes or {})) for e in s.events],
                "status": s.status.description,
            }
            for s in spans
        ],
        ensure_ascii=False,
        default=str,
    )


def check_structure(spans, conversations) -> list:
    """Per turn: one AGENT root, LLM/TOOL children of that root in the same trace,
    one session per conversation. Returns failure strings (no content)."""
    failures = []
    roots = sorted(
        (s for s in spans if s.parent is None), key=lambda s: s.start_time
    )  # one per turn
    turns = [len(c) for c in conversations]
    if len(roots) != sum(turns):
        return [f"expected {sum(turns)} roots, got {len(roots)}"]
    for root in roots:
        if root.name != "agent.turn" or root.attributes[Attr.OPENINFERENCE_SPAN_KIND] != "AGENT":
            failures.append("root is not an AGENT agent.turn span")
        children = [
            s for s in spans if s.parent is not None and s.context.trace_id == root.context.trace_id
        ]
        if any(c.parent.span_id != root.context.span_id for c in children):
            failures.append("child not parented to its turn root")
        if root.attributes["feedback_loop.llm_calls"] != sum(
            c.attributes[Attr.OPENINFERENCE_SPAN_KIND] == "LLM" for c in children
        ):
            failures.append("LLM child count differs from recorded calls")
    if len({r.context.trace_id for r in roots}) != len(roots):
        failures.append("turns share a trace")
    index = 0
    for n in turns:
        sessions = {r.attributes.get(Attr.SESSION_ID) for r in roots[index : index + n]}
        if len(sessions) != 1 or None in sessions:
            failures.append("a conversation does not map to exactly one session")
        index += n
    return failures


def keychain(service: str) -> str:
    """Read one named project Keychain item into memory. Never echo it."""
    out = subprocess.run(
        ["security", "find-generic-password", "-s", service, "-a", KEYCHAIN_ACCOUNT, "-w"],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise SystemExit(f"Keychain item {service} unavailable (exit {out.returncode})")
    return out.stdout.strip()


def readback(spans, canaries, attempts: int = 12) -> bool:
    """By-ID readback from AX (primary store, not the delayed time-range index).
    Passes only when every trace returns exactly the local span names, its session ID,
    and no canary. No secrets in argv or the child environment."""
    expected = {}
    for s in spans:
        trace_id = format(s.context.trace_id, "032x")
        expected.setdefault(trace_id, {"names": [], "session": s.attributes.get(Attr.SESSION_ID)})
        expected[trace_id]["names"].append(s.name)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "ARIZE_"))}
    got = {}
    for attempt in range(attempts):
        for trace_id, want in expected.items():
            if trace_id in got:
                continue
            out = subprocess.run(
                ["ax", "spans", "export", PROJECT_ID, "--trace-id", trace_id, "--stdout"],
                capture_output=True,
                text=True,
                env=env,
                timeout=120,
            )
            try:
                rows = json.loads(out.stdout) if out.returncode == 0 else []
            except ValueError:
                rows = []
            if len(rows) == len(want["names"]):  # wait for the whole trace
                # Decoded, so escaped non-ASCII text is scanned as it really reads.
                blob = json.dumps(rows, ensure_ascii=False)
                got[trace_id] = (sorted(r["name"] for r in rows), blob)
        if len(got) == len(expected) or attempt == attempts - 1:
            break
        time.sleep(10)
    ok = len(got) == len(expected)
    for trace_id, want in expected.items():
        names, blob = got.get(trace_id, (None, ""))
        same = names == sorted(want["names"]) and want["session"] in blob
        hits = sum(1 for c in canaries if c in blob)
        ok = ok and same and hits == 0
        print(
            f"  readback {trace_id}: spans={len(names or [])}/{len(want['names'])} "
            f"names+session match={same} canary hits={hits}"
        )
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-probe", action="store_true", help="send gated spans to AX")
    parser.add_argument("--provider", choices=["stub", "anthropic"], default="stub")
    args = parser.parse_args(argv)
    live_model = args.provider == "anthropic"
    if live_model or args.export_probe:
        if os.path.exists(CA_BUNDLE):
            os.environ["REQUESTS_CA_BUNDLE"] = os.environ["SSL_CERT_FILE"] = CA_BUNDLE
    if live_model:
        os.environ["ANTHROPIC_API_KEY"] = keychain("feedback-loop-anthropic")

    # Capture every log record the process emits while the turns run.
    logs = io.StringIO()
    handler = logging.StreamHandler(logs)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_label = time.strftime("%Y%m%dT%H%M%S") + ("-anthropic" if live_model else "-stub")
    artifact = OUT_DIR / f"{run_label}.jsonl"
    exporter = InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create(
            {"openinference.project.name": PROJECT, "arize.project.type": "application"}
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    failures = []
    traced = {"tracer_provider": provider, "artifact": artifact}
    if live_model:
        import agent.loop

        _, responses, _ = run(
            [], [TWO_TURN], "generator_baseline", client=agent.loop.client, **traced
        )
        conversations, canaries = [TWO_TURN], CANARIES
        print("statuses:", [s for s, _ in responses])
    else:
        stub_o, resp_o, t_original = run(STUB_TWO_TURN, [TWO_TURN])
        canary_o, canary_resp_o, _ = run(STUB_CANARY, CANARY_TURNS)
        stub_t, resp_t, t_traced = run(STUB_TWO_TURN, [TWO_TURN], "generator_baseline", **traced)
        canary_t, canary_resp_t, _ = run(STUB_CANARY, CANARY_TURNS, "synthetic_privacy", **traced)
        if stub_o.requests != stub_t.requests or behaviour(resp_o) != behaviour(resp_t):
            failures.append("two-turn behaviour differs between original and traced")
        if canary_o.requests != canary_t.requests or behaviour(canary_resp_o) != behaviour(
            canary_resp_t
        ):
            failures.append("canary behaviour differs between original and traced")
        if [s for s, _ in canary_resp_t] != [200, 500]:
            failures.append("canary conversation did not exercise the 500 path")
        conversations, canaries = [TWO_TURN, *CANARY_TURNS], CANARIES
        print(f"stub two-turn wall time: original {t_original:.3f}s, traced {t_traced:.3f}s")

    spans = list(exporter.get_finished_spans())
    failures += check_structure(spans, conversations)
    blob = span_blob(spans)
    artifact_text = artifact.read_text() if artifact.exists() else ""
    log_text = logs.getvalue()
    for where, text in (("spans", blob), ("artifact", artifact_text), ("logs", log_text)):
        hits = sum(1 for c in canaries if c in text)
        print(f"canary hits in {where}: {hits}")
        if hits:
            failures.append(f"canary in {where}")
    if not live_model:
        missing = [f for f in FACTS if f not in blob]
        print(f"facts kept in spans: {len(FACTS) - len(missing)}/{len(FACTS)}")
        if missing:
            failures.append(f"{len(missing)} travel facts missing from spans")
    records = [json.loads(line) for line in artifact_text.splitlines()]
    print("capture_ms per turn:", [r["capture_ms"] for r in records])
    print("privacy status per turn:", [r["privacy_status"] for r in records])
    print(f"artifact: {artifact.relative_to(ROOT)}  spans: {len(spans)}")
    for s in sorted(spans, key=lambda s: s.start_time):
        kind = s.attributes[Attr.OPENINFERENCE_SPAN_KIND]
        print(
            f"  {format(s.context.trace_id, '032x')} {kind:<5} {s.name:<20} "
            f"session={s.attributes.get(Attr.SESSION_ID)}"
        )
    if failures:
        print("LOCAL GATE FAILED: " + "; ".join(failures), file=sys.stderr)
        return 1
    print("LOCAL GATE PASSED")
    if not args.export_probe:
        return 0

    from arize.otel import Endpoint, HTTPSpanExporter
    from opentelemetry.sdk.trace.export import SpanExportResult

    remote = HTTPSpanExporter(
        space_id=SPACE_ID, api_key=keychain("feedback-loop-arize"), endpoint=Endpoint.ARIZE
    )
    # Stub runs export only the synthetic_privacy probe conversation, never stub traffic
    # labelled generator_baseline. A real-model run exports its own turns.
    probe_class = "generator_baseline" if live_model else "synthetic_privacy"
    traces = {
        s.context.trace_id
        for s in spans
        if s.parent is None and s.attributes["feedback_loop.traffic_class"] == probe_class
    }
    spans = [s for s in spans if s.context.trace_id in traces]
    result = remote.export(spans)
    remote.shutdown()
    print(f"export result: {result.name} for {len(spans)} spans in {len(traces)} traces")
    if result is not SpanExportResult.SUCCESS:
        return 3
    if readback(spans, canaries):
        print("by-ID readback VERIFIED")
        return 0
    print("delivery UNVERIFIED", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())

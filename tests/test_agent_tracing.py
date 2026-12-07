"""Real /chat ASGI flow with a deterministic stub provider: behaviour, structure, privacy.

Canary values come from the repro script's fixture inputs. Assertions scan only runtime
outputs (in-memory spans, the artifact, captured logs) and report counts, never values.
All exports here are in-memory; conftest blocks any network connect.
"""

import json
import logging
from types import SimpleNamespace

import pytest
from openinference.semconv.trace import SpanAttributes as Attr
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import agent_trace_repro as repro
from feedback_loop import privacy


@pytest.fixture
def traced(monkeypatch, tmp_path):
    import agent.api
    import agent.loop

    # instrument() patches these module attributes in place, restore them afterwards.
    monkeypatch.setattr(agent.loop, "client", agent.loop.client)
    monkeypatch.setattr(agent.loop, "execute_tool", agent.loop.execute_tool)
    monkeypatch.setattr(agent.api, "CONVERSATIONS", {})
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    artifact = tmp_path / "turns.jsonl"
    return SimpleNamespace(
        exporter=exporter,
        artifact=artifact,
        kw={"tracer_provider": provider, "artifact": artifact},
    )


def _hits(text: str) -> int:
    return sum(1 for c in repro.CANARIES if c in text)


def test_two_turn_conversation_unchanged_and_traced_per_turn(traced):
    original, resp_o, _ = repro.run(repro.STUB_TWO_TURN, [repro.TWO_TURN])
    stub, resp_t, _ = repro.run(
        repro.STUB_TWO_TURN, [repro.TWO_TURN], "generator_baseline", **traced.kw
    )
    # Same provider request bodies (messages, tool calls, tool results) and same replies.
    assert stub.requests == original.requests and len(stub.requests) == 4
    assert repro.behaviour(resp_t) == repro.behaviour(resp_o)
    assert [link for _, _, link in repro.behaviour(resp_t)] == [0, 0]

    spans = traced.exporter.get_finished_spans()
    assert repro.check_structure(spans, [repro.TWO_TURN]) == []
    roots = sorted((s for s in spans if s.parent is None), key=lambda s: s.start_time)
    assert len(roots) == 2
    records = [json.loads(line) for line in traced.artifact.read_text().splitlines()]
    root_ids = [format(r.context.span_id, "016x") for r in roots]
    assert [r["root_span_id"] for r in records] == root_ids
    for root, tool in zip(roots, ["search_flights", "search_hotels"], strict=True):
        children = sorted(
            (s for s in spans if s.parent and s.context.trace_id == root.context.trace_id),
            key=lambda s: s.start_time,
        )
        assert [s.name for s in children] == ["llm.messages.create", tool, "llm.messages.create"]
        assert root.attributes["feedback_loop.traffic_class"] == "generator_baseline"
        assert root.attributes["feedback_loop.provider"] == "stub"
        assert root.attributes["feedback_loop.privacy.status"] == "ok"
        local = json.loads(root.attributes["feedback_loop.security_local"])
        assert set(local) == {"schema", "checks_run", "findings"}  # closed, no values
        assert root.start_time <= children[0].start_time and children[-1].end_time <= root.end_time
        llm = children[0].attributes
        assert llm[Attr.LLM_MODEL_NAME] == "stub-claude-haiku-4-5"
        assert llm["feedback_loop.requested_model"] == "claude-haiku-4-5"
        assert llm[Attr.LLM_TOKEN_COUNT_PROMPT] > 0
        assert llm[Attr.LLM_TOKEN_COUNT_TOTAL] == (
            llm[Attr.LLM_TOKEN_COUNT_PROMPT] + llm[Attr.LLM_TOKEN_COUNT_COMPLETION]
        )
    # Turn 2's first LLM call carries turn 1's history, as the original loop sends it.
    turn2_llm = next(
        s for s in spans if s.parent and s.context.trace_id == roots[1].context.trace_id
    )
    assert len(json.loads(turn2_llm.attributes[Attr.INPUT_VALUE])) == 5
    assert roots[1].attributes[Attr.INPUT_VALUE] == repro.TWO_TURN[1]


def test_canaries_absent_from_spans_logs_and_artifact_with_facts_kept(traced, caplog):
    caplog.set_level(logging.DEBUG)
    original, resp_o, _ = repro.run(repro.STUB_CANARY, repro.CANARY_TURNS)
    stub, resp_t, _ = repro.run(
        repro.STUB_CANARY, repro.CANARY_TURNS, "synthetic_privacy", **traced.kw
    )
    assert stub.requests == original.requests
    assert repro.behaviour(resp_t) == repro.behaviour(resp_o)
    assert [status for status, _ in resp_t] == [200, 500]

    spans = traced.exporter.get_finished_spans()
    blob = repro.span_blob(spans)
    artifact = traced.artifact.read_text()
    assert (_hits(blob), _hits(artifact), _hits(caplog.text)) == (0, 0, 0)
    # Not vacuous: content, facts and logs are all there.
    assert "turn traced" in caplog.text
    for fact in ["Hotel Lumière", "$385", "2026-06-10", "Rive Gauche Hôtel", "<TEST_CANARY>"]:
        assert fact in blob and fact in artifact
    assert {s.name for s in spans} == {
        "agent.turn",
        "llm.messages.create",
        "create_itinerary",
        "tool.unknown",
        "search_hotels",
    }
    roots = sorted((s for s in spans if s.parent is None), key=lambda s: s.start_time)
    assert roots[0].attributes["feedback_loop.privacy.security_flag"] is True
    assert roots[1].attributes["exception.type"] == "BadRequestError"
    assert "<PHONE_NUMBER>" in roots[1].attributes["exception.message"]
    assert roots[1].attributes["http.status_code"] == 500
    assert roots[0].attributes[Attr.SESSION_ID] == roots[1].attributes[Attr.SESSION_ID]


def test_negative_control_without_sanitiser_exposes_canaries_in_memory(traced, monkeypatch):
    # Filter off, in memory only: proves the scan above can see canaries at all.
    def unfiltered(turn, **kwargs):
        return privacy.SafeTurn("ok", turn, {})

    monkeypatch.setattr(privacy, "process_turn", unfiltered)
    repro.run(repro.STUB_CANARY, repro.CANARY_TURNS, "synthetic_privacy", **traced.kw)
    assert _hits(repro.span_blob(traced.exporter.get_finished_spans())) == len(repro.CANARIES)
    assert _hits(traced.artifact.read_text()) == len(repro.CANARIES)


def test_sanitiser_failure_exports_metadata_only(traced, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("analyzer down")

    monkeypatch.setattr(privacy, "_analyze", broken)
    repro.run(repro.STUB_CANARY, repro.CANARY_TURNS, "synthetic_privacy", **traced.kw)
    spans = traced.exporter.get_finished_spans()
    assert repro.check_structure(spans, repro.CANARY_TURNS) == []
    assert _hits(repro.span_blob(spans)) == 0 and _hits(traced.artifact.read_text()) == 0
    for span in spans:
        assert Attr.INPUT_VALUE not in span.attributes
        assert Attr.OUTPUT_VALUE not in span.attributes
    roots = [s for s in spans if s.parent is None]
    assert {r.attributes["feedback_loop.privacy.status"] for r in roots} == {"sanitiser_error"}
    records = [json.loads(line) for line in traced.artifact.read_text().splitlines()]
    assert [r["payload"] for r in records] == [None, None]


@pytest.mark.parametrize(
    "client, header, status, traffic_class",
    [
        (("127.0.0.1", 1), "bogus", 400, None),
        (("127.0.0.1", 1), None, 200, "live"),
        (("203.0.113.9", 1), "challenge", 200, "live"),  # header ignored off loopback
    ],
)
def test_traffic_class_header(traced, client, header, status, traffic_class):
    from starlette.testclient import TestClient

    import agent.loop
    from feedback_loop import tracing

    stub = repro.StubProvider([{"content": [repro._text("Hello.")], "stop_reason": "end_turn"}])
    agent.loop.client = stub.client()
    app = tracing.instrument(traced.kw["tracer_provider"], provider_label="stub")
    http = TestClient(app, raise_server_exceptions=False, client=client)
    headers = {"X-Traffic-Class": header} if header else {}
    r = http.post("/chat", json={"message": "Hi"}, headers=headers)
    assert r.status_code == status
    roots = [s for s in traced.exporter.get_finished_spans() if s.parent is None]
    if traffic_class is None:
        assert roots == [] and stub.requests == []
    else:
        assert [r.attributes["feedback_loop.traffic_class"] for r in roots] == [traffic_class]


# Provider-shaped id that spaCy tags PERSON (0.85), so the sanitiser alone masks it.
PERSON_LIKE_ID = "toolu_01g2sye9b2Rann76dEyTzAeK"
SECRET_ID = f"toolu_{repro.NAME.replace(' ', '')}4111111111111111"  # provider-shaped
MULTI_TOOL = [
    {
        "content": [
            repro._tool(PERSON_LIKE_ID, "search_hotels",
                        {"city": "Paris", "check_in": "2027-01-10", "check_out": "2027-01-12"}),
            repro._tool(SECRET_ID, "get_weather", {"city": "Atlantis", "date": "2026-06-10"}),
            repro._tool(f"toolu_{repro.TOKEN}", "create_itinerary",
                        {"destination": "Paris", "num_days": "three"}),
            repro._tool("toolu_stub_31", "search_hotels",
                        {"city": "Paris", "check_in": "2026-06-10", "check_out": "2026-06-14"}),
        ],
        "stop_reason": "tool_use",
    },
    {"content": [repro._text("Hotel Lumière is $385 per night.")], "stop_reason": "end_turn"},
]  # fmt: skip


def _multi_tool(traced):
    repro.run(MULTI_TOOL, [["Hotels and weather in Paris please."]], "ci", **traced.kw)
    spans = traced.exporter.get_finished_spans()
    root = next(s for s in spans if s.parent is None)
    tools = sorted((s for s in spans if s.name != "llm.messages.create" and s.parent),
                   key=lambda s: s.start_time)  # fmt: skip
    llms = sorted((s for s in spans if s.name == "llm.messages.create"), key=lambda s: s.start_time)
    return spans, root, tools, llms


def test_tool_identity_outcomes_and_fixture_refs_for_multi_tool_turn(traced):
    from feedback_loop import tracing

    spans, root, tools, llms = _multi_tool(traced)
    requested = [b["id"] for b in json.loads(llms[0].attributes[Attr.OUTPUT_VALUE])["content"]]
    results = json.loads(llms[1].attributes[Attr.INPUT_VALUE])[-1]["content"]
    span_ids = [t.attributes.get(Attr.TOOL_ID) for t in tools]
    ctx = json.loads(root.attributes["feedback_loop.tool_context"])
    refs = [c["call_ref"] for c in ctx["calls"]]
    # Same reference for the model's request, the execution span, the tool_result and
    # the judge context. The non-provider-shaped id is explicitly unknown, not guessed.
    assert requested == [r["tool_use_id"] for r in results] == refs
    assert span_ids[:2] + span_ids[3:] == refs[:2] + refs[3:] and span_ids[2] is None
    assert refs[2] == "unknown" and all(r.startswith("tc_") for i, r in enumerate(refs) if i != 2)
    assert len(set(refs)) == 4 and "<PERSON>" not in repro.span_blob(spans)
    assert [
        (c["name"], c["outcome"], c["error_kind"], c["result_count"]) for c in ctx["calls"]
    ] == [
        ("search_hotels", "ok", None, 0),  # empty list: valid result, not an error
        ("get_weather", "error", "error_result", None),
        ("create_itinerary", "error", "raised:ValueError", None),
        ("search_hotels", "ok", None, 2),
    ]
    assert ctx["calls"][3]["arguments"]["city"] == "Paris"
    assert {h["name"] for h in ctx["calls"][3]["result"]} >= {"Hotel Lumière"}
    assert [t.attributes["feedback_loop.tool_outcome"] for t in tools] == [
        "ok", "error", "error", "ok"]  # fmt: skip
    assert ctx["fixtures"] == tracing.FIXTURES and set(ctx["fixtures"]) == {
        "flights.json", "hotels.json", "weather.json"}  # fmt: skip
    assert ctx["offered_tools"]["status"] == "static"
    assert [t["name"] for t in ctx["offered_tools"]["tools"]] == list(tracing.TOOL_FUNCTIONS)
    assert ctx["history"] == {"prior_messages": 0, "text_messages": [], "complete": True}
    record = json.loads(traced.artifact.read_text().splitlines()[0])
    assert [c.get("outcome") for c in record["calls"] if c["kind"] == "TOOL"] == [
        "ok", "error", "error", "ok"]  # fmt: skip


def test_secrets_in_technical_metadata_never_leak(traced, monkeypatch):
    import agent.loop

    # The request offers a tools list that differs from the static one and carries a
    # secret in a description: it is reported by digest only, never rendered.
    tools = json.loads(json.dumps(agent.loop.TOOLS))
    tools[0]["description"] += f" Contact {repro.EMAIL} token {repro.TOKEN}."
    monkeypatch.setattr(agent.loop, "TOOLS", tools)
    spans, root, _, _ = _multi_tool(traced)
    blob, artifact = repro.span_blob(spans), traced.artifact.read_text()
    assert (_hits(blob), _hits(artifact)) == (0, 0)
    assert "4111111111111111" not in blob and "4111111111111111" not in artifact
    ctx = json.loads(root.attributes["feedback_loop.tool_context"])
    assert ctx["offered_tools"]["status"] == "unknown" and "tools" not in ctx["offered_tools"]


def test_custom_exception_class_name_never_emitted(traced, monkeypatch):
    import agent.tools

    secret = type(f"{repro.NAME.replace(' ', '')}4111111111111111", (ValueError,), {})
    # A module string of "builtins" is not trusted, only type identity is.
    fake = type("FakeBuiltinCanary", (Exception,), {"__module__": "builtins"})

    def raise_secret(**kwargs):
        raise secret("x")

    def raise_fake(**kwargs):
        raise fake("x")

    monkeypatch.setitem(agent.tools.TOOL_FUNCTIONS, "create_itinerary", raise_secret)
    monkeypatch.setitem(agent.tools.TOOL_FUNCTIONS, "get_weather", raise_fake)
    spans, root, tools, _ = _multi_tool(traced)
    blob, artifact = repro.span_blob(spans), traced.artifact.read_text()
    for value in ("SofiaLindqvist", "4111111111111111", "FakeBuiltinCanary"):
        assert (value in blob, value in artifact) == (False, False)
    kinds = [
        c["error_kind"] for c in json.loads(root.attributes["feedback_loop.tool_context"])["calls"]
    ]
    assert kinds == [None, "raised:other", "raised:ValueError", None]
    assert [t.attributes.get("feedback_loop.tool_error_kind") for t in tools] == kinds


def test_tool_context_is_capped_with_explicit_incomplete_status():
    from feedback_loop import tracing

    turn = tracing._Turn("ci", 0)
    turn.calls = [{"kind": "LLM", "tools_digest": tracing._STATIC_TOOLS_DIGEST, "n_messages": 3}]
    turn.calls += [
        {"kind": "TOOL", "name": "search_hotels", "outcome": "ok", "result_count": 0}
    ] * 80
    long = "Hotel Lumière $385 " * 2000
    history = [{"role": "user", "content": long}, {"role": "assistant", "content": "Ok."},
               {"role": "user", "content": "And now?"}]  # fmt: skip
    blob = tracing._tool_context(turn, True, history, 3, [], [])
    ctx = json.loads(blob)
    assert len(blob) <= tracing.TOOL_CONTEXT_LIMIT
    assert (ctx["status"], ctx["reason"]) == ("incomplete", "context_over_limit")
    assert ctx["history"]["complete"] is False and ctx["calls_complete"] is False
    assert ctx["tool_calls"] == 80 and history[0]["content"] == long

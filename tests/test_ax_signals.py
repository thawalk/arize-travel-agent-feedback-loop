"""Customer alert families, the session generic-error signal and AX family facts, offline.

Provider, extractor and AX client are stubs: CONTROLS for plumbing and contracts, never
observed agent behaviour or judge calibration.
"""

import datetime as dt
import json

import anthropic
import critical_loop as cl
import httpx
import pytest
from starlette.testclient import TestClient

import agent.api
import agent.loop
import v1_baseline as base
from feedback_loop import ax_facts, grounding, store, tracing, workbench, worker

FAIL, PASS, UNKNOWN = grounding.FAIL, grounding.PASS, grounding.UNKNOWN


def _f(rule, outcome=FAIL, entity="X1"):
    return {"rule": rule, "outcome": outcome, "entity": entity, "detail": None, "source": None}


def test_route_and_tool_args_leave_the_critical_family_and_fail_their_rate_family():
    # Recorded G10 shape: one date-availability FAIL plus two route FAILs on one turn.
    findings = [_f("unsupported_date_availability"), _f("route_misstated"),
                _f("wrong_direction"), _f("tool_args_mismatch", entity=None),
                _f("entity_not_in_data", entity="Ghost Inn")]  # fmt: skip
    turn = {"traffic_class": "live", "record": "{}", "source_sha": "s"}
    rules = [o["rule"] for o in worker.critical_occurrences(
        turn, grounding.Verdict(FAIL, findings, ""))]  # fmt: skip
    assert sorted(rules) == ["entity_not_in_data", "unsupported_date_availability"]
    assert all(o["severity"] == "SEV1" for o in worker.critical_occurrences(
        turn, grounding.Verdict(FAIL, findings, "")))  # fmt: skip
    native_pass = {"label": PASS, "coverage_complete": 1, "native_outcome": PASS}
    current = {f: native_pass for f in worker.RATE_FAMILIES}
    facts = worker.family_facts(current, {"label": FAIL, "findings": findings,
                                          "coverage_complete": 1})  # fmt: skip
    assert facts["price_availability"]["rules"] == ["entity_not_in_data",
                                                    "unsupported_date_availability"]  # fmt: skip
    # The native judges said pass. The grounder's route and args FAILs still win, once each.
    clarification = facts["clarification"]
    assert clarification["label"] == FAIL and clarification["ready"]
    assert clarification["rules"] == ["route_misstated", "wrong_direction"]
    assert facts["tool_correctness"]["label"] == FAIL
    assert facts["helpfulness"]["label"] == PASS
    # A verdict that fails only on route rules is not a price failure.
    only_route = worker.family_facts({}, {"label": FAIL, "findings": [_f("wrong_direction")],
                                          "coverage_complete": 1})  # fmt: skip
    assert only_route["price_availability"]["label"] == PASS
    # Native present but price lane pending: not final, never written to AX.
    assert worker.family_facts(current, None)["clarification"]["ready"] is False


def _provider(state):
    def handle(request):
        if state["fail"]:
            return httpx.Response(500, json={"type": "error", "error": {
                "type": "api_error", "message": "stub outage"}})  # fmt: skip
        return httpx.Response(200, json={
            "id": "msg_stub", "type": "message", "role": "assistant", "model": "stub",
            "content": [{"type": "text", "text": "Here is a CONTROL reply."}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5}})  # fmt: skip

    transport = httpx.MockTransport(handle)
    return anthropic.Anthropic(
        api_key="stub-not-a-key", max_retries=0, http_client=httpx.Client(transport=transport)
    )


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setattr(agent.api, "CONVERSATIONS", {})
    state = {"fail": True}
    agent.loop.client = _provider(state)
    conn = store.connect(tmp_path / "db.sqlite3")
    app = cl.build_app(conn, provider_label="stub", source_sha="test-sha")
    http = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))
    return conn, http, state, tmp_path


def test_first_failed_turn_without_conversation_id_counts_in_its_session(served):
    conn, http, state, _ = served
    first = http.post("/chat", json={"message": "Find me a hotel"})
    assert first.status_code == 500
    body = first.json()  # the served fallback, not a bare "Internal Server Error"
    assert body["reply"] == tracing.GENERIC_REPLY and body["error"] == "generic_error"
    second = http.post(
        "/chat", json={"message": "again", "conversation_id": body["conversation_id"]}
    )
    assert second.status_code == 500
    state["fail"] = False
    third = http.post("/chat", json={"message": "once more",
                                     "conversation_id": body["conversation_id"]})  # fmt: skip
    assert third.status_code == 200 and third.json()["conversation_id"] == body["conversation_id"]
    rows = conn.execute("SELECT session_id, record FROM turns ORDER BY created_at").fetchall()
    assert len({r["session_id"] for r in rows}) == 1 and rows[0]["session_id"]
    records = [json.loads(r["record"]) for r in rows]
    assert [(r["generic_error"], r["outcome"]) for r in records] == [
        (True, "generic_error"),
        (True, "generic_error"),
        (False, "ok"),
    ]
    email = worker.email_builder("0" * 64, "PROJECT")
    while worker.eval_step(conn, base.stub_extract, base.observation_from_record, email):
        pass
    incidents = conn.execute("SELECT rule, severity, revision, repair_status FROM incidents"
                             ).fetchall()  # fmt: skip
    # The first error alone is not alertable. The second is, directly, with no repair job.
    assert [tuple(i) for i in incidents] == [("session_generic_error", "SEV2", 1, "needs_human")]
    subject = conn.execute("SELECT subject FROM outbox").fetchone()[0]
    assert "generic error 2 times in one session" in subject
    assert conn.execute("SELECT count(*) FROM jobs WHERE kind='investigate'").fetchone()[0] == 0
    # A replayed evaluation adds nothing.
    turn = conn.execute("SELECT t.*, e.event_id AS ref FROM turns t JOIN events e USING (turn_id)"
                        " ORDER BY t.created_at LIMIT 1 OFFSET 1").fetchone()  # fmt: skip
    worker._generic_error(conn, {"ref": turn["ref"], "job_id": "replay"}, turn)
    assert conn.execute("SELECT count(*) FROM outbox").fetchone()[0] == 1


def test_facts_export_writes_ready_facts_once_and_resolves_failing_turns(served):
    conn, http, state, tmp = served
    first = http.post("/chat", json={"message": "hi"}).json()
    http.post("/chat", json={"message": "hi", "conversation_id": first["conversation_id"]})
    email = worker.email_builder("0" * 64, "PROJECT")
    while worker.eval_step(conn, base.stub_extract, base.observation_from_record, email):
        pass
    calls, sent, readable = [], [], set()

    def log(rows, *, name, **kw):
        calls.append((name, [(r["label"], r["score"]) for r in rows]))
        return {"status": "sent_unverified", "rows": len(rows)}

    def send(records):
        sent.append([r["trace_id"] for r in records])
        return True

    def readback(records):
        return {r["trace_id"]: {"verified": r["trace_id"] in readable} for r in records}

    ledger, db = tmp / "ledger.sqlite3", tmp / "db.sqlite3"
    kw = {"client": None, "space_id": "S", "project_name": "P", "send": send,
          "readback": readback, "log": log}  # fmt: skip
    first_tick = ax_facts.export_tick(db, ledger, **kw)
    # Roots first: both traces sent once, and no fact before a trace reads back.
    assert (first_tick["traces"]["sent"], first_tick["due"], calls) == (2, 0, [])
    readable.update(t for batch in sent for t in batch)
    out = ax_facts.export_tick(db, ledger, **kw)
    assert len(sent) == 1  # a sent root is read back, never sent again
    names = dict(calls)
    # Generic errors: first pass, second fail. Price lane: UNKNOWN (no scenario), no score.
    # Row order follows the random turn IDs, so compare as a multiset.
    generic = sorted(names[ax_facts.eval_name("session_generic_error")])
    assert generic == [("fail", 0.0), ("pass", 1.0)]
    assert names[ax_facts.eval_name("price_availability")] == [("unknown", None)] * 2
    assert out["status"] == "ok" and out["due"] == 4
    again = ax_facts.export_tick(db, ledger, **kw)
    assert (again["due"], len(calls), len(sent)) == (0, 2, 1)  # exact replay sends nothing
    since, until = "2000-01-01T00:00:00+00:00", "2999-01-01T00:00:00+00:00"
    failing = ax_facts.failing_turns(ledger, "session_generic_error", since, until)
    assert len(failing) == 1 and failing[0]["root_span_id"]
    # AX's evaluatedAt shape ("...Z") bounds the window like any UTC time.
    later = ("2999-01-01T00:00:00.000Z", "2999-01-02T00:00:00.000Z")
    assert ax_facts.failing_turns(ledger, "session_generic_error", *later) == []
    turn_at = failing[0]["turn_at"]
    z = ax_facts._utc(turn_at).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    assert len(ax_facts.failing_turns(ledger, "session_generic_error", since, z)) <= 1


def test_unmapped_fail_rule_is_human_only_and_not_a_price_fault():
    turn = {"traffic_class": "live", "record": "{}", "source_sha": "s"}
    [occ] = worker.critical_occurrences(turn, grounding.Verdict(FAIL, [_f("new_rule")], ""))
    assert (occ["severity"], occ["repair_status"]) == ("SEV2", worker.HUMAN_UNCATEGORIZED)
    assert not store.may_investigate(worker.FAMILY, occ["repair_status"])
    fact = worker.family_facts({}, {"label": FAIL, "findings": [_f("new_rule")],
                                    "coverage_complete": 1})  # fmt: skip
    assert fact["price_availability"]["label"] == UNKNOWN


def test_monitor_alert_is_one_email_per_open_episode(tmp_path):
    conn = store.connect(tmp_path / "db.sqlite3")
    args = {"key": "ax_monitor|M1", "rule": "clarification_rate", "rule_version": "v",
            "severity": "SEV3", "subject": "s", "body": "b"}  # fmt: skip
    assert store.monitor_alert(conn, **args) == ("I-0001", 1)
    assert store.monitor_alert(conn, **args) is None
    assert store.monitor_recovered(conn, "ax_monitor|M1")
    assert store.monitor_alert(conn, **args) == ("I-0002", 1)
    assert conn.execute("SELECT count(*) FROM outbox").fetchone()[0] == 2
    assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
    # The bridge's AX-mute hold status is never claimed for sending.
    conn.execute("UPDATE outbox SET status='held_muted' WHERE incident_id='I-0002'")
    assert store.claim_outbox(conn)["incident_id"] == "I-0001"
    assert store.claim_outbox(conn) is None


def test_a_late_send_failure_keeps_an_email_held_for_ax_mute(tmp_path):
    conn = store.connect(tmp_path / "db.sqlite3")
    store.monitor_alert(conn, key="ax_monitor|M1", rule="r", rule_version="v",
                        severity="SEV3", subject="s", body="b")  # fmt: skip
    row = store.claim_outbox(conn)
    # The send stalled past its lease and the bridge held the row for AX mute meanwhile.
    conn.execute("UPDATE outbox SET status='held_muted', lease_until=NULL")
    store.outbox_failed(conn, row, "smtp:timeout")
    assert conn.execute("SELECT status FROM outbox").fetchone()[0] == "held_muted"
    assert conn.execute("SELECT delivery_status FROM incidents").fetchone()[0] == "pending"
    assert store.claim_outbox(conn) is None


NOW = dt.datetime(2026, 12, 8, 6, 0, tzinfo=dt.UTC)


def _status(**kw):
    monitors = [{"monitor_id": f"M{i}", "family": f, "notifications_enabled": True,
                 "status": "cleared"} for i, f in enumerate(workbench.RATE_MONITORS)]  # fmt: skip
    return {"schema": "ax_bridge_status.v1", "configured": True, "poll_interval_s": 30,
            "state": "connected", "last_success_at": "2026-12-08T05:59:40+00:00",
            "last_attempt_at": "2026-12-08T05:59:40+00:00", "last_error_class": None,
            "monitors": monitors} | kw  # fmt: skip


def test_bridge_panel_never_shows_green_without_a_real_unmuted_success():
    assert workbench.bridge_view(None, NOW)["state"] == "not_configured"
    assert workbench.bridge_view(lambda: _status(), NOW)["alerting"] == "healthy"
    never = workbench.bridge_view(lambda: _status(last_success_at=None), NOW)
    assert (never["state"], never["alerting"]) == ("checking", "not_alerting")
    stale = workbench.bridge_view(lambda: _status(last_success_at="2026-12-08T05:50:00+00:00"),
                                  NOW)  # fmt: skip
    assert stale["state"] == "stale"
    muted = _status()
    muted["monitors"][0]["notifications_enabled"] = False
    assert workbench.bridge_view(lambda: muted, NOW)["alerting"] == "not_alerting"

    def broken():
        raise RuntimeError("secret detail")

    config = workbench.bridge_view(lambda: _status(state="config_error"), NOW)
    assert (config["state"], config["alerting"]) == ("config_error", "not_alerting")
    view = workbench.bridge_view(broken, NOW)
    assert view["state"] == "error" and "secret" not in json.dumps(view)

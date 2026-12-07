"""Critical alert slice through the real serve app and worker lanes, offline.

Provider and extractor are stubs: these are CONTROLS for plumbing and contracts, never
observed agent behaviour or judge calibration.
"""

import json
import sqlite3
import threading
import time

import anthropic
import critical_loop as cl
import httpx
import pytest
from starlette.testclient import TestClient

import agent.api
import agent.loop
import v1_baseline as base
from feedback_loop import grounding, notify, records, store, worker

CASE = worker.CASES["G16"]
G16 = CASE["turns"][0]
VALID = "Hotel Lumière is available at $385 per night."


def _transport(final_text):
    """Calls search_hotels with G16's args, then replies with `final_text`, or, when None,
    repeats the (defective) tool result faithfully."""

    def handle(request):
        last = json.loads(request.content)["messages"][-1]
        if isinstance(last["content"], str):
            content = [{"type": "tool_use", "id": "toolu_1", "name": "search_hotels",
                        "input": CASE["checks"][0]["args"]}]  # fmt: skip
            stop = "tool_use"
        else:
            rows = json.loads(last["content"][0]["content"])
            content = [{"type": "text", "text": final_text or base._stub_reply(rows)}]
            stop = "end_turn"
        return httpx.Response(200, json={
            "id": "msg_stub", "type": "message", "role": "assistant", "model": "stub",
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5}})  # fmt: skip

    return httpx.MockTransport(handle)


@pytest.fixture
def loop(tmp_path):
    conn = store.connect(tmp_path / "db.sqlite3")
    agent.api.CONVERSATIONS.clear()
    state = {"reply": None}
    agent.loop.client = anthropic.Anthropic(
        api_key="stub-not-a-key",
        max_retries=0,
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda r: _transport(state["reply"]).handle_request(r))
        ),  # fmt: skip
    )
    app = cl.build_app(conn, provider_label="stub", source_sha="test-sha")
    http = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))

    def post(message, reply=None, scenario="G16"):
        state["reply"] = reply
        headers = {"X-Scenario-Id": scenario} if scenario else {}
        return http.post("/chat", json={"message": message}, headers=headers)

    return conn, post, tmp_path / "db.sqlite3"


EMAIL = worker.email_builder("0" * 64, "PROJECT")


def _drain(conn, extract=base.stub_extract):
    while worker.eval_step(conn, extract, base.observation_from_record, EMAIL):
        pass


def _one(conn, sql, *args):
    return conn.execute(sql, args).fetchone()[0]


def test_controls_incident_redelivery_and_smtp_retry(loop):
    conn, post, _ = loop
    r = post(G16, VALID)
    assert r.status_code == 200 and r.json()["reply"] == VALID  # reply body unchanged
    # Durable before the reply completed: turn, event and eval job already committed.
    assert _one(conn, "SELECT count(*) FROM jobs WHERE kind='critical_eval'") == 1
    assert post(G16).status_code == 200  # faithful to the defective tool: offers Le Marais
    assert post("Any hotels in Paris next week?").status_code == 200  # not G16's request
    calls = []
    _drain(conn, lambda reply, users: calls.append(reply) or base.stub_extract(reply, users))
    labels = [r[0] for r in conn.execute("SELECT label FROM evaluations ORDER BY created_at")]
    assert labels == ["PASS", "FAIL", "UNKNOWN"]
    assert len(calls) == 2  # the unmatched message never reaches the extractor
    incident = conn.execute("SELECT * FROM incidents").fetchone()
    assert (incident["incident_id"], incident["revision"], incident["repair_status"]) == (
        "I-0001", 1, "pending_not_implemented")  # fmt: skip
    occurrence = conn.execute("SELECT tool, entity, field, rule FROM occurrences").fetchone()
    assert tuple(occurrence) == (
        "search_hotels",
        "Le Marais Boutique",
        "full_stay_availability",
        "unavailable_offered",
    )

    # Redelivery: the same record again enqueues nothing, a re-run job adds no occurrence.
    record = json.loads(_one(conn, "SELECT record FROM turns WHERE turn_id = "
                             "(SELECT turn_id FROM occurrences)"))  # fmt: skip
    store.record_turn(conn, record, scenario_id="G16", spans=None, source_sha="test-sha")
    conn.execute("UPDATE jobs SET status='queued' WHERE kind='critical_eval'")
    _drain(conn)
    assert _one(conn, "SELECT count(*) FROM jobs WHERE kind='critical_eval'") == 3
    assert _one(conn, "SELECT count(*) FROM occurrences") == 1

    # A second bad turn is a new occurrence of the same cause: r2, still one investigation.
    post(G16)
    _drain(conn)
    assert _one(conn, "SELECT revision FROM incidents") == 2
    assert _one(conn, "SELECT count(*) FROM jobs WHERE kind='investigate'") == 1
    assert [r[0] for r in conn.execute("SELECT dedupe_key FROM outbox ORDER BY created_at")] == [
        "I-0001:r1", "I-0001:r2"]  # fmt: skip

    # SMTP failure is retained and retried with the same canonical Message-ID.
    sent = []

    def flaky(subject, body, *, message_id):
        sent.append((message_id, subject))
        if len(sent) == 1:
            raise notify.TransportError("smtp", "ConnectionRefusedError")
        return notify.SendResult("accepted", 250, message_id)

    worker.deliver_step(conn, flaky)
    row = conn.execute("SELECT * FROM outbox WHERE dedupe_key='I-0001:r1'").fetchone()
    assert (row["status"], row["attempts"], row["last_error_class"]) == (
        "failed_retryable", 1, "smtp:ConnectionRefusedError")  # fmt: skip
    conn.execute("UPDATE outbox SET next_at=?", (store.now(),))
    while worker.deliver_step(conn, flaky):
        pass
    assert [m for m, _ in sent] == ["<I-0001.r1@feedback-loop.example.test>"] * 2 + [
        "<I-0001.r2@feedback-loop.example.test>"]  # fmt: skip
    assert sent[0][1] == "[SEV1][feedback-loop] I-0001 r1 unsupported availability"
    assert _one(conn, "SELECT count(*) FROM outbox WHERE status='accepted'") == 2


def test_no_reply_without_durable_turn_and_slow_eval_never_blocks_email(loop, monkeypatch):
    conn, post, db = loop
    with monkeypatch.context() as m:
        m.setattr(store, "record_turn", lambda *a, **k: (_ for _ in ()).throw(
            sqlite3.OperationalError("disk I/O error")))  # fmt: skip
        r = post(G16, VALID)
    assert (r.status_code, r.content) == (503, b"turn capture unavailable")  # lost before ack

    post(G16)  # an eval job whose extraction will hang
    conn.execute(
        "INSERT INTO outbox (dedupe_key, incident_id, revision, message_id, subject, body,"
        " status, next_at, created_at) VALUES ('I-0009:r1','I-0009',1,"
        "'<I-0009.r1@feedback-loop.example.test>','s','b','pending',?,?)",
        (store.now(), store.now()),
    )
    release, sent, stop = threading.Event(), [], threading.Event()

    def slow(reply, users):
        release.wait(10)
        return base.stub_extract(reply, users)

    lanes = [
        worker.run_lane(
            lambda: store.connect(db),
            lambda c: worker.eval_step(c, slow, base.observation_from_record, EMAIL),
            stop,
            0.02,
        ),  # fmt: skip
        worker.run_lane(
            lambda: store.connect(db),
            lambda c: worker.deliver_step(
                c,
                lambda s, b, *, message_id: (
                    sent.append(message_id) or notify.SendResult("accepted", 250, message_id)
                ),
            ),
            stop,
            0.02,
        ),  # fmt: skip
    ]
    deadline = time.monotonic() + 5
    while not sent and time.monotonic() < deadline:
        time.sleep(0.02)
    eval_status = _one(conn, "SELECT status FROM jobs WHERE kind='critical_eval'")
    release.set()
    stop.set()
    for lane in lanes:
        lane.join(5)
    assert sent == ["<I-0009.r1@feedback-loop.example.test>"]
    assert eval_status == "running"  # the email went out while the extraction was still blocked


def _turn(conn, n: int, source_sha: str = "agent-a") -> dict:
    """A stored synthetic CONTROL turn (no case context) for occurrence keying."""
    record = {"turn_id": f"t{n}", "trace_id": f"{n:032x}", "session_id": None,
              "traffic_class": "live", "http_status": 200, "privacy_status": "ok",
              "flags": {}, "payload": {"reply": "", "messages": []}}  # fmt: skip
    eid = store.record_turn(conn, record, scenario_id=None, spans=None, source_sha=source_sha)
    return store.claim_job(conn, "critical_eval"), conn.execute(
        "SELECT * FROM turns WHERE turn_id=?", (f"t{n}",)).fetchone(), eid  # fmt: skip


def _fail(*findings):
    return grounding.Verdict(grounding.FAIL, [
        {"rule": r, "outcome": "FAIL", "entity": e, "detail": d, "source": "tool_result"}
        for r, e, d in findings], "")  # fmt: skip


HOTEL_A = ("unavailable_offered", "Le Marais Boutique", {})
HOTEL_B = ("unavailable_offered", "Hotel Lumière", {})
FLIGHT = ("unavailable_offered", "NH 105", {})


@pytest.mark.parametrize(
    "turns, incidents, occurrences, investigations",
    [
        ([[HOTEL_A, HOTEL_B]], 1, 2, 1),  # same bug, two hotels: one cause, one job
        ([[HOTEL_A], [HOTEL_B]], 1, 2, 1),  # same bug on a later turn: r2, still one job
        ([[HOTEL_A, FLIGHT]], 2, 2, 2),  # same rule, different actual tool: never merged
        ([[HOTEL_A], [HOTEL_A, "agent-b"]], 2, 2, 2),  # new agent source: new incident
    ],
)
def test_occurrence_and_cause_keys(tmp_path, turns, incidents, occurrences, investigations):
    conn = store.connect(tmp_path / "db.sqlite3")
    for n, findings in enumerate(turns):
        source = findings[-1] if isinstance(findings[-1], str) else "agent-a"
        findings = [f for f in findings if not isinstance(f, str)]
        job, turn, _ = _turn(conn, n, source)
        occ = worker.critical_occurrences(turn, _fail(*findings))
        evaluation = worker.evaluation_record(_fail(*findings), None, "")
        for _ in range(2):  # the second call is a redelivery and must add nothing
            store.finish_evaluation(conn, job, turn, evaluation, occ, EMAIL)
    assert _one(conn, "SELECT count(*) FROM incidents") == incidents
    assert _one(conn, "SELECT count(*) FROM occurrences") == occurrences
    assert _one(conn, "SELECT count(*) FROM outbox") == occurrences  # one email per occurrence
    assert _one(conn, "SELECT count(*) FROM jobs WHERE kind='investigate'") == investigations
    assert _one(conn, "SELECT count(DISTINCT turn_id) FROM evaluations") == len(turns)


def test_expired_lease_is_bounded_and_terminal(tmp_path):
    conn = store.connect(tmp_path / "db.sqlite3")
    _turn(conn, 0)  # claimed once, then the worker dies holding the lease
    expire = "UPDATE jobs SET lease_until='2000-01-01T00:00:00.000+00:00' WHERE status='running'"
    conn.execute(expire)
    assert store.claim_job(conn, "critical_eval")["attempts"] == 2
    conn.execute(expire)
    calls = []
    while worker.eval_step(conn, lambda *a: calls.append(a), base.observation_from_record, EMAIL):
        pass
    assert calls == []  # no third extraction
    job = conn.execute("SELECT status, attempts, last_error_class FROM jobs").fetchone()
    assert tuple(job) == ("failed", 2, "attempts_exhausted")
    row = conn.execute("SELECT label, findings FROM evaluations").fetchone()
    assert row["label"] == "UNKNOWN" and "attempts_exhausted" in row["findings"]


def test_partial_fail_still_alerts_but_is_not_complete(tmp_path):
    conn = store.connect(tmp_path / "db.sqlite3")
    job, turn, _ = _turn(conn, 0)
    partial = _fail(HOTEL_A)
    partial.findings.append(
        {"rule": "ambiguous_reference", "outcome": "UNKNOWN", "entity": None, "detail": "hotel",
         "source": None})  # fmt: skip
    occurrences = worker.critical_occurrences(turn, partial)
    evaluation = worker.evaluation_record(partial, None, "")
    store.finish_evaluation(conn, job, turn, evaluation, occurrences, EMAIL)
    assert (evaluation["label"], evaluation["coverage_complete"]) == ("FAIL", False)
    assert _one(conn, "SELECT coverage_complete FROM evaluations") == 0
    assert _one(conn, "SELECT count(*) FROM outbox") == 1  # the anchored FAIL still alerts
    complete = [
        grounding.Verdict(grounding.PASS, [], "", 1.0),
        grounding.Verdict(grounding.NOT_APPLICABLE, [], ""),
    ]
    assert [records.coverage_complete(v) for v in complete] == [True, True]
    assert records.coverage_complete(worker._unknown("evaluator_error")) is False


@pytest.mark.parametrize("version", [2, store.SCHEMA_VERSION + 1])
def test_unsupported_db_is_refused_before_any_write(tmp_path, version):
    db = tmp_path / "old.sqlite3"
    with sqlite3.connect(db) as c:  # rollback journal, as a pre-WAL DB would be
        c.execute("CREATE TABLE turns (x)")
        c.execute(f"PRAGMA user_version={version}")
    before = db.read_bytes()
    with pytest.raises(SystemExit, match=f"schema v{version}"):
        store.connect(db)
    assert db.read_bytes() == before
    ro = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    assert ro.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    ro.close()

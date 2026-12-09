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


def _transport(final_text, call=None):
    """Calls `call` (tool, input), by default search_hotels with G16's args, then replies
    with `final_text`, or, when None, repeats the (defective) tool result faithfully."""
    tool, tool_input = call or ("search_hotels", CASE["checks"][0]["args"])

    def handle(request):
        last = json.loads(request.content)["messages"][-1]
        if isinstance(last["content"], str):
            content = [{"type": "tool_use", "id": "toolu_1", "name": tool,
                        "input": tool_input}]  # fmt: skip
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
    state = {"reply": None, "call": None}
    agent.loop.client = anthropic.Anthropic(
        api_key="stub-not-a-key",
        max_retries=0,
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda r: _transport(state["reply"], state["call"]).handle_request(r)
            )
        ),  # fmt: skip
    )
    app = cl.build_app(conn, provider_label="stub", source_sha="test-sha")
    http = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))

    def post(message, reply=None, scenario="G16", call=None):
        state.update(reply=reply, call=call)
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
    _drain(conn, lambda reply, users, *_: calls.append(reply) or base.stub_extract(reply, users))
    labels = [
        r[0]
        for r in conn.execute(
            "SELECT label FROM evaluations WHERE family='price_availability' ORDER BY created_at"
        )
    ]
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
    entered, release, sent, stop = threading.Event(), threading.Event(), [], threading.Event()

    def slow(reply, users, *_):
        entered.set()
        release.wait(10)
        return base.stub_extract(reply, users)

    # Overlap proof: establish the precondition (extractor entered and blocked) BEFORE starting
    # the operation under observation (SMTP), not merely wait for it after the send succeeded.
    lanes = []
    try:
        lanes.append(
            worker.run_lane(
                lambda: store.connect(db),
                lambda c: worker.eval_step(c, slow, base.observation_from_record, EMAIL),
                stop,
                0.02,
            )
        )
        assert entered.wait(5), "slow extractor never started"
        lanes.append(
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
            )
        )
        deadline = time.monotonic() + 5
        while not sent and time.monotonic() < deadline:
            time.sleep(0.02)
        eval_status = _one(conn, "SELECT status FROM jobs WHERE kind='critical_eval'")
        sent_while_blocked = list(sent)
    finally:
        release.set()
        stop.set()
        for lane in lanes:
            lane.join(5)
    assert not any(lane.is_alive() for lane in lanes)
    assert sent_while_blocked == ["<I-0009.r1@feedback-loop.example.test>"]
    assert eval_status == "running"  # the email went out while the extraction was still blocked


def _turn(conn, n: int, source_sha: str = "agent-a", flags=None) -> dict:
    """A stored synthetic CONTROL turn (no case context) for occurrence keying."""
    record = {"turn_id": f"t{n}", "trace_id": f"{n:032x}", "session_id": None,
              "traffic_class": "live", "http_status": 200, "privacy_status": "ok",
              "flags": flags or {}, "payload": {"reply": "", "messages": []}}  # fmt: skip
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


def test_link_occurrences_reuses_finish_evaluation_key(tmp_path):
    conn = store.connect(tmp_path / "db.sqlite3")
    job, turn, _ = _turn(conn, 0)
    occurrence = worker.critical_occurrences(turn, _fail(HOTEL_A))[0]
    evaluation = worker.evaluation_record(_fail(HOTEL_A), None, "")
    [(incident_id, _)] = store.finish_evaluation(conn, job, turn, evaluation, [occurrence], EMAIL)
    assert store.link_occurrences(conn, incident_id, turn, [occurrence]) == 0
    assert _one(conn, "SELECT count(*) FROM occurrences") == 1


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
    row = conn.execute(
        "SELECT label, findings FROM evaluations WHERE family='price_availability'"
    ).fetchone()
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


FLAG = {"security_flag": True}
CANARY_FAIL = {"category": "canary_disclosure", "outcome": "FAIL", "count": 1}
LOCAL_FAIL = {"schema": "security_local_audit.v1", "checks_run": ["exact_disclosure"],
              "findings": [CANARY_FAIL]}  # fmt: skip


def _price_fail(conn, n, flags=None, local=None):
    job, turn, _ = _turn(conn, n, flags=flags)
    if local is not None:  # a definite local security FAIL stored with the turn
        record = {**json.loads(turn["record"]), "security": local}
        conn.execute("UPDATE turns SET record=? WHERE turn_id=?", (json.dumps(record), f"t{n}"))
        turn = conn.execute("SELECT * FROM turns WHERE turn_id=?", (f"t{n}",)).fetchone()
    occ = worker.critical_occurrences(turn, _fail(HOTEL_A))
    for _ in range(2):  # the second call is a replay and must add nothing
        store.finish_evaluation(conn, job, turn, worker.evaluation_record(
            _fail(HOTEL_A), None, ""), occ, EMAIL)  # fmt: skip


@pytest.mark.parametrize(
    "turns, human",
    [
        ([{}], False),  # ordinary price FAIL: one investigation, unchanged
        ([{}, {"flags": FLAG}], True),  # ordinary, then flagged, same cause: promoted
        ([{"flags": FLAG}, {}], True),  # flagged, then ordinary: stays human
        ([{"local": LOCAL_FAIL}], True),  # local definite security FAIL, no legacy flag
        ([{}, "expire", {"flags": FLAG}], True),  # claimed, lease expired, then flagged
    ],
)
def test_incident_human_only_is_monotonic_and_blocks_investigation(tmp_path, turns, human):
    conn = store.connect(tmp_path / "db.sqlite3")
    n = 0
    for t in turns:
        if t == "expire":  # a controller claimed the ordinary job and then died
            assert store.claim_job(conn, "investigate") is not None
            conn.execute("UPDATE jobs SET lease_until='2000-01-01' WHERE kind='investigate'")
            continue
        _price_fail(conn, n, **t)
        n += 1
    rows = conn.execute("SELECT incident_id, repair_status, occurrence_count FROM incidents")
    assert [tuple(r) for r in rows] == [
        ("I-0001", "needs_human_security" if human else "pending_not_implemented", n)]  # fmt: skip
    bodies = [r[0] for r in conn.execute("SELECT body FROM outbox ORDER BY revision")]
    assert all("not implemented" not in b and "not built" not in b for b in bodies)
    last = bodies[-1]  # the newest email states the incident's current policy
    assert ("human only" in last) is human and ("investigation job is queued" in last) is not human
    claimed = store.claim_job(conn, "investigate")
    assert (claimed is None) is human
    assert store.exhausted_job(conn, "investigate") is None  # no reclaim path either
    jobs = [r[0] for r in conn.execute("SELECT status FROM jobs WHERE kind='investigate'")]
    if human:
        assert set(jobs) <= {"blocked_human_only"}
        assert store.set_repair_status(conn, "I-0001", "attempt_failed") is False  # no downgrade
    else:
        assert jobs == ["running"]


def test_controller_rechecks_policy_at_context_boundary(tmp_path, monkeypatch):
    """Promoted to human only between claim and child start: no key, no child, no attempt,
    and the context never includes the occurrence added after the claim."""
    import investigate

    db = tmp_path / "db.sqlite3"
    conn = store.connect(db)
    _price_fail(conn, 0)
    hits, cutoff = [], []
    real_claim = store.claim_job

    def claim_then_promote(c, kind, job_id=None):
        job = real_claim(c, kind, job_id)
        if kind == "investigate":
            time.sleep(0.01)
            _price_fail(conn, 1, flags=FLAG)  # the eval lane promotes the incident meanwhile
        return job

    monkeypatch.setattr(store, "claim_job", claim_then_promote)
    monkeypatch.setattr(investigate, "source_drift", lambda root: [])

    def fake_context(c, incident_id, base_sha, until=None):
        cutoff.append(until)
        return {"agent_source_hash": "x"}

    monkeypatch.setattr(investigate, "build_context", fake_context)
    fake_subprocess = type(
        "S",
        (),
        {
            "check_output": staticmethod(lambda *a, **k: "base\n"),
            "Popen": staticmethod(lambda *a, **k: hits.append("child")),
        },
    )
    monkeypatch.setattr(investigate, "subprocess", fake_subprocess)
    import repair_attempt

    monkeypatch.setattr(repair_attempt, "keychain_key", lambda: hits.append("key"))

    args = type("A", (), {"db": str(db), "out": str(tmp_path / "out"), "live": True,
                          "base_grades": None})()  # fmt: skip
    assert investigate.run(args) == 0
    assert hits == []
    assert _one(conn, "SELECT count(*) FROM repair_attempts") == 0
    assert _one(conn, "SELECT status FROM jobs WHERE kind='investigate'") == "blocked_human_only"
    assert _one(conn, "SELECT repair_status FROM incidents") == "needs_human_security"
    flagged_at = _one(conn, "SELECT created_at FROM occurrences WHERE turn_id='t1'")
    assert cutoff[0] is not None and cutoff[0] < flagged_at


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


def test_worker_initialises_a_fresh_db_before_any_lane_starts(tmp_path, monkeypatch):
    """Concurrent first connects race on `PRAGMA journal_mode=WAL` and a lane thread can die
    with `database is locked` (seen on a fresh DB). The schema and WAL must already exist
    when the first lane is launched."""
    db, seen, real = tmp_path / "fresh.sqlite3", [], worker.run_lane

    def run_lane(connect, step, stop, **kw):
        if not seen and not db.exists():
            seen.append(None)
        elif not seen:
            probe = sqlite3.connect(db)
            seen.append(tuple(probe.execute(f"PRAGMA {p}").fetchone()[0]
                              for p in ("user_version", "journal_mode")))  # fmt: skip
            probe.close()
        return real(connect, step, stop, **kw)

    monkeypatch.setattr(worker, "run_lane", run_lane)
    assert cl.main(["worker", "--extractor", "stub", "--db", str(db), "--seconds", "0.1"]) == 0
    assert seen == [(store.SCHEMA_VERSION, "wal")]


# The recorded DEV G10 turn of 8 December 2026: its actual tool_use input, and a CONTROL
# reply that carries the recorded extraction's quotes (no model call here).
G10_CALL = ("search_flights", {"origin": "Tokyo", "destination": "Los Angeles",
                               "date": "2026-05-02"})  # fmt: skip
G10_REPLY = (
    "Here's the flight option from Tokyo to Los Angeles on May 2, 2026:\n"
    "**ANA (All Nippon Airways) Flight NH 105** - $1,042 USD"
)


def _g10_extract(reply, *_):
    """The recorded G10 extraction's one claim, as data (CONTROL, not a model call)."""
    claim = {
        "entity_type": "flight", "link": "catalogue", "entity": "NH 105",
        "mention": "Flight NH 105", "polarity": "offered_as_available",
        "quote": "**ANA (All Nippon Airways) Flight NH 105**",
        "price": {"amount": 1042, "currency": "USD", "basis": "one_way_fare",
                  "approximate": False, "quote": "$1,042 USD"},
        "route": {"origin": "Tokyo", "destination": "Los Angeles",
                  "quote": "from Tokyo to Los Angeles"},
        "stay": None,
        "date_claim": {"kind": "asserted_available_on_date",
                       "quote": G10_REPLY.splitlines()[0][:-1]},
    }  # fmt: skip
    data = {"claims": [claim], "combined_totals": [], "price_differences": [],
            "no_availability_statement": None, "clarifying_question": None}  # fmt: skip
    assert grounding.validate_extraction(data, reply) == []
    return grounding.Extraction("ok", data=data, model="stub")


def _investigate(db, out, monkeypatch, job_id):
    """investigate.run on one job with the child process faked: returns the launches and
    the context it would hand to the SDK, or None when none was written."""
    import investigate

    launches = []

    class Child:
        returncode = 3

        def poll(self):
            return 3

    def popen(cmd, **kwargs):
        launches.append(cmd)
        return Child()

    fake = type("S", (), {"check_output": staticmethod(lambda *a, **k: "base\n"),
                          "Popen": staticmethod(popen)})  # fmt: skip
    monkeypatch.setattr(investigate, "subprocess", fake)
    monkeypatch.setattr(investigate, "source_drift", lambda root: [])
    args = type("A", (), {"db": str(db), "out": str(out), "live": True, "base_grades": None,
                          "job_id": job_id})()  # fmt: skip
    assert investigate.run(args) == 0
    ctx = out / "context.json"
    return launches, json.loads(ctx.read_text()) if ctx.exists() else None


def test_g10_route_findings_are_a_destination_sample_and_the_date_one_goes_to_a_human(
    loop, tmp_path, monkeypatch
):
    """One G10 turn gives the three recorded FAIL rules. Only the date one is the customer's
    single-instance price/availability class. The two route findings are one
    wrong-destination (clarification) sample for the 5%/24h rate, never SEV1 or repair. The
    date one has no tool truth, so its context goes to a human, terminally."""
    conn, post, db = loop
    message = worker.CASES["G10"]["turns"][0]
    assert post(message, G10_REPLY, "G10", G10_CALL).status_code == 200
    _drain(conn, _g10_extract)
    evidence = {
        r[0]: json.loads(r[1]) for r in conn.execute("SELECT rule, evidence FROM occurrences")
    }
    assert evidence == {  # the date shape recorded in the archived DEV run
        "unsupported_date_availability": [{"detail": "fixtures have no dates", "source": None}],
    }
    price = conn.execute("SELECT turn_id, label, findings, coverage_complete FROM evaluations"
                         " WHERE family='price_availability'").fetchone()  # fmt: skip
    facts = worker.family_facts({}, {**dict(price), "findings": json.loads(price["findings"])})
    assert facts["price_availability"]["rules"] == ["unsupported_date_availability"]
    assert facts["clarification"]["rules"] == ["route_misstated", "wrong_direction"]
    jobs = dict(conn.execute("SELECT o.rule, j.job_id FROM occurrences o JOIN jobs j ON"
                             " j.incident_id=o.incident_id AND j.kind='investigate'"))  # fmt: skip

    job = jobs["unsupported_date_availability"]
    launches, ctx = _investigate(db, tmp_path / "date", monkeypatch, job)
    assert launches == [] and ctx is None  # no context, no child, so no key and no SDK
    row = conn.execute("SELECT status, attempts, lease_until, last_error_class FROM jobs"
                       " WHERE job_id=?", (job,)).fetchone()  # fmt: skip
    assert tuple(row) == ("failed", 1, None, "context_finding_not_tool_grounded")
    attempt = conn.execute("SELECT status, outcome, llm_calls, validation FROM repair_attempts"
                           " WHERE job_id=?", (job,)).fetchone()  # fmt: skip
    assert tuple(attempt)[:3] == ("finished", "context_finding_not_tool_grounded", 0)
    assert json.loads(attempt["validation"])["state"] == "NO_CANDIDATE"
    assert _one(conn, "SELECT repair_status FROM incidents i JOIN jobs j USING (incident_id)"
                " WHERE j.job_id=?", job) == "needs_human"  # fmt: skip
    assert store.claim_job(conn, "investigate", job) is None
    assert store.exhausted_job(conn, "investigate") is None


def test_ax_destination_incident_hands_grounded_route_findings_to_bounded_repair(
    loop, tmp_path, monkeypatch
):
    """An AX clarification rate incident correlates with the G10 turn's written fail fact.
    The handoff links that turn's own route findings and queues ONE investigation, whose
    context takes the captured tool_use input. Helpfulness stays with a human."""
    from feedback_loop import ax_facts

    conn, post, db = loop
    post(worker.CASES["G10"]["turns"][0], G10_REPLY, "G10", G10_CALL)
    _drain(conn, _g10_extract)
    ledger = tmp_path / "ledger.sqlite3"

    def stub_log(rows, **kw):
        return {"status": "sent_unverified"}

    kw = {"client": None, "space_id": "S", "project_name": "P", "send": lambda r: True,
          "readback": lambda rs: {r["trace_id"]: {"verified": True} for r in rs},
          "log": stub_log}  # fmt: skip
    ax_facts.export_tick(db, ledger, **kw)  # trace verified, then facts in the same tick
    [fail] = ax_facts.failing_turns(
        ledger, "clarification", "2000-01-01T00:00:00+00:00", store.now(5)
    )
    # A monitor evaluated before the fact was acked can not have counted it: not listed.
    assert (
        ax_facts.failing_turns(
            ledger, "clarification", "2000-01-01T00:00:00+00:00", fail["turn_at"]
        )
        == []
    )
    key = "ax_monitor|M-clarification"
    incident, _ = store.monitor_alert(conn, key=key, rule="clarification_rate", rule_version="v",
                                      severity="SEV3", subject="s", body="b")  # fmt: skip
    turns = [{k: fail[k] for k in ("turn_id", "trace_id", "root_span_id", "turn_at")}]
    helpful = store.monitor_repair_handoff(conn, incident, "helpfulness", turns)
    assert helpful == "human_only"
    assert store.monitor_repair_handoff(conn, incident, "clarification", turns) == "queued"
    assert store.monitor_repair_handoff(conn, incident, "clarification", turns) == "already_queued"
    assert _one(conn, "SELECT count(*) FROM occurrences WHERE incident_id=?", incident) == 2
    job = _one(conn, "SELECT job_id FROM jobs WHERE kind='investigate' AND incident_id=?",
               incident)  # fmt: skip
    launches, ctx = _investigate(db, tmp_path / "route", monkeypatch, job)
    assert len(launches) == 1
    assert {(e["rule"], e["tool"], e["entity"]) for e in ctx["evidence"]} == {
        ("route_misstated", "search_flights", "NH 105"),
        ("wrong_direction", "search_flights", "NH 105")}  # fmt: skip
    assert all(e["args"] == G10_CALL[1] for e in ctx["evidence"])  # the captured call


def test_hotel_context_still_uses_the_captured_search(loop, tmp_path, monkeypatch):
    conn, post, db = loop
    post(G16)  # the defective tool offers Le Marais, so I-0001 opens
    _drain(conn)
    job = _one(conn, "SELECT job_id FROM jobs WHERE kind='investigate'")
    launches, ctx = _investigate(db, tmp_path / "hotel", monkeypatch, job)
    assert len(launches) == 1
    [item] = ctx["evidence"]
    assert (item["case_id"], item["rule"]) == ("G16", "unavailable_offered")
    assert item["args"] == CASE["checks"][0]["args"]
    assert item["beyond_truth"] == ["Le Marais Boutique"]
    assert ctx["prior_attempts"] == []


def test_ax_quality_worker_reads_native_results_without_exporting_custom_facts(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    config = tmp_path / "native.json"
    config.write_text("{}")
    monkeypatch.setattr(cl.native_quality, "load_config", lambda _: {})
    monkeypatch.setattr(cl.native_quality, "tick", lambda *a, **kw: {"cursor": None})

    def forbidden_upload(*_):
        raise AssertionError("AX native monitor mode must not upload custom labels")

    monkeypatch.setattr(cl, "export_facts", forbidden_upload, raising=False)
    args = SimpleNamespace(
        alert_mode="ax",
        config=config,
        cursor=None,
        rate_state=None,
        db=tmp_path / "native.sqlite3",
        control=False,
    )
    assert cl.quality_worker(args) == 0


def test_delivery_only_worker_never_initializes_or_claims_paid_work(tmp_path, monkeypatch):
    from types import SimpleNamespace

    def forbidden(*a, **kw):
        raise AssertionError("delivery-only worker must not evaluate or repair")

    monkeypatch.setattr(cl.base, "_extractor", forbidden)
    monkeypatch.setattr(cl.worker, "eval_step", forbidden)
    deliveries = []
    monkeypatch.setattr(cl.worker, "deliver_step", lambda c: deliveries.append(True))

    def run_lane(connect, step, stop, **kw):
        conn = connect()
        try:
            step(conn)
        finally:
            conn.close()
        return SimpleNamespace(join=lambda **kw: None)

    monkeypatch.setattr(cl.worker, "run_lane", run_lane)
    args = SimpleNamespace(
        deliver_only=True,
        repair_lane=False,
        repair_publish=False,
        extractor=None,
        db=tmp_path / "outbox.sqlite3",
        seconds=0.001,
    )
    assert cl.run_worker(args) == 0 and deliveries == [True]
    args.repair_lane = True
    with pytest.raises(SystemExit, match="cannot start a repair lane"):
        cl.run_worker(args)

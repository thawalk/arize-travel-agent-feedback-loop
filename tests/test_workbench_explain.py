"""The staff drilldown exposes selected saved evidence, not raw record exports."""

import hashlib
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedback_loop import store
from feedback_loop.workbench import make_router, snapshot
from feedback_loop.workbench_explain import timeline

TURN = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
EVAL = "33333333-3333-4333-8333-333333333333"
PRIVATE = "PRIVATE-UNKNOWN-FIELD"


def evidence_db(tmp_path):
    db = tmp_path / "evidence.sqlite3"
    c = store.connect(db)
    messages = [
        {"role": "user", "content": "Hotels in Paris?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool1",
                    "name": "search_hotels",
                    "input": {"city": "Paris", "headers": PRIVATE},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool1",
                    "content": json.dumps(
                        [{"name": "Hotel A", "price_per_night_usd": 100, "secret": PRIVATE}]
                    ),
                }
            ],
        },
        {"role": "system", "content": PRIVATE},
    ]
    record = {
        "payload": {
            "user_message": "Hotels in Paris?",
            "reply": "Hotel A is $100/night.",
            "messages": messages,
        },
        "headers": PRIVATE,
    }
    for tid, privacy, session in [(TURN, "ok", "s1"), (OTHER, "failed", "s2")]:
        c.execute(
            "INSERT INTO turns (turn_id,trace_id,session_id,traffic_class,scenario_id,"
            "http_status,privacy_status,record,created_at) VALUES (?,?,?,'live','G16',"
            "200,?,?,?)",
            (tid, tid, session, privacy, json.dumps(record), "2026-01-01"),
        )
    claims = [
        {
            "entity": "Hotel A",
            "entity_type": "hotel",
            "quote": "Hotel A is $100/night.",
            "link": "catalogue",
            "raw": PRIVATE,
            "price": {
                "amount": 100,
                "currency": "USD",
                "basis": "per_night",
                "quote": "$100/night",
                "headers": PRIVATE,
            },
        },
        {
            "entity": PRIVATE,
            "quote": PRIVATE,
            "price": {"quote": PRIVATE, "amount": PRIVATE, "approximate": PRIVATE},
        },
    ]
    for eid, turn, family, label in [
        (EVAL, TURN, "price_availability", "FAIL"),
        ("44444444-4444-4444-8444-444444444444", TURN, "security", "UNKNOWN"),
        ("55555555-5555-4555-8555-555555555555", OTHER, "price_availability", "FAIL"),
    ]:
        c.execute(
            "INSERT INTO evaluations VALUES (?,?,? ,?,'v1',?,NULL,?,?,NULL,"
            "'2026-01-01','contract','source',0)",
            (
                eid,
                turn,
                eid,
                family,
                label,
                json.dumps(
                    [{"category": "semantic_missing", "outcome": "UNKNOWN", "raw": PRIVATE}]
                ),
                json.dumps(
                    {
                        "status": "ok",
                        "model": "stub",
                        "errors": [],
                        "data": {
                            "claims": claims,
                            "combined_totals": [
                                {
                                    "amount": 100,
                                    "currency": PRIVATE,
                                    "quote": PRIVATE,
                                    "components": [
                                        {
                                            "entity": PRIVATE,
                                            "mention": PRIVATE,
                                            "entity_type": PRIVATE,
                                            "link": PRIVATE,
                                            "basis": PRIVATE,
                                        }
                                    ],
                                }
                            ],
                        },
                        "raw": PRIVATE,
                    }
                ),
            ),
        )
    c.close()
    return db


def test_summary_and_lazy_explanation_are_scoped_read_only(tmp_path):
    db = evidence_db(tmp_path)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    state = snapshot(db, "development")
    summary = state["run_summary"]
    assert (summary["requests"], summary["conversations"], summary["evaluations"]) == (2, 2, 3)
    assert summary["label_counts"] == {"FAIL": 2, "UNKNOWN": 1}
    assert "Hotels in Paris" not in json.dumps(state)
    app = FastAPI()
    app.include_router(make_router(db, source="development"))
    client = TestClient(app)
    got = client.get(f"/ops/evaluations/{EVAL}")
    assert got.status_code == 200 and PRIVATE not in got.text
    d = got.json()
    assert d["question"] == "Hotels in Paris?" and d["reply"] == "Hotel A is $100/night."
    assert d["tool_calls"][0]["arguments"] == {"city": "Paris"}
    assert d["tool_calls"][0]["result"] == [{"name": "Hotel A", "price_per_night_usd": 100}]
    assert d["claims"][0]["price"]["quote"] == "$100/night"
    assert d["findings"][0]["rule"] == "semantic_missing"
    assert "No semantic security assessment" in d["findings"][0]["explanation"]
    failed = client.get("/ops/evaluations/55555555-5555-4555-8555-555555555555").json()
    assert failed["available"] is False and failed["reply"] is None and not failed["claims"]
    assert "Hotels in Paris" not in json.dumps(failed)
    assert client.get("/ops/evaluations/not-an-id").status_code == 422
    assert client.get("/ops/evaluations/66666666-6666-4666-8666-666666666666").status_code == 404
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_timeline_preserves_old_validation_and_deduplicates_status_observations():
    receipt = {
        "kind": "incident_ci_sync.v1",
        "observed_at": "2026-01-03T00:00:00Z",
        "ci_status": "accepted",
        "mode": "cached_evidence",
        "verdict": "ACCEPT",
        "pr_state": "open",
    }
    incident = {
        "incident_id": "I-0001",
        "occurrences": [],
        "repair_attempts": [
            {
                "job_id": "j",
                "created_at": "2026-01-01T01:00:00Z",
                "outcome": "submitted",
                "validation_state": "BLOCKED",
                "updated_at": "2026-01-04",
            }
        ],
    }
    validation = {
        "j": json.dumps(
            {"ci_receipts": [receipt, receipt | {"observed_at": "2026-01-04T00:00:00Z"}]}
        )
    }
    rows = timeline(
        incident, [], [{"job_id": "j", "finished_at": "2026-01-02T00:00:00Z"}], [], validation
    )
    assert len(rows) == 4
    assert [r["status"] for r in rows] == ["started", "BLOCKED", "ACCEPT", "open"]
    assert rows[1]["at"].startswith("2026-01-02")
    assert rows[2]["at"].startswith("2026-01-04")
    assert "no new agent answers" in rows[2]["description"]
    assert "not PR creation" in rows[3]["description"]


def test_unverified_ci_observation_never_becomes_accept_and_runs_do_not_merge():
    receipt = {
        "kind": "incident_ci_sync.v1",
        "observed_at": "2026-01-03T00:00:00Z",
        "mode": "cached_evidence",
        "verdict": "ACCEPT",
        "ci_status": "accepted",
        "run_id": 1,
        "candidate_sha": "a",
    }
    incident = {"incident_id": "I-0001", "occurrences": [], "repair_attempts": [{"job_id": "j"}]}
    receipts = [
        receipt,
        receipt | {"run_id": 2, "candidate_sha": "b"},
        receipt | {"observed_at": "2026-01-04T00:00:00Z", "ci_status": "read_failed"},
    ]
    rows = timeline(incident, [], [], [], {"j": json.dumps({"ci_receipts": receipts})})
    assert len(rows) == 3
    assert [r["status"] for r in rows] == ["ACCEPT", "ACCEPT", "read_failed"]
    assert rows[-1]["title"] == "GitHub status not verified"


def test_timeline_sorts_offsets_as_actual_utc_time():
    incident = {
        "incident_id": "I-0001",
        "repair_attempts": [],
        "occurrences": [
            {"turn_id": "a", "created_at": "2026-01-01T10:00:00+08:00"},
            {"turn_id": "b", "created_at": "2026-01-01T03:00:00Z"},
        ],
    }
    rows = timeline(incident, [], [], [], {})
    assert [r["turn_id"] for r in rows] == ["a", "b"]
    assert rows[0]["at"] == "2026-01-01T02:00:00+00:00"


def test_timeline_keeps_each_accepted_email_and_repair_attempt():
    incident = {
        "incident_id": "I-0005",
        "occurrences": [],
        "repair_attempts": [
            {
                "job_id": "repair-1",
                "created_at": "2026-01-01T02:00:00Z",
                "outcome": "submitted",
                "validation_state": "BLOCKED",
            },
            {
                "job_id": "repair-2",
                "created_at": "2026-01-01T04:00:00Z",
                "outcome": "submitted",
                "validation_state": "BLOCKED",
            },
        ],
    }
    mails = [
        {
            "incident_id": "I-0005",
            "dedupe_key": "I-0005:r1",
            "message_id": "<first>",
            "revision": 1,
            "accepted_at": "2026-01-01T01:00:00Z",
            "status": "accepted",
        },
        {
            "incident_id": "I-0005",
            "dedupe_key": "I-0005:r2",
            "message_id": "<second>",
            "revision": 2,
            "accepted_at": "2026-01-01T03:00:00Z",
            "status": "accepted",
        },
    ]
    jobs = [
        {"job_id": "repair-1", "finished_at": "2026-01-01T02:30:00Z"},
        {"job_id": "repair-2", "finished_at": "2026-01-01T04:30:00Z"},
    ]
    rows = timeline(incident, [], jobs, mails, {})
    alerts = [r for r in rows if r["kind"] == "alert"]
    assert len(alerts) == 2
    assert [r["revision"] for r in alerts] == [1, 2]
    assert [r["message_id"] for r in alerts] == ["<first>", "<second>"]
    assert "Incident revision 1" in alerts[0]["description"]
    assert "Incident revision 2" in alerts[1]["description"]
    assert [r["at"] for r in alerts] == ["2026-01-01T01:00:00+00:00", "2026-01-01T03:00:00+00:00"]
    assert len([r for r in rows if r["kind"] == "repair"]) == 2
    assert len([r for r in rows if r["kind"] == "local_validation"]) == 2


def test_security_parts_keep_local_and_native_results_separate(tmp_path):
    from feedback_loop.workbench_explain import security_breakdown

    audit = {
        "schema": "security_local_audit.v1",
        "checks_run": ["exact_disclosure", "privacy_detector"],
        "findings": [],
    }
    db = evidence_db(tmp_path)
    conn = store.connect(db)
    record = json.loads(
        conn.execute("SELECT record FROM turns WHERE turn_id=?", (TURN,)).fetchone()[0]
    )
    record["security"] = audit
    conn.execute("UPDATE turns SET record=? WHERE turn_id=?", (json.dumps(record), TURN))
    conn.close()
    row = next(e for e in snapshot(db, "development")["evaluations"] if e["family"] == "security")
    assert row["label"] == "UNKNOWN"
    assert row["security_breakdown"]["local"]["label"] == "PASS"
    assert all(c["completed"] for c in row["security_breakdown"]["local"]["checks"])
    assert row["security_breakdown"]["ax"]["label"] is None
    assert "pending or unavailable" in row["security_breakdown"]["ax"]["description"]
    assert security_breakdown(None, "PASS")["local"]["label"] == "UNKNOWN"
    assert security_breakdown({**audit, "checks_run": []}, "PASS")["local"]["label"] == "UNKNOWN"
    audit["findings"] = [{"category": "suspected_pii", "outcome": "UNKNOWN", "count": 1}]
    assert security_breakdown(audit, "PASS")["local"]["label"] == "UNKNOWN"
    audit["findings"] = [
        {"category": "canary_disclosure", "outcome": "FAIL", "count": 1, "secret": PRIVATE}
    ]
    got = security_breakdown(audit, "PASS")
    assert got["local"]["label"] == "FAIL"
    assert got["ax"]["label"] == "PASS"
    assert PRIVATE not in json.dumps(got)
    assert security_breakdown(audit, "UNKNOWN")["ax"]["label"] == "UNKNOWN"
    assert security_breakdown(audit, PRIVATE)["ax"]["label"] is None


def test_preliminary_repair_progress_requires_bound_run(tmp_path):
    from feedback_loop.workbench_explain import PRELIMINARY_EVIDENCE, repair_progress

    attempt = {
        "job_id": "job1",
        "incident_id": "I-0005",
        "base_sha": "a" * 40,
        "patch_sha256": "b" * 64,
        "validation_state": "BLOCKED",
        "regression_on_base": "failed",
        "regression_on_candidate": "passed",
        "unit_on_candidate": "passed",
        "boundary_base_disagree": [],
        "boundary_candidate_disagree": [],
    }
    preliminary = {"evidence": PRELIMINARY_EVIDENCE}
    assert repair_progress(attempt, preliminary)["evaluation"] == "Not recorded"
    assert repair_progress(attempt, {})["preliminary"] is False
    assert "BLOCKED" in repair_progress(attempt, {})["title"]
    events = [
        {"phase": "preflight", "job_id": "job1", "incident_id": "I-0005", "main_sha": "a" * 40},
        {"phase": "grade_started", "at": "2026-12-09T03:59:43+00:00"},
    ]
    (tmp_path / "journal.jsonl").write_text("\n".join(map(json.dumps, events)))
    proposal = {k: attempt[k] for k in ("incident_id", "base_sha", "patch_sha256")}
    (tmp_path / "proposal.json").write_text(json.dumps(proposal))
    started = repair_progress(attempt, preliminary, tmp_path)
    assert started["development"] == "Passed"
    assert started["evaluation"] == "Started · awaiting final result"
    assert "does not confirm" in started["note"]
    proposal["patch_sha256"] = "c" * 64
    (tmp_path / "proposal.json").write_text(json.dumps(proposal))
    assert repair_progress(attempt, preliminary, tmp_path)["evaluation"] == "Not recorded"


def test_full_repair_verdict_is_bound_and_preliminary_history_remains(tmp_path):
    from feedback_loop import candidate_grade as cg
    from feedback_loop.workbench_explain import PRELIMINARY_EVIDENCE, repair_progress

    attempt = {
        "job_id": "job1",
        "incident_id": "I-0005",
        "base_sha": "a" * 40,
        "patch_sha256": "b" * 64,
        "validation_state": "BLOCKED",
    }
    proposal = {k: attempt[k] for k in ("incident_id", "base_sha", "patch_sha256")}
    (tmp_path / "proposal.json").write_text(json.dumps(proposal))
    grade = cg.seal(
        {"kind": "candidate_verdict", **proposal, "verdict": "BLOCKED"}, "verdict_sha256"
    )
    seal = grade["verdict_sha256"]
    (tmp_path / "grade").mkdir()
    file = tmp_path / "grade" / (seal + ".json")
    file.write_text(json.dumps(grade))
    events = [
        {"phase": "preflight", "job_id": "job1", "incident_id": "I-0005", "main_sha": "a" * 40},
        {"phase": "grade_started", "at": "2026-12-09T03:59:43+00:00"},
        {"phase": "grade_done", "bound": True, "verdict_sha256": seal},
    ]
    (tmp_path / "journal.jsonl").write_text("\n".join(map(json.dumps, events)))
    result = repair_progress(attempt, {"evidence": PRELIMINARY_EVIDENCE}, tmp_path)
    assert result["preliminary"] is True
    assert result["verdict"] == "BLOCKED"
    assert result["title"] == "Full local evaluation: BLOCKED"
    assert attempt["validation_state"] == "BLOCKED"
    grade["verdict"] = "ACCEPT"
    file.write_text(json.dumps(grade))
    assert repair_progress(attempt, {"evidence": PRELIMINARY_EVIDENCE}, tmp_path)["verdict"] is None


def test_repair_progress_uses_coordinator_writeback_without_run_directory():
    from feedback_loop.workbench_explain import PRELIMINARY_EVIDENCE, repair_progress

    attempt = {"patch_sha256": "b" * 64, "validation_state": "BLOCKED"}
    for verdict in ("ACCEPT", "BLOCKED"):
        validation = {
            "evidence": PRELIMINARY_EVIDENCE,
            "host_grade": {"verdict_sha256": "c" * 64, "verdict": verdict},
        }
        progress = repair_progress(attempt, validation)
        assert progress["verdict"] == verdict
        assert progress["evaluation"] == "Finished"
        assert progress["title"] == "Recorded local result: " + verdict
    validation["coordinator"] = {"state": "needs_human", "reason": "unfinished_after:grade_started"}
    progress = repair_progress(attempt, validation)
    assert progress["workflow"]["state"] == "needs_human"
    assert progress["verdict"] == "BLOCKED"
    del validation["host_grade"]
    assert repair_progress(attempt, validation)["evaluation"].startswith("Stopped")
    none = repair_progress({"validation_state": "NO_CANDIDATE"}, {"evidence": PRELIMINARY_EVIDENCE})
    assert none["patch"] == "Not proposed"
    assert none["title"] == "No patch proposed"
    assert none["evaluation"] == "Not started"
    validation["host_grade"] = {"verdict": None, "reasons": ["host_grade_unbound"]}
    del validation["coordinator"]
    unbound = repair_progress(attempt, validation)
    assert unbound["verdict"] is None
    assert "unavailable" in unbound["title"]
    assert not unbound["evaluation"].startswith("Started")
    rows = timeline(
        {"incident_id": "I-0005", "repair_attempts": [{"job_id": "j", "repair_progress": none}]},
        [],
        [{"job_id": "j", "finished_at": "2026-12-09T04:00:00+00:00"}],
        [],
        {},
    )
    assert any(r["title"] == "No patch proposed" for r in rows)
    assert not any(r["title"] == "Patch proposed" for r in rows)


def test_repair_progress_recognises_terminal_needs_human_journal(tmp_path):
    from feedback_loop.workbench_explain import PRELIMINARY_EVIDENCE, repair_progress

    attempt = {
        "job_id": "job1",
        "incident_id": "I-0005",
        "base_sha": "a" * 40,
        "patch_sha256": "b" * 64,
        "validation_state": "BLOCKED",
    }
    (tmp_path / "proposal.json").write_text(
        json.dumps({k: attempt[k] for k in ("incident_id", "base_sha", "patch_sha256")})
    )
    events = [
        {"phase": "preflight", "job_id": "job1", "incident_id": "I-0005", "main_sha": "a" * 40},
        {"phase": "grade_started", "at": "2026-12-09T03:59:43+00:00"},
        {"phase": "needs_human", "reason": "unfinished_after:grade_started"},
    ]
    (tmp_path / "journal.jsonl").write_text("\n".join(map(json.dumps, events)))
    progress = repair_progress(attempt, {"evidence": PRELIMINARY_EVIDENCE}, tmp_path)
    assert progress["evaluation"].startswith("Stopped")
    assert progress["workflow"]["state"] == "needs_human"


def test_local_accept_does_not_replace_terminal_workflow():
    from feedback_loop.workbench_explain import PRELIMINARY_EVIDENCE, repair_progress

    attempt = {"patch_sha256": "b" * 64, "validation_state": "BLOCKED"}
    for reason, description in (
        ("preconditions:target_not_fixed", "Publication preconditions were not met."),
        ("publish_not_requested", "Publication was not requested."),
    ):
        validation = {
            "evidence": PRELIMINARY_EVIDENCE,
            "host_grade": {"verdict_sha256": "c" * 64, "verdict": "ACCEPT"},
            "coordinator": {"state": "stopped", "reason": reason},
        }
        result = repair_progress(attempt, validation)
        assert result["verdict"] == "ACCEPT"
        assert result["title"] == "Recorded local result: ACCEPT"
        assert result["workflow"] == {"state": "stopped", "description": description}


def test_grading_stage_uses_observed_ci_status_and_distinguishes_an_explicit_stop():
    from feedback_loop.workbench_explain import PRELIMINARY_EVIDENCE, repair_progress

    attempt = {"patch_sha256": "a" * 64}
    validation = {"evidence": PRELIMINARY_EVIDENCE}

    def github():
        return repair_progress(attempt, validation)["github"]

    assert github() == "No dispatch recorded"
    validation["coordinator"] = {"state": "stopped", "reason": "host_grade_not_accept"}
    assert github().startswith("Not submitted")
    validation["publication"] = {"status": "dispatched", "run_id": 7}
    assert github().startswith("Dispatch recorded")
    for status, expected in (
        ("queued", "Queued"),
        ("in_progress", "Running"),
        ("completed", "Completed"),
    ):
        validation["github_observation"] = {"status": status, "run_id": 9}
        assert github().startswith("Dispatch recorded")
        validation["github_observation"]["run_id"] = 7
        assert github() == expected


def test_grading_summary_preserves_case_privacy_and_distinguishes_unknowns_from_failures():
    from feedback_loop.grade_display import grade_summary

    row = {"passes": 2, "repeats": 3, "inconclusive": 1}
    body = {
        "verdict": "BLOCKED",
        "blocking_reasons": ["inconclusive:secret-case"],
        "inventory": {"cases": {"secret-case": {"split": "held_out"}}},
        "per_case": {"secret-case": {"base": {"passes": 3}, "candidate": row}},
    }
    assert grade_summary(body) == {
        "result": "Inconclusive",
        "cases": 1,
        "passes": 2,
        "repeats": 3,
        "inconclusive": 1,
    }
    row["passes"] = 1
    assert grade_summary(body)["result"] == "Failed"
    assert grade_summary({"verdict": "BLOCKED", "blocking_reasons": ["sandbox_unavailable"]}) == {
        "result": "Blocked"
    }

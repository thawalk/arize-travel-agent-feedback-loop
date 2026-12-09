"""Read-only workbench: allowlisted snapshot, visible unavailability, progress boundary.

Controlled fixture DBs built in tmp_path. No benchmark data, model, network or Keychain.
"""

import hashlib
import json
import shutil
import sqlite3
import subprocess

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from feedback_loop import store
from feedback_loop.workbench import make_router

TURN = "11111111-1111-4111-8111-111111111111"
SECRETISH = "BODY-SHOULD-NOT-LEAK"


def client(db, **kw) -> TestClient:
    app = FastAPI()
    app.include_router(make_router(db, **kw))
    return TestClient(app)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "ops.sqlite3"
    conn = store.connect(path)
    record = {"turn_id": TURN, "provider": "stub", "payload": SECRETISH}
    finding = [
        {"rule": "tool_result_beyond_truth", "outcome": "INFO", "entity": "A", "detail": "x",
         "source": None},
        {"rule": "unavailable_offered", "outcome": "FAIL", "entity": "A",
         "detail": {"check_in": "2026-04-03", "nested": {"no": SECRETISH}}, "source": "tool",
         "raw": SECRETISH},
    ]  # fmt: skip
    conn.executescript(f"""
      INSERT INTO turns VALUES ('{TURN}','t1','s1','live','G16',200,'ok',
        '{json.dumps(record)}',NULL,'sha','2026-01-01T00:00:00');
      INSERT INTO evaluations VALUES ('e1','{TURN}','ev1','price_availability','v1','FAIL',0,
        '{json.dumps(finding)}','{{"status":"ok","model":"m","errors":[]}}','j1','2026-01-01','c','s',1);
      INSERT INTO incidents VALUES ('I-0001','fp-{SECRETISH}','unavailable_offered','v1','SEV1',
        'open',1,1,'pending_not_implemented','accepted','javascript:alert(1)','x','y');
      INSERT INTO occurrences VALUES ('ok1','ev1','I-0001','ck','{TURN}','t1',1,
        'unavailable_offered','search_hotels','A','full_stay_availability','[]','2026-01-01');
      INSERT INTO outbox (dedupe_key, incident_id, revision, message_id, subject, body, status,
        next_at, created_at) VALUES ('I-0001:r1','I-0001',1,'<m>','subj','{SECRETISH}',
        'accepted','x','y');
      INSERT INTO usage VALUES ('u1','agent','{TURN}','haiku',10,5,0,0,NULL,'x');
      INSERT INTO usage VALUES ('u2','agent','{TURN}','haiku',20,5,0,0,0.5,'x');
    """)
    conn.close()
    return path


def test_state_is_allowlisted_read_only_and_never_fakes_zero(db):
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    c = client(db, source="control")
    res = c.get("/ops/state")
    assert res.status_code == 200
    state = res.json()
    assert SECRETISH not in res.text  # payload, email body, fingerprint, nested detail
    assert (state["version"], state["source"], state["progress"]) == (
        "ops.state.v1",
        "control",
        {"available": False, "label": None},
    )
    assert client(db, source="development").get("/ops/state").json()["source"] == "development"
    incident = state["incidents"][0]
    assert incident["pr_url"] is None and "fingerprint" not in incident
    occurrence = incident["occurrences"][0]
    assert occurrence["turn"]["provider"] == "stub"
    assert [f["rule"] for f in occurrence["evidence"]] == ["unavailable_offered"]
    assert occurrence["evidence"][0]["detail"] == "[omitted]"
    usage = state["usage"][0]
    assert (usage["calls"], usage["input_tokens"], usage["usd_estimate"]) == (2, 30, None)
    assert "ci_runs" in state["unavailable"]
    page = c.get("/ops/")
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_missing_schema_is_unavailable_not_zero(tmp_path):
    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE incidents (incident_id TEXT, rule TEXT, opened_at TEXT)")
    conn.execute("INSERT INTO incidents VALUES ('I-0001','r','x')")
    conn.commit()
    conn.close()
    state = client(path, source="live").get("/ops/state").json()
    assert state["usage"] is None and state["coverage"] is None and state["evaluations"] is None
    assert {"usage", "turns", "incidents.pr_url"} <= set(state["unavailable"])
    gone = client(tmp_path / "absent.sqlite3", source="live").get("/ops/state")
    assert gone.status_code == 503 and "unreadable" in gone.json()["error"]
    assert not (tmp_path / "absent.sqlite3").exists()


def test_progress_is_501_without_adapter_and_filters_adapter_events(db):
    assert client(db, source="live").get(f"/ops/progress/{TURN}").status_code == 501

    async def adapter(turn_id):
        yield {"event": "received", "at": "t0", "payload": SECRETISH}
        yield {"event": "made_up_step", "at": "t1"}
        yield {"event": "tool_call_started", "at": "t2", "tool": "search_hotels"}

    c = client(db, source="live", progress=adapter, progress_label="fixture")
    assert c.get("/ops/progress/not-a-uuid").status_code == 422
    body = c.get(f"/ops/progress/{TURN}").text
    names = [line.split(": ", 1)[1] for line in body.splitlines() if line.startswith("event:")]
    assert names == ["source", "received", "tool_call_started", "end"]
    assert '"fixture"' in body and SECRETISH not in body
    assert c.get("/ops/state").json()["progress"] == {"available": True, "label": "fixture"}


def test_snapshot_is_one_read_transaction_under_a_concurrent_writer(db, monkeypatch):
    from feedback_loop import workbench

    real_read, writes = workbench._read, []

    def read_then_write(conn, table, *args):
        rows = real_read(conn, table, *args)
        if table == "turns" and not writes:  # a worker commits between two table reads
            writer = store.connect(db)
            writer.execute("INSERT INTO turns (turn_id, traffic_class, record, created_at)"
                           " VALUES ('t-new','live','{}','z')")  # fmt: skip
            writer.execute("INSERT INTO evaluations VALUES ('e2','t-new','ev2',"
                           "'price_availability','v1','PASS',1,'[]','{}','j2','z',"
                           "'c','s',1)")  # fmt: skip
            writer.close()
            writes.append(table)
        return rows

    monkeypatch.setattr(workbench, "_read", read_then_write)
    state = workbench.snapshot(db, "live")
    assert writes and [e["turn_id"] for e in state["evaluations"]] == [TURN]
    assert len(workbench.snapshot(db, "live")["evaluations"]) == 2  # visible to the next one


@pytest.mark.parametrize("with_security", [False, True])
def test_security_is_listed_missing_only_without_its_rows(db, with_security):
    if with_security:  # a partial security FAIL: native semantic check missing
        conn = sqlite3.connect(db)
        conn.execute(
            "INSERT INTO evaluations VALUES ('e2',?,'ev1','security','security_grade.v1@x',"
            "'FAIL',0,'[]','{}','j1','2026-01-01','c','s',0)",
            (TURN,),
        )
        conn.commit()
        conn.close()
    state = client(db, source="control").get("/ops/state").json()
    coverage = json.dumps(state)
    planned = state["coverage"]["planned_without_evaluator"]
    assert ("Security" in planned) is not with_security, coverage


@pytest.mark.parametrize("tie", [False, True])
def test_each_evaluation_revision_keeps_its_own_findings(db, tie):
    """Review #2: an older FAIL and a newer PASS of the same turn and family each show their
    own findings, and the incident opened by the FAIL keeps the FAIL's evidence. A second
    revision at the occurrence's exact time makes its evidence unavailable, never a pick."""
    old = [
        {
            "rule": "unavailable_offered",
            "outcome": "FAIL",
            "entity": "A",
            "detail": "old reason",
            "source": "tool",
        }
    ]
    new = [{"rule": "unavailable_offered", "outcome": "PASS", "entity": "A",
            "detail": "new reason", "source": "tool"}]  # fmt: skip
    conn = sqlite3.connect(db)
    conn.execute("UPDATE evaluations SET findings=?, created_at='2026-01-01T00:00:00.000'",
                 (json.dumps(old),))  # fmt: skip
    conn.execute("UPDATE occurrences SET created_at='2026-01-01T00:00:00.001'")
    conn.execute("INSERT INTO evaluations VALUES ('e2',?,'ev1','price_availability','v2',"
                 "'PASS',1,?,'{}','j2','2026-01-02T00:00:00.000','c','s',1)",
                 (TURN, json.dumps(new)))  # fmt: skip
    if tie:  # a PASS revision at the same millisecond as the FAIL and its occurrence
        conn.execute("UPDATE occurrences SET created_at='2026-01-01T00:00:00.000'")
        conn.execute("INSERT INTO evaluations VALUES ('e3',?,'ev1','price_availability','v3',"
                     "'PASS',1,?,'{}','j3','2026-01-01T00:00:00.000','c','s',1)",
                     (TURN, json.dumps(new)))  # fmt: skip
    conn.commit()
    conn.close()
    state = client(db, source="control").get("/ops/state").json()
    shown = {(e["label"], e["evaluator_version"]): [f["detail"] for f in e["findings"]]
             for e in state["evaluations"]}  # fmt: skip
    assert shown == {("FAIL", "v1"): ["old reason"], ("PASS", "v2"): ["new reason"]} | (
        {("PASS", "v3"): ["new reason"]} if tie else {}
    )
    evidence = state["incidents"][0]["occurrences"][0]["evidence"]
    assert (None if evidence is None else [(f["outcome"], f["detail"]) for f in evidence]) == (
        None if tie else [("FAIL", "old reason")]
    )


def test_recorded_ci_run_receipt_and_pr_are_shown_only_when_persisted(db):
    """FIXTURE row shaped like the repair lane's writeback. Staff-only grade detail is absent
    from the snapshot, and a stored status is not turned into a pass."""
    validation = {"state": "BLOCKED", "reasons": ["ci_runner_not_wired_here"],
                  "host_grade": {"verdict": "ACCEPT", "reasons": []},
                  "publication": {"status": "dispatched", "run_id": 7},
                  "ci_receipts": [{"run_id": 7, "reasons": ["run_not_completed"], "at": "a"},
                                  {"run_id": 7, "reasons": [], "at": "b"}]}  # fmt: skip
    pr = "https://github.com/o/r/pull/9"
    conn = store.connect(db)
    with store.tx(conn):
        conn.execute("UPDATE incidents SET repair_status='ci_accepted_draft_open', pr_url=?", (pr,))
        conn.execute(
            "INSERT INTO repair_attempts (job_id, incident_id, status, context_sha256, base_sha,"
            " agent_source_hash, validation, created_at, updated_at) VALUES"
            " ('j','I-0001','finished','c','b','a',?,'x','y')",
            (json.dumps(validation),),
        )
    conn.close()
    state = client(db, source="development").get("/ops/state").json()
    incident = state["incidents"][0]
    (attempt,) = incident["repair_attempts"]
    assert (incident["pr_url"], incident["repair_status"]) == (pr, "ci_accepted_draft_open")
    assert (attempt["ci_run_id"], attempt["ci_receipt_reasons"]) == (7, [])
    assert attempt["validation_state"] == "BLOCKED"  # the investigate record, unchanged
    assert "ci_runs" not in state["unavailable"]
    assert "host_grade" not in json.dumps(state)


# Runs the actual frontend renderer against a minimal DOM.
APP_DOM_JS = r"""
const fs = require("fs"), vm = require("vm");
class Node {
  constructor() { this.kids = []; }
  append(k) { this.kids.push(k); }
  setAttribute() {}
  addEventListener() {}
  get textContent() {
    return this.kids.map((k) => (typeof k === "string" ? k : k.textContent)).join("");
  }
}
const ctx = vm.createContext({ Node, navigator: {}, fetch: () => new Promise(() => {}),
  document: { createElement: () => new Node(), getElementById: () => new Node() } });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
"""

CI_CELL_JS = (
    APP_DOM_JS
    + r"""
const cell = (list) => vm.runInContext(`ciRuns(${JSON.stringify(list)})`, ctx).textContent;
const ci = (overrides) => Object.assign({ ci_status: "accepted", verdict: "ACCEPT", stale: false,
  pr_state: "open", review_state: "review_pending", is_draft: true, target_case: "G16",
  base_passes: 0, base_repeats: 3, candidate_passes: 3, candidate_repeats: 3,
  cases_graded: 1, coverage_complete: true, no_regressions: true, unit_status: "passed",
  mode: "live", candidate_sha: "a".repeat(40) }, overrides);
const status = (overrides) => {
  const value = ci(overrides);
  return [vm.runInContext(`currentCIClassification(${JSON.stringify(value)})`, ctx),
    vm.runInContext(`currentFixStatus(${JSON.stringify(value)})`, ctx).textContent,
    vm.runInContext(`currentCI(${JSON.stringify(value)}, "candidate_blocked")`, ctx).textContent];
};
console.log(JSON.stringify([cell([]), cell([{ ci_verdict_sha256: null }]),
  cell([{ ci_verdict_sha256: "ef38" }]), status({}),
  status({ ci_status: "blocked", verdict: "BLOCKED" }),
  status({ stale: true }), status({ ci_status: "read_failed", verdict: "ACCEPT" })]));
"""
)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_incident_timeline_hides_generic_detection_only():
    js = (
        APP_DOM_JS
        + r"""
const timelineText = (timeline) => ctx.incidentTimeline({timeline}).textContent;
const detection = {kind: "detected", title: "Problem detected"};
const evaluation = {kind: "evaluation", title: "Answer evaluated", turn_id: "turn-1"};
const alert = {kind: "alert", title: "Alert accepted by mail server"};
const pass = {...evaluation, evaluation_id: "check-2", family: "helpfulness", status: "PASS"};
console.log(JSON.stringify([timelineText([detection, evaluation, pass, pass, alert]),
  timelineText([detection]), timelineText([alert])]));
"""
    )
    app_js = store.ROOT / "feedback_loop" / "web" / "app.js"
    out = subprocess.run(
        ["node", "-e", js, str(app_js)], capture_output=True, text=True, check=True
    )
    mixed, only_detection, only_alert = json.loads(out.stdout)
    assert "Problem detected" not in mixed
    assert "Answer evaluated" in mixed and "Inspect this request" in mixed
    assert "2 checks passed" in mixed and "Inspect evaluation" in mixed
    assert "Alert accepted by mail server" in mixed
    assert "Alert accepted by mail server" in only_alert
    assert "No timeline events to display" in only_detection


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_ci_run_cell_claims_a_local_verdict_only_when_one_is_recorded():
    app_js = store.ROOT / "feedback_loop" / "web" / "app.js"
    out = subprocess.run(["node", "-e", CI_CELL_JS, str(app_js)], capture_output=True,
                         text=True, check=True).stdout  # fmt: skip
    none, no_verdict, local, accepted, blocked, stale, read_failed = json.loads(out)
    assert none == no_verdict == "unavailable: no GitHub workflow run recorded"
    assert local.endswith("The CI verdict above was run locally")
    assert accepted[0] == "accepted" and "CI passed" in accepted[1] and "CI passed" in accepted[2]
    assert blocked[0] == "blocked"
    assert "Fix not accepted · grading reason unavailable" in blocked[1]
    assert (
        "grading reason unavailable" in blocked[2]
        and "Recorded machine verdictBLOCKED" in blocked[2]
    )
    assert stale[0] == read_failed[0] == "unknown"
    assert "CI result needs rechecking" in stale[1] and "CI result needs rechecking" in stale[2]
    assert (
        "Could not refresh CI status" in read_failed[1]
        and "Could not refresh CI status" in read_failed[2]
    )


def test_recorded_ci_result_is_sealed_scoped_and_does_not_rewrite_history(db, tmp_path):
    from feedback_loop import candidate_grade as cg
    from feedback_loop.workbench import load_ci_result

    pair = {"base": {"passes": 0, "repeats": 3}, "candidate": {"passes": 3, "repeats": 3}}
    verdict = cg.seal(
        {
            "kind": "candidate_verdict",
            "incident_id": "I-0001",
            "verdict": "ACCEPT",
            "mode": "cached_evidence",
            "target_case": "G16",
            "base_sha": "b" * 40,
            "patch_sha256": "c" * 64,
            "blocking_reasons": [],
            "inventory": {"cases": {"G16": {"split": "dev"}, "PRIVATE-CASE": {"split": "ci"}}},
            "per_case": {"G16": pair, "PRIVATE-CASE": pair},
            "coverage": {"cases_graded": 2, "base_complete": True, "candidate_complete": True},
            "unit": {"status": "passed"},
            "provenance": {"new_model_calls": 0},
        },
        "verdict_sha256",
    )
    artifact = tmp_path / "verdict.json"
    artifact.write_text(json.dumps(verdict))
    bundle = {
        "schema": "workbench_ci_result.v1",
        "verdict_path": str(artifact),
        "verdict_sha256": verdict["verdict_sha256"],
        "candidate_sha": "a" * 40,
        "incident_fingerprint": f"fp-{SECRETISH}",
        "run_url": "https://github.com/thawalk/arize-travel-agent-feedback-loop/actions/runs/123",
        "pr_url": "https://github.com/thawalk/arize-travel-agent-feedback-loop/pull/3",
        "recorded_at": "2026-12-08T08:01:43Z",
        "human_review_pending": True,
    }
    # Production bundles use a 64-hex fingerprint. This fixture keeps a private marker.
    conn = sqlite3.connect(db)
    conn.execute("UPDATE incidents SET fingerprint=?", ("f" * 64,))
    conn.commit()
    conn.close()
    bundle["incident_fingerprint"] = "f" * 64
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(bundle))
    before = db.read_bytes()
    result = load_ci_result(path, db)
    assert result["base_passes"] == 0 and result["candidate_passes"] == 3
    assert "PRIVATE-CASE" not in json.dumps(result)
    assert db.read_bytes() == before
    bundle["incident_fingerprint"] = "e" * 64
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="does not match"):
        load_ci_result(path, db)
    bundle["incident_fingerprint"] = "f" * 64
    path.write_text(json.dumps(bundle))
    artifact.write_text(json.dumps(verdict | {"verdict": "REJECTED"}))
    with pytest.raises(ValueError, match="checksum"):
        load_ci_result(path, db)


def test_a_locally_sealed_accept_is_never_served_as_a_ci_result(db):
    """A seal anyone can recompute is not CI. Only persisted GitHub observations show CI."""
    from scripts import workbench_preview

    body = client(db, source="development").get("/ops/state").json()
    assert "latest_ci_result" not in body
    assert body["incidents"][0]["current_ci"] is None
    with pytest.raises(SystemExit):
        workbench_preview.main(["--db", str(db), "--source", "control", "--ci-result", str(db)])


def test_a_fresh_verdict_without_mode_loads_with_mode_not_recorded(db, tmp_path):
    """Fresh CI grades omit `mode`. Absent stays unknown, never assumed fresh or cached."""
    from feedback_loop import candidate_grade as cg
    from feedback_loop.workbench import load_ci_result

    pair = {"base": {"passes": 0, "repeats": 3}, "candidate": {"passes": 3, "repeats": 3}}
    body = {
        "kind": "candidate_verdict",
        "incident_id": "I-0001",
        "verdict": "BLOCKED",
        "target_case": "G16",
        "base_sha": "b" * 40,
        "patch_sha256": "c" * 64,
        "blocking_reasons": ["baseline_coverage_incomplete"],
        "inventory": {"cases": {"G16": {"split": "dev"}}},
        "per_case": {"G16": pair},
        "coverage": {"cases_graded": 1, "base_complete": True, "candidate_complete": False},
        "unit": {"status": "passed"},
    }
    conn = sqlite3.connect(db)
    conn.execute("UPDATE incidents SET fingerprint=?", ("f" * 64,))
    conn.commit()
    conn.close()

    def load(verdict_body):
        verdict = cg.seal(verdict_body, "verdict_sha256")
        (tmp_path / "v.json").write_text(json.dumps(verdict))
        path = tmp_path / "bundle.json"
        path.write_text(json.dumps({
            "schema": "workbench_ci_result.v1", "verdict_path": "v.json",
            "verdict_sha256": verdict["verdict_sha256"], "candidate_sha": "a" * 40,
            "incident_fingerprint": "f" * 64, "recorded_at": "2026-12-08T08:01:43Z",
            "run_url": "https://github.com/thawalk/arize-travel-agent-feedback-loop/actions/runs/1",
            "pr_url": "https://github.com/thawalk/arize-travel-agent-feedback-loop/pull/4",
            "human_review_pending": True}))  # fmt: skip
        return load_ci_result(path, db)

    assert load(body)["mode"] is None
    assert load(body | {"mode": "live"})["mode"] == "live"
    with pytest.raises(ValueError):
        load(body | {"mode": "replay_unknown"})


def test_local_regrade_counts_once_in_current_coverage():
    from feedback_loop import workbench

    turns = [{"turn_id": "t"}]
    first = {
        "turn_id": "t",
        "family": "price_availability",
        "label": "FAIL",
        "coverage_complete": True,
        "created_at": "2026-12-09T11:00:00Z",
    }
    later = {**first, "label": "PASS", "created_at": "2026-12-09T20:00:00+08:00"}
    assert workbench._coverage(turns, [later, first])["families"][0]["labels"] == {"PASS": 1}
    conflicting = {**first, "created_at": later["created_at"]}
    assert workbench._coverage(turns, [later, conflicting])["families"][0]["labels"] == {
        "UNKNOWN": 1
    }

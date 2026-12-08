import hashlib
import io
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import anthropic
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import derive_incident_db  # noqa: E402
import investigate  # noqa: E402

from feedback_loop import repair, store  # noqa: E402

V2_SCHEMA = store.SCHEMA.replace(
    "  coverage_complete INTEGER NOT NULL CHECK (coverage_complete IN (0, 1)),\n", ""
)


def test_derivation_keeps_source_bytes_and_never_guesses_coverage(tmp_path):
    src = tmp_path / "frozen.sqlite3"
    conn = sqlite3.connect(src)
    conn.executescript(V2_SCHEMA)
    fail = [{"rule": "unavailable_offered", "outcome": "FAIL"}]
    partial = fail + [{"rule": "ambiguous_reference", "outcome": "UNKNOWN"}]
    for eid, label, findings in [
        ("full", "FAIL", json.dumps(fail)),
        ("partial", "FAIL", json.dumps(partial)),
        ("broken", "FAIL", "not json"),
    ]:
        conn.execute(
            "INSERT INTO evaluations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (eid, f"t-{eid}", "ev", "price_availability", "v", label, 0.0, findings, "{}",
             "j", "2026-12-06", "c", "s"),
        )  # fmt: skip
    conn.execute("PRAGMA user_version=2")
    conn.commit()
    conn.close()
    before = hashlib.sha256(src.read_bytes()).hexdigest()

    prov = derive_incident_db.derive(src, tmp_path / "derived.sqlite3")

    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    assert {k: v["coverage_complete"] for k, v in prov["coverage"].items()} == {
        "full": 1,
        "partial": 0,
        "broken": 0,
    }
    derived = store.connect(tmp_path / "derived.sqlite3")  # v3 code accepts the copy
    assert derived.execute("SELECT count(*) FROM derivation").fetchone()[0] == 1
    with pytest.raises(SystemExit):
        store.connect(src)  # and still refuses the frozen original
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before


def test_ci_boundary_failure_rejects_and_ci_gates_decide_blocked_reasons():
    ok = {"status": "passed"}
    checks = {
        "regression_on_base": {"status": "failed"},
        "regression_on_candidate": ok,
        "unit_on_candidate": ok,
        "ci_boundary": {"base": ok, "candidate": {"status": "failed"}},
    }
    ci = {"verdict": "BLOCKED", "blocking_reasons": ["frozen_grader_missing"]}
    assert investigate.verdict(checks, ci) == ("REJECTED", ["ci_boundary_failed"])
    checks["ci_boundary"]["candidate"] = ok
    assert investigate.verdict(checks, ci) == ("BLOCKED", ["frozen_grader_missing"])
    # this lane supplies no candidate runner, so a CI ACCEPT here can only be a wiring bug
    assert investigate.verdict(checks, {"verdict": "ACCEPT", "blocking_reasons": []})[0] == (
        "BLOCKED"
    )


def test_derivation_refuses_a_source_with_uncheckpointed_wal(tmp_path):
    """immutable=1 would silently ignore committed rows still in the WAL."""
    src = tmp_path / "live.sqlite3"
    writer = sqlite3.connect(src)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE t (x)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.commit()  # stays open, so the WAL is not checkpointed away
    assert Path(f"{src}-wal").stat().st_size > 0
    with pytest.raises(SystemExit, match="non-empty WAL"):
        derive_incident_db.derive(src, tmp_path / "derived.sqlite3")
    assert not (tmp_path / "derived.sqlite3").exists()
    writer.close()


def _queued_investigate(tmp_path):
    conn = store.connect(tmp_path / "ops.sqlite3")
    with store.tx(conn):
        store.enqueue(conn, "investigate", "I-0001", "fp:investigate", incident_id="I-0001")
        conn.execute(
            "INSERT INTO incidents VALUES ('I-0001','fp','unavailable_offered','v','SEV1','open',"
            "1,1,'pending_not_implemented','accepted',NULL,'t0','t0')"
        )
    return conn


def test_controller_crash_after_claim_ends_terminal_without_a_second_attempt(tmp_path, monkeypatch):
    conn = _queued_investigate(tmp_path)
    job = store.claim_job(conn, "investigate")
    with store.tx(conn):  # the controller died: its lease expired with the attempt used
        conn.execute("UPDATE jobs SET lease_until=? WHERE job_id=?", (store.now(-1), job["job_id"]))
        conn.execute("UPDATE incidents SET repair_status='attempt_running'")
    # build_context is the first step after a successful claim, before any child launch
    monkeypatch.setattr(investigate, "build_context", lambda *a: pytest.fail("claimed again"))
    args = SimpleNamespace(db=str(tmp_path / "ops.sqlite3"), out=str(tmp_path / "out"),
                           live=False, base_grades=None)  # fmt: skip
    assert investigate.run(args) == 0
    row = conn.execute("SELECT status, attempts, last_error_class FROM jobs").fetchone()
    assert tuple(row) == ("failed", 1, "attempts_exhausted")
    assert conn.execute("SELECT repair_status FROM incidents").fetchone()[0] == "attempt_failed"
    assert store.claim_job(conn, "investigate") is None


@pytest.mark.parametrize("dirty", [None, "agent/tools.py", "data/new.json"])
def test_claim_requires_a_pristine_agent_and_data_tree(tmp_path, monkeypatch, dirty):
    repo = tmp_path / "repo"
    for rel in ("agent/tools.py", "data/hotels.json", "infra.py"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("base\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "base"], check=True)
    (repo / "infra.py").write_text("work in progress\n")  # unrelated WIP stays allowed
    if dirty:
        (repo / dirty).write_text("changed\n")
    assert (investigate.source_drift(repo) != []) == bool(dirty)
    if dirty:
        conn = _queued_investigate(tmp_path)
        monkeypatch.setattr(investigate, "ROOT", repo)
        args = SimpleNamespace(db=str(tmp_path / "ops.sqlite3"), out=str(tmp_path / "out"),
                               live=False, base_grades=None)  # fmt: skip
        with pytest.raises(SystemExit, match="agent/data"):
            investigate.run(args)
        assert tuple(conn.execute("SELECT status, attempts FROM jobs").fetchone()) == ("queued", 0)


def test_child_artifacts_keep_typed_metadata_and_redact_free_text(tmp_path, monkeypatch):
    canary = "jane.doe@example.com sk-ant-api03-FAKECANARYFAKECANARYFAKE"
    out = tmp_path / "attempt"
    out.mkdir()

    class Session:
        def __init__(self, context, out_dir):
            pass

        def run(self, client, progress=None):
            progress({"t": 1.0, "event": "tool_call_finished", "step": 0, "tool": canary,
                      "error": f"sandbox:{canary}"})  # fmt: skip
            patch = out / "proposal.patch"
            patch.write_text("diff\n")
            usage = [{"step": 0, "model": "claude-opus-5-5", "input_tokens": 10,
                      "output_tokens": 2, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0}]  # fmt: skip
            return {
                "incident_id": "I-0001", "outcome": f"stopped_without_submit:{canary}",
                "steps": 1, "usage": usage, "wall_s": 1.5, "protected_gate": "x",
                "progress": [{"t": 1.0, "event": "llm_call_started", "step": 0}],
                "proposal": {
                    "incident_id": "I-0001", "base_sha": "c" * 40, "agent_source_hash": "a" * 64,
                    "patch_sha256": "b" * 64, "patch_path": str(patch),
                    "regression_test_path": "tests/regression/test_I_0001.py",
                    "summary": f"Fixed the bug, contact {canary}", "usage": usage,
                },
            }  # fmt: skip

    monkeypatch.setattr(repair, "RepairSession", Session)
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: object())  # no client, no socket
    monkeypatch.setattr(sys, "stdin", io.StringIO("fake-test-key\n"))
    # main() is the child entrypoint and drops the placeholder key from its own process env.
    # Run in-process, it would drop it for every later test, so let monkeypatch restore it.
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    ctx = tmp_path / "ctx.json"
    ctx.write_text("{}")
    repair.main([str(ctx), str(out)])
    written = (out / "attempt.json").read_text() + (out / "progress.jsonl").read_text()
    assert "jane.doe" not in written and "FAKECANARY" not in written
    attempt = json.loads((out / "attempt.json").read_text())
    p = attempt["proposal"]
    assert (p["patch_path"], p["base_sha"], p["patch_sha256"]) == (
        str(out / "proposal.patch"), "c" * 40, "b" * 64)  # fmt: skip
    assert attempt["usage"][0]["model"] == "claude-opus-5-5"
    assert attempt["usage"][0]["output_tokens"] == 2
    assert "Fixed the bug" in p["summary"]

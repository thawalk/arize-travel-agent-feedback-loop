"""Status reconciliation uses GitHub reads, preserves history, and fails closed."""

import json
import sqlite3

from feedback_loop import incident_status as status
from feedback_loop import workbench


def test_sync_preserves_attempt_and_fails_closed(tmp_path, monkeypatch):
    from feedback_loop import store
    from scripts import report_repair_proposal as rrp

    db = tmp_path / "status.sqlite3"
    c = store.connect(db)
    old = {"state": "BLOCKED", "reasons": ["frozen_grader_missing"], "ci": {"verdict": "BLOCKED"}}
    c.execute(
        "INSERT INTO incidents VALUES ('I-0001','fp','rule','v1','SEV1','open',1,1,"
        "'candidate_blocked','accepted',NULL,'x','y')"
    )
    c.execute(
        "INSERT INTO repair_attempts VALUES ('job','I-0001','finished','ctx','base','source',"
        "6,9,NULL,'submitted','patch',NULL,?,'x','y')",
        (json.dumps(old),),
    )
    c.close()
    summary = {
        "incident_id": "I-0001",
        "candidate_sha": "candidate",
        "base_sha": "base",
        "patch_sha256": "patch",
        "verdict_sha256": "seal",
        "verdict": "ACCEPT",
        "run_url": f"https://github.com/{status.REPO}/actions/runs/123",
        "pr_url": f"https://github.com/{status.REPO}/pull/3",
        "mode": "cached_evidence",
    }
    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps({"incident_fingerprint": "fp"}))
    monkeypatch.setattr(workbench, "load_ci_result", lambda *_: summary)
    monkeypatch.setattr(rrp, "pr_reasons", lambda *_: [])
    monkeypatch.setattr(rrp, "run_reasons", lambda *_: [])
    monkeypatch.setattr(rrp, "candidate_reasons", lambda *_: [])
    body = {
        "verdict": "ACCEPT",
        "blocking_reasons": [],
        "base_sha": "base",
        "patch_sha256": "patch",
        "incident_id": "I-0001",
    }
    monkeypatch.setattr(status.cg, "unsealed", lambda *_: body)
    monkeypatch.setattr(status.cg, "repair_view", lambda *_: {})
    monkeypatch.setattr(rrp, "read_artifact", lambda *_: ({"verdict_sha256": "seal"}, {}))
    states = [
        {
            "context": ctx,
            "creator": {"login": rrp.BOT},
            "state": "success",
            "target_url": summary["run_url"],
        }
        for ctx in ("feedback-loop/unit", "feedback-loop/v1-gate")
    ]
    head = "candidate"

    def api(path, *, raw=False):
        if path.endswith("/pulls/3"):
            return {"state": "open", "draft": True, "body": "fp", "head": {"sha": head}}
        if "/reviews?" in path:
            return []
        if path.endswith("/runs/123"):
            return {
                "display_title": "feedback-loop I-0001 abcdef0123456789",
                "head_sha": "base",
                "conclusion": "success",
            }
        if "/artifacts?" in path:
            return {
                "artifacts": [
                    {
                        "name": "staff-verdict-I-0001-abcdef0123456789",
                        "id": 1,
                        "digest": "sha256:" + status.cg.sha256(b"zip"),
                    }
                ]
            }
        if path.endswith("/zip"):
            return b"zip"
        return states

    result = status.sync(db, bundle, api=api)
    assert result["ci_status"] == "accepted"
    c = sqlite3.connect(db)
    saved = json.loads(c.execute("SELECT validation FROM repair_attempts").fetchone()[0])
    assert {k: saved[k] for k in old} == old
    assert c.execute("SELECT llm_calls,tool_calls FROM repair_attempts").fetchone() == (6, 9)
    assert c.execute("SELECT repair_status,pr_url FROM incidents").fetchone() == (
        "ci_accepted_draft_open",
        summary["pr_url"],
    )
    states.append(
        {
            "context": "feedback-loop/v1-gate",
            "creator": {"login": rrp.BOT},
            "state": "failure",
            "target_url": summary["run_url"],
        }
    )
    assert status.check(bundle, db, api=api)["ci_status"] == "accepted"
    head = "new-head"
    assert status.sync(db, bundle, api=api)["ci_status"] == "stale"
    head = "candidate"
    states.insert(
        0,
        {
            "context": "feedback-loop/v1-gate",
            "creator": {"login": rrp.BOT},
            "state": "failure",
            "target_url": "https://example.invalid/new-run",
        },
    )
    assert status.sync(db, bundle, api=api)["ci_status"] == "unverified"

    def failed(*_, **__):
        raise TimeoutError()

    assert status.sync(db, bundle, api=failed)["ci_status"] == "read_failed"


def test_current_receipt_expires_and_does_not_leak_unknown_keys():
    row = {
        "kind": status.KIND,
        "observed_at": "2000-01-01T00:00:00+00:00",
        "ci_status": "accepted",
        "private": "secret",
    }
    got = status.current([row])
    assert got["ci_status"] == "stale" and got["stale"]
    assert "private" not in got


def test_current_receipt_drops_links_outside_this_repo():
    row = {"kind": status.KIND, "observed_at": "2999-01-01T00:00:00+00:00",
           "ci_status": "accepted", "run_url": "javascript:alert(1)", "pr_url": ["x"]}  # fmt: skip
    got = status.current([row])
    assert got["run_url"] is None and got["pr_url"] is None
    row |= {"run_url": f"https://github.com/{status.REPO}/actions/runs/7",
            "pr_url": f"https://github.com/{status.REPO}/pull/4"}  # fmt: skip
    assert status.current([row])["run_url"] == row["run_url"]
    assert status.current([row])["pr_url"] == row["pr_url"]


def test_a_bound_ci_blocked_reads_blocked_and_a_wrong_binding_stays_unverified(
    tmp_path, monkeypatch
):
    from feedback_loop import store
    from scripts import report_repair_proposal as rrp

    db = tmp_path / "status.sqlite3"
    c = store.connect(db)
    c.execute(
        "INSERT INTO incidents VALUES ('I-0001','fp','rule','v1','SEV1','open',1,1,"
        "'candidate_blocked','accepted',NULL,'x','y')"
    )
    c.execute(
        "INSERT INTO repair_attempts VALUES ('job','I-0001','finished','ctx','base','source',"
        "6,9,NULL,'submitted','patch',NULL,'{}','x','y')"
    )
    c.close()
    run_url = f"https://github.com/{status.REPO}/actions/runs/123"
    summary = {
        "incident_id": "I-0001",
        "candidate_sha": "candidate",
        "base_sha": "base",
        "patch_sha256": "patch",
        "verdict_sha256": "seal",
        "verdict": "BLOCKED",
        "run_url": run_url,
        "pr_url": f"https://github.com/{status.REPO}/pull/4",
    }
    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps({"incident_fingerprint": "fp"}))
    monkeypatch.setattr(workbench, "load_ci_result", lambda *_: summary)
    for name in ("pr_reasons", "run_reasons", "candidate_reasons"):
        monkeypatch.setattr(rrp, name, lambda *_: [])
    body = {
        "verdict": "BLOCKED",
        "blocking_reasons": ["baseline_coverage_incomplete"],
        "base_sha": "base",
        "patch_sha256": "patch",
        "incident_id": "I-0001",
    }
    monkeypatch.setattr(status.cg, "unsealed", lambda *_: body)
    monkeypatch.setattr(status.cg, "repair_view", lambda *_: {})
    monkeypatch.setattr(rrp, "read_artifact", lambda *_: ({"verdict_sha256": "seal"}, {}))
    gate = {
        "context": "feedback-loop/v1-gate",
        "creator": {"login": rrp.BOT},
        "state": "failure",
        "target_url": run_url,
    }
    states = [gate, gate | {"context": "feedback-loop/unit", "state": "success"}]
    run = {
        "display_title": "feedback-loop I-0001 abcdef0123456789",
        "head_sha": "base",
        "conclusion": "failure",
    }

    def api(path, *, raw=False):
        if path.endswith("/pulls/4"):
            return {"state": "open", "draft": True, "body": "fp", "head": {"sha": "candidate"}}
        if "/reviews?" in path:
            return []
        if path.endswith("/runs/123"):
            return run
        if "/artifacts?" in path:
            name = "staff-verdict-I-0001-abcdef0123456789"
            return {
                "artifacts": [
                    {"name": name, "id": 1, "digest": "sha256:" + status.cg.sha256(b"zip")}
                ]
            }
        if path.endswith("/zip"):
            return b"zip"
        return states

    assert status.sync(db, bundle, api=api)["ci_status"] == "blocked"
    c = sqlite3.connect(db)
    assert c.execute("SELECT repair_status FROM incidents").fetchone() == ("ci_not_accepted",)
    states.insert(0, gate | {"target_url": "https://example.invalid/newer-run"})
    assert status.check(bundle, db, api=api)["ci_status"] == "unverified"
    states.pop(0)
    run["head_sha"] = "another-base"
    assert status.check(bundle, db, api=api)["ci_status"] == "unverified"

"""Host repair coordinator, end to end over its real git, SQLite and journal wiring.

MOCKED, local evidence only: the SDK attempt, the host grade and GitHub are explicit fakes,
and the Keychain read is replaced by a CONTROL string. No provider, key, gh or network.
The git repository and the bare `origin` are real temp repositories.
"""

import io
import json
import stat
import subprocess
import zipfile

import pytest
import repair_coordinator as rc
import report_repair_proposal as rrp
from test_publisher import FP, PATCH, git, repo, verdict  # noqa: F401  shared fixtures

from feedback_loop import candidate_grade as cg
from feedback_loop import publisher, store

KEY = "CONTROL-not-a-key"


class FakeGh:
    """Records every side effect. Dispatch is acknowledged with 204 and one matching run."""

    def __init__(self, main_sha, branches=None):
        self.main, self.branches, self.calls = main_sha, dict(branches or {}), []

    def branch_sha(self, name):
        return self.main if name == "main" else self.branches.get(name)

    def open_prs(self):
        return []

    def push_branch(self, name, sha):
        self.calls.append(("push", name, sha))
        self.branches[name] = sha

    def dispatch(self, workflow, ref, inputs):
        self.calls.append(("dispatch", ref, inputs))
        return 204, None

    def list_runs(self, workflow, since):
        inputs = [c[2] for c in self.calls if c[0] == "dispatch"][-1]
        return [
            {
                "id": 7,
                "path": publisher.WORKFLOW_PATH,
                "head_sha": self.main,
                "head_branch": "main",
                "event": "workflow_dispatch",
                "display_title": publisher.run_name(inputs["incident_id"], inputs["nonce"]),
                "html_url": "https://example.test/runs/7",
            }
        ]


@pytest.fixture
def loop(repo, tmp_path, monkeypatch):  # noqa: F811
    root, base, _ = repo
    git(root, "checkout", "-q", "-B", "main", base)
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(root), str(bare)], check=True)
    git(root, "remote", "add", "origin", str(bare))
    git(root, "fetch", "-q", "origin")
    db, out = tmp_path / "fl.sqlite3", tmp_path / "runs"
    conn = store.connect(db)
    with store.tx(conn):
        conn.execute(
            "INSERT INTO incidents VALUES ('I-0001',?,'r','v','critical','open',1,1,'pending',"
            "'accepted',NULL,?,?)",
            (FP, store.now(), store.now()),
        )
        store.enqueue(conn, "investigate", "I-0001", f"{FP}:investigate", "I-0001")
    calls = {"investigate": 0, "grade": []}

    def fake_investigate(db_path, run_out, job_id, base_grades):  # FAKE SDK attempt
        calls["investigate"] += 1
        c = store.connect(db_path)
        job = store.claim_job(c, "investigate", job_id)
        attempt = run_out / "attempt"
        attempt.mkdir(parents=True)
        (attempt / "proposal.patch").write_bytes(PATCH)
        proposal = {
            "incident_id": "I-0001",
            "base_sha": base,
            "patch_sha256": cg.sha256(PATCH),
            "patch_path": str(attempt / "proposal.patch"),
            "summary": "CONTROL",
        }
        (attempt / "attempt.json").write_text(
            json.dumps({"outcome": "proposed", "proposal": proposal})
        )
        (run_out / "context.json").write_text(json.dumps({"request": {"case_id": "G16"}}))
        validation = {"state": "BLOCKED", "reasons": ["ci_runner_not_wired_here"]}
        with store.tx(c):
            c.execute(
                "INSERT INTO repair_attempts (job_id, incident_id, status, context_sha256,"
                " base_sha, agent_source_hash, outcome, patch_sha256, validation, created_at,"
                " updated_at) VALUES (?,?,'finished','c',?,'a','proposed',?,?,?,?)",
                (
                    job["job_id"],
                    "I-0001",
                    base,
                    cg.sha256(PATCH),
                    json.dumps(validation),
                    store.now(),
                    store.now(),
                ),
            )
            store.set_repair_status(c, "I-0001", "candidate_blocked")
        return 0

    def fake_grade(cmd, key):  # FAKE host grade: writes what grade_candidate writes
        calls["grade"].append((cmd, key))
        arg = dict(zip(cmd, cmd[1:], strict=False))
        assert "proposal" not in json.loads(open(arg["--proposal"]).read())  # the bare proposal
        v = verdict(root, base, inventory={"cases": {"G16": {"split": "dev"}}})
        out_dir = rc.Path(arg["--out"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{v['verdict_sha256']}.json").write_text(json.dumps(v))
        (out_dir / f"{v['verdict_sha256']}.repair.json").write_text(json.dumps(cg.repair_view(v)))
        return 0

    gh = FakeGh(base)
    monkeypatch.setattr(rc, "ROOT", root)
    monkeypatch.setattr(rc, "REMOTE", str(bare))
    monkeypatch.setattr(rc, "investigate_job", fake_investigate)
    monkeypatch.setattr(rc, "grade", fake_grade)
    monkeypatch.setattr(rc, "keychain_key", lambda: KEY)
    monkeypatch.setattr(rc, "github", lambda incident=None: gh)
    monkeypatch.setattr(rc, "FROZEN", cg.ROOT / rc.FROZEN)  # the real frozen reference
    monkeypatch.setattr(rc, "BASE_GRADES", cg.ROOT / rc.BASE_GRADES)
    argv = ["run", "--db", str(db), "--out-root", str(out), "--live", "--publish"]
    return {
        "root": root,
        "base": base,
        "db": db,
        "out": out,
        "gh": gh,
        "calls": calls,
        "argv": argv,
        "conn": conn,
    }


def incident(conn):
    return conn.execute("SELECT repair_status, pr_url FROM incidents").fetchone()


def test_one_due_job_runs_investigate_grade_commit_and_one_dispatch(loop):
    assert rc.main(loop["argv"]) == 0
    gh, calls = loop["gh"], loop["calls"]
    assert calls["investigate"] == 1 and len(calls["grade"]) == 1
    cmd, key = calls["grade"][0]
    assert key == KEY and KEY not in cmd and cmd[cmd.index("--live") + 1] == "stdin"
    assert [c[0] for c in gh.calls] == ["push", "dispatch"]
    _, branch, cand = gh.calls[0]
    assert branch == "repair/I-0001"
    parents = git(loop["root"], "rev-list", "--parents", "-n", "1", cand).split()[1:]
    assert parents == [loop["base"]]
    assert publisher.candidate_matches(loop["root"], loop["base"], cand, PATCH) == []
    assert incident(loop["conn"])["repair_status"] == "ci_dispatched"
    row = loop["conn"].execute("SELECT validation FROM repair_attempts").fetchone()
    validation = json.loads(row[0])
    assert validation["state"] == "BLOCKED"  # the investigate record is kept as it was
    assert validation["reasons"] == ["ci_runner_not_wired_here"]
    assert validation["host_grade"]["verdict"] == "ACCEPT"
    assert validation["publication"]["run_id"] == 7
    (run_dir,) = loop["out"].iterdir()
    phases = [p["phase"] for p in rc.phases(run_dir)]
    assert phases == [
        "preflight",
        "investigate_started",
        "investigate_done",
        "grade_started",
        "grade_done",
        "candidate",
        "publish_started",
        "published",
    ]
    assert stat.S_IMODE(run_dir.stat().st_mode) == 0o700
    for name in ("journal.jsonl", "proposal.json"):
        assert stat.S_IMODE((run_dir / name).stat().st_mode) == 0o600
    assert KEY not in (run_dir / "journal.jsonl").read_text()


@pytest.mark.parametrize("wrong", ["branch_exists", "head_not_main"])
def test_wrong_main_or_existing_branch_stops_before_the_claim(loop, wrong, capsys):
    if wrong == "branch_exists":
        loop["gh"].branches["repair/I-0001"] = "5" * 40  # PR #3's branch on a fresh DB
        reason = "repair_branch_exists"
    else:
        (loop["root"] / "docs").mkdir(exist_ok=True)
        (loop["root"] / "docs" / "x.md").write_text("local\n")
        git(loop["root"], "add", "-A")
        git(loop["root"], "commit", "-qm", "local only")
        reason = "head_is_not_origin_main"
    assert rc.main(loop["argv"]) == 1
    assert loop["calls"] == {"investigate": 0, "grade": []} and loop["gh"].calls == []
    job = loop["conn"].execute("SELECT attempts, status FROM jobs").fetchone()
    assert tuple(job) == (0, "queued")
    assert reason in capsys.readouterr().out


@pytest.mark.parametrize("phase", ["grade_started", "publish_started"])
def test_restart_after_grade_or_dispatch_started_never_calls_again(loop, phase, monkeypatch):
    real_grade, real_github = rc.grade, rc.github
    if phase == "grade_started":
        monkeypatch.setattr(rc, "grade", lambda cmd, key: (_ for _ in ()).throw(SystemExit(9)))
    else:
        monkeypatch.setattr(loop["gh"], "dispatch", lambda *a: (_ for _ in ()).throw(SystemExit(9)))
    with pytest.raises(SystemExit):  # the process dies inside the paid or dispatch step
        rc.main(loop["argv"])
    monkeypatch.setattr(rc, "grade", real_grade)
    monkeypatch.setattr(rc, "github", real_github)
    loop["gh"].calls.clear()
    n_grades = len(loop["calls"]["grade"])
    assert rc.main(loop["argv"]) == 1
    assert len(loop["calls"]["grade"]) == n_grades and loop["calls"]["investigate"] == 1
    assert loop["gh"].calls == []
    assert incident(loop["conn"])["repair_status"] == "needs_human"
    (run_dir,) = loop["out"].iterdir()
    last = rc.phases(run_dir)[-1]
    assert last["phase"] == "needs_human" and last["reason"] == f"unfinished_after:{phase}"
    if phase == "publish_started":
        assert last["nonce"] and rc.main(loop["argv"]) == 0  # settled, nothing left to run


def test_security_hold_after_the_claim_stops_before_the_paid_grade(loop, monkeypatch):
    investigate = rc.investigate_job

    def promoted(*a):
        investigate(*a)
        c = store.connect(loop["db"])
        with store.tx(c):
            c.execute("UPDATE incidents SET repair_status='needs_human_security'")
        return 0

    monkeypatch.setattr(rc, "investigate_job", promoted)
    assert rc.main(loop["argv"]) == 1
    assert loop["calls"]["grade"] == [] and loop["gh"].calls == []
    assert incident(loop["conn"])["repair_status"] == "needs_human_security"


def test_cli_requires_explicit_live_consent(loop, capsys):
    assert rc.main(loop["argv"][:-2]) == 2
    assert "consent_missing" in capsys.readouterr().out
    assert loop["calls"] == {"investigate": 0, "grade": []}


def _ci_world(loop, state="success", verdict_name="ACCEPT"):
    """FAKE GitHub read API for a dispatched run: run, statuses, artifact, bot draft."""
    assert rc.main(loop["argv"]) == 0
    (run_dir,) = loop["out"].iterdir()
    pub = rc.phases(run_dir)[-1]["result"]
    cand, nonce = pub["candidate_sha"], pub["inputs"]["nonce"]
    derived = subprocess.run(
        ["git", "-C", str(loop["root"]), "diff", "--binary", "--full-index", loop["base"], cand],
        capture_output=True,
        check=True,
    ).stdout
    v = verdict(
        loop["root"],
        loop["base"],
        verdict=verdict_name,
        patch_sha256=cg.sha256(derived),
        inventory={"cases": {"G16": {"split": "dev"}}},
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{v['verdict_sha256']}.json", json.dumps(v))
        z.writestr(f"{v['verdict_sha256']}.repair.json", json.dumps(cg.repair_view(v)))
    data = buf.getvalue()
    url = "https://example.test/runs/7"
    repo_ = {"full_name": rrp.REPO}
    responses = {
        f"repos/{rrp.REPO}/actions/runs/7": {
            "id": 7,
            "workflow_id": rrp.WORKFLOW_ID,
            "path": rrp.WORKFLOW_PATH,
            "repository": repo_,
            "event": "workflow_dispatch",
            "head_branch": "main",
            "head_sha": loop["base"],
            "status": "completed",
            "conclusion": "success",
            "display_title": publisher.run_name("I-0001", nonce),
            "html_url": url,
        },
        f"repos/{rrp.REPO}/commits/{cand}/statuses?per_page=100": [
            {
                "context": f"feedback-loop/{c}",
                "state": state,
                "target_url": url,
                "creator": {"login": rrp.BOT},
            }
            for c in ("unit", "v1-gate")
        ],
        f"repos/{rrp.REPO}/actions/runs/7/artifacts?per_page=100": {
            "artifacts": [
                {
                    "id": 1,
                    "name": f"staff-verdict-I-0001-{nonce}",
                    "size_in_bytes": len(data),
                    "digest": "sha256:" + cg.sha256(data),
                    "expired": False,
                }
            ]
        },
        f"repos/{rrp.REPO}/actions/artifacts/1/zip": data,
        f"repos/{rrp.REPO}/pulls?state=open&per_page=100": [
            {
                "html_url": "https://example.test/pull/9",
                "state": "open",
                "draft": True,
                "user": {"login": rrp.BOT},
                "base": {"ref": "main", "repo": repo_},
                "head": {"ref": "repair/I-0001", "sha": cand, "repo": repo_},
            }
        ],
    }
    return run_dir, lambda path, raw=False: responses[path]


def test_sync_ci_binds_run_statuses_sealed_verdict_and_bot_draft(loop, monkeypatch):
    run_dir, api = _ci_world(loop)
    monkeypatch.setattr(rc, "api", api)
    assert rc.main(["sync-ci", "--db", str(loop["db"]), "--run-dir", str(run_dir)]) == 0
    row = incident(loop["conn"])
    assert tuple(row) == ("ci_accepted_draft_open", "https://example.test/pull/9")
    validation = json.loads(
        loop["conn"].execute("SELECT validation FROM repair_attempts").fetchone()[0]
    )
    assert validation["host_grade"]["verdict"] == "ACCEPT"  # earlier records are kept
    (receipt,) = validation["ci_receipts"]
    assert receipt["reasons"] == [] and receipt["run_id"] == 7


def test_sync_ci_never_marks_a_red_gate_or_blocked_verdict_accepted(loop, monkeypatch):
    run_dir, api = _ci_world(loop, state="error", verdict_name="BLOCKED")
    monkeypatch.setattr(rc, "api", api)
    assert rc.main(["sync-ci", "--db", str(loop["db"]), "--run-dir", str(run_dir)]) == 1
    row = incident(loop["conn"])
    assert tuple(row) == ("ci_not_accepted", None)
    validation = json.loads(
        loop["conn"].execute("SELECT validation FROM repair_attempts").fetchone()[0]
    )
    reasons = validation["ci_receipts"][0]["reasons"]
    assert "ci_verdict_not_bound_accept" in reasons
    assert any(r.startswith("replay_source_status_unbound") for r in reasons)


def test_gh_login_push_is_allowlisted_to_the_incident_branch_and_exact_origin(loop):
    gh = publisher.GhLoginGitHub(
        "thawalk", "arize-travel-agent-feedback-loop", "I-0001", root=loop["root"]
    )
    with pytest.raises(RuntimeError, match="not allowlisted"):
        gh.push_branch("repair/I-0002", loop["base"])
    with pytest.raises(RuntimeError, match="not allowlisted"):  # origin is the temp bare repo
        gh.push_branch("repair/I-0001", loop["base"])

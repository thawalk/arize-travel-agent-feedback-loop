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
REAL_INVESTIGATE = rc.investigate_job  # kept before the fixture replaces it with a fake


class FakeGh:
    """Records every side effect. Dispatch is acknowledged with 204 and one matching run."""

    def __init__(self, main_sha, branches=None):
        self.main, self.branches, self.calls = main_sha, dict(branches or {}), []
        self.reads = 0

    def branch_sha(self, name):
        self.reads += 1
        return self.main if name == "main" else self.branches.get(name)

    def open_prs(self):
        self.reads += 1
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
        v = verdict(
            root, base, inventory={"cases": cg.inventory()}, **calls.get("grade_overrides", {})
        )
        out_dir = rc.Path(arg["--out"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{v['verdict_sha256']}.json").write_text(json.dumps(v))
        (out_dir / f"{v['verdict_sha256']}.repair.json").write_text(json.dumps(cg.repair_view(v)))
        return 0 if v["verdict"] == "ACCEPT" else 1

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


def run_dirs(out):
    return [d for d in out.iterdir() if d.is_dir()]  # the controller lock is a file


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
    (run_dir,) = run_dirs(loop["out"])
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


@pytest.mark.parametrize("unit_status, dispatched", [("passed", True), ("failed", False)])
def test_coverage_only_local_block_can_request_fresh_ci(loop, unit_status, dispatched):
    loop["calls"]["grade_overrides"] = {
        "verdict": "BLOCKED",
        "blocking_reasons": ["inconclusive:G13"],
        "eligible_for_fresh_ci": True,
        "unit": {"status": unit_status},
        "regression": {"base": "failed", "candidate": "passed"},
        "coverage": {"rule": cg.COVERAGE_RULE, "base_complete": True, "candidate_complete": False},
    }
    exit_code = rc.main(loop["argv"])
    if not dispatched:
        assert exit_code == 1 and loop["gh"].calls == []
        return
    assert exit_code == 0
    assert [call[0] for call in loop["gh"].calls] == ["push", "dispatch"]
    assert "replay_run_id" not in loop["gh"].calls[-1][2]
    validation = json.loads(
        loop["conn"].execute("SELECT validation FROM repair_attempts").fetchone()[0]
    )
    assert validation["host_grade"]["verdict"] == "BLOCKED"
    assert validation["host_grade"]["eligible_for_fresh_ci"] is True
    assert incident(loop["conn"])["repair_status"] == "ci_dispatched"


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
    (run_dir,) = run_dirs(loop["out"])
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


class FLCANARYContextError(Exception):
    pass


@pytest.mark.parametrize(
    "cause, reason",
    [("no_occurrences", "context_no_occurrences"), ("unexpected", "context_build_error")],
)
def test_context_failure_ends_terminal_for_a_human_with_no_sdk_or_grade(
    loop, monkeypatch, capsys, cause, reason
):
    """The REAL investigate step: a context that cannot be built leaves no claimed job and
    no SDK child, records a coarse reason, keeps the exact error only in a private log,
    and a restart finds nothing to run again."""
    import investigate

    launches = []
    fake = type("S", (), {"check_output": staticmethod(lambda *a, **k: loop["base"] + "\n"),
                          "Popen": staticmethod(lambda *a, **k: launches.append(a))})  # fmt: skip
    monkeypatch.setattr(investigate, "subprocess", fake)
    monkeypatch.setattr(investigate, "source_drift", lambda root: [])
    monkeypatch.setattr(rc, "investigate_job", REAL_INVESTIGATE)
    if cause == "unexpected":

        def boom(*a, **k):
            raise FLCANARYContextError("FLCANARY private detail")

        monkeypatch.setattr(investigate, "build_context", boom)
    assert rc.main(loop["argv"]) == 1
    conn = loop["conn"]
    assert launches == [] and loop["calls"]["grade"] == [] and loop["gh"].calls == []
    job = conn.execute(
        "SELECT status, attempts, lease_until, last_error_class FROM jobs"
    ).fetchone()
    assert tuple(job) == ("failed", 1, None, reason)
    assert incident(conn)["repair_status"] == "needs_human"
    [run_dir] = run_dirs(loop["out"])
    phases = [p["phase"] for p in rc.phases(run_dir)]
    assert phases == ["preflight", "investigate_started", "investigate_done", "stopped"]
    log = run_dir / "investigation" / "context_failure.log"
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    stored = json.dumps([tuple(r) for r in conn.execute("SELECT * FROM repair_attempts")])
    stored += capsys.readouterr().out + (run_dir / "journal.jsonl").read_text()
    assert reason in stored and "FLCANARY" not in stored
    assert ("FLCANARY" in log.read_text()) == (cause == "unexpected")
    assert rc.main(loop["argv"]) == 0 and launches == []  # restart: nothing due, nothing held


def test_cli_requires_explicit_live_consent(loop, capsys):
    assert rc.main(loop["argv"][:-2]) == 2
    assert "consent_missing" in capsys.readouterr().out
    assert loop["calls"] == {"investigate": 0, "grade": []}


def ci_api(loop, state="success", verdict_name="ACCEPT", pending=0, runs=()):
    """FAKE GitHub read API for the journaled dispatch: run, statuses, artifact, bot draft.
    Run read n applies `runs[n]` (404 raises like `gh api`, a dict overrides fields), and
    the first `pending` reads say in_progress. Built at call time from the journal."""
    reads = {"run": 0}

    def api(path, raw=False):
        responses = _responses(loop, state, verdict_name)
        if path.endswith("/actions/runs/7"):
            reads["run"] += 1
            n = reads["run"]
            step = (
                runs[n - 1] if n <= len(runs) else {"status": "in_progress"} if n <= pending else {}
            )
            if step == 404:
                raise subprocess.CalledProcessError(1, ["gh", "api"])
            responses[path].update(step)
        return responses[path]

    api.reads = reads
    return api


def _ci_world(loop, state="success", verdict_name="ACCEPT"):
    assert rc.main(loop["argv"]) == 0
    (run_dir,) = run_dirs(loop["out"])
    return run_dir, ci_api(loop, state, verdict_name)


def _responses(loop, state, verdict_name):
    (run_dir,) = run_dirs(loop["out"])
    pub = next(p for p in rc.phases(run_dir) if p["phase"] == "published")["result"]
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
    with zipfile.ZipFile(buf, "w") as z:  # fixed member times: the bytes, so the digest of
        # the artifact list and the zip served next, must match across a clock tick
        for name, body in ((f"{v['verdict_sha256']}.json", v),
                           (f"{v['verdict_sha256']}.repair.json", cg.repair_view(v))):  # fmt: skip
            z.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), json.dumps(body))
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
    return responses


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
    assert validation["github_observation"]["status"] == "completed"
    assert validation["github_observation"]["run_id"] == 7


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


def worker(loop, *flags, seconds="4"):
    import critical_loop

    argv = ["worker", "--extractor", "stub", "--db", str(loop["db"]), "--seconds", seconds]
    return critical_loop.main([*argv, "--repair-out", str(loop["out"]), *flags])


def test_worker_lane_takes_a_queued_incident_to_dispatch_and_ci_writeback(loop, monkeypatch):
    """No manual run or sync-ci: the worker claims, grades once, dispatches once, then
    observes the persisted run through one in_progress read to its terminal receipt."""
    api = ci_api(loop, pending=1)
    monkeypatch.setattr(rc, "api", api)
    monkeypatch.setattr(rc, "CI_POLL_S", 0.0)
    monkeypatch.setattr(rc, "LANE_IDLE_S", 0.01)
    assert worker(loop, "--repair-lane", "--repair-publish") == 0
    assert loop["calls"]["investigate"] == 1 and len(loop["calls"]["grade"]) == 1
    assert [c[0] for c in loop["gh"].calls] == ["push", "dispatch"]
    assert api.reads["run"] == 2  # one in_progress read, then the completed run
    assert tuple(incident(loop["conn"])) == (
        "ci_accepted_draft_open",
        "https://example.test/pull/9",
    )
    (run_dir,) = run_dirs(loop["out"])
    assert [p["phase"] for p in rc.phases(run_dir)][-3:] == [
        "publish_started",
        "published",
        "ci_synced",
    ]


def test_worker_lane_is_off_by_default_and_publish_needs_lane_consent(loop):
    assert worker(loop, seconds="0.3") == 0
    assert loop["calls"] == {"investigate": 0, "grade": []}
    assert loop["gh"].reads == 0 and not loop["out"].exists()
    with pytest.raises(SystemExit, match="needs --repair-lane"):
        worker(loop, "--repair-publish", seconds="0.3")


class FLCANARYError(RuntimeError):
    pass


def test_lane_holds_after_a_failure_and_never_polls_github_without_work(loop, monkeypatch, capsys):
    lane = rc.Lane(loop["db"], loop["out"], publish=True)
    with pytest.raises(SystemExit, match="another repair controller"):
        rc.Lane(loop["db"], loop["out"], publish=True)  # one controller per out root
    monkeypatch.setattr(rc, "investigate_job", lambda *a: (_ for _ in ()).throw(FLCANARYError()))
    assert lane.step(loop["conn"]) is True and lane.held
    reads = loop["gh"].reads
    assert lane.step(loop["conn"]) is False and loop["gh"].reads == reads  # held, sticky
    assert "FLCANARY" not in capsys.readouterr().out
    lane.close()
    with store.tx(loop["conn"]):
        loop["conn"].execute("UPDATE jobs SET status='succeeded'")
    idle = rc.Lane(loop["db"], tmp := loop["out"].parent / "idle", publish=True)
    assert idle.step(loop["conn"]) is False and loop["gh"].reads == reads and run_dirs(tmp) == []
    idle.close()


UNRENDERED = {"display_title": "feedback-loop", "status": "in_progress"}  # live, run 47949680596


def dispatches(loop):
    return [c[0] for c in loop["gh"].calls]


def test_late_run_title_after_ack_is_observed_to_ci_writeback_across_restarts(loop, monkeypatch):
    """The reviewer's case: a 200 ACK whose run reads back before its run-name renders. It is
    pending correlation of that exact run ID, observed by the lane after a restart and then
    by the standalone sync-ci, with one push and one dispatch in total."""
    gh = loop["gh"]

    def dispatch(workflow, ref, inputs):
        gh.calls.append(("dispatch", ref, inputs))
        return 200, {"workflow_run_id": 7}

    monkeypatch.setattr(gh, "dispatch", dispatch)
    monkeypatch.setattr(gh, "get_run", lambda rid: {**gh.list_runs(None, None)[0], **UNRENDERED},
                        raising=False)  # fmt: skip
    lane = rc.Lane(loop["db"], loop["out"], publish=True)
    assert lane.step(loop["conn"]) is True and not lane.held
    lane.close()  # worker restart
    (run_dir,) = run_dirs(loop["out"])
    assert rc.dispatched(run_dir)["status"] == "pending_correlation"
    assert incident(loop["conn"])["repair_status"] == "ci_dispatched"
    assert rc.main(loop["argv"]) == 1  # refused_open_dispatch: no new paid step meanwhile
    api = ci_api(loop, runs=[404, {"display_title": "feedback-loop"}])  # completed, no name yet
    monkeypatch.setattr(rc, "api", api)
    monkeypatch.setattr(rc, "CI_POLL_S", 0.0)
    lane = rc.Lane(loop["db"], loop["out"], publish=True)
    for _ in range(2):  # 404, then completed without its run-name: pending, nothing written
        lane.step(loop["conn"])
    lane.close()
    assert incident(loop["conn"])["repair_status"] == "ci_dispatched" and not lane.held
    assert rc.main(["sync-ci", "--db", str(loop["db"]), "--run-dir", str(run_dir)]) == 0
    assert tuple(incident(loop["conn"])) == (
        "ci_accepted_draft_open",
        "https://example.test/pull/9",
    )
    assert api.reads["run"] == 3 and dispatches(loop) == ["push", "dispatch"]
    assert loop["calls"]["investigate"] == 1 and len(loop["calls"]["grade"]) == 1


@pytest.mark.parametrize("case", ["wrong_identity", "timeout"])
def test_unbound_dispatch_goes_to_a_human_never_green(loop, monkeypatch, case):
    """A 204 ACK with no run listed yet is pending. The lane then correlates by the stored
    nonce, read-only. A run with that name on another main, or no bound run within the
    timeout, is needs_human with no PR link."""
    gh, listed = loop["gh"], []
    monkeypatch.setattr(gh, "list_runs", lambda w, since: [dict(r) for r in listed])
    assert rc.main(loop["argv"]) == 0
    (run_dir,) = run_dirs(loop["out"])
    pub = rc.dispatched(run_dir)
    assert (pub["status"], pub.get("run_id")) == ("pending_correlation", None)
    name = publisher.run_name("I-0001", pub["inputs"]["nonce"])
    listed.append({"id": 7, "display_title": name})
    if case == "wrong_identity":
        monkeypatch.setattr(rc, "api", ci_api(loop, runs=[{"head_sha": "0" * 40}]))
    else:
        monkeypatch.setattr(rc, "api", ci_api(loop, runs=[404]))
        monkeypatch.setattr(rc, "CI_TIMEOUT_S", -1.0)
    lane = rc.Lane(loop["db"], loop["out"], publish=True)
    lane.step(loop["conn"])
    lane.close()
    assert tuple(incident(loop["conn"])) == ("needs_human", None) and lane.held
    assert rc.dispatched(run_dir) is None and dispatches(loop) == ["push", "dispatch"]

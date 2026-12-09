"""Host repair coordinator: one due investigate job, end to end, opt-in and DEV only.

    repair_coordinator.py run --db DB --out-root DIR --live [--publish]
    repair_coordinator.py sync-ci --db DB --run-dir DIR       # read-only GitHub, writes the store
    critical_loop.py worker ... --repair-lane [--repair-publish]   # the unattended lane

`run` connects existing pieces and grades nothing itself:
1. Preflight, before any claim or paid call: a clean tree, HEAD equal to freshly fetched
   origin/main and to GitHub's main, origin exactly this repository, a loadable frozen grader,
   no unfinished journal, and no `repair/<id>` branch or open PR for the job about to be
   claimed. Incident IDs are per database, so a fresh DB can mint an ID that already has a
   branch. That is refused here, never overwritten.
2. investigate.run on exactly that job: the one paid SDK attempt and its DEV checks. Its
   BLOCKED `ci_runner_not_wired_here` record stays as it is.
3. One host grade: scripts/grade_candidate.py with the bare proposal, the frozen grader, the
   base grades and `--live stdin`, the project Keychain key piped on stdin.
4. A sealed ACCEPT or a sealed coverage-only retry eligible for fresh CI: the candidate and
   publisher.preconditions. With --publish, main, the branch and the security hold are
   checked again, then publisher.publish runs once over the operator's gh login.
Each step is journaled (0600, fsynced) before it starts. A run that finds an unfinished
journal never repeats its paid grade or dispatch: the incident goes to needs_human with the
evidence and any nonce kept. A security hold that lands while a child is already running is
seen when the child exits, the child is not cancelled.

`sync-ci` (observe) binds the journal's dispatched run, the bot statuses on the candidate,
the sealed CI verdict and the bot draft, appends a receipt, and sets pr_url and
repair_status. A green workflow alone is never acceptance, and nothing is ever labelled
merged or repaired.
Only repair_view fields reach repair_attempts.validation. Staff verdicts stay in the run dir.

An acknowledged dispatch stays open until a terminal receipt: `dispatched` (run identity
bound) or `pending_correlation` (publisher.PENDING: the ACKed run ID, or none, whose run is
not visible or whose run-name is not rendered yet). observe() reads that exact ID, or finds
it once by the stored nonce, read-only. A missing run or an unrendered title stays pending.
A wrong hard identity is needs_human. CI_TIMEOUT_S from publish_started is needs_human,
never green. Nothing here pushes or dispatches again for an open run.

Lane is the same two steps inside the worker, with no human command between them. One
controller per out root (an flock). While a dispatch is open it only observes that run, at
most once per CI_POLL_S, and starts no new paid step (`run` refuses then too). Otherwise
it peeks SQLite for a due job and makes no GitHub call when there is none. Any refusal,
stop or error holds the lane until the worker is restarted. Stopping the worker during a
paid step leaves an unfinished journal (needs_human at the next start) and does not kill a
child process that is already running.
"""

import feedback_loop  # noqa: F401, I001  must run before any agent import (env scrub)

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import evidence_replay as er
import report_repair_proposal as rrp
from repair_attempt import keychain_key

from feedback_loop import candidate_grade as cg
from feedback_loop import publisher, store
from feedback_loop.grade_display import grade_summary

ROOT = cg.ROOT
OWNER, REPO_NAME = rrp.REPO.split("/")
REMOTE = f"https://github.com/{rrp.REPO}.git"
FROZEN = Path("evals/frozen/grader.json")
BASE_GRADES = Path("evals/frozen/base_grades")
TERMINAL = {"stopped", "needs_human", "published", "correlated", "ci_synced"}
OPEN = ("dispatched", publisher.PENDING)  # acknowledged dispatches, observed to a receipt
CI_POLL_S = 60.0  # read-only GitHub checks of an open run, at most one a minute
CI_TIMEOUT_S = 3 * 3600.0  # ponytail: fixed bound, a slower run goes to a human
LANE_IDLE_S = 5.0  # SQLite peek interval when idle
api = rrp.gh_api  # read-only gh metadata for sync-ci


def github(incident_id: str | None = None):
    """Reads with no push target, or pushes only to this incident's repair branch."""
    return publisher.GhLoginGitHub(OWNER, REPO_NAME, incident_id, root=ROOT)


def investigate_job(db: Path, out: Path, job_id: str, base_grades: Path) -> int:
    import investigate  # imports the trusted agent, so only when a job is really run

    return investigate.run(
        argparse.Namespace(
            db=str(db), out=str(out), live=True, base_grades=base_grades, job_id=job_id
        )
    )


def grade(cmd: list[str], key: str) -> int:
    return subprocess.run(cmd, cwd=ROOT, input=key + "\n", text=True).returncode


def git(*args) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def journal(run_dir: Path, phase: str, **data) -> None:
    fd = os.open(run_dir / "journal.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, (json.dumps({"phase": phase, "at": store.now(), **data}) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def phases(run_dir: Path) -> list[dict]:
    path = run_dir / "journal.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def write_private(path: Path, body: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(body, f, indent=2)


def main_reasons(gh, main_sha: str | None = None) -> tuple[str | None, list[str]]:
    """Clean tree, exact origin, HEAD == fetched origin/main == GitHub main (== main_sha)."""
    reasons = []
    if git("status", "--porcelain", "--untracked-files=all"):
        reasons.append("tree_not_clean")
    if git("remote", "get-url", "origin") != REMOTE:
        reasons.append("origin_not_this_repository")
        return None, reasons
    git("fetch", "-q", "origin", "main")
    fetched, remote = git("rev-parse", "refs/remotes/origin/main"), gh.branch_sha("main")
    if git("rev-parse", "HEAD") != fetched:
        reasons.append("head_is_not_origin_main")
    if remote != fetched or (main_sha and fetched != main_sha):
        reasons.append("main_moved")
    return fetched, reasons


def held(conn, incident_id: str) -> bool:
    row = conn.execute(
        "SELECT repair_status FROM incidents WHERE incident_id=?", (incident_id,)
    ).fetchone()
    return row[0] in store.HUMAN_ONLY_REPAIR


def writeback(
    conn, job_id: str, incident_id: str, status: str | None, pr_url=None, **append
) -> None:
    """Append keys to the attempt's validation and set the incident status, never touching
    a security hold. Existing keys (the investigate record) are never rewritten."""
    with store.tx(conn):
        row = conn.execute(
            "SELECT validation FROM repair_attempts WHERE job_id=?", (job_id,)
        ).fetchone()
        validation = json.loads(row[0] or "{}") if row else {}
        for key, value in append.items():
            if key == "ci_receipts":
                validation[key] = [*validation.get(key, []), value]
            else:
                validation[key] = value
        conn.execute(
            "UPDATE repair_attempts SET validation=?, updated_at=? WHERE job_id=?",
            (json.dumps(validation), store.now(), job_id),
        )
        if status and store.set_repair_status(conn, incident_id, status) and pr_url:
            conn.execute("UPDATE incidents SET pr_url=? WHERE incident_id=?", (pr_url, incident_id))


def settle_unfinished(conn, out_root: Path) -> list[str]:
    """Any journal without a terminal phase: needs_human, never resumed or repeated."""
    settled = []
    for run_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        done = phases(run_dir)
        if not done or done[-1]["phase"] in TERMINAL:
            continue
        nonce = next((p["nonce"] for p in done if p["phase"] == "publish_started"), None)
        reason = f"unfinished_after:{done[-1]['phase']}"
        journal(run_dir, "needs_human", reason=reason, nonce=nonce)
        first = done[0]
        writeback(
            conn,
            first["job_id"],
            first["incident_id"],
            "needs_human",
            coordinator={"state": "needs_human", "reason": reason},
        )
        settled.append(run_dir.name)
    return settled


def due_job(conn):
    return conn.execute(
        "SELECT job_id, incident_id FROM jobs WHERE kind='investigate' AND attempts < :cap AND"
        f" {store._DUE} ORDER BY created_at LIMIT 1",
        {"now": store.now(), "cap": store.MAX_ATTEMPTS["investigate"]},
    ).fetchone()


def run(args) -> int:
    if not args.live:
        print(
            json.dumps(
                {
                    "status": "refused",
                    "reasons": [
                        "consent_missing: --live is required,"
                        " this runs one paid repair attempt and one paid host grade"
                    ],
                }
            )
        )
        return 2
    os.umask(0o077)  # staff files from every child are private too
    conn = store.connect(Path(args.db))
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    settled = settle_unfinished(conn, out_root)
    if settled:
        print(json.dumps({"status": "needs_human", "unfinished": settled}))
        return 1
    if open_dispatches(out_root):  # observe it first (sync-ci or the lane), never stack work
        print(json.dumps({"status": "refused_open_dispatch", "runs": open_dispatches(out_root)}))
        return 1
    gh = github()
    main_sha, reasons = main_reasons(gh)
    if cg.load_frozen_grader(ROOT / FROZEN)[0] is None:
        reasons.append("frozen_grader_unloadable")
    job = due_job(conn)
    if job is None and not reasons:
        print(json.dumps({"claimed": None}))
        return 0
    if job is not None:
        incident, branch = job["incident_id"], publisher.branch_for(job["incident_id"])
        gh = github(incident)
        if held(conn, incident):
            reasons.append("needs_human_security")
        if gh.branch_sha(branch) is not None:
            reasons.append("repair_branch_exists")
        if any((pr.get("head") or {}).get("ref") == branch for pr in gh.open_prs()):
            reasons.append("repair_pr_exists")
    if reasons:
        print(json.dumps({"status": "refused_before_claim", "reasons": reasons}))
        return 1

    run_dir = out_root / job["job_id"]
    run_dir.mkdir(mode=0o700)
    ids = {"job_id": job["job_id"], "incident_id": incident}
    journal(run_dir, "preflight", main_sha=main_sha, **ids)

    def stop(phase, reason, status=None, **append):
        journal(run_dir, phase, reason=reason)
        writeback(
            conn,
            job["job_id"],
            incident,
            status,
            coordinator={"state": phase, "reason": reason},
            **append,
        )
        print(json.dumps({"status": phase, "reason": reason, **ids}))
        return 1

    journal(run_dir, "investigate_started")
    investigate_job(Path(args.db), run_dir / "investigation", job["job_id"], ROOT / BASE_GRADES)
    journal(run_dir, "investigate_done")
    row = conn.execute("SELECT * FROM repair_attempts WHERE job_id=?", (job["job_id"],)).fetchone()
    if row is None:
        journal(run_dir, "stopped", reason="not_claimed")
        return 1
    state = json.loads(row["validation"] or "{}").get("state")
    if state != "BLOCKED" or not row["patch_sha256"] or row["base_sha"] != main_sha:
        return stop("stopped", f"no_gradable_candidate:{state}")  # investigate set the status
    attempt = run_dir / "investigation" / "attempt"
    proposal = json.loads((attempt / "attempt.json").read_text())["proposal"]
    patch = (attempt / "proposal.patch").read_bytes()
    if {cg.sha256(patch), proposal["patch_sha256"]} != {row["patch_sha256"]} or proposal[
        "base_sha"
    ] != main_sha:
        return stop("stopped", "proposal_identity_mismatch", "needs_human")
    write_private(run_dir / "proposal.json", proposal)  # the bare proposal, not attempt.json
    target = json.loads((run_dir / "investigation" / "context.json").read_text())["request"][
        "case_id"
    ]
    if held(conn, incident):
        return stop("stopped", "needs_human_security", "needs_human_security")

    grade_dir = run_dir / "grade"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "grade_candidate.py"),
        "--patch",
        str(attempt / "proposal.patch"),
        "--base-sha",
        main_sha,
        "--target-case",
        target,
        "--proposal",
        str(run_dir / "proposal.json"),
        "--frozen-grader",
        str(ROOT / FROZEN),
        "--base-grades",
        str(ROOT / BASE_GRADES),
        "--out",
        str(grade_dir),
        "--live",
        "stdin",
    ]
    journal(run_dir, "grade_started")
    key = keychain_key()
    code = grade(cmd, key)
    del key
    files = [p for p in grade_dir.glob("*.json") if not p.name.endswith(".repair.json")]
    verdict = json.loads(files[0].read_text()) if len(files) == 1 else {}
    body = cg.unsealed(verdict, "verdict_sha256", "candidate_verdict") if verdict else None
    bound = body is not None and (
        body["incident_id"],
        body["base_sha"],
        body["patch_sha256"],
        body["harness_sha256"],
    ) == (incident, main_sha, row["patch_sha256"], cg.harness_sha256(ROOT))
    view = cg.repair_view(verdict) if bound else None
    repair_file = grade_dir / f"{verdict.get('verdict_sha256')}.repair.json"
    if bound and (not repair_file.exists() or json.loads(repair_file.read_text()) != view):
        bound = False
    journal(
        run_dir,
        "grade_done",
        exit=code,
        bound=bound,
        verdict=verdict.get("verdict"),
        verdict_sha256=verdict.get("verdict_sha256"),
    )
    host_grade = {
        "verdict_sha256": verdict.get("verdict_sha256"),
        **(
            {k: view[k] for k in ("verdict", "reasons", "protected_set_blocked")}
            if view
            else {"verdict": None, "reasons": ["host_grade_unbound"]}
        ),
    }
    if bound:
        host_grade.update(summary=grade_summary(body), recorded_at=store.now())
    fresh_ci_retry = bool(
        bound
        and args.publish
        and code == 1
        and view["verdict"] == "BLOCKED"
        and body.get("eligible_for_fresh_ci") is True
    )
    if fresh_ci_retry:
        host_grade["eligible_for_fresh_ci"] = True
    elif not bound or code != 0 or view["verdict"] != "ACCEPT":
        return stop("stopped", "host_grade_not_accept", "host_grade_blocked", host_grade=host_grade)
    fingerprint = conn.execute(
        "SELECT fingerprint FROM incidents WHERE incident_id=?", (incident,)
    ).fetchone()[0]
    candidate = publisher.candidate_commit(ROOT, main_sha, patch, incident)
    reasons = publisher.preconditions(
        verdict,
        candidate_sha=candidate,
        main_sha=main_sha,
        patch=patch,
        fingerprint=fingerprint,
        root=ROOT,
        fresh_ci_retry=fresh_ci_retry,
    )
    journal(
        run_dir,
        "candidate",
        candidate_sha=candidate,
        reasons=reasons,
        derived_patch_sha256=cg.sha256(git_diff(main_sha, candidate)),
    )
    if reasons:
        return stop(
            "stopped",
            "preconditions:" + ",".join(reasons),
            "host_grade_blocked",
            host_grade=host_grade,
        )
    if not args.publish:
        stop("stopped", "publish_not_requested", "host_grade_accepted", host_grade=host_grade)
        return 0

    _, reasons = main_reasons(gh, main_sha)  # the grade took a while: nothing may have moved
    if gh.branch_sha(branch) is not None:
        reasons.append("repair_branch_exists")
    if held(conn, incident):
        reasons.append("needs_human_security")
    if reasons:
        return stop(
            "stopped",
            "before_publish:" + ",".join(reasons),
            "needs_human_security" if "needs_human_security" in reasons else "needs_human",
            host_grade=host_grade,
        )
    nonce = secrets.token_hex(8)
    journal(run_dir, "publish_started", nonce=nonce, candidate_sha=candidate)
    try:
        result = publisher.publish(
            verdict,
            gh,
            candidate_sha=candidate,
            main_sha=main_sha,
            patch=patch,
            fingerprint=fingerprint,
            root=ROOT,
            fresh_ci_retry=fresh_ci_retry,
            nonce=nonce,
            attempts=1,  # one read here, observe() correlates read-only from the journal
        )
    except Exception:  # noqa: BLE001  recorded for a human, never retried
        result = {"status": "exception", "reasons": ["publish_raised"]}
    journal(run_dir, "published", result=result)
    ok = result["status"] in OPEN
    writeback(
        conn,
        job["job_id"],
        incident,
        "ci_dispatched" if ok else "needs_human",
        host_grade=host_grade,
        publication={k: result.get(k) for k in ("status", "reasons", "run_id", "candidate_sha")},
    )
    print(json.dumps({"status": result["status"], "run_id": result.get("run_id"), **ids}))
    return 0 if ok else 1


def git_diff(base: str, head: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--binary", "--full-index", base, head],
        capture_output=True,
        check=True,
    ).stdout


def dispatched(run_dir: Path) -> dict | None:
    """The journal's acknowledged dispatch result while it has no terminal CI receipt."""
    done = {p["phase"]: p for p in phases(run_dir)}
    result = (done.get("published") or {}).get("result") or {}
    return None if "ci_synced" in done or result.get("status") not in OPEN else result


def open_dispatches(out_root: Path) -> list[str]:
    return [d.name for d in sorted(out_root.iterdir()) if d.is_dir() and dispatched(d)]


def observe(conn, run_dir: Path) -> dict:
    """One bounded read of the journaled open dispatch. A terminal result is written back
    with a new receipt and journaled as ci_synced. A pending one changes nothing, until
    CI_TIMEOUT_S, which is needs_human."""
    result = dispatched(run_dir)
    if result is None:
        raise SystemExit("this journal has no open dispatch")
    done = {p["phase"]: p for p in phases(run_dir)}
    incident, main_sha = done["preflight"]["incident_id"], done["preflight"]["main_sha"]
    cand, nonce = done["candidate"]["candidate_sha"], done["publish_started"]["nonce"]
    name, branch = publisher.run_name(incident, nonce), publisher.branch_for(incident)
    started = dt.datetime.fromisoformat(done["publish_started"]["at"])
    run_id = (done.get("correlated") or {}).get("run_id") or result.get("run_id")

    def finish(status, repair_status, reasons, pr_url=None, ci_sha=None):
        receipt = {"run_id": run_id, "nonce": nonce, "candidate_sha": cand, "main_sha": main_sha,
                   "ci_verdict_sha256": ci_sha, "reasons": reasons, "at": store.now()}  # fmt: skip
        writeback(conn, done["preflight"]["job_id"], incident, repair_status, pr_url=pr_url,
                  ci_receipts=receipt)  # fmt: skip
        journal(run_dir, "ci_synced", status=status, reasons=reasons)
        return {"status": status, "reasons": reasons, "pr_url": pr_url}

    def pending(reason):
        if (dt.datetime.now(dt.UTC) - started).total_seconds() > CI_TIMEOUT_S:
            return finish("timeout", "needs_human", ["ci_observation_timeout", reason])
        return {"status": "pending", "reasons": [reason], "run_id": run_id}

    def bind():
        nonlocal run_id
        if run_id is None:  # no ID in the ACK: the stored nonce, read-only, never a new dispatch
            since = started - dt.timedelta(seconds=60)
            runs = [r for r in github().list_runs(publisher.WORKFLOW_FILE, since)
                    if r.get("display_title") == name]  # fmt: skip
            if len(runs) > 1:
                return finish("needs_human", "needs_human", ["run_correlation_ambiguous"])
            if not runs:
                return pending("run_not_found_by_nonce")
            run_id = int(runs[0]["id"])
            journal(run_dir, "correlated", run_id=run_id)
        try:
            run = api(f"repos/{rrp.REPO}/actions/runs/{int(run_id)}")
        except subprocess.CalledProcessError:  # 404 until visible, or a failed read
            return pending("run_not_visible")
        hard = [r for r in rrp.run_reasons(run, int(run_id))
                if r not in ("run_not_completed", "run_title_unexpected")]  # fmt: skip
        if run.get("head_sha") != main_sha:
            hard.append("run_not_on_pinned_main")
        if run.get("display_title") != name and not publisher.title_not_rendered(run):
            hard.append("run_is_not_this_dispatch")
        if hard:
            return finish("needs_human", "needs_human", sorted(set(hard)))
        if run.get("display_title") != name:
            return pending("run_title_not_rendered")
        if run.get("status") in {"queued", "in_progress", "completed"}:
            writeback(
                conn,
                done["preflight"]["job_id"],
                incident,
                None,
                github_observation={
                    "run_id": run_id,
                    "status": run["status"],
                    "observed_at": store.now(),
                },
            )
        if run.get("status") != "completed":
            return pending("run_not_completed")
        reasons = []
        statuses = api(f"repos/{rrp.REPO}/commits/{cand}/statuses?per_page=100")
        reasons += er.status_reasons(
            statuses, run.get("html_url"), {"unit": "success", "gate": "success"}
        )
        art, data = er.download(api, int(run_id), incident, nonce)
        ci_sha = None
        if art is None:
            reasons.append(data)
        else:
            try:
                verdict, repair = rrp.read_artifact(data)
            except ValueError as exc:
                reasons.append(str(exc))
            else:
                body = cg.unsealed(verdict, "verdict_sha256", "candidate_verdict")
                ci_sha = verdict.get("verdict_sha256")
                if body is None or (
                    body["verdict"],
                    body["blocking_reasons"],
                    body["incident_id"],
                    body["base_sha"],
                    body["patch_sha256"],
                ) != ("ACCEPT", [], incident, main_sha, cg.sha256(git_diff(main_sha, cand))):
                    reasons.append("ci_verdict_not_bound_accept")
                if body is not None and repair != cg.repair_view(verdict):
                    reasons.append("repair_view_does_not_match_verdict")
        prs = [
            p
            for p in api(f"repos/{rrp.REPO}/pulls?state=open&per_page=100")
            if (p.get("head") or {}).get("ref") == branch
        ]
        pr_url = prs[0].get("html_url") if len(prs) == 1 else None
        if len(prs) != 1 or rrp.pr_reasons(prs[0], branch, cand):
            reasons.append("bot_draft_not_bound")
            pr_url = None
        reasons = sorted(set(reasons))
        if reasons:
            return finish("not_accepted", "ci_not_accepted", reasons, ci_sha=ci_sha)
        return finish("accepted_draft_open", "ci_accepted_draft_open", [], pr_url, ci_sha)

    try:
        return bind()
    except Exception:  # noqa: BLE001  any failed read stays pending, bounded by the timeout
        return pending("ci_read_failed")


def sync_ci(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    with controller_lock(run_dir.parent):  # never alongside a lane observing the same run
        out = observe(store.connect(Path(args.db)), run_dir)
    print(json.dumps(out))
    return 1 if out["status"] in ("not_accepted", "needs_human", "timeout") else 0


@contextlib.contextmanager
def controller_lock(out_root: Path):
    """One repair controller per out root, CLI or lane, released when the holder ends."""
    out_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(out_root / ".controller.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise SystemExit("another repair controller holds this out root") from None
    try:
        yield
    finally:
        os.close(fd)


class Lane:
    """The worker's opt-in repair lane: run() for a due job, observe() for an open dispatch."""

    def __init__(self, db, out_root, *, publish: bool):
        self.db, self.publish = Path(db), publish
        self.out_root = Path(out_root).resolve()
        self._lock = contextlib.ExitStack()
        self._lock.enter_context(controller_lock(self.out_root))
        self.held, self.next_poll = None, 0.0

    def close(self):
        self._lock.close()

    def hold(self, reason: str) -> None:
        self.held = reason  # sticky until the worker restarts
        print(json.dumps({"repair_lane": "held", "reason": reason}), flush=True)

    def step(self, conn) -> bool:
        if self.held:
            return False
        open_runs = [d for d in sorted(self.out_root.iterdir()) if d.is_dir() and dispatched(d)]
        if open_runs:  # never start new paid work while a dispatch is unsettled
            if time.monotonic() < self.next_poll:
                return False
            self.next_poll = time.monotonic() + CI_POLL_S
            return self._observe(conn, open_runs[0])
        if due_job(conn) is None:  # SQLite only, no GitHub call without work
            return False
        ns = argparse.Namespace(
            db=str(self.db), out_root=str(self.out_root), live=True, publish=self.publish
        )
        try:
            code = run(ns)
        except (Exception, SystemExit):  # noqa: BLE001  constant text, the journal has the phase
            code = None
        if code != 0:
            self.hold("repair run did not finish cleanly, see its journal")
        return True

    def _observe(self, conn, run_dir: Path) -> bool:
        out = observe(conn, run_dir)  # read failures are pending inside, bounded by its timeout
        if out["status"] in ("needs_human", "timeout"):
            self.hold("trusted CI run not bound in time or not this dispatch, see its journal")
        elif out["status"] != "pending":
            print(json.dumps({"repair_lane": "ci_synced", "status": out["status"]}), flush=True)
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one due investigate job end to end")
    r.add_argument("--db", required=True)
    r.add_argument("--out-root", required=True, help="private run dirs and journals")
    r.add_argument("--live", action="store_true", help="consent: one paid attempt and grade")
    r.add_argument("--publish", action="store_true", help="consent: push and dispatch once")
    s = sub.add_parser("sync-ci", help="bind the dispatched CI result back into the store")
    s.add_argument("--db", required=True)
    s.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "sync-ci":
        return sync_ci(args)
    if not args.live:
        return run(args)  # the consent refusal, before any lock or file
    with controller_lock(Path(args.out_root).resolve()):
        return run(args)


if __name__ == "__main__":
    sys.exit(main())

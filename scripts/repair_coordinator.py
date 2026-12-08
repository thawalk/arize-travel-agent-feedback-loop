"""Host repair coordinator: one due investigate job, end to end, opt-in and DEV only.

    repair_coordinator.py run --db DB --out-root DIR --live [--publish]
    repair_coordinator.py sync-ci --db DB --run-dir DIR       # read-only GitHub, writes the store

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
4. Only a sealed, complete ACCEPT: the one-parent candidate commit and
   publisher.preconditions. With --publish, main, the branch and the security hold are
   checked again, then publisher.publish runs once over the operator's gh login.
Each step is journaled (0600, fsynced) before it starts. A run that finds an unfinished
journal never repeats its paid grade or dispatch: the incident goes to needs_human with the
evidence and any nonce kept. A security hold that lands while a child is already running is
seen when the child exits, the child is not cancelled.

`sync-ci` binds the journal's dispatched run, the bot statuses on the candidate, the sealed
CI verdict and the bot draft, appends a receipt, and sets pr_url and repair_status. A green
workflow alone is never acceptance, and nothing is ever labelled merged or repaired.
Only repair_view fields reach repair_attempts.validation. Staff verdicts stay in the run dir.
"""

import feedback_loop  # noqa: F401, I001  must run before any agent import (env scrub)

import argparse
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

import evidence_replay as er
import report_repair_proposal as rrp
from repair_attempt import keychain_key

from feedback_loop import candidate_grade as cg
from feedback_loop import publisher, store

ROOT = cg.ROOT
OWNER, REPO_NAME = rrp.REPO.split("/")
REMOTE = f"https://github.com/{rrp.REPO}.git"
FROZEN = Path("evals/frozen/grader.json")
BASE_GRADES = Path("evals/frozen/base_grades")
TERMINAL = {"stopped", "needs_human", "published"}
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


def writeback(conn, job_id: str, incident_id: str, status: str, pr_url=None, **append) -> None:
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
    if not bound or code != 0 or view["verdict"] != "ACCEPT":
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
            nonce=nonce,
        )
    except Exception as exc:  # noqa: BLE001  recorded for a human, never retried
        result = {"status": "exception", "reasons": [type(exc).__name__]}
    journal(run_dir, "published", result=result)
    ok = result["status"] == "dispatched"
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


def sync_ci(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    done = {p["phase"]: p for p in phases(run_dir)}
    result = (done.get("published") or {}).get("result") or {}
    if result.get("status") != "dispatched":
        raise SystemExit("this journal has no dispatched run")
    incident, main_sha = done["preflight"]["incident_id"], done["preflight"]["main_sha"]
    cand, run_id = done["candidate"]["candidate_sha"], int(result["run_id"])
    nonce, branch = done["publish_started"]["nonce"], publisher.branch_for(incident)
    run = api(f"repos/{rrp.REPO}/actions/runs/{run_id}")
    reasons = rrp.run_reasons(run, run_id)
    if "run_not_completed" in reasons:
        print(json.dumps({"status": "pending", "run_id": run_id}))
        return 0
    if (
        run.get("display_title") != publisher.run_name(incident, nonce)
        or run.get("head_sha") != main_sha
    ):
        reasons.append("run_is_not_this_dispatch")
    statuses = api(f"repos/{rrp.REPO}/commits/{cand}/statuses?per_page=100")
    reasons += er.status_reasons(
        statuses, run.get("html_url"), {"unit": "success", "gate": "success"}
    )
    art, data = er.download(api, run_id, incident, nonce)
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
    receipt = {
        "run_id": run_id,
        "nonce": nonce,
        "candidate_sha": cand,
        "main_sha": main_sha,
        "ci_verdict_sha256": ci_sha,
        "reasons": reasons,
        "at": store.now(),
    }
    conn = store.connect(Path(args.db))
    writeback(
        conn,
        done["preflight"]["job_id"],
        incident,
        "ci_not_accepted" if reasons else "ci_accepted_draft_open",
        pr_url=None if reasons else pr_url,
        ci_receipts=receipt,
    )
    print(
        json.dumps(
            {
                "status": "not_accepted" if reasons else "accepted_draft_open",
                "reasons": reasons,
                "pr_url": pr_url,
            }
        )
    )
    return 1 if reasons else 0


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
    return run(args) if args.cmd == "run" else sync_ci(args)


if __name__ == "__main__":
    sys.exit(main())

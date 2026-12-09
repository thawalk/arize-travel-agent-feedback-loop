"""Read-only GitHub reconciliation, persisted as later receipts on an existing repair.

No workflow, PR, provider or email writes. Original investigation results are retained.
"""

import datetime as dt
import json
import subprocess
import time
from pathlib import Path

from feedback_loop import candidate_grade as cg
from feedback_loop import store

REPO = "thawalk/arize-travel-agent-feedback-loop"
KIND = "incident_ci_sync.v1"
# On a BLOCKED run these are expected, so they do not make a bound BLOCKED unverified.
# They still prevent ACCEPT, which needs no reasons at all.
_EXPECTED_ON_BLOCKED = {
    "workflow_not_successful",
    "ci_verdict_not_bound_accept",
    "ci_status_not_bound_success:unit",
    "ci_status_not_bound_success:v1-gate",
}


def github_reader():
    """One bounded refresh, using gh's existing login without handling its credentials."""
    deadline = time.monotonic() + 30

    def read(path, *, raw=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("github_refresh_timeout")
        p = subprocess.run(
            ["gh", "api", path], capture_output=True, check=True, timeout=min(12, remaining)
        )
        if len(p.stdout) > 16 * 1024 * 1024:
            raise ValueError("github_response_too_large")
        return p.stdout if raw else json.loads(p.stdout)

    return read


def _review_state(reviews):
    current = {}
    for review in reviews:
        login = (review.get("user") or {}).get("login")
        if login and not login.endswith("[bot]") and review.get("state") != "COMMENTED":
            current[login] = review.get("state")
    if "CHANGES_REQUESTED" in current.values():
        return "changes_requested"
    return "approved" if "APPROVED" in current.values() else "review_pending"


def check(bundle_path: Path, db_path: Path, *, api=None):
    """Reconcile the selected recorded grade with the current PR head and exact run."""
    from feedback_loop.workbench import load_ci_result
    from scripts import report_repair_proposal as rrp

    summary = load_ci_result(bundle_path, db_path)
    bundle = json.loads(Path(bundle_path).read_text())
    read = api or github_reader()
    run_id = int(summary["run_url"].rsplit("/", 1)[-1])
    pr_number = int(summary["pr_url"].rsplit("/", 1)[-1])
    out = {
        **summary,
        "kind": KIND,
        "observed_at": store.now(),
        "run_id": run_id,
        "ci_status": "unverified",
        "pr_state": "unknown",
        "is_draft": None,
        "head_sha": None,
        "review_state": "unknown",
        "reasons": [],
    }
    reasons = []
    bound_blocked = False  # sealed CI verdict is BLOCKED and bound to this run, base and patch
    try:
        pr = read(f"repos/{REPO}/pulls/{pr_number}")
        out.update(
            pr_state="merged" if pr.get("merged") else pr.get("state", "unknown"),
            is_draft=pr.get("draft"),
            head_sha=(pr.get("head") or {}).get("sha"),
        )
        identity = rrp.pr_reasons(pr, f"repair/{summary['incident_id']}", summary["candidate_sha"])
        # Closed, merged and ready-for-review states are observable lifecycle states, not
        # identity mismatches. They never mean this service merged or deployed a repair.
        reasons += [r for r in identity if r not in ("pr_not_draft", "pr_not_open")]
        if out["head_sha"] != summary["candidate_sha"]:
            out["ci_status"] = "stale"
            out["reasons"] = sorted(set(reasons + ["pr_head_changed_since_grade"]))
            return out
        if bundle["incident_fingerprint"] not in (pr.get("body") or ""):
            reasons.append("pr_incident_fingerprint_mismatch")
        reviews = read(f"repos/{REPO}/pulls/{pr_number}/reviews?per_page=100")
        out["review_state"] = _review_state(reviews) if len(reviews) < 100 else "unknown"
        run = read(f"repos/{REPO}/actions/runs/{run_id}")
        reasons += rrp.run_reasons(run, run_id)
        title = rrp.TITLE.fullmatch(run.get("display_title") or "")
        if not title or title.group(1) != summary["incident_id"]:
            reasons.append("run_incident_mismatch")
        if run.get("head_sha") != summary["base_sha"]:
            reasons.append("run_base_mismatch")
        if run.get("conclusion") != "success":
            reasons.append("workflow_not_successful")
        if title:
            name = f"staff-verdict-{summary['incident_id']}-{title.group(2)}"
            arts = read(f"repos/{REPO}/actions/runs/{run_id}/artifacts?per_page=100")
            matches = [a for a in arts.get("artifacts", []) if a.get("name") == name]
            if len(matches) != 1 or matches[0].get("expired"):
                reasons.append("ci_artifact_missing_or_expired")
            else:
                art = matches[0]
                raw = read(f"repos/{REPO}/actions/artifacts/{int(art['id'])}/zip", raw=True)
                if art.get("digest") != "sha256:" + cg.sha256(raw):
                    reasons.append("ci_artifact_digest_mismatch")
                verdict, repair = rrp.read_artifact(raw)
                body = cg.unsealed(verdict, "verdict_sha256", "candidate_verdict")
                if (
                    body is None
                    or verdict.get("verdict_sha256") != summary["verdict_sha256"]
                    or repair != cg.repair_view(verdict)
                ):
                    reasons.append("ci_artifact_not_recorded_verdict")
                elif (
                    body.get("verdict"),
                    body.get("blocking_reasons"),
                    body.get("base_sha"),
                    body.get("patch_sha256"),
                    body.get("incident_id"),
                ) != (
                    "ACCEPT",
                    [],
                    summary["base_sha"],
                    summary["patch_sha256"],
                    summary["incident_id"],
                ):
                    reasons.append("ci_verdict_not_bound_accept")
                    bound_blocked = (
                        body.get("verdict"),
                        body.get("base_sha"),
                        body.get("patch_sha256"),
                        body.get("incident_id"),
                    ) == (
                        "BLOCKED",
                        summary["base_sha"],
                        summary["patch_sha256"],
                        summary["incident_id"],
                    )
                    if bound_blocked:
                        reasons += rrp.candidate_reasons(cg.ROOT, body, summary["candidate_sha"])
                else:
                    reasons += rrp.candidate_reasons(cg.ROOT, body, summary["candidate_sha"])
        statuses = read(f"repos/{REPO}/commits/{summary['candidate_sha']}/statuses?per_page=100")
        for context in ("feedback-loop/unit", "feedback-loop/v1-gate"):
            # GitHub returns statuses newest first. A newer run must not be hidden by
            # filtering to the selected historical run before selecting current status.
            found = [
                s
                for s in statuses
                if s.get("context") == context and (s.get("creator") or {}).get("login") == rrp.BOT
            ]
            latest = found[0] if found else {}
            if latest.get("target_url") != summary["run_url"]:
                bound_blocked = False  # a newer or missing status is not this run's result
            if latest.get("state") != "success" or latest.get("target_url") != summary["run_url"]:
                reasons.append("ci_status_not_bound_success:" + context.rsplit("/", 1)[-1])
        if bound_blocked and set(reasons) <= _EXPECTED_ON_BLOCKED:
            out["ci_status"], out["reasons"] = "blocked", []
        else:
            out["ci_status"] = "unverified" if reasons else "accepted"
            out["reasons"] = sorted(set(reasons))
    except Exception:  # fixed error code only, never API bodies or credential-bearing errors
        out["ci_status"], out["reasons"] = "read_failed", ["github_refresh_failed"]
    return out


def sync(db_path: Path, bundle_path: Path, *, api=None):
    """Append an observation to the existing attempt. Never alter its historical verdict."""
    receipt = check(bundle_path, db_path, api=api)
    conn = store.connect(Path(db_path))
    try:
        with store.tx(conn):
            rows = conn.execute(
                "SELECT job_id,validation FROM repair_attempts WHERE incident_id=?"
                " ORDER BY created_at,job_id",
                (receipt["incident_id"],),
            ).fetchall()
            if not rows:
                raise ValueError("incident_has_no_repair_attempt")
            requested_job = json.loads(Path(bundle_path).read_text()).get("repair_job_id")
            if requested_job:
                rows = [r for r in rows if r["job_id"] == requested_job]
            if len(rows) != 1:
                raise ValueError("repair_attempt_link_missing_or_ambiguous")
            row = rows[0]
            validation = json.loads(row["validation"] or "{}")
            validation["ci_receipts"] = [*validation.get("ci_receipts", []), receipt]
            conn.execute(
                "UPDATE repair_attempts SET validation=?,updated_at=? WHERE job_id=?",
                (json.dumps(validation), receipt["observed_at"], row["job_id"]),
            )
            status = {
                "accepted": "ci_accepted_draft_open",
                "blocked": "ci_not_accepted",
            }.get(receipt["ci_status"], "ci_status_unverified")
            if receipt["ci_status"] == "accepted" and receipt["pr_state"] != "open":
                status = "pr_" + receipt["pr_state"]
            if store.set_repair_status(conn, receipt["incident_id"], status):
                conn.execute(
                    "UPDATE incidents SET pr_url=? WHERE incident_id=?",
                    (receipt["pr_url"], receipt["incident_id"]),
                )
    finally:
        conn.close()
    return receipt


def current(receipts):
    """The newest persisted observation, with a closed safe shape and age disclosure."""
    rows = [r for r in receipts if isinstance(r, dict) and r.get("kind") == KIND]
    if not rows:
        return None
    allowed = {
        "incident_id",
        "verdict",
        "mode",
        "target_case",
        "base_passes",
        "base_repeats",
        "candidate_passes",
        "candidate_repeats",
        "cases_graded",
        "coverage_complete",
        "grading_result",
        "suite",
        "no_regressions",
        "unit_status",
        "new_model_calls",
        "base_sha",
        "patch_sha256",
        "verdict_sha256",
        "run_url",
        "pr_url",
        "candidate_sha",
        "recorded_at",
        "human_review_pending",
        "kind",
        "observed_at",
        "run_id",
        "ci_status",
        "pr_state",
        "is_draft",
        "head_sha",
        "review_state",
        "reasons",
    }
    from feedback_loop.workbench import REPO_PR_URL, REPO_RUN_URL

    result = {k: v for k, v in rows[-1].items() if k in allowed}
    for key, pattern in (("run_url", REPO_RUN_URL), ("pr_url", REPO_PR_URL)):
        if not (isinstance(result.get(key), str) and pattern.fullmatch(result[key])):
            result[key] = None  # rendered as a link, so only this repo's run or PR
    at = dt.datetime.fromisoformat(result["observed_at"])
    result["stale"] = (dt.datetime.now(dt.UTC) - at).total_seconds() > 300
    if result["stale"]:
        result["ci_status"] = "stale"
    return result

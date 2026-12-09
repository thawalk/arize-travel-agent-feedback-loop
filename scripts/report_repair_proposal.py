"""Report a historical repair with inconclusive coverage as an Inconclusive draft PR.

Run only by `.github/workflows/report-repair-proposal.yml` on main. It reads one finished
`feedback-loop` run and its sealed staff verdict artifact, re-checks the candidate branch
against that verdict, and opens at most one draft PR as github-actions[bot]. It never
regrades, reseals, posts statuses, approves, readies or merges. An ACCEPT verdict is
refused because the original workflow already opens that PR itself.

`--auto` is how the workflow runs after each completed feedback-loop run. It skips, without
posting, a sealed verdict that is simply not eligible (ACCEPT or any other blocker). Problems
with the run, the artifact, the seal's binding to the run, the candidate or an existing PR
still fail as in a manual run.

Only the coarse repair view reaches the PR body: DEV counts and one protected-set signal,
never held-out case IDs, prompts or findings.

    python scripts/report_repair_proposal.py --run-id 47892496489 [--dry-run] [--auto]
"""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feedback_loop import candidate_grade as cg  # noqa: E402
from feedback_loop.grade_display import grade_summary  # noqa: E402
from feedback_loop.publisher import base_is_direct_parent  # noqa: E402

REPO = "thawalk/arize-travel-agent-feedback-loop"
WORKFLOW_ID = 444541314  # feedback-loop.yml
WORKFLOW_PATH = ".github/workflows/feedback-loop.yml"
TITLE = re.compile(r"feedback-loop (I-[0-9]{4}) ([0-9a-f]{16})")
MEMBER = re.compile(r"([0-9a-f]{64})(\.json|\.repair\.json|\.evidence\.jsonl)")
BOT = "github-actions[bot]"
MAX_ZIP = 16 * 1024 * 1024  # compressed download cap, room for the evidence sidecar
MAX_MEMBER = 2 * 1024 * 1024  # each of the two sealed JSON members that are read
# Eligibility reasons that mean the verdict is not this run's trusted verdict. Any other
# reason is the grader's own sealed outcome, which `--auto` may skip.
BINDING = {"verdict_seal_invalid", "verdict_incident_not_run_incident",
           "verdict_base_is_not_run_head", "repair_view_does_not_match_verdict"}  # fmt: skip


def gh_api(path: str, *, raw: bool = False):
    out = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github+json", path],
                         capture_output=True, check=True, timeout=60).stdout  # fmt: skip
    return out if raw else json.loads(out)


def run_reasons(run: dict, run_id: int) -> list[str]:
    checks = {
        "run_id_mismatch": run.get("id") == run_id,
        "run_wrong_workflow": run.get("workflow_id") == WORKFLOW_ID
        and (run.get("path") or "").split("@")[0] == WORKFLOW_PATH,
        "run_wrong_repo": (run.get("repository") or {}).get("full_name") == REPO,
        "run_wrong_event": run.get("event") == "workflow_dispatch",
        "run_not_on_main": run.get("head_branch") == "main",
        "run_not_completed": run.get("status") == "completed",
        "run_title_unexpected": bool(TITLE.fullmatch(run.get("display_title") or "")),
    }
    return [k for k, ok in checks.items() if not ok]


def read_artifact(zip_bytes: bytes) -> tuple[dict, dict]:
    """The verdict and its repair view, read by exact name from a bounded zip, no extraction."""
    if len(zip_bytes) > MAX_ZIP:
        raise ValueError("artifact_too_large")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        infos = z.infolist()
        names = sorted(i.filename for i in infos)
        stems = {m.group(1) for n in names if (m := MEMBER.fullmatch(n))}
        stem = stems.pop() if len(stems) == 1 else ""
        read = [f"{stem}.json", f"{stem}.repair.json"]
        # The grader's optional staff evidence sidecar is allowed by name and never opened.
        if not stem or names not in (read, [f"{stem}.evidence.jsonl", *read]):
            raise ValueError("artifact_members_unexpected")
        if any(i.file_size > MAX_MEMBER for i in infos if i.filename in read):
            raise ValueError("artifact_member_too_large")
        verdict = json.loads(z.read(f"{stem}.json"))
        repair = json.loads(z.read(f"{stem}.repair.json"))
    if verdict.get("verdict_sha256") != stem:
        raise ValueError("artifact_name_not_verdict_hash")
    return verdict, repair


def eligibility(verdict: dict, repair: dict, run: dict) -> list[str]:
    """Empty list means: a BLOCKED verdict whose only blockers are inconclusive coverage,
    with every other gate passed. The verdict stays BLOCKED, this only allows a report."""
    body = cg.unsealed(verdict, "verdict_sha256", "candidate_verdict")
    if body is None:
        return ["verdict_seal_invalid"]
    reasons = []
    title = TITLE.fullmatch(run.get("display_title") or "")
    if not title or body.get("incident_id") != title.group(1):
        reasons.append("verdict_incident_not_run_incident")
    if body.get("base_sha") != run.get("head_sha"):
        reasons.append("verdict_base_is_not_run_head")
    blockers = body.get("blocking_reasons") or []
    if body.get("verdict") == "ACCEPT":
        reasons.append("verdict_accept_handled_by_feedback_loop")
    elif body.get("verdict") != "BLOCKED" or not blockers:
        reasons.append("verdict_not_blocked")
    if any(not r.startswith("inconclusive:") for r in blockers):
        reasons.append("blocked_for_more_than_inconclusive_coverage")
    if (body.get("unit") or {}).get("status") != "passed":
        reasons.append("unit_not_passed")
    if body.get("regression") != {"base": "failed", "candidate": "passed"}:
        reasons.append("regression_not_base_fail_candidate_pass")
    inv = body.get("invariants") or {}
    if inv.get("status") != "passed" or inv.get("failures"):
        reasons.append("invariants_not_passed")
    cases = (body.get("inventory") or {}).get("cases") or {}
    repeats = (body.get("inventory") or {}).get("repeats")
    per_case = body.get("per_case") or {}
    target = body.get("target_case")
    row = per_case.get(target) or {}
    if (cases.get(target) or {}).get("split") != "dev":
        reasons.append("target_not_a_dev_case")
    elif row.get("candidate", {}).get("passes") != repeats or row["candidate"].get("inconclusive"):
        reasons.append("target_not_fixed")
    if set(per_case) != set(cases):
        reasons.append("per_case_not_full_inventory")
    for r in per_case.values():  # strict, inconclusive cases included
        if r["candidate"]["passes"] < r["base"]["passes"]:
            reasons.append("previously_passing_case_regressed")
        if r["candidate"]["withheld"] > r["base"]["withheld"]:
            reasons.append("refusal_regressed")
    cov = body.get("coverage") or {}
    if cov.get("base_complete") is not True or cov.get("cases_graded") != cov.get("cases_planned"):
        reasons.append("base_coverage_incomplete")
    if cov.get("candidate_complete") is not False:
        reasons.append("candidate_coverage_not_the_expected_incomplete")
    if repair != cg.repair_view(verdict):
        reasons.append("repair_view_does_not_match_verdict")
    return sorted(set(reasons))


def candidate_reasons(root: Path, body: dict, candidate_sha: str) -> list[str]:
    """The graded base is a direct parent of the candidate (one commit, or either side of a
    two-parent merge) and the diff from it is the graded patch, touching only the repair tool
    file and its regression test. Git objects only, nothing runs."""
    git = ["git", "-C", str(root)]
    parent = body["base_sha"]
    if not base_is_direct_parent(root, parent, candidate_sha):
        return ["candidate_parent_is_not_graded_base"]
    patch = subprocess.run([*git, "diff", "--binary", "--full-index", parent, candidate_sha],
                           capture_output=True, check=False).stdout  # fmt: skip
    reasons = [] if cg.sha256(patch) == body["patch_sha256"] else ["candidate_patch_differs"]
    reasons += cg.patch_paths(patch.decode("utf-8", "replace"), body["incident_id"])
    names = subprocess.run([*git, "diff", "--name-only", parent, candidate_sha],
                           capture_output=True, text=True, check=False).stdout.split()  # fmt: skip
    allowed = {"agent/tools.py", cg.regression_path(body["incident_id"])}
    reasons += [f"path_not_allowed:{n}" for n in names if n not in allowed]
    return reasons


def pr_reasons(pr: dict, head: str, candidate_sha: str) -> list[str]:
    """A PR counts as ours only if it is this repo's bot draft of the exact candidate on main.
    Anything else on the branch is left alone for a human and never reused."""
    checks = {
        "pr_not_draft": pr.get("draft") is True,
        "pr_base_not_main": (pr.get("base") or {}).get("ref") == "main"
        and ((pr.get("base") or {}).get("repo") or {}).get("full_name") == REPO,
        "pr_head_not_repo_branch": (pr.get("head") or {}).get("ref") == head
        and ((pr.get("head") or {}).get("repo") or {}).get("full_name") == REPO,
        "pr_head_not_candidate": (pr.get("head") or {}).get("sha") == candidate_sha,
        "pr_author_not_bot": (pr.get("user") or {}).get("login") == BOT,
        "pr_not_open": pr.get("state") == "open",
    }
    return [k for k, ok in checks.items() if not ok]


def pr_title(verdict: dict) -> str:
    target = verdict["target_case"]
    subject = {"G16": "Full-stay hotel availability", "G10": "Flight direction"}.get(
        target, f"DEV {target} recommendations"
    )
    grade = grade_summary(verdict)["result"] or "Unverified"
    if verdict["inventory"]["cases"].get(target, {}).get("split") != "dev":
        subject = "Recommendation"
    prefix = "" if grade == "Passed" else f"[{grade}] "
    return f"{prefix}{subject} repair ({verdict['incident_id']})"


def pr_body(
    verdict: dict,
    run: dict,
    candidate_sha: str,
    main_sha: str,
    *,
    changed_paths=(),
    fingerprint=None,
    fresh_execution=False,
    publisher_verdict=None,
) -> str:
    """Reviewer summary from the sealed grade and trusted DEV reference, never patch diagnosis."""
    if cg.unsealed(verdict, "verdict_sha256", "candidate_verdict") is None:
        raise ValueError("PR description verdict seal is invalid")
    view = cg.repair_view(verdict)
    target = verdict["target_case"]
    if verdict["inventory"]["cases"].get(target, {}).get("split") != "dev":
        raise ValueError("PR description target must be a DEV case")
    pair = view["dev_per_case"].get(target)
    accepted = verdict["verdict"] == "ACCEPT"
    summary = grade_summary(verdict)
    grade = summary["result"]
    status = {
        "Passed": "**Accepted.** The quality gate passed. Engineering review is next.",
        "Inconclusive": "**Inconclusive.** The grader could not determine whether every required "
        "answer met the criteria. This draft is for investigation.",
        "Failed": "**Failed.** The proposed repair failed a required check.",
        "Blocked": "**Blocked.** A prerequisite prevented the grader from accepting this repair.",
    }.get(grade, "**Unverified.** The grading evidence does not establish an outcome.")
    workflow_status = {
        "queued": "Queued",
        "in_progress": "In progress",
        "completed": "Completed",
    }.get(run.get("status"), "Status unavailable")
    if run.get("status") == "completed":
        conclusion = run.get("conclusion")
        if conclusion == "success":
            workflow_status = "Workflow completed successfully"
            if grade == "Inconclusive":
                workflow_status += ". The repair grade remains inconclusive"
        else:
            workflow_status += f" ({conclusion or 'conclusion unavailable'})"
    reference = {
        "G16": "Hotel availability must cover every booked night.",
        "G10": "Flight origin and destination must match the requested direction.",
    }
    problem = reference.get(target, f"The DEV {target} reference scenario is the repair target.")
    changed = ", ".join(f"`{p}`" for p in changed_paths)
    change = (
        f"Proposed changes touch {changed}. Review the diff for the implementation."
        if changed
        else "Review the proposed implementation and regression test in the diff."
    )
    mode = verdict.get("mode")
    if mode == "cached_evidence":
        provenance = verdict.get("provenance") or {}
        calls = provenance.get("new_model_calls")
        turns = provenance.get("evidence_turns")
        saved = f"{turns} saved answers" if type(turns) is int else "saved answers"
        validation_mode = f"CI regraded {saved} against reference facts and the frozen baseline."
        if not verdict["per_case"]:
            validation_mode = "CI selected saved-answer regrading. No case results were recorded."
        if type(calls) is int and calls == 0:
            validation_mode += " No new agent answers were generated. Zero new model calls."
        source = provenance.get("source_run_id")
        if source:
            validation_mode += f" Saved answers came from grading run {source}."
    elif verdict.get("usage") or (fresh_execution and verdict["per_case"]):
        validation_mode = (
            "CI generated fresh candidate conversations, graded them against reference "
            "facts, and compared their results with the frozen baseline."
        )
    elif fresh_execution:
        validation_mode = "CI selected fresh generation. No case results were recorded."
    else:
        validation_mode = "Execution mode was not recorded in this artifact."
    coverage = verdict.get("coverage") or {}

    def complete(side):
        return "complete" if coverage.get(f"{side}_complete") is True else "incomplete"

    reduced = any(
        p["candidate"]["passes"] < p["base"]["passes"] for p in verdict["per_case"].values()
    )
    reg = verdict["regression"]
    invariants = verdict["invariants"]
    stays = f" ({invariants['stays']} stays)" if "stays" in invariants else ""
    rows = "\n".join(
        f"| {c} | {r['base']['passes']}/{r['base']['repeats']} | "
        f"{r['base'].get('inconclusive', 0)} | {r['candidate']['passes']}/"
        f"{r['candidate']['repeats']} | {r['candidate'].get('inconclusive', 0)} |"
        for c, r in sorted(view["dev_per_case"].items())
    )
    blockers = []
    if view["protected_set_blocked"]:
        blockers.append("The protected evaluation set requires staff review.")
    public_reason = {
        "frozen_grader_missing": "The frozen grader was missing.",
        "candidate_runner_unavailable": "The candidate runner was unavailable.",
        "regression_not_base_fail_candidate_pass": "The reproduction test did not confirm the fix.",
        "unit_failed": "A unit test failed.",
        "pass_count_drop": "The candidate passed fewer repeats than the baseline.",
        "refusal_regression": "The candidate withheld more answers than the baseline.",
        "target_not_fixed": "The grader could not confirm a fix for every target repeat.",
    }
    for reason in view["reasons"]:
        code, _, case = reason.partition(":")
        if code == "inconclusive" and case in view["dev_per_case"]:
            blockers.append(f"DEV {case} has an incomplete assessment. Inspect its staff evidence.")
        else:
            message = public_reason.get(
                code, "A grading requirement remains unmet. Inspect the staff artifact."
            )
            blockers.append(f"DEV {case}. {message}" if case in view["dev_per_case"] else message)
    # Only fixed, known diagnostic codes from DEV rows become public explanations.
    explanations = {
        "uncovered_date": "a date mention was not fully captured",
        "price_not_in_quote": "an extracted price was not supported by its quote",
        "ambiguous_reference": "an option reference could not be resolved",
    }
    for row in verdict.get("staff_detail", []):
        if row.get("case_id") not in view["dev_per_case"] or row.get("label") != "UNKNOWN":
            continue
        for finding in row.get("findings", []):
            codes = finding.get("detail") if finding.get("rule") == "extraction_invalid" else []
            for code in codes if isinstance(codes, list) else []:
                if isinstance(code, str) and code in explanations:
                    blockers.append(f"DEV {row['case_id']}: {explanations[code]}.")
    remaining = "\n".join(f"- {x}" for x in dict.fromkeys(blockers))
    next_step = {
        "Passed": "Review the implementation and regression test before approving a release.",
        "Inconclusive": "Inspect the ungraded answers in the staff artifact, then rerun the grade.",
        "Failed": "Investigate the failed checks before submitting a revised repair.",
        "Blocked": "Restore the required inputs or configuration and rerun grading before merge.",
    }.get(grade, "Inspect the staff artifact before taking action.")
    markers = f"fingerprint: {fingerprint}\n" if fingerprint else ""
    # This exact pair is the existing publisher's accepted-draft marker. Never give
    # BLOCKED proposals the lower-case candidate marker, even if a fingerprint is supplied.
    publisher_line = (
        "publisher local verdict sha256 (dispatch input, not the CI verdict): "
        f"{publisher_verdict}\n"
        if publisher_verdict
        else ""
    )
    candidate_line = f"candidate: {candidate_sha}" if accepted else f"Candidate: {candidate_sha}"
    before = f"{pair['base']['passes']}/{pair['base']['repeats']}" if pair else "ungraded"
    after = f"{pair['candidate']['passes']}/{pair['candidate']['repeats']}" if pair else "ungraded"
    cases = f"{coverage.get('cases_graded', 'unknown')}/{coverage.get('cases_planned', 'unknown')}"
    reductions = "present" if reduced else "none observed"
    if not verdict["per_case"]:
        reductions = "unavailable"
    coverage_text = (
        f"{cases} cases represented, baseline {complete('base')}, candidate {complete('candidate')}"
    )
    if summary.get("suite") == "demo_acceptance_v1":
        coverage_text = (
            "Demo acceptance suite: 12 single-turn scenarios, three repeats each "
            "(36 planned answers). "
            "The separate multi-turn flight and hotel pricing case is outside this gate. "
            + coverage_text
        )
    if "inconclusive" in summary:
        coverage_text += f". Inconclusive candidate repeats: {summary['inconclusive']}"

    return f"""{status}

| Grading snapshot | Observation |
| --- | --- |
| **GitHub Actions at report time** | {workflow_status}. [Current run status]({run["html_url"]}). |
| **Quality gate** | {grade or "Unverified"} |
| **Target DEV {target}** | {before} -> {after} passes |

### Problem and proposed change
{problem}
{change}

### What CI checked
{validation_mode}

| Check | Recorded result |
| --- | --- |
| Unit tests on the proposed code | {verdict["unit"]["status"]} |
| Bug reproduction | Original code {reg["base"]}, proposed code {reg["candidate"]} |
| First and last available hotel nights | {invariants["status"]}{stays} |
| Evaluation coverage | {coverage_text} |
| Cases with fewer passing repeats | {reductions} |

### Reviewer action
{remaining}
{next_step}

<details>
<summary>DEV results</summary>

| DEV case | Baseline passes | Baseline inconclusive | Candidate passes | Candidate inconclusive |
| --- | --- | --- | --- | --- |
{rows}

</details>

<details>
<summary>Grading provenance</summary>

```text
Incident: {verdict["incident_id"]}
grader run: {run["html_url"]}
base (main at grade time): {verdict["base_sha"]}
Main when described: {main_sha}
{candidate_line}
{markers}Patch sha256: {verdict["patch_sha256"]}
Recorded gate code: {verdict["verdict"]}
CI verdict sha256: {verdict["verdict_sha256"]}
{publisher_line}
```

Held-out details remain in the staff artifact on the grading run.
</details>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--auto", action="store_true")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9]{1,20}", args.run_id):
        return _out({"status": "refused", "reasons": ["run_id_invalid"]})
    run_id = int(args.run_id)
    run = gh_api(f"repos/{REPO}/actions/runs/{run_id}")
    if bad := run_reasons(run, run_id):
        return _out({"status": "refused", "reasons": bad})
    incident, nonce = TITLE.fullmatch(run["display_title"]).groups()
    name = f"staff-verdict-{incident}-{nonce}"
    arts = [a for a in gh_api(f"repos/{REPO}/actions/runs/{run_id}/artifacts?per_page=100")
            ["artifacts"] if a.get("name") == name]  # fmt: skip
    if len(arts) != 1 or arts[0].get("expired"):
        return _out({"status": "refused", "reasons": ["artifact_missing_or_ambiguous"]})
    size = arts[0].get("size_in_bytes")
    if "size_in_bytes" in arts[0] and not (
        type(size) is int and 0 < size <= MAX_ZIP  # bool is not a size
    ):
        return _out({"status": "refused", "reasons": ["artifact_size_out_of_bounds"]})
    zip_bytes = gh_api(f"repos/{REPO}/actions/artifacts/{int(arts[0]['id'])}/zip", raw=True)
    digest = arts[0].get("digest")
    if digest and digest != "sha256:" + hashlib.sha256(zip_bytes).hexdigest():
        return _out({"status": "refused", "reasons": ["artifact_digest_mismatch"]})
    try:
        verdict, repair = read_artifact(zip_bytes)
    except (ValueError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        return _out({"status": "refused", "reasons": [str(exc)[:60]]})
    if bad := eligibility(verdict, repair, run):
        if args.auto and not BINDING & set(bad):
            return _out({"status": "skipped_not_eligible", "reasons": bad})
        return _out({"status": "refused", "reasons": bad})
    head = f"repair/{incident}"
    candidate_sha = gh_api(f"repos/{REPO}/git/ref/heads/{head}")["object"]["sha"]
    main_sha = gh_api(f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
    with tempfile.TemporaryDirectory() as tmp:  # objects only, never a candidate worktree
        root = Path(tmp)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        fetched = _fetch(root, head)
        if fetched != candidate_sha:
            return _out({"status": "refused", "reasons": ["candidate_ref_moved"]})
        if bad := candidate_reasons(root, verdict, candidate_sha):
            return _out({"status": "refused", "reasons": bad})
        changed_paths = subprocess.run(
            ["git", "-C", str(root), "diff", "--name-only", verdict["base_sha"], candidate_sha],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    owner = REPO.split("/")[0]
    existing = gh_api(f"repos/{REPO}/pulls?state=open&head={owner}:{head}&per_page=100")
    if len(existing) > 1:
        return _out({"status": "needs_human", "reasons": ["several_open_prs_on_branch"]})
    if existing:
        bad = pr_reasons(existing[0], head, candidate_sha)
        result = {"pr_url": existing[0].get("html_url")}
        if bad:
            return _out({"status": "needs_human", "reasons": bad, **result})
        return _out({"status": "deduplicated", **result})
    body = pr_body(verdict, run, candidate_sha, main_sha, changed_paths=changed_paths)
    title = pr_title(verdict)
    if args.dry_run:
        return _out({"status": "eligible_dry_run", "title": title, "body": body})
    url = subprocess.run(
        ["gh", "pr", "create", "--repo", REPO, "--draft", "--base", "main", "--head", head,
         "--title", title, "--body", body],
        capture_output=True, text=True, check=True, timeout=60).stdout.strip()  # fmt: skip
    number = re.fullmatch(rf"https://github\.com/{re.escape(REPO)}/pull/([0-9]+)", url)
    if not number:
        return _out({"status": "needs_human", "reasons": ["pr_create_url_unexpected"]})
    created = gh_api(f"repos/{REPO}/pulls/{number.group(1)}")  # read back, never trust create
    if bad := pr_reasons(created, head, candidate_sha):
        return _out({"status": "needs_human", "reasons": bad, "pr_url": url})
    return _out({"status": "draft_opened", "pr_url": created["html_url"],
                 "candidate_sha": candidate_sha})  # fmt: skip


def _fetch(root: Path, head: str) -> str:
    """Fetch the candidate and its parent as objects. The token stays in the child env."""
    token = os.environ["GH_TOKEN"]
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": "1",
           "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
           "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {auth}"}  # fmt: skip
    subprocess.run(["git", "-C", str(root), "fetch", "-q", "--no-tags", "--depth=2",
                    f"https://github.com/{REPO}.git", f"+refs/heads/{head}:refs/candidate"],
                   env=env, capture_output=True, check=True, timeout=120)  # fmt: skip
    return subprocess.run(["git", "-C", str(root), "rev-parse", "refs/candidate"],
                          capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip


def _out(result: dict) -> int:
    print(json.dumps(result, indent=2))
    ok = ("draft_opened", "deduplicated", "eligible_dry_run", "skipped_not_eligible")
    return 0 if result["status"] in ok else 1


if __name__ == "__main__":
    sys.exit(main())

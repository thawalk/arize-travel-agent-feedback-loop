"""Report a historical BLOCKED repair proposal as a draft PR, clearly marked NOT ACCEPTED.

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


def pr_body(verdict: dict, run: dict, candidate_sha: str, main_sha: str) -> str:
    view = cg.repair_view(verdict)
    target = verdict["target_case"]
    reg = verdict["regression"]
    fixed = (
        f"{verdict['per_case'][target]['candidate']['passes']}/{verdict['inventory']['repeats']}"
    )
    dev = "\n".join(
        f"- {c}: base {r['base']['passes']}/{r['base']['repeats']} -> candidate "
        f"{r['candidate']['passes']}/{r['candidate']['repeats']}"
        for c, r in sorted(view["dev_per_case"].items())
    )
    remaining = "\n".join(f"- {r}" for r in view["reasons"]) or "- none in the DEV split"
    return f"""**NOT ACCEPTED - evaluation coverage incomplete**

The trusted grader verdict for this candidate is BLOCKED and stays BLOCKED.
This draft exists so a human can review the proposal.
Do not merge it until the blocker is resolved by a new trusted grade.
CI is not green for this candidate and this is not the automatic accept flow.

- Incident: {verdict["incident_id"]}
- Source grader run: {run["html_url"]}
- Graded base (main at grade time): {verdict["base_sha"]}
- Main when this report ran: {main_sha}
- Candidate: {candidate_sha}
- Patch sha256: {verdict["patch_sha256"]}
- Verdict sha256: {verdict["verdict_sha256"]} (grade version {verdict["grade_version"]})

Gates from the sealed verdict:
- Unit tests: {verdict["unit"]["status"]}
- Regression test: base {reg["base"]}, candidate {reg["candidate"]}
- Invariants: {verdict["invariants"]["status"]}
- DEV target {target}: candidate {fixed} passes
- No case lost passes against base
- Base coverage complete, candidate coverage incomplete

DEV cases:
{dev}

Remaining blockers:
- Protected evaluation coverage incomplete: {"yes" if view["protected_set_blocked"] else "no"}
{remaining}

The commit statuses on the candidate are left as the grader posted them.
Held-out details are staff artifacts on the source run.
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
    body = pr_body(verdict, run, candidate_sha, main_sha)
    title = f"[BLOCKED] Repair {incident} proposal, not accepted"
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

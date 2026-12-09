"""Trusted publisher protocol (plan D10, amended by the audit: CI is dispatched from main).

The publisher acts on a sealed ACCEPT, or a coverage-only retry from the opt-in fresh CI
coordinator. It requires a verdict that matches the exact candidate
commit, the current trusted harness and the pinned main SHA, so a stale verdict never
publishes. It then resolves GitHub state before writing anything:

| GitHub state                                         | Action                                 |
|------------------------------------------------------|----------------------------------------|
| An open PR on the branch or with the fingerprint     |                                        |
|   that is not this repo's bot draft into main        | needs_human, nothing written           |
|   ours, at the candidate SHA, with green CI markers  | Deduplicated: link it, publish nothing |
| Branch `repair/<id>` at the candidate SHA            | Resume: dispatch the workflow again    |
| Branch at a proven ancestor of the candidate         | Normal push (fast-forward), dispatch   |
| Branch at any other SHA                              | needs_human, nothing written           |
| Neither                                              | Push the branch, then dispatch         |

The candidate is one commit on pinned main, or a normal two-parent merge of pinned main into
the existing repair branch, so a refreshed candidate never needs a force push. Either way its
whole tree must equal pinned main plus the verdict's patch.

The workflow is always dispatched on `ref=main`, so the YAML that runs is protected
main's. Candidate identity travels only as validated inputs. The workflow, not this
module, posts the commit statuses and opens the draft PR as `github-actions[bot]`, so
Tharun can review it. Nothing here approves, readies, merges or deploys.

Dispatch acknowledgement: current REST docs describe a 200 body with `workflow_run_id`,
and a 204 with no body has also been documented historically. A returned run ID is
re-read and its identity checked. A 204 is correlated by a unique `run-name` nonce among
dispatch runs on main created since the request, with a bounded poll. A returned run ID
that reads back 404 (created but not yet visible) uses the same read-only nonce
correlation and must match that ID. The dispatch is never sent twice.

After an acknowledgement the result is one of three kinds:
- `dispatched`: exactly one run with the full identity (workflow, pinned main, event,
  run-name with this nonce, and the ACKed ID when there was one).
- `pending_correlation`: acknowledged, but the run is not yet visible or its run-name is
  not rendered yet (a title that is not any feedback-loop run-name). It carries the ACKed
  run ID or None. The caller observes that exact ID, or the nonce, read-only and bounded.
  It is never an acceptance and never a reason to push or dispatch again.
- `needs_human`: an impossible identity (wrong workflow, main or event, another run-name,
  an ID that differs from the ACK, or two runs with this name).
A rejected dispatch (no acknowledgement) is `failed`.

RestGitHub takes the credential as an explicit argument. GhLoginGitHub uses the operator's
existing `gh` and `git` login instead, by running those tools, and never reads, extracts or
holds a token value. This module never reads the Keychain, the environment or any file for
a token.
"""

import base64
import datetime as dt
import json
import os
import re
import secrets
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from feedback_loop import candidate_grade as cg

WORKFLOW_FILE = "feedback-loop.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW_FILE}"
API_VERSION = "2026-03-10"
CA_FILE = "/opt/homebrew/etc/openssl@3/cert.pem"
DISPATCH_INPUTS = ("incident_id", "candidate_sha", "base_sha", "patch_sha256", "verdict_sha256",
                   "fingerprint", "nonce", "target_case")  # fmt: skip
_NONCE = re.compile(r"[0-9a-f]{16}")
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_RUN_NAME = re.compile(r"feedback-loop I-[0-9]{4} [0-9a-f]{16}")
PENDING = "pending_correlation"
BOT = "github-actions[bot]"
# The generated candidate is authored and committed by the app (the notify.SENDER address),
# never by whoever runs the host, which may have no git identity at all.
SERVICE_IDENTITY = {
    "GIT_AUTHOR_NAME": "Feedback loop",
    "GIT_AUTHOR_EMAIL": "feedback-loop@example.test",
    "GIT_COMMITTER_NAME": "Feedback loop",
    "GIT_COMMITTER_EMAIL": "feedback-loop@example.test",
}


def run_name(incident_id: str, nonce: str) -> str:
    """Must equal the workflow's `run-name` expression for the same inputs."""
    return f"feedback-loop {incident_id} {nonce}"


def branch_for(incident_id: str) -> str:
    cg.regression_path(incident_id)  # validates the incident ID shape
    return f"repair/{incident_id}"


def base_is_direct_parent(root: Path, base_sha: str, candidate_sha: str) -> bool:
    """Base is a parent of a one-parent commit, or either parent of a two-parent merge.
    Root commits, octopus merges and older ancestors never count."""
    line = subprocess.run(["git", "-C", str(root), "rev-list", "--parents", "-n", "1",
                           candidate_sha, "--"],
                          capture_output=True, text=True, check=False)  # fmt: skip
    parents = line.stdout.split()[1:] if line.returncode == 0 else []
    return len(parents) in (1, 2) and base_sha in parents


def candidate_matches(root: Path, base_sha: str, candidate_sha: str, patch: bytes) -> list[str]:
    """Base must be a direct parent of the candidate, whose ENTIRE tree equals base + patch."""
    if not base_is_direct_parent(root, base_sha, candidate_sha):
        return ["candidate_parent_is_not_base"]
    with tempfile.TemporaryDirectory() as tmp:
        expected, actual = Path(tmp, "expected"), Path(tmp, "actual")
        expected.mkdir()
        actual.mkdir()
        reasons = cg.apply_patch(root, base_sha, patch, expected)
        reasons += cg.apply_patch(root, candidate_sha, b"", actual)
        if reasons:
            return reasons

        def files(r):
            return {str(p.relative_to(r)): (p.read_bytes(), p.stat().st_mode & 0o777,
                                            p.is_symlink())
                    for p in r.rglob("*") if p.is_file() or p.is_symlink()}  # fmt: skip

        return [] if files(expected) == files(actual) else ["candidate_tree_differs_from_patch"]


def candidate_commit(root: Path, main_sha: str, patch: bytes, incident_id: str) -> str:
    """The one-parent candidate for a fresh cause: pinned main plus the graded patch, built
    from git objects only (a private index, no working tree or ref is touched), then checked
    by candidate_matches like any other candidate."""
    git = ["git", "-C", str(root)]
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp, "index"))}
        for cmd, data in ((["read-tree", main_sha], None), (["apply", "--cached", "-"], patch)):
            subprocess.run([*git, *cmd], env=env, input=data, capture_output=True, check=True)
        tree = subprocess.run(
            [*git, "write-tree"], env=env, capture_output=True, text=True, check=True
        ).stdout.strip()
    sha = subprocess.run(
        [*git, "commit-tree", tree, "-p", main_sha, "-m", f"Repair {incident_id}"],
        env={**os.environ, **SERVICE_IDENTITY},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    reasons = candidate_matches(root, main_sha, sha, patch)
    if reasons:
        raise RuntimeError(f"candidate commit does not match: {reasons}")
    return sha


def preconditions(
    verdict: dict,
    *,
    candidate_sha: str,
    main_sha: str,
    patch: bytes,
    fingerprint: str,
    root: Path = cg.ROOT,
    fresh_ci_retry: bool = False,
) -> list[str]:
    body = cg.unsealed(verdict, "verdict_sha256", "candidate_verdict")
    if body is None:
        return ["verdict_seal_invalid"]
    reasons = []
    blockers = body.get("blocking_reasons") or []
    retry = (
        fresh_ci_retry
        and body.get("eligible_for_fresh_ci") is True
        and body.get("verdict") == "BLOCKED"
        and "mode" not in body
        and bool(blockers)
        and all(reason.startswith("inconclusive:") for reason in blockers)
        and (body.get("unit") or {}).get("status") == "passed"
        and body.get("regression") == {"base": "failed", "candidate": "passed"}
        and not (body.get("invariants") or {}).get("failures")
    )
    if not retry and (body.get("verdict") != "ACCEPT" or body.get("blocking_reasons") != []):
        reasons.append("verdict_not_accept")
    if body.get("grade_version") != cg.GRADE_VERSION:
        reasons.append("verdict_grade_version_stale")
    target = body.get("target_case")
    if cg.inventory(root).get(target, {}).get("split") != "dev":
        reasons.append("verdict_target_not_a_dev_case")
    elif body.get("per_case", {}).get(target, {}).get("candidate", {}).get("passes") != cg.REPEATS:
        reasons.append("verdict_target_not_fixed")
    if body.get("invariants") != {
        **(body.get("invariants") or {}),
        "status": "passed",
        "policy_sha256": cg.boundary_policy()["policy_sha256"],
    }:
        reasons.append("verdict_invariants_not_passed")  # fmt: skip
    coverage = body.get("coverage") or {}
    if (
        coverage.get("rule") != cg.COVERAGE_RULE
        or coverage.get("base_complete") is not True
        or coverage.get("candidate_complete") is not (not retry)
    ):
        reasons.append("verdict_coverage_incomplete")  # fmt: skip
    if body["base_sha"] != main_sha:
        reasons.append("verdict_base_is_not_pinned_main")
    if body["harness_sha256"] != cg.harness_sha256(root):
        reasons.append("verdict_harness_stale")
    if body["patch_sha256"] != cg.sha256(patch):
        reasons.append("verdict_patch_mismatch")
    if not _SHA1.fullmatch(candidate_sha) or not _SHA1.fullmatch(main_sha):
        reasons.append("sha_invalid")
    if not _FINGERPRINT.fullmatch(fingerprint):
        reasons.append("fingerprint_invalid")
    if not reasons:
        reasons += candidate_matches(root, main_sha, candidate_sha, patch)
    return reasons


def _own_draft(pr: dict, branch: str) -> bool:
    """This repository's open bot draft from `branch` into main, at whatever head SHA."""
    base, head = pr.get("base") or {}, pr.get("head") or {}
    repo = (base.get("repo") or {}).get("full_name")
    return (pr.get("state") == "open" and pr.get("draft") is True
            and (pr.get("user") or {}).get("login") == BOT
            and base.get("ref") == "main" and head.get("ref") == branch
            and repo is not None and (head.get("repo") or {}).get("full_name") == repo)  # fmt: skip


def _is_ancestor(root: Path, old_sha: str, new_sha: str) -> bool:
    """Proven only by local objects: a missing or malformed old SHA is not an ancestor."""
    return bool(_SHA1.fullmatch(old_sha)) and subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", old_sha, new_sha],
        capture_output=True, check=False,
    ).returncode == 0  # fmt: skip


class RunNotVisible(RuntimeError):
    """The run lookup returned 404. Any other HTTP failure stays a plain RuntimeError."""


def _run_identity(run: dict, main_sha: str, name: str) -> list[str]:
    reasons = []
    if (run.get("path") or "").split("@")[0] != WORKFLOW_PATH:
        reasons.append("run_wrong_workflow")
    if run.get("head_sha") != main_sha or run.get("head_branch") != "main":
        reasons.append("run_not_on_pinned_main")
    if run.get("event") != "workflow_dispatch":
        reasons.append("run_wrong_event")
    if run.get("display_title") != name:
        reasons.append("run_name_mismatch")
    return reasons


def _pending(reason: str, run_id: int | None) -> dict:
    return {"status": PENDING, "reasons": [reason], "run_id": run_id}


def title_not_rendered(run: dict) -> bool:
    """The run-name is rendered after the run is created. Until then the title is not any
    feedback-loop run-name. A different run-name is a wrong run, never pending."""
    return not _RUN_NAME.fullmatch(run.get("display_title") or "")


def dispatch_and_correlate(gh, inputs: dict, main_sha: str, *, attempts=6, wait_s=10.0,
                           sleep=time.sleep, now=None) -> dict:  # fmt: skip
    name = run_name(inputs["incident_id"], inputs["nonce"])
    since = (now or dt.datetime.now(dt.UTC)) - dt.timedelta(seconds=60)
    code, body = gh.dispatch(WORKFLOW_FILE, "main", inputs)
    acked = (body or {}).get("workflow_run_id") if code == 200 else None
    if isinstance(acked, int):
        try:
            run = gh.get_run(acked)
        except RunNotVisible:  # only 404 falls through, a 403 or 5xx still raises
            pass
        else:
            bad = _run_identity(run, main_sha, name)
            if bad == ["run_name_mismatch"] and title_not_rendered(run):
                return _pending("run_title_not_rendered", acked)
            if bad:
                return {"status": "needs_human", "reasons": bad, "run_id": run.get("id")}
            return {"status": "dispatched", "run_id": run["id"], "run_url": run.get("html_url"),
                    "ack": 200}  # fmt: skip
    elif code != 204:
        return {"status": "failed", "reasons": [f"dispatch_rejected:{code}"]}
    for attempt in range(attempts):
        runs = [r for r in gh.list_runs(WORKFLOW_FILE, since) if r.get("display_title") == name]
        if len(runs) > 1:
            return {"status": "needs_human", "reasons": ["run_correlation_ambiguous"]}
        if runs:
            bad = _run_identity(runs[0], main_sha, name)
            if acked is not None and runs[0].get("id") != acked:
                bad.append("run_id_differs_from_ack")
            if bad:
                return {"status": "needs_human", "reasons": bad, "run_id": runs[0].get("id")}
            return {"status": "dispatched", "run_id": runs[0]["id"],
                    "run_url": runs[0].get("html_url"),
                    "ack": 204 if acked is None else "200_correlated"}  # fmt: skip
        if attempt + 1 < attempts:
            sleep(wait_s)
    return _pending("run_not_found_after_dispatch", acked)  # acknowledged, so never "failed"


def publish(verdict: dict, gh, *, candidate_sha: str, main_sha: str, patch: bytes,
            fingerprint: str, root: Path = cg.ROOT, nonce: str | None = None,
            fresh_ci_retry: bool = False, **correlate) -> dict:  # fmt: skip
    """Push (if needed) and dispatch. Returns a result for the caller's publish job."""
    reasons = preconditions(verdict, candidate_sha=candidate_sha, main_sha=main_sha,
                            patch=patch, fingerprint=fingerprint, root=root,
                            fresh_ci_retry=fresh_ci_retry)  # fmt: skip
    if reasons:
        return {"status": "blocked", "reasons": reasons}
    incident = verdict["incident_id"]
    branch = branch_for(incident)
    for pr in gh.open_prs():  # the report-only BLOCKED body has no fingerprint marker
        if ((pr.get("head") or {}).get("ref") != branch
                and f"fingerprint: {fingerprint}" not in (pr.get("body") or "")):  # fmt: skip
            continue
        if not _own_draft(pr, branch):
            return {"status": "needs_human", "reasons": ["pr_not_bot_draft_of_branch"],
                    "pr_url": pr.get("html_url")}  # fmt: skip
        # A pushed branch moves a BLOCKED draft's head too, so head equality alone does not
        # prove CI passed. Only the complete lines the green workflow writes do.
        lines = set((pr.get("body") or "").splitlines())
        if pr["head"].get("sha") == candidate_sha and {
            f"fingerprint: {fingerprint}", f"candidate: {candidate_sha}"} <= lines:  # fmt: skip
            return {"status": "deduplicated", "pr_url": pr.get("html_url")}
    at = gh.branch_sha(branch)
    if at is not None and at != candidate_sha and not _is_ancestor(root, at, candidate_sha):
        return {"status": "needs_human", "reasons": ["branch_at_unexpected_sha"]}
    if at != candidate_sha:  # new branch or fast-forward, never a force push
        gh.push_branch(branch, candidate_sha)
        if gh.branch_sha(branch) != candidate_sha:
            return {"status": "needs_human", "reasons": ["branch_after_push_unexpected"]}
    nonce = nonce or secrets.token_hex(8)
    if not _NONCE.fullmatch(nonce):
        return {"status": "blocked", "reasons": ["nonce_invalid"]}
    inputs = {
        "incident_id": incident,
        "candidate_sha": candidate_sha,
        "base_sha": main_sha,
        "patch_sha256": verdict["patch_sha256"],
        "verdict_sha256": verdict["verdict_sha256"],
        "fingerprint": fingerprint,
        "nonce": nonce,
        "target_case": verdict["target_case"],  # bound to the sealed verdict, never defaulted
    }
    result = dispatch_and_correlate(gh, inputs, main_sha, **correlate)
    return {**result, "branch": branch, "candidate_sha": candidate_sha, "inputs": inputs}


class RestGitHub:
    """Real adapter, NOT exercised: no publisher credential is provisioned. TLS and hostname
    verification stay on with the fixed CA bundle. The token is held in memory only."""

    def __init__(self, owner: str, repo: str, token: str, *, root: Path = cg.ROOT,
                 cafile: str = CA_FILE):  # fmt: skip
        for v in (owner, repo):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", v):
                raise ValueError("owner and repo must be plain GitHub names")
        if not token:
            raise ValueError("publisher token is required")
        self.base = f"https://api.github.com/repos/{owner}/{repo}"
        self.remote = f"https://github.com/{owner}/{repo}.git"
        self._token, self.root = token, root
        self._tls = ssl.create_default_context(cafile=cafile)

    def _call(self, method: str, path: str, body: dict | None = None):
        req = urllib.request.Request(
            self.base + path,
            method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self._token}",
                "X-GitHub-Api-Version": API_VERSION,
                "User-Agent": "feedback-loop-publisher",
            },
        )
        try:
            with urllib.request.urlopen(req, context=self._tls, timeout=30) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:  # status only, never headers or token
            return exc.code, None

    def branch_sha(self, branch: str) -> str | None:
        code, body = self._call("GET", f"/git/ref/heads/{branch}")
        if code == 404:
            return None
        if code != 200:
            raise RuntimeError(f"branch lookup HTTP {code}")
        return body["object"]["sha"]

    def open_prs(self) -> list[dict]:
        out = []
        for page in range(1, 11):  # ponytail: 1000 open PRs cap, search API if ever exceeded
            code, body = self._call("GET", f"/pulls?state=open&per_page=100&page={page}")
            if code != 200:
                raise RuntimeError(f"PR list HTTP {code}")
            out += body
            if len(body) < 100:
                return out
        raise RuntimeError("too many open PRs to resolve fingerprint safely")

    def push_branch(self, branch: str, sha: str) -> None:
        auth = base64.b64encode(f"x-access-token:{self._token}".encode()).decode()
        env = {  # header in process env, never argv, files or git config
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tempfile.gettempdir(),
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {auth}",
            "GIT_CONFIG_KEY_1": "http.sslCAInfo",
            "GIT_CONFIG_VALUE_1": CA_FILE,
        }
        done = subprocess.run(
            ["git", "-C", str(self.root), "push", "--no-verify", self.remote,
             f"{sha}:refs/heads/{branch}"],
            env=env, capture_output=True, check=False,
        )  # fmt: skip
        if done.returncode != 0:
            raise RuntimeError(f"push failed with exit {done.returncode}")

    def dispatch(self, workflow: str, ref: str, inputs: dict):
        return self._call("POST", f"/actions/workflows/{workflow}/dispatches",
                          {"ref": ref, "inputs": inputs})  # fmt: skip

    def get_run(self, run_id: int) -> dict:
        code, body = self._call("GET", f"/actions/runs/{int(run_id)}")
        if code == 404:
            raise RunNotVisible("run lookup HTTP 404")
        if code != 200:
            raise RuntimeError(f"run lookup HTTP {code}")
        return body

    def list_runs(self, workflow: str, since: dt.datetime) -> list[dict]:
        created = since.strftime("%Y-%m-%dT%H:%M:%SZ")
        code, body = self._call(
            "GET",
            f"/actions/workflows/{workflow}/runs?event=workflow_dispatch&branch=main"
            f"&created=%3E%3D{created}&per_page=100",
        )
        if code != 200:
            raise RuntimeError(f"run list HTTP {code}")
        return body["workflow_runs"]

    def preflight(self) -> dict:
        """Read-only account gates. Records the HTTP status, mutates nothing."""
        checks = {
            "workflow_permissions": "/actions/permissions/workflow",
            "main_protection": "/branches/main/protection",
            "main_rules": "/rules/branches/main",
            "workflow_on_main": f"/actions/workflows/{WORKFLOW_FILE}",
        }
        out = {}
        for name, path in checks.items():
            code, body = self._call("GET", path)
            out[name] = {"http": code}
            if name == "workflow_permissions" and code == 200:
                out[name]["can_approve_pull_request_reviews"] = body.get(
                    "can_approve_pull_request_reviews"
                )
        return out


class GhLoginGitHub(RestGitHub):
    """The same protocol over the operator's existing `gh api` and `git push` login. No token
    value is read or held here. Pushes are allowlisted to the one incident's repair branch on
    this exact origin, as a normal push (fast-forward or new branch, never forced)."""

    def __init__(self, owner: str, repo: str, incident_id: str | None, *, root: Path = cg.ROOT):
        for v in (owner, repo):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", v):
                raise ValueError("owner and repo must be plain GitHub names")
        self.path, self.root = f"repos/{owner}/{repo}", root
        self.remote = f"https://github.com/{owner}/{repo}.git"
        self.allowed = branch_for(incident_id) if incident_id else None  # None: no push

    def _call(self, method: str, path: str, body: dict | None = None):
        cmd = [
            "gh",
            "api",
            "-i",
            "--method",
            method,
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            f"X-GitHub-Api-Version: {API_VERSION}",
            self.path + path,
        ]
        if body is not None:
            cmd += ["--input", "-"]
        done = subprocess.run(
            cmd,
            input=None if body is None else json.dumps(body),
            capture_output=True,
            text=True,
            timeout=60,
        )
        head, _, raw = done.stdout.replace("\r\n", "\n").partition("\n\n")
        status = re.match(r"HTTP/\S+ (\d{3})", head)
        if not status:
            raise RuntimeError(f"gh api {method} gave no HTTP status (exit {done.returncode})")
        code = int(status.group(1))
        return code, json.loads(raw) if raw.strip() and code < 400 else None

    def push_branch(self, branch: str, sha: str) -> None:
        origin = subprocess.run(
            ["git", "-C", str(self.root), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if branch != self.allowed or origin != self.remote or not _SHA1.fullmatch(sha):
            raise RuntimeError("push target not allowlisted")
        done = subprocess.run(
            [
                "git",
                "-C",
                str(self.root),
                "push",
                "--no-verify",
                "origin",
                f"{sha}:refs/heads/{branch}",
            ],
            capture_output=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(f"push failed with exit {done.returncode}")

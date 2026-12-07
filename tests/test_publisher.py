"""Publisher protocol and workflow shape tests against a fake GitHub. No network, no token.

The throwaway git repository lives in tmp_path and only copies the trusted harness files,
so the verdict's harness hash can be checked. The workflow checks are static protocol
assertions, not evidence that GitHub Actions ran or would pass.
"""

import io
import json
import os
import re
import shutil
import subprocess

import grade_candidate
import publish_candidate
import pytest

from feedback_loop import candidate_grade as cg
from feedback_loop import publisher

FP = "f" * 64
NONCE = "0123456789abcdef"
REG = "tests/regression/test_I_0001.py"
PATCH = f"""diff --git a/{REG} b/{REG}
new file mode 100644
--- /dev/null
+++ b/{REG}
@@ -0,0 +1 @@
+def test_control(): pass
""".encode()
WORKFLOW = cg.ROOT / ".github" / "workflows" / publisher.WORKFLOW_FILE


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=CONTROL", "-c", "user.email=c@example.test",
         *args], capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for rel in (*cg.HARNESS_FILES, "agent/prompt.py"):
        if rel in cg.harness_missing(cg.ROOT):  # slot 3 lacks repair's files: hashed as None
            continue
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cg.ROOT / rel, root / rel)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")
    base = git(root, "rev-parse", "HEAD")
    subprocess.run(["git", "-C", str(root), "apply", "-"], input=PATCH, check=True)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "candidate")
    return root, base, git(root, "rev-parse", "HEAD")


def verdict(root, base, target="G16", target_passes=3, **over):
    body = {
        "kind": "candidate_verdict", "grade_version": cg.GRADE_VERSION, "verdict": "ACCEPT",
        "blocking_reasons": [], "incident_id": "I-0001", "base_sha": base,
        "patch_sha256": cg.sha256(PATCH), "harness_sha256": cg.harness_sha256(root),
        "target_case": target,
        "invariants": {"status": "passed", "policy_sha256": cg.boundary_policy()["policy_sha256"]},
        "coverage": {"rule": cg.COVERAGE_RULE, "base_complete": True, "candidate_complete": True},
        "per_case": {target: {"candidate": {"passes": target_passes, "repeats": 3}}}, **over,
    }  # fmt: skip
    return cg.seal(body, "verdict_sha256")


class FakeGitHub:
    def __init__(self, main_sha, *, branch=None, prs=(), ack=(204, None), runs=()):
        self.main_sha, self.branch, self.prs, self.ack = main_sha, branch, list(prs), ack
        self.runs, self.calls = list(runs), []

    def open_prs(self):
        return self.prs

    def branch_sha(self, name):
        assert name == "repair/I-0001"
        return self.branch

    def push_branch(self, name, sha):
        self.calls.append(("push", name, sha))
        self.branch = sha

    def dispatch(self, workflow, ref, inputs):
        self.calls.append(("dispatch", workflow, ref, inputs))
        return self.ack

    def get_run(self, run_id):
        return next(r for r in self.runs if r["id"] == run_id)

    def list_runs(self, workflow, since):
        return self.runs

    def run(self, run_id, title, **over):
        return {"id": run_id, "path": publisher.WORKFLOW_PATH, "head_sha": self.main_sha,
                "head_branch": "main", "event": "workflow_dispatch", "display_title": title,
                "html_url": f"https://example.test/runs/{run_id}", **over}  # fmt: skip


def publish(gh, root, base, cand, v=None, **kw):
    return publisher.publish(v or verdict(root, base), gh, candidate_sha=cand, main_sha=base,
                             patch=PATCH, fingerprint=FP, root=root, nonce=NONCE,
                             sleep=lambda s: None, **kw)  # fmt: skip


def test_fresh_publish_pushes_then_correlates_a_204_dispatch_by_run_name(repo):
    root, base, cand = repo
    gh = FakeGitHub(base)
    name = publisher.run_name("I-0001", NONCE)
    gh.runs = [gh.run(7, "feedback-loop I-0001 aaaaaaaaaaaaaaaa"), gh.run(8, name)]
    result = publish(gh, root, base, cand)
    assert result["status"] == "dispatched" and result["run_id"] == 8 and result["ack"] == 204
    push, dispatch = gh.calls
    assert push == ("push", "repair/I-0001", cand)
    assert dispatch[1:3] == (publisher.WORKFLOW_FILE, "main")
    assert dispatch[3]["candidate_sha"] == cand and dispatch[3]["base_sha"] == base


class LaggingRunGitHub(FakeGitHub):
    """The run exists but reads back as `status` until it appears in the list."""

    def __init__(self, *args, status=404, **kw):
        super().__init__(*args, **kw)
        self.status = status

    def get_run(self, run_id):
        if self.status == 404:
            raise publisher.RunNotVisible("run lookup HTTP 404")
        raise RuntimeError(f"run lookup HTTP {self.status}")


def test_200_ack_whose_run_reads_404_correlates_by_nonce_without_redispatch(repo):
    root, base, cand = repo
    gh = LaggingRunGitHub(base, ack=(200, {"workflow_run_id": 9}))
    gh.runs = [gh.run(9, publisher.run_name("I-0001", NONCE))]
    result = publish(gh, root, base, cand)
    assert result["status"] == "dispatched" and result["run_id"] == 9
    assert result["ack"] == "200_correlated"
    assert [c[0] for c in gh.calls].count("dispatch") == 1


def test_200_ack_run_lookup_403_is_not_bypassed(repo):
    root, base, cand = repo
    gh = LaggingRunGitHub(base, ack=(200, {"workflow_run_id": 9}), status=403)
    gh.runs = [gh.run(9, publisher.run_name("I-0001", NONCE))]
    with pytest.raises(RuntimeError, match="403") as exc:
        publish(gh, root, base, cand)
    assert not isinstance(exc.value, publisher.RunNotVisible)
    assert [c[0] for c in gh.calls].count("dispatch") == 1


def test_200_ack_is_reread_and_a_run_not_on_pinned_main_is_not_accepted(repo):
    root, base, cand = repo
    gh = FakeGitHub(base, ack=(200, {"workflow_run_id": 9}))
    gh.runs = [gh.run(9, publisher.run_name("I-0001", NONCE), head_sha=cand)]
    result = publish(gh, root, base, cand)
    assert result == {**result, "status": "needs_human", "reasons": ["run_not_on_pinned_main"]}


@pytest.mark.parametrize(
    "runs, status, reason",
    [
        (0, "failed", "run_not_found_after_dispatch"),
        (2, "needs_human", "run_correlation_ambiguous"),
    ],
)
def test_204_without_exactly_one_matching_run_is_never_accepted(repo, runs, status, reason):
    root, base, cand = repo
    gh = FakeGitHub(base)
    gh.runs = [gh.run(i, publisher.run_name("I-0001", NONCE)) for i in range(runs)]
    result = publish(gh, root, base, cand, attempts=2)
    assert (result["status"], result["reasons"]) == (status, [reason])


def test_resume_dedup_and_unexpected_branch(repo):
    root, base, cand = repo
    gh = FakeGitHub(base, branch=cand)
    gh.runs = [gh.run(1, publisher.run_name("I-0001", NONCE))]
    assert publish(gh, root, base, cand)["status"] == "dispatched"
    assert [c[0] for c in gh.calls] == ["dispatch"]  # resumed, no second push

    pr = {"body": f"fingerprint: {FP}", "html_url": "https://example.test/pr/1"}
    gh = FakeGitHub(base, prs=[pr])
    assert publish(gh, root, base, cand) == {"status": "deduplicated", "pr_url": pr["html_url"]}
    assert gh.calls == []

    gh = FakeGitHub(base, branch="e" * 40)
    assert publish(gh, root, base, cand)["reasons"] == ["branch_at_unexpected_sha"]
    assert gh.calls == []


def test_stale_or_unsealed_verdicts_never_reach_github(repo):
    root, base, cand = repo
    stale = [
        (verdict(root, base, harness_sha256="0" * 64), "verdict_harness_stale"),
        (verdict(root, "a" * 40), "verdict_base_is_not_pinned_main"),
        (verdict(root, base, verdict="BLOCKED"), "verdict_not_accept"),
        (verdict(root, base, invariants={"status": "not_run"}), "verdict_invariants_not_passed"),
        (verdict(root, base, coverage={"base_complete": True}), "verdict_coverage_incomplete"),
        (verdict(root, base, grade_version="candidate_grade.v1"), "verdict_grade_version_stale"),
        ({**verdict(root, base), "incident_id": "I-0002"}, "verdict_seal_invalid"),
    ]
    for v, reason in stale:
        gh = FakeGitHub(base)
        result = publish(gh, root, base, cand, v=v)
        assert result["status"] == "blocked" and reason in result["reasons"]
        assert gh.calls == []


def test_control_candidate_commit_that_differs_from_the_graded_patch_is_blocked(repo):
    root, base, cand = repo
    (root / "data" / "hotels.json").write_text("[]")  # CONTROL: smuggled fixture change
    git(root, "commit", "-qam", "smuggle")
    smuggled = git(root, "rev-parse", "HEAD")
    gh = FakeGitHub(base)
    assert publish(gh, root, base, smuggled)["reasons"] == ["candidate_parent_is_not_base"]
    git(root, "reset", "-q", "--soft", base)
    git(root, "commit", "-qm", "candidate plus smuggle")
    squashed = git(root, "rev-parse", "HEAD")
    assert publish(gh, root, base, squashed)["reasons"] == ["candidate_tree_differs_from_patch"]
    assert gh.calls == []


def test_cli_without_explicit_token_is_blocked():
    argv = ["preflight", "--owner", "o", "--repo", "r"]
    assert publish_candidate.main(argv, stdin=io.StringIO("")) == 2
    assert publish_candidate.main([*argv, "--token-stdin"], stdin=io.StringIO("\n")) == 2


def test_g10_target_flows_from_the_verdict_through_dispatch_and_workflow_to_the_grader(
    repo, tmp_path
):
    """CONTROL end to end for a non-G16 DEV incident: sealed verdict -> fake dispatch ->
    the workflow's own input validation script -> the grader CLI -> the 3/3 target gate."""
    yaml = pytest.importorskip("yaml")
    root, base, cand = repo
    gh = FakeGitHub(base)
    gh.runs = [gh.run(1, publisher.run_name("I-0001", NONCE))]
    assert publish(gh, root, base, cand, v=verdict(root, base, target="G10"))["status"] == (
        "dispatched"
    )
    inputs = gh.calls[-1][3]
    assert inputs["target_case"] == "G10"

    wf = yaml.safe_load(WORKFLOW.read_text())
    env = {name: inputs[re.fullmatch(r"\$\{\{ inputs\.(\w+) \}\}", ref).group(1)]
           for name, ref in wf["env"].items()}  # fmt: skip
    env |= {"GITHUB_SHA": base, "PATH": os.environ["PATH"]}
    steps = {s["name"]: s for s in wf["jobs"]["grade"]["steps"]}
    check = steps["Validate inputs as data"]["run"]
    assert subprocess.run(["bash", "-c", check], env=env).returncode == 0
    assert subprocess.run(["bash", "-c", check], env={**env, "TARGET_CASE": ""}).returncode != 0
    assert '--target-case "$TARGET_CASE"' in steps["Grade the candidate"]["run"]

    patch = tmp_path / "candidate.patch"
    patch.write_bytes(PATCH)
    out = tmp_path / "verdicts"
    argv = ["--patch", str(patch), "--base-sha", base, "--ci-identity", env["INCIDENT_ID"],
            "--target-case", env["TARGET_CASE"], "--out", str(out)]  # fmt: skip
    assert grade_candidate.main(argv) == 1  # no sandbox, grader or model here: BLOCKED
    (graded,) = [json.loads(f.read_text()) for f in out.glob("*[0-9a-f].json")]
    assert graded["target_case"] == "G10"

    inv = cg.inventory()
    base_reps = {c: {i: {"label": "PASS"} for i in (1, 2, 3)} for c in inv}
    base_reps["G10"] = {i: {"label": "FAIL"} for i in (1, 2, 3)}
    fixed = {**base_reps, "G10": {i: {"label": "PASS"} for i in (1, 2, 3)}}
    partly = {
        **base_reps,
        "G10": {1: {"label": "PASS"}, 2: {"label": "PASS"}, 3: {"label": "FAIL"}},
    }
    assert cg.paired_gate(base_reps, fixed, inv, env["TARGET_CASE"])["reasons"] == []
    assert cg.paired_gate(base_reps, partly, inv, env["TARGET_CASE"])["reasons"] == [
        "target_not_fixed:G10"
    ]


@pytest.mark.parametrize(
    "target, passes, reason",
    [
        (None, 3, "verdict_target_not_a_dev_case"),
        ("G8", 3, "verdict_target_not_a_dev_case"),  # held out, never a repair target
        ("G10", 2, "verdict_target_not_fixed"),
    ],
)
def test_missing_held_out_or_unfixed_target_never_dispatches(repo, target, passes, reason):
    root, base, cand = repo
    gh = FakeGitHub(base)
    result = publish(gh, root, base, cand, v=verdict(root, base, target, passes))
    assert result["status"] == "blocked" and reason in result["reasons"]
    assert gh.calls == []


# ---------------------------------------------------------------- static workflow shape


def test_workflow_is_main_dispatch_only_least_privilege_and_pinned():
    yaml = pytest.importorskip("yaml")
    text = WORKFLOW.read_text()
    wf = yaml.safe_load(text)
    assert list(wf[True]) == ["workflow_dispatch"]  # PyYAML reads `on:` as True
    inputs = wf[True]["workflow_dispatch"]["inputs"]
    assert all(i["required"] is True and "default" not in i for i in inputs.values())
    assert set(inputs) == set(publisher.DISPATCH_INPUTS)
    assert "pull_request" not in text
    assert wf["permissions"] == {}
    assert wf["run-name"] == "feedback-loop ${{ inputs.incident_id }} ${{ inputs.nonce }}"
    assert publisher.run_name("I-0001", NONCE) == "feedback-loop I-0001 " + NONCE
    grade, report = wf["jobs"]["grade"], wf["jobs"]["report"]
    assert grade["permissions"] == {"contents": "read"}
    assert report["permissions"] == {"contents": "read", "statuses": "write",
                                     "pull-requests": "write"}  # fmt: skip
    for job in (grade, report):
        assert "github.ref == 'refs/heads/main'" in job["if"]
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step.get("name")
            if "uses" in step:
                assert re.fullmatch(r"actions/[a-z-]+@[0-9a-f]{40}", step["uses"])
            if step.get("uses", "").startswith("actions/checkout"):
                assert step["with"]["persist-credentials"] is False
    assert "secrets." not in json.dumps(report)
    secret_steps = [s["name"] for s in grade["steps"] if "secrets." in json.dumps(s)]
    assert secret_steps == ["Grade the candidate"]
    for forbidden in ("pr merge", "pr ready", "--approve", "pr review", "deployments"):
        assert forbidden not in text

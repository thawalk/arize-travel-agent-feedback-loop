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
import sys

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


@pytest.fixture
def merged(repo):
    """Main moved on after the old repair tip, so the refreshed candidate merges main into it.
    Returns (root, current main, old repair tip, merge candidate with main as second parent)."""
    root, base, old_tip = repo
    git(root, "checkout", "-q", "-b", "next-main", base)
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "main-moved.md").write_text("trusted infrastructure change\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "main moves")
    main = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-q", old_tip)
    git(root, "merge", "-q", "--no-ff", "--no-edit", main)
    return root, main, old_tip, git(root, "rev-parse", "HEAD")


def bot_pr(sha, **over):
    repo = {"full_name": "o/r"}
    return {"html_url": "https://example.test/pr/3", "state": "open", "draft": True,
            "user": {"login": "github-actions[bot]"}, "body": "**NOT ACCEPTED**",
            "base": {"ref": "main", "repo": repo},
            "head": {"ref": "repair/I-0001", "sha": sha, "repo": repo}, **over}  # fmt: skip


def green_body(cand):
    """The marker lines the workflow's passing report step writes."""
    return f"Automated repair candidate.\n\ncandidate: {cand}\nfingerprint: {FP}\n"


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
        (0, "pending_correlation", "run_not_found_after_dispatch"),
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

    pr = bot_pr(cand, body=green_body(cand))
    gh = FakeGitHub(base, branch=cand, prs=[pr])
    assert publish(gh, root, base, cand) == {"status": "deduplicated", "pr_url": pr["html_url"]}
    assert gh.calls == []  # unchanged candidate: no push and no second dispatch

    gh = FakeGitHub(base, branch=cand, prs=[{**bot_pr(cand), "user": {"login": "someone"},
                                             "body": f"fingerprint: {FP}"}])  # fmt: skip
    assert publish(gh, root, base, cand)["status"] == "needs_human"
    assert gh.calls == []

    gh = FakeGitHub(base, branch="e" * 40)
    assert publish(gh, root, base, cand)["reasons"] == ["branch_at_unexpected_sha"]
    assert gh.calls == []


def test_merge_candidate_binds_current_main_as_a_direct_parent_and_the_exact_tree(merged, tmp_path):
    root, main, old_tip, cand = merged
    assert git(root, "rev-parse", f"{cand}^2") == main  # main is the SECOND parent here
    assert publisher.candidate_matches(root, main, cand, PATCH) == []

    tree = f"{cand}^{{tree}}"
    later_main = git(root, "commit-tree", "-p", main, "-m", "main moves again", f"{main}^{{tree}}")
    octopus = git(root, "commit-tree", "-p", old_tip, "-p", main, "-p", later_main, "-m", "o", tree)
    rootless = git(root, "commit-tree", "-m", "root", tree)
    git(root, "checkout", "-q", old_tip)
    git(root, "merge", "-q", "--no-ff", "--no-commit", main)
    (root / "data" / "hotels.json").write_text("[]")  # CONTROL: protected change in the merge
    git(root, "commit", "-qam", "merge plus smuggle")
    smuggled = git(root, "rev-parse", "HEAD")
    assert publisher.candidate_matches(root, main, smuggled, PATCH) == [
        "candidate_tree_differs_from_patch"
    ]
    for base_sha, sha in ((later_main, cand), (main, octopus), (main, rootless)):
        assert publisher.candidate_matches(root, base_sha, sha, PATCH) == [
            "candidate_parent_is_not_base"
        ]

    # The trusted workflow's own bind step agrees, on the same DAG.
    yaml = pytest.importorskip("yaml")
    steps = {s["name"]: s for s in yaml.safe_load(WORKFLOW.read_text())["jobs"]["grade"]["steps"]}
    bind = steps["Bind the candidate identity and derive the patch"]["run"]
    (tmp_path / "candidate").symlink_to(root)

    def bind_ok(base_sha, sha):
        git(root, "checkout", "-q", sha)
        env = {"CANDIDATE_SHA": sha, "BASE_SHA": base_sha, "RUNNER_TEMP": str(tmp_path),
               "PATH": os.environ["PATH"]}  # fmt: skip
        return subprocess.run(["bash", "-c", bind], cwd=tmp_path, env=env).returncode == 0

    assert bind_ok(main, cand)
    assert not any(
        bind_ok(b, c) for b, c in ((later_main, cand), (main, octopus), (main, rootless))
    )


def test_existing_branch_fast_forwards_once_only_from_a_proven_ancestor(merged):
    root, main, old_tip, cand = merged
    v = verdict(root, main)
    pr = bot_pr(old_tip)  # the BLOCKED report-only draft still at the old head
    gh = FakeGitHub(main, branch=old_tip, prs=[pr])
    gh.runs = [gh.run(1, publisher.run_name("I-0001", NONCE))]
    assert publish(gh, root, main, cand, v=v)["status"] == "dispatched"
    assert [c[:3] for c in gh.calls[:1]] == [("push", "repair/I-0001", cand)]
    assert [c[0] for c in gh.calls] == ["push", "dispatch"]

    pr["head"]["sha"] = cand  # GitHub moved the still-BLOCKED PR with the branch
    gh.calls = []
    assert publish(gh, root, main, cand, v=v)["status"] == "dispatched"
    assert [c[0] for c in gh.calls] == ["dispatch"]  # no green markers yet: resume, no push

    pr["body"] = green_body(cand)  # the green workflow refreshed it
    gh.calls = []
    assert publish(gh, root, main, cand, v=v)["status"] == "deduplicated"
    assert gh.calls == []  # unchanged, green candidate is never graded twice

    pr["body"] = f"x fingerprint: {FP}\nx candidate: {cand}"  # substrings are not lines
    assert publish(gh, root, main, cand, v=v)["status"] == "dispatched"

    unrelated = git(root, "commit-tree", "-m", "unrelated", f"{main}^{{tree}}")
    gh = FakeGitHub(main, branch=unrelated, prs=[bot_pr(unrelated)])
    assert publish(gh, root, main, cand, v=v)["reasons"] == ["branch_at_unexpected_sha"]
    assert gh.calls == []


def test_failed_dispatch_after_fast_forward_resumes_instead_of_deduplicating(merged):
    """Reviewer counterexample: the push moves the BLOCKED draft to the candidate, the
    dispatch fails, and the rerun must resume the dispatch rather than report a dedup."""
    root, main, old_tip, cand = merged
    v = verdict(root, main)
    pr = bot_pr(old_tip, title="[BLOCKED] Repair I-0001 proposal", body="NOT ACCEPTED")
    gh = FakeGitHub(main, branch=old_tip, prs=[pr], ack=(500, None))
    first = publish(gh, root, main, cand, v=v)
    assert (first["status"], first["reasons"]) == ("failed", ["dispatch_rejected:500"])
    assert [c[0] for c in gh.calls] == ["push", "dispatch"]
    pr["head"]["sha"] = cand
    gh.calls, gh.ack = [], (204, None)
    gh.runs = [gh.run(1, publisher.run_name("I-0001", NONCE))]
    assert publish(gh, root, main, cand, v=v)["status"] == "dispatched"
    assert [c[0] for c in gh.calls] == ["dispatch"]


FAKE_GH = """
import json, os, sys
path = os.environ["FAKE_GH_STATE"]
s = json.load(open(path))
a = sys.argv[1:]
s["calls"].append(a)
out = {}
if a[:2] == ["pr", "create"]:
    val = lambda k: a[a.index(k) + 1]
    repo = {"full_name": os.environ["GITHUB_REPOSITORY"]}
    s["prs"].append({"number": 4, "state": "open", "draft": "--draft" in a,
                     "user": {"login": "github-actions[bot]"}, "title": val("--title"),
                     "body": val("--body") if "--body" in a else open(val("--body-file")).read(),
                     "base": {"ref": val("--base"), "repo": repo},
                     "head": {"ref": val("--head"), "sha": s["branch"], "repo": repo}})
    out = "https://github.com/o/r/pull/4"
elif "PATCH" in a:
    fields = dict(a[i + 1].split("=", 1) for i, x in enumerate(a) if x == "-f")
    if not s.get("ignore_edits"):
        s["prs"][0].update(fields)
elif "/git/ref/heads/" in a[1]:
    out = {"object": {"sha": s["branch"]}}
elif "/pulls?" in a[1]:
    out = s["prs"]
json.dump(s, open(path, "w"))
print(out if isinstance(out, str) else json.dumps(out))
"""


@pytest.mark.parametrize("prs, state, ok", [
    ([bot_pr("c" * 40, number=3, title="[BLOCKED] Repair I-0001 proposal")], {}, True),
    ([], {}, True),
    ([bot_pr("c" * 40, number=3, user={"login": "someone"})], {}, False),
    ([bot_pr("c" * 40, number=3, draft=False)], {}, False),
    ([bot_pr("e" * 40, number=3)], {}, False),
    ([bot_pr("c" * 40, number=3)], {"ignore_edits": True}, False),  # readback must match
    ([bot_pr("c" * 40, number=3)], {"gate": "error"}, False),
])  # fmt: skip
def test_passing_grade_refreshes_only_the_exact_bot_draft_and_reads_it_back(
    tmp_path, prs, state, ok, monkeypatch
):
    yaml = pytest.importorskip("yaml")
    report = yaml.safe_load(WORKFLOW.read_text())["jobs"]["report"]
    (step,) = [s for s in report["steps"] if "pr create" in s.get("run", "")]
    assert step["if"] == (
        "needs.grade.outputs.unit == 'success' && needs.grade.outputs.gate == 'success'"
    )
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "gh").write_text(f"#!{sys.executable}\n{FAKE_GH}")
    (bindir / "gh").chmod(0o755)
    st = tmp_path / "state.json"
    st.write_text(json.dumps({"prs": prs, "calls": [], "branch": "c" * 40, **state}))
    run_url = "https://github.com/o/r/actions/runs/99"
    env = {"PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_GH_STATE": str(st),
           "UNIT": "success", "GATE": state.get("gate", "success"), "INCIDENT_ID": "I-0001",
           "FINGERPRINT": FP, "CANDIDATE_SHA": "c" * 40, "BASE_SHA": "b" * 40,
           "VERDICT_SHA256": "d" * 64, "RUN_URL": run_url, "GITHUB_REPOSITORY": "o/r",
           "GITHUB_REPOSITORY_OWNER": "o"}  # fmt: skip
    # Exercise the real grade-output producer before the workflow decodes its JSON.
    import grade_candidate

    pair = {"base": {"passes": 0, "repeats": 3, "inconclusive": 0},
            "candidate": {"passes": 3, "repeats": 3, "inconclusive": 0}}  # fmt: skip
    control = cg.seal({
        "kind": "candidate_verdict", "grade_version": cg.GRADE_VERSION,
        "verdict": "ACCEPT", "blocking_reasons": [], "incident_id": "I-0001",
        "base_sha": "b" * 40, "patch_sha256": cg.sha256(PATCH), "target_case": "G16",
        "inventory": {"repeats": 3, "cases": {"G16": {"split": "dev"}}},
        "per_case": {"G16": pair}, "unit": {"status": "passed"},
        "regression": {"base": "failed", "candidate": "passed"},
        "invariants": {"status": "passed", "stays": 27},
        "coverage": {"cases_graded": 1, "cases_planned": 1, "base_complete": True,
                     "candidate_complete": True},
        "mode": "cached_evidence", "provenance": {"new_model_calls": 0, "source_run_id": "42"},
    }, "verdict_sha256")  # fmt: skip
    monkeypatch.setattr(cg, "validate", lambda **_: control)
    monkeypatch.setattr(grade_candidate, "_sandbox_factory", lambda: None)
    for key, value in {
        **env,
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_RUN_ID": "99",
    }.items():
        monkeypatch.setenv(key, value)
    patch = tmp_path / "candidate.patch"
    # Added file content can resemble a diff header. It is not a changed path.
    crafted = PATCH.replace(
        b"@@ -0,0 +1 @@\n+def test_control(): pass\n",
        b'@@ -0,0 +1,4 @@\n+"""\n+++ b/fabricated.py\n+"""\n+def test_control(): pass\n',
    )
    patch.write_bytes(crafted)
    output = tmp_path / "outputs"
    assert (
        grade_candidate.main(
            [
                "--patch",
                str(patch),
                "--base-sha",
                "b" * 40,
                "--target-case",
                "G16",
                "--ci-identity",
                "I-0001",
                "--out",
                str(tmp_path / "grades"),
                "--github-output",
                str(output),
            ]
        )
        == 0
    )
    emitted = dict(line.split("=", 1) for line in output.read_text().splitlines())
    env["PR_DESCRIPTION"] = emitted["pr_description"]
    assert "fabricated.py" not in json.loads(env["PR_DESCRIPTION"])["body"]
    code = subprocess.run(["bash", "-c", step["run"]], env=env, cwd=tmp_path).returncode
    after = json.loads(st.read_text())
    writes = [c for c in after["calls"] if c[:2] == ["pr", "create"] or "PATCH" in c]
    assert (code == 0) is ok
    for forbidden in ("ready", "merge", "review", "close"):
        assert not any(forbidden in c for c in after["calls"])
    if not ok:
        assert writes == [] or state.get("ignore_edits")
        return
    assert len(writes) == 1 and (prs == []) == ("--draft" in writes[0])
    (pr,) = after["prs"]
    assert pr["title"] == "Full-stay hotel availability repair (I-0001)" and pr["draft"] is True
    body = pr["body"]
    for needed in (run_url, "b" * 40, "c" * 40, f"fingerprint: {FP}", "not the CI verdict"):
        assert needed in body
    assert {f"fingerprint: {FP}", f"candidate: {'c' * 40}"} <= set(body.splitlines())
    assert "NOT ACCEPTED" not in body and "G8" not in body and "G12" not in body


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


@pytest.mark.parametrize("ambient", ["none", "personal"])
def test_candidate_commit_uses_the_service_identity_not_the_hosts(repo, monkeypatch, ambient):
    """A hosted runner has no git identity, and a developer host has a personal one. Neither
    may decide who the generated candidate is from."""
    root, base, _ = repo
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME",
                "GIT_COMMITTER_EMAIL", "EMAIL"):  # fmt: skip
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    if ambient == "personal":
        for var in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
            monkeypatch.setenv(var, "Ambient Person")
        for var in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL", "EMAIL"):
            monkeypatch.setenv(var, "ambient@example.test")
    cand = publisher.candidate_commit(root, base, PATCH, "I-0001")
    assert publisher.candidate_matches(root, base, cand, PATCH) == []
    assert git(root, "rev-list", "--parents", "-n", "1", cand).split()[1:] == [base]
    service = "Feedback loop <feedback-loop@example.test>"
    assert git(root, "show", "-s", "--format=%an <%ae>|%cn <%ce>", cand) == f"{service}|{service}"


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
    # The optional cached-evidence inputs are not dispatched, so GitHub gives their "" default.
    env = {name: inputs.get(re.fullmatch(r"\$\{\{ inputs\.(\w+) \}\}", ref).group(1), "")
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
    optional = {"replay_run_id", "source_candidate_sha"}  # cached-evidence mode only
    assert all(i["required"] is True and "default" not in i
               for k, i in inputs.items() if k not in optional)  # fmt: skip
    assert all(inputs[k]["required"] is False and inputs[k]["default"] == "" for k in optional)
    assert set(inputs) == set(publisher.DISPATCH_INPUTS) | optional
    assert "pull_request" not in text
    assert wf["permissions"] == {}
    assert wf["run-name"] == "feedback-loop ${{ inputs.incident_id }} ${{ inputs.nonce }}"
    assert publisher.run_name("I-0001", NONCE) == "feedback-loop I-0001 " + NONCE
    grade, report = wf["jobs"]["grade"], wf["jobs"]["report"]
    assert grade["permissions"] == {"contents": "read", "actions": "read", "statuses": "read"}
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
    steps = {s["name"]: s for s in grade["steps"]}
    assert steps["Grade the candidate"]["if"] == "inputs.replay_run_id == ''"
    replay = steps["Regrade the candidate from cached evidence"]
    assert replay["if"] == "inputs.replay_run_id != ''" and "--live" not in replay["run"]
    assert replay["env"]["GH_TOKEN"] == "${{ github.token }}"
    for forbidden in ("pr merge", "pr ready", "--approve", "pr review", "deployments"):
        assert forbidden not in text

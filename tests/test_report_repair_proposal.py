"""CONTROL: the report-only path for a BLOCKED proposal. Synthetic verdicts only."""

import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest
import report_repair_proposal as rrp
import yaml
from test_publisher import PATCH, git, merged, repo  # noqa: F401  (fixtures)

from feedback_loop import candidate_grade as cg

BASE = "a" * 40


def row(base, cand, inconclusive=0):
    return {"base": {"passes": base, "repeats": 3, "inconclusive": 0, "withheld": 0},
            "candidate": {"passes": cand, "repeats": 3, "inconclusive": inconclusive,
                          "withheld": 0}}  # fmt: skip


def verdict(base_sha=BASE, **over):
    body = {
        "kind": "candidate_verdict", "grade_version": cg.GRADE_VERSION, "verdict": "BLOCKED",
        "blocking_reasons": ["inconclusive:HX"], "incident_id": "I-0001", "base_sha": base_sha,
        "patch_sha256": cg.sha256(PATCH), "target_case": "G16",
        "inventory": {"repeats": 3, "cases": {"G16": {"split": "dev", "turns": 1},
                                              "HX": {"split": "held_out", "turns": 1}}},
        "unit": {"status": "passed"}, "regression": {"base": "failed", "candidate": "passed"},
        "invariants": {"status": "passed", "failures": []},
        "per_case": {"G16": row(0, 3), "HX": row(0, 0, inconclusive=2)},
        "coverage": {"cases_graded": 2, "cases_planned": 2, "base_complete": True,
                     "candidate_complete": False},
        **over,
    }  # fmt: skip
    return cg.seal(body, "verdict_sha256")


RUN = {"display_title": "feedback-loop I-0001 4beb36814e4cdce6", "head_sha": BASE,
       "html_url": "https://example.test/runs/1"}  # fmt: skip


def test_blocked_only_by_inconclusive_coverage_is_eligible_and_body_hides_held_out():
    v = verdict()
    assert rrp.eligibility(v, cg.repair_view(v), RUN) == []
    body = rrp.pr_body(v, RUN, "c" * 40, "d" * 40)
    assert rrp.pr_title(v).startswith("[Inconclusive]")
    assert body.startswith("**Inconclusive.")
    assert body.count("```") == 2
    assert "HX" not in body and "Target DEV G16** | 0/3 -> 3/3" in body
    assert "protected evaluation set" in body


@pytest.mark.parametrize("over, reason", [
    ({"verdict": "ACCEPT", "blocking_reasons": []}, "verdict_accept_handled_by_feedback_loop"),
    ({"blocking_reasons": ["inconclusive:HX", "unit_failed"]},
     "blocked_for_more_than_inconclusive_coverage"),
    ({"regression": {"base": "passed", "candidate": "passed"}},
     "regression_not_base_fail_candidate_pass"),
    ({"per_case": {"G16": row(0, 3), "HX": row(3, 1, inconclusive=2)}},
     "previously_passing_case_regressed"),
    ({"per_case": {"G16": row(0, 2), "HX": row(0, 0, inconclusive=2)}}, "target_not_fixed"),
    ({"base_sha": "b" * 40}, "verdict_base_is_not_run_head"),
])  # fmt: skip
def test_anything_beyond_inconclusive_coverage_is_refused(over, reason):
    v = verdict(**over)
    assert reason in rrp.eligibility(v, cg.repair_view(v), RUN)


def test_tampered_verdict_or_artifact_is_refused():
    v = verdict()
    assert rrp.eligibility({**v, "verdict": "ACCEPT"}, cg.repair_view(v), RUN) == [
        "verdict_seal_invalid"
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{v['verdict_sha256']}.json", json.dumps(v))
        z.writestr("../evil.json", "{}")
    with pytest.raises(ValueError, match="artifact_members_unexpected"):
        rrp.read_artifact(buf.getvalue())


def test_candidate_must_be_the_graded_patch_on_the_graded_base(repo):  # noqa: F811
    root, base, cand = repo
    graded = subprocess.run(
        ["git", "-C", str(root), "diff", "--binary", "--full-index", base, cand],
        capture_output=True,
        check=True,
    ).stdout  # same as the workflow
    good = verdict(base_sha=base, patch_sha256=cg.sha256(graded))
    assert rrp.candidate_reasons(root, good, cand) == []
    assert rrp.candidate_reasons(root, verdict(base_sha=cand), cand) == [
        "candidate_parent_is_not_graded_base"
    ]
    (root / "agent").mkdir(exist_ok=True)
    (root / "agent/prompt.py").write_text("X = 1\n")
    git(root, "commit", "-qam", "touches prompt")
    other = git(root, "rev-parse", "HEAD")
    reasons = rrp.candidate_reasons(root, verdict(base_sha=cand), other)
    assert "candidate_patch_differs" in reasons and "path_not_allowed:agent/prompt.py" in reasons


def test_merge_candidate_with_the_graded_base_as_second_parent_is_reportable(merged):  # noqa: F811
    root, main, old_tip, cand = merged
    graded = subprocess.run(["git", "-C", str(root), "diff", "--binary", "--full-index", main,
                             cand], capture_output=True, check=True).stdout  # fmt: skip
    assert rrp.candidate_reasons(root, verdict(main, patch_sha256=cg.sha256(graded)), cand) == []
    assert rrp.candidate_reasons(root, verdict(old_tip), cand) != []  # diff would not be the patch
    octopus = git(root, "commit-tree", "-p", old_tip, "-p", main, "-p", cand, "-m", "o",
                  f"{cand}^{{tree}}")  # fmt: skip
    assert rrp.candidate_reasons(root, verdict(main), octopus) == [
        "candidate_parent_is_not_graded_base"
    ]


CAND, PULLS = "c" * 40, f"repos/{rrp.REPO}/pulls?state=open&head=thawalk:repair/I-0001&per_page=100"


def bot_pr(**over):
    return {"html_url": f"https://github.com/{rrp.REPO}/pull/3", "state": "open", "draft": True,
            "user": {"login": "github-actions[bot]"},
            "base": {"ref": "main", "repo": {"full_name": rrp.REPO}},
            "head": {"ref": "repair/I-0001", "sha": CAND, "repo": {"full_name": rrp.REPO}},
            **over}  # fmt: skip


def zipped(v, extra=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{v['verdict_sha256']}.json", json.dumps(v))
        z.writestr(f"{v['verdict_sha256']}.repair.json", json.dumps(cg.repair_view(v)))
        for name in extra:
            z.writestr(name, '{"secret": "held-out evidence"}\n')
    return buf.getvalue()


@pytest.fixture
def fake_gh(monkeypatch):
    """Offline GitHub: REST reads from a dict, `gh pr create` recorded, nothing networked."""
    v = verdict()
    run = {**RUN, "id": 1, "workflow_id": rrp.WORKFLOW_ID, "path": rrp.WORKFLOW_PATH,
           "repository": {"full_name": rrp.REPO}, "event": "workflow_dispatch",
           "head_branch": "main", "status": "completed"}  # fmt: skip
    api = {f"repos/{rrp.REPO}/actions/runs/1": run,
           f"repos/{rrp.REPO}/actions/runs/1/artifacts?per_page=100": {"artifacts": [
               {"id": 5, "name": "staff-verdict-I-0001-4beb36814e4cdce6"}]},
           f"repos/{rrp.REPO}/git/ref/heads/repair/I-0001": {"object": {"sha": CAND}},
           f"repos/{rrp.REPO}/git/ref/heads/main": {"object": {"sha": "d" * 40}},
           PULLS: [], f"repos/{rrp.REPO}/pulls/3": bot_pr(), "zip": zipped(v)}  # fmt: skip
    downloads = []

    def gh_api(path, raw=False):
        if raw:
            downloads.append(path)
            return api["zip"]
        return api[path]

    monkeypatch.setattr(rrp, "gh_api", gh_api)
    api["downloads"] = downloads
    monkeypatch.setattr(rrp, "_fetch", lambda root, head: CAND)
    monkeypatch.setattr(rrp, "candidate_reasons", lambda root, body, sha: [])
    created = []
    real_run = subprocess.run

    def fake_run(cmd, **kw):
        if cmd[0] == "git" and cmd[3:5] == ["diff", "--name-only"]:
            return subprocess.CompletedProcess(
                cmd, 0, "agent/tools.py\ntests/regression/test_I_0001.py\n"
            )
        if cmd[:2] != ["gh", "pr"]:
            return real_run(cmd, **kw)  # local `git init` of the temp dir only
        created.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 0, f"{api[f'repos/{rrp.REPO}/pulls/3']['html_url']}\n"
        )

    monkeypatch.setattr(rrp.subprocess, "run", fake_run)
    return api, created


@pytest.mark.parametrize("over, code, status", [
    ({}, 0, "deduplicated"),
    ({"draft": False}, 1, "needs_human"),
    ({"base": {"ref": "release", "repo": {"full_name": rrp.REPO}}}, 1, "needs_human"),
    ({"head": {"ref": "repair/I-0001", "sha": CAND, "repo": {"full_name": "x/fork"}}}, 1,
     "needs_human"),
    ({"head": {"ref": "repair/I-0001", "sha": "e" * 40, "repo": {"full_name": rrp.REPO}}}, 1,
     "needs_human"),
    ({"user": {"login": "thawalk"}}, 1, "needs_human"),
])  # fmt: skip
def test_only_the_exact_bot_draft_is_reused_anything_else_needs_a_human(
    fake_gh, capsys, over, code, status
):
    api, created = fake_gh
    api[PULLS] = [bot_pr(**over)]
    assert rrp.main(["--run-id", "1"]) == code
    assert json.loads(capsys.readouterr().out)["status"] == status
    assert created == []  # never creates, readies, closes or edits someone else's PR


@pytest.mark.parametrize("readback, code, status", [
    ({}, 0, "draft_opened"),
    ({"draft": False}, 1, "needs_human"),
    ({"head": {"ref": "repair/I-0001", "sha": "e" * 40, "repo": {"full_name": rrp.REPO}}}, 1,
     "needs_human"),
])  # fmt: skip
def test_new_draft_is_claimed_only_after_its_identity_reads_back(
    fake_gh, capsys, readback, code, status
):
    api, created = fake_gh
    api[f"repos/{rrp.REPO}/pulls/3"] = bot_pr(**readback)
    assert rrp.main(["--run-id", "1"]) == code
    assert json.loads(capsys.readouterr().out)["status"] == status
    assert (
        len(created) == 1 and created[0][:3] == ["gh", "pr", "create"] and "--draft" in created[0]
    )


@pytest.mark.parametrize("member, ok", [
    ("{h}.evidence.jsonl", True),
    ("{other}.evidence.jsonl", False),
    ("evidence-123.jsonl", False),
    ("../{h}.evidence.jsonl", False),
])  # fmt: skip
def test_matching_evidence_sidecar_is_allowed_but_never_read(fake_gh, capsys, member, ok):
    api, _ = fake_gh
    v = verdict()
    api["zip"] = zipped(v, [member.format(h=v["verdict_sha256"], other="f" * 64)])
    assert rrp.main(["--run-id", "1", "--dry-run"]) == (0 if ok else 1)
    out = capsys.readouterr().out
    assert ("eligible_dry_run" in out) is ok and "held-out evidence" not in out


@pytest.mark.parametrize("size, ok", [
    (3569, True),
    (rrp.MAX_ZIP + 1, False),
    (0, False),
    (True, False),
    ("3569", False),
])  # fmt: skip
def test_artifact_size_is_checked_before_the_zip_is_downloaded(fake_gh, capsys, size, ok):
    api, _ = fake_gh
    art = api[f"repos/{rrp.REPO}/actions/runs/1/artifacts?per_page=100"]["artifacts"][0]
    art["size_in_bytes"] = size
    assert rrp.main(["--run-id", "1", "--dry-run"]) == (0 if ok else 1)
    assert ("artifact_size_out_of_bounds" in capsys.readouterr().out) is not ok
    assert len(api["downloads"]) == (1 if ok else 0)


@pytest.mark.parametrize("over", [
    {"verdict": "ACCEPT", "blocking_reasons": []},  # the normal path already opened its PR
    {"blocking_reasons": ["inconclusive:HX", "unit_failed"]},
    {"regression": {"base": "passed", "candidate": "passed"}},
])  # fmt: skip
def test_auto_mode_skips_a_sealed_outcome_that_is_not_eligible(fake_gh, capsys, over):
    api, created = fake_gh
    api["zip"] = zipped(verdict(**over))
    assert rrp.main(["--run-id", "1", "--auto"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "skipped_not_eligible"
    assert rrp.main(["--run-id", "1"]) == 1  # a manual dispatch still refuses loudly
    assert created == []


def test_auto_mode_still_fails_on_a_binding_or_candidate_problem(fake_gh, capsys, monkeypatch):
    api, created = fake_gh
    api["zip"] = zipped(verdict(base_sha="b" * 40))  # sealed, but not this run's main
    assert rrp.main(["--run-id", "1", "--auto"]) == 1
    assert "verdict_base_is_not_run_head" in capsys.readouterr().out
    api["zip"] = zipped(verdict())
    monkeypatch.setattr(rrp, "candidate_reasons", lambda r, b, s: ["path_not_allowed:x"])
    assert rrp.main(["--run-id", "1", "--auto"]) == 1
    assert created == []


def test_auto_mode_opens_an_eligible_draft_once_then_deduplicates(fake_gh, capsys):
    api, created = fake_gh
    assert rrp.main(["--run-id", "1", "--auto"]) == 0
    api[PULLS] = [bot_pr()]  # a second completion event for the same run
    assert rrp.main(["--run-id", "1", "--auto"]) == 0
    out = capsys.readouterr().out
    assert '"draft_opened"' in out and '"deduplicated"' in out and len(created) == 1


def test_report_workflow_runs_only_after_a_trusted_feedback_loop_run():
    path = Path(__file__).parents[1] / ".github/workflows/report-repair-proposal.yml"
    wf = yaml.safe_load(path.read_text())
    assert wf[True]["workflow_run"] == {
        "workflows": ["feedback-loop"], "types": ["completed"], "branches": ["main"]}  # fmt: skip
    assert "workflow_dispatch" in wf[True]
    assert wf["concurrency"]["group"] == (
        "report-repair-proposal-${{ inputs.run_id || github.event.workflow_run.id }}"
    )
    job = wf["jobs"]["report"]
    for guard in ("github.ref == 'refs/heads/main'",
                  "github.event.workflow_run.event == 'workflow_dispatch'",
                  "github.event.workflow_run.head_repository.full_name == github.repository",
                  "github.event.workflow_run.path == '.github/workflows/feedback-loop.yml'",
                  "github.event.workflow_run.conclusion == 'success'"):  # fmt: skip
        assert guard in job["if"]
    assert set(job["permissions"]) == {"contents", "actions", "pull-requests"}
    assert "statuses" not in job["permissions"]


def test_blocked_fingerprint_cannot_deduplicate_as_an_accepted_draft(repo):  # noqa: F811
    from test_publisher import FP, FakeGitHub, bot_pr, publish

    root, base, candidate = repo
    body = rrp.pr_body(verdict(base), RUN, candidate, base, fingerprint=FP)
    assert f"fingerprint: {FP}" in body.splitlines()
    assert f"candidate: {candidate}" not in body.splitlines()
    gh = FakeGitHub(base, branch=candidate, prs=[bot_pr(candidate, body=body)], ack=(500, None))
    assert publish(gh, root, base, candidate)["status"] == "failed"
    assert [c[0] for c in gh.calls] == ["dispatch"]


@pytest.mark.parametrize("calls", [0, 3, None])
def test_cached_description_uses_recorded_calls_and_only_dev_diagnostics(calls):
    v = verdict(
        mode="cached_evidence",
        provenance={"source_run_id": "42", "new_model_calls": calls},
        staff_detail=[
            {
                "case_id": "G16",
                "label": "UNKNOWN",
                "findings": [{"rule": "extraction_invalid", "detail": ["uncovered_date"]}],
            },
            {
                "case_id": "HX",
                "label": "UNKNOWN",
                "findings": [{"rule": "extraction_invalid", "detail": ["secret held-out text"]}],
            },
        ],
    )
    body = rrp.pr_body(v, RUN, "c" * 40, "d" * 40)
    assert ("Zero new model calls." in body) is (calls == 0)
    assert ("No new agent answers were generated." in body) is (calls == 0)
    if calls != 0:
        assert "without generating new agent answers" not in body
    assert "DEV G16: a date mention was not fully captured." in body
    assert "HX" not in body and "secret held-out text" not in body
    with pytest.raises(ValueError, match="seal"):
        rrp.pr_body({**v, "verdict": "ACCEPT"}, RUN, "c" * 40, "d" * 40)


@pytest.mark.parametrize("extra, expected", [
    ({"usage": [{"model": "recorded-agent"}]}, "CI generated fresh candidate conversations"),
    ({}, "Execution mode was not recorded"),
])  # fmt: skip
def test_description_does_not_assume_saved_or_fresh_execution(extra, expected):
    body = rrp.pr_body(verdict(**extra), RUN, "c" * 40, "d" * 40)
    assert expected in body
    assert "without generating new agent answers" not in body
    assert "Zero new model calls" not in body


@pytest.mark.parametrize(
    "outcome, run, expected",
    [
        ("ACCEPT", {"status": "in_progress"}, "In progress"),
        (
            "BLOCKED",
            {"status": "completed", "conclusion": "success"},
            "Workflow completed successfully. The repair grade remains inconclusive",
        ),
        ("BLOCKED", {"status": "completed", "conclusion": "failure"}, "Completed (failure)"),
        ("BLOCKED", {}, "Status unavailable"),
    ],
)
def test_workflow_snapshot_is_independent_of_quality_grade(outcome, run, expected):
    v = verdict(
        verdict=outcome, blocking_reasons=[] if outcome == "ACCEPT" else ["inconclusive:HX"]
    )
    body = rrp.pr_body(v, {**RUN, **run}, "c" * 40, BASE)
    assert f"GitHub Actions at report time** | {expected}" in body
    assert ("**Accepted." in body) == (outcome == "ACCEPT")
    assert ("**Inconclusive." in body) == (outcome != "ACCEPT")


def test_hard_block_before_any_grades_never_claims_that_tests_ran():
    v = verdict(
        blocking_reasons=["frozen_grader_missing"],
        per_case={},
        unit={"status": "not_run"},
        regression={"base": "not_run", "candidate": "not_run"},
        invariants={"status": "not_run"},
    )
    assert rrp.pr_title(v).startswith("[Blocked]")
    body = rrp.pr_body(v, RUN, "c" * 40, BASE)
    assert body.startswith("**Blocked.") and "frozen grader" in body.lower()
    assert "CI ran unit tests" not in body and "none recorded" not in body.lower()


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("unit_failed", "Failed"),
        ("candidate_runner_unavailable", "Blocked"),
    ],
)
def test_mixed_reasons_include_both_incomplete_coverage_and_the_other_obstacle(reason, expected):
    v = verdict(blocking_reasons=["inconclusive:HX", reason])
    body = rrp.pr_body(v, RUN, "c" * 40, BASE)
    assert rrp.pr_title(v).startswith(f"[{expected}]") and body.startswith(f"**{expected}.")
    assert "protected evaluation set" in body and "HX" not in body
    assert "Inconclusive candidate repeats: 2" in body
    assert "blocked_for_more_than_inconclusive_coverage" in rrp.eligibility(
        v, cg.repair_view(v), RUN
    )


def test_demo_scope_counts_the_12_single_turn_cases_and_preserves_historical_reports():
    cases = cg.inventory()
    assert "G8" not in cases
    assert len(cases) == 12 and sum(v["turns"] for v in cases.values()) == 12
    scope = {"suite": "demo_acceptance_v1", "cases": cases, "repeats": 3}
    active = verdict(
        grade_version="candidate_grade.v3",
        verdict="ACCEPT",
        blocking_reasons=[],
        inventory=scope,
        per_case={case: row(0, 3) for case in cases},
        coverage={
            "cases_graded": 12,
            "cases_planned": 12,
            "base_complete": True,
            "candidate_complete": True,
        },
    )
    body = rrp.pr_body(active, RUN, CAND, BASE, fresh_execution=True)
    assert "12 single-turn scenarios" in body and "36 planned answers" in body
    assert "multi-turn flight and hotel pricing" in body and "G8" not in body
    assert "fresh candidate conversations" in body
    assert "12 single-turn scenarios" not in rrp.pr_body(verdict(), RUN, CAND, BASE)

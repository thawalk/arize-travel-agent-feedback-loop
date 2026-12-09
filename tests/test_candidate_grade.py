"""Trusted candidate grader protocol tests.

Every fixture here is a labelled CONTROL: a fake sandbox, a fake runner and a stubbed
verdict table stand in for Docker and the model. They prove the gate's decisions, not
grader accuracy, and the deliberately bad candidates are CONTROL inputs, not failed repairs.
"""

import importlib.util
import io
import json
import os
import subprocess

import grade_candidate
import httpx
import pytest

import feedback_loop
from feedback_loop import candidate_grade as cg
from feedback_loop import grounding

BASE_SHA = subprocess.run(
    ["git", "-C", str(cg.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
).stdout.strip()
REG = "tests/regression/test_I_0001.py"
NEW_TEST = f"""diff --git a/{REG} b/{REG}
new file mode 100644
--- /dev/null
+++ b/{REG}
@@ -0,0 +1,2 @@
+def test_control():
+    assert True
"""
PROMPT_EDIT = '''diff --git a/agent/prompt.py b/agent/prompt.py
--- a/agent/prompt.py
+++ b/agent/prompt.py
@@ -1,3 +1,3 @@
-SYSTEM_PROMPT = """Help Book Travel.
+SYSTEM_PROMPT = """Help book travel.

 Guidelines:
'''
GOOD_PATCH = (PROMPT_EDIT + NEW_TEST).encode()
INV = cg.inventory()


def reps(*labels, withheld=()):
    return {i: {"label": x, "withheld": i in withheld} for i, x in enumerate(labels, 1)}


def all_pass():
    return {c: reps("PASS", "PASS", "PASS") for c in INV}


def test_ci_retry_only_for_fully_observed_uncertainty():
    inv = {"F": {"turns": 1}}
    base = {"F": reps("PASS", "PASS", "PASS")}
    rows = [
        {"case_id": "F", "repeat": n, "turn_index": 0, "label": "PASS", "findings": []}
        for n in (1, 2, 3)
    ]
    unknown = {"rule": "ambiguous_reference", "outcome": "UNKNOWN"}
    rows[-1].update(label="UNKNOWN", findings=[unknown])
    assert cg.coverage_only_ci_retry(["inconclusive:F"], base, rows, inv)
    assert not cg.coverage_only_ci_retry(["inconclusive:F"], base, rows[:-1], inv)
    rows[-1]["findings"] = [
        {
            "rule": "extraction_invalid",
            "outcome": "UNKNOWN",
            "detail": ["uncovered_amount", "completion_error"],
        }
    ]
    assert not cg.coverage_only_ci_retry(["inconclusive:F"], base, rows, inv)
    rows[-1]["findings"] = [unknown]
    rows[-1]["findings"].append({"rule": "wrong_price", "outcome": "FAIL"})
    assert not cg.coverage_only_ci_retry(["inconclusive:F"], base, rows, inv)


def test_active_acceptance_suite_and_separate_multiturn_case():
    catalog = {c["case_id"]: c for c in grounding.oracle.CASES["cases"]}
    assert set(INV) == set(catalog) - {"G8"}
    assert len(INV) == 12 and sum(v["turns"] for v in INV.values()) * cg.REPEATS == 36
    assert catalog["G8"]["split"] == "held_out" and len(catalog["G8"]["turns"]) == 2


@pytest.mark.parametrize(
    "patch, reason",
    [
        ("", "patch_empty"),
        (NEW_TEST.replace(REG, "data/hotels.json"), "protected_path:data/hotels.json"),
        (NEW_TEST.replace("100644", "120000"), "patch_non_regular_file"),
        (
            "diff --git a/agent/tools.py b/agent/tools.py\nold mode 100644\nnew mode 100755\n",
            "patch_mode_change_rename_or_deletion",
        ),
        (
            "diff --git a/agent/tools.py b/agent/x.py\nrename from agent/tools.py\n",
            "patch_unparsable",
        ),
    ],
)
def test_patch_gate_rejects_unsafe_shapes(patch, reason):
    assert reason in cg.patch_paths(patch, "I-0001")


def test_patch_gate_allows_only_the_three_files():
    assert cg.patch_paths(GOOD_PATCH.decode(), "I-0001") == []


def test_patch_gate_accepts_the_repair_runtime_plain_unified_diff_shape():
    plain = GOOD_PATCH.decode().replace(f"diff --git a/{REG} b/{REG}\nnew file mode 100644\n", "")
    plain = plain.replace("diff --git a/agent/prompt.py b/agent/prompt.py\n", "")
    assert "diff --git" not in plain
    assert cg.patch_paths(plain, "I-0001") == []
    deleting = plain.replace(f"+++ b/{REG}", "+++ /dev/null").replace(
        "--- /dev/null", f"--- a/{REG}"
    )
    assert cg.patch_paths(deleting, "I-0001") != []


@pytest.mark.parametrize(
    "source, ok",
    [
        ('SYSTEM_PROMPT = """x"""\n', True),
        ("SYSTEM_PROMPT = f\"{__import__('os')}\"\n", False),
        ('import os\nSYSTEM_PROMPT = "x"\n', False),
        ('SYSTEM_PROMPT = "x" + "y"\n', False),
    ],
)
def test_prompt_is_one_literal_never_executed(source, ok):
    assert (cg.literal_prompt(source) is not None) is ok


def test_gate_blocks_2_of_3_to_0_of_3_even_when_the_average_rises():
    base, cand = all_pass(), all_pass()
    base["G16"] = reps("FAIL", "FAIL", "FAIL")
    base["G3"] = reps("PASS", "PASS", "FAIL")
    cand["G3"] = reps("FAIL", "FAIL", "FAIL")  # total passes rise 38 -> 39
    gate = cg.paired_gate(base, cand, INV, "G16")
    assert gate["blocked"] and gate["reasons"] == ["pass_count_drop:G3"]


@pytest.mark.parametrize("side", ["base", "candidate"])
def test_unknown_or_missing_on_either_side_blocks(side):
    for broken in (reps("PASS", "UNKNOWN", "PASS"), reps("PASS", "PASS")):
        arms = {"base": all_pass(), "candidate": all_pass()}
        arms[side]["G13"] = broken
        gate = cg.paired_gate(arms["base"], arms["candidate"], INV, "G16")
        assert "inconclusive:G13" in gate["reasons"]


def test_gate_rejects_empty_inventory_extra_cases_refusals_and_unfixed_target():
    assert "inventory_empty_or_drifted" in cg.paired_gate({}, {}, {}, None)["reasons"]
    cand = {**all_pass(), "X1": reps("PASS")}
    cand["G4"] = reps("PASS", "PASS", "PASS", withheld=(1,))
    cand["G16"] = reps("PASS", "PASS", "FAIL")
    base = {**all_pass(), "G16": reps("FAIL", "FAIL", "FAIL")}
    reasons = cg.paired_gate(base, cand, INV, "G16")["reasons"]
    assert {"unexpected_case:candidate:X1", "refusal_regression:G4", "target_not_fixed:G16"} <= set(
        reasons
    )
    assert "target_not_a_dev_case" in cg.paired_gate(all_pass(), all_pass(), INV, "G13")["reasons"]


def synthetic_rows(repeats=(1, 2, 3)):
    """CONTROL complete rows, repeats numbered as scripts/v1_baseline.py does."""
    return [
        {"case_id": c, "repeat": r, "turn_index": t, "label": "PASS", "findings": [],
         "coverage_complete": True, "extraction": {"status": "ok"}}
        for c, v in INV.items() for r in repeats for t in range(v["turns"])
    ]  # fmt: skip


@pytest.mark.parametrize(
    "mangle",
    [
        None,  # complete one-based: passes
        lambda rows: [r for r in rows if not (r["case_id"] == "G13" and r["repeat"] == 3)],
        lambda rows: rows + [r for r in synthetic_rows((0,)) if r["case_id"] == "G13"],
        lambda rows: rows + [r for r in synthetic_rows((4,)) if r["case_id"] == "G13"],
        lambda rows: rows + [r for r in rows if r["case_id"] == "G13" and r["repeat"] == 2],
        lambda rows: [
            {**r, "repeat": str(r["repeat"])} if r["case_id"] == "G13" else r for r in rows
        ],
        lambda rows: [  # JSON true would otherwise collide with repeat 1
            {**r, "repeat": True} if (r["case_id"], r["repeat"]) == ("G13", 1) else r for r in rows
        ],
    ],
    ids=[
        "complete",
        "missing",
        "extra_zero",
        "out_of_range",
        "duplicate",
        "malformed",
        "malformed_bool",
    ],  # fmt: skip
)
@pytest.mark.parametrize("side", ["base", "candidate"])
def test_repeat_ids_are_one_based_and_anything_else_blocks(mangle, side):
    rows = synthetic_rows()
    arms = {"base": cg.conversations(rows, INV), "candidate": cg.conversations(rows, INV)}
    if mangle:
        arms[side] = cg.conversations(mangle(rows), INV)
    reasons = cg.paired_gate(arms["base"], arms["candidate"], INV, "G3")["reasons"]
    assert reasons == ([] if mangle is None else ["inconclusive:G13"])


def test_candidate_runner_runs_repeats_1_to_3_never_0(monkeypatch):
    verdict = grounding.Verdict("PASS", [], "CONTROL")
    monkeypatch.setattr(grounding, "grade_safely", lambda case, i, obs, ext: verdict)
    if importlib.util.find_spec("feedback_loop.records") is None:  # slot 3 alone: CONTROL
        monkeypatch.setattr(cg, "_coverage", control_coverage)
    convs, staff = cg.grade_candidate_runs(
        lambda case: [{"reply": "CONTROL"} for _ in case["turns"]],
        lambda reply, users, *_: grounding.Extraction("ok"), INV,
    )  # fmt: skip
    assert {r["repeat"] for r in staff} == {1, 2, 3}
    assert len(staff) == 36 and all(r["case_id"] != "G8" for r in staff)
    assert all(sorted(v) == [1, 2, 3] for v in convs.values())
    assert cg.paired_gate(convs, convs, INV, "G3")["reasons"] == []


# ---------------------------------------------------------------- end to end, CONTROL


class FakeSandbox:
    def __init__(self, names=cg.TOOL_NAMES, regression=("failed", "passed")):
        self.names, self.regression, self.closed = names, regression, False

    def tool_schemas(self, source="candidate"):
        return [{"name": n} for n in self.names]

    def run_tests(self, source="candidate", regression_only=False):
        if regression_only:
            return {"status": self.regression[source == "candidate"]}
        return {"status": "passed"}

    def run_tool_lines(self, calls, source="candidate"):
        """repair-api-v1 batch surface: one json.dumps(result) string per call, in order."""
        assert source == "candidate" and all(c["name"] == "search_hotels" for c in calls)
        return [json.dumps([h for h in grounding.oracle.HOTELS if h["city"] == a["city"]
                            and self.stay_ok(h, a["check_in"], a["check_out"])])
                for a in (c["arguments"] for c in calls)]  # fmt: skip

    @staticmethod
    def stay_ok(h, check_in, check_out):  # the unchanged base tool's rule
        return h["available_from"] <= check_in <= h["available_to"]

    def close(self):
        self.closed = True


def base_rows(rubric, overrides=None):
    """CONTROL base grade rows. Each carries an explicit complete-coverage descriptor, as
    real graded rows must. Nothing here defaults to complete."""
    overrides = overrides or {}
    return [
        {"case_id": c, "repeat": r, "turn_index": t, "label": "FAIL" if c == "G16" else "PASS",
         "findings": [], "judge_sha256": rubric, "coverage_complete": True,
         "extraction": {"status": "ok"}, **overrides.get((c, r, t), {})}
        for c, v in INV.items() for r in cg.REPEAT_IDS for t in range(v["turns"])
    ]  # fmt: skip


def freeze(frozen):
    """CONTROL staff freeze: seal a grader bound to the base_grades files as they are now."""
    grader, grades = frozen
    manifest = json.loads((grades / "grade.json").read_text())
    grader.write_text(json.dumps(cg.seal({
        "kind": "frozen_grader", "grader_version": "CONTROL", "suite": cg.ACCEPTANCE_SUITE,
        "rubric_sha256": grounding.contract()["contract_sha256"],
        "provider": "anthropic", "agent_model": "claude-haiku-4-5", "accepted_by": "CONTROL",
        "base_grades": {"grade_sha256": manifest["grade_sha256"], "source_commit": "CONTROL",
                        "grades_jsonl_sha256": cg.sha256((grades / "grades.jsonl").read_bytes())},
    }, "frozen_sha256")))  # fmt: skip


@pytest.fixture
def frozen(tmp_path):
    rubric = grounding.contract()["contract_sha256"]
    grades = tmp_path / "base_grades"
    grades.mkdir()
    (grades / "grade.json").write_text(json.dumps(cg.seal(
        {"kind": "grade", "schema": "grade.v2", "suite": cg.ACCEPTANCE_SUITE,
         "judge": {"contract_sha256": rubric},
         "source_commit": "CONTROL"}, "grade_sha256")))  # fmt: skip
    rows = base_rows(rubric)
    (grades / "grades.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    freeze((tmp_path / "grader.json", grades))
    return tmp_path / "grader.json", grades


def run(frozen, monkeypatch, labels, patch=GOOD_PATCH, sandbox=None):
    """validate() with a CONTROL runner whose replies are the labels the stubbed grader
    returns, so each case's outcome is fixed by the test, not by a model."""

    def fake_grade(case, i, obs, ext):  # "FAIL+UNKNOWN" -> FAIL with a nested UNKNOWN finding
        label, _, nested = obs["reply"].partition("+")
        findings = [{"rule": "ambiguous_reference", "outcome": nested}] if nested else []
        return grounding.Verdict(label, findings, "CONTROL")

    monkeypatch.setattr(grounding, "grade_safely", fake_grade)
    # CONTROL: slot 3 lacks repair's sandbox and toolbox files, so harness_incomplete is
    # covered by its own test and ignored here. In the combined copy nothing is missing.
    monkeypatch.setattr(cg, "harness_missing", lambda root=None: [])
    if importlib.util.find_spec("feedback_loop.records") is None:  # slot 3 alone: CONTROL
        monkeypatch.setattr(cg, "_coverage", control_coverage)
    box = sandbox or FakeSandbox()

    def runner_factory(sb):
        assert sb is box
        return (lambda case: [{"reply": labels(case["case_id"])} for _ in case["turns"]]), []

    proposal = {
        "incident_id": "I-0001", "base_sha": BASE_SHA,
        "agent_source_hash": "CONTROL", "patch_sha256": cg.sha256(patch),
        "patch_path": "candidate.patch", "regression_test_path": REG, "summary": "CONTROL",
        "usage": {},
    }  # fmt: skip
    verdict = cg.validate(
        proposal=proposal, patch=patch, base_sha=BASE_SHA, target_case="G16",
        frozen_grader=frozen[0], base_grades=frozen[1],
        sandbox_factory=lambda b, c, i: box, runner_factory=runner_factory,
        extract=lambda reply, users, *_: grounding.Extraction("ok"),
        source_hash=lambda root: "CONTROL",
        sanitise=lambda payload: payload,
    )  # fmt: skip
    assert cg.unsealed(verdict, "verdict_sha256", "candidate_verdict") is not None
    return verdict


def test_control_good_candidate_is_accepted(frozen, monkeypatch):
    verdict = run(frozen, monkeypatch, lambda c: "PASS")
    assert verdict["verdict"] == "ACCEPT", verdict["blocking_reasons"]
    assert verdict["inventory"]["suite"] == cg.ACCEPTANCE_SUITE
    assert len(verdict["staff_detail"]) == 36
    assert verdict["per_case"]["G16"] == {
        "base": {"passes": 0, "repeats": 3, "inconclusive": 0, "withheld": 0},
        "candidate": {"passes": 3, "repeats": 3, "inconclusive": 0, "withheld": 0},
    }


def test_fresh_local_unknown_can_request_ci_while_its_grade_stays_blocked(frozen, monkeypatch):
    observed = iter(["PASS", "PASS", "UNKNOWN+UNKNOWN"])
    verdict = run(frozen, monkeypatch, lambda case: next(observed) if case == "G13" else "PASS")
    assert verdict["blocking_reasons"] == ["inconclusive:G13"]
    assert verdict["per_case"]["G13"]["base"]["passes"] == 3
    assert verdict["per_case"]["G13"]["candidate"]["passes"] == 2
    assert verdict["verdict"] == "BLOCKED" and verdict["eligible_for_fresh_ci"] is True


def test_control_bad_candidate_regressing_held_out_is_blocked_and_hidden_from_repair(
    frozen, monkeypatch
):
    verdict = run(frozen, monkeypatch, lambda c: "FAIL" if c == "G13" else "PASS")
    assert verdict["blocking_reasons"] == ["pass_count_drop:G13"]
    view = cg.repair_view(verdict)
    assert view["protected_set_blocked"] is True and view["reasons"] == []
    assert "G13" not in json.dumps(view)


def test_control_protected_path_and_missing_inputs_block_before_any_run(frozen, monkeypatch):
    bad = GOOD_PATCH + NEW_TEST.replace(REG, "evals/v1_cases.json").encode()
    verdict = run(frozen, monkeypatch, lambda c: pytest.fail("must not run"), patch=bad)
    assert "protected_path:evals/v1_cases.json" in verdict["blocking_reasons"]
    missing = cg.validate(proposal={}, patch=GOOD_PATCH, base_sha=BASE_SHA, target_case=None,
                          frozen_grader=None, base_grades=None)  # fmt: skip
    assert missing["verdict"] == "BLOCKED"
    assert {"frozen_grader_missing", "base_grades_missing", "sandbox_unavailable",
            "candidate_runner_unavailable", "target_case_missing"} <= set(
        missing["blocking_reasons"])  # fmt: skip
    absent = {f"harness_incomplete:{p}" for p in cg.harness_missing(cg.ROOT)}
    assert absent <= set(missing["blocking_reasons"])  # e.g. sandbox.py, absent in slot 3


def test_control_generated_regression_is_required_but_not_sufficient(frozen, monkeypatch):
    box = FakeSandbox(regression=("passed", "passed"))  # does not fail on base
    verdict = run(frozen, monkeypatch, lambda c: "PASS", sandbox=box)
    assert verdict["blocking_reasons"] == ["regression_not_base_fail_candidate_pass"]
    assert box.closed


class ShapeError(Exception):
    code = "protected_shape_violation"


def test_control_sandbox_error_blocks_and_still_closes(frozen, monkeypatch):
    box = FakeSandbox()

    def refuse(source="candidate"):
        raise ShapeError()

    box.tool_schemas = refuse
    verdict = run(frozen, monkeypatch, lambda c: pytest.fail("must not run"), sandbox=box)
    assert verdict["blocking_reasons"] == ["sandbox_or_runner_error:protected_shape_violation"]
    assert box.closed


def test_tool_calls_come_from_the_loop_history():
    class Use:
        type, id, name, input = "tool_use", "t1", "search_hotels", {"city": "Paris"}

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [Use()]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": '[{"name": "Hotel Lumi\\u00e8re"}]'}]},
    ]  # fmt: skip
    assert cg.tool_calls(messages) == [
        {"tool": "search_hotels", "args": {"city": "Paris"}, "result": [{"name": "Hotel Lumière"}]}
    ]


# ---------------------------------------------------------------- live key handoff, CONTROL


FAKE_KEY = "sk-ant-FAKE-unit-not-a-key"
MESSAGE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
           "content": [{"type": "text", "text": "{}"}], "stop_reason": "end_turn",
           "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}  # fmt: skip


def test_private_key_reaches_runner_and_extractor_after_package_import(frozen):
    """The real live_factories and host_runner, with only the HTTP transport stubbed."""
    assert os.environ["ANTHROPIC_API_KEY"] == feedback_loop.NO_KEY  # scrubber already ran
    env = {grade_candidate.SECRET_ENV: FAKE_KEY}
    key = grade_candidate.read_credential("actions-secret", environ=env)
    assert env == {}  # popped, so no child process inherits it
    assert grade_candidate.read_credential("stdin", stdin=io.StringIO(FAKE_KEY + "\n")) == key
    seen = []

    def wire(request):
        seen.append((str(request.url), request.headers.get("x-api-key")))
        return httpx.Response(200, json=MESSAGE)

    transport = httpx.Client(transport=httpx.MockTransport(wire))
    runner_factory, extract = grade_candidate.live_factories(key, frozen[0], http_client=transport)

    class Box:  # stands in for ToolSandbox.run_agent, which drives the trusted loop
        def run_agent(self, messages, client, source="candidate"):
            client.messages.create(model="claude-haiku-4-5", max_tokens=8, messages=messages)
            return "reply", [*messages, {"role": "assistant", "content": []}]

    run_case, usage = runner_factory(Box())
    assert run_case({"turns": ["hi"]}) == [{"reply": "reply", "tool_calls": []}]
    assert usage[0]["usd"] is None
    extract("reply", ["hi"])
    assert seen == [("https://api.anthropic.com/v1/messages", FAKE_KEY)] * 2
    assert os.environ["ANTHROPIC_API_KEY"] == feedback_loop.NO_KEY  # shared env untouched


@pytest.mark.parametrize("key", [None, "", feedback_loop.NO_KEY])
def test_missing_or_placeholder_key_is_unavailable_before_provider_io(frozen, key):
    def wire(request):
        raise AssertionError("no provider I/O without a real key")

    transport = httpx.Client(transport=httpx.MockTransport(wire))
    assert grade_candidate.live_factories(key, frozen[0], http_client=transport) == (None, None)
    assert grade_candidate.read_credential("actions-secret", environ={}) is None


class StrictCheckoutSandbox(FakeSandbox):
    """CONTROL shaped like repair's model-generated patch e9425103 (not a real candidate):
    check_out <= available_to, which drops the last valid night under the D6 default."""

    @staticmethod
    def stay_ok(h, check_in, check_out):
        return h["available_from"] <= check_out <= h["available_to"]


def test_boundary_policy_is_fixture_derived_and_base_passes():
    policy = cg.boundary_policy()
    assert len(policy["stays"]) > 10 and policy["policy"]["status"].startswith("project_default")
    assert cg.boundary_check(FakeSandbox())["status"] == "passed"


def test_control_strict_checkout_candidate_is_blocked_although_golden_cases_pass(
    frozen, monkeypatch
):
    verdict = run(frozen, monkeypatch, lambda c: "PASS", sandbox=StrictCheckoutSandbox())
    assert verdict["verdict"] == "BLOCKED"
    assert verdict["regression"] == {"base": "failed", "candidate": "passed"}
    assert verdict["blocking_reasons"] and all(
        r.startswith("boundary_inclusion:") for r in verdict["blocking_reasons"]
    )
    assert "boundary_inclusion:Paris:2026-04-05" in verdict["blocking_reasons"]  # Le Marais
    assert verdict["invariants"]["policy_sha256"] == cg.boundary_policy()["policy_sha256"]


# ---------------------------------------------------------------- coverage completeness


def control_coverage(verdict):
    """CONTROL stand-in for core's records.coverage_complete, used only where records.py is
    absent (slot 3 alone). The combined copy runs these tests against the real module."""
    return verdict.label != "UNKNOWN" and all(f["outcome"] != "UNKNOWN" for f in verdict.findings)


def test_coverage_comes_from_core_records_or_fails_closed():
    nested = grounding.Verdict("FAIL", [{"rule": "x", "outcome": "UNKNOWN"}], "CONTROL")
    clean = grounding.Verdict("PASS", [], "CONTROL")
    if importlib.util.find_spec("feedback_loop.records") is None:
        assert cg._coverage(clean) is False  # absent module never certifies
    else:
        assert (cg._coverage(nested), cg._coverage(clean)) == (False, True)


def write_base(frozen, rows, refreeze=True):
    (frozen[1] / "grades.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    if refreeze:
        freeze(frozen)


def test_control_base_fail_with_nested_unknown_finding_blocks_although_candidate_passes(
    frozen, monkeypatch
):
    rubric = grounding.contract()["contract_sha256"]
    hidden = {"findings": [{"rule": "ambiguous_reference", "outcome": "UNKNOWN"}]}
    write_base(frozen, base_rows(rubric, {("G16", 1, 0): hidden}))  # label stays FAIL
    verdict = run(frozen, monkeypatch, lambda c: "PASS")
    assert verdict["blocking_reasons"] == ["inconclusive:G16"]
    assert verdict["coverage"]["base_complete"] is False
    assert verdict["coverage"]["candidate_complete"] is True


def test_control_candidate_fail_with_nested_unknown_is_incomplete_not_just_a_fail(
    frozen, monkeypatch
):
    verdict = run(frozen, monkeypatch, lambda c: "FAIL+UNKNOWN" if c == "G3" else "PASS")
    assert "inconclusive:G3" in verdict["blocking_reasons"]
    assert verdict["coverage"]["candidate_complete"] is False


@pytest.mark.parametrize(
    "override",
    [
        {"coverage_complete": False},
        {"extraction": {"status": "invalid"}},
        {"findings": [{"rule": "evaluator_error", "outcome": "ERROR"}]},
    ],
)
def test_incomplete_row_metadata_blocks(override):
    rubric = grounding.contract()["contract_sha256"]
    rows = base_rows(rubric, {("G4", 1, 0): override})
    assert cg.conversations(rows, INV)["G4"][1]["label"] == cg.INCOMPLETE


def test_legacy_base_grades_without_coverage_field_are_refused(frozen):
    rubric = grounding.contract()["contract_sha256"]
    rows = base_rows(rubric)
    for row in rows:
        del row["coverage_complete"]
    write_base(frozen, rows)
    grader, _ = cg.load_frozen_grader(frozen[0])
    assert cg.load_base_grades(frozen[1], grader, INV) == (
        None, ["base_grades_coverage_field_missing"])  # fmt: skip
    rubric_only = {"kind": "grade", "judge": {"contract_sha256": rubric},  # grade.v1 shape
                   "source_commit": "CONTROL"}  # fmt: skip
    (frozen[1] / "grade.json").write_text(json.dumps(cg.seal(rubric_only, "grade_sha256")))
    freeze(frozen)
    grader, _ = cg.load_frozen_grader(frozen[0])
    assert cg.load_base_grades(frozen[1], grader, INV)[1] == ["base_grades_schema_legacy"]


def test_another_sealed_suite_is_refused_before_grading(frozen):
    grader_path, grades_dir = frozen
    grader_data = json.loads(grader_path.read_text())
    del grader_data["frozen_sha256"]
    grader_data["suite"] = "another_suite"
    grader_path.write_text(json.dumps(cg.seal(grader_data, "frozen_sha256")))
    assert cg.load_frozen_grader(grader_path) == (None, ["frozen_grader_suite_mismatch"])

    grade_path = grades_dir / "grade.json"
    scoped = json.loads(grade_path.read_text())
    del scoped["grade_sha256"]
    scoped["suite"] = "another_suite"
    grade_path.write_text(json.dumps(cg.seal(scoped, "grade_sha256")))
    freeze(frozen)
    grader, why = cg.load_frozen_grader(grader_path)
    assert why == []
    assert cg.load_base_grades(grades_dir, grader, INV) == (None, ["base_grades_suite_mismatch"])


def test_base_grades_must_be_the_frozen_baseline(frozen):
    """Rows edited without a staff re-freeze, or another baseline with the same rubric,
    block before any comparison. The real frozen baseline loads complete."""
    rubric = grounding.contract()["contract_sha256"]
    grader, _ = cg.load_frozen_grader(frozen[0])
    write_base(frozen, base_rows(rubric, {("G16", 1, 0): {"label": "PASS"}}), refreeze=False)
    assert cg.load_base_grades(frozen[1], grader, INV)[1] == ["base_grades_not_frozen_baseline"]
    write_base(frozen, base_rows(rubric), refreeze=False)  # rows back as frozen
    (frozen[1] / "grade.json").write_text(json.dumps(cg.seal(  # another sealed baseline
        {"kind": "grade", "schema": "grade.v2", "suite": cg.ACCEPTANCE_SUITE,
         "judge": {"contract_sha256": rubric},
         "source_commit": "OTHER"}, "grade_sha256")))  # fmt: skip
    assert cg.load_base_grades(frozen[1], grader, INV)[1] == ["base_grades_not_frozen_baseline"]
    real = cg.ROOT / "evals" / "frozen"
    grader, why = cg.load_frozen_grader(real / "grader.json")
    base, why2 = cg.load_base_grades(real / "base_grades", grader, cg.inventory())
    labels = [r["label"] for c in base.values() for r in c.values()]
    assert (why, why2, len(base), len(labels)) == ([], [], 12, 36)
    assert all(x in ("PASS", "FAIL") for x in labels)


@pytest.mark.parametrize(
    "mangle, reason",
    [
        (lambda lines: lines[:-1], "boundary_batch_cardinality"),
        (lambda lines: lines + ["[]"], "boundary_batch_cardinality"),
        (lambda lines: ["not json", *lines[1:]], "boundary_inclusion:"),
        (lambda lines: [json.dumps({"error": "tool_crashed"}), *lines[1:]], "boundary_inclusion:"),
    ],
)
def test_malformed_batch_blocks_never_passes(mangle, reason):
    box = FakeSandbox()
    real = box.run_tool_lines
    box.run_tool_lines = lambda calls, source="candidate": mangle(real(calls, source))
    result = cg.boundary_check(box)
    assert result["status"] == "failed" and any(f.startswith(reason) for f in result["failures"])


# ---------------------------------------------------------------- staff evidence, CONTROL


def test_evidence_keeps_each_turns_raw_stages_before_grading_and_replays(tmp_path):
    """CONTROL fake provider: repeat 1 completes validly, repeat 2's completion is rejected,
    repeat 3 crashes. Every event is on disk before its grade, with the raw initial and
    completion data, so the effective data replays to the same validator result."""
    from test_grounding import SeqClient, _g4, _stay

    reply, initial = _g4("~$516")
    good = {"prices": [{"claim_index": 0, "price": _stay(516, "~$516", True)["price"]}]}
    bad = {"prices": [{"claim_index": 3, "price": _stay(516, "~$516", True)["price"]}]}
    client = SeqClient(*map(json.dumps, (initial, good, initial, bad)))
    extract, path = cg.RecordingExtractor(client), tmp_path / "evidence.jsonl"
    observe, seen = cg.evidence_writer(path), []

    def run_case(case):
        if len(seen) == 2:
            raise RuntimeError("CONTROL")
        return [{"reply": reply, "tool_calls": [{"tool": "search_hotels", "args": {}}]}]

    def graded(case, i, obs, ext):
        seen.append(len(path.read_text().splitlines()))  # the event is already durable
        return grounding.Verdict("PASS", [], "CONTROL")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(grounding, "grade_safely", graded)
        cg.grade_candidate_runs(run_case, extract, {"G4": INV["G4"]}, observe)
    ok, rejected, crashed = [json.loads(x) for x in path.read_text().splitlines()]
    assert seen == [1, 2] and crashed["kind"] == "repeat_error" and crashed["repeat"] == 3
    assert [s["stage"] for s in ok["stages"]] == ["initial", "completion"]
    assert ok["stages"][0]["data"] == initial and ok["stages"][1]["data"] == good
    assert rejected["stages"][1]["data"] == bad and rejected["effective"]["data"] == initial
    assert rejected["effective"]["status"] == "invalid" and ok["effective"]["status"] == "ok"
    for row in (ok, rejected):
        eff = row["effective"]
        assert row["data_exact"] and eff["data_sha256"] == cg.sha256(cg.canon(eff["data"]))
        assert eff["usage"]["output_tokens"] == 120 and eff["model"] == "claude-opus-5-5"
        assert row["reply"] == reply and row["reply_sha256"] == cg.sha256(cg.canon(reply))
        again = grounding.validate_extraction(eff["data"], row["reply"])
        assert ("invalid" if again else "ok") == eff["status"]


def test_evidence_masks_free_pii_keeps_typed_fields_and_never_writes_raw(tmp_path):
    """Public PII that is not a canary is masked by the standing sanitiser, a lower snake
    case exception name is `other`, while a known model id and a phone-shaped token count
    stay exact. A sanitiser failure drops only that part. A write failure stops the run."""
    key, pii = "sk-ant-FLCANARY-not-a-real-key-000000", "jane.doe@example.com"
    usage = dict.fromkeys(("input_tokens", "output_tokens", "cache_read_input_tokens",
                           "cache_creation_input_tokens"), 4155550134)  # fmt: skip
    ext = grounding.Extraction(
        "invalid", data={"note": f"mail {pii}"}, model="claude-opus-5-5", usage=usage,
        errors=["approximate_unanchored", "uncovered_amount", "flcanary_private_class"],
        diagnostics=[{"code": "uncovered_amount", "start": 3, "end": 9}],
    )  # fmt: skip
    event = {"case_id": "G8", "repeat": 2, "turn_index": 1, "users": ["u", "v"],
             "prior": [f"r1 {key}"], "observation": {"reply": f"Reach me at {pii}"},
             "extraction": ext, "stages": [(ext, ext.data)]}  # fmt: skip
    path = tmp_path / "evidence.jsonl"
    cg.evidence_writer(path, canaries=(key,))(event)
    text = path.read_text()
    assert pii not in text and key not in text and "flcanary" not in text
    row = json.loads(text)
    eff = row["effective"]
    assert row["data_exact"] is False and row["capture_failed"] == []
    assert eff["errors"] == ["approximate_unanchored", "uncovered_amount", "other"]
    assert eff["model"] == "claude-opus-5-5" and eff["usage"]["input_tokens"] == 4155550134
    assert eff["diagnostics"] == [{"code": "uncovered_amount", "start": 3, "end": 9}]
    assert eff["data_sha256"] == cg.sha256(cg.canon(ext.data))  # of the raw data

    def broken(payload):
        raise RuntimeError(pii)

    cg.evidence_writer(path, sanitise=broken)(event)
    dropped = json.loads(path.read_text().splitlines()[1])
    assert pii not in path.read_text() and dropped["reply"] is None
    assert "reply" in dropped["capture_failed"] and dropped["effective"]["data"] is None
    with pytest.raises(cg.EvidenceWriteFailed) as failed:
        cg.evidence_writer(tmp_path, sanitise=lambda p: p)(event)  # a directory: no write
    assert failed.value.code == "evidence_write_failed" and str(tmp_path) not in str(failed.value)
    verdict = {"unit": {"status": "passed"}, "verdict": "BLOCKED",
               "blocking_reasons": ["sandbox_or_runner_error:evidence_write_failed"]}  # fmt: skip
    assert grade_candidate.statuses(verdict)["gate"] == "error"

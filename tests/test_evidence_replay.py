"""Cached-evidence regrade (scripts/evidence_replay.py) CONTROL tests.

A fake GitHub API, a local git repo standing in for the source candidate and synthetic
evidence lines in the recorder's own format stand in for a real trusted run. They prove the
replay gates and the zero-call guarantee, not grader accuracy.
"""

import copy
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import anthropic
import evidence_replay as er
import grade_candidate
import httpx
import pytest
import report_repair_proposal as rrp
from test_candidate_grade import BASE_SHA, FakeSandbox, frozen  # noqa: F401
from test_publisher import git

from feedback_loop import candidate_grade as cg
from feedback_loop import grounding

INV = cg.inventory()
RUN, NONCE = "47920150071", "8dae0ba897170e58"
RUN_URL = f"https://github.com/{rrp.REPO}/actions/runs/{RUN}"
OPUS = grounding.EXTRACTOR["model"]
EMPTY = {"claims": [], "combined_totals": [], "price_differences": [],
         "no_availability_statement": None, "clarifying_question": None}  # fmt: skip
USAGE = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0,
         "cache_creation_input_tokens": 0}  # fmt: skip
REG = "tests/regression/test_I_0001.py"


@pytest.fixture
def no_provider(monkeypatch):
    """Every provider path counts and fails. A replay must leave the count at 0."""
    calls = []

    def boom(*args, **kwargs):
        calls.append(1)
        raise AssertionError("provider call during replay")

    monkeypatch.setattr(anthropic.Anthropic, "__init__", boom)
    monkeypatch.setattr(httpx.Client, "send", boom)
    monkeypatch.setattr(grade_candidate, "live_factories", boom)
    monkeypatch.setattr(grounding.Extractor, "_request", boom)  # the real, uncached stage
    return calls


def line(case_id, repeat, turn, reply, prior, tool_calls=()):
    ext = grounding.Extraction("ok", data=copy.deepcopy(EMPTY), model=OPUS, usage=USAGE)
    stage = grounding.Extraction("ok", data=copy.deepcopy(EMPTY), model=OPUS, usage=USAGE)
    case = next(c for c in grounding.oracle.CASES["cases"] if c["case_id"] == case_id)
    event = {"case_id": case_id, "repeat": repeat, "turn_index": turn,
             "users": case["turns"][: turn + 1], "prior": prior,
             "observation": {"reply": reply, "tool_calls": list(tool_calls)},
             "extraction": ext, "stages": [(stage, copy.deepcopy(EMPTY))]}  # fmt: skip
    return cg.evidence_event(event, sanitise=lambda p: p)


def evidence(reply="PASS"):
    rows = []
    for c, v in INV.items():
        for r in cg.REPEAT_IDS:
            prior = []
            for t in range(v["turns"]):
                rows.append(line(c, r, t, reply, list(prior)))
                prior.append(reply)
    return rows


def dump(rows) -> bytes:
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()


@pytest.fixture
def source(tmp_path):
    """A repo with the source base (= current main here) and the source candidate commit."""
    root = tmp_path / "repo"
    root.mkdir()
    paths = [*er.EXECUTION_PATHS, *er.PROTOCOL, "agent/prompt.py"]
    tar = subprocess.run(["git", "-C", str(cg.ROOT), "archive", "HEAD", "--", *paths],
                         capture_output=True, check=True).stdout  # fmt: skip
    subprocess.run(["tar", "-x", "-C", str(root)], input=tar, check=True)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "main")
    base = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-q", "-b", "repair")
    (root / REG).parent.mkdir(parents=True, exist_ok=True)
    (root / REG).write_text("def test_control():\n    assert True\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "candidate")
    cand = git(root, "rev-parse", "HEAD")
    patch = subprocess.run(["git", "-C", str(root), "diff", "--binary", "--full-index", base,
                            cand], capture_output=True, check=True).stdout  # fmt: skip
    git(root, "checkout", "-q", base)  # current main checkout, clean
    return root, base, cand, patch


def source_verdict(base, patch):
    return cg.seal({
        "kind": "candidate_verdict", "grade_version": cg.GRADE_VERSION, "verdict": "BLOCKED",
        "blocking_reasons": ["inconclusive:G13"], "incident_id": "I-0001", "base_sha": base,
        "patch_sha256": cg.sha256(patch), "harness_sha256": "0" * 64,
        "cases_sha256": cg.CASES_SHA256, "frozen_grader": {"rubric_sha256": "old"},
        "inventory": {"suite": "demo_acceptance_v1", "repeats": 3, "cases": INV},
        "target_case": "G16",
        "unit": {"status": "passed"}, "regression": {"base": "failed", "candidate": "passed"},
        "invariants": {"status": "passed"}, "per_case": {}, "coverage": {},
        "usage": [{"model": "claude-haiku-4-5-20251001", "input_tokens": 1}], "staff_detail": [],
    }, "verdict_sha256")  # fmt: skip


def artifact(verdict, raw_evidence):
    buf, d = io.BytesIO(), verdict["verdict_sha256"]
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{d}.evidence.jsonl", raw_evidence)
        z.writestr(f"{d}.json", json.dumps(verdict))
        z.writestr(f"{d}.repair.json", json.dumps(cg.repair_view(verdict)))
    return buf.getvalue()


def fake_api(base, cand, zip_bytes, **over):
    run = {"id": int(RUN), "workflow_id": rrp.WORKFLOW_ID, "path": rrp.WORKFLOW_PATH,
           "repository": {"full_name": rrp.REPO}, "event": "workflow_dispatch",
           "head_branch": "main", "status": "completed", "conclusion": "success",
           "display_title": f"feedback-loop I-0001 {NONCE}", "head_sha": base}  # fmt: skip
    bot = {"login": rrp.BOT}
    routes = {
        f"actions/runs/{RUN}": run,
        f"actions/runs/{RUN}/artifacts?per_page=100": {"artifacts": [
            {"id": 7, "name": f"staff-verdict-I-0001-{NONCE}", "expired": False,
             "size_in_bytes": len(zip_bytes), "digest": "sha256:" + cg.sha256(zip_bytes)}]},
        "actions/artifacts/7/zip": zip_bytes,
        f"compare/{base}...{base}": {"status": "identical"},
        f"commits/{cand}/statuses?per_page=100": [
            {"context": "feedback-loop/unit", "state": "success", "creator": bot,
             "target_url": RUN_URL},
            {"context": "feedback-loop/v1-gate", "state": "error", "creator": bot,
             "target_url": RUN_URL}],
    }  # fmt: skip
    routes.update(over)
    seen = []

    def api(path, raw=False):
        seen.append(path)
        return routes[path.removeprefix(f"repos/{rrp.REPO}/")]

    api.seen = seen
    return api


def prepare(source, tmp_path, rows=None, patch=None, api=None, **over):
    root, base, cand, src_patch = source
    rows = evidence() if rows is None else rows
    verdict = source_verdict(base, src_patch)
    zip_bytes = artifact(verdict, dump(rows))
    api = api or fake_api(base, cand, zip_bytes, **over)

    def fetch(dst, sha):
        subprocess.run(["git", "clone", "-q", str(root), str(dst)], check=True)
        return True

    out = er.prepare(run_id=RUN, source_sha=cand, incident="I-0001", target_case="G16",
                     base_sha=base, patch=src_patch if patch is None else patch,
                     expected_states=grade_candidate.statuses, api=api, fetch=fetch,
                     current=root, workdir=Path(tempfile.mkdtemp(dir=tmp_path)))  # fmt: skip
    return out, zip_bytes, verdict


def regrade(frozen, monkeypatch, replay, patch):  # noqa: F811
    """validate() exactly as the CLI calls it in replay mode, with the CONTROL sandbox and
    a label table keyed by the replayed reply, as in test_candidate_grade.run."""
    monkeypatch.setattr(
        grounding,
        "grade_safely",
        lambda case, i, obs, ext: grounding.Verdict(obs["reply"], [], "CONTROL"),
    )
    monkeypatch.setattr(cg, "harness_missing", lambda root=None: [])
    proposal = {"incident_id": "I-0001", "base_sha": BASE_SHA, "agent_source_hash": "CONTROL",
                "patch_sha256": cg.sha256(patch), "patch_path": "p", "regression_test_path": REG,
                "summary": "CONTROL", "usage": {}}  # fmt: skip
    return cg.validate(
        proposal=proposal, patch=patch, base_sha=BASE_SHA, target_case="G16",
        frozen_grader=frozen[0], base_grades=frozen[1],
        sandbox_factory=lambda b, c, i: FakeSandbox(),
        runner_factory=replay["runner_factory"], extract=replay["extract"],
        source_hash=lambda root: "CONTROL", sanitise=lambda p: p, replay=replay)  # fmt: skip


def test_replay_regrades_the_same_turns_with_zero_calls_and_records_provenance(
    source,
    tmp_path,
    frozen,  # noqa: F811
    monkeypatch,
    no_provider,
):
    out, zip_bytes, src_verdict = prepare(source, tmp_path)
    assert out["reasons"] == [] and out["runner_factory"] is not None
    before = (cg.sha256(zip_bytes), copy.deepcopy(src_verdict))
    verdict = regrade(frozen, monkeypatch, out, source[3])
    assert verdict["verdict"] == "ACCEPT", verdict["blocking_reasons"]
    assert verdict["mode"] == "cached_evidence" and verdict["usage"] == []
    p = verdict["provenance"]
    assert p["source_run_id"] == RUN and p["source_candidate_sha"] == source[2]
    assert p["source_verdict_sha256"] == src_verdict["verdict_sha256"]
    assert p["source_agent_usage"] == src_verdict["usage"] and p["new_model_calls"] == 0
    assert p["evidence_turns"] == 36 and p["revalidation_status_changes"] == []
    assert len(p["source_extractor_receipts"]) == 36 and p["restored_replies"] == []
    assert grade_candidate.statuses(verdict) == {"unit": "success", "gate": "success"}
    assert no_provider == [] and (cg.sha256(zip_bytes), src_verdict) == before
    # A fresh verdict keeps its exact shape: no mode or provenance key.
    assert "mode" not in cg.validate(
        proposal={}, patch=b"", base_sha=BASE_SHA, target_case=None, frozen_grader=None,
        base_grades=None)  # fmt: skip


def test_masked_public_reply_is_restored_only_on_a_unique_exact_hash():
    raw = "Fly ANA there and ANA back."
    masked = "Fly <PERSON> there and <PERSON> back."
    restored, tried = er.restore_reply(masked, er._h(raw), [])
    assert restored == raw and tried > 1000
    private = "Fly Zorblax there."
    assert er.restore_reply("Fly <PERSON> there.", er._h(private), [])[0] is None
    assert er.restore_reply("<A> <B> <C>", er._h("x"), [])[0] is None  # too many holes


def test_restored_row_is_accepted_and_reported(source, tmp_path, no_provider):
    rows = evidence()
    g10 = next(i for i, r in enumerate(rows) if r["case_id"] == "G10" and r["repeat"] == 2)
    raw = "PASS on ANA"
    rows[g10] = line("G10", 2, 0, raw, [])
    rows[g10].update(reply="PASS on <PERSON>", data_exact=False)
    if INV["G10"]["turns"] > 1:  # a later turn's context holds the raw reply
        rows[g10 + 1] = line("G10", 2, 1, "PASS", [raw])
    out, _, _ = prepare(source, tmp_path, rows=rows)
    assert out["reasons"] == [], out["reasons"]
    assert [(r["case_id"], r["repeat"]) for r in out["provenance"]["restored_replies"]] == [
        ("G10", 2)]  # fmt: skip
    assert no_provider == []


def tamper_reply(rows):
    rows[0]["reply"] = "FAIL"


def tamper_effective(rows):
    rows[0]["effective"]["data"]["claims"] = [{}]


def private_mask(rows):
    rows[0] = line(rows[0]["case_id"], 1, 0, "PASS Zorblax", [])
    rows[0].update(reply="PASS <PERSON>", data_exact=False)


@pytest.mark.parametrize("mangle, reason", [
    (lambda rows: rows.pop(), "replay_evidence_incomplete_inventory"),
    (lambda rows: rows.append(rows[0]), "replay_evidence_duplicate_turn"),
    (tamper_reply, "replay_evidence_unrecoverable"),
    (tamper_effective, "replay_evidence_hash_mismatch"),
    (private_mask, "replay_evidence_unrecoverable"),
    (lambda rows: rows[0].pop("capture_failed"), "replay_evidence_line_not_a_turn"),
])  # fmt: skip
def test_tampered_or_incomplete_evidence_blocks_with_zero_calls(
    source,
    tmp_path,
    frozen,  # noqa: F811
    monkeypatch,
    no_provider,
    mangle,
    reason,
):
    rows = evidence()
    mangle(rows)
    out, _, _ = prepare(source, tmp_path, rows=rows)
    assert any(r.startswith(reason) for r in out["reasons"]), out["reasons"]
    assert out["runner_factory"] is None and out["extract"] is None
    verdict = regrade(frozen, monkeypatch, out, source[3])
    assert verdict["verdict"] == "BLOCKED" and verdict["mode"] == "cached_evidence"
    assert grade_candidate.statuses(verdict)["gate"] == "error"
    assert no_provider == []


@pytest.mark.parametrize("over, reason", [
    ({"commits/{cand}/statuses?per_page=100": []}, "replay_source_status_unbound"),
    ({"compare/{base}...{base}": {"status": "diverged"}}, "replay_source_head_not_on_current_main"),
    ({"actions/runs/{run}": "wrong_branch"}, "replay_run_not_on_main"),
    ({"actions/runs/{run}/artifacts?per_page=100": "bad_digest"},
     "replay_artifact_digest_mismatch"),
])  # fmt: skip
def test_untrusted_source_identity_blocks(source, tmp_path, no_provider, over, reason):
    root, base, cand, patch = source
    zip_bytes = artifact(source_verdict(base, patch), dump(evidence()))
    api = fake_api(base, cand, zip_bytes)
    ((key, value),) = over.items()
    key = key.format(cand=cand, base=base, run=RUN)
    path = f"repos/{rrp.REPO}/{key}"
    good = api(path)
    if value == "wrong_branch":
        value = {**good, "head_branch": "repair/I-0001"}
    elif value == "bad_digest":
        value = {"artifacts": [{**good["artifacts"][0], "digest": "sha256:" + "0" * 64}]}
    out, _, _ = prepare(source, tmp_path, api=fake_api(base, cand, zip_bytes, **{key: value}))
    assert any(r.startswith(reason) for r in out["reasons"]), out["reasons"]
    assert out["runner_factory"] is None and no_provider == []


def test_a_different_current_patch_or_changed_model_protocol_blocks(source, tmp_path):
    root, base, cand, patch = source
    out, _, _ = prepare(source, tmp_path, patch=patch + b"\n")
    assert "replay_current_patch_differs" in out["reasons"]
    grounding_py = root / "feedback_loop" / "grounding.py"
    grounding_py.write_text(grounding_py.read_text().replace(
        "You extract factual claims", "You extract claims"))  # fmt: skip
    git(root, "commit", "-qam", "prompt edit on main")
    moved = git(root, "rev-parse", "HEAD")
    out, _, _ = prepare((root, base, cand, patch), tmp_path)
    # prepare() passes the source base as current main, so the moved checkout is refused
    assert "replay_current_checkout_not_main" in out["reasons"]
    reasons = er.code_reasons(root, base, root, moved)
    assert reasons == ["replay_model_protocol_changed"]


def test_a_stage_the_current_kernel_would_request_but_was_never_recorded_blocks(
    tmp_path, no_provider
):
    """A completion the current kernel would call is never sampled: replay is incompatible."""
    from test_grounding import _g4, _stay

    reply, initial = _g4("~$516")
    good = {"prices": [{"claim_index": 0, "price": _stay(516, "~$516", True)["price"]}]}
    case = next(c for c in grounding.oracle.CASES["cases"] if c["case_id"] == "G4")
    ok_stage = grounding.Extraction("ok", data=good, model=OPUS, usage=USAGE)
    init_stage = grounding.Extraction("invalid", data=initial, model=OPUS, usage=USAGE)
    merged, errors = grounding.merge_completion(
        initial, good, reply, grounding.completion_eligible(init_stage, reply)
    )
    assert errors == []
    event = {"case_id": "G4", "repeat": 1, "turn_index": 0, "users": case["turns"][:1],
             "prior": [], "observation": {"reply": reply, "tool_calls": []},
             "extraction": grounding.Extraction("ok", data=merged, model=OPUS),
             "stages": [(init_stage, initial), (ok_stage, good)]}  # fmt: skip
    row = cg.evidence_event(event, sanitise=lambda p: p)
    inv = {"G4": {**INV["G4"]}}
    full = [row] + [cg.evidence_event({**event, "repeat": r}, sanitise=lambda p: p)
                    for r in (2, 3)]  # fmt: skip
    reasons, rows, _ = er.verify_evidence(dump(full), inv)
    assert reasons == []
    factory, extract = er.cached_factories(rows)
    run_case, usage = factory(None)
    obs = run_case(case)
    result = extract(obs[0]["reply"], case["turns"][:1], [])
    assert result.status == "ok" and er._h(result.data) == row["effective"]["data_sha256"]
    truncated = {**row, "stages": row["stages"][:1]}
    _, rows, _ = er.verify_evidence(dump([truncated] + full[1:]), inv)
    factory, extract = er.cached_factories(rows)
    obs = factory(None)[0](case)
    with pytest.raises(er.ReplayIncompatible, match="replay_extraction_path_changed"):
        extract(obs[0]["reply"], case["turns"][:1], [])
    assert usage == [] and no_provider == []


def test_a_source_rejected_completion_never_becomes_newly_accepted(tmp_path, no_provider):
    """Counterexample: the source kernel rejected this completion (effective invalid, the
    initial data). The current kernel would accept the same recorded answer, whose request
    content is kernel-derived and was never recorded, so the replay must block, not flip."""
    from test_grounding import _g4, _stay

    reply, initial = _g4("~$516")
    good = {"prices": [{"claim_index": 0, "price": _stay(516, "~$516", True)["price"]}]}
    case = next(c for c in grounding.oracle.CASES["cases"] if c["case_id"] == "G4")
    init_stage = grounding.Extraction("invalid", data=initial, model=OPUS, usage=USAGE)
    ok_stage = grounding.Extraction("ok", data=good, model=OPUS, usage=USAGE)
    rejected = grounding.Extraction("invalid", data=initial, model=OPUS, usage=USAGE,
                                    errors=["uncovered_amount", "completion_rejected"])  # fmt: skip
    rows = [cg.evidence_event({"case_id": "G4", "repeat": r, "turn_index": 0,
                               "users": case["turns"][:1], "prior": [],
                               "observation": {"reply": reply, "tool_calls": []},
                               "extraction": rejected,
                               "stages": [(init_stage, initial), (ok_stage, good)]},
                              sanitise=lambda p: p) for r in cg.REPEAT_IDS]  # fmt: skip
    reasons, cached, _ = er.verify_evidence(dump(rows), {"G4": INV["G4"]})
    assert reasons == [] and rows[0]["effective"]["status"] == "invalid"
    factory, extract = er.cached_factories(cached)
    run_case, usage = factory(None)
    obs = run_case(case)
    with pytest.raises(er.ReplayIncompatible, match="replay_completion_status_changed"):
        extract(obs[0]["reply"], case["turns"][:1], [])
    assert extract.changed == [] and usage == [] and no_provider == []


def test_cli_replay_inputs_go_together_and_a_refused_replay_is_an_error_verdict(
    tmp_path, monkeypatch, no_provider
):
    patch = tmp_path / "p.patch"
    patch.write_bytes(b"")
    argv = ["--patch", str(patch), "--base-sha", BASE_SHA, "--target-case", "G16",
            "--ci-identity", "I-0001", "--out", str(tmp_path / "out")]  # fmt: skip
    for extra in (["--replay-run-id", RUN], ["--source-candidate-sha", "a" * 40],
                  ["--replay-run-id", RUN, "--source-candidate-sha", "a" * 40,
                   "--live", "stdin"]):  # fmt: skip
        with pytest.raises(SystemExit) as exc:
            grade_candidate.main(argv + extra)
        assert exc.value.code == 2
    seen = {}

    def refused(**kwargs):
        seen.update(kwargs)
        return {"reasons": ["replay_artifact_missing_or_ambiguous"], "runner_factory": None,
                "extract": None, "provenance": {"mode": er.MODE, "new_model_calls": 0}}  # fmt: skip

    monkeypatch.setattr(er, "prepare", refused)
    gh_out = tmp_path / "gh_output"
    code = grade_candidate.main(argv + ["--replay-run-id", RUN, "--source-candidate-sha",
                                        "a" * 40, "--github-output", str(gh_out)])  # fmt: skip
    (graded,) = [json.loads(f.read_text()) for f in (tmp_path / "out").glob("*[0-9a-f].json")]
    assert code == 1 and graded["mode"] == "cached_evidence" and graded["usage"] == []
    assert "replay_artifact_missing_or_ambiguous" in graded["blocking_reasons"]
    assert "gate=error" in gh_out.read_text() and seen["run_id"] == RUN
    assert not list((tmp_path / "out").glob("*.evidence.jsonl")) and no_provider == []


def test_cli_replay_source_failure_is_a_recorded_error_never_a_crash(tmp_path, monkeypatch):
    patch = tmp_path / "p.patch"
    patch.write_bytes(b"")

    def unreachable(**kwargs):
        raise subprocess.CalledProcessError(1, ["gh", "api"])

    monkeypatch.setattr(er, "prepare", unreachable)
    code = grade_candidate.main(["--patch", str(patch), "--base-sha", BASE_SHA,
                                 "--target-case", "G16", "--ci-identity", "I-0001",
                                 "--out", str(tmp_path / "out"), "--replay-run-id", RUN,
                                 "--source-candidate-sha", "a" * 40])  # fmt: skip
    (graded,) = [json.loads(f.read_text()) for f in (tmp_path / "out").glob("*[0-9a-f].json")]
    assert code == 1 and "replay_source_unreadable" in graded["blocking_reasons"]
    assert grade_candidate.statuses(graded)["gate"] == "error"

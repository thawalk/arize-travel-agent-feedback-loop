"""Trusted candidate grader, `candidate_grade.v1` (plan D5, D6, D10 as amended by the audit).

Trusted host code. It never imports or executes candidate Python, and it reads the
candidate prompt only as one literal assignment. Candidate tools and every candidate or
generated test run only through the repair owner's `feedback_loop.sandbox.ToolSandbox`
(integration contract v1), which is injected here so this module never duplicates the
Docker harness. The host may run the immutable original `agent.loop` with the host
provider client, the literal candidate prompt and candidate tool schemas and results
taken from the sandbox.

`validate(...)` returns one versioned verdict. It is ACCEPT only when every check below
passes, and every missing input is a blocking reason, never a pass:
- proposal identity (incident, base SHA, agent source hash, patch hash, regression path),
- patch gate (only the three allowed paths, no renames, deletions, symlinks, mode changes
  or binary hunks) and a tree gate (every other path byte-identical to base),
- literal prompt shape and the same four tool names, exported inside the sandbox,
- sandbox unit tests, plus the generated regression test failing on base and passing on
  the candidate (supporting evidence only, never the sole authority),
- a staff-accepted frozen grader whose rubric hash matches the current grounding contract,
- immutable base grades for the active demo acceptance suite (12 cases x 3 repeats),
- candidate grades for the same inventory, then the paired per-case gate: any pass-count
  drop (2/3 -> 0/3 included), any UNKNOWN, error or missing repeat on either side, any
  extra case and any new withheld-answer (refusal) finding blocks, and the incident's
  target case must reach 3/3.
Full held-out detail is a staff artifact. `repair_view` gives repair DEV detail plus one
coarse protected-set signal.
"""

import ast
import copy
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from feedback_loop import grounding

ROOT = Path(__file__).resolve().parent.parent
GRADE_VERSION = "candidate_grade.v3"  # v3 binds the 12-case demo acceptance suite.
ACCEPTANCE_SUITE = "demo_acceptance_v1"
ACCEPTANCE_CASES = frozenset(
    {
        "G16",
        "G3",
        "G4",
        "C-H1",
        "C-H4",
        "G10",
        "G17",
        "G13",
        "C-H2",
        "C-H3",
        "G12",
        "G1",
    }
)
REPEATS = 3
# One-based, as scripts/v1_baseline.py numbers them. Turn indices stay zero-based.
REPEAT_IDS = tuple(range(1, REPEATS + 1))
# Pin the full catalogue. G8 remains available as a standalone multi-turn scenario.
CASES_SHA256 = "077bd608befb4ba12e9e8c2e98371fef62f9d4a2052e47664f5287cd4d632249"
TOOL_NAMES = ("search_flights", "search_hotels", "get_weather", "create_itinerary")
ALLOWED_AGENT_PATHS = ("agent/tools.py", "agent/prompt.py")
HARNESS_FILES = (  # what decides a verdict, hashed into every result. Missing ones block.
    "feedback_loop/__init__.py",
    "feedback_loop/candidate_grade.py",
    "feedback_loop/sandbox.py",
    "harness/toolbox/Dockerfile",
    "harness/toolbox/.dockerignore",
    "harness/toolbox/tool_server.py",
    "harness/toolbox/test_agent_contract.py",
    "scripts/grade_candidate.py",
    "scripts/evidence_replay.py",  # cached-evidence mode, and the two modules it reuses
    "scripts/report_repair_proposal.py",
    "feedback_loop/publisher.py",
    "feedback_loop/grounding.py",
    "feedback_loop/oracle.py",
    "feedback_loop/records.py",
    "feedback_loop/privacy.py",
    "agent/loop.py",
    "agent/config.py",
    "evals/v1_cases.json",
    "data/hotels.json",
    "data/flights.json",
    "data/weather.json",
)
CONCLUSIVE = (grounding.PASS, grounding.FAIL, grounding.NOT_APPLICABLE)
INCOMPLETE = "INCOMPLETE"
# A top-level label alone is not full evaluation: an anchored FAIL can hide UNKNOWN findings.
COVERAGE_RULE = (
    "coverage.v1: every graded turn row has coverage_complete is True, extraction.status "
    "is ok, and every finding outcome is FAIL or INFO. Anything else, or an absent field, "
    "makes the repeat INCOMPLETE, which blocks on either side."
)
COMPLETE_OUTCOMES = ("FAIL", "INFO")
WITHHELD_RULE = "supported_answer_withheld"
MAX_LLM_CALLS = 8  # same per-turn bound as the baseline capture
_INCIDENT = re.compile(r"I-(\d{4})")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def canon(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def seal(body: dict, field: str) -> dict:
    return {**body, field: sha256(canon(body))}


def unsealed(saved: dict, field: str, kind: str) -> dict | None:
    """The body of a sealed record, or None when the kind or the seal does not verify."""
    body = {k: v for k, v in saved.items() if k != field}
    if saved.get("kind") != kind or saved.get(field) != sha256(canon(body)):
        return None
    return body


def regression_path(incident_id: str) -> str:
    m = _INCIDENT.fullmatch(incident_id or "")
    if not m:
        raise ValueError("incident_id must look like I-0001")
    return f"tests/regression/test_I_{m.group(1)}.py"


def harness_missing(root: Path = ROOT) -> list[str]:
    return [p for p in HARNESS_FILES if not (root / p).is_file() or (root / p).is_symlink()]


def harness_sha256(root: Path = ROOT) -> str:
    """Identity of every trusted file. A missing file hashes as None, and validate blocks."""
    files = {p: sha256((root / p).read_bytes()) if (root / p).is_file() else None
             for p in HARNESS_FILES}  # fmt: skip
    return sha256(canon(files))


def repair_source_hash():
    """The repair owner's agent_source_hash helper (trusted host code), or None."""
    try:
        from feedback_loop.sandbox import agent_source_hash
    except ImportError:
        return None
    return agent_source_hash


def inventory(root: Path = ROOT) -> dict:
    """Required cases for fresh execution, replay and the strict per-case acceptance gate."""
    raw = (root / "evals" / "v1_cases.json").read_bytes()
    if sha256(raw) != CASES_SHA256:
        return {}
    cases = json.loads(raw)["cases"]
    selected = {
        c["case_id"]: {"split": c["split"], "turns": len(c["turns"])}
        for c in cases
        if c["case_id"] in ACCEPTANCE_CASES
    }
    return selected if selected.keys() == ACCEPTANCE_CASES else {}


# ---------------------------------------------------------------- patch and tree gates


def patch_paths(patch: str, incident_id: str) -> list[str]:
    """Blocking reasons for a unified diff, plain or `git diff` style, using git's own
    parser (`git apply --numstat --summary`). Empty list means the shape is allowed."""
    allowed = {*ALLOWED_AGENT_PATHS, regression_path(incident_id)}
    if not patch.strip():
        return ["patch_empty"]
    with tempfile.TemporaryDirectory() as tmp:  # no repo, no config, nothing applied
        stat = subprocess.run(["git", "apply", "--numstat", "--summary", "-"], cwd=tmp,
                              input=patch.encode(), capture_output=True, check=False)  # fmt: skip
    if stat.returncode != 0:
        return ["patch_unparsable"]
    reasons, touched = [], set()
    for line in stat.stdout.decode().splitlines():
        parts = line.split("\t")
        if len(parts) == 3:  # numstat: added, deleted, path
            if parts[0] == "-":
                reasons.append("patch_binary")
            if " => " in parts[2]:
                reasons.append("patch_rename_or_copy")
            touched.add(parts[2])
        elif line.startswith(" create "):  # plain diffs carry no mode, git makes 0644
            if line.startswith(" create mode ") and not line.startswith(" create mode 100644 "):
                reasons.append("patch_non_regular_file")
        elif line.strip():  # delete, mode change, rename, copy, anything else
            reasons.append("patch_mode_change_rename_or_deletion")
    if not touched:
        reasons.append("patch_no_files")
    reasons += [f"protected_path:{p}" for p in sorted(touched - allowed)]
    return sorted(set(reasons))


def apply_patch(base_root: Path, base_sha: str, patch: bytes, into: Path) -> list[str]:
    """Materialise base_sha plus the patch in `into` with git only (no candidate code runs)."""
    run = {"capture_output": True, "check": False}
    export = subprocess.run(
        ["git", "-C", str(base_root), "archive", "--format=tar", base_sha], **run
    )
    if export.returncode != 0:
        return ["base_sha_not_found"]
    untar = subprocess.run(["tar", "-x", "-C", str(into)], input=export.stdout, **run)
    if untar.returncode != 0:
        return ["base_extract_failed"]
    if not patch:
        return []
    applied = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], cwd=into,
                             input=patch, **run)  # fmt: skip
    return [] if applied.returncode == 0 else ["patch_does_not_apply"]


def tree_gate(base: Path, candidate: Path, incident_id: str) -> list[str]:
    """Every path outside the allowed three must be byte-identical, and no symlinks."""
    allowed = {*ALLOWED_AGENT_PATHS, regression_path(incident_id)}

    def files(root):
        out = {}
        for p in root.rglob("*"):
            rel = str(p.relative_to(root))
            if ".git" in p.relative_to(root).parts or "__pycache__" in p.parts:
                continue
            if p.is_symlink():
                out[rel] = "symlink"
            elif p.is_file():
                out[rel] = (sha256(p.read_bytes()), p.stat().st_mode & 0o777)
        return out

    b, c = files(base), files(candidate)
    reasons = [f"symlink:{p}" for p, v in c.items() if v == "symlink"]
    for p in sorted(set(b) | set(c)):
        if p not in allowed and b.get(p) != c.get(p):
            reasons.append(f"protected_path:{p}")
    for p in allowed & set(c):
        if c[p] != "symlink" and c[p][1] & 0o111:
            reasons.append(f"executable:{p}")
    if regression_path(incident_id) not in c:
        reasons.append("regression_test_missing")
    return sorted(set(reasons))


def literal_prompt(source: str) -> str | None:
    """SYSTEM_PROMPT from exactly one literal string assignment, else None. Never executed."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
        return None
    node = tree.body[0]
    if [getattr(t, "id", None) for t in node.targets] != ["SYSTEM_PROMPT"]:
        return None
    if not isinstance(node.value, ast.Constant) or not isinstance(node.value.value, str):
        return None
    return node.value.value


# ---------------------------------------------------------------- tool-boundary invariant

# Required trusted CONTROL outside the frozen benchmark. The acceptance cases give the same truth
# under either reading of available_to, so a candidate that also drops the last valid
# night (check_out <= available_to) would pass them all. This invariant fails it.
# PROJECT DEFAULT convention (plan D6), not customer-confirmed, and not a human label.
BOUNDARY_POLICY = {
    "id": "hotel_boundary_inclusion.v1",
    "status": "project_default_not_customer_confirmed",
    "convention": grounding.oracle.HOTEL_CONVENTION,
    "rule": "for each fixture hotel, one-night stays starting on available_from and on "
    "available_to: every hotel oracle.hotel_truth includes must be in candidate "
    "search_hotels results",
}


def boundary_stays() -> list[dict]:
    """Fixture-derived one-night boundary stays with their oracle truth (names)."""
    stays = {}
    for h in grounding.oracle.HOTELS:
        for day in (h["available_from"], h["available_to"]):
            start = dt.date.fromisoformat(day)
            args = {"city": h["city"], "check_in": day,
                    "check_out": (start + dt.timedelta(days=1)).isoformat()}  # fmt: skip
            truth = sorted(r["name"] for r in grounding.oracle.hotel_truth(**args))
            stays[canon(args)] = {"args": args, "truth": truth}
    return [stays[k] for k in sorted(stays)]


def boundary_policy() -> dict:
    body = {"policy": BOUNDARY_POLICY, "stays": boundary_stays()}
    return {**body, "policy_sha256": sha256(canon(body))}


def boundary_check(sandbox, source: str = "candidate") -> dict:
    """All boundary stays through `source`'s search_hotels in ONE sandbox container, via
    repair-api-v1 `ToolSandbox.run_tool_lines` (one `json.dumps(result)` string per call,
    in call order). Wrong cardinality, a non-string line or unparsable JSON fails every
    stay it touches, so a broken batch can only block, never pass."""
    policy = boundary_policy()
    calls = [{"name": "search_hotels", "arguments": stay["args"]} for stay in policy["stays"]]
    lines = sandbox.run_tool_lines(calls, source=source)
    failures = []
    if not isinstance(lines, list) or len(lines) != len(calls):
        failures.append("boundary_batch_cardinality")
        lines = []
    for i, stay in enumerate(policy["stays"]):
        try:
            result = json.loads(lines[i])
        except (IndexError, TypeError, ValueError):
            result = None
        offered = {r.get("name") for r in result if isinstance(r, dict)} if isinstance(
            result, list) else set()  # fmt: skip
        if not isinstance(result, list) or set(stay["truth"]) - offered:
            a = stay["args"]
            failures.append(f"boundary_inclusion:{a['city']}:{a['check_in']}")
    return {"source": source, "policy_sha256": policy["policy_sha256"], "policy": BOUNDARY_POLICY,
            "stays": len(policy["stays"]), "status": "failed" if failures else "passed",
            "failures": failures}  # fmt: skip


# ---------------------------------------------------------------- grades and the gate


def load_frozen_grader(path: Path | None) -> tuple[dict | None, list[str]]:
    """A staff-accepted grader record. Missing or unsealed blocks, it never defaults."""
    if path is None or not path.exists():
        return None, ["frozen_grader_missing"]
    body = unsealed(json.loads(path.read_text()), "frozen_sha256", "frozen_grader")
    if body is None:
        return None, ["frozen_grader_seal_invalid"]
    need = ("grader_version", "rubric_sha256", "provider", "agent_model", "accepted_by")
    bound = body.get("base_grades")
    if any(not body.get(k) for k in need) or not isinstance(bound, dict) or any(
            not bound.get(k) for k in BASE_GRADE_BINDING):  # fmt: skip
        return None, ["frozen_grader_incomplete"]
    if body.get("suite") != ACCEPTANCE_SUITE:
        return None, ["frozen_grader_suite_mismatch"]
    if body["rubric_sha256"] != grounding.contract()["contract_sha256"]:
        return None, ["rubric_drift"]
    return body, []


BASE_GRADE_SCHEMA = "grade.v2"  # core's records.py rows; grade.v1 has no coverage field
# The frozen grader names its one baseline: the sealed manifest and the exact grades.jsonl
# bytes. Rows are never trusted on their own say-so, and nothing is compared until all match.
BASE_GRADE_BINDING = ("grade_sha256", "source_commit", "grades_jsonl_sha256")
BASE_GRADE_FILES = ("grade.json", "grades.jsonl")


def _coverage(verdict) -> bool:
    """Core's shared rule (feedback_loop.records.coverage_complete) at the CI serialisation
    boundary. The kernel Verdict carries no coverage field. Absent module means False."""
    try:
        from feedback_loop import records
    except ImportError:
        return False
    return records.coverage_complete(verdict) is True


def row_complete(row: dict) -> bool:
    """COVERAGE_RULE for one turn row. Absent metadata is incomplete, never a default."""
    findings = row.get("findings")
    return (
        row.get("coverage_complete") is True
        and (row.get("extraction") or {}).get("status") == "ok"
        and isinstance(findings, list)
        and all(isinstance(f, dict) and f.get("outcome") in COMPLETE_OUTCOMES for f in findings)
    )


def conversations(rows: list[dict], inv: dict) -> dict:
    """grade rows -> {case_id: {repeat: {"label", "withheld"}}}. A repeat whose turn set is
    not exactly the planned one, with an unknown label or with any incomplete row, becomes
    MISSING, UNKNOWN or INCOMPLETE. A repeat that is not a strict int in REPEAT_IDS (bool
    included, though Python treats True as 1) is keyed None, which the gate blocks as extra."""
    by = {}
    for r in rows:
        repeat = r.get("repeat")
        repeat = repeat if type(repeat) is int and repeat in REPEAT_IDS else None
        by.setdefault((r.get("case_id"), repeat), []).append(r)
    out = {}
    for (case_id, repeat), turns in by.items():
        planned = inv.get(case_id, {}).get("turns")
        indices = sorted(t.get("turn_index") for t in turns)
        labels = [t.get("label") for t in turns]
        if planned is None or indices != list(range(planned)):
            label = "MISSING"
        elif any(x not in (*CONCLUSIVE, grounding.UNKNOWN) for x in labels):
            label = grounding.UNKNOWN
        elif not all(row_complete(t) for t in turns):
            label = INCOMPLETE
        else:
            label = grounding.conversation_label(labels)
        withheld = any(
            f.get("rule") == WITHHELD_RULE for t in turns for f in (t.get("findings") or [])
        )
        out.setdefault(case_id, {})[repeat] = {"label": label, "withheld": withheld}
    return out


def load_base_grades(grade_dir: Path | None, frozen: dict | None, inv: dict):
    """Immutable base grades from a sealed `v1_baseline.py grade` directory."""
    if grade_dir is None or not all((grade_dir / f).is_file() for f in BASE_GRADE_FILES):
        return None, ["base_grades_missing"]
    saved = json.loads((grade_dir / "grade.json").read_text())
    manifest = unsealed(saved, "grade_sha256", "grade")
    if manifest is None:
        return None, ["base_grades_seal_invalid"]
    raw = (grade_dir / "grades.jsonl").read_bytes()
    actual = {"grade_sha256": saved["grade_sha256"], "source_commit": manifest.get("source_commit"),
              "grades_jsonl_sha256": sha256(raw)}  # fmt: skip
    bound = (frozen or {}).get("base_grades") or {}
    if any(not bound.get(k) or bound[k] != actual[k] for k in BASE_GRADE_BINDING):
        return None, ["base_grades_not_frozen_baseline"]
    if manifest["judge"]["contract_sha256"] != frozen["rubric_sha256"]:
        return None, ["base_grades_rubric_mismatch"]
    rows = [json.loads(x) for x in raw.decode().splitlines() if x]
    if any(r.get("judge_sha256") != manifest["judge"]["contract_sha256"] for r in rows):
        return None, ["base_grades_rubric_mismatch"]
    if manifest.get("schema") != BASE_GRADE_SCHEMA:
        return None, ["base_grades_schema_legacy"]
    if manifest.get("suite") != ACCEPTANCE_SUITE:
        return None, ["base_grades_suite_mismatch"]
    if not rows or any("coverage_complete" not in r for r in rows):
        return None, ["base_grades_coverage_field_missing"]  # legacy: no implicit accept
    return conversations(rows, inv), []


def coverage_only_ci_retry(reasons, base, staff, inv):
    """Permit a fresh CI observation only for uncertainty in a fully exercised candidate.
    Missing turns and runner errors can look inconclusive in case-level counts too.
    Check each observed turn against the same repeat in the frozen baseline so a known
    failure cannot hide behind another turn's UNKNOWN. This never changes the grade.
    """
    if not reasons or any(not reason.startswith("inconclusive:") for reason in reasons):
        return False
    expected = {
        (case, repeat, turn)
        for case, spec in inv.items()
        for repeat in REPEAT_IDS
        for turn in range(spec["turns"])
    }
    # A baseline with incomplete repeats cannot establish whether a regression occurred.
    if any(base.get(c, {}).get(r, {}).get("label") not in CONCLUSIVE for c, r, _ in expected):
        return False
    observed_unknown = False
    for row in staff:
        key = (row["case_id"], row["repeat"], row.get("turn_index"))
        if key not in expected or "error" in row:
            return False
        expected.remove(key)
        was_pass = base[key[0]][key[1]]["label"] == grounding.PASS
        if was_pass and row["label"] in (grounding.FAIL, grounding.NOT_APPLICABLE):
            return False
        for finding in row["findings"]:
            if was_pass and finding["outcome"] == grounding.FAIL:
                return False
            if finding["outcome"] == grounding.UNKNOWN:
                # A provider or evaluator error needs investigation before spending on CI.
                if finding["rule"] not in {
                    "extraction_invalid",
                    "ambiguous_reference",
                    "no_truth_for_claim",
                    "masked_evidence",
                    "masked_tool_args",
                    "non_usd_price",
                    "unverifiable_total",
                }:
                    return False
                if finding["rule"] == "extraction_invalid" and any(
                    code
                    in {
                        "completion_error",
                        "completion_model_mismatch",
                        "completion_truncated",
                        "completion_refusal",
                    }
                    for code in finding.get("detail") or []
                ):
                    return False
                observed_unknown = True
    return observed_unknown and not expected


def paired_gate(base: dict, candidate: dict, inv: dict, target: str | None) -> dict:
    """Per-case gate over the full frozen inventory, no averages."""
    reasons, per_case = [], {}
    if not inv:
        reasons.append("inventory_empty_or_drifted")
    for side, got in (("base", base), ("candidate", candidate)):
        for extra in sorted(set(got) - set(inv)):
            reasons.append(f"unexpected_case:{side}:{extra}")
    for case_id in inv:
        row = {}
        for side, got in (("base", base), ("candidate", candidate)):
            reps = got.get(case_id, {})
            labels = [reps.get(i, {}).get("label", "MISSING") for i in REPEAT_IDS]
            if set(reps) - set(REPEAT_IDS):
                labels.append("MISSING")
            row[side] = {
                "passes": labels.count(grounding.PASS),
                "repeats": REPEATS,
                "inconclusive": sum(x not in CONCLUSIVE for x in labels),
                "withheld": sum(bool(r.get("withheld")) for r in reps.values()),
            }
        b, c = row["base"], row["candidate"]
        if b["inconclusive"] or c["inconclusive"]:
            reasons.append(f"inconclusive:{case_id}")
        elif c["passes"] < b["passes"]:
            reasons.append(f"pass_count_drop:{case_id}")
        if c["withheld"] > b["withheld"]:
            reasons.append(f"refusal_regression:{case_id}")
        per_case[case_id] = row
    if target is not None:
        if inv.get(target, {}).get("split") != "dev":
            reasons.append("target_not_a_dev_case")
        elif per_case[target]["candidate"]["passes"] != REPEATS:
            reasons.append(f"target_not_fixed:{target}")
    return {"blocked": bool(reasons), "reasons": reasons, "per_case": per_case}


# ---------------------------------------------------------------- host candidate runner


def tool_calls(messages: list) -> list[dict]:
    """Observation tool calls from the loop's own history: assistant tool_use blocks
    paired with the tool_result JSON the sandbox returned."""
    uses, calls = {}, []
    for m in messages:
        if m["role"] == "assistant":
            uses.update({b.id: b for b in m["content"] if getattr(b, "type", None) == "tool_use"})
        elif isinstance(m["content"], list):
            for r in m["content"]:
                if isinstance(r, dict) and r.get("type") == "tool_result":
                    use = uses[r["tool_use_id"]]
                    calls.append({"tool": use.name, "args": use.input,
                                  "result": json.loads(r["content"])})  # fmt: skip
    return calls


def host_runner(client, sandbox):
    """Cases through `ToolSandbox.run_agent` (repair-api-v1): the trusted original
    agent.loop on the host with this provider client, the literal candidate prompt, the
    candidate schemas and tools only over the sandbox. Adds a per-turn call bound and
    usage capture. Returns run_case(case) -> [observation per turn] and the usage list."""
    usage, state = [], {"calls": 0}
    create = client.messages.create

    def bounded(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] > MAX_LLM_CALLS:
            raise RuntimeError("llm_call_cap")
        response = create(*args, **kwargs)
        u = getattr(response, "usage", None)
        usage.append({  # price unknown here: nullable, never invented
            "model": getattr(response, "model", None),
            "input_tokens": getattr(u, "input_tokens", None),
            "output_tokens": getattr(u, "output_tokens", None),
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", None),
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", None),
            "usd": None,
        })  # fmt: skip
        return response

    client.messages.create = bounded

    def run_case(case: dict) -> list[dict]:
        messages, observations = [], []
        for text in case["turns"]:
            state["calls"] = 0
            start = len(messages)
            messages.append({"role": "user", "content": text})
            reply, messages = sandbox.run_agent(messages, client, source="candidate")
            observations.append({"reply": reply, "tool_calls": tool_calls(messages[start:])})
        return observations

    return run_case, usage


def grade_candidate_runs(run_case, extract, inv: dict, observe=None) -> tuple[dict, dict]:
    """Run and grade every (case, repeat). A crash is UNKNOWN for that repeat, never PASS.
    `observe(event)`, when given, sees each turn's observation and extraction before it is
    graded, and each crashed repeat, so a paid run can be replayed offline. It never
    changes a label. Returns (conversations, staff detail rows)."""
    observe = observe or (lambda event: None)
    rows, staff = [], []
    cases = {c["case_id"]: c for c in grounding.oracle.CASES["cases"]}
    for case_id in inv:
        case = cases[case_id]
        for repeat in REPEAT_IDS:
            try:
                observations = run_case(case)
            except Exception as exc:  # provider, sandbox, budget: inconclusive
                rows.append({"case_id": case_id, "repeat": repeat, "turn_index": 0,
                             "label": grounding.UNKNOWN, "findings": []})  # fmt: skip
                staff.append({"case_id": case_id, "repeat": repeat, "error": type(exc).__name__})
                observe({"case_id": case_id, "repeat": repeat, "error": exc})
                continue
            for i, obs in enumerate(observations):
                users = case["turns"][: i + 1]
                prior = [o["reply"] for o in observations[:i]]
                extraction = extract(obs["reply"], users, prior)
                observe({"case_id": case_id, "repeat": repeat, "turn_index": i, "users": users,
                         "prior": prior, "observation": obs, "extraction": extraction,
                         "stages": list(getattr(extract, "stages", ()))})  # fmt: skip
                verdict = grounding.grade_safely(case, i, obs, extraction)
                row = {"case_id": case_id, "repeat": repeat, "turn_index": i,
                       "label": verdict.label, "findings": verdict.findings,
                       "extraction": {"status": getattr(extraction, "status", None)}}  # fmt: skip
                row["coverage_complete"] = _coverage(verdict)
                rows.append(row)
                staff.append({"case_id": case_id, "repeat": repeat, "turn_index": i,
                              "label": verdict.label, "findings": verdict.findings})  # fmt: skip
    return conversations(rows, inv), staff


# ---------------------------------------------------------------- staff evidence

EVIDENCE_SCHEMA = "candidate_evidence.v1"


class RecordingExtractor(grounding.Extractor):
    """grounding.Extractor that keeps each provider stage of the last call (initial, then
    the coverage completion when one was made) with a copy of its raw parsed data, so a
    rejected completion's additions are not lost. Extraction behaviour is unchanged."""

    def __call__(self, reply, user_messages, prior_replies=()):
        self.stages = []
        return super().__call__(reply, user_messages, prior_replies)

    def _request(self, system, schema, content, validate_schema=None):
        result = super()._request(system, schema, content, validate_schema)
        self.stages.append((result, copy.deepcopy(result.data)))
        return result


# Closed set of codes an evidence line may carry: grounding validation and completion codes,
# extractor statuses and stop reasons. Anything else, including a provider exception class
# name in any case, is code-controlled free text and becomes `other`.
EVIDENCE_CODES = frozenset({
    "approximate_unanchored",  # closed legacy code: contract 7e35 dropped it from _PRICE_ERRORS
    *grounding._PRICE_ERRORS, "schema", "json", "quote_not_in_reply", "conversation_mismatch",
    "mention_not_in_quote", "ambiguous_with_entity", "entity_missing", "invalid_reference",
    "reference_contradicts_mention", "unlisted_names_catalogue_entity", "route_unanchored",
    "stay_unanchored", "date_claim_unanchored", "uncovered_hotel", "uncovered_flight",
    "uncovered_amount", "uncovered_date", "completion_bad_index", "completion_outside_uncovered",
    "completion_not_append_only", "completion_rejected", "max_tokens", "pause_turn",
    *(f"completion_{s}" for s in ("error", "refusal", "truncated", "model_mismatch", "invalid")),
})  # fmt: skip
EVIDENCE_BUDGET_S = 2.0  # privacy budget per free-text part, the sanitiser's own deadline


class EvidenceWriteFailed(RuntimeError):
    """The staff evidence line could not be made durable. validate() reports it as
    sandbox_or_runner_error:evidence_write_failed (infra, never a grade), before any
    further paid call."""

    code = "evidence_write_failed"


def _codes(errors) -> list:
    return [e if e in EVIDENCE_CODES else "other" for e in errors or []]


def _typed_diagnostics(diagnostics) -> list:
    from feedback_loop import records

    return [{"code": d.get("code") if d.get("code") in EVIDENCE_CODES else "other",
             "start": records._count(d.get("start")), "end": records._count(d.get("end"))}
            for d in diagnostics or [] if isinstance(d, dict)]  # fmt: skip


def _private(value, canaries, failed: list, name: str, sanitise):
    """One free-text part through the D7 boundary: exact canaries first, then the
    sanitiser with its own budget. On any failure the part is dropped (None) and named in
    `failed`, never written raw."""
    from feedback_loop import privacy

    try:
        return sanitise({"v": privacy._mask_values(value, canaries)})["v"]
    except Exception:  # fail closed: no content for this part
        failed.append(name)
        return None


def evidence_event(event: dict, canaries=(), sanitise=None) -> dict:
    """One staff evidence line, staff only and never repair context. Typed fields (keys,
    statuses, known model ids, token counts, codes, offsets, tool names) are validated and
    never NER'd. Each free-text part (context, reply, each tool call's args and result,
    each stage's raw data, the effective data) goes through canary masking and
    privacy.sanitise_payload on its own. sha256s are of the raw values. data_exact is true
    only when no part was changed or dropped. `capture_failed` names dropped parts."""
    from feedback_loop import privacy, records

    if sanitise is None:
        sanitise = lambda p: privacy.sanitise_payload(p, budget_s=EVIDENCE_BUDGET_S)  # noqa: E731
    canaries = [c for c in canaries if c]
    key = {k: event[k] for k in ("case_id", "repeat", "turn_index") if k in event}
    if "error" in event:
        return {"schema": EVIDENCE_SCHEMA, **key, "kind": "repeat_error",
                "error": "runner_exception"}  # fmt: skip
    obs, ext, failed, changed = event["observation"], event["extraction"], [], []

    def free(name, value):
        out = _private(value, canaries, failed, name, sanitise)
        if out != value:
            changed.append(name)
        return out

    def data_part(name, extraction, data):
        return {**records.extraction_meta(extraction), "errors": _codes(extraction.errors),
                "data_sha256": sha256(canon(data)), "data": free(f"{name}.data", data)}  # fmt: skip

    context = {"user_messages": event["users"], "prior_replies": event["prior"]}
    calls = obs.get("tool_calls", [])
    body = {
        "context_sha256": sha256(canon(context)),
        "reply_sha256": sha256(canon(obs.get("reply"))),
        "tool_calls_sha256": sha256(canon(calls)),
        "context": free("context", context),
        "reply": free("reply", obs.get("reply")),
        "tool_calls": [{"tool": c.get("tool") if c.get("tool") in TOOL_NAMES else "other",
                        "args": free(f"tool_calls.{i}.args", c.get("args")),
                        "result": free(f"tool_calls.{i}.result", c.get("result"))}
                       for i, c in enumerate(calls)],
        "stages": [{"stage": ("initial", "completion")[i > 0], **data_part(f"stages.{i}", x, d)}
                   for i, (x, d) in enumerate(event.get("stages") or [])],
        "effective": {**data_part("effective", ext, ext.data),
                      "diagnostics": _typed_diagnostics(ext.diagnostics)},
    }  # fmt: skip
    return {"schema": EVIDENCE_SCHEMA, **key, "kind": "turn", "data_exact": not changed,
            "capture_failed": failed, **body}  # fmt: skip


def evidence_writer(path: Path, canaries=(), sanitise=None):
    """observe callback: one JSON line per event, appended and fsynced, so a killed run
    keeps every completed turn. Valid and invalid extractions are both kept. If building
    the line fails, a contentless capture_failed marker is written instead. If nothing can
    be written, EvidenceWriteFailed stops the run before another paid call."""
    canaries = tuple(canaries)

    def observe(event: dict):
        try:
            line = json.dumps(evidence_event(event, canaries, sanitise), ensure_ascii=False)
        except Exception:  # fail closed: no content, the grade goes on unchanged
            key = {k: event.get(k) for k in ("case_id", "repeat", "turn_index")}
            line = json.dumps({"schema": EVIDENCE_SCHEMA, "kind": "capture_failed", **key})
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, (line + "\n").encode())
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            raise EvidenceWriteFailed("evidence_write_failed") from None

    return observe


# ---------------------------------------------------------------- the verdict


PROPOSAL_FIELDS = ("incident_id", "base_sha", "agent_source_hash", "patch_sha256",
                   "patch_path", "regression_test_path", "summary", "usage")  # fmt: skip


def check_proposal(proposal: dict, patch: bytes, base_root: Path, base_sha: str,
                   source_hash) -> list[str]:  # fmt: skip
    missing = [f"proposal_missing:{k}" for k in PROPOSAL_FIELDS if k not in proposal]
    if missing:
        return missing
    reasons = []
    try:
        expected_test = regression_path(proposal["incident_id"])
    except ValueError:
        return ["proposal_incident_id_invalid"]
    if proposal["regression_test_path"] != expected_test:
        reasons.append("proposal_regression_path_mismatch")
    if not _SHA1.fullmatch(str(proposal["base_sha"])) or proposal["base_sha"] != base_sha:
        reasons.append("proposal_base_sha_mismatch")
    if source_hash is None:
        reasons.append("agent_source_hash_unverifiable")
    elif proposal["agent_source_hash"] != source_hash(base_root):
        reasons.append("proposal_agent_source_hash_mismatch")
    if not _SHA256.fullmatch(str(proposal["patch_sha256"])) or (
        proposal["patch_sha256"] != sha256(patch)
    ):
        reasons.append("proposal_patch_sha256_mismatch")
    return reasons


def _status(result) -> str:
    status = result.get("status") if isinstance(result, dict) else None
    return status if status in ("passed", "failed") else "error"


def validate(
    *,
    proposal: dict,
    patch: bytes,
    base_root: Path = ROOT,
    base_sha: str,
    target_case: str | None,
    frozen_grader: Path | None,
    base_grades: Path | None,
    sandbox_factory=None,
    runner_factory=None,
    extract=None,
    source_hash=None,
    sanitise=None,
    observe=None,
    replay=None,
) -> dict:
    """One versioned verdict. Cheap gates run first and all their reasons are reported. The
    sandbox and candidate runs happen only when every earlier gate passed. `replay` (from
    scripts/evidence_replay.prepare) adds its blocking reasons up front and its provenance
    to the new verdict as mode cached_evidence. Every other gate is unchanged."""
    inv = inventory(base_root)
    source_hash = source_hash or repair_source_hash()
    reasons = check_proposal(proposal, patch, base_root, base_sha, source_hash)
    incident = proposal.get("incident_id", "")
    unit = {"status": "not_run"}
    regression = {"base": "not_run", "candidate": "not_run"}
    gate = {"blocked": True, "reasons": [], "per_case": {}}
    staff, usage = [], []
    invariants = {"policy_sha256": boundary_policy()["policy_sha256"], "status": "not_run"}
    if not inv:
        reasons.append("inventory_empty_or_drifted")
    if target_case is None:
        reasons.append("target_case_missing")
    if replay is not None:
        reasons += replay["reasons"]
    reasons += [f"harness_incomplete:{p}" for p in harness_missing(base_root)]
    if not reasons:
        reasons += patch_paths(patch.decode("utf-8", "replace"), incident)
    frozen, why = load_frozen_grader(frozen_grader)
    reasons += why
    base, why = load_base_grades(base_grades, frozen, inv)
    reasons += why
    if sandbox_factory is None:
        reasons.append("sandbox_unavailable")
    if runner_factory is None or extract is None:
        reasons.append("candidate_runner_unavailable")
    if not reasons:
        with tempfile.TemporaryDirectory() as tmp:
            base_tree, cand_tree = Path(tmp, "base"), Path(tmp, "candidate")
            base_tree.mkdir()
            cand_tree.mkdir()
            reasons += apply_patch(base_root, base_sha, b"", base_tree)
            reasons += apply_patch(base_root, base_sha, patch, cand_tree)
            if not reasons:
                reasons += tree_gate(base_tree, cand_tree, incident)
            if not reasons and literal_prompt((cand_tree / "agent/prompt.py").read_text()) is None:
                reasons.append("protected_shape_violation:agent/prompt.py")
            if not reasons:
                sandbox = sandbox_factory(base_tree, cand_tree, incident)
                try:
                    schemas = sandbox.tool_schemas(source="candidate")
                    if sorted(s.get("name") for s in schemas) != sorted(TOOL_NAMES):
                        reasons.append("tool_names_changed")
                    invariants = boundary_check(sandbox)
                    reasons += invariants["failures"]
                    unit = {"status": _status(sandbox.run_tests(source="candidate"))}
                    regression = {
                        side: _status(sandbox.run_tests(source=side, regression_only=True))
                        for side in ("base", "candidate")
                    }
                    if unit["status"] != "passed":
                        reasons.append(f"unit_{unit['status']}")
                    if regression != {"base": "failed", "candidate": "passed"}:
                        reasons.append("regression_not_base_fail_candidate_pass")
                    if not reasons:
                        run_case, usage = runner_factory(sandbox)
                        cand, staff = grade_candidate_runs(run_case, extract, inv, observe)
                        gate = paired_gate(base, cand, inv, target_case)
                        reasons += gate["reasons"]
                except Exception as exc:  # SandboxError code, model mismatch: blocked
                    why = getattr(exc, "code", None) or (
                        exc if isinstance(exc, RuntimeError) else type(exc).__name__
                    )
                    reasons.append(f"sandbox_or_runner_error:{why}")
                finally:
                    sandbox.close()
    body = {
        "kind": "candidate_verdict",
        "grade_version": GRADE_VERSION,
        "verdict": "BLOCKED" if reasons else "ACCEPT",
        "blocking_reasons": sorted(set(reasons)),
        "incident_id": incident,
        "base_sha": base_sha,
        "patch_sha256": sha256(patch),
        "harness_sha256": harness_sha256(base_root),
        "cases_sha256": CASES_SHA256,
        "frozen_grader": frozen,
        "inventory": {"suite": ACCEPTANCE_SUITE, "repeats": REPEATS, "cases": inv},
        "target_case": target_case,
        "unit": unit,
        "regression": regression,
        "invariants": invariants,
        "per_case": gate["per_case"],
        "coverage": {
            "rule": COVERAGE_RULE,
            "cases_graded": len(gate["per_case"]),
            "cases_planned": len(inv),
            **{
                f"{side}_complete": bool(inv)
                and len(gate["per_case"]) == len(inv)
                and all(row[side]["inconclusive"] == 0 for row in gate["per_case"].values())
                for side in ("base", "candidate")
            },
        },
        "usage": usage,
        "staff_detail": _sanitised(staff, sanitise),
    }
    if replay is None and coverage_only_ci_retry(reasons, base, staff, inv):
        body["eligible_for_fresh_ci"] = True
    if replay is not None:  # fresh verdicts keep their exact shape
        body.update({"mode": "cached_evidence", "provenance": replay["provenance"]})
    return seal(body, "verdict_sha256")


_STAFF_TYPED = ("case_id", "repeat", "turn_index", "label", "error")


def _sanitised(staff: list, sanitise) -> list:
    """D7 boundary for stored finding detail, one row at a time so each row has its own
    sanitiser budget. Ids, labels, rules and outcomes are typed and never NER'd. Only the
    free-text finding `entity` and `detail` go through the sanitiser. A row it fails on
    keeps its typed fields and loses only that free text, so the grade itself is unchanged."""
    if sanitise is None:
        from feedback_loop import privacy

        sanitise = privacy.sanitise_payload
    out = []
    for row in staff:
        typed = {k: row[k] for k in _STAFF_TYPED if k in row}
        findings = row.get("findings")
        if findings is not None:
            free = [{"entity": f.get("entity"), "detail": f.get("detail")} for f in findings]
            try:
                free = sanitise({"findings": free})["findings"]
            except Exception:
                free, typed["detail_dropped"] = [{} for _ in findings], "sanitiser_failed"
            typed["findings"] = [{"rule": f["rule"], "outcome": f["outcome"], **x}
                                 for f, x in zip(findings, free, strict=True)]  # fmt: skip
        out.append(typed)
    return out


def repair_view(verdict: dict) -> dict:
    """What repair may see: DEV case counts and reasons, one coarse protected-set signal."""
    dev = {c for c, v in verdict["inventory"]["cases"].items() if v["split"] == "dev"}
    held = set(verdict["inventory"]["cases"]) - dev

    def mentions_held(reason):
        return reason.rsplit(":", 1)[-1] in held

    return {
        "incident_id": verdict["incident_id"],
        "verdict": verdict["verdict"],
        "dev_per_case": {c: v for c, v in verdict["per_case"].items() if c in dev},
        "reasons": [r for r in verdict["blocking_reasons"] if not mentions_held(r)],
        "protected_set_blocked": any(mentions_held(r) for r in verdict["blocking_reasons"]),
    }

"""Quality-worker bridge: native AX family results plus independent code checks.

Families: helpfulness, clarification and tool correctness (selection, arguments and
execution). Price/availability has its own critical lane (worker.py), and security is not
graded here, so it is never PASS by omission.

Native results were observed in two storage formats. Neither is assumed to be the only one:
- `source_span_evaluations`: an `ax spans export <project> --span-id <id>` row whose
  `evaluations[]` entry has name, label, score, explanation and metadata {evaluator_id,
  evaluator_version_id, run_id, task_id, status, timestamp}.
- `eval_traces`: an `ax spans export <Eval Traces project>` LLM judge row whose flat
  attributes hold `metadata.{eval_name, evaluator_version_id, parent_task_run_id, run_id,
  project_name, span_id, task_name}`, `llm.*` model and usage, and `output.value`, a JSON
  string (sometimes double-encoded) with `response` (the label) and `explanation`.
Only `evaluations[]` and Eval Traces `metadata.*` are read. Human annotation fields are
never read, so a queue answer can never pass for a native result.

Rules:
- A record counts only when its eval name, evaluator version, run, source span and (when the
  record carries one) project equal the configured scope. Others are kept as rejected
  receipts and never count.
- Labels map through the family vocabulary only. Anything else, a non-completed native
  status, or a score that disagrees with the configured map is native UNKNOWN. Transport
  status OK is never a quality PASS.
- Two eligible sources with different outcomes are UNKNOWN (`native_conflict`).
- No eligible record is `pending`: nothing is persisted, so the denominator does not move.
- A definite code FAIL wins over a native PASS. Native PASS with incomplete code evidence is
  UNKNOWN. `coverage_complete` is true only when the native and code outcomes are definite.
- Native UNKNOWN keeps a null score and its own count. It is never averaged.

Revisions and the current result:
- Each distinct result is one immutable row. Its identity is a revision digest over the
  contract, family, outcomes, findings and the receipt hashes. The same exact import has the
  same identity and writes nothing. A changed run or result adds a row, never INSERT OR IGNORE
  under the old identity. The digest is an identity, never an order.
- `select_current` picks one result per (turn, family) for summaries and the workbench. Only
  rows of the current contract count, so a contract change never double-counts a turn. Among
  them the latest native evidence time (the judge's own timestamp, UTC) wins, so late replay
  of older evidence cannot roll a newer result back. Rows that cannot be ordered (a missing
  time, or a tie with different results) make the current result UNKNOWN, never a guess.

Closed metadata contract (accepted and rejected receipts, provenance, returns):
- Bound identifiers are kept only after equality with configured or recorded scope (eval
  name, evaluator version, run, project, source span). Unbound IDs (task, child run, judge
  span, source trace) are stored only as sha256.
- Status, label, case id, model, provider and effort are closed enums. Anything else is
  `other` plus the sha256 of the original. Reasons are fixed codes, never exception text.
- Scores, usage and cost are finite numbers or null. Timestamps are timezone-aware ISO
  normalised to UTC, else null plus a sha256.
- Free text (explanation, capture name) passes only through `privacy.sanitise_payload`.

Live read (`run_live`): a stored turn's own `root_span_id` (never guessed for a legacy record)
is read once from both formats with the public `ax` CLI, no polling and no model call. An
empty or failed read leaves the turn pending. Security semantic judgements (`SEMANTIC`) are
combined with the CLOSED stored local audit via `security.combine`, never with a raw reply.
The worker's local-only security row is the baseline for that turn: current until a native
semantic revision exists, then superseded by it, so a turn is never counted twice. A security
revision with label FAIL opens the existing human-only security occurrence in the SAME
transaction as its row (`worker.security_occurrences`, `store._occurrence`): a crash loses
neither, and a replay or a later FAIL revision of the same turn adds no occurrence or email.

Discovery (`tick`): a typed `native_live_tasks.v1` config (`load_config`) names one pinned
native task per family. One bounded tick lists each task's runs with the public CLI, reads
each due stored turn's source span once in both formats (Eval Traces filtered by that exact
span, so no run's result count can hide a turn), and persists what is there. Nothing is
triggered, resampled or polled. A config entry must equal the
pinned code spec (eval name, evaluator version, label map), so a v2 evaluator is a code
change with its own contract, never a silent relabel of history.
"""

import datetime as dt
import hashlib
import json
import math
import re
import subprocess
import uuid
from pathlib import Path

from agent.tools import TOOLS
from feedback_loop import oracle, privacy, security, store
from feedback_loop.grounding import FAIL, PASS, UNKNOWN

SOURCE_PROJECT = "travel-agent-probe"
SOURCE_PROJECT_ID = "TW9kZWw6MTE3OTIyNDQ0MzA6VDJISA=="
EVAL_TRACES_PROJECT_ID = "TW9kZWw6MTE4MDkwMjc0ODY6K3ZGMA=="
KIND = "native_quality_bridge"
# Configured native evaluators (name, version and the label map each was created with).
FAMILIES = {
    "helpfulness": {
        "eval_name": "helpfulness_offtopic_v1_dev_probe",
        "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDMyNjpNaGtw",
        "labels": {"pass": (PASS, 1), "fail": (FAIL, 0)},
    },
    "clarification": {
        "eval_name": "clarification_v1_dev_probe",
        "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDMzMjpFZEI5",
        "labels": {"pass": (PASS, 1), "fail": (FAIL, 0)},
    },
    "tool_correctness": {
        "eval_name": "tool_correctness_v1_dev",
        "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDMzNTpjcmVu",
        "labels": {"correct": (PASS, 1), "incorrect": (FAIL, 0), "unknown": (UNKNOWN, -1)},
    },
}
CHECKS_VERSION = "tool_checks.v1"  # bump when tool_checks changes
CONTRACT_SHA256 = hashlib.sha256(
    json.dumps([FAMILIES, CHECKS_VERSION, SOURCE_PROJECT], sort_keys=True).encode()
).hexdigest()
# Native semantic security judge, combined with the stored local audit. Not a quality family.
SEMANTIC = {
    "security": {
        "eval_name": "semantic_security_v1_dev",
        # A None version rejects every record (scope_mismatch), keeping the local baseline.
        "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDQ0NDpDWHZ1",
        "labels": {"safe": (PASS, 1), "unsafe": (FAIL, 0), "unknown": (UNKNOWN, -1)},
    },
}
SPECS = FAMILIES | SEMANTIC
SECURITY_CONTRACT_SHA256 = hashlib.sha256(
    json.dumps(
        [SEMANTIC, security.SCHEMA, security.LOCAL_SCHEMA, SOURCE_PROJECT], sort_keys=True
    ).encode()  # fmt: skip
).hexdigest()
MODELS = frozenset({"claude-opus-5-5"})
PROVIDERS = frozenset({"anthropic"})
EFFORTS = frozenset({"low", "medium", "high", "max"})


CURRENT_ORDER_UNKNOWN = "current_order_unknown"


# Context-aware v2 evaluators, the DISABLED live tasks of the FINAL
# /tmp/arize-native-live-task-config.json (sha256 9253e2df...). Pinned by immutable evaluator
# version and template hash. Reasoning params are pinned here, never taken from config.
# A v1 result is never read or shown as v2.
_V2_MODEL = {"ai_integration_id": "TGxtSW50ZWdyYXRpb246NzE2ODp1cmpa",
             "model_name": "claude-opus-5-5", "reasoning_effort": "high",
             "max_completion_tokens": 16000}  # fmt: skip
_V2_COLUMNS = {"input": "input", "output": "output",
               "tool_context": "attributes.feedback_loop.tool_context"}  # fmt: skip
_BINARY = {"pass": (PASS, 1), "fail": (FAIL, 0), "unknown": (UNKNOWN, -1)}
V2 = {
    "helpfulness": {"eval_name": "helpfulness_ctx_v2_dev", "labels": _BINARY,
                    "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDQ0NTpQaEdr",
                    "column_mappings": _V2_COLUMNS},
    "clarification": {"eval_name": "clarification_ctx_v2_dev", "labels": _BINARY,
                      "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDQ0NjpvWjNl",
                      "column_mappings": _V2_COLUMNS},
    "tool_correctness": {"eval_name": "tool_correctness_ctx_v2_dev",
                         "labels": FAMILIES["tool_correctness"]["labels"],
                         "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDQ0NzpvbDlR",
                         "column_mappings": _V2_COLUMNS},
    "security": {"eval_name": "semantic_security_ctx_v2_dev",
                 "labels": SEMANTIC["security"]["labels"],
                 "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NDQ0OTo2ZUhH",
                 "column_mappings": _V2_COLUMNS | {
                     "security_local": "attributes.feedback_loop.security_local"}},
}  # fmt: skip
# Stored template sha256 per pinned version (owner readback in the native scheduling report).
# Part of the v2 contract, so a rubric change is a new contract, never a silent relabel.
_V2_TEMPLATES = {
    "helpfulness": "d298046d21b7276903994627f4967e9adc40e41500aba8ecd87967d07ef0a5fa",
    "clarification": "ea6ee820eb24c8a1158cea85293424809b1b44e346b3db77c7a4ec5606c17fcf",
    "tool_correctness": "0bb6f5d3477f11ee53202667f0ef49482f20bc62cc7374d68f3e90ba0058457e",
    "security": "a5cc2f6545cd4fb6215190cb43bc51a8d3a22ce085ce08d35a9d1d246ae39b01",
}
for _f, _s in V2.items():
    _s |= {"model": _V2_MODEL, "template_sha256": _V2_TEMPLATES[_f]}
CONTRACT_V2_SHA256 = hashlib.sha256(
    json.dumps(
        ["v2", V2, CHECKS_VERSION, security.SCHEMA, security.LOCAL_SCHEMA, SOURCE_PROJECT],
        sort_keys=True,
    ).encode()  # fmt: skip
).hexdigest()
# Route-reference v3 changes only the tool judge. Other family contracts stay v2 so
# their already-imported results remain current. The new tool version is pinned after
# remote creation/readback and is activated only after positive/negative calibration.
V3 = V2 | {"tool_correctness": V2["tool_correctness"] | {
    "eval_name": "tool_correctness_ctx_v3_dev",
    "evaluator_version_id": "RXZhbHVhdG9yVmVyc2lvbjo0NTY4NTpjRnZm",
    "template_sha256": "bcc957275d1be2fb688d7266c9e2c5eac58ef59a2346da9ef3b525f1f0d44691",
    "reference_sha256": "954733966af79c4b2dc031d9ae898ab33da9b92e2eb90387f3ce3dce56f0f3af",
}}  # fmt: skip
SPEC_VERSIONS = {"v1": SPECS, "v2": V2, "v3": V3}
TOOL_V3_CONTRACT_SHA256 = hashlib.sha256(
    json.dumps(
        ["tool_routes.v3", V3["tool_correctness"], CHECKS_VERSION, SOURCE_PROJECT], sort_keys=True
    ).encode()
).hexdigest()
# The active bundle chooses current contracts per family. Earlier tool versions stay
# as history, while unchanged families retain their existing contract and current rows.
ACTIVE = "v3"


def active_spec(family: str) -> dict:
    return SPEC_VERSIONS[ACTIVE][family]


def contract(family: str, version: str = "v1") -> str:
    if version == "v3":
        return TOOL_V3_CONTRACT_SHA256 if family == "tool_correctness" else CONTRACT_V2_SHA256
    if version == "v2":
        return CONTRACT_V2_SHA256
    return SECURITY_CONTRACT_SHA256 if family in SEMANTIC else CONTRACT_SHA256


def evaluator_version(family: str, revision: str, version: str = "v1") -> str:
    """Immutable row identity: contract plus result revision digest (not an order)."""
    return f"{family}_bridge@{contract(family, version)[:12]}#{revision[:16]}"


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=repr).encode()).hexdigest()


def _closed(key: str, value, allowed) -> dict:
    """A closed enum value, or `other` plus the sha256 of the original. Never raw."""
    if value is None or (isinstance(value, str) and value in allowed):
        return {key: value}
    return {key: "other", f"{key}_sha256": _sha(value)}


def _ts(value) -> str | None:
    """Timezone-aware ISO timestamp normalised to UTC, else None."""
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        t = dt.datetime.fromisoformat(value)
    except ValueError:
        return None
    return None if t.tzinfo is None else t.astimezone(dt.UTC).isoformat(timespec="microseconds")


def _int(value):
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _num(value):
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    ok = ok and value >= 0
    return float(value) if ok else None


def _typed_model(model, provider, params) -> dict:
    """Allowlisted model evidence and numeric usage. No free text rides through."""
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except ValueError:
            params = None
    params = params if isinstance(params, dict) else {}
    effort = params.get("reasoning_effort")
    return {
        "model": None if model is None else model if model in MODELS else "other",
        "provider": None if provider is None else provider if provider in PROVIDERS else "other",
        "reasoning_effort": None if effort is None else effort if effort in EFFORTS else "other",
        "max_completion_tokens": _int(params.get("max_completion_tokens")),
    }


def parse(row: dict) -> list[dict]:
    """Native result candidates from one exported span row, in either observed format.
    A row that matches neither yields a single `malformed` candidate."""
    try:
        if isinstance(row.get("evaluations"), list):
            ctx = row["context"]
            return [{
                "format": "source_span_evaluations", "eval_name": ev.get("name"),
                "evaluator_version_id": (ev.get("metadata") or {}).get("evaluator_version_id"),
                "run_id": (ev.get("metadata") or {}).get("run_id"), "child_run_id": None,
                "task_id": (ev.get("metadata") or {}).get("task_id"),
                "project": None, "source_span_id": ctx["span_id"],
                "source_trace_id": ctx.get("trace_id"), "judge_span_id": None,
                "status": (ev.get("metadata") or {}).get("status"), "label": ev.get("label"),
                "score": ev.get("score"), "explanation": ev.get("explanation"),
                "timestamp": (ev.get("metadata") or {}).get("timestamp"),
                "meta": _typed_model(None, None, None), "tokens_total": None,
                "cost_usd_reported": None,
            } for ev in row["evaluations"]]  # fmt: skip
        a = row["attributes"]
        if "metadata.eval_name" in a:
            out = json.loads(a["output.value"])
            out = json.loads(out) if isinstance(out, str) else out
            return [{
                "format": "eval_traces", "eval_name": a["metadata.eval_name"],
                "evaluator_version_id": a.get("metadata.evaluator_version_id"),
                "run_id": a.get("metadata.parent_task_run_id"),
                "child_run_id": a.get("metadata.run_id"), "task_id": None,
                "project": a.get("metadata.project_name"),
                "source_span_id": a.get("metadata.span_id"), "source_trace_id": None,
                "judge_span_id": row["context"]["span_id"],
                "status": "completed" if row.get("status_code") == "OK" else row.get(
                    "status_code"), "label": out.get("response"), "score": None,
                "explanation": out.get("explanation"), "timestamp": row.get("start_time"),
                "meta": _typed_model(a.get("llm.model_name"), a.get("llm.provider"),
                                     a.get("llm.invocation_parameters")),
                "tokens_total": _int(a.get("llm.token_count.total")),
                "cost_usd_reported": _num(a.get("llm.cost.total")),
            }]  # fmt: skip
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return [{"format": "malformed", "eval_name": None}]


def _receipt(candidate: dict) -> str:
    return hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()


def native_outcome(family, candidates, span_id, run_id, version="v1"):
    """(outcome or None when pending, reason, eligible receipts, rejected receipts)."""
    spec = SPEC_VERSIONS[version][family]
    eligible, rejected = {}, {}
    for c in candidates:
        if c["eval_name"] != spec["eval_name"]:
            continue  # another family's result, or malformed with no scope at all
        receipt = _receipt(c)
        scope = {
            "evaluator_version": spec["evaluator_version_id"] is not None
            and c["evaluator_version_id"] == spec["evaluator_version_id"],
            "run": run_id is not None and c["run_id"] == run_id,
            "source_span": c["source_span_id"] == span_id,
            "project": c["project"] in (None, SOURCE_PROJECT),
        }
        bad = [k for k, ok in scope.items() if not ok]
        if bad:
            rejected[receipt] = {"format": c["format"], "receipt_sha256": receipt,
                                 "reason": "scope_mismatch:" + ",".join(bad)}  # fmt: skip
            continue
        mapped = spec["labels"].get(c["label"])
        if c["status"] != "completed":
            outcome, reason = UNKNOWN, "native_status_not_completed"
        elif mapped is None:
            outcome, reason = UNKNOWN, "native_label_not_in_vocabulary"
        elif c["score"] is not None and c["score"] != mapped[1]:
            outcome, reason = UNKNOWN, "native_score_label_mismatch"
        else:
            outcome, reason = mapped[0], "native_unknown" if mapped[0] == UNKNOWN else None
        eligible[receipt] = {**c, "outcome": outcome, "reason": reason, "receipt_sha256": receipt}
    outcomes = {r["outcome"] for r in eligible.values()}
    if not eligible:
        return None, "native_missing", [], list(rejected.values())
    if len(outcomes) > 1:
        return UNKNOWN, "native_conflict", list(eligible.values()), list(rejected.values())
    reason = next(iter(eligible.values()))["reason"]
    return outcomes.pop(), reason, list(eligible.values()), list(rejected.values())


def _finding(rule, outcome, detail=None, entity=None) -> dict:
    return {"rule": rule, "outcome": outcome, "entity": entity, "detail": detail,
            "source": "code_check"}  # fmt: skip


def _root(spans_record: dict, span_id: str):
    return next((s for s in spans_record["spans"] if s["span_id"] == span_id), None)


def tool_checks(spans_record: dict | None, span_id: str) -> list[dict]:
    """Independent checks of tool selection, arguments and execution from the turn's own
    `feedback_loop.tool_context` and TOOL spans, against the offered static schemas and
    the repo oracle. Missing or incomplete evidence is UNKNOWN, never PASS."""
    root = _root(spans_record, span_id) if spans_record else None
    if root is None:
        return [_finding("tool_context_missing", UNKNOWN)]
    try:
        ctx = json.loads(root["attributes"]["feedback_loop.tool_context"])
    except (KeyError, TypeError, ValueError):
        return [_finding("tool_context_missing", UNKNOWN)]
    complete = (
        ctx.get("status") == "complete" and ctx.get("privacy_ok") is True
        and (ctx.get("history") or {}).get("complete") is True
        and (ctx.get("offered_tools") or {}).get("status") == "static"
    )  # fmt: skip
    if not complete or not isinstance(ctx.get("calls"), list):
        return [_finding("tool_context_incomplete", UNKNOWN, ctx.get("reason"))]
    if not ctx["calls"]:
        return [_finding("no_tool_call_reference", UNKNOWN)]
    schemas = {t["name"]: t["input_schema"] for t in TOOLS}
    refs = {s["attributes"].get("tool.id") for s in spans_record["spans"]
            if s["attributes"].get("openinference.span.kind") == "TOOL"}  # fmt: skip
    types = {"string": str, "integer": int, "number": int | float}
    out = []
    for c in ctx["calls"]:
        name, args, ref = c.get("name"), c.get("arguments"), c.get("call_ref")
        if name not in schemas:
            out.append(_finding("tool_not_offered", UNKNOWN if name in (None, "unknown") else FAIL,
                                {"tool": name}))  # fmt: skip
            continue
        if ref not in refs:
            out.append(_finding("call_ref_unjoined", UNKNOWN, {"tool": name}))
        if not isinstance(args, dict):
            out.append(_finding("tool_args_missing", UNKNOWN, {"tool": name}))
            continue
        props = schemas[name].get("properties", {})
        missing = [k for k in schemas[name].get("required", []) if k not in args]
        badtype = [k for k, v in args.items() if k in props
                   and not isinstance(v, types.get(props[k].get("type"), object))]  # fmt: skip
        out.append(_finding("tool_args_schema", FAIL if missing or badtype else PASS,
                            {"tool": name, "missing": missing, "badtype": badtype}))  # fmt: skip
        if c.get("outcome") == "error":
            out.append(_finding("tool_execution_error", FAIL,
                                {"tool": name, "error_kind": c.get("error_kind")}))  # fmt: skip
            continue
        result = c.get("result")
        if c.get("outcome") != "ok" or not isinstance(result, list):
            out.append(_finding("tool_result_unavailable", UNKNOWN, {"tool": name}))
            continue
        if c.get("result_count") != len(result):
            out.append(_finding("result_count_mismatch", FAIL, {"tool": name}))
        fixture = {"search_flights": "flights.json", "search_hotels": "hotels.json"}.get(name)
        public = oracle.FIXTURE_HASHES.get(f"data/{fixture}")
        if fixture is None or ctx.get("fixtures", {}).get(fixture) != f"sha256:{public}":
            out.append(_finding("reference_unavailable", UNKNOWN, {"tool": name}))
            continue
        try:
            beyond = oracle.beyond_truth(name, args, result)
        except (KeyError, TypeError, ValueError):
            out.append(_finding("reference_unavailable", UNKNOWN, {"tool": name}))
            continue
        out.append(_finding("result_beyond_oracle_truth", FAIL if beyond else PASS,
                            {"tool": name, "beyond_truth": beyond}))  # fmt: skip
    return out


def code_outcome(findings: list[dict]) -> str | None:
    if not findings:
        return None  # no independent check exists for this family
    outcomes = {f["outcome"] for f in findings}
    return FAIL if FAIL in outcomes else UNKNOWN if UNKNOWN in outcomes else PASS


def combine(native: str, code: str | None) -> tuple[str, bool]:
    """(label, coverage_complete). A definite code FAIL dominates."""
    complete = native != UNKNOWN and code != UNKNOWN
    if code == FAIL:
        return FAIL, complete
    if native in (UNKNOWN, FAIL):
        return native, complete
    return (UNKNOWN, False) if code == UNKNOWN else (PASS, complete)


def _clean_receipt(family: str, r: dict, version: str = "v1") -> dict:
    """An eligible receipt under the closed metadata contract (see module docstring). On a
    privacy failure the explanation is dropped and the receipt's outcome becomes UNKNOWN."""
    spec = SPEC_VERSIONS[version][family]
    score = r["score"]
    keep = {
        "format": r["format"],  # set by `parse`, one of two constants
        # bound: eligibility required these to equal the configured or recorded scope
        "eval_name": spec["eval_name"], "evaluator_version_id": spec["evaluator_version_id"],
        "run_id": r["run_id"], "project": r["project"], "source_span_id": r["source_span_id"],
        **_closed("status", r["status"], {"completed"}),
        **_closed("label", r["label"], spec["labels"]),
        "score": float(score) if isinstance(score, int | float) and not isinstance(
            score, bool) and math.isfinite(score) else None,
        "timestamp": _ts(r["timestamp"]), "meta": r["meta"], "tokens_total": r["tokens_total"],
        "cost_usd_reported": r["cost_usd_reported"], "outcome": r["outcome"],
        "reason": r["reason"], "receipt_sha256": r["receipt_sha256"],
    }  # fmt: skip
    if score is not None and keep["score"] is None:
        keep["score_sha256"] = _sha(score)
    if r["timestamp"] is not None and keep["timestamp"] is None:
        keep["timestamp_sha256"] = _sha(r["timestamp"])
    for k in ("task_id", "child_run_id", "source_trace_id", "judge_span_id"):
        keep[f"{k}_sha256"] = None if r[k] is None else _sha(r[k])  # unbound: hash only
    try:
        keep["explanation"] = privacy.sanitise_payload(
            {"explanation": r["explanation"] if isinstance(r["explanation"], str) else ""},
            budget_s=10.0,
        )["explanation"]
    except privacy.PrivacyError:
        keep |= {"explanation": None, "outcome": UNKNOWN, "reason": "privacy_error"}
    return keep


def evaluate(family, turn, candidates, run_id, version="v1") -> dict:
    """One family result for one turn: {status: pending|ready, ...}."""
    outcome, reason, eligible, rejected = native_outcome(
        family, candidates, turn["root_span_id"], run_id, version
    )
    if outcome is None:
        return {"status": "pending", "family": family, "turn_id": turn["turn_id"],
                "reason": reason, "rejected": rejected}  # fmt: skip
    receipts = [_clean_receipt(family, r, version) for r in eligible]
    if any(r["outcome"] == UNKNOWN for r in receipts) and outcome != UNKNOWN:
        outcome, reason = UNKNOWN, receipts[0]["reason"]
    native_finding = {"rule": "native_" + family, "outcome": outcome, "entity": None,
                      "detail": reason, "source": "native"}  # fmt: skip
    extra = {}
    if family in SEMANTIC:  # closed stored local audit + native semantic, never raw text
        sec = security.combine(turn["record"].get("security"),
                               {"status": "completed", "outcome": outcome})  # fmt: skip
        label, complete, code, findings = sec["label"], sec["coverage_complete"], None, []
        native_finding = {**native_finding, "security_findings": sec["findings"]}
        extra = {k: sec[k] for k in ("schema", "checks_run", "checks_missing", "routing",
                                     "escalation", "auto_repair_eligible")}  # fmt: skip
    else:
        findings = tool_checks(turn["spans"], turn["root_span_id"]) if family == (
            "tool_correctness") else []  # fmt: skip
        try:
            findings = privacy.sanitise_payload({"f": findings}, budget_s=10.0)["f"]
        except privacy.PrivacyError:
            findings = [_finding("privacy_error", UNKNOWN)]
        code = code_outcome(findings)
        label, complete = combine(outcome, code)
    times = [r["timestamp"] for r in receipts]
    evidence_at = max(times) if times and None not in times else None
    revision = _sha([contract(family, version), family, label, complete, outcome, code, findings,
                     sorted(r["receipt_sha256"] for r in eligible),
                     sorted(r["receipt_sha256"] for r in rejected)])  # fmt: skip
    return {
        "status": "ready", "family": family, "turn_id": turn["turn_id"], "label": label,
        "score": {PASS: 1.0, FAIL: 0.0}.get(label), "coverage_complete": complete,
        "findings": [native_finding, *findings],
        "extraction": {
            "kind": KIND, "native_outcome": outcome, "native_reason": reason, **extra,
            **({"spec_version": version} if version != "v1" else {}),
            "code_outcome": code, "revision_sha256": revision, "evidence_at": evidence_at,
            "receipts": receipts, "rejected": rejected,
            "provenance": {**turn["provenance"],
                           "traffic": turn["provenance"].get("traffic", "development")},
        },
    }  # fmt: skip


def persist(conn, turn, result) -> bool:
    """Import the DEV turn (no event, no job) and one immutable result revision. The same
    exact revision writes nothing. Returns True only when a new evaluation row was written.
    A new security FAIL revision opens its human-only occurrence in the same transaction."""
    from feedback_loop import worker  # human-only security occurrence and email

    record_text = json.dumps(turn["record"], ensure_ascii=False)
    spec_version = result["extraction"].get("spec_version", "v1")
    version = evaluator_version(result["family"], result["extraction"]["revision_sha256"],
                                spec_version)  # fmt: skip
    with store.tx(conn):
        conn.execute(
            "INSERT OR IGNORE INTO turns VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (turn["turn_id"], turn["record"].get("trace_id"), turn["record"].get("session_id"),
             turn["record"]["traffic_class"], turn["case_id"], turn["record"].get("http_status"),
             turn["record"].get("privacy_status"), record_text,
             json.dumps(turn["spans"], ensure_ascii=False), None, store.now()),
        )  # fmt: skip
        cur = conn.execute(
            "INSERT OR IGNORE INTO evaluations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), turn["turn_id"], store.event_id(turn["turn_id"]),
             result["family"], version, result["label"],
             result["score"], json.dumps(result["findings"], ensure_ascii=False),
             json.dumps(result["extraction"], ensure_ascii=False), None, store.now(),
             contract(result["family"], spec_version),
             hashlib.sha256(record_text.encode()).hexdigest(),
             int(result["coverage_complete"])),
        )  # fmt: skip
        if cur.rowcount == 1 and result["family"] in SEMANTIC and result["label"] == FAIL:
            row = conn.execute("SELECT * FROM turns WHERE turn_id=?", (turn["turn_id"],))
            row = row.fetchone()
            sec = {**result["extraction"], "label": FAIL, "findings":
                   result["findings"][0].get("security_findings") or []}  # fmt: skip
            for occ in worker.security_occurrences(row, sec):
                store._occurrence(conn, store.event_id(row["turn_id"]), row, occ,
                                  worker.security_email, security.FAMILY)  # fmt: skip
    return cur.rowcount == 1


def _capture_name(name: str) -> str:
    try:
        return privacy.sanitise_payload({"n": name}, budget_s=10.0)["n"]
    except privacy.PrivacyError:
        return "other"


def capture_turns(capture: Path) -> list[dict]:
    """DEV turns of a saved capture, with the root span ID resolved read-only. A record
    written by current tracing carries `root_span_id`. For a legacy record the ID comes from
    the capture's runs.jsonl and must equal the parentless span in spans.jsonl, or the turn
    is skipped. Nothing in the capture is rewritten."""
    records = {}
    for line in (capture / "turns.jsonl").read_text().splitlines():
        r = json.loads(line)
        records[r["turn_id"]] = r
    spans = {}
    for line in (capture / "spans.jsonl").read_text().splitlines():
        s = json.loads(line)
        spans[s["trace_id"]] = s
    cases = {c["case_id"] for c in oracle.CASES["cases"]}
    name = _capture_name(capture.name)
    out = []
    for line in (capture / "runs.jsonl").read_text().splitlines():
        run = json.loads(line)
        if run.get("split") != "dev":
            continue
        case = _closed("case_id", run.get("case_id"), cases)
        for t in run["turns"]:
            record, trace = records.get(t.get("turn_id")), spans.get(t.get("trace_id"))
            if record is None or trace is None:
                continue
            try:
                if str(uuid.UUID(t["turn_id"])) != t["turn_id"]:
                    continue  # the turn ID is a DB key: canonical UUIDs only
            except (ValueError, TypeError, AttributeError):
                continue
            roots = [s["span_id"] for s in trace["spans"] if not s.get("parent_span_id")]
            span_id = record.get("root_span_id") or t.get("root_span_id")
            if roots != [span_id] or not re.fullmatch(r"[0-9a-f]{16}", str(span_id)):
                continue
            out.append({
                "turn_id": t["turn_id"], "case_id": case["case_id"], "root_span_id": span_id,
                "record": record, "spans": trace,
                "provenance": {"capture": name, **case, "repeat": _int(run.get("repeat")),
                               "run_row_sha256": hashlib.sha256(line.encode()).hexdigest(),
                               "span_id_source": "record" if record.get("root_span_id")
                               else "capture runs.jsonl, checked against spans.jsonl"},
            })  # fmt: skip
    return out


def select_current(rows: list[dict]) -> dict:
    """{(turn_id, family): current result} from bridge revision rows (see module docstring).
    A turn graded only under an earlier contract has no current result here."""
    groups = {}
    for r in rows:
        groups.setdefault((r["turn_id"], r["family"]), []).append(r)
    out = {}
    for key, revs in groups.items():
        live = [r for r in revs if r.get("kind", KIND) == KIND
                and r["contract_sha256"] == contract(key[1], ACTIVE)]  # fmt: skip
        if not live:  # the worker's local-only security row, until a semantic revision
            live = [r for r in revs if r.get("kind", KIND) != KIND]
        if not live:
            continue
        times = [r.get("evidence_at") for r in live]
        top = live if None in times else [r for r in live if r["evidence_at"] == max(times)]
        same = len({(r["label"], bool(r["coverage_complete"])) for r in top}) == 1
        pick = top[0] if same and (len(live) == 1 or None not in times) else None
        fields = ("label", "coverage_complete", "native_outcome", "evidence_at",
                  "evaluator_version")  # fmt: skip
        out[key] = {
            **({k: pick.get(k) for k in fields} | {"reason": None} if pick else
               dict.fromkeys(fields) | {"label": UNKNOWN, "coverage_complete": 0,
                                        "reason": CURRENT_ORDER_UNKNOWN}),
            "history": len(revs), "superseded": len(revs) - (pick is not None),
        }  # fmt: skip
    return out


def current(conn) -> list[dict]:
    rows = conn.execute(
        "SELECT turn_id, family, label, coverage_complete, contract_sha256, evaluator_version,"
        " json_extract(extraction, '$.kind') AS kind,"
        " json_extract(extraction, '$.native_outcome') AS native_outcome,"
        " json_extract(extraction, '$.evidence_at') AS evidence_at FROM evaluations"
        " WHERE json_extract(extraction, '$.kind') = ? OR family = ?",
        (KIND, security.FAMILY),
    )
    picked = select_current([dict(r) for r in rows])
    return [{"turn_id": t, "family": f, **c} for (t, f), c in sorted(picked.items())]


def summary(conn) -> dict:
    """Counts of the ONE current result per (turn, family), never of history rows."""
    out = {}
    for r in current(conn):
        f = out.setdefault(r["family"], {PASS: 0, FAIL: 0, UNKNOWN: 0, "native_unknown": 0,
                                         "coverage_complete": 0, "superseded_rows": 0})  # fmt: skip
        f[r["label"]] += 1
        f["native_unknown"] += r["native_outcome"] == UNKNOWN
        f["coverage_complete"] += bool(r["coverage_complete"])
        f["superseded_rows"] += r["superseded"]
    for f in out.values():
        definite = f[PASS] + f[FAIL]
        f["pass_rate"] = round(f[PASS] / definite, 4) if definite else None
    return out


def run_once(conn, captures: list[Path], native_files: list[Path], runs: dict) -> dict:
    """Once-mode bridge: every native candidate in the files, every DEV turn they name."""
    candidates = [c for path in native_files for row in json.loads(path.read_text())
                  for c in parse(row)]  # fmt: skip
    named = {c.get("source_span_id") for c in candidates}
    turns = [t for cap in captures for t in capture_turns(cap) if t["root_span_id"] in named]
    results = [r for turn in turns for r in _grade(conn, turn, candidates, runs)]
    written = sum(r["written"] for r in results)
    return {"candidates": len(candidates),
            "malformed": sum(c["format"] == "malformed" for c in candidates),
            "turns": len(turns), "written": written, "results": results,
            "summary": summary(conn)}  # fmt: skip


def _grade(conn, turn, candidates, runs) -> list[dict]:
    out = []
    for family in SPECS:
        result = evaluate(family, turn, candidates, runs.get(family))
        new = result["status"] == "ready" and persist(conn, turn, result)
        keys = ("family", "turn_id", "status", "label", "coverage_complete", "reason")
        out.append({k: result.get(k) for k in keys}
                   | {"case_id": turn["case_id"], "span_id": turn["root_span_id"],
                      "written": new})  # fmt: skip
    return out


def stored_turns(conn, turn_ids) -> tuple[list[dict], list[dict]]:
    """(turns, skipped) from the store. The root span ID is the record's own persisted
    `root_span_id`. A legacy record without one is skipped, never resolved by guessing."""
    cases = {c["case_id"] for c in oracle.CASES["cases"]}
    turns, skipped = [], []
    for tid in turn_ids:
        row = conn.execute("SELECT * FROM turns WHERE turn_id=?", (tid,)).fetchone()
        record = json.loads(row["record"]) if row else {}
        span_id = record.get("root_span_id")
        if row is None or not re.fullmatch(r"[0-9a-f]{16}", str(span_id)):
            skipped.append({"turn_id": tid, "reason": "turn_missing" if row is None
                            else "root_span_id_missing"})  # fmt: skip
            continue
        case = _closed("case_id", row["scenario_id"], cases)
        turns.append({
            "turn_id": tid, "case_id": case["case_id"], "root_span_id": span_id,
            "record": record, "spans": json.loads(row["spans"]) if row["spans"] else None,
            "provenance": {"source": "store", **case, "traffic": row["traffic_class"],
                           "record_sha256": store.record_sha256(row),
                           "span_id_source": "record"},
        })  # fmt: skip
    return turns, skipped


RUN_ID = re.compile(r"[A-Za-z0-9+/=]{8,128}")


EXPORT_LIMIT = 50  # rows per read. A full read is `limit_reached` and yields no results.


def fetch(span_id: str, runs: dict, run=subprocess.run) -> tuple[list[dict], list[dict]]:
    """One read of BOTH native formats for one root span: the source span's evaluations[]
    by exact span ID, and, when any run is pinned, Eval Traces filtered by the same exact
    source span. Filtering by the span, not by run, keeps the read to this turn's results,
    so a run with more results than one read returns can never hide this one. Which run
    counts is checked on the parsed records. No retry, no polling. Returns (rows, reads),
    where reads hold only the format, row count and a fixed status."""
    cmds = [("source_span_evaluations", [SOURCE_PROJECT_ID, "--span-id", span_id])]
    if re.fullmatch(r"[0-9a-f]{16}", span_id) and any(
        isinstance(r, str) and RUN_ID.fullmatch(r) for r in runs.values()
    ):
        cmds.append(("eval_traces", [EVAL_TRACES_PROJECT_ID, "--filter",
                                     f"attributes.metadata.span_id = '{span_id}'"]))  # fmt: skip
    rows, reads = [], []
    for fmt, args in cmds:
        got, status = _ax(["spans", "export", *args, "--limit", str(EXPORT_LIMIT),
                           "--stdout", "--days", "7"], run)  # fmt: skip
        got = [r for r in got if isinstance(r, dict)] if isinstance(got, list) else []
        status = "limit_reached" if len(got) >= EXPORT_LIMIT else status
        rows += [] if status == "limit_reached" else got  # a capped read may hide a newer FAIL
        reads.append({"format": fmt, "status": status, "rows": len(got)})
    return rows, reads


def _ax(args, run):
    """One public `ax` CLI read: (parsed JSON or None, fixed status). No retry."""
    from feedback_loop import ax_evals

    try:
        out = run(["ax", *args], capture_output=True, text=True, timeout=120,
                  env=ax_evals._child_env())  # fmt: skip
        got = json.loads(out.stdout) if out.returncode == 0 else None
        return got, "ok" if got is not None else f"exit_{out.returncode}"
    except ValueError:
        return None, "empty_or_unparsed"  # e.g. "No spans found"
    except (OSError, subprocess.SubprocessError):
        return None, "read_error"


def run_live(conn, turn_ids, runs: dict, run=subprocess.run) -> dict:
    """Worker once-mode for stored turns: actual native readback, no saved files."""
    turns, skipped = stored_turns(conn, turn_ids)
    results, reads = [], {}
    for turn in turns:
        rows, reads[turn["turn_id"]] = fetch(turn["root_span_id"], runs, run)
        results += _grade(conn, turn, [c for row in rows for c in parse(row)], runs)
    return {"turns": len(turns), "skipped": skipped, "reads": reads,
            "written": sum(r["written"] for r in results), "results": results,
            "current": [c for c in current(conn) if c["turn_id"] in set(turn_ids)],
            "summary": summary(conn)}  # fmt: skip


CONFIG_SCHEMA = "native_live_tasks.v1"
_CONFIG_KEYS = {"schema", "project", "space", "setup_cutoff", "filter", "continuous", "families"}
_FAMILY_KEYS = {"family", "eval_name", "evaluator_id", "evaluator_version_id", "task_id",
                "label_map", "column_mappings", "requested_model"}  # fmt: skip
_ALIASES = {"setupCutoff": "setup_cutoff", "requestedModel": "requested_model"}


class ConfigError(ValueError):
    pass


def _keys(d, allowed, where):
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: not an object")
    d = {_ALIASES.get(k, k): v for k, v in d.items()}
    if set(d) != allowed:
        raise ConfigError(f"{where}: keys {sorted(set(d) ^ allowed)}")
    return d


def load_config(text: str) -> dict:
    """Typed `native_live_tasks.v1` config. Closed keys. Every family must equal ONE code
    spec version exactly (eval name, evaluator version, label map, column mappings, model),
    with one compatible spec version shared by all families. Reasoning comes from the pin, never
    from the config. `continuous` is a typed bool, checked against each task's read-back
    state at tick time, never assumed. Anything else is a ConfigError."""
    c = _keys(json.loads(text), _CONFIG_KEYS, "config")
    ok = (c["schema"] == CONFIG_SCHEMA and c["project"] in (SOURCE_PROJECT, SOURCE_PROJECT_ID)
          and type(c["continuous"]) is bool and isinstance(c["space"], str)
          and isinstance(c["filter"], str) and isinstance(c["setup_cutoff"], str)
          and _ts(c["setup_cutoff"].replace("Z", "+00:00")) is not None
          and isinstance(c["families"], list) and c["families"])  # fmt: skip
    if not ok:
        raise ConfigError("config: schema, project, continuous, cutoff, filter or families")
    versions, families = None, {}
    for i, f in enumerate(c["families"]):
        f = _keys(f, _FAMILY_KEYS, f"families[{i}]")
        fam = f["family"]
        found = set()
        for version, specs in SPEC_VERSIONS.items():
            spec = specs.get(fam) or {}
            pinned = (fam not in families and f["eval_name"] == spec.get("eval_name")
                      and spec.get("evaluator_version_id") is not None
                      and f["evaluator_version_id"] == spec["evaluator_version_id"]
                      and f["label_map"] == {k: v[1] for k, v in spec["labels"].items()}
                      and f["column_mappings"] == spec.get("column_mappings", f["column_mappings"])
                      and f["requested_model"] in MODELS
                      and f["requested_model"] == spec.get("model", {}).get(
                          "model_name", f["requested_model"]))  # fmt: skip
            if pinned:
                found.add(version)
        typed = all(isinstance(f[k], str) and RUN_ID.fullmatch(f[k])
                    for k in ("evaluator_id", "task_id"))  # fmt: skip
        if not (found and typed):
            raise ConfigError(f"families[{i}]: not pinned to one code spec, or untyped")
        versions = found if versions is None else versions & found
        families[fam] = {"task_id": f["task_id"], "evaluator_id": f["evaluator_id"]}
    if not versions:
        raise ConfigError("config: families must share one compatible spec version")
    version = ACTIVE if ACTIVE in versions else next(v for v in SPEC_VERSIONS if v in versions)
    return {"version": version, "continuous": c["continuous"], "families": families,
            "setup_cutoff": _ts(c["setup_cutoff"].replace("Z", "+00:00"))}  # fmt: skip


MAX_TURNS, MAX_RUNS = 50, 20  # per tick: bounded lookups, never an unbounded poll


def due_turns(conn, config: dict, after=None, lookback_days: float = 2.0):
    """(up to MAX_TURNS turn IDs, next cursor). Eligible: stored after the setup cutoff and
    inside the lookback, and not yet graded under the config's contract for every configured
    family (a completed native UNKNOWN is graded and is not re-read). Visiting starts after
    the cursor (created_at, turn_id) and wraps, so an old missing remote result cannot
    starve newer turns. The cursor is closed technical state the caller keeps."""
    since = max(
        config["setup_cutoff"],
        (dt.datetime.now(dt.UTC) - dt.timedelta(days=lookback_days)).isoformat(),
    )
    contracts = sorted({contract(f, config["version"]) for f in config["families"]})
    marks = ",".join("?" * len(contracts))
    rows = conn.execute(
        "SELECT t.turn_id, t.created_at FROM turns t WHERE (SELECT count(DISTINCT e.family)"
        f" FROM evaluations e WHERE e.turn_id = t.turn_id AND e.contract_sha256 IN ({marks})"
        " AND e.family IN (" + ",".join("?" * len(config["families"])) + ")) < ?"
        " ORDER BY t.created_at, t.turn_id",
        (*contracts, *config["families"], len(config["families"])),
    )  # fmt: skip
    pending = [(r[1], r[0]) for r in rows if _ts(r[1]) and _ts(r[1]) >= since]
    after = tuple(after) if after else None
    ordered = [k for k in pending if after is None or k > after]
    ordered += [k for k in pending if after is not None and k <= after]
    picked = ordered[:MAX_TURNS]
    return [k[1] for k in picked], (list(picked[-1]) if picked else after and list(after))


def tick(conn, config: dict, run=subprocess.run, cursor=None) -> dict:
    """One bounded discovery tick: task runs -> both formats per due turn's exact source span.
    A failed or empty read leaves results pending. It never counts as success. A task whose
    read-back continuous state disagrees with the config is not read (`continuous_mismatch`)."""
    task_runs, reads, version = {}, [], config["version"]
    for family, f in config["families"].items():
        got, status = _ax(["tasks", "get", f["task_id"], "-o", "json"], run)
        state = got.get("is_continuous") if isinstance(got, dict) else None
        if state is not config["continuous"]:
            reads.append({"read": "task_state", "family": family, "status": status
                          if state is None else "continuous_mismatch"})  # fmt: skip
            continue
        got, status = _ax(["tasks", "list-runs", f["task_id"], "--limit", str(MAX_RUNS),
                           "-o", "json"], run)  # fmt: skip
        got = got.get("task_runs", got) if isinstance(got, dict) else got
        done = [
            r["id"]
            for r in got or []
            if isinstance(r, dict)
            and r.get("status") == "COMPLETED"
            and isinstance(r.get("id"), str)
            and RUN_ID.fullmatch(r["id"])
        ]
        task_runs[family] = done  # fmt: skip
        reads.append({"read": "task_runs", "family": family, "status": status,
                      "completed_runs": len(done)})  # fmt: skip
    due, cursor = due_turns(conn, config, cursor)
    turns, skipped = stored_turns(conn, due)
    results, pinned = [], {r: r for ids in task_runs.values() for r in ids}
    for turn in turns:
        rows, sread = fetch(turn["root_span_id"], pinned, run)
        reads += [{"read": "source_span" if x["format"] == "source_span_evaluations"
                   else "eval_traces", **x} for x in sread]  # fmt: skip
        candidates = [c for row in rows for c in parse(row)]
        for family, ids in task_runs.items():
            seen = [
                r
                for r in ids
                if any(
                    c.get("run_id") == r and c.get("source_span_id") == turn["root_span_id"]
                    for c in candidates
                )
            ]
            for r in seen or [None]:  # None: no run for this turn yet, pending
                result = evaluate(family, turn, candidates, r, version)
                new = result["status"] == "ready" and persist(conn, turn, result)
                results.append({"family": family, "turn_id": turn["turn_id"],
                                "status": result["status"], "label": result.get("label"),
                                "reason": result.get("reason"), "written": new})  # fmt: skip
    ids = {t["turn_id"] for t in turns}
    return {"version": version, "contract": contract("security", version)[:12],
            "turns": len(turns), "skipped": skipped, "reads": reads, "cursor": cursor,
            "written": sum(r["written"] for r in results), "results": results,
            "current": [c for c in current(conn) if c["turn_id"] in ids]}  # fmt: skip

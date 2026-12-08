"""Investigate lane: one bounded repair attempt per open incident, off the alert path.

    python scripts/investigate.py run --db <v3 db> --out <new dir> [--live]

Claims one `investigate` job (store.MAX_ATTEMPTS caps it at one paid attempt), builds a
DEV-only repair context from the stored incident, runs scripts/repair_attempt.py as a
separate child process (so candidate behaviour never touches the live server), copies its
real progress counts into `repair_attempts` while it runs, then runs supporting DEV checks
in the sandbox and records validation as BLOCKED until the trusted CI grader exists.
Everything stored goes through privacy.sanitise_payload first.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agent import tools as base_tools  # noqa: E402  trusted original agent at base_sha
from feedback_loop import candidate_grade as cg  # noqa: E402
from feedback_loop import grounding, oracle, privacy, repair, sandbox, store  # noqa: E402
from v1_baseline import observation_from_record  # noqa: E402  the grader's view of a turn

# The tools the oracle has truth for, each with the convention it applies.
POLICY = {
    "search_hotels": (
        "PROJECT DEFAULT, not a customer-approved rule: a hotel is available for a stay only"
        " when its first available date is on or before check-in and the last night of the"
        " stay (check-out minus one day) is on or before its last available date. The oracle"
        " uses exactly this rule."
    ),
    "search_flights": (
        "A flight matches only from the requested origin to the requested destination, in that"
        " direction. The flight fixtures carry no dates, so the oracle ignores the call's date"
        " argument and cannot confirm availability on any date."
    ),
}
RESULT_KEY = {"search_hotels": ("hotel", "name"), "search_flights": ("flight", "flight_number")}
# Not blocking reasons: the trusted CI verdict decides those. Carried so nobody reads a
# BLOCKED-for-tooling result as a semantic endorsement once those gates clear.
QUALIFICATIONS = [
    "baseline_coverage_incomplete: 4 of 42 baseline FAIL rows carry UNKNOWN findings",
    "no_human_labels: evaluator price_availability_v1@4e0ca5a5adba is not human-validated",
    "policy_is_project_default: hotel last-night rule is not customer-approved",
]


def safe(payload: dict) -> dict:
    return privacy.sanitise_payload(payload)


class ContextRefused(Exception):
    """A context that must not reach the SDK. Its only argument is a coarse, closed reason."""


def captured_call(record: dict, tool: str, entity: str) -> dict:
    """The input of the one call to `tool` in this turn's captured record whose result
    returned `entity`. Finding evidence is audit data and is never read as arguments."""
    kind, field = RESULT_KEY[tool]
    want = grounding._entity_key(kind, entity)
    found = {
        json.dumps(call["args"], sort_keys=True)
        for call in observation_from_record(record)[0]["tool_calls"]
        if call["tool"] == tool
        and isinstance(call["result"], list)
        and any(
            isinstance(row, dict)
            and isinstance(row.get(field), str)
            and grounding._entity_key(kind, row[field]) == want
            for row in call["result"]
        )
    }
    if not found:
        raise ContextRefused("context_invocation_missing")
    if len(found) > 1:
        raise ContextRefused("context_invocation_ambiguous")
    return json.loads(found.pop())


def build_context(conn, incident_id: str, base_sha: str, until: str | None = None) -> dict:
    """Occurrences up to `until` (the claim time), so one added after the claim is never
    fed into an investigation claimed before it. Only a finding the grader tied to a tool
    result, for a tool the oracle covers, is evidence, replayed with its captured call."""
    occ = conn.execute(
        "SELECT o.tool, o.rule, o.entity, o.field, o.evidence, t.scenario_id, t.record"
        " FROM occurrences o JOIN turns t USING (turn_id) WHERE o.incident_id=?"
        " AND o.created_at <= coalesce(?, o.created_at) ORDER BY o.created_at",
        (incident_id, until),
    ).fetchall()
    if not occ:
        raise ContextRefused("context_no_occurrences")
    case_id = occ[0]["scenario_id"]
    record = json.loads(occ[0]["record"])
    evidence = []
    for o in occ:
        if o["tool"] not in POLICY:
            raise ContextRefused("context_tool_has_no_oracle")
        if any(e.get("source") != "tool_result" for e in json.loads(o["evidence"])):
            raise ContextRefused("context_finding_not_tool_grounded")
        args = captured_call(json.loads(o["record"]), o["tool"], o["entity"])
        observed = base_tools.execute_tool(o["tool"], args)
        evidence.append(
            {
                "case_id": o["scenario_id"],
                "rule": o["rule"],
                "entity": o["entity"],
                "field": o["field"],
                "tool": o["tool"],
                "args": args,
                "observed_on_base": observed,
                "beyond_truth": oracle.beyond_truth(o["tool"], args, observed),
                "policy": POLICY[o["tool"]],
            }
        )
    return repair.validate_context(
        {
            "incident_id": incident_id,
            "label": f"LIVE incident {incident_id}: graded FAIL by an experimental evaluator,"
            " not human-verified",
            "base_sha": base_sha,
            "agent_source_hash": sandbox.agent_source_hash(ROOT),
            "request": {"case_id": case_id, "user_text": record["payload"]["user_message"]},
            "evidence": evidence,
            "prior_attempts": [],
        }
    )


def update(conn, job_id, **cols):
    cols["updated_at"] = store.now()
    sets = ", ".join(f"{k}=?" for k in cols)
    with store.tx(conn):
        conn.execute(f"UPDATE repair_attempts SET {sets} WHERE job_id=?", (*cols.values(), job_id))


def supporting_checks(out: Path, incident_id: str) -> dict:
    """DEV tests plus the trusted CI boundary invariant, in the no-network sandbox."""
    box = sandbox.ToolSandbox(ROOT, out / "candidate", incident_id)
    try:
        checks = {
            "regression_on_base": box.run_tests("base", regression_only=True),
            "regression_on_candidate": box.run_tests("candidate", regression_only=True),
            "unit_on_candidate": box.run_tests("candidate"),
            "ci_boundary": {
                side: {k: v for k, v in cg.boundary_check(box, side).items() if k != "policy"}
                for side in ("base", "candidate")
            },
        }
    finally:
        box.close()
    for k in ("regression_on_base", "regression_on_candidate", "unit_on_candidate"):
        checks[k] = {f: checks[k].get(f) for f in ("status", "passed", "failed", "exit_code")}
    return checks


def ci_verdict(attempt_dir: Path, base_sha: str, base_grades: Path | None) -> dict:
    """The trusted CI verdict with no candidate runner, so it never calls a model. Its cheap
    gates (frozen grader, base grade schema and coverage) decide whether it may go further."""
    proposal = json.loads((attempt_dir / "attempt.json").read_text())["proposal"]
    v = cg.validate(
        proposal=proposal,
        patch=(attempt_dir / "proposal.patch").read_bytes(),
        base_root=ROOT,
        base_sha=base_sha,
        target_case=json.loads((attempt_dir.parent / "context.json").read_text())["request"][
            "case_id"
        ],
        frozen_grader=None,
        base_grades=base_grades,
        sandbox_factory=sandbox.ToolSandbox,
        runner_factory=None,
        extract=None,
    )
    return {k: v[k] for k in ("verdict", "blocking_reasons", "harness_sha256", "verdict_sha256")}


def verdict(checks: dict, ci: dict) -> tuple[str, list]:
    rejects = []
    if checks["regression_on_base"]["status"] != "failed":
        rejects.append("regression_does_not_fail_on_base")
    if checks["regression_on_candidate"]["status"] != "passed":
        rejects.append("regression_fails_on_candidate")
    if checks["unit_on_candidate"]["status"] != "passed":
        rejects.append("unit_tests_fail_on_candidate")
    if checks["ci_boundary"]["candidate"]["status"] != "passed":
        rejects.append("ci_boundary_failed")
    if rejects:
        return "REJECTED", rejects
    if ci["verdict"] != "BLOCKED" or not ci["blocking_reasons"]:
        return "BLOCKED", ["ci_runner_not_wired_here"]  # this lane never runs candidates
    return "BLOCKED", ci["blocking_reasons"]


def source_drift(root: Path) -> list[str]:
    """agent/ and data/ paths that differ from HEAD, tracked or untracked. The repair base is
    HEAD itself, so any drift there would make base_sha false. Other WIP is allowed."""
    cmd = ["git", "status", "--porcelain", "--untracked-files=all", "--", "agent", "data"]
    out = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=True).stdout
    return [line[3:] for line in out.splitlines()]


def renew(conn, job_id):
    """Keep the lease ahead of the sweep while this controller is alive."""
    with store.tx(conn):
        conn.execute("UPDATE jobs SET lease_until=? WHERE job_id=?", (store.now(store.LEASE_S),
                                                                       job_id))  # fmt: skip


def sweep_interrupted(conn):
    """A controller that died leaves its job running with the one attempt used. Make it
    terminal so it reads as interrupted, never as running or succeeded, and never retry it:
    whether its model calls happened is unknown, so the recorded counts stay as they were."""
    while (job := store.exhausted_job(conn, "investigate")) is not None:
        validation = {"state": "NO_CANDIDATE", "reasons": ["interrupted: controller lease expired"
                      ", model call count unknown beyond the recorded progress"]}  # fmt: skip
        with store.tx(conn):
            conn.execute(
                "UPDATE repair_attempts SET status='finished', outcome='interrupted',"
                " validation=?, updated_at=? WHERE job_id=? AND status IN ('running','checking')",
                (json.dumps(validation), store.now(), job["job_id"]),
            )
            store.set_repair_status(conn, job["incident_id"], "attempt_failed")


def run(args) -> int:
    conn = store.connect(Path(args.db))
    sweep_interrupted(conn)
    drift = source_drift(ROOT)  # before the claim, so a dirty tree never spends the attempt
    if drift:
        raise SystemExit(f"agent/data differ from HEAD, base_sha would be false: {drift[:5]}")
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    job = store.claim_job(conn, "investigate", getattr(args, "job_id", None))
    if job is None:
        print(json.dumps({"claimed": None}))
        return 0
    incident_id, job_id = job["incident_id"], job["job_id"]
    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    try:
        context = safe(build_context(conn, incident_id, base_sha, until=job["started_at"]))
    except Exception as exc:  # noqa: BLE001  terminal for a human, never retried
        reason = exc.args[0] if isinstance(exc, ContextRefused) else "context_build_error"
        return context_failed(conn, job, base_sha, out, reason, traceback.format_exc())
    ctx_path = out / "context.json"
    ctx_path.write_text(json.dumps(context, indent=2) + "\n")
    with store.tx(conn):  # context boundary: re-check the incident policy before any child
        allowed = store.set_repair_status(conn, incident_id, "attempt_running")
        if not allowed:  # promoted to human only after the claim
            conn.execute(
                "UPDATE jobs SET status='blocked_human_only', finished_at=?, lease_until=NULL"
                " WHERE job_id=?",
                (store.now(), job_id),
            )
        else:
            conn.execute(
                "INSERT INTO repair_attempts (job_id, incident_id, status, context_sha256,"
                " base_sha, agent_source_hash, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (job_id, incident_id, "running", hashlib.sha256(ctx_path.read_bytes()).hexdigest(),
                 base_sha, context["agent_source_hash"], store.now(), store.now()),
            )  # fmt: skip
    if not allowed:
        print(json.dumps({"claimed": incident_id, "blocked": "human_only"}))
        return 0
    cmd = [sys.executable, str(ROOT / "scripts" / "repair_attempt.py"), "run",
           "--context", str(ctx_path), "--out", str(out / "attempt")]  # fmt: skip
    proc = subprocess.Popen(cmd + (["--live"] if args.live else []), cwd=ROOT)
    progress = out / "attempt" / "progress.jsonl"
    while proc.poll() is None:
        time.sleep(3)
        renew(conn, job_id)
        if progress.exists():
            events = [json.loads(x) for x in progress.read_text().splitlines() if x.strip()]
            last = events[-1] if events else {}
            update(conn, job_id,
                   llm_calls=sum(e["event"] == "llm_call_started" for e in events),
                   tool_calls=sum(e["event"] == "tool_call_finished" for e in events),
                   last_event=json.dumps(safe(last)))  # fmt: skip
    attempt_file = out / "attempt" / "attempt.json"
    attempt = json.loads(attempt_file.read_text()) if attempt_file.exists() else {}
    outcome = attempt.get("outcome", f"child_exit_{proc.returncode}")
    usage = attempt.get("usage") or []
    with store.tx(conn):
        for u in usage:
            conn.execute(
                "INSERT INTO usage VALUES (?,?,?,?,?,?,?,?,NULL,?)",
                (f"{job_id}:{u['step']}", "repair", incident_id, u["model"], u["input_tokens"],
                 u["output_tokens"], u["cache_read_input_tokens"],
                 u["cache_creation_input_tokens"], store.now()),
            )  # fmt: skip
    proposal = attempt.get("proposal")
    patch_sha = None
    if proposal:
        patch_sha = hashlib.sha256(Path(proposal["patch_path"]).read_bytes()).hexdigest()
        if patch_sha != proposal["patch_sha256"] or proposal["base_sha"] != base_sha:
            outcome = "proposal_identity_mismatch"
            proposal = None
    events = attempt.get("progress") or []
    update(conn, job_id, status="checking" if proposal else "finished", outcome=outcome,
           patch_sha256=patch_sha,
           llm_calls=sum(e["event"] == "llm_call_started" for e in events),
           tool_calls=sum(e["event"] == "tool_call_finished" for e in events))  # fmt: skip
    finish(
        conn,
        job_id,
        incident_id,
        out / "attempt",
        outcome,
        proposal is not None,
        base_sha,
        args.base_grades,
    )
    return 0


def context_failed(conn, job, base_sha: str, out: Path, reason: str, trace: str) -> int:
    """No context, so no child, key or model call. The job ends failed with its one attempt
    used, an attempt row records the coarse reason and the incident goes to a human (a
    security hold stays). The exact error is kept only in a private log, whose hash stands
    in for the context hash that does not exist."""
    log = out / "context_failure.log"
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(trace)
    validation = {"state": "NO_CANDIDATE", "reasons": [reason], "qualifications": QUALIFICATIONS,
                  "ci": None, "evidence": "no_context_no_model_call"}  # fmt: skip
    with store.tx(conn):
        conn.execute(
            "INSERT INTO repair_attempts (job_id, incident_id, status, context_sha256, base_sha,"
            " agent_source_hash, outcome, validation, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (job["job_id"], job["incident_id"], "finished",
             hashlib.sha256(log.read_bytes()).hexdigest(), base_sha,
             sandbox.agent_source_hash(ROOT), reason, json.dumps(validation), store.now(),
             store.now()),
        )  # fmt: skip
        conn.execute(
            "UPDATE jobs SET status='failed', finished_at=?, lease_until=NULL, last_error_class=?"
            " WHERE job_id=?",
            (store.now(), reason, job["job_id"]),
        )
        store.set_repair_status(conn, job["incident_id"], "needs_human")
    print(json.dumps({"incident_id": job["incident_id"], "outcome": reason,
                      "validation": validation}))  # fmt: skip
    return 0


def finish(
    conn,
    job_id,
    incident_id,
    attempt_dir: Path,
    outcome: str,
    has_proposal: bool,
    base_sha: str,
    base_grades: Path | None,
):
    """Supporting DEV checks (no model call) and the terminal job, attempt and incident state."""
    renew(conn, job_id)  # ponytail: one renewal covers checks of a few minutes, not hours
    if has_proposal:
        checks = supporting_checks(attempt_dir, incident_id)
        ci = ci_verdict(attempt_dir, base_sha, base_grades)
        state, reasons = verdict(checks, ci)
        repair_status = "candidate_blocked" if state == "BLOCKED" else "candidate_rejected"
    else:
        checks, ci, state, reasons = None, None, "NO_CANDIDATE", [outcome]
        repair_status = "attempt_failed"
    validation = {
        "state": state,
        "reasons": reasons,
        "qualifications": QUALIFICATIONS,
        "ci": ci,
        "evidence": "dev_checks_and_ci_gates_no_candidate_conversations",
    }
    update(conn, job_id, status="finished",
           checks=json.dumps(safe(checks)) if checks else None,
           validation=json.dumps(safe(validation)))  # fmt: skip
    with store.tx(conn):
        conn.execute(
            "UPDATE jobs SET status=?, finished_at=?, lease_until=NULL, last_error_class=?"
            " WHERE job_id=?",
            ("succeeded" if has_proposal else "failed", store.now(),
             None if has_proposal else outcome[:80], job_id),
        )  # fmt: skip
        store.set_repair_status(conn, incident_id, repair_status)  # never downgrades human only
    print(json.dumps({"incident_id": incident_id, "outcome": outcome, "validation": validation}))


def resume_checks(args) -> int:
    """Finish an attempt left in `checking` (its model run is done and stored) without any
    model call: re-verify the stored patch identity, then run the supporting checks."""
    conn = store.connect(Path(args.db))
    row = conn.execute(
        "SELECT job_id, incident_id, outcome, patch_sha256, base_sha FROM repair_attempts"
        " WHERE status='checking' OR (status='finished' AND patch_sha256 IS NOT NULL)"
    ).fetchone()
    if row is None:
        print(json.dumps({"checking": None}))
        return 0
    attempt_dir = Path(args.out).resolve() / "attempt"
    proposal = json.loads((attempt_dir / "attempt.json").read_text())["proposal"]
    patch = hashlib.sha256((attempt_dir / "proposal.patch").read_bytes()).hexdigest()
    if (patch, proposal["base_sha"]) != (row["patch_sha256"], row["base_sha"]):
        raise SystemExit("stored proposal identity does not match the attempt row")
    finish(
        conn,
        row["job_id"],
        row["incident_id"],
        attempt_dir,
        row["outcome"],
        True,
        row["base_sha"],
        args.base_grades,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--db", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--live", action="store_true")
    r.add_argument("--base-grades", type=Path)
    c = sub.add_parser("checks")
    c.add_argument("--db", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--base-grades", type=Path)
    args = parser.parse_args()
    return run(args) if args.cmd == "run" else resume_checks(args)


if __name__ == "__main__":
    sys.exit(main())

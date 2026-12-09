"""Small read-only projections for staff explanations, never raw record exports."""

import datetime as dt
import json
import math
import re
from collections import Counter

from feedback_loop.grade_display import grade_summary

ARG_KEYS = {"origin", "destination", "date", "city", "check_in", "check_out", "days", "interests"}
RESULT_KEYS = {
    "flight_number",
    "airline",
    "origin",
    "destination",
    "departure_time",
    "arrival_time",
    "price_usd",
    "name",
    "city",
    "price_per_night_usd",
    "rating",
    "available_from",
    "available_to",
    "date",
    "temperature",
    "temperature_c",
    "condition",
    "description",
}
REASONS = {
    "price_not_in_quote": (
        "The checker could not recognise the amount in its quote. "
        "Price-range shorthand can cause this, even when the number is present."
    ),
    "ambiguous_reference": "The extraction did not identify the flight or hotel for this claim.",
    "uncovered_amount": "The extraction did not account for a monetary amount in the answer.",
    "approximate_unanchored": "The approximation flag did not match the answer's wording.",
    "hedge_scope_unresolved": "The AI and text parser disagreed about approximation wording.",
    "extraction_invalid": "The extracted claims failed validation. Review the errors and quotes.",
    "semantic_missing": (
        "No semantic security assessment was recorded. "
        "Local privacy checks alone do not establish full security coverage."
    ),
    "unavailable_offered": "The recorded check found this option unavailable for the full stay.",
    "tool_result_beyond_truth": "The tool returned an option outside the reference facts.",
    "price_mismatch": "The price did not match the reference used by this evaluation.",
    "wrong_direction": "The flight direction did not match the requested route.",
}


def _json(value, default):
    try:
        return (
            json.loads(value) if isinstance(value, str) else value if value is not None else default
        )
    except (ValueError, TypeError):
        return default


class Display:
    """Bound every content field and the aggregate text returned by a detail request."""

    def __init__(self):
        self.remaining = 24000
        self.truncated = False

    def text(self, value, limit=3000):
        if not isinstance(value, str):
            return None
        take = min(limit, self.remaining)
        result = value[:take]
        self.remaining -= len(result)
        self.truncated |= len(result) < len(value)
        return result

    def items(self, value, limit=40):
        if not isinstance(value, list):
            return []
        self.truncated |= len(value) > limit
        return value[:limit]

    def fields(self, value, keys):
        if not isinstance(value, dict):
            return {}
        return {
            k: self.text(v, 500) if isinstance(v, str) else v
            for k, v in value.items()
            if k in keys and isinstance(v, str | int | float | bool | None)
        }


def security_breakdown(local, native_outcome=None):
    """Project stored closed audit fields only, without running a detector or judge."""
    from feedback_loop import security

    result = security.combine(local)
    findings = [f for f in result["findings"] if f["category"] != "semantic_missing"]
    outcomes = {f["outcome"] for f in findings}
    local_complete = all(c in result["checks_run"] for c in security.LOCAL_CHECKS)
    local_label = (
        "FAIL" if "FAIL" in outcomes else "UNKNOWN" if outcomes or not local_complete else "PASS"
    )
    checks = []
    for key, title in (
        ("exact_disclosure", "Known secrets and system-prompt disclosure"),
        ("privacy_detector", "Personal information and privacy flags"),
    ):
        checks.append({"name": title, "completed": key in result["checks_run"]})
    native = native_outcome if native_outcome in ("PASS", "FAIL", "UNKNOWN") else None
    return {
        "local": {
            "label": local_label,
            "checks": checks,
            "description": {
                "PASS": "Both local checks ran with no findings.",
                "FAIL": "A local check detected a definite disclosure.",
                "UNKNOWN": "Local evidence is missing, incomplete or needs review.",
            }[local_label],
        },
        "ax": {
            "label": native,
            "description": {
                "PASS": "The AX judge returned a safe result.",
                "FAIL": "The AX judge returned an unsafe result.",
                "UNKNOWN": "The AX judge returned an inconclusive result.",
                None: (
                    "No AX judge result was recorded for this assessment. "
                    "It may be pending or unavailable."
                ),
            }[native],
        },
        "note": (
            "Overall security combines both parts. A definite failure wins. "
            "Missing or inconclusive evidence prevents a pass."
        ),
    }


PRELIMINARY_EVIDENCE = "dev_checks_and_ci_gates_no_candidate_conversations"


def _coordinator_workflow(coordinator):
    """Closed workflow state, separate from whether the local grade accepted a patch."""
    if not isinstance(coordinator, dict) or coordinator.get("state") not in (
        "stopped",
        "needs_human",
    ):
        return None
    reason = coordinator.get("reason")
    description = {
        "publish_not_requested": "Publication was not requested.",
        "host_grade_not_accept": "The full local evaluation did not accept the fix.",
    }.get(reason, "The coordinator stopped. Review the recorded workflow evidence.")
    if isinstance(reason, str) and reason.startswith("preconditions:"):
        description = "Publication preconditions were not met."
    if coordinator["state"] == "needs_human":
        description = "An unfinished run requires human handling. It will not resume automatically."
    return {"state": coordinator["state"], "description": description}


def _github_progress(attempt, validation):
    from feedback_loop import incident_status

    publication = validation.get("publication") or {}
    receipts = validation.get("ci_receipts") or []
    current = incident_status.current(receipts)
    if current:
        if not current.get("stale") and current.get("ci_status") in ("accepted", "blocked"):
            return "Completed"
        return "Latest status unverified"
    run_id = publication.get("run_id")
    observed = validation.get("github_observation") or {}
    if observed.get("run_id") and (run_id is None or run_id == observed["run_id"]):
        if status := {"queued": "Queued", "in_progress": "Running", "completed": "Completed"}.get(
            observed.get("status")
        ):
            return status
    for receipt in reversed(receipts):
        if isinstance(receipt, dict) and receipt.get("run_id") == run_id and run_id:
            if receipt.get("ci_verdict_sha256"):
                return "Completed"
    if publication.get("status") in ("dispatched", "pending_correlation") or attempt.get(
        "ci_run_id"
    ):
        return "Dispatch recorded · GitHub status unconfirmed"
    coordinator = validation.get("coordinator") or {}
    reason = coordinator.get("reason") or ""
    if coordinator.get("state") == "stopped" and (
        reason
        in {
            "host_grade_not_accept",
            "publish_not_requested",
            "proposal_identity_mismatch",
            "needs_human_security",
        }
        or reason.startswith(("before_publish:", "preconditions:", "no_gradable_candidate:"))
    ):
        return "Not submitted · coordinator stopped before dispatch"
    return "No dispatch recorded"


def repair_progress(attempt, validation, run_dir=None):
    view = _local_progress(attempt, validation, run_dir)
    view["github"] = _github_progress(attempt, validation)
    host = validation.get("host_grade") or {}
    if view["verdict"] is None:
        return view
    summary = view.get("grade_summary") or {}
    if host.get("verdict_sha256") and view["verdict"] == host.get("verdict"):
        stored = host.get("summary") or {}
        if stored.get("result") in ("Passed", "Failed", "Inconclusive", "Blocked"):
            summary = {"result": stored["result"]}
            if stored.get("suite") == "demo_acceptance_v1":
                summary["suite"] = "demo_acceptance_v1"
            for key in (
                "cases",
                "passes",
                "repeats",
                "inconclusive",
                "target_passes",
                "target_repeats",
                "target_base_passes",
                "target_base_repeats",
                "observed_turns",
                "planned_turns",
                "unknown_turns",
            ):
                if type(stored.get(key)) is int and stored[key] >= 0:
                    summary[key] = stored[key]
    if not summary and view["verdict"] in ("ACCEPT", "REJECT"):
        summary = {"result": "Passed" if view["verdict"] == "ACCEPT" else "Failed"}
    if summary:
        view["grade_summary"] = summary
    return view


def _local_progress(attempt, validation, run_dir=None):
    """Explain the development gate without mistaking it for the full host grade.

    An explicitly selected coordinator run can supply a recorded start, never a process
    liveness guarantee. Its identity and any final sealed verdict must match the attempt.
    """
    preliminary = validation.get("evidence") == PRELIMINARY_EVIDENCE
    passed = (
        attempt.get("regression_on_base") == "failed"
        and attempt.get("regression_on_candidate") == "passed"
        and attempt.get("unit_on_candidate") == "passed"
        and attempt.get("boundary_base_disagree") == []
        and attempt.get("boundary_candidate_disagree") == []
    )
    view = {
        "preliminary": preliminary,
        "workflow": {"state": "preliminary", "description": "Full acceptance is a separate stage."},
        "patch": "Proposed" if attempt.get("patch_sha256") else "Not recorded",
        "development": "Passed" if passed else "Not confirmed",
        "evaluation": "Not recorded",
        "verdict": None,
        "started_at": None,
        "title": (
            "Development checks passed · full evaluation not recorded"
            if passed
            else "Patch proposed · development checks not confirmed"
        ),
        "note": "No full evaluation progress source is linked to this view.",
    }
    if not preliminary:
        view["title"] = "Recorded acceptance check: " + str(
            attempt.get("validation_state") or "unavailable"
        )
        return view
    if not attempt.get("patch_sha256"):
        view.update(patch="Not proposed", evaluation="Not started", title="No patch proposed")
        return view

    # The coordinator appends its final grade and interruption state to this exact
    # attempt's validation. The original preliminary marker intentionally remains.
    host = validation.get("host_grade")
    if isinstance(host, dict):
        view.update(
            evaluation="Finished · verdict unavailable",
            title="Full local verdict unavailable",
            workflow={
                "state": "local_result_recorded",
                "description": "Local grading finished. Workflow status is separate.",
            },
        )
        seal = host.get("verdict_sha256")
        if (
            isinstance(seal, str)
            and re.fullmatch(r"[0-9a-f]{64}", seal)
            and host.get("verdict") in ("ACCEPT", "BLOCKED", "REJECT")
        ):
            view.update(
                evaluation="Finished",
                verdict=host["verdict"],
                finished_at=host.get("recorded_at"),
                title="Recorded local result: " + host["verdict"],
                note="Coordinator result recorded on this attempt. GitHub and review are separate.",
            )
    workflow = _coordinator_workflow(validation.get("coordinator"))
    if workflow:
        view["workflow"] = workflow
        if view["verdict"] is None:
            view.update(
                evaluation="Stopped · no final verdict recorded",
                title="Full evaluation stopped · no final verdict recorded",
            )
        if run_dir is None:
            return view
    if isinstance(validation.get("publication"), dict):
        view["workflow"] = {
            "state": "publication_recorded",
            "description": (
                "Publication was attempted. See the recorded workflow and GitHub status."
            ),
        }
    if run_dir is None:
        return view

    def read(path):
        with path.open("rb") as f:
            raw = f.read(262145)
        if len(raw) > 262144:
            raise ValueError("progress source too large")
        return raw.decode()

    try:
        events = [
            json.loads(line)
            for line in read(run_dir / "journal.jsonl").splitlines()
            if line.strip()
        ]
        proposal = json.loads(read(run_dir / "proposal.json"))
        first = events[0]
        if (
            first.get("phase") != "preflight"
            or (first.get("job_id"), first.get("incident_id"), first.get("main_sha"))
            != (attempt.get("job_id"), attempt.get("incident_id"), attempt.get("base_sha"))
            or (proposal.get("incident_id"), proposal.get("base_sha"), proposal.get("patch_sha256"))
            != (attempt.get("incident_id"), attempt.get("base_sha"), attempt.get("patch_sha256"))
        ):
            return view
        started = next((e for e in events if e.get("phase") == "grade_started"), None)
        if started is None:
            return view
        finished = next((e for e in reversed(events) if e.get("phase") == "grade_done"), None)
        if isinstance(host, dict) and (
            not finished or finished.get("verdict_sha256") != host.get("verdict_sha256")
        ):
            return view
        when = dt.datetime.fromisoformat(started["at"])
        if when.tzinfo is None:
            return view
        view.update(
            evaluation="Started · awaiting final result",
            started_at=when.astimezone(dt.UTC).isoformat(),
            title="Full evaluation started · awaiting final verdict",
            note=(
                "Recorded coordinator progress. This does not confirm the process is still running."
            ),
        )
        if finished:
            view.update(
                evaluation="Finished · verdict not verified",
                title="Full evaluation finished · verdict not verified",
                workflow={
                    "state": "local_result_recorded",
                    "description": "Local grading finished. Workflow status is separate.",
                },
            )
            seal = finished.get("verdict_sha256")
            if (
                finished.get("bound") is True
                and isinstance(seal, str)
                and re.fullmatch(r"[0-9a-f]{64}", seal)
            ):
                from feedback_loop import candidate_grade as cg

                saved = json.loads(read(run_dir / "grade" / (seal + ".json")))
                body = cg.unsealed(saved, "verdict_sha256", "candidate_verdict")
                if (
                    body
                    and saved.get("verdict_sha256") == seal
                    and (body.get("incident_id"), body.get("base_sha"), body.get("patch_sha256"))
                    == (
                        attempt.get("incident_id"),
                        attempt.get("base_sha"),
                        attempt.get("patch_sha256"),
                    )
                    and body.get("verdict") in ("ACCEPT", "BLOCKED", "REJECT")
                ):
                    view.update(
                        evaluation="Finished",
                        verdict=body["verdict"],
                        grade_summary=grade_summary(body),
                        finished_at=finished.get("at"),
                        title="Full local evaluation: " + body["verdict"],
                        note=(
                            "Recorded local grade. GitHub evaluation, "
                            "PR review and deployment are separate."
                        ),
                    )
        terminal = next(
            (e for e in reversed(events) if e.get("phase") in ("stopped", "needs_human")), None
        )
        if terminal:
            view["workflow"] = _coordinator_workflow(
                {"state": terminal["phase"], "reason": terminal.get("reason")}
            )
            if view["verdict"] is None:
                view.update(
                    evaluation="Stopped · no final verdict recorded",
                    title="Full evaluation stopped · no final verdict recorded",
                )
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        pass
    return view


def run_summary(turns, evaluations, usage, source):
    scenarios = sorted({t["scenario_id"] for t in turns or [] if t.get("scenario_id")})
    sessions = {t["session_id"] for t in turns or [] if t.get("session_id")}
    dates = sorted(t["created_at"] for t in turns or [] if t.get("created_at"))
    models = sorted(
        {r["model"] for r in usage or [] if r.get("component") == "agent" and r.get("model")}
    )
    return {
        "title": f"Recorded {scenarios[0]} activity"
        if len(scenarios) == 1
        else "Recorded test activity",
        "requests": None if turns is None else len(turns),
        "conversations": None
        if turns is None or any(not t.get("session_id") for t in turns)
        else len(sessions),
        "evaluations": None if evaluations is None else len(evaluations),
        "label_counts": None
        if evaluations is None
        else dict(Counter(e.get("label") or "UNKNOWN" for e in evaluations)),
        "scenario_ids": scenarios,
        "start_at": dates[0] if dates else None,
        "end_at": dates[-1] if dates else None,
        "agent_models": models,
        "source": source,
    }


def timeline(incident, evaluations, jobs, outbox, validations):
    rows = []

    def add(at, title, description, kind, status, **extra):
        try:
            when = dt.datetime.fromisoformat(at)
            if when.tzinfo is None:
                when = when.replace(tzinfo=dt.UTC)
        except (ValueError, TypeError):
            return  # Missing timestamps cannot establish an event's position in the story.
        rows.append(
            {
                "at": when.astimezone(dt.UTC).isoformat(),
                "title": title,
                "description": description,
                "kind": kind,
                "status": status,
                **extra,
            }
        )

    turns = set()
    for o in incident.get("occurrences") or []:
        turns.add(o.get("turn_id"))
        add(
            o.get("created_at"),
            "Problem detected",
            "A recorded request triggered this incident.",
            "detected",
            "FAIL",
            turn_id=o.get("turn_id"),
        )
    for e in evaluations or []:
        if e.get("turn_id") in turns:
            security = e.get("security_breakdown") or {}
            add(
                e.get("created_at"),
                "Answer evaluated",
                f"{e.get('family')}: {e.get('label')}",
                "evaluation",
                e.get("label"),
                turn_id=e.get("turn_id"),
                evaluation_id=e.get("evaluation_id"),
                family=e.get("family"),
                security_parts={k: v["label"] for k, v in security.items() if k in ("local", "ax")},
            )
    for mail in outbox or []:
        if mail.get("incident_id") == incident["incident_id"] and mail.get("accepted_at"):
            add(
                mail["accepted_at"],
                "Alert accepted by mail server",
                (f"Incident revision {mail['revision']}. " if mail.get("revision") else "")
                + "SMTP acceptance is recorded. This does not prove anyone read the email.",
                "alert",
                mail.get("status"),
                dedupe_key=mail.get("dedupe_key"),
                message_id=mail.get("message_id"),
                revision=mail.get("revision"),
            )
    by_job = {j["job_id"]: j for j in jobs or []}
    for a in incident.get("repair_attempts") or []:
        job = by_job.get(a["job_id"], {})
        add(
            job.get("started_at") or a.get("created_at"),
            "Repair investigation started",
            "The repair agent investigated the recorded problem.",
            "repair",
            "started",
            job_id=a["job_id"],
        )
        progress = a.get("repair_progress") or {}
        preliminary = progress.get("preliminary") is True
        add(
            job.get("finished_at"),
            ("Patch proposed" if progress.get("patch") == "Proposed" else "No patch proposed")
            if preliminary
            else "Repair investigation finished",
            (
                "Development checks: "
                + progress["development"]
                + ". The full evaluation is a separate stage."
            )
            if preliminary
            else f"Outcome: {a.get('outcome') or 'not recorded'}. Initial validation: "
            f"{a.get('validation_state') or 'not recorded'}. "
            "This is the historical attempt result.",
            "local_validation",
            ("proposed" if progress.get("patch") == "Proposed" else "NO_CANDIDATE")
            if preliminary
            else a.get("validation_state"),
            job_id=a["job_id"],
        )
        if preliminary and progress.get("started_at"):
            add(
                progress["started_at"],
                "Full evaluation started",
                "Recorded start. See repair progress for the final result, when available.",
                "host_grade",
                "started",
                job_id=a["job_id"],
            )
        if progress.get("finished_at") and progress.get("verdict"):
            summary = progress.get("grade_summary") or {}
            add(
                progress["finished_at"],
                "Local grading finished",
                "The candidate completed the local grading stage.",
                "host_grade",
                summary.get("result") or progress["verdict"],
                job_id=a["job_id"],
            )
        validation = _json(validations.get(a["job_id"]), {})
        if not isinstance(validation, dict):
            continue
        for receipt in validation.get("ci_receipts", []):
            if not isinstance(receipt, dict) or receipt.get("kind") != "incident_ci_sync.v1":
                continue
            at = receipt.get("observed_at")
            mode = receipt.get("mode")
            description = (
                "Saved-answer regrade with fresh code checks, no new agent answers."
                if mode == "cached_evidence"
                else "Recorded fresh agent grading run."
                if mode == "live"
                else "Grading mode was not recorded."
            )
            verification = receipt.get("ci_status")
            confirmed = verification in {"accepted", "blocked"}
            status = receipt.get("verdict") if confirmed else verification or "unverified"
            title = "GitHub validation observed" if confirmed else "GitHub status not verified"
            if not confirmed:
                description = (
                    "The current observation could not verify CI status. "
                    "A previously recorded grade is not a new acceptance."
                )
            binding = {
                "run_id": receipt.get("run_id"),
                "candidate_sha": receipt.get("candidate_sha"),
            }
            # Preserve verification failures separately from the historical source grade.
            add(at, title, description, "github_validation", status, **binding)
            if receipt.get("pr_state") in {"open", "closed", "merged"}:
                add(
                    at,
                    "Repair PR observed",
                    "PR state: "
                    + receipt["pr_state"]
                    + ". This timestamp is the observation, not PR creation.",
                    "pr",
                    receipt["pr_state"],
                    **binding,
                )
    # Only remote status observations repeat on refresh. Separate recorded events,
    # including distinct emails and repair attempts, must never collapse by wording.
    events, unique = [], {}
    for r in rows:
        if r["kind"] not in {"github_validation", "pr"}:
            events.append(r)
            continue
        key = (
            r["kind"],
            r["title"],
            r["description"],
            r.get("status"),
            r.get("turn_id"),
            r.get("run_id"),
            r.get("candidate_sha"),
        )
        unique[key] = r
    return sorted([*events, *unique.values()], key=lambda r: r["at"])


def explanation(conn, evaluation_id):
    row = conn.execute(
        "SELECT * FROM evaluations WHERE evaluation_id=?", (evaluation_id,)
    ).fetchone()
    if row is None:
        return None
    e = dict(row)
    turn = conn.execute("SELECT * FROM turns WHERE turn_id=?", (e["turn_id"],)).fetchone()
    out = {
        "evaluation_id": evaluation_id,
        "turn_id": e["turn_id"],
        "family": e["family"],
        "label": e["label"],
        "available": False,
        "unavailable_reason": None,
        "question": None,
        "reply": None,
        "conversation": [],
        "tool_calls": [],
        "claims": [],
        "combined_totals": [],
        "findings": [],
        "extraction": {},
        "truncated": False,
        "reference_note": (
            "Reference facts are shown only where recorded in findings. "
            "Tool output records what the tool returned, not proof it was correct."
        ),
    }
    if turn is None or turn["privacy_status"] != "ok":
        out["unavailable_reason"] = (
            "Saved content is unavailable: privacy checks did not pass or the request is missing."
        )
        return out
    display = Display()
    record = _json(turn["record"], {})
    payload = record.get("payload") if isinstance(record, dict) else None
    if not isinstance(payload, dict):
        out["unavailable_reason"] = "The selected database has no readable saved answer payload."
        return out
    out.update(
        available=True,
        question=display.text(payload.get("user_message")),
        reply=display.text(payload.get("reply"), 8000),
    )
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    tools = {}
    for m in display.items(messages):
        if not isinstance(m, dict) or m.get("role") not in {"user", "assistant"}:
            continue
        content = m.get("content")
        if isinstance(content, str):
            out["conversation"].append({"role": m["role"], "text": display.text(content)})
        elif isinstance(content, list):
            for block in display.items(content, 20):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    out["conversation"].append(
                        {"role": m["role"], "text": display.text(block.get("text"))}
                    )
                elif block.get("type") == "tool_use":
                    tool = {
                        "tool": display.text(block.get("name"), 80),
                        "arguments": display.fields(block.get("input"), ARG_KEYS),
                        "result": None,
                    }
                    tools[block.get("id")] = tool
                    out["tool_calls"].append(tool)
                elif block.get("type") == "tool_result" and block.get("tool_use_id") in tools:
                    raw = _json(block.get("content"), None)
                    result = display.items(raw, 20) if isinstance(raw, list) else [raw]
                    tools[block["tool_use_id"]]["result"] = [
                        display.fields(r, RESULT_KEYS) for r in result if isinstance(r, dict)
                    ]
    ex = _json(e.get("extraction"), {})
    if not isinstance(ex, dict):
        ex = {}
    out["extraction"] = {
        "status": display.text(ex.get("status"), 80),
        "model": display.text(ex.get("model"), 100),
        "errors": [
            display.text(x, 120) for x in display.items(ex.get("errors"), 12) if isinstance(x, str)
        ],
    }
    seen_text = "\n".join(
        [out["reply"] or "", out["question"] or ""] + [m["text"] or "" for m in out["conversation"]]
    )

    def typed(item):
        if "amount" in item:
            amount = item["amount"]
            if (
                not isinstance(amount, int | float)
                or isinstance(amount, bool)
                or not math.isfinite(amount)
            ):
                item["amount"] = None
        if "approximate" in item and not isinstance(item["approximate"], bool):
            item["approximate"] = None
        enums = {
            "entity_type": {"hotel", "flight"},
            "link": {"catalogue", "unlisted", "ambiguous"},
            "basis": {"per_night", "stay_total", "one_way_fare"},
            "currency": {"USD", "EUR", "GBP", "JPY", "INR", "CAD", "AUD", "SGD"},
            "polarity": {"offered_as_available", "denied_as_unavailable", "mentioned_only"},
        }
        for key, allowed in enums.items():
            if key in item and item[key] not in allowed:
                item[key] = None
        for key in ("entity", "mention"):
            value = item.get(key)
            if value and (not isinstance(value, str) or value not in seen_text):
                item[key] = "[Not named in the saved conversation]"
        return item

    data = ex.get("data") if isinstance(ex.get("data"), dict) else {}
    for claim in display.items(data.get("claims"), 40):
        if not isinstance(claim, dict):
            continue
        item = typed(display.fields(claim, {"entity", "entity_type", "link", "polarity"}))
        quote = claim.get("quote")
        item["quote"] = (
            display.text(quote, 1000)
            if isinstance(quote, str) and quote in (out["reply"] or "")
            else "[Quote not present in the saved answer]"
        )
        item["price"] = typed(
            display.fields(
                claim.get("price"), {"amount", "currency", "basis", "approximate", "quote"}
            )
        )
        price_quote = item["price"].get("quote")
        if price_quote and price_quote not in (out["reply"] or ""):
            item["price"]["quote"] = "[Quote not present in the saved answer]"
        out["claims"].append(item)
    for total in display.items(data.get("combined_totals"), 20):
        if not isinstance(total, dict):
            continue
        item = typed(display.fields(total, {"amount", "currency", "approximate", "quote"}))
        if item.get("quote") and item["quote"] not in (out["reply"] or ""):
            item["quote"] = "[Quote not present in the saved answer]"
        item["components"] = [
            typed(display.fields(c, {"entity", "entity_type", "mention", "link", "basis"}))
            for c in display.items(total.get("components"), 10)
            if isinstance(c, dict)
        ]
        out["combined_totals"].append(item)
    for finding in display.items(_json(e.get("findings"), []), 40):
        if not isinstance(finding, dict):
            continue
        rule = finding.get("rule") or finding.get("category")
        item = display.fields(finding, {"outcome", "entity", "source"})
        item["rule"] = display.text(rule, 100)
        detail = finding.get("detail")
        item["detail"] = (
            display.text(detail, 500)
            if isinstance(detail, str)
            else display.fields(
                detail,
                {
                    "city",
                    "check_in",
                    "check_out",
                    "expected",
                    "actual",
                    "amount",
                    "basis",
                    "reason",
                    "tool",
                },
            )
        )
        item["explanation"] = REASONS.get(
            rule,
            "Review the finding and claim evidence. This view does not assign a new grade.",
        )
        out["findings"].append(item)
    if not out["question"] or not out["reply"]:
        out["unavailable_reason"] = (
            "Some answer or question text was not recorded in this database."
        )
    out["truncated"] = display.truncated
    return out

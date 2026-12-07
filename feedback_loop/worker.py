"""Critical evaluation and alert delivery for stored turns (plan D1, D3, D6).

Two lanes, each a thread with its own SQLite connection, so a slow Opus extraction never
delays an email that is already due:
- `evaluate`: claims `critical_eval` jobs, grades the turn with the existing
  price/availability evaluator and, for a live turn with a critical FAIL, writes the
  occurrence, incident revision, outbox row and one investigation job in one transaction.
- `deliver`: claims outbox rows and sends them through notify.send, at least once, with
  the same canonical Message-ID on every retry of a revision.

Scope (v1): truth exists only for a turn tagged with a known scenario whose user text is
that scenario's frozen request. Anything else is UNKNOWN, never PASS. Repair is not
implemented: investigation jobs are queued and nothing claims them.
"""

import json
import logging
import threading

from feedback_loop import grounding, notify, oracle, privacy, records, store

FAMILY = "price_availability"
# supported_answer_withheld is a helpfulness/regression guard: it still makes the verdict
# FAIL, so it blocks repair acceptance, but one occurrence is not a critical price email.
NOT_CRITICAL = {"supported_answer_withheld"}
TITLES = {"unavailable_offered": "unsupported availability"}
CASES = {c["case_id"]: c for c in oracle.CASES["cases"]}
MAX_EVAL_ATTEMPTS = store.MAX_ATTEMPTS["critical_eval"]
CONTRACT_SHA256 = grounding.contract()["contract_sha256"]
# A new grading contract is a new evaluator version, so it adds rows and never overwrites.
EVALUATOR_VERSION = f"{grounding.EVAL_NAME}@{CONTRACT_SHA256[:12]}"
log = logging.getLogger(__name__)


def _unknown(rule: str, detail=None) -> grounding.Verdict:
    finding = {"rule": rule, "outcome": grounding.UNKNOWN, "entity": None, "detail": detail,
               "source": None}  # fmt: skip
    return grounding.Verdict(grounding.UNKNOWN, [finding], f"{grounding.EVAL_NAME} UNKNOWN: {rule}")


def evaluate(turn, extract, observe) -> tuple[grounding.Verdict, grounding.Extraction | None]:
    """Grade one stored turn. `observe(record)` -> (observation, user messages)."""
    record = json.loads(turn["record"])
    if turn["http_status"] != 200 or turn["privacy_status"] != "ok":
        return _unknown("turn_not_gradeable", f"http {turn['http_status']}, "
                        f"privacy {turn['privacy_status']}"), None  # fmt: skip
    case = CASES.get(turn["scenario_id"])
    if case is None:
        return _unknown("no_scenario_truth"), None
    observation, users = observe(record)
    index = len(users) - 1
    if index < 0 or index >= len(case["turns"]) or users != case["turns"][: index + 1]:
        return _unknown("scenario_text_mismatch", case["case_id"]), None
    extraction = extract(observation["reply"], users)
    return grounding.grade_safely(case, index, observation, extraction), extraction


# Field each critical rule is about. Unlisted rules use their own name.
RULE_FIELD = {
    "unavailable_offered": "full_stay_availability",
    "available_denied": "availability",
    "price_mismatch": "price",
    "unsupported_price": "price",
    "wrong_direction": "route",
    "not_requested_route": "route",
    "route_misstated": "route",
    "unsupported_date_availability": "date_availability",
    "claim_dates_mismatch": "stay_dates",
    "total_mismatch": "combined_total",
    "tool_args_mismatch": "tool_args",
    "entity_not_in_data": "entity",
}


def finding_tool(f: dict) -> str:
    """The tool a finding is actually about, from its own entity, never the case's tools."""
    detail = f.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("tool"), str):
        return detail["tool"]
    if f["rule"] == "entity_not_in_data" and detail in ("hotel", "flight"):
        return "search_hotels" if detail == "hotel" else "search_flights"
    entity = f.get("entity")
    if isinstance(entity, str):
        if grounding._hotel_key(entity) in grounding.HOTELS_BY_KEY:
            return "search_hotels"
        if grounding._flight_key(entity) in grounding.FLIGHTS_BY_KEY:
            return "search_flights"
    return "unknown"


def critical_occurrences(turn, verdict) -> list[dict]:
    """One occurrence per critical FAIL finding (tool, entity, field, rule), sorted.
    Occurrences share a cause, and so one incident and one investigation job, when they
    have the same rule, actual tool, field and agent source hash. The cause key is a
    provisional grouping, not a proven root cause."""
    if turn["traffic_class"] != "live" or verdict.label != grounding.FAIL:
        return []
    flags = json.loads(turn["record"]).get("flags") or {}
    out = {}
    for f in verdict.findings:
        if f["outcome"] != grounding.FAIL or f["rule"] in NOT_CRITICAL:
            continue
        tool, field = finding_tool(f), RULE_FIELD.get(f["rule"], f["rule"])
        key = (tool, f["entity"] or "", field, f["rule"])
        occ = out.setdefault(key, {
            "cause_key": f"{f['rule']}|{tool}|{field}|{turn['source_sha']}",
            "rule": f["rule"], "rule_version": grounding.EVAL_NAME, "tool": tool,
            "entity": f["entity"], "field": field, "severity": "SEV1", "evidence": [],
            "repair_status": "needs_human_security" if flags.get("security_flag")
            else "pending_not_implemented"})  # fmt: skip
        occ["evidence"].append({k: f[k] for k in ("detail", "source")})
    return [out[k] for k in sorted(out)]


def email_builder(contract_sha: str, project_id: str | None):
    def build(incident_id, revision, cause, turn):
        title = TITLES.get(cause["rule"], cause["rule"].replace("_", " "))
        subject = f"[{cause['severity']}][feedback-loop] {incident_id} r{revision} {title}"
        lookup = (
            f"ax spans export {project_id} --trace-id {turn['trace_id']} --stdout"
            if project_id
            else "AX project not configured"
        )
        lines = [
            f"Incident: {incident_id} revision r{revision}",
            f"Severity: {cause['severity']}",
            f"Rule: {cause['rule']} ({cause['rule_version']}, contract {contract_sha[:12]})",
            f"Turn: {turn['turn_id']}",
            f"Session: {turn['session_id']}",
            f"Traffic class: {turn['traffic_class']}, scenario {turn['scenario_id']}, agent "
            f"provider {json.loads(turn['record']).get('provider')}",
            f"Trace: {turn['trace_id']}",
            f"AX lookup: {lookup}",
            f"Occurrence: tool {cause['tool']}, entity {cause['entity'] or 'none'}, "
            f"field {cause['field']}",
            f"Cause key (provisional, not a proven root cause): {cause['cause_key']}",
            "Evidence: " + json.dumps(cause["evidence"], ensure_ascii=False),
            f"Repair: {cause['repair_status']}. An investigation job is queued, but the repair "
            "stage is not implemented, so no automatic investigation has started.",
            "Workbench: not built in this slice.",
        ]
        clean = privacy.sanitise_payload({"subject": subject, "body": "\n".join(lines) + "\n"})
        return clean["subject"], clean["body"]

    return build


def evaluation_record(verdict, extraction, reply: str) -> dict:
    """The stored evaluation: free text sanitised, typed provider metadata validated."""
    diagnostics = []
    if extraction is not None:
        diagnostics = [{**d, "text": reply[d["start"] : d["end"]]} for d in extraction.diagnostics]
    free = {
        "findings": verdict.findings,
        "extraction": {} if extraction is None else {
            "errors": extraction.errors, "data": extraction.data, "diagnostics": diagnostics},
    }  # fmt: skip
    try:
        free = privacy.sanitise_payload(free, budget_s=10.0)
    except privacy.PrivacyError as exc:  # fail closed: no content, never a pass
        verdict = _unknown("privacy_error", exc.error_class)
        free = {"findings": verdict.findings, "extraction": {}}
    if extraction is not None:  # typed provider metadata, not free text: never NER'd
        free["extraction"].update(records.extraction_meta(extraction))
    return {
        "family": FAMILY, "evaluator_version": EVALUATOR_VERSION,
        "contract_sha256": CONTRACT_SHA256, "label": verdict.label, "score": verdict.score,
        "coverage_complete": records.coverage_complete(verdict),
        **free}  # fmt: skip


def _reply(turn) -> str:
    return (json.loads(turn["record"]).get("payload") or {}).get("reply") or ""


def _turn_for(conn, job):
    return conn.execute(
        "SELECT t.* FROM turns t JOIN events e ON e.turn_id = t.turn_id WHERE e.event_id=?",
        (job["ref"],),
    ).fetchone()


def eval_step(conn, extract, observe, email) -> bool:
    job = store.exhausted_job(conn, "critical_eval")
    if job is not None:  # terminal and visible: UNKNOWN, no further paid call
        verdict = _unknown("attempts_exhausted", job["last_error_class"])
        evaluation = evaluation_record(verdict, None, "")
        store.finish_evaluation(conn, job, _turn_for(conn, job), evaluation, [], email, "failed")
        return True
    job = store.claim_job(conn, "critical_eval")
    if job is None:
        return False
    turn = _turn_for(conn, job)
    try:
        verdict, extraction = evaluate(turn, extract, observe)
    except Exception as exc:  # noqa: BLE001  evaluator crash: retry, then UNKNOWN
        verdict, extraction = _unknown("evaluator_error", type(exc).__name__), None
    if extraction is not None and extraction.status == "error":
        if job["attempts"] < MAX_EVAL_ATTEMPTS:
            store.retry_job(conn, job["job_id"], ",".join(extraction.errors), 5)
            return True
    if verdict.findings and verdict.findings[0]["rule"] == "evaluator_error":
        if job["attempts"] < MAX_EVAL_ATTEMPTS:
            store.retry_job(conn, job["job_id"], verdict.findings[0]["detail"], 5)
            return True
    evaluation = evaluation_record(verdict, extraction, _reply(turn))
    if evaluation["label"] != verdict.label:  # privacy failure turned it UNKNOWN
        verdict = _unknown("privacy_error")
    store.finish_evaluation(conn, job, turn, evaluation, critical_occurrences(turn, verdict), email)
    return True


def deliver_step(conn, send=notify.send) -> bool:
    row = store.claim_outbox(conn)
    if row is None:
        return False
    try:
        result = send(row["subject"], row["body"], message_id=row["message_id"])
    except notify.TransportError as exc:
        store.outbox_failed(conn, row, f"{exc.stage}:{exc.error_class}")
        return True
    store.outbox_accepted(conn, row, result.smtp_code)
    return True


def run_lane(connect, step, stop: threading.Event, idle_s: float = 1.0) -> threading.Thread:
    def loop():
        conn = connect()
        while not stop.is_set():
            try:
                busy = step(conn)
            except Exception as exc:  # noqa: BLE001  keep the lane alive, log no content
                log.error("lane %s error_class=%s", step.__name__, type(exc).__name__)
                busy = False
            if not busy:
                stop.wait(idle_s)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread

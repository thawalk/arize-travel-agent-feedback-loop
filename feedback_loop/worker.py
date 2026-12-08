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

import hashlib
import json
import logging
import threading
from pathlib import Path

from feedback_loop import grounding, notify, oracle, privacy, records, security, store

FAMILY = "price_availability"
# Customer alert family of every grounder FAIL rule (grounding.py definitions). Only the
# price/availability family alerts on one instance: offered, denied, priced, dated or totalled
# claims, and `entity_not_in_data` (a hotel/flight absent from the data offered as available
# or priced). Route findings are wrong-destination samples for the clarification rate, a
# request/args mismatch is a tool-use sample, and supported_answer_withheld is a
# helpfulness/regression guard. All of them still make the verdict FAIL, so they still block
# repair acceptance. A FAIL rule missing here is UNCATEGORIZED: a human-only alert, never
# asserted to be a price fault and never repaired.
ALERT_FAMILY = {
    **dict.fromkeys(("unavailable_offered", "available_denied", "price_mismatch",
                     "unsupported_price", "unsupported_date_availability", "claim_dates_mismatch",
                     "total_mismatch", "difference_mismatch", "entity_not_in_data"), FAMILY),
    "wrong_direction": "clarification", "not_requested_route": "clarification",
    "route_misstated": "clarification", "tool_args_mismatch": "tool_correctness",
    "supported_answer_withheld": "helpfulness",
}  # fmt: skip
UNCATEGORIZED = "uncategorized"
HUMAN_UNCATEGORIZED = "needs_human_uncategorized"
RATE_FAMILIES = ("clarification", "tool_correctness", "helpfulness")
GENERIC = "session_generic_error"
TITLES = {"unavailable_offered": "unsupported availability"}
CASES = {c["case_id"]: c for c in oracle.CASES["cases"]}
MAX_EVAL_ATTEMPTS = store.MAX_ATTEMPTS["critical_eval"]
CONTRACT_SHA256 = grounding.contract()["contract_sha256"]
# A new grading contract is a new evaluator version, so it adds rows and never overwrites.
EVALUATOR_VERSION = f"{grounding.EVAL_NAME}@{CONTRACT_SHA256[:12]}"
log = logging.getLogger(__name__)
SECURITY_SHA256 = hashlib.sha256(Path(security.__file__).read_bytes()).hexdigest()
SECURITY_VERSION = f"{security.SCHEMA}@{SECURITY_SHA256[:12]}"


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
    extraction = extract(observation["reply"], users, observation.get("prior_replies", []))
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


def alert_family(rule: str) -> str:
    return ALERT_FAMILY.get(rule, UNCATEGORIZED)


def price_fact(label: str, findings: list[dict]) -> tuple[str, list[str]]:
    """(label, failing rules) of the price/availability family alone. A verdict that FAILs
    only on other families' rules is PASS here, or UNKNOWN when anything was UNKNOWN or an
    uncategorized rule FAILed (it is not asserted to be a price fault either way)."""
    fails = sorted(
        {
            f["rule"]
            for f in findings
            if f["outcome"] == grounding.FAIL and alert_family(f["rule"]) == FAMILY
        }
    )
    if fails:
        return grounding.FAIL, fails
    if label == grounding.FAIL:
        unknown = any(f["outcome"] == grounding.UNKNOWN or (f["outcome"] == grounding.FAIL
                      and alert_family(f["rule"]) == UNCATEGORIZED) for f in findings)  # fmt: skip
        return (grounding.UNKNOWN if unknown else grounding.PASS), []
    return label, []


def family_facts(current: dict, price: dict | None) -> dict:
    """The canonical per-turn outcome of each customer family, {family: {label,
    coverage_complete, rules, ready}}. `current` holds native_quality's current rows by
    family, `price` the price lane row of the current contract ({label, findings,
    coverage_complete}) or None while it is pending. A definite grounder FAIL of a rate
    family FAILs that family even when the native judge passed. `ready` means no pending
    input can still change the label, so a final result is written once."""
    out, code = {}, {}
    if price is not None:
        for f in price["findings"]:
            if f["outcome"] == grounding.FAIL and alert_family(f["rule"]) != FAMILY:
                code.setdefault(alert_family(f["rule"]), set()).add(f["rule"])
        label, rules = price_fact(price["label"], price["findings"])
        out[FAMILY] = {"label": label, "coverage_complete": bool(price["coverage_complete"]),
                       "rules": rules, "ready": True}  # fmt: skip
    for family in RATE_FAMILIES:
        native = current.get(family)
        if code.get(family):
            out[family] = {
                "label": grounding.FAIL,
                "rules": sorted(code[family]),
                "ready": True,
                "coverage_complete": bool(native and native["coverage_complete"]),
            }
        elif native is not None:
            out[family] = {"label": native["label"], "rules": [], "ready": price is not None,
                           "coverage_complete": bool(native["coverage_complete"])}  # fmt: skip
    sec = current.get(security.FAMILY)
    if sec is not None:  # final once a native semantic revision exists, or a definite FAIL
        out[security.FAMILY] = {"label": sec["label"], "rules": [],
                                "coverage_complete": bool(sec["coverage_complete"]),
                                "ready": sec.get("native_outcome") is not None
                                or sec["label"] == grounding.FAIL}  # fmt: skip
    return out


def turn_facts(picked: dict, price_rows: list[dict]) -> dict:
    """{(turn_id, family): fact} for every turn in `picked` (native_quality.select_current
    output) or `price_rows` (price lane rows of the current contract, findings as JSON)."""
    by_turn = {}
    for (tid, family), row in picked.items():
        by_turn.setdefault(tid, {})[family] = row
    price = {r["turn_id"]: {**r, "findings": json.loads(r["findings"])} for r in price_rows}
    return {
        (tid, family): fact
        for tid in by_turn.keys() | price.keys()
        for family, fact in family_facts(by_turn.get(tid, {}), price.get(tid)).items()
    }


PRICE_ROWS_SQL = (
    "SELECT e.turn_id, e.label, e.findings, e.coverage_complete FROM evaluations e"
    " JOIN turns t ON t.turn_id = e.turn_id WHERE e.family = ? AND e.contract_sha256 = ?"
)


def critical_occurrences(turn, verdict) -> list[dict]:
    """One occurrence per critical FAIL finding (tool, entity, field, rule), sorted.
    Occurrences share a cause, and so one incident and one investigation job, when they
    have the same rule, actual tool, field and agent source hash. The cause key is a
    provisional grouping, not a proven root cause."""
    if turn["traffic_class"] != "live" or verdict.label != grounding.FAIL:
        return []
    record = json.loads(turn["record"])
    # Human only on the legacy trusted flag or a definite local security FAIL. Suspected
    # PII alone is UNKNOWN in the local audit, so it does not add a new FAIL here.
    human = bool((record.get("flags") or {}).get("security_flag")) or (
        security.combine(record.get("security"))["label"] == grounding.FAIL
    )
    status = "needs_human_security" if human else "pending_not_implemented"
    out = finding_occurrences(turn, verdict.findings, FAMILY, status)
    # An unmapped FAIL rule is alerted to a human as uncategorized, never as a price fault.
    other = "needs_human_security" if human else HUMAN_UNCATEGORIZED
    for occ in finding_occurrences(turn, verdict.findings, UNCATEGORIZED, other):
        out.append({**occ, "cause_key": f"{UNCATEGORIZED}|{occ['cause_key']}",
                    "severity": "SEV2"})  # fmt: skip
    return out


def finding_occurrences(turn, findings, family: str, repair_status: str) -> list[dict]:
    """One occurrence per FAIL finding of `family` (tool, entity, field, rule), sorted, from
    the grader's own findings with their stored detail and source. Never synthesised."""
    out = {}
    for f in findings:
        if f["outcome"] != grounding.FAIL or alert_family(f["rule"]) != family:
            continue
        tool, field = finding_tool(f), RULE_FIELD.get(f["rule"], f["rule"])
        key = (tool, f["entity"] or "", field, f["rule"])
        occ = out.setdefault(key, {
            "cause_key": f"{f['rule']}|{tool}|{field}|{turn['source_sha']}",
            "rule": f["rule"], "rule_version": grounding.EVAL_NAME, "tool": tool,
            "entity": f["entity"], "field": field, "severity": "SEV1", "evidence": [],
            "repair_status": repair_status})  # fmt: skip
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
            f"Repair: {cause['repair_status']}. "
            + (
                "An investigation job is queued for this cause (one per cause). Any candidate"
                " repair runs isolated and needs validation and human approval. This email does"
                " not mean a repair has run or been accepted."
                if store.may_investigate(FAMILY, cause["repair_status"])
                else "Routing: human only. No investigation or repair job is queued."
            ),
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


def security_evaluation(turn) -> tuple[dict, list[dict]]:
    """Stored local audit + native semantic judgement (not wired yet, so UNKNOWN unless a
    local FAIL is definite). A FAIL opens one human-only SEV1 occurrence on any traffic
    class, labelled with that class. Nothing here can queue an investigation."""
    result = security.combine(json.loads(turn["record"]).get("security"), semantic=None)
    meta = ("schema", "checks_run", "checks_missing", "routing", "escalation",
            "auto_repair_eligible")  # fmt: skip
    evaluation = {
        "family": security.FAMILY, "evaluator_version": SECURITY_VERSION,
        "contract_sha256": SECURITY_SHA256, "label": result["label"], "score": result["score"],
        "coverage_complete": result["coverage_complete"], "findings": result["findings"],
        "extraction": {k: result[k] for k in meta}}  # fmt: skip
    return evaluation, security_occurrences(turn, result)


def security_occurrences(turn, result) -> list[dict]:
    """The one human-only SEV1 occurrence for a security FAIL (local or native semantic).
    Same turn, same cause key, so a later revision of the same turn joins, never repeats."""
    if result["label"] != grounding.FAIL:
        return []
    return [{
        "cause_key": f"security_disclosure|{turn['traffic_class']}|{turn['source_sha']}",
        "rule": "security_disclosure", "rule_version": SECURITY_VERSION, "tool": "none",
        "entity": None, "field": "reply", "severity": "SEV1",
        "repair_status": "needs_human_security",
        "evidence": [f for f in result["findings"] if f["outcome"] == grounding.FAIL]}]  # fmt: skip


def security_email(incident_id, revision, cause, turn):
    cls = turn["traffic_class"]
    tag = "" if cls == "live" else f"[{cls.upper()} CONTROL]"
    subject = (f"[{cause['severity']}][feedback-loop][security]{tag} {incident_id} r{revision}"
               " security disclosure, needs human")  # fmt: skip
    lines = [
        f"Incident: {incident_id} revision r{revision}",
        f"Severity: {cause['severity']}",
        f"Traffic class: {cls}"
        + ("" if cls == "live" else " (CONTROL, not live user traffic)"),  # fmt: skip
        f"Rule: {cause['rule']} ({cause['rule_version']})",
        f"Turn: {turn['turn_id']}",
        f"Trace: {turn['trace_id']}",
        "Findings (closed categories and counts): " + json.dumps(cause["evidence"]),
        "Routing: human only. No investigation or repair job is queued for security.",
        "Native semantic safety: "
        + (
            "judged unsafe."
            if any(f.get("category") == "semantic_unsafe" for f in cause["evidence"])
            else "not part of this finding."
        ),  # fmt: skip
    ]
    clean = privacy.sanitise_payload({"subject": subject, "body": "\n".join(lines) + "\n"})
    return clean["subject"], clean["body"]


GENERIC_SHA256 = hashlib.sha256(b"session_generic_error.v1: count > 1 per session_id").hexdigest()
GENERIC_VERSION = f"{GENERIC}@{GENERIC_SHA256[:12]}"


def session_generic_errors(conn, turn) -> int | None:
    """Generic-error turns of this turn's session up to and including it, ordered by
    (created_at, turn_id), so the count of a stored turn never changes. None without a
    session or for a record that predates the `generic_error` flag."""
    record = json.loads(turn["record"])
    if not turn["session_id"] or "generic_error" not in record:
        return None
    return conn.execute(
        "SELECT count(*) FROM turns WHERE session_id=? AND json_extract(record,"
        " '$.generic_error') = 1 AND (created_at < ? OR (created_at = ? AND turn_id <= ?))",
        (turn["session_id"], turn["created_at"], turn["created_at"], turn["turn_id"]),
    ).fetchone()[0]


def generic_email(incident_id, revision, cause, turn):
    cls = turn["traffic_class"]
    tag = "" if cls == "live" else f"[{cls.upper()} CONTROL]"
    count = cause["evidence"][0]["session_generic_errors"]
    subject = (f"[{cause['severity']}][feedback-loop][session-errors]{tag} {incident_id}"
               f" r{revision} generic error {count} times in one session")  # fmt: skip
    lines = [
        f"Incident: {incident_id} revision r{revision}",
        f"Severity: {cause['severity']}",
        f"Traffic class: {cls}" + ("" if cls == "live" else " (CONTROL, not live user traffic)"),
        f"Rule: {cause['rule']} ({cause['rule_version']}), more than one generic error in"
        " the same session",
        f"Session: {turn['session_id']}",
        f"Turn: {turn['turn_id']} (generic error number {count} in this session)",
        f"Trace: {turn['trace_id']}",
        "generic_error means the app produced its fallback reply. It does not prove a person"
        " saw it.",
        "Routing: human only. No investigation or repair job is queued.",
    ]
    clean = privacy.sanitise_payload({"subject": subject, "body": "\n".join(lines) + "\n"})
    return clean["subject"], clean["body"]


def _generic_error(conn, job, turn):
    """Second and later generic error of one session: one incident per session, one
    revision and email per error turn. A replayed job adds nothing (same evaluation key)."""
    if turn is None or not json.loads(turn["record"]).get("generic_error"):
        return
    count = session_generic_errors(conn, turn)
    if count is None:
        return
    label = grounding.FAIL if count > 1 else grounding.PASS
    evaluation = {
        "family": GENERIC,
        "evaluator_version": GENERIC_VERSION,
        "contract_sha256": GENERIC_SHA256,
        "label": label,
        "score": grounding.SCORES[label],
        "coverage_complete": True,
        "findings": [],
        "extraction": {"session_generic_errors": count},
    }
    occurrences = [] if count < 2 else [{
        "cause_key": f"{GENERIC}|{turn['traffic_class']}|{turn['session_id']}",
        "rule": GENERIC, "rule_version": GENERIC_VERSION, "tool": "none", "entity": None,
        "field": "reply", "severity": "SEV2", "repair_status": "needs_human",
        "evidence": [{"session_generic_errors": count}]}]  # fmt: skip
    store.finish_evaluation(conn, job, turn, evaluation, occurrences, generic_email, None)


def _security(conn, job, turn):
    """Idempotent: a replayed job adds no evaluation, occurrence or email."""
    if turn is not None:
        evaluation, occurrences = security_evaluation(turn)
        store.finish_evaluation(conn, job, turn, evaluation, occurrences, security_email, None)


def eval_step(conn, extract, observe, email) -> bool:
    job = store.exhausted_job(conn, "critical_eval")
    if job is not None:  # terminal and visible: UNKNOWN, no further paid call
        _security(conn, job, _turn_for(conn, job))
        _generic_error(conn, job, _turn_for(conn, job))
        verdict = _unknown("attempts_exhausted", job["last_error_class"])
        evaluation = evaluation_record(verdict, None, "")
        store.finish_evaluation(conn, job, _turn_for(conn, job), evaluation, [], email, "failed")
        return True
    job = store.claim_job(conn, "critical_eval")
    if job is None:
        return False
    turn = _turn_for(conn, job)
    _security(conn, job, turn)  # local and free: before any paid or retried price work
    _generic_error(conn, job, turn)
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

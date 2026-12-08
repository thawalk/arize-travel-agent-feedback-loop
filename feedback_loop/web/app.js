// Read-only workbench. Renders /ops/state with DOM text nodes only, never innerHTML.
// A missing column or table shows "unavailable". A missing USD estimate shows UNKNOWN.
"use strict";

const PROGRESS_EVENTS = ["received", "llm_call_started", "tool_call_started",
  "tool_call_finished", "reply_ready", "failed", "unknown"];
let state = null;
let stream = null;
let conversationId = null;

function el(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined) continue;
    node.append(kid instanceof Node ? kid : String(kid));
  }
  return node;
}

const missing = (key) => state.unavailable.includes(key);
const na = (text) => el("span", { class: "na" }, text || "unavailable");
const LABELS = {
  unavailable_offered: "Unavailable option recommended", candidate_blocked: "Fix blocked by validation",
  candidate_rejected: "Fix rejected", attempt_running: "Repair in progress",
  attempt_failed: "Repair attempt failed", needs_human: "Human review needed",
  received: "Request received", llm_call_started: "Agent is calling the model",
  tool_call_started: "Tool started", tool_call_finished: "Tool finished", reply_ready: "Answer ready",
  submitted: "Proposed fix submitted", history: "Conversation history saved",
  critical_eval: "Check price and availability", investigate: "Investigate and propose a fix",
  price_availability: "Price and availability", tool_correctness: "Tool use",
  clarification: "Destination and clarification", helpfulness: "Helpfulness",
  security: "Security", session_generic_error: "Repeated errors in a conversation",
  SEV1: "SEV1 · High priority", open: "Open", finished: "Finished",
  base_grades_schema_legacy: "Baseline grades use an older format",
  candidate_runner_unavailable: "The candidate runner was unavailable to this check",
  frozen_grader_missing: "The fixed grading configuration was missing",
  baseline_coverage_incomplete: "Baseline assessment incomplete",
  no_human_labels: "Evaluator agreement with human reviewers is not established",
  policy_is_project_default: "A project assumption needs customer confirmation",
  tool_result: "tool result", live: "Live request path (not necessarily customer traffic)",
};
const friendly = (v) => LABELS[v] || v;
const named = (v) => el("span", { title: String(v) }, friendly(v));
const pill = (v) => (v === null || v === undefined ? "—"
  : el("span", { class: `pill ${v}`, title: String(v) }, friendly(v)));
function reasons(list) {
  if (!list || !list.length) return "none recorded";
  return el("ul", { class: "findings" }, list.map((v) => {
    const colon = v.indexOf(":");
    const code = colon < 0 ? v : v.slice(0, colon);
    return el("li", { title: v }, friendly(code), colon < 0 ? "" : v.slice(colon));
  }));
}
// Process status (jobs): finishing work is not a quality result, so "succeeded" stays neutral.
const processStatus = (v) => (v === "succeeded"
  ? el("span", { class: "pill", title: "Processing finished. See the evaluation verdict "
    + "for quality." }, "completed")
  : pill(v));

function copyable(id) {
  if (!id) return "—";
  const button = el("button", { type: "button", class: "copy", title: "Copy" }, "copy");
  button.addEventListener("click", () => navigator.clipboard.writeText(id));
  return el("span", {}, el("span", { class: "id" }, id), button);
}

// One cell: "unavailable" if the column is absent, else `empty()` or a dash for a null value.
function cell(table, row, col, render, empty) {
  if (missing(`${table}.${col}`)) return na();
  const v = row[col];
  if (v === null || v === undefined) return empty ? empty() : "—";
  return render ? render(v) : String(v);
}

const ts = (v) => el("time", { datetime: v, title: v },
  v.replace("T", " ").replace(/\.\d+/, "").replace("+00:00", "Z"));

function tableOf(table, rows, cols) {
  if (rows === null) return na(`unavailable: the ${table} table is missing from this DB`);
  if (!rows.length) return el("p", { class: "empty" }, `No ${table} rows in this DB.`);
  return el("div", { class: "table-wrap" }, el("table", {},
    el("thead", {}, el("tr", {}, cols.map(([label]) => el("th", {}, label)))),
    el("tbody", {}, rows.map((r) => el("tr", {},
      cols.map(([, col, render, empty]) => el("td", {}, cell(table, r, col, render, empty))))))));
}

function findings(list) {
  if (list === null || list === undefined) return na("Evidence unavailable");
  if (!list.length) return "No findings recorded";
  const grouped = new Map();
  for (const f of list) {
    const key = JSON.stringify([f.outcome, f.rule, f.entity, f.detail, f.source]);
    const item = grouped.get(key);
    if (item) item.count += 1;
    else grouped.set(key, { finding: f, count: 1 });
  }
  const repeated = grouped.size < list.length;
  return el("div", {}, el("ul", { class: "findings" }, [...grouped.values()].map(
    ({ finding: f, count }) => el("li", {}, pill(f.outcome), " ", named(f.rule),
      f.entity ? ` · ${f.entity}` : "",
      f.detail ? el("span", { class: "muted" }, ` · ${JSON.stringify(f.detail)}`) : "",
      f.source ? el("span", { class: "muted" }, ` (source: ${friendly(f.source)})`) : "",
      count > 1 ? el("span", { class: "badge" }, `${count} matching findings`) : null))),
    repeated ? el("p", { class: "muted" }, "Identical findings are grouped for readability. "
      + "Several extracted claims can flag the same problem. This is not an occurrence count.") : null);
}

function turnFacts(turn) {
  if (!turn) return [el("dt", {}, "Turn"), el("dd", {}, na("turn row not found"))];
  return [
    el("dt", {}, "Trace"), el("dd", {}, cell("turns", turn, "trace_id", copyable)),
    el("dt", {}, "Conversation ID"), el("dd", {}, cell("turns", turn, "session_id", copyable)),
    el("dt", {}, "Request source"), el("dd", {}, cell("turns", turn, "traffic_class", named),
      " · test case ", cell("turns", turn, "scenario_id"),
      " · agent provider ", cell("turns", turn, "provider")),
    el("dt", {}, "Request / privacy checks"), el("dd", {}, cell("turns", turn, "http_status"), " / ",
      cell("turns", turn, "privacy_status"),
      el("span", { class: "muted" }, " (HTTP 200 means the request completed. Privacy ok is not an answer-quality grade.)")),
  ];
}

function repairAttempts(list) {
  if (list === null || list === undefined) return na("unavailable: no repair_attempts table");
  if (!list.length) return "none recorded";
  const items = (v) => (v && v.length ? v.join(", ") : "none");
  return list.map((a) => el("dl", { class: "attempt" },
    el("dt", {}, "Status"), el("dd", {}, cell("repair_attempts", a, "status", pill),
      " · ", cell("repair_attempts", a, "outcome", named),
      a.outcome === "submitted" ? el("p", { class: "muted" },
        "The agent handed back code for checking. This does not mean a PR was opened or approved.") : null),
    el("dt", {}, "Repair-agent activity"), el("dd", {}, cell("repair_attempts", a, "llm_calls"),
      " model calls, ", cell("repair_attempts", a, "tool_calls"), " tool calls. Last recorded step: ",
      cell("repair_attempts", a, "last_event", named), " ", a.last_tool || "",
      el("span", { class: "muted" }, " (counts from recorded events, not an estimate)")),
    el("dt", {}, "Original code version"), el("dd", {}, cell("repair_attempts", a, "base_sha", copyable)),
    el("dt", {}, "Proposed patch fingerprint"), el("dd", {}, cell("repair_attempts", a, "patch_sha256", copyable)),
    el("dt", {}, "Development code checks"), el("dd", {},
      "Bug reproduction test: original code ", cell("repair_attempts", a, "regression_on_base"),
      ", proposed fix ", cell("repair_attempts", a, "regression_on_candidate"),
      ". Unit tests: ", cell("repair_attempts", a, "unit_on_candidate"),
      ". Boundary violations: original code ", cell("repair_attempts", a, "boundary_base_disagree", items),
      ", proposed fix ", cell("repair_attempts", a, "boundary_candidate_disagree", items),
      el("span", { class: "muted" }, " (A failing reproduction test on the original and a passing one on the fix supports the repair. Full answer-quality validation is separate.)")),
    el("dt", {}, "Acceptance check"), el("dd", {}, cell("repair_attempts", a, "validation_state", pill),
      a.validation_state === "BLOCKED" ? el("p", { class: "muted" },
        "This recorded check could not accept the fix. See its reasons below.") : null,
      cell("repair_attempts", a, "validation_reasons", reasons)),
    el("dt", {}, "Validation fingerprint (CI verdict)"), el("dd", {},
      cell("repair_attempts", a, "ci_verdict_sha256", copyable)),
    el("dt", {}, "Limitations of this assessment"), el("dd", {},
      cell("repair_attempts", a, "validation_qualifications", reasons))));
}

// Only runs the repair lane recorded, with its latest receipt as stored. No receipt is never
// shown as a pass, and the receipt is plain text, not a green pill. The local note needs a
// recorded verdict (only the investigate step's local gates write one).
function ciRuns(list) {
  const runs = (list || []).filter((a) => a.ci_run_id);
  if (!runs.length) {
    const local = (list || []).some((a) => a.ci_verdict_sha256);
    return na("unavailable: no GitHub workflow run recorded"
      + (local ? ". The CI verdict above was run locally" : ""));
  }
  return runs.map((a) => el("div", {}, `run ${a.ci_run_id}: `,
    !Array.isArray(a.ci_receipt_reasons) ? "no CI receipt recorded yet"
      : a.ci_receipt_reasons.length ? `receipt not accepted (${a.ci_receipt_reasons.join(", ")})`
        : "receipt bound: run, bot statuses, sealed verdict and bot draft",
    a.ci_receipt_at ? el("span", { class: "muted" }, ` at ${a.ci_receipt_at}`) : ""));
}

// Current CI comes from the persisted, incident-bound observation. A prior ACCEPT does
// not become current success when GitHub could not be read or the candidate changed.
function currentFixStatus(ci) {
  const accepted = ci.ci_status === "accepted" && ci.verdict === "ACCEPT" && !ci.stale;
  // A sealed CI BLOCKED bound to this run and candidate. Never green, never "not verified".
  const blocked = ci.ci_status === "blocked" && ci.verdict === "BLOCKED" && !ci.stale;
  let label = { stale: "CI result needs rechecking", unverified: "CI result not verified",
    read_failed: "Could not refresh CI status", blocked: "CI blocked · fix not accepted" }[
    ci.stale ? "stale" : ci.ci_status] || "CI status unavailable";
  if (accepted) {
    label = ci.pr_state === "merged" ? "CI passed · PR merged; deployment not verified"
      : ci.pr_state === "closed" ? "CI passed · PR closed"
      : ci.review_state === "approved" ? "CI passed · human review approved"
      : ci.review_state === "changes_requested" ? "CI passed · reviewer requested changes"
      : ci.pr_state === "open" && ci.is_draft === true ? "CI passed · draft awaiting review"
      : "CI passed · check PR review state";
  }
  return el("span", { class: `pill ${accepted ? "PASS" : blocked ? "BLOCKED" : "UNKNOWN"}` }, label);
}

function humanRepairHold(status) {
  return ["needs_human_security", "needs_human_uncategorized"].includes(status);
}

function incidentFixStatus(incident) {
  if (humanRepairHold(incident.repair_status)) return el("span", {
    class: "pill UNKNOWN", title: incident.repair_status }, "Human handling required · automatic repair held");
  return incident.current_ci ? currentFixStatus(incident.current_ci)
    : cell("incidents", incident, "repair_status", pill);
}

function currentCI(ci, repairStatus) {
  if (!ci) return null;
  const accepted = ci.ci_status === "accepted" && ci.verdict === "ACCEPT" && !ci.stale;
  // A sealed CI BLOCKED bound to this run and candidate. Never green, never "not verified".
  const blocked = ci.ci_status === "blocked" && ci.verdict === "BLOCKED" && !ci.stale;
  const prState = ci.pr_state === "merged" ? "Merged"
    : ci.pr_state === "closed" ? "Closed"
    : ci.pr_state === "open" ? (ci.is_draft ? "Open draft" : "Open") : "State not verified";
  const review = { review_pending: "Awaiting human review", approved: "Human review approved",
    changes_requested: "Reviewer requested changes", unknown: "Review state not verified" }[ci.review_state]
    || "Review state not verified";
  const link = (url, text) => url ? el("a", { href: url, rel: "noopener noreferrer" }, text)
    : na("No link recorded");
  return el("div", { class: "card current-ci" },
    el("h3", {}, accepted || blocked ? "Current CI checkpoint" : "Last recorded CI checkpoint", currentFixStatus(ci)),
    humanRepairHold(repairStatus) ? el("p", { class: "na" },
      "This incident requires human handling. CI passing does not remove that hold.") : null,
    el("dl", {},
      el("dt", {}, "Repair PR"), el("dd", {}, link(ci.pr_url, "Open repair PR"),
        ` · ${prState} · ${review}`),
      el("dt", {}, "GitHub Actions"), el("dd", {}, link(ci.run_url,
        ci.run_id ? `Open CI run ${ci.run_id}` : "Open recorded CI run")),
      el("dt", {}, "Last checked (UTC)"), el("dd", {}, ci.observed_at ? ts(ci.observed_at)
        : na("No observation time recorded")),
      el("dt", {}, accepted ? "Accepted grading result" : "Recorded grading result"),
      el("dd", {}, ci.verdict || "unavailable", accepted || blocked ? "" : " (not verified as current)"),
      el("dt", {}, "Target example"), el("dd", {}, `${ci.target_case}: original `
        + `${ci.base_passes}/${ci.base_repeats} passed → proposed fix `
        + `${ci.candidate_passes}/${ci.candidate_repeats} passed`),
      el("dt", {}, "Evaluation coverage"), el("dd", {}, `${ci.cases_graded} cases; `
        + (ci.coverage_complete ? "complete on both versions" : "incomplete")
        + (ci.no_regressions ? "; no regressions recorded" : "; regressions recorded")),
      el("dt", {}, "Unit tests"), el("dd", {}, ci.unit_status || "unavailable"),
      el("dt", {}, "Run type"), el("dd", {}, ci.mode === "cached_evidence"
        ? "Regrade of previously captured answers with fresh code checks, not a fresh agent run."
        : ci.mode === "live" ? "Recorded agent grading run."
        : "Grading mode not recorded in the CI verdict.", ci.new_model_calls === 0 ? " No new model calls." : ""),
      el("dt", {}, "Grading recorded (UTC)"), el("dd", {}, ci.recorded_at ? ts(ci.recorded_at) : "—"),
      el("dt", {}, "Candidate code version"), el("dd", {}, copyable(ci.candidate_sha))),
    !accepted && ci.reasons && ci.reasons.length ? reasons(ci.reasons) : null,
    el("p", { class: "muted" }, "This checkpoint is the latest stored observation. "
      + "A passing CI result does not resolve the incident or deploy the fix."));
}

function earlierRepair(incident) {
  const attempts = incident.repair_attempts;
  const first = attempts && attempts[0];
  return el("details", {}, el("summary", {}, "Earlier repair attempt",
    first && first.created_at ? " · recorded " : "",
    first && first.created_at ? ts(first.created_at) : null),
    el("p", { class: "muted" }, "Preserved as recorded. This earlier validation result is "
      + "separate from the current CI checkpoint above."),
    repairAttempts(attempts));
}

function renderIncidents(rows) {
  if (rows === null) return na("unavailable: the incidents table is missing from this DB");
  if (!rows.length) {
    return el("p", { class: "empty" }, "No incidents in this DB. An UNKNOWN evaluation never "
      + "opens an incident, so this is not the same as every turn passing.");
  }
  return rows.map((i) => el("div", { class: "card", id: `incident-${i.incident_id}` },
    el("h3", {}, el("span", { class: "id" }, i.incident_id), pill(i.severity),
      named(i.rule), pill(i.status), `revision ${i.revision}`),
    currentCI(i.current_ci, i.repair_status),
    el("dl", {},
      el("dt", {}, "Checking-rule version"), el("dd", {}, cell("incidents", i, "rule_version")),
      el("dt", {}, "Recorded occurrences"), el("dd", {}, cell("incidents", i, "occurrence_count"),
        el("p", { class: "muted" }, "Detections grouped under this problem, possibly across conversations. Not repair attempts.")),
      el("dt", {}, "Proposed fix status"), el("dd", {}, incidentFixStatus(i)),
      el("dt", {}, "Alert delivery"), el("dd", {}, cell("incidents", i, "delivery_status", pill)),
      ...(i.current_ci ? [
        el("dt", {}, "Earlier attempt"), el("dd", {}, earlierRepair(i)),
      ] : [
        el("dt", {}, "Draft PR"), el("dd", {}, missing("incidents.pr_url") ? na()
          : i.pr_url ? el("a", { href: i.pr_url, rel: "noopener noreferrer" }, i.pr_url)
            : "none recorded"),
        el("dt", {}, "Repair attempt"), el("dd", {}, repairAttempts(i.repair_attempts)),
        el("dt", {}, "CI workflow run"), el("dd", {}, ciRuns(i.repair_attempts)),
      ]),
      el("dt", {}, "Opened / last updated (UTC)"), el("dd", {}, cell("incidents", i, "opened_at", ts), " / ",
        cell("incidents", i, "updated_at", ts))),
    i.occurrences === null ? na("occurrences unavailable")
      : i.occurrences.map((o) => el("div", { class: "card" },
        el("h3", {}, `Occurrence · incident revision ${o.revision}`,
          el("span", { class: "muted" }, cell("occurrences", o, "created_at", ts))),
        el("dl", {},
          el("dt", {}, "Turn"), el("dd", {}, cell("occurrences", o, "turn_id", copyable)),
          ...turnFacts(o.turn),
          el("dt", {}, "Affected tool / check / item"), el("dd", {}, cell("occurrences", o, "tool"), " ",
            cell("occurrences", o, "field"), " ", cell("occurrences", o, "entity")),
          el("dt", {}, "Supporting findings"), el("dd", {}, findings(o.evidence)))))));
}

function renderEvaluations(rows) {
  if (rows === null) return na("unavailable: the evaluations table is missing from this DB");
  if (!rows.length) return el("p", { class: "empty" }, "No evaluation results are recorded in this database yet.");
  return rows.map((e) => el("div", { class: "card" },
    el("h3", {}, pill(e.label), named(e.family),
      el("span", { class: "muted" }, cell("evaluations", e, "evaluator_version")),
      el("span", { class: "muted" }, cell("evaluations", e, "created_at", ts))),
    el("dl", {},
      el("dt", {}, "Turn"), el("dd", {}, copyable(e.turn_id)),
      ...turnFacts(e.turn),
      el("dt", {}, "Claim extraction"), el("dd", {}, cell("evaluations", e, "extraction_status"),
        ", model ", cell("evaluations", e, "extraction_model"),
        ", errors ", cell("evaluations", e, "extraction_errors", (v) => v.join(", ") || "none")),
      el("dt", {}, "Assessment complete?"), el("dd", {}, cell("evaluations", e, "coverage_complete",
        (v) => (v ? "yes" : "no, an UNKNOWN finding means this cannot certify a comparison"))),
      el("dt", {}, "Findings"), el("dd", {}, findings(e.findings)))));
}

function renderCoverage(c) {
  if (c === null) return na("unavailable: turns or evaluations table missing");
  const classes = Object.entries(c.root_turns_by_traffic_class);
  return [
    el("p", { class: "muted" }, "Each turn is one user request and the agent response. Counts cover only this database, "
      + "not all project runs. UNKNOWN and pending results are not passes."),
    tableOf("turns", classes.map(([k, v]) => ({ traffic_class: k, ...v })), [
      ["Request source", "traffic_class", named], ["User requests", "turns"],
      ["Without any evaluation", "without_evaluation"]]),
    el("h3", {}, "Checks with recorded results"),
    c.families.length ? tableOf("evaluations", c.families, [["Check", "family", named],
      ["Labels", "labels", (v) => Object.entries(v).map(([l, n]) => `${l} ${n}`).join(", ")],
      ["Turns pending (no row)", "turns_without_row"]])
      : el("p", { class: "empty" }, "No family has any evaluation rows."),
    el("h3", {}, "Checks without results in this database"),
    el("p", {}, c.planned_without_evaluator.map((n) => el("span", { class: "pill UNKNOWN" },
      `${n}: missing`)).reduce((a, b) => [...a, " ", b], [])),
  ];
}

// Held while the AX monitor is muted: neither sent nor failed, released on unmute.
const outboxStatus = (v) => (v === "held_muted"
  ? el("span", { class: "pill held_muted", title: "Not sent while the AX monitor is muted" },
    "held, AX muted") : pill(v));
const usd = (v) => `$${v.toFixed(4)}`;

// Each card is one recorded job. Its processing status and its result are separate.
function renderJobs(rows) {
  if (rows === null) return na("Background-task records are unavailable in this database.");
  if (!rows.length) return el("p", { class: "empty" }, "No background tasks recorded.");
  const type = (j) => ({ critical_eval: "Answer evaluation", investigate: "Repair investigation" }[j.kind]
    || "Background task");
  const result = (j) => {
    if (j.kind === "critical_eval") return j.evaluation_label
      ? el("span", {}, pill(j.evaluation_label), " · price and availability")
      : na("No evaluation result recorded for this task");
    if (j.kind === "investigate") return el("span", {},
      j.outcome ? named(j.outcome) : "No proposal outcome recorded",
      j.validation_state ? el("span", {}, " · acceptance check ", pill(j.validation_state)) : null);
    return na("No result recorded for this task type");
  };
  return [
    el("p", { class: "muted" }, "Each card is one task. Separate answer evaluations may belong "
      + "to different requests. This list is not a before-and-after patch comparison."),
    ...rows.map((j) => el("article", { class: "card job-card" },
      el("h3", {}, type(j), processStatus(j.status)),
      el("p", { class: "muted" }, j.kind === "critical_eval"
        ? "Checked one travel-agent answer for price and availability errors."
        : j.kind === "investigate"
        ? "Investigated an incident and tried to propose a code fix."
        : named(j.kind)),
      el("dl", {},
        el("dt", {}, "Recorded task result"), el("dd", {}, result(j)),
        el("dt", {}, "Request (turn)"), el("dd", {}, j.turn_id ? copyable(j.turn_id)
          : "No request linked to this task"),
        el("dt", {}, "Conversation"), el("dd", {}, j.session_id ? copyable(j.session_id)
          : "No conversation linked to this task"),
        el("dt", {}, "Incident"), el("dd", {}, j.incident_id
          ? el("a", { href: `#incident-${j.incident_id}` }, j.incident_id)
          : "No incident link recorded")),
      el("details", { class: "job-details" }, el("summary", {}, "Timing and task details"),
        el("dl", {},
          el("dt", {}, "Created (UTC)"), el("dd", {}, j.created_at ? ts(j.created_at) : "—"),
          el("dt", {}, "Started (UTC)"), el("dd", {}, j.started_at ? ts(j.started_at) : "—"),
          el("dt", {}, "Finished (UTC)"), el("dd", {}, j.finished_at ? ts(j.finished_at) : "—"),
          ...(["queued", "failed_retryable"].includes(j.status) && j.next_at
            ? [el("dt", {}, "Eligible to run (UTC)"), el("dd", {}, ts(j.next_at))] : []),
          el("dt", {}, "Attempts"), el("dd", {}, j.attempts ?? "unavailable"),
          el("dt", {}, "Last processing error"), el("dd", {}, j.last_error_class || "none recorded"),
          el("dt", {}, "Task ID"), el("dd", {}, copyable(j.job_id)),
          ...(j.trace_id ? [el("dt", {}, "Trace ID"), el("dd", {}, copyable(j.trace_id))] : []))))),
  ];
}

function render() {
  const source = document.getElementById("source");
  source.textContent = { control: "CONTROL data", development: "Development data" }[state.source]
    || "Live ops DB";
  source.className = `badge ${state.source}`;
  document.getElementById("generated").textContent = state.generated_at
    ? `snapshot ${state.generated_at}` : "";
  const note = document.getElementById("source-note");
  note.hidden = state.source === "development";
  note.className = state.source === "live" ? "banner" : "banner warn";
  note.textContent = state.source === "control"
    ? "CONTROL data: stub agent provider and stub extractor controls. Not a live incident, "
      + "not agent behaviour and not evidence of grader accuracy."
    : "Live ops DB. Labels are automated grader output with no human labels, not validated "
      + "accuracy. UNKNOWN means inconclusive and is not a pass."
      + (state.derivation ? ` Derived working copy (${state.derivation.created_at}) of a frozen `
        + `schema v${state.derivation.derived_from_schema} DB, snapshot sha256 `
        + `${state.derivation.snapshot_sha256}. Rows keep their original IDs and times, `
        + "nothing was re-sent or re-graded." : "");
  const err = document.getElementById("error");
  err.hidden = !state.error;
  err.textContent = state.error || "";
  if (state.error) return;
  const unavailable = state.unavailable;
  const un = document.getElementById("unavailable");
  un.hidden = !unavailable.length;
  const otherUnavailable = unavailable.filter((u) => u !== "ci_runs");
  un.replaceChildren(
    ...(unavailable.includes("ci_runs") ? [el("p", {}, "CI results unavailable: This database has no linked "
      + "GitHub Actions run. View CI results on GitHub.")] : []),
    ...(otherUnavailable.length ? ["Not available from this DB or integration, shown as "
      + "unavailable, never 0:",
    el("ul", {}, otherUnavailable.map((u) => el("li", {}, el("code", {}, u))))] : []));

  const put = (id, ...nodes) => document.querySelector(`#${id} .body`).replaceChildren(
    ...nodes.flat().filter((n) => n !== null && n !== undefined));
  put("incidents", renderIncidents(state.incidents));
  put("jobs", renderJobs(state.jobs));
  put("outbox", tableOf("outbox", state.outbox, [["Key", "dedupe_key"],
    ["Status", "status", outboxStatus], ["Attempts", "attempts"], ["SMTP", "smtp_code"],
    ["Last error", "last_error_class"], ["Message-ID", "message_id"],
    ["Subject", "subject"], ["Created", "created_at", ts], ["Accepted", "accepted_at", ts]]),
  el("p", { class: "muted" }, "Accepted means Mailpit or the configured mail server received the email. It does not "
    + "mean someone read it. This list covers only the selected database."));
  put("evaluations", renderEvaluations(state.evaluations));
  put("coverage", renderCoverage(state.coverage));
  put("usage", tableOf("usage", state.usage, [["Component", "component", named],
    ["Model calls", "calls"], ["Models", "models", (v) => v.join(", ")],
    ["Input tokens", "input_tokens"], ["Output tokens", "output_tokens"],
    ["Cache read", "cache_read"], ["Cache write", "cache_write"],
    ["USD estimate", "usd_estimate", usd, () => na("UNKNOWN")]]),
  el("p", { class: "muted" }, "USD shows UNKNOWN unless every call in the component carries "
    + "an estimate. No verified price table is applied here."));
  put("ax-bridge", renderBridge(state.ax_bridge));
  renderProgressStatus();
  document.getElementById("chat-form").hidden = !(state.progress && state.progress.available
    && state.progress.label === "integrated");
}

// AX monitor bridge status. Green only for a connected bridge with every rate monitor
// unmuted. Muted, missing, stale or unread states say so in words.
function renderBridge(b) {
  if (!b) return na("unavailable: this server does not report the AX bridge");
  const label = { not_configured: "not configured", not_started: "not started",
    checking: "checking", connected: "connected", error: "error (AX unreachable or unread)",
    config_error: "config error (monitor missing or not on the fact)", stale: "stale" }[b.state]
    || "unknown";
  const cls = b.state === "connected" ? "PASS"
    : ["error", "config_error"].includes(b.state) ? "FAIL" : "UNKNOWN";
  const poll = b.poll_interval_s ? `${b.poll_interval_s} s`
    : b.proposed_poll_s ? `not active (proposed default ${b.proposed_poll_s} s)` : "unknown";
  return [
    el("dl", { class: "facts" },
      el("dt", {}, "Bridge"), el("dd", {}, el("span", { class: `pill ${cls}` }, label)),
      el("dt", {}, "Alerting"), el("dd", {}, b.alerting === "healthy"
        ? el("span", { class: "pill PASS" }, "ready to alert")
        : el("span", { class: "pill UNKNOWN" }, "not alerting")),
      el("dt", {}, "Poll interval"), el("dd", {}, poll),
      el("dt", {}, "Last successful bridge poll"), el("dd", {}, b.last_success_at
        ? ts(b.last_success_at) : na("none recorded")),
      el("dt", {}, "Last attempt"), el("dd", {}, b.last_attempt_at ? ts(b.last_attempt_at) : "—"),
      el("dt", {}, "Last error"), el("dd", {}, b.last_error_class || "—"),
      el("dt", {}, "Monitors"), el("dd", {}, b.monitors.length
        ? b.monitors.map((m) => el("div", {}, `${m.family} `, pill(m.status),
          m.notifications_enabled === false ? el("span", { class: "na" }, " muted") : "",
          m.evaluated_at ? el("span", { class: "muted" }, " AX evaluated ", ts(m.evaluated_at))
            : ""))
        : "none reported")),
    b.reasons.length ? el("ul", { class: "findings" }, b.reasons.map((r) => el("li", {}, r)))
      : null,
    el("p", { class: "muted" }, b.delay_note)];
}

function renderProgressStatus(extra) {
  const box = document.getElementById("progress-status");
  const p = state && state.progress;
  if (!p || !p.available) {
    box.className = "banner warn";
    box.textContent = "Live progress is unavailable in this viewer. Existing records above can still be inspected. "
      + "To send a new message or follow live steps, use the workbench integrated with the chat service.";
  } else if (p.label === "fixture") {
    box.className = "banner warn";
    box.replaceChildren(el("span", { class: "badge fixture" }, "FIXTURE"),
      " Labelled fixture events for UI checks, not a real turn.");
  } else {
    box.className = "banner";
    box.textContent = "Events are emitted by the agent wrapper hooks as they happen.";
  }
  if (extra) box.append(el("div", {}, extra));
}

async function load() {
  try {
    const res = await fetch("state", { cache: "no-store" });
    state = await res.json();
    state.unavailable = state.unavailable || [];
  } catch (e) {
    state = { source: "", unavailable: [], error: `Could not load /ops/state: ${e.message}` };
  }
  render();
}

// Streams real wrapper events for one turn. `done` runs once the server ends the stream.
function followStream(id, done) {
  const list = document.getElementById("progress-events");
  list.replaceChildren();
  if (stream) stream.close();
  stream = new EventSource(`progress/${encodeURIComponent(id)}`);
  for (const name of PROGRESS_EVENTS) {
    stream.addEventListener(name, (msg) => {
      const d = JSON.parse(msg.data);
      list.append(el("li", { class: `step ${name}` }, el("code", {}, d.at || "no timestamp"), " ",
        el("strong", { title: name }, friendly(name)), d.tool ? ` ${d.tool}` : "", d.reason ? ` (${d.reason})` : ""));
    });
  }
  stream.addEventListener("end", () => { stream.close(); if (done) done(); });
  stream.onerror = () => {
    stream.close();
    if (!list.children.length) renderProgressStatus("The event stream failed or was refused.");
  };
}

async function follow(event) {
  event.preventDefault();
  const id = document.getElementById("turn-id").value.trim();
  if (!state.progress || !state.progress.available) {
    document.getElementById("progress-events").replaceChildren();
    const res = await fetch(`progress/${encodeURIComponent(id)}`);
    const body = await res.json().catch(() => ({}));
    renderProgressStatus(`HTTP ${res.status}: ${body.detail || "no detail"}`);
    return;
  }
  followStream(id);
}

async function sendTurn(event) {
  event.preventDefault();
  const reply = document.getElementById("chat-reply");
  const links = document.getElementById("turn-links");
  reply.hidden = true;
  links.hidden = true;
  const message = document.getElementById("chat-message").value;
  const res = await fetch("../chat/async", { method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, conversation_id: conversationId }) });
  if (res.status !== 202) {
    renderProgressStatus(`/chat/async answered HTTP ${res.status}. No turn was started.`);
    return;
  }
  const { turn_id: id } = await res.json();
  document.getElementById("turn-id").value = id;
  followStream(id, () => showResult(id));
}

async function showResult(id) {
  const reply = document.getElementById("chat-reply");
  const res = await fetch(`../turns/${encodeURIComponent(id)}`, { cache: "no-store" });
  const r = res.ok ? await res.json() : { status: "unknown", http_status: res.status };
  reply.hidden = false;
  if (r.status === "done") {
    conversationId = r.conversation_id;
    reply.replaceChildren(el("strong", {}, "Agent: "), r.reply);
  } else if (r.error === "generic_error") {
    // The served fallback: keep the session so a retry counts in the same conversation.
    conversationId = r.conversation_id;
    reply.replaceChildren(el("strong", {}, "Agent: "), r.reply, " ",
      el("span", { class: "na" }, `generic error, HTTP ${r.http_status}`));
  } else {
    reply.replaceChildren(el("span", { class: "na" },
      `No reply: ${r.status}${r.http_status ? ` (HTTP ${r.http_status})` : ""}`));
  }
  await load();
  renderTurnLinks(id);
}

// Links for one turn, read from /ops/state. Absent rows say so rather than guessing.
function renderTurnLinks(id) {
  const links = document.getElementById("turn-links");
  const turn = (state.turns || []).find((t) => t.turn_id === id);
  const evals = (state.evaluations || []).filter((e) => e.turn_id === id);
  const incidents = (state.incidents || []).filter((i) =>
    (i.occurrences || []).some((o) => o.turn_id === id));
  const attempts = incidents.flatMap((i) => i.repair_attempts || []);
  const prs = incidents.filter((i) => i.pr_url);
  const none = (text) => el("span", { class: "muted" }, text);
  links.replaceChildren(
    el("dt", {}, "Stored turn"), el("dd", {}, state.turns === null || state.turns === undefined
      ? na() : turn ? copyable(id) : none("not in the store")),
    el("dt", {}, "Trace"), el("dd", {}, turn ? cell("turns", turn, "trace_id", copyable) : "—"),
    el("dt", {}, "Evaluations"), el("dd", {}, evals.length
      ? evals.map((e) => el("span", {}, `${e.family} `, pill(e.label), " "))
      : none("none yet: the evaluation worker has not graded this turn")),
    el("dt", {}, "Incidents"), el("dd", {}, incidents.length
      ? incidents.map((i) => el("a", { href: "#incidents" }, i.incident_id, " "))
      : none("none for this turn")),
    el("dt", {}, "CI"), el("dd", {}, attempts.length
      ? attempts.map((a) => el("span", {}, `${a.job_id}: `, pill(a.validation_state), " "))
      : missing("ci_runs") ? na("No GitHub Actions run is linked to this database.") : "—"),
    el("dt", {}, "Draft PR"), el("dd", {}, prs.length
      ? prs.map((i) => el("a", { href: i.pr_url, rel: "noopener noreferrer" }, i.pr_url))
      : none("none")));
  links.hidden = false;
}

document.getElementById("refresh").addEventListener("click", load);
document.getElementById("progress-form").addEventListener("submit", follow);
document.getElementById("chat-form").addEventListener("submit", sendTurn);
load();

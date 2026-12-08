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
const pill = (v) => (v === null || v === undefined ? "—" : el("span", { class: `pill ${v}` }, v));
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
  if (list === null || list === undefined) return na();
  if (!list.length) return "none";
  return el("ul", { class: "findings" }, list.map((f) => el("li", {},
    pill(f.outcome), " ", el("code", {}, f.rule),
    f.entity ? ` ${f.entity}` : "",
    f.detail ? el("span", { class: "muted" }, ` ${JSON.stringify(f.detail)}`) : "",
    f.source ? el("span", { class: "muted" }, ` (source ${f.source})`) : "")));
}

function turnFacts(turn) {
  if (!turn) return [el("dt", {}, "Turn"), el("dd", {}, na("turn row not found"))];
  return [
    el("dt", {}, "Trace"), el("dd", {}, cell("turns", turn, "trace_id", copyable)),
    el("dt", {}, "Session"), el("dd", {}, cell("turns", turn, "session_id", copyable)),
    el("dt", {}, "Traffic"), el("dd", {}, cell("turns", turn, "traffic_class"),
      ", scenario ", cell("turns", turn, "scenario_id"),
      ", agent provider ", cell("turns", turn, "provider")),
    el("dt", {}, "HTTP / privacy"), el("dd", {}, cell("turns", turn, "http_status"), " / ",
      cell("turns", turn, "privacy_status"),
      el("span", { class: "muted" }, " (transport only, not a quality verdict)")),
  ];
}

function repairAttempts(list) {
  if (list === null || list === undefined) return na("unavailable: no repair_attempts table");
  if (!list.length) return "none recorded";
  const items = (v) => (v && v.length ? v.join(", ") : "none");
  return list.map((a) => el("dl", { class: "attempt" },
    el("dt", {}, "Status"), el("dd", {}, cell("repair_attempts", a, "status", pill),
      " outcome ", cell("repair_attempts", a, "outcome")),
    el("dt", {}, "Progress"), el("dd", {}, cell("repair_attempts", a, "llm_calls"),
      " model calls, ", cell("repair_attempts", a, "tool_calls"), " tool calls, last ",
      cell("repair_attempts", a, "last_event"), " ", a.last_tool || "",
      el("span", { class: "muted" }, " (counts from recorded events, not an estimate)")),
    el("dt", {}, "Base"), el("dd", {}, cell("repair_attempts", a, "base_sha", copyable)),
    el("dt", {}, "Patch"), el("dd", {}, cell("repair_attempts", a, "patch_sha256", copyable)),
    el("dt", {}, "DEV checks"), el("dd", {},
      "regression on base ", cell("repair_attempts", a, "regression_on_base"),
      ", on candidate ", cell("repair_attempts", a, "regression_on_candidate"),
      ", unit ", cell("repair_attempts", a, "unit_on_candidate"),
      ", CI boundary failures base ", cell("repair_attempts", a, "boundary_base_disagree", items),
      " / candidate ", cell("repair_attempts", a, "boundary_candidate_disagree", items),
      el("span", { class: "muted" }, " (code checks, not a quality verdict)")),
    el("dt", {}, "Validation"), el("dd", {}, cell("repair_attempts", a, "validation_state", pill),
      " ", cell("repair_attempts", a, "validation_reasons", items)),
    el("dt", {}, "CI verdict"), el("dd", {},
      cell("repair_attempts", a, "ci_verdict_sha256", copyable)),
    el("dt", {}, "Qualifications"), el("dd", {},
      cell("repair_attempts", a, "validation_qualifications", items))));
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

function renderIncidents(rows) {
  if (rows === null) return na("unavailable: the incidents table is missing from this DB");
  if (!rows.length) {
    return el("p", { class: "empty" }, "No incidents in this DB. An UNKNOWN evaluation never "
      + "opens an incident, so this is not the same as every turn passing.");
  }
  return rows.map((i) => el("div", { class: "card" },
    el("h3", {}, el("span", { class: "id" }, i.incident_id), pill(i.severity),
      el("code", {}, i.rule), pill(i.status), `r${i.revision}`),
    el("dl", {},
      el("dt", {}, "Rule version"), el("dd", {}, cell("incidents", i, "rule_version")),
      el("dt", {}, "Occurrences"), el("dd", {}, cell("incidents", i, "occurrence_count")),
      el("dt", {}, "Repair"), el("dd", {}, cell("incidents", i, "repair_status", pill)),
      el("dt", {}, "Alert delivery"), el("dd", {}, cell("incidents", i, "delivery_status", pill)),
      el("dt", {}, "Draft PR"), el("dd", {}, missing("incidents.pr_url") ? na()
        : i.pr_url ? el("a", { href: i.pr_url, rel: "noopener noreferrer" }, i.pr_url)
          : "none recorded"),
      el("dt", {}, "Repair attempt"), el("dd", {}, repairAttempts(i.repair_attempts)),
      el("dt", {}, "CI workflow run"), el("dd", {}, ciRuns(i.repair_attempts)),
      el("dt", {}, "Opened / updated"), el("dd", {}, cell("incidents", i, "opened_at", ts), " / ",
        cell("incidents", i, "updated_at", ts))),
    i.occurrences === null ? na("occurrences unavailable")
      : i.occurrences.map((o) => el("div", { class: "card" },
        el("h3", {}, `Occurrence r${o.revision}`,
          el("span", { class: "muted" }, cell("occurrences", o, "created_at", ts))),
        el("dl", {},
          el("dt", {}, "Turn"), el("dd", {}, cell("occurrences", o, "turn_id", copyable)),
          ...turnFacts(o.turn),
          el("dt", {}, "Cause"), el("dd", {}, cell("occurrences", o, "tool"), " ",
            cell("occurrences", o, "field"), " ", cell("occurrences", o, "entity")),
          el("dt", {}, "Evidence"), el("dd", {}, findings(o.evidence)))))));
}

function renderEvaluations(rows) {
  if (rows === null) return na("unavailable: the evaluations table is missing from this DB");
  if (!rows.length) return el("p", { class: "empty" }, "No evaluations in this DB.");
  return rows.map((e) => el("div", { class: "card" },
    el("h3", {}, pill(e.label), el("code", {}, e.family),
      el("span", { class: "muted" }, cell("evaluations", e, "evaluator_version")),
      el("span", { class: "muted" }, cell("evaluations", e, "created_at", ts))),
    el("dl", {},
      el("dt", {}, "Turn"), el("dd", {}, copyable(e.turn_id)),
      ...turnFacts(e.turn),
      el("dt", {}, "Extraction"), el("dd", {}, cell("evaluations", e, "extraction_status"),
        ", model ", cell("evaluations", e, "extraction_model"),
        ", errors ", cell("evaluations", e, "extraction_errors", (v) => v.join(", ") || "none")),
      el("dt", {}, "Coverage complete"), el("dd", {}, cell("evaluations", e, "coverage_complete",
        (v) => (v ? "yes" : "no, an UNKNOWN finding means this cannot certify a comparison"))),
      el("dt", {}, "Findings"), el("dd", {}, findings(e.findings)))));
}

function renderCoverage(c) {
  if (c === null) return na("unavailable: turns or evaluations table missing");
  const classes = Object.entries(c.root_turns_by_traffic_class);
  return [
    el("p", { class: "muted" }, "Root turns are /chat requests in this DB, not LLM calls "
      + "(see usage). A separate baseline capture is not included here."),
    tableOf("turns", classes.map(([k, v]) => ({ traffic_class: k, ...v })), [
      ["Traffic class", "traffic_class"], ["Root turns", "turns"],
      ["Without any evaluation", "without_evaluation"]]),
    el("h3", {}, "Evaluated families"),
    c.families.length ? tableOf("evaluations", c.families, [["Family", "family"],
      ["Labels", "labels", (v) => Object.entries(v).map(([l, n]) => `${l} ${n}`).join(", ")],
      ["Turns pending (no row)", "turns_without_row"]])
      : el("p", { class: "empty" }, "No family has any evaluation rows."),
    el("h3", {}, "Planned families with no evaluator rows"),
    el("p", {}, c.planned_without_evaluator.map((n) => el("span", { class: "pill UNKNOWN" },
      `${n}: missing`)).reduce((a, b) => [...a, " ", b], [])),
  ];
}

// Held while the AX monitor is muted: neither sent nor failed, released on unmute.
const outboxStatus = (v) => (v === "held_muted"
  ? el("span", { class: "pill held_muted", title: "Not sent while the AX monitor is muted" },
    "held, AX muted") : pill(v));
const usd = (v) => `$${v.toFixed(4)}`;

function render() {
  const source = document.getElementById("source");
  source.textContent = { control: "CONTROL data", development: "Development data" }[state.source]
    || "Live ops DB";
  source.className = `badge ${state.source}`;
  document.getElementById("generated").textContent = state.generated_at
    ? `snapshot ${state.generated_at}` : "";
  const note = document.getElementById("source-note");
  note.hidden = false;
  note.className = state.source === "live" ? "banner" : "banner warn";
  note.textContent = state.source === "development"
    ? "Development data: imported real agent runs and automated evaluations. Not production "
      + "rates or human-validated accuracy."
    : state.source === "control"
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
  const un = document.getElementById("unavailable");
  un.hidden = !state.unavailable.length;
  un.replaceChildren("Not available from this DB or integration, shown as unavailable, never 0:",
    el("ul", {}, state.unavailable.map((u) => el("li", {}, el("code", {}, u)))));

  const put = (id, ...nodes) => document.querySelector(`#${id} .body`).replaceChildren(
    ...nodes.flat().filter((n) => n !== null && n !== undefined));
  put("incidents", renderIncidents(state.incidents));
  put("jobs", tableOf("jobs", state.jobs, [["Kind", "kind"], ["Status", "status", processStatus],
    ["Attempts", "attempts"], ["Last error", "last_error_class"],
    ["Incident", "incident_id"], ["Created", "created_at", ts], ["Started", "started_at", ts],
    ["Finished", "finished_at", ts], ["Next due", "next_at", ts]]));
  put("outbox", tableOf("outbox", state.outbox, [["Key", "dedupe_key"],
    ["Status", "status", outboxStatus], ["Attempts", "attempts"], ["SMTP", "smtp_code"],
    ["Last error", "last_error_class"], ["Message-ID", "message_id"],
    ["Subject", "subject"], ["Created", "created_at", ts], ["Accepted", "accepted_at", ts]]),
  el("p", { class: "muted" }, "Accepted means the SMTP server returned 250, not that a person "
    + "read the alert."));
  put("evaluations", renderEvaluations(state.evaluations));
  put("coverage", renderCoverage(state.coverage));
  put("usage", tableOf("usage", state.usage, [["Component", "component"],
    ["LLM calls", "calls"], ["Models", "models", (v) => v.join(", ")],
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
    box.textContent = "Not integrated: the core service has not supplied progress events yet. "
      + "Nothing in this panel is live.";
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
        el("strong", {}, name), d.tool ? ` ${d.tool}` : "", d.reason ? ` (${d.reason})` : ""));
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
      : missing("ci_runs") ? na("unavailable: trusted CI is not integrated") : "—"),
    el("dt", {}, "Draft PR"), el("dd", {}, prs.length
      ? prs.map((i) => el("a", { href: i.pr_url, rel: "noopener noreferrer" }, i.pr_url))
      : none("none")));
  links.hidden = false;
}

document.getElementById("refresh").addEventListener("click", load);
document.getElementById("progress-form").addEventListener("submit", follow);
document.getElementById("chat-form").addEventListener("submit", sendTurn);
load();

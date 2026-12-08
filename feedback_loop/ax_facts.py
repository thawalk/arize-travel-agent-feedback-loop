"""Customer family facts for AX: one machine eval per (root span, family), opt-in.

One ax-mode tick (`export_tick`, called by `critical_loop quality-worker --alert-mode ax`):
1. Root traces: each new stored turn's persisted, already sanitised trace is read back from
   AX by trace ID. If it is not there it is sent once over OTLP HTTP and read back on later
   ticks. A sent trace is never re-sent, so a turn stays one root. Only a turn whose trace
   readback verified gets facts.
2. Facts: each such turn's canonical current outcome per customer family
   (`worker.family_facts`: native result plus grounder and code checks, price counted only
   on price/availability rules) is written onto its root span with `ax_evals.log` (SDK
   `update_evaluations(force_http=True)`) under `<family>_fact_<policy12>`.
AX native monitors count these evals. The three 5%/24h rates are then AX's. Price, security
and the session generic-error signal still alert directly from the worker and are written
here for visibility only.

Rules:
- Only a READY fact is written: no pending input (price lane row, native result) can still
  change it. A pending turn writes nothing, so AX shows it as missing, never as healthy.
  UNKNOWN is written as `unknown` with no score and stays out of a pass/fail rate.
- One writer: a non-blocking lock on the ledger, and calls are sequential. The ledger keeps
  the digest of the last write per (turn, eval name), so an exact replay sends nothing. A
  changed final fact (a late native revision) is written once more, last write wins.
- An SDK ack is not storage, visibility or proof that a native monitor counted the row.
  AX ingestion and monitor evaluation add their own delay (7-14 minutes was measured once,
  not an SLA), and monitor evaluation cadence is not assumed.
- The policy hash covers the rule map, the price grading contract, the active native
  contracts and the session rule, so any change is a new eval name, never a relabel, and
  native monitors must be repointed to it in the AX UI.
- Explanations are a fixed code header: closed rule identifiers and a coverage flag only.

Repair handoff (`repair_handoff`): when the bridge opens a NEW destination or tool rate
incident (only with its explicit `--repair-handoff`), the correlated turns are
`failing_turns` rows: the ledger's own fail facts with root time in the monitor's window
ending at its evaluatedAt, trace-verified and acked no later than it. That is correlation,
not proof that AX counted them. The latest such turn whose grader findings of that family
are tool-grounded has those stored findings linked to the incident and one bounded
investigation job queued through the existing store gate. Anything less leaves the
incident with a human, and no context is invented.
"""

import datetime as dt
import fcntl
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from feedback_loop import ax_evals, native_quality, security, store, worker
from feedback_loop.grounding import FAIL, PASS

POLICY_SHA256 = hashlib.sha256(
    json.dumps(
        [
            "ax_facts.v1",
            worker.ALERT_FAMILY,
            worker.RATE_FAMILIES,
            worker.CONTRACT_SHA256,
            {
                f: native_quality.contract(f, native_quality.ACTIVE)
                for f in (*worker.RATE_FAMILIES, security.FAMILY)
            },
            worker.GENERIC_SHA256,
        ],
        sort_keys=True,
    ).encode()
).hexdigest()
FAMILIES = (worker.FAMILY, *worker.RATE_FAMILIES, security.FAMILY, worker.GENERIC)
REPAIRABLE = ("clarification", "tool_correctness")  # only via grounded tool findings
ORACLE_TOOLS = ("search_flights", "search_hotels")
LEDGER = """
CREATE TABLE IF NOT EXISTS traces (
  turn_id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, root_at TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('sent', 'verified')), sent_at TEXT,
  verified_at TEXT);
CREATE TABLE IF NOT EXISTS facts (
  turn_id TEXT NOT NULL, family TEXT NOT NULL, eval_name TEXT NOT NULL,
  span_id TEXT NOT NULL, trace_id TEXT, session_id TEXT, traffic_class TEXT NOT NULL,
  root_at TEXT NOT NULL, label TEXT NOT NULL, digest TEXT NOT NULL,
  written_at TEXT NOT NULL, PRIMARY KEY (turn_id, eval_name));
"""
LEDGER_VERSION = 1
MAX_ROWS = 500  # facts per tick, one bounded batch per eval name
MAX_TRACES = 20  # trace readbacks per tick (one ax CLI read each)
_RULE = re.compile(r"[a-z_]{1,40}")
_SPAN = re.compile(r"[0-9a-f]{16}")


def eval_name(family: str) -> str:
    return ax_evals.check_eval_name(f"{family}_fact_{POLICY_SHA256[:12]}")


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def _utc(value) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return t.astimezone(dt.UTC) if t.tzinfo else None


def _ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=2)
    conn.row_factory = sqlite3.Row
    return conn


def root_at(spans: dict | None, span_id: str) -> str | None:
    """The root span's own start time (UTC ISO), the timestamp AX windows count by."""
    for s in (spans or {}).get("spans") or []:
        if s.get("span_id") == span_id and not s.get("parent_span_id"):
            ns = s.get("start_time_ns")
            if isinstance(ns, int) and ns > 0:
                t = dt.datetime.fromtimestamp(ns / 1e9, dt.UTC)
                return t.isoformat(timespec="microseconds")
    return None


def _turns(conn, classes, since) -> dict:
    marks = ",".join("?" * len(classes))
    # Session count as worker.session_generic_errors: the whole stored session, in order.
    rows = conn.execute(
        "SELECT turn_id, trace_id, session_id, traffic_class, created_at, privacy_status, spans,"
        " json_extract(record, '$.root_span_id') AS span_id,"
        " json_extract(record, '$.generic_error') AS generic_error,"
        " (SELECT count(*) FROM turns s WHERE s.session_id = t.session_id"
        " AND json_extract(s.record, '$.generic_error') = 1 AND (s.created_at < t.created_at"
        " OR (s.created_at = t.created_at AND s.turn_id <= t.turn_id))) AS session_errors"
        f" FROM turns t WHERE traffic_class IN ({marks}) AND created_at > ?"
        " ORDER BY created_at, turn_id",
        (*classes, since),
    )
    out = {}
    for r in rows:
        t = dict(r)
        t["spans"] = json.loads(t["spans"]) if t["spans"] else None
        t["root_at"] = (
            root_at(t["spans"], t["span_id"]) if _SPAN.fullmatch(str(t["span_id"])) else None
        )
        out[t["turn_id"]] = t
    return out


def facts(db_path: Path, verified: set, classes=("live",), lookback_days: float = 2.0):
    """(ready fact rows, pending count) for trace-verified turns of `classes`."""
    since = (dt.datetime.now(dt.UTC) - dt.timedelta(days=lookback_days)).isoformat()
    with closing(_ro(db_path)) as conn:
        conn.execute("BEGIN")  # one snapshot
        turns = {k: t for k, t in _turns(conn, classes, since).items() if k in verified}
        evals = [dict(r) for r in conn.execute(
            "SELECT turn_id, family, label, coverage_complete, contract_sha256,"
            " evaluator_version, json_extract(extraction, '$.kind') AS kind,"
            " json_extract(extraction, '$.native_outcome') AS native_outcome,"
            " json_extract(extraction, '$.evidence_at') AS evidence_at FROM evaluations"
            " WHERE json_extract(extraction, '$.kind') = ? OR family = ?",
            (native_quality.KIND, security.FAMILY)) if r["turn_id"] in turns]  # fmt: skip
        prices = [dict(r) for r in conn.execute(worker.PRICE_ROWS_SQL,
                  (worker.FAMILY, worker.CONTRACT_SHA256)) if r["turn_id"] in turns]  # fmt: skip
    fam = worker.turn_facts(native_quality.select_current(evals), prices)
    for t in turns.values():
        if t["generic_error"] is not None and t["session_id"]:
            label = FAIL if t["generic_error"] and t["session_errors"] > 1 else PASS
            fam[(t["turn_id"], worker.GENERIC)] = {"label": label, "rules": [], "ready": True,
                                                   "coverage_complete": True}  # fmt: skip
    out, pending = [], 0
    for (tid, family), f in sorted(fam.items()):
        turn = turns.get(tid)
        if turn is None or turn["root_at"] is None:
            continue  # no verified root span to attach to: never guessed
        if not f["ready"]:
            pending += 1
            continue
        label = f["label"] if f["label"] in ax_evals.LABELS else "UNKNOWN"
        name = eval_name(family)
        rules = ",".join(r for r in f["rules"] if _RULE.fullmatch(r)) or "none"
        coverage = "complete" if f["coverage_complete"] else "incomplete"
        out.append({
            "turn_id": tid, "family": family, "eval_name": name, "span_id": turn["span_id"],
            "trace_id": turn["trace_id"], "session_id": turn["session_id"],
            "traffic_class": turn["traffic_class"], "root_at": turn["root_at"],
            "label": ax_evals.LABELS[label], "score": {PASS: 1.0, FAIL: 0.0}.get(label),
            "explanation": ax_evals.explanation(
                name, label, f"rules={rules} coverage={coverage} policy={POLICY_SHA256[:12]}"),
        })  # fmt: skip
    return out, pending


def _digest(row: dict) -> str:
    keep = {k: row[k] for k in ("span_id", "label", "score", "explanation")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


def connect_ledger(path: Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5)
    conn.row_factory = sqlite3.Row
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, LEDGER_VERSION):
        conn.close()
        raise SystemExit(f"{Path(path).name} has ledger schema v{version}, need v1")
    conn.executescript(LEDGER)
    conn.execute(f"PRAGMA user_version={LEDGER_VERSION}")
    return conn


def export_traces(db_path, ledger, *, send, readback, classes=("live",), lookback_days=2.0):
    """Step 1. `readback(records)` -> {trace_id: {"verified": bool}} (one bounded read each),
    `send(records)` -> True when the OTLP HTTP export was accepted. A trace already in AX is
    recorded without sending. A sent trace is only read back, never sent again."""
    since = (dt.datetime.now(dt.UTC) - dt.timedelta(days=lookback_days)).isoformat()
    with closing(_ro(db_path)) as conn:
        turns = _turns(conn, classes, since)
    known = {
        r["turn_id"]: r["status"] for r in ledger.execute("SELECT turn_id, status FROM traces")
    }
    due = [
        t
        for t in turns.values()
        if known.get(t["turn_id"]) != "verified"
        and t["privacy_status"] == "ok"
        and t["spans"]
        and t["root_at"]
    ][:MAX_TRACES]
    if not due:
        return {"due": 0, "verified": 0, "sent": 0, "send_failed": 0}
    back = readback([t["spans"] for t in due])
    ok = [t for t in due if (back.get(t["trace_id"]) or {}).get("verified")]
    new = [t for t in due if t not in ok and t["turn_id"] not in known]
    sent = bool(new) and send([t["spans"] for t in new])
    at = _now()
    with ledger:
        ledger.executemany(
            "INSERT INTO traces VALUES (?,?,?,'verified',NULL,?) ON CONFLICT (turn_id) DO"
            " UPDATE SET status='verified', verified_at=excluded.verified_at",
            [(t["turn_id"], t["trace_id"], t["root_at"], at) for t in ok],
        )
        if sent:
            ledger.executemany(
                "INSERT INTO traces VALUES (?,?,?,'sent',?,NULL)",
                [(t["turn_id"], t["trace_id"], t["root_at"], at) for t in new],
            )
    return {"due": len(due), "verified": len(ok), "sent": len(new) if sent else 0,
            "send_failed": len(new) if new and not sent else 0}  # fmt: skip


def export_tick(db_path, ledger_path, *, client, space_id, project_name, send, readback,
                classes=("live",), log=ax_evals.log) -> dict:  # fmt: skip
    """One bounded ax-mode tick: root traces first, then ready facts of verified turns whose
    digest changed, one SDK call per eval name."""
    lock = open(Path(ledger_path).with_suffix(".lock"), "w")  # noqa: SIM115  held for the tick
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return {"status": "busy", "reason": "another export holds the ledger"}
    try:
        ledger = connect_ledger(ledger_path)
        traces = export_traces(db_path, ledger, send=send, readback=readback, classes=classes)
        verified = {
            r[0] for r in ledger.execute("SELECT turn_id FROM traces WHERE status='verified'")
        }
        rows, pending = facts(db_path, verified, classes)
        seen = {
            (r["turn_id"], r["eval_name"]): r["digest"]
            for r in ledger.execute("SELECT turn_id, eval_name, digest FROM facts")
        }
        due = [r for r in rows if seen.get((r["turn_id"], r["eval_name"])) != _digest(r)]
        due = due[:MAX_ROWS]
        sent = {}
        for name in sorted({r["eval_name"] for r in due}):
            batch = [r for r in due if r["eval_name"] == name]
            result = log(batch, name=name, client=client, space_id=space_id,
                         project_name=project_name)  # fmt: skip
            sent[name] = result
            if result["status"] != "sent_unverified":
                continue  # nothing recorded: the next tick resends the same rows
            at = _now()
            with ledger:
                ledger.executemany(
                    "INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [(r["turn_id"], r["family"], name, r["span_id"], r["trace_id"],
                      r["session_id"], r["traffic_class"], r["root_at"], r["label"],
                      _digest(r), at) for r in batch],
                )  # fmt: skip
        ledger.close()
        return {"status": "ok", "policy": POLICY_SHA256[:12], "traces": traces,
                "ready": len(rows), "pending": pending, "unchanged": len(rows) - len(due),
                "due": len(due), "sent": sent}  # fmt: skip
    finally:
        lock.close()


def failing_turns(ledger_path, family: str, since: str, until: str) -> list[dict]:
    """Turns whose last written fact for `family` is `fail`, with ROOT span time `turn_at`
    in (since, until], the time AX's window counts by, and a fact write acked no later than
    `until` (the monitor's evaluatedAt), so a fact sent after that evaluation is never
    listed. A listed turn is a local correlation, not proof AX counted it. Read-only."""
    start, end = _utc(since), _utc(until)
    if start is None or end is None:
        raise ValueError("window bounds must be timezone-aware ISO times")
    since, until = start.isoformat(timespec="microseconds"), end.isoformat(timespec="microseconds")
    conn = _ro(ledger_path)
    try:
        rows = conn.execute(
            "SELECT f.turn_id, f.trace_id, f.span_id AS root_span_id, f.session_id,"
            " f.eval_name, f.label, f.root_at AS turn_at, f.written_at FROM facts f JOIN traces t"
            " USING (turn_id) WHERE t.status='verified' AND f.family=? AND f.eval_name=?"
            " AND f.label='fail' AND f.root_at > ? AND f.root_at <= ?",
            (family, eval_name(family), since, until),
        )
        out = [dict(r) for r in rows]
    finally:
        conn.close()
    acked = [r for r in out if _utc(r["written_at"]) and _utc(r["written_at"]) <= end]
    return sorted(acked, key=lambda r: (r["turn_at"], r["turn_id"]))


def repair_handoff(conn, incident_id: str, family: str, turns: list[dict]) -> str:
    """The bridge's on-new-incident handoff (`store.monitor_repair_handoff`). `turns` are
    the bridge's validated `failing_turns` rows for the monitor window. The latest live turn
    whose stored grader findings of this family are tool-grounded on an oracle tool has those
    findings linked and ONE investigation job queued under the existing store gate. Returns
    a closed code. Anything unsupported stays with a human, and no context is invented.
    Idempotent: occurrence keys and the per-incident job key make a replay add nothing."""
    if family not in REPAIRABLE:
        return "human_only"
    for t in sorted(turns, key=lambda t: (str(t.get("turn_at")), str(t.get("turn_id"))),
                    reverse=True):  # fmt: skip
        turn = conn.execute("SELECT * FROM turns WHERE turn_id=?", (t.get("turn_id"),)).fetchone()
        if turn is None or turn["traffic_class"] != "live" or turn["trace_id"] != t.get("trace_id"):
            continue
        price = conn.execute(
            worker.PRICE_ROWS_SQL + " AND e.turn_id = ?",
            (worker.FAMILY, worker.CONTRACT_SHA256, turn["turn_id"]),
        ).fetchone()
        if price is None:
            continue
        occs = worker.finding_occurrences(
            turn, json.loads(price["findings"]), family, "pending_not_implemented"
        )
        grounded = [o for o in occs if o["tool"] in ORACLE_TOOLS
                    and all(e.get("source") == "tool_result" for e in o["evidence"])]  # fmt: skip
        if not grounded:
            continue
        with store.tx(conn):
            row = conn.execute(
                "SELECT fingerprint, status FROM incidents WHERE incident_id=?", (incident_id,)
            ).fetchone()
            if row is None or row["status"] != "open":
                return "incident_not_open"
            store.link_occurrences(conn, incident_id, turn, grounded)
            store.set_repair_status(conn, incident_id, "pending_not_implemented")
            queued = store.may_investigate(family, "pending_not_implemented") and store.enqueue(
                conn, "investigate", incident_id, f"{row['fingerprint']}:investigate", incident_id
            )
        return "queued" if queued else "already_queued"
    with store.tx(conn):
        store.set_repair_status(conn, incident_id, "needs_human")
    return "not_eligible"

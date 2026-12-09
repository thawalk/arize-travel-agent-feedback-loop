"""24h quality-rate check with one durable Mailpit alert per breaching family.

Scope:
- Reported families: price_availability, clarification, tool_correctness, helpfulness.
  Security is reported in its own block and never averaged with them.
- Alertable: clarification, tool_correctness and helpfulness only, when the fail rate is
  strictly above the threshold (0.05 is the project default, not a customer-approved SLO).
  Price and security already alert per turn through their own critical lanes, so here they
  are only summarised and never raise an aggregate alert.
- Eligible: turns with traffic_class "live" whose timezone-aware created_at lies in
  (now - window, now]. Every other class (generator_baseline, challenge, golden_replay,
  experiment, ci, synthetic_privacy) is excluded. A live turn with a missing or naive
  timestamp is counted as `untimed` and excluded, never guessed into the window.
- Each (turn, family) contributes its ONE current result (native_quality.select_current),
  never its history, as a customer family fact (worker.family_facts): a grounder route FAIL
  is a clarification (wrong destination) FAIL, tool_args_mismatch a tool FAIL, and price
  counts only price/availability rules. A turn is one root node, not one sample per call.

Counting, per family:
- pass: label PASS with coverage_complete. fail: label FAIL, complete or not
  (`fail_incomplete` says how many lacked full coverage).
- incomplete_pass, unknown (UNKNOWN, NOT_APPLICABLE, current_order_unknown, any other label)
  and missing (an eligible turn with no current row, i.e. pending) are never success.
- scored = pass + fail. fail_rate and pass_rate are None when scored is 0.
  No sample minimum is applied.

Source safety: the backend DB is opened with mode=ro (WAL-aware, never immutable=1), no
checkpoint and no write. Any read, schema or selector failure makes the source
`unavailable`: no metrics, no alert, no recovery. Unavailable is never zero.

Monitor state is its own SQLite DB (schema v2), separate from the backend DB. Its mode
(production or control) and a random state ID (uuid4 hex, no PII) are fixed at creation, so a
CONTROL fixture can never dedupe against or recover a production incident, and two state DBs
never share a Message-ID: <M-{state_id}.r{seq}@feedback-loop.example.test>, stable across
retries, with a new seq per new breach. A v1 DB (the phase-1 I-9000001 proof) is refused
unmodified, never migrated. Per family there is at most one open incident:
- breach and no open incident: open one and queue its alert,
- breach while open: no new incident and no new message, only a pending delivery is retried
  with the same Message-ID until SMTP 250,
- a definite fail rate at or below the threshold recovers it (no email), a later breach opens
  a new incident. Unknown or zero-scored windows neither alert nor recover.
"""

import datetime as dt
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from feedback_loop import notify

QUALITY = ("clarification", "tool_correctness", "helpfulness")
PRICE = "price_availability"
SECURITY = "security"
REPORTED = (PRICE, *QUALITY)
THRESHOLD = 0.05  # project default, not a customer-approved SLO
WINDOW = dt.timedelta(hours=24)
LIVE = "live"
SOURCE_SCHEMA = 3  # backend store.SCHEMA_VERSION this adapter was checked against
MAX_ROWS = 200_000  # ponytail: bounded single read, page by window if live volume grows
STATE_VERSION = 2
# Monitor namespace. notify.MESSAGE_ID must admit it (integration) or send refuses it, and
# the alert stays pending with error_class message_id_rejected.
MESSAGE_ID = re.compile(r"<M-[0-9a-f]{32}\.r[1-9][0-9]*@feedback-loop\.example\.test>")
PASS, FAIL = "PASS", "FAIL"


@dataclass(frozen=True)
class CurrentRow:
    """One current result for (turn, family), already joined with its turn's metadata."""

    turn_id: str
    family: str
    label: str
    coverage_complete: bool


@dataclass(frozen=True)
class Turn:
    turn_id: str
    traffic_class: str
    created_at: str | None


def _utc(value) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return t.astimezone(dt.UTC) if t.tzinfo else None


def rates(turns, rows, now: dt.datetime, *, window=WINDOW, threshold=THRESHOLD) -> dict:
    """Pure window and denominator logic over closed DTOs. `now` must be timezone-aware."""
    start = now - window
    live = [t for t in turns if t.traffic_class == LIVE]
    times = {t.turn_id: _utc(t.created_at) for t in live}
    eligible = {tid for tid, at in times.items() if at is not None and start < at <= now}
    current = {(r.turn_id, r.family): r for r in rows if r.turn_id in eligible}
    families = {}
    for family in (*REPORTED, SECURITY):
        c = dict.fromkeys(("pass", "fail", "fail_incomplete", "incomplete_pass", "unknown",
                           "missing"), 0)  # fmt: skip
        for tid in eligible:
            r = current.get((tid, family))
            if r is None:
                c["missing"] += 1
            elif r.label == FAIL:
                c["fail"] += 1
                c["fail_incomplete"] += not r.coverage_complete
            elif r.label == PASS:
                c["pass" if r.coverage_complete else "incomplete_pass"] += 1
            else:
                c["unknown"] += 1
        scored = c["pass"] + c["fail"]
        fail_rate = c["fail"] / scored if scored else None
        families[family] = {
            "eligible": len(eligible), "scored": scored, **c,
            "coverage_complete": c["fail_incomplete"] + c["incomplete_pass"] + c["unknown"]
            + c["missing"] == 0,
            "fail_rate": fail_rate, "pass_rate": c["pass"] / scored if scored else None,
            "alertable": family in QUALITY,
            "breach": family in QUALITY and fail_rate is not None and fail_rate > threshold,
        }  # fmt: skip
    return {
        "status": "ok", "window_start": start.isoformat(), "window_end": now.isoformat(),
        "threshold": threshold, "threshold_source": "project_default",
        "live_turns": len(live), "eligible_turns": len(eligible),
        "untimed_live_turns": sum(at is None for at in times.values()),
        "families": {f: families[f] for f in REPORTED}, "security": families[SECURITY],
    }  # fmt: skip


def unavailable(reason: str) -> dict:
    return {"status": "unavailable", "reason": reason, "families": None, "security": None}


def report(db_path: Path, now: dt.datetime, *, control: bool) -> dict:
    source = read_source(db_path)
    result = unavailable(source) if isinstance(source, str) else rates(*source, now)
    result["control"] = control
    return result


def read_source(db_path: Path, select_current=None) -> tuple[list[Turn], list[CurrentRow]] | str:
    """Live turns and their current rows from the backend DB, read-only. Returns a reason
    code string instead when the source cannot be read safely."""
    if select_current is None:
        try:
            from feedback_loop.native_quality import select_current
        except ImportError:
            return "selector_unavailable"
    try:
        from feedback_loop import worker
    except ImportError:
        return "selector_unavailable"
    try:
        conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True,
                               timeout=2, isolation_level=None)  # fmt: skip
    except sqlite3.Error:
        return "source_unreadable"
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")  # one snapshot for both reads
        if conn.execute("PRAGMA user_version").fetchone()[0] != SOURCE_SCHEMA:
            return "source_schema_mismatch"
        need = {"turns": {"turn_id", "traffic_class", "created_at"},
                "evaluations": {"turn_id", "family", "label", "coverage_complete",
                                "contract_sha256", "evaluator_version", "extraction"}}  # fmt: skip
        for table, cols in need.items():
            have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            if not cols <= have:
                return "source_schema_mismatch"
        turns = conn.execute(
            "SELECT turn_id, traffic_class, created_at FROM turns WHERE traffic_class = ?"
            " LIMIT ?", (LIVE, MAX_ROWS + 1)).fetchall()  # fmt: skip
        # Same row shape native_quality.current() selects, widened to the price lane.
        evals = conn.execute(
            "SELECT e.turn_id, e.family, e.label, e.coverage_complete, e.contract_sha256,"
            " e.evaluator_version, json_extract(e.extraction, '$.kind') AS kind,"
            " json_extract(e.extraction, '$.native_outcome') AS native_outcome,"
            " json_extract(e.extraction, '$.evidence_at') AS evidence_at"
            " FROM evaluations e JOIN turns t ON t.turn_id = e.turn_id"
            " WHERE t.traffic_class = ? AND (json_extract(e.extraction, '$.kind') ="
            " 'native_quality_bridge' OR e.family IN (?, ?)) LIMIT ?",
            (LIVE, PRICE, SECURITY, MAX_ROWS + 1)).fetchall()  # fmt: skip
        prices = conn.execute(
            worker.PRICE_ROWS_SQL + " AND t.traffic_class = ? LIMIT ?",
            (PRICE, worker.CONTRACT_SHA256, LIVE, MAX_ROWS + 1),
        ).fetchall()
    except sqlite3.Error:
        return "source_unreadable"
    finally:
        conn.close()
    if max(len(turns), len(evals), len(prices)) > MAX_ROWS:
        return "source_too_large"
    picked = select_current([dict(r) for r in evals])
    # Customer family facts: grounder route, tool-args and withheld-answer FAILs count in
    # their rate family, and price counts only price/availability rules.
    picked |= worker.turn_facts(picked, [dict(r) for r in prices])
    return (
        [Turn(r["turn_id"], r["traffic_class"], r["created_at"]) for r in turns],
        [CurrentRow(t, f, c["label"], bool(c["coverage_complete"]))
         for (t, f), c in picked.items()],
    )  # fmt: skip


STATE = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS incidents (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, family TEXT NOT NULL, status TEXT NOT NULL
  CHECK (status IN ('open', 'recovered')), message_id TEXT NOT NULL UNIQUE,
  fail INTEGER NOT NULL, scored INTEGER NOT NULL, eligible INTEGER NOT NULL,
  unknown INTEGER NOT NULL, missing INTEGER NOT NULL, fail_rate REAL NOT NULL,
  threshold REAL NOT NULL, window_start TEXT NOT NULL, window_end TEXT NOT NULL,
  delivery TEXT NOT NULL CHECK (delivery IN ('pending', 'accepted')), smtp_code INTEGER,
  attempts INTEGER NOT NULL DEFAULT 0, last_error_class TEXT,
  opened_at TEXT NOT NULL, accepted_at TEXT, recovered_at TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS one_open ON incidents (family) WHERE status = 'open';
"""


def connect_state(path: Path, *, control: bool) -> sqlite3.Connection:
    """Own monitor state DB (v2). Refuses the other mode and any other version, unmodified."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5)  # `with conn` = one transaction
    conn.row_factory = sqlite3.Row
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, STATE_VERSION):  # refuse before any write
        conn.close()
        raise SystemExit(f"{Path(path).name} has monitor schema v{version}, need v2")
    conn.executescript(STATE)
    conn.execute(f"PRAGMA user_version={STATE_VERSION}")
    mode = "control" if control else "production"
    conn.execute("INSERT OR IGNORE INTO meta VALUES ('mode', ?)", (mode,))
    conn.execute("INSERT OR IGNORE INTO meta VALUES ('state_id', ?)", (uuid.uuid4().hex,))
    conn.commit()
    have = conn.execute("SELECT v FROM meta WHERE k='mode'").fetchone()[0]
    if have != mode:
        conn.close()
        raise SystemExit(f"{Path(path).name} is a {have} monitor DB, refusing {mode} use")
    return conn


def message_id(state_id: str, seq: int) -> str:
    return f"<M-{state_id}.r{seq}@{notify.MESSAGE_ID_DOMAIN}>"


def _email(row, control: bool) -> tuple[str, str]:
    tag = "[CONTROL]" if control else "[QUALITY]"
    rate = f"{row['fail']}/{row['scored']} ({row['fail_rate']:.1%})"
    subject = f"{tag}[feedback-loop] {row['family']} fail rate {rate} > {row['threshold']:.0%}"
    lines = [
        "CONTROL fixture: synthetic data, NOT a production degradation." if control else
        "Live traffic quality rate above the project default threshold.",
        f"Family: {row['family']}",
        f"Window: {row['window_start']} to {row['window_end']} (UTC)",
        f"Failures: {row['fail']} of {row['scored']} scored (PASS+FAIL) turns",
        f"Eligible live turns: {row['eligible']}, unknown: {row['unknown']}, "
        f"missing: {row['missing']}",
        f"Threshold: fail rate > {row['threshold']} (project default, not an approved SLO)",
        "One root turn is one sample. Repeats of one case are correlated, not independent.",
        "No user text is included. Inspect the workbench for turn-level evidence.",
    ]  # fmt: skip
    return subject, "\n".join(lines) + "\n"


def tick(state, report: dict, *, control: bool, now: dt.datetime, send=notify.send) -> dict:
    """Apply one report to monitor state, then deliver pending alerts. Never raises on SMTP."""
    actions = []
    state_id = state.execute("SELECT v FROM meta WHERE k='state_id'").fetchone()[0]
    if report["status"] == "ok":
        for family in QUALITY:
            m = report["families"][family]
            open_ = state.execute("SELECT seq FROM incidents WHERE family=? AND status='open'",
                                  (family,)).fetchone()  # fmt: skip
            if m["breach"] and open_ is None:
                with state:
                    cur = state.execute(
                        "INSERT INTO incidents (family, status, message_id, fail, scored,"
                        " eligible, unknown, missing, fail_rate, threshold, window_start,"
                        " window_end, delivery, opened_at) VALUES (?,'open','',?,?,?,?,?,?,?,"
                        "?,?,'pending',?)",
                        (family, m["fail"], m["scored"], m["eligible"], m["unknown"],
                         m["missing"], m["fail_rate"], report["threshold"],
                         report["window_start"], report["window_end"], now.isoformat()),
                    )  # fmt: skip
                    state.execute("UPDATE incidents SET message_id=? WHERE seq=?",
                                  (message_id(state_id, cur.lastrowid), cur.lastrowid))  # fmt: skip
                actions.append({"family": family, "action": "opened", "seq": cur.lastrowid})
            elif open_ is not None and m["fail_rate"] is not None and not m["breach"]:
                with state:
                    state.execute("UPDATE incidents SET status='recovered', recovered_at=?"
                                  " WHERE seq=?", (now.isoformat(), open_["seq"]))  # fmt: skip
                actions.append({"family": family, "action": "recovered", "seq": open_["seq"]})
    deliveries = []
    pending = state.execute("SELECT * FROM incidents WHERE delivery='pending' ORDER BY seq")
    for row in pending.fetchall():
        subject, body = _email(row, control)
        try:
            if not notify.MESSAGE_ID.fullmatch(row["message_id"]):  # namespace not integrated
                raise notify.TransportError("message_id", "message_id_rejected")
            res = send(subject, body, message_id=row["message_id"])
        except notify.TransportError as exc:
            with state:
                state.execute("UPDATE incidents SET attempts=attempts+1, last_error_class=?"
                              " WHERE seq=?", (exc.error_class, row["seq"]))  # fmt: skip
            deliveries.append({"seq": row["seq"], "message_id": row["message_id"],
                               "status": "failed", "error_class": exc.error_class})  # fmt: skip
            continue
        with state:
            state.execute("UPDATE incidents SET delivery='accepted', smtp_code=?,"
                          " attempts=attempts+1, accepted_at=? WHERE seq=?",
                          (res.smtp_code, now.isoformat(), row["seq"]))  # fmt: skip
        deliveries.append({**asdict(res), "seq": row["seq"]})
    open_rows = state.execute("SELECT seq, family, message_id, delivery FROM incidents"
                              " WHERE status='open' ORDER BY seq").fetchall()  # fmt: skip
    return {"mode": "control" if control else "production", "actions": actions,
            "deliveries": deliveries, "open": [dict(r) for r in open_rows]}  # fmt: skip

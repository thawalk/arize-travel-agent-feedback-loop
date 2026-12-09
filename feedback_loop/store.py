"""Durable state for the critical alert slice (plan D1, D3): one SQLite WAL file.

Identities are distinct: a turn (UUID4 from tracing), its `turn_completed` event
(sha256 of turn, type, producer version), the evaluation (turn, family, evaluator
version), an incident (I-0001, never reused), an occurrence (event, incident), a job
(idempotency key) and an outbox row (incident:rN). Every write path is one
transaction, and every unique key makes a redelivery a no-op.

Only sanitised values are written here: turn payloads come from privacy.process_turn
and finding/outbox text goes through privacy.sanitise_payload first.
"""

import datetime as dt
import hashlib
import json
import sqlite3
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "var" / "feedback_loop.sqlite3"
PRODUCER_VERSION = "serve.v1"
LEASE_S = 300
SCHEMA_VERSION = 3  # v3: evaluations.coverage_complete. v2: occurrences, evaluator hashes
MAX_ATTEMPTS = {"critical_eval": 2, "investigate": 1}  # D1. One paid repair per cause.
# Investigation policy, one place. Human only is an INCIDENT property and is monotonic:
# once any occurrence needs a human (worker code sets that from the trusted security flag
# or a definite local security FAIL, never from record text), the whole incident is
# promoted and no later write may downgrade it. Security is always human only. Its open
# auto-investigate work turns terminal `blocked_human_only` in the same transaction, and
# claim, expired-lease reclaim and the controller's context boundary re-check it.
# Rate families reach repair only through the AX bridge's explicit handoff
# (monitor_repair_handoff), with the grader's own occurrences tool-grounded on an oracle
# tool. Helpfulness, security, uncategorized and native-only failures never do.
AUTO_INVESTIGATE_FAMILIES = frozenset({"price_availability", "clarification", "tool_correctness"})
# An uncategorized grader FAIL (a rule with no customer family) is human only as well.
HUMAN_ONLY_REPAIR = frozenset({"needs_human_security", "needs_human_uncategorized"})
_HUMAN = ",".join(f"'{s}'" for s in sorted(HUMAN_ONLY_REPAIR))  # constant, not caller text


def may_investigate(family: str, repair_status: str) -> bool:
    return family in AUTO_INVESTIGATE_FAMILIES and repair_status not in HUMAN_ONLY_REPAIR


def block_human_only(conn, incident_id=None):
    """Inside a transaction: make queued, retryable or lease-expired investigate jobs of
    human-only incidents terminal. A running job with a live lease is in flight and is
    caught at the controller's context boundary instead."""
    conn.execute(
        "UPDATE jobs SET status='blocked_human_only', finished_at=?, lease_until=NULL"
        " WHERE kind='investigate' AND (status IN ('queued','failed_retryable')"
        " OR (status='running' AND lease_until < ?)) AND incident_id IN (SELECT incident_id"
        f" FROM incidents WHERE repair_status IN ({_HUMAN}) AND incident_id=coalesce(?,"
        " incident_id))",
        (now(), now(), incident_id),
    )


def set_repair_status(conn, incident_id: str, repair_status: str) -> bool:
    """Inside a transaction: the only way to change an incident's repair_status. Never
    downgrades a human-only incident. True when the row changed."""
    return (
        conn.execute(
            "UPDATE incidents SET repair_status=?, updated_at=? WHERE incident_id=?"
            f" AND repair_status NOT IN ({_HUMAN})",
            (repair_status, now(), incident_id),
        ).rowcount
        == 1
    )


SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
  turn_id TEXT PRIMARY KEY, trace_id TEXT, session_id TEXT, traffic_class TEXT NOT NULL,
  scenario_id TEXT, http_status INTEGER, privacy_status TEXT, record TEXT NOT NULL,
  spans TEXT, source_sha TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  event_id TEXT PRIMARY KEY, turn_id TEXT NOT NULL REFERENCES turns, event_type TEXT NOT NULL,
  producer_version TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS evaluations (
  evaluation_id TEXT PRIMARY KEY, turn_id TEXT NOT NULL, event_id TEXT NOT NULL,
  family TEXT NOT NULL, evaluator_version TEXT NOT NULL, label TEXT NOT NULL, score REAL,
  findings TEXT NOT NULL, extraction TEXT NOT NULL, job_id TEXT, created_at TEXT NOT NULL,
  contract_sha256 TEXT NOT NULL, source_record_sha256 TEXT NOT NULL,
  coverage_complete INTEGER NOT NULL CHECK (coverage_complete IN (0, 1)),
  UNIQUE (turn_id, family, evaluator_version));
CREATE TABLE IF NOT EXISTS incident_seq (n INTEGER PRIMARY KEY AUTOINCREMENT);
CREATE TABLE IF NOT EXISTS incidents (
  incident_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, rule TEXT NOT NULL,
  rule_version TEXT NOT NULL, severity TEXT NOT NULL, status TEXT NOT NULL,
  revision INTEGER NOT NULL, occurrence_count INTEGER NOT NULL, repair_status TEXT NOT NULL,
  delivery_status TEXT NOT NULL, pr_url TEXT, opened_at TEXT NOT NULL,
  updated_at TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS incidents_open_fp ON incidents (fingerprint)
  WHERE status = 'open';
CREATE TABLE IF NOT EXISTS occurrences (
  occurrence_key TEXT PRIMARY KEY, event_id TEXT NOT NULL, incident_id TEXT NOT NULL,
  cause_key TEXT NOT NULL, turn_id TEXT NOT NULL, trace_id TEXT, revision INTEGER NOT NULL,
  rule TEXT NOT NULL, tool TEXT NOT NULL, entity TEXT, field TEXT NOT NULL,
  evidence TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
  ref TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
  lease_until TEXT, next_at TEXT NOT NULL, last_error_class TEXT, incident_id TEXT,
  created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);
CREATE TABLE IF NOT EXISTS outbox (
  dedupe_key TEXT PRIMARY KEY, incident_id TEXT NOT NULL, revision INTEGER NOT NULL,
  message_id TEXT NOT NULL, subject TEXT NOT NULL, body TEXT NOT NULL, status TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0, lease_until TEXT, next_at TEXT NOT NULL,
  smtp_code INTEGER, last_error_class TEXT, created_at TEXT NOT NULL, accepted_at TEXT);
CREATE TABLE IF NOT EXISTS repair_attempts (
  job_id TEXT PRIMARY KEY, incident_id TEXT NOT NULL, status TEXT NOT NULL,
  context_sha256 TEXT NOT NULL, base_sha TEXT NOT NULL, agent_source_hash TEXT NOT NULL,
  llm_calls INTEGER NOT NULL DEFAULT 0, tool_calls INTEGER NOT NULL DEFAULT 0,
  last_event TEXT, outcome TEXT, patch_sha256 TEXT, checks TEXT, validation TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS usage (
  usage_id TEXT PRIMARY KEY, component TEXT NOT NULL, ref TEXT NOT NULL, model TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cache_read INTEGER, cache_write INTEGER,
  usd_estimate REAL, created_at TEXT NOT NULL);
"""


def now(offset_s: float = 0) -> str:
    t = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=offset_s)
    return t.isoformat(timespec="milliseconds")


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    tables = conn.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
    if tables and version != SCHEMA_VERSION:  # refuse before any write, even journal_mode
        conn.close()
        raise SystemExit(f"{path.name} has schema v{version}, this code needs v{SCHEMA_VERSION}")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return conn


class tx:
    """BEGIN IMMEDIATE ... COMMIT, or ROLLBACK on any exception."""

    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, kind, *_):
        self.conn.execute("ROLLBACK" if kind else "COMMIT")


def event_id(turn_id: str, event_type: str = "turn_completed") -> str:
    return hashlib.sha256(f"{turn_id}:{event_type}:{PRODUCER_VERSION}".encode()).hexdigest()


def _usage_rows(conn, component, ref, calls):
    for c in calls:
        if c.get("kind", "LLM") != "LLM" or "input_tokens" not in c:
            continue
        conn.execute(
            "INSERT INTO usage VALUES (?,?,?,?,?,?,?,?,NULL,?)",  # USD: no verified price table
            (str(uuid.uuid4()), component, ref, c.get("model"), c["input_tokens"],
             c["output_tokens"], c.get("cache_read"), c.get("cache_write"), now()),
        )  # fmt: skip


def record_turn(conn, record: dict, *, scenario_id, spans, source_sha) -> str:
    """Store one sanitised turn with its event and its critical evaluation job, atomically.
    A redelivered record (same turn_id) changes nothing and enqueues nothing."""
    eid = event_id(record["turn_id"])
    with tx(conn):
        cur = conn.execute(
            "INSERT OR IGNORE INTO turns VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (record["turn_id"], record.get("trace_id"), record.get("session_id"),
             record["traffic_class"], scenario_id, record.get("http_status"),
             record.get("privacy_status"), json.dumps(record, ensure_ascii=False),
             json.dumps(spans, ensure_ascii=False) if spans else None, source_sha, now()),
        )  # fmt: skip
        if cur.rowcount == 0:
            return eid
        conn.execute(
            "INSERT OR IGNORE INTO events VALUES (?,?,?,?,?)",
            (eid, record["turn_id"], "turn_completed", PRODUCER_VERSION, now()),
        )
        enqueue(conn, "critical_eval", eid, f"{eid}:critical_eval")
        _usage_rows(conn, "agent", record["turn_id"], record.get("calls", []))
    return eid


def enqueue(conn, kind: str, ref: str, key: str, incident_id=None) -> bool:
    cur = conn.execute(
        "INSERT OR IGNORE INTO jobs (job_id, idempotency_key, kind, ref, status, next_at,"
        " incident_id, created_at) VALUES (?,?,?,?,'queued',?,?,?)",
        (str(uuid.uuid4()), key, kind, ref, now(), incident_id, now()),
    )
    return cur.rowcount == 1


_DUE = (
    "((status IN ('queued','failed_retryable') AND next_at <= :now)"
    " OR (status='running' AND lease_until < :now))"
)


def claim_job(conn, kind: str, job_id: str | None = None):
    """Claim one due job of this kind with a lease, only while attempts remain. An expired
    lease is reclaimable and its attempt still counts. `job_id` claims only that job, so a
    caller that checked a job first never ends up holding a different one."""
    args = {"now": now(), "lease": now(LEASE_S), "kind": kind, "cap": MAX_ATTEMPTS[kind],
            "job": job_id}  # fmt: skip
    with tx(conn):
        if kind == "investigate":  # same policy for claim and expired-lease reclaim
            block_human_only(conn)
        return conn.execute(
            "UPDATE jobs SET status='running', attempts=attempts+1, lease_until=:lease,"
            " started_at=:now WHERE job_id = (SELECT job_id FROM jobs WHERE kind=:kind"
            f" AND attempts < :cap AND {_DUE} AND job_id=coalesce(:job, job_id) ORDER BY created_at"
            " LIMIT 1) RETURNING *",
            args,
        ).fetchone()


def exhausted_job(conn, kind: str):
    """One due job of this kind whose attempts are used up (for example its worker died
    holding the lease twice), marked `failed` with `attempts_exhausted`. The caller
    records the terminal outcome. No further paid call is made for it."""
    args = {"now": now(), "kind": kind, "cap": MAX_ATTEMPTS[kind]}
    with tx(conn):
        if kind == "investigate":
            block_human_only(conn)
        return conn.execute(
            "UPDATE jobs SET status='failed', finished_at=:now, lease_until=NULL,"
            " last_error_class=coalesce(last_error_class, 'attempts_exhausted')"
            " WHERE job_id = (SELECT job_id FROM jobs WHERE kind=:kind AND attempts >= :cap"
            f" AND {_DUE} ORDER BY created_at LIMIT 1) RETURNING *",
            args,
        ).fetchone()


def retry_job(conn, job_id: str, error_class: str, delay_s: float):
    with tx(conn):
        conn.execute(
            "UPDATE jobs SET status='failed_retryable', last_error_class=?, next_at=?,"
            " lease_until=NULL WHERE job_id=?",
            (error_class, now(delay_s), job_id),
        )


def record_sha256(turn) -> str:
    return hashlib.sha256(turn["record"].encode()).hexdigest()


def monitor_fingerprint(key) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _occurrence_key(eid, occ) -> str:
    parts = (eid, occ["cause_key"], occ["tool"], occ["entity"] or "", occ["field"], occ["rule"])
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def finish_evaluation(
    conn, job, turn, evaluation: dict, critical: list[dict], email, job_status="succeeded"
) -> list:  # job_status None leaves the job as it is
    """Write the evaluation, and for each critical occurrence its incident revision, outbox
    row and (once per cause) investigation job, all in one transaction. `critical` holds
    occurrences {cause_key, rule, rule_version, tool, entity, field, severity,
    repair_status, evidence} in a stable order. `email(incident, rev, occurrence, turn)`
    returns a sanitised (subject, body). Returns [(incident_id, revision)]."""
    opened = []
    with tx(conn):
        cur = conn.execute(
            "INSERT OR IGNORE INTO evaluations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), turn["turn_id"], job["ref"], evaluation["family"],
             evaluation["evaluator_version"], evaluation["label"], evaluation["score"],
             json.dumps(evaluation["findings"], ensure_ascii=False),
             json.dumps(evaluation["extraction"], ensure_ascii=False), job["job_id"], now(),
             evaluation["contract_sha256"], record_sha256(turn),
             int(evaluation["coverage_complete"])),
        )  # fmt: skip
        if cur.rowcount == 1:  # a re-run of the same job never adds a second occurrence
            for occurrence in critical:
                opened += _occurrence(conn, job["ref"], turn, occurrence, email,
                                      evaluation["family"])  # fmt: skip
            usage = evaluation["extraction"].get("usage")
            if usage:
                _usage_rows(conn, "extractor", job["job_id"], [{
                    "model": evaluation["extraction"].get("model"),
                    "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"],
                    "cache_read": usage.get("cache_read_input_tokens"),
                    "cache_write": usage.get("cache_creation_input_tokens")}])  # fmt: skip
        if job_status == "succeeded":
            conn.execute(
                "UPDATE jobs SET status='succeeded', finished_at=?, lease_until=NULL"
                " WHERE job_id=?",
                (now(), job["job_id"]),
            )
    return opened


def _occurrence(conn, eid, turn, occ, email, family) -> list:
    """One retained occurrence per (event, cause, tool, entity, field, rule). The cause owns
    one incident and one investigation job. Every new occurrence raises the revision and
    queues its own email, so nothing is coalesced. A replay of the same key adds nothing."""
    key = _occurrence_key(eid, occ)
    if conn.execute("SELECT 1 FROM occurrences WHERE occurrence_key=?", (key,)).fetchone():
        return []
    fp = hashlib.sha256(occ["cause_key"].encode()).hexdigest()
    row = conn.execute(
        "SELECT * FROM incidents WHERE fingerprint=? AND status='open'", (fp,)
    ).fetchone()
    if row is None:
        n = conn.execute("INSERT INTO incident_seq DEFAULT VALUES").lastrowid
        incident_id, revision = f"I-{n:04d}", 1
        conn.execute(
            "INSERT INTO incidents VALUES (?,?,?,?,?,'open',1,1,?,'pending',NULL,?,?)",
            (incident_id, fp, occ["rule"], occ["rule_version"], occ["severity"],
             occ["repair_status"], now(), now()),
        )  # fmt: skip
    else:
        incident_id, revision = row["incident_id"], row["revision"] + 1
        conn.execute(
            "UPDATE incidents SET revision=?, occurrence_count=occurrence_count+1, updated_at=?"
            " WHERE incident_id=?",
            (revision, now(), incident_id),
        )
        if occ["repair_status"] in HUMAN_ONLY_REPAIR:  # promote the whole incident
            set_repair_status(conn, incident_id, occ["repair_status"])
    status = conn.execute(
        "SELECT repair_status FROM incidents WHERE incident_id=?", (incident_id,)
    ).fetchone()[0]
    block_human_only(conn, incident_id)
    conn.execute(
        "INSERT INTO occurrences VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (key, eid, incident_id, occ["cause_key"], turn["turn_id"], turn["trace_id"], revision,
         occ["rule"], occ["tool"], occ["entity"], occ["field"],
         json.dumps(occ["evidence"], ensure_ascii=False), now()),
    )  # fmt: skip
    # One investigation job per cause, only where the policy allows it.
    if may_investigate(family, status):
        enqueue(conn, "investigate", incident_id, f"{fp}:investigate", incident_id)
    # The email states the incident's policy, not just this occurrence's.
    subject, body = email(incident_id, revision, {**occ, "repair_status": status}, turn)
    conn.execute(
        "INSERT OR IGNORE INTO outbox (dedupe_key, incident_id, revision, message_id, subject,"
        " body, status, next_at, created_at) VALUES (?,?,?,?,?,?,'pending',?,?)",
        (f"{incident_id}:r{revision}", incident_id, revision,
         f"<{incident_id}.r{revision}@feedback-loop.example.test>", subject, body, now(), now()),
    )  # fmt: skip
    return [(incident_id, revision)]


def monitor_alert(conn, *, key, rule, rule_version, severity, subject, body):
    """One incident and ONE outbox row per open monitor episode `key` (for example
    `ax_monitor|<monitor_id>`, the episode being the open incident's lifetime), in one
    transaction. None when that episode is
    already open, so a repeated trigger read sends nothing new. Never queues an
    investigation job: a rate alert has no single cause or turn."""
    from feedback_loop import privacy

    clean = privacy.sanitise_payload({"subject": subject, "body": body})
    fp = monitor_fingerprint(key)
    with tx(conn):
        if conn.execute("SELECT 1 FROM incidents WHERE fingerprint=? AND status='open'",
                        (fp,)).fetchone():  # fmt: skip
            return None
        n = conn.execute("INSERT INTO incident_seq DEFAULT VALUES").lastrowid
        incident_id = f"I-{n:04d}"
        conn.execute(
            "INSERT INTO incidents VALUES (?,?,?,?,?,'open',1,1,'rate_alert_no_repair',"
            "'pending',NULL,?,?)",
            (incident_id, fp, rule, rule_version, severity, now(), now()),
        )
        conn.execute(
            "INSERT INTO outbox (dedupe_key, incident_id, revision, message_id, subject, body,"
            " status, next_at, created_at) VALUES (?,?,1,?,?,?,'pending',?,?)",
            (f"{incident_id}:r1", incident_id, f"<{incident_id}.r1@feedback-loop.example.test>",
             clean["subject"], clean["body"], now(), now()),
        )  # fmt: skip
    return incident_id, 1


def monitor_repair_handoff(conn, incident_id: str, family: str, turns: list[dict]) -> str:
    """The AX bridge's optional new-incident repair handoff (see ax_facts.repair_handoff)."""
    from feedback_loop import ax_facts

    return ax_facts.repair_handoff(conn, incident_id, family, turns)


def link_occurrences(conn, incident_id: str, turn, occurrences: list[dict]) -> int:
    """Inside a transaction: attach a failing turn's own grader occurrences to an existing
    incident (an AX rate episode). No revision, no email. Same occurrence key as
    `_occurrence`, so a replayed handoff adds nothing. Returns rows added."""
    eid = event_id(turn["turn_id"])
    revision = conn.execute("SELECT revision FROM incidents WHERE incident_id=?",
                            (incident_id,)).fetchone()[0]  # fmt: skip
    added = 0
    for occ in occurrences:
        key = _occurrence_key(eid, occ)
        added += conn.execute(
            "INSERT OR IGNORE INTO occurrences VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (key, eid, incident_id, occ["cause_key"], turn["turn_id"], turn["trace_id"],
             revision, occ["rule"], occ["tool"], occ["entity"], occ["field"],
             json.dumps(occ["evidence"], ensure_ascii=False), now()),
        ).rowcount  # fmt: skip
    return added


def monitor_recovered(conn, key) -> bool:
    """Close the open incident of monitor episode `key`, so a later trigger is a new one."""
    fp = monitor_fingerprint(key)
    with tx(conn):
        cur = conn.execute("UPDATE incidents SET status='recovered', updated_at=? WHERE"
                           " fingerprint=? AND status='open'", (now(), fp))  # fmt: skip
    return cur.rowcount == 1


OUTBOX_BACKOFF_S = (10, 30, 60, 300, 900, 3600)  # D1: 6 attempts, then dead


def claim_outbox(conn):
    with tx(conn):
        return conn.execute(
            "UPDATE outbox SET status='sending', attempts=attempts+1, lease_until=?"
            " WHERE dedupe_key = (SELECT dedupe_key FROM outbox WHERE"
            " (status IN ('pending','failed_retryable') AND next_at <= ?)"
            " OR (status='sending' AND lease_until < ?) ORDER BY created_at LIMIT 1) RETURNING *",
            (now(60), now(), now()),
        ).fetchone()


def outbox_accepted(conn, row, smtp_code: int):
    with tx(conn):
        conn.execute(
            "UPDATE outbox SET status='accepted', smtp_code=?, accepted_at=?, lease_until=NULL,"
            " last_error_class=NULL WHERE dedupe_key=?",
            (smtp_code, now(), row["dedupe_key"]),
        )
        conn.execute(
            "UPDATE incidents SET delivery_status='accepted', updated_at=? WHERE incident_id=?",
            (now(), row["incident_id"]),
        )


def outbox_failed(conn, row, error_class: str):
    """Record a failed send only while this claim still holds the row, so a late failure
    never turns a row held for AX mute (or re-claimed after its lease) back into a retry.
    A send already in flight cannot be recalled: an accepted result is always recorded."""
    dead = row["attempts"] >= len(OUTBOX_BACKOFF_S)
    with tx(conn):
        if not conn.execute(
            "UPDATE outbox SET status=?, last_error_class=?, next_at=?, lease_until=NULL"
            " WHERE dedupe_key=? AND status='sending' AND attempts=?",
            ("dead" if dead else "failed_retryable", error_class,
             now(0 if dead else OUTBOX_BACKOFF_S[row["attempts"] - 1]), row["dedupe_key"],
             row["attempts"]),
        ).rowcount:  # fmt: skip
            return
        conn.execute(
            "UPDATE incidents SET delivery_status=?, updated_at=? WHERE incident_id=?",
            ("delivery_failed" if dead else "retrying", now(), row["incident_id"]),
        )

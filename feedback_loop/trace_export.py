"""Export future locally captured sanitized traces without evaluation-label uploads."""

import fcntl
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = "native_trace_cursor.v1"


def eligible(record, replay):
    """Observability validity, not answer quality. Empty error replies are valid traces."""
    try:
        if not isinstance(record, dict) or record.get("schema") != "spans.v1":
            return False
        roots = [span for span in record["spans"] if span["parent_span_id"] is None]
        if len(roots) != 1 or roots[0]["attributes"].get("feedback_loop.privacy.status") != "ok":
            return False
        spans = replay(record)
        return bool(spans) and all(span.context.is_valid for span in spans)
    except (Exception, SystemExit):
        return False


def tick(db, cursor_path, *, send, valid, start_now=False):
    """A bounded trace-only export tick. SUCCESS means accepted, not visible in AX.

    Explicit first-start initialization skips existing history. A failed send leaves that
    turn pending. Accepted IDs are not re-exported. HTTP delivery is at least once if an
    acknowledgement or cursor write is lost. Cursor identity is bound to one source DB.
    Invalid span packs are counted and skipped so later valid traces can proceed.
    Only locally captured rows have a source SHA. Native AX imports have none and are
    never exported again, even if they arrive after cursor initialization.
    """
    db, path = Path(db).resolve(), Path(cursor_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "busy", "accepted": 0, "skipped": 0}

        def save(after):
            state = {"schema": SCHEMA, "source_db": str(db), "after": after}
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(json.dumps(state) + "\n")
            os.replace(temporary, path)

        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            if not path.exists():
                if not start_now:
                    raise ValueError("new trace cursor requires explicit --trace-from-now")
                row = conn.execute(
                    "SELECT created_at,turn_id FROM turns"
                    " ORDER BY created_at DESC,turn_id DESC LIMIT 1"
                ).fetchone()
                after = list(row) if row else None
                save(after)
                return {"status": "bootstrapped", "accepted": 0, "skipped": 0, "after": after}
            state = json.loads(path.read_text())
            if not isinstance(state, dict):
                raise ValueError("trace cursor schema mismatch")
            after = state.get("after")
            if (
                state.get("schema") != SCHEMA
                or state.get("source_db") != str(db)
                or (
                    after is not None
                    and (
                        not isinstance(after, list)
                        or len(after) != 2
                        or not all(isinstance(x, str) for x in after)
                    )
                )
            ):
                raise ValueError("trace cursor identity or schema mismatch")
            where, params = (" WHERE (created_at,turn_id) > (?,?)", after) if after else ("", [])
            rows = conn.execute(
                "SELECT turn_id,trace_id,created_at,traffic_class,privacy_status,source_sha,spans"
                " FROM turns" + where + " ORDER BY created_at,turn_id LIMIT 25",
                params,
            ).fetchall()
            accepted = skipped = invalid = 0
            for row in rows:
                if (
                    row["traffic_class"] != "live"
                    or row["privacy_status"] != "ok"
                    or not row["source_sha"]
                    or not row["spans"]
                ):
                    skipped += 1
                else:
                    try:
                        record = json.loads(row["spans"])
                        can_export = (
                            isinstance(record, dict)
                            and record.get("trace_id") == row["trace_id"]
                            and valid(record)
                        )
                    except Exception:
                        can_export = False
                    if not can_export:
                        invalid += 1
                        skipped += 1
                    else:
                        try:
                            sent = send(record)
                        except (Exception, SystemExit):  # no payload or credentials
                            sent = False
                        if not sent:
                            return {
                                "status": "export_failed",
                                "accepted": accepted,
                                "skipped": skipped,
                                "invalid": invalid,
                            }
                        accepted += 1
                after = [row["created_at"], row["turn_id"]]
                save(after)
            return {
                "status": "accepted",
                "accepted": accepted,
                "skipped": skipped,
                "invalid": invalid,
                "after": after,
            }

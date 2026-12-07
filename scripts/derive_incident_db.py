"""Derive a schema v3 working copy of a frozen schema v2 incident DB, preserving provenance.

    python scripts/derive_incident_db.py --source <frozen v2 db> --out <new db>

The source is read through `mode=ro&immutable=1` and copied with the SQLite backup API, so
it is never opened writable and its bytes are hashed before and after. The copy then gets
one explicit v2 -> v3 step: `evaluations.coverage_complete`, computed only from the stored
label and the full stored findings by records.coverage_complete. A label or finding list
that cannot be read is recorded as incomplete (0), never guessed. No row, ID, time, label,
outbox receipt or usage value is changed, and a `derivation` row records where it came from.
"""

import argparse
import datetime as dt
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from feedback_loop import grounding, records, store  # noqa: E402

OUTCOMES = {grounding.PASS, grounding.FAIL, grounding.UNKNOWN, "INFO", "NOT_APPLICABLE"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stored_coverage(label, findings_json) -> tuple[int, str]:
    """(coverage_complete, reason) from the full stored verdict, or (0, why) if unreadable."""
    try:
        findings = json.loads(findings_json)
    except (TypeError, ValueError):
        return 0, "findings_unreadable"
    if not isinstance(findings, list) or not all(
        isinstance(f, dict) and f.get("outcome") in OUTCOMES for f in findings
    ):
        return 0, "findings_malformed"
    if label not in OUTCOMES:
        return 0, "label_malformed"
    verdict = SimpleNamespace(label=label, findings=findings)
    return int(records.coverage_complete(verdict)), "derived_from_stored_verdict"


def derive(source: Path, out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists, refusing to overwrite a derived copy")
    sidecars = [p for p in (Path(f"{source}-wal"), Path(f"{source}-shm")) if p.exists()]
    if any(p.name.endswith("-wal") and p.stat().st_size for p in sidecars):
        raise SystemExit("source has a non-empty WAL, stop its writers and checkpoint first")
    before = {p.name: sha256(p) for p in [source, *sidecars]}
    src = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    version = src.execute("PRAGMA user_version").fetchone()[0]
    if version != 2:
        raise SystemExit(f"expected a schema v2 source, found v{version}")
    out.parent.mkdir(parents=True, exist_ok=True)
    dst = sqlite3.connect(out, isolation_level=None)
    src.backup(dst)
    src.close()
    snapshot_sha = sha256(out)
    dst.execute("BEGIN IMMEDIATE")
    dst.execute(
        "ALTER TABLE evaluations ADD COLUMN coverage_complete INTEGER NOT NULL DEFAULT 0"
        " CHECK (coverage_complete IN (0, 1))"
    )
    coverage = {}
    for eid, label, findings in dst.execute(
        "SELECT evaluation_id, label, findings FROM evaluations"
    ).fetchall():
        value, reason = stored_coverage(label, findings)
        dst.execute(
            "UPDATE evaluations SET coverage_complete=? WHERE evaluation_id=?", (value, eid)
        )
        coverage[eid] = {"label": label, "coverage_complete": value, "reason": reason}
    provenance = {
        "source_path": str(source.resolve()),
        "source_sha256": before,
        "source_schema": version,
        "snapshot_sha256": snapshot_sha,
        "snapshot_method": "sqlite backup API from mode=ro&immutable=1",
        "migration": "v2->v3: evaluations.coverage_complete from stored label+findings",
        "coverage": coverage,
        "derived_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "note": "derived working copy, no row re-graded, re-sent or re-timed",
    }
    dst.execute("CREATE TABLE derivation (created_at TEXT NOT NULL, provenance TEXT NOT NULL)")
    dst.execute(
        "INSERT INTO derivation VALUES (?, ?)",
        (provenance["derived_at"], json.dumps(provenance, sort_keys=True)),
    )
    dst.execute(f"PRAGMA user_version={store.SCHEMA_VERSION}")
    dst.execute("COMMIT")
    dst.close()
    after = {p.name: sha256(p) for p in [source, *sidecars]}
    if after != before:
        raise SystemExit(f"source changed during derivation: {before} -> {after}")
    provenance["source_sha256_after"] = after
    return provenance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(derive(args.source, args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

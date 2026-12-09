"""Poll native AX judge rate monitors and send one Mailpit alert per breach episode.

AX owns the rolling 24h rates for clarification, tool correctness and helpfulness.
The bridge validates the pinned native judge name, decisive-label filter, live root scope,
threshold and window before trusting a trigger. UNKNOWN and missing judgments do not
count as passes or failures, so these are rates of evaluated turns, not all requests.
Local code checks stay separate and no custom evaluation upload or fact ledger is needed.

An unmuted triggered episode opens one incident and outbox email. Repeated polls do not
resend, a clear closes the episode, and a later breach opens a new incident. AX mute is
respected, including pending retries. Transport errors, noData and invalid monitor sources
are displayed as unavailable or degraded, never invented quality alerts.

Native monitor incidents require human investigation and never start automatic repair.
The local price/availability and security lanes remain separate. CONTROL mode is a labelled,
allowlisted synthetic plumbing check on a separate database, not evidence of agent quality.
"""

import datetime as dt
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from feedback_loop import native_quality, rate_monitor, store

FAMILIES = rate_monitor.QUALITY
POLL_S = 30  # proposed default bridge poll, not an AX SLA
GRAPHQL_URL = "https://app.arize.com/graphql"
CONTROL_MONITORS = frozenset({"TW9uaXRvcjo3MDM5Mjc6R0c5YQ=="})  # CONTROL capability probe
CONTROL_EVAL = "capability_probe_control_v1"  # synthetic CONTROL eval, not a quality fact
STATUS_PATH = store.ROOT / "var" / "ax_monitor_bridge_status.json"
WINDOW_MS = int(rate_monitor.WINDOW.total_seconds() * 1000)
SCOPE = ("Bridge poll of AX monitor status only. AX ingestion lag and AX monitor evaluation"
         " cadence are separate and not included.")  # fmt: skip
QUERY = (
    "query($id:ID!){ node(id:$id){ ... on Monitor { id status isTriggered notificationsEnabled"
    " evaluatedAt latestComputedValue threshold operator dataQualityMetric primaryMetricWindow{"
    " type windowLengthMs dimension{ name } filters{ operator dimension{ name }"
    " dimensionValues{ value } } } } } }"
)
_MONITOR_ID = re.compile(r"[A-Za-z0-9+/]{8,120}={0,2}")
_EVAL = re.compile(r"[A-Za-z0-9_]{1,100}")


@dataclass(frozen=True)
class Watch:
    family: str
    monitor_id: str
    fact_eval: str  # pinned AX native judge eval name, or the allowlisted CONTROL eval

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        if not _MONITOR_ID.fullmatch(self.monitor_id) or not _EVAL.fullmatch(self.fact_eval):
            raise ValueError("monitor_id or fact_eval has an unexpected format")


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.UTC).isoformat(timespec="seconds")


# ---- read model -------------------------------------------------------------------------

SCHEMA = "ax_bridge_status.v1"
NOT_STARTED = {"schema": SCHEMA, "configured": True, "poll_interval_s": None,
               "state": "not_started", "mode": None, "last_success_at": None,
               "last_attempt_at": None, "last_error_class": None, "monitors": [],
               "scope": SCOPE}  # fmt: skip


def status(path: Path = STATUS_PATH) -> dict:
    """The workbench read model (contract section 5). `state` is not_started, checking,
    connected, error or config_error. `last_success_at` moves only after a poll where every
    monitor was read and validated. Staleness against poll_interval_s is the viewer's job."""
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return dict(NOT_STARTED)
    except (OSError, ValueError):
        return {**NOT_STARTED, "state": "error", "last_error_class": "status_unreadable"}
    return (
        data
        if isinstance(data, dict) and data.get("schema") == SCHEMA
        else {**NOT_STARTED, "state": "error", "last_error_class": "status_schema_mismatch"}
    )


def _write_status(path: Path, status: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".ax_bridge_status.")
    with os.fdopen(fd, "w") as f:
        json.dump(status, f, sort_keys=True)
    os.replace(tmp, path)  # atomic: a reader never sees half a file


# ---- validation -------------------------------------------------------------------------


def check_source(m: dict, watch: Watch, *, control: bool) -> str | None:
    """None only for the pinned native judge rate and its decisive-label population."""
    expected = CONTROL_EVAL if control else native_quality.active_spec(watch.family)["eval_name"]
    if watch.fact_eval != expected:
        return "source_mismatch_policy"
    w = m.get("primaryMetricWindow") or {}
    have = {(f.get("operator"), (f.get("dimension") or {}).get("name"),
             tuple(sorted(v.get("value") for v in f.get("dimensionValues") or [])))
            for f in w.get("filters") or []}  # fmt: skip
    want = {("equals", "parent_id", ("NULL",)),
            ("equals", "attributes.feedback_loop.traffic_class",
             ("capability_probe",) if control else ("live",))}  # fmt: skip
    if not control:
        labels = native_quality.active_spec(watch.family)["labels"]
        decisive = tuple(
            sorted(k for k, (outcome, _) in labels.items() if outcome in ("PASS", "FAIL"))
        )
        want.add(("equals", f"eval.{watch.fact_eval}.label", decisive))
    threshold = m.get("threshold")
    checks = {
        "source_eval": (w.get("dimension") or {}).get("name") == f"eval.{watch.fact_eval}.score",
        "metric": m.get("dataQualityMetric") == "avg",
        "threshold": m.get("operator") == "lessThan" and isinstance(threshold, int | float)
        and math.isclose(threshold, 1 - rate_monitor.THRESHOLD),
        "window": w.get("type") == "moving" and w.get("windowLengthMs") == WINDOW_MS,
        "filters": have == want,
    }  # fmt: skip
    bad = [k for k, ok in checks.items() if not ok]
    return f"source_mismatch_{bad[0]}" if bad else None


def guard(conn, db_path: Path, watches, *, control: bool) -> str | None:
    """Mode separation. Control needs its own DB with no live turns and only CONTROL
    monitors. Production refuses CONTROL monitors and any DB holding control incidents."""
    if len({w.monitor_id for w in watches}) != len(watches) or not watches:
        return "watch_config_invalid"
    if control:
        if Path(db_path).resolve() == store.DB_PATH.resolve():
            return "control_needs_separate_db"
        if any(w.monitor_id not in CONTROL_MONITORS for w in watches):
            return "control_monitor_not_allowlisted"
        if conn.execute("SELECT 1 FROM turns WHERE traffic_class='live' LIMIT 1").fetchone():
            return "control_db_has_live_turns"
        if conn.execute("SELECT 1 FROM incidents WHERE rule LIKE 'ax\\_rate\\_%' ESCAPE '\\'"
                        " LIMIT 1").fetchone():  # fmt: skip
            return "control_db_has_production_incidents"
        return None
    if any(w.monitor_id in CONTROL_MONITORS for w in watches):
        return "production_watches_control_monitor"
    if conn.execute("SELECT 1 FROM incidents WHERE rule LIKE 'ax\\_control\\_%' ESCAPE '\\'"
                    " LIMIT 1").fetchone():  # fmt: skip
        return "production_db_has_control_incidents"
    return None


# ---- one poll -----------------------------------------------------------------------------


def _key(watch: Watch, control: bool) -> str:
    """Incident key. The episode is the lifetime of the open incident with this key, so a
    trigger while open is the same episode and recovery ends it."""
    return f"ax_{'control' if control else 'monitor'}|{watch.monitor_id}"


def _open_incident(conn, key: str):
    fp = hashlib.sha256(key.encode()).hexdigest()  # store.monitor_alert fingerprint rule
    return conn.execute("SELECT incident_id FROM incidents WHERE fingerprint=? AND"
                        " status='open'", (fp,)).fetchone()  # fmt: skip


def _turn_at(value) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else None


def _message(watch, m, control, start, end) -> tuple[str, str]:
    """Fixed text plus validated identifiers only, no user or model text."""
    tag = "CONTROL" if control else "QUALITY"
    subject = (f"[{tag}][feedback-loop] AX {watch.family} fail rate above"
               f" {rate_monitor.THRESHOLD:.0%} over 24h")  # fmt: skip
    lines = [
        "CONTROL capability probe: synthetic data, NOT agent quality." if control else
        "Native AX monitor triggered on live root turns (one turn is one sample).",
        f"Family: {watch.family}, native AX judge: {watch.fact_eval}",
        f"AX monitor: {watch.monitor_id}, evaluated at {m['evaluatedAt']}",
        f"AX value: pass rate {m['latestComputedValue']:.4f} < {m['threshold']}"
        f" (fail rate > {rate_monitor.THRESHOLD:.0%}, unknown excluded)",
        f"Window: {start} to {end} (UTC, moving 24h ending at evaluation)",
        "Population: completed native PASS/FAIL judgments on live root turns. UNKNOWN and "
        "missing judgments are excluded. Local checks are not included in this rate.",
        "Review the monitor and its traces in AX to investigate the affected requests.",
        "Repair: human investigation required. This monitor does not start automatic repair.",
        "AX ingestion lag and monitor cadence apply. This is not an immediate alert.",
        "One email per trigger episode. A clear then re-breach opens a new incident.",
    ]  # fmt: skip
    return subject, "\n".join(lines) + "\n"


def _hold(conn, incident_id: str, hold: bool) -> int:
    """Mute applies to retries too: hold or release this incident's unsent email."""
    with store.tx(conn):
        if hold:
            return conn.execute(
                "UPDATE outbox SET status='held_muted', lease_until=NULL WHERE incident_id=?"
                " AND (status IN ('pending','failed_retryable') OR (status='sending' AND"
                " lease_until < ?))", (incident_id, store.now())).rowcount  # fmt: skip
        return conn.execute(
            "UPDATE outbox SET status='pending', next_at=? WHERE incident_id=?"
            " AND status='held_muted'", (store.now(), incident_id)).rowcount  # fmt: skip


def _step(conn, watch, m, *, control) -> dict:
    key = _key(watch, control)
    open_ = _open_incident(conn, key)
    if m.get("status") == "cleared" and m.get("isTriggered") is False:
        if open_ is None:
            return {"action": "none"}
        store.monitor_recovered(conn, key)
        return {"action": "recovered", "incident": open_["incident_id"]}
    if not (m.get("status") == "triggered" and m.get("isTriggered") is True
            and isinstance(m.get("latestComputedValue"), int | float)
            and isinstance(m.get("evaluatedAt"), str)):  # fmt: skip
        return {"action": "none", "degraded": "ax_status_unknown"}
    muted = m.get("notificationsEnabled") is not True and not (
        control and watch.monitor_id in CONTROL_MONITORS
    )
    if muted:
        if open_ is None:
            return {"action": "muted_no_incident"}
        held = _hold(conn, open_["incident_id"], True)
        return {"action": "muted_held", "held": held, "incident": open_["incident_id"]}
    if open_ is not None:
        released = _hold(conn, open_["incident_id"], False)
        return {"action": "released" if released else "open_unchanged",
                "incident": open_["incident_id"]}  # fmt: skip
    end = _turn_at(m["evaluatedAt"])  # timezone-aware, checked in tick
    start, end = _iso(end - rate_monitor.WINDOW), _iso(end)
    subject, body = _message(watch, m, control, start, end)
    opened = store.monitor_alert(
        conn, key=key, rule=f"ax_{'control' if control else 'rate'}_{watch.family}",
        rule_version=watch.fact_eval, severity="CONTROL" if control else "QUALITY",
        subject=subject, body=body)  # fmt: skip
    if not opened:
        return {"action": "open_unchanged", "incident": None}
    return {"action": "opened", "incident": opened[0], "handoff": "human_only"}


def config_error(status_path: Path, reason: str, base: dict) -> dict:
    """Record a configuration refusal. Nothing was read from AX, so no success moves."""
    out = {**NOT_STARTED, **base, "state": "config_error", "last_error_class": reason}
    _write_status(status_path, out)
    return {**out, "degraded": [reason]}


def tick(
    conn,
    watches,
    *,
    fetch,
    control: bool,
    db_path: Path,
    status_path: Path,
    interval_s: float = POLL_S,
    now: dt.datetime | None = None,
) -> dict:
    """One poll of every watched monitor. `fetch(monitor_id)` returns the GraphQL Monitor
    node or None and raises on transport failure. Native-only alerts require human
    investigation. Never raises for one monitor's failure.
    Returns the new status plus `degraded`, the reason codes needing a human."""
    now = now or dt.datetime.now(dt.UTC)
    prev = status(status_path)
    base = {"schema": SCHEMA, "configured": True, "poll_interval_s": interval_s,
            "mode": "control" if control else "production", "last_attempt_at": _iso(now),
            "last_success_at": prev.get("last_success_at"), "scope": SCOPE}  # fmt: skip
    _write_status(status_path, {**prev, **base, "state": "checking"})
    reason = guard(conn, db_path, watches, control=control)
    if reason:
        return config_error(status_path, reason, base)
    monitors = []
    for w in watches:
        row = {"monitor_id": w.monitor_id, "family": w.family, "notifications_enabled": None,
               "status": "unknown", "read": "ok"}  # fmt: skip
        try:
            m = fetch(w.monitor_id)
        except Exception:  # noqa: BLE001  no error text, it may carry request details
            monitors.append({**row, "read": "error", "reason": "ax_unavailable"})
            continue
        if not isinstance(m, dict) or m.get("id") != w.monitor_id:
            monitors.append({**row, "read": "config_error", "reason": "monitor_not_found"})
            continue
        ax = m.get("status")
        row.update(notifications_enabled=m.get("notificationsEnabled")
                   if isinstance(m.get("notificationsEnabled"), bool) else None,
                   status=ax if ax in ("triggered", "cleared", "noData") else "unknown",
                   evaluated_at=m.get("evaluatedAt"))  # fmt: skip
        bad = check_source(m, w, control=control)
        if bad:
            monitors.append({**row, "read": "config_error", "reason": bad})
            continue
        if m.get("evaluatedAt") is not None and _turn_at(m["evaluatedAt"]) is None:
            # Validate before converting: a malformed or naive time never takes the machine's
            # local zone and never stops the other monitors' reads.
            monitors.append({**row, "evaluated_at": None, "read": "error",
                             "reason": "ax_evaluated_at_invalid"})  # fmt: skip
            continue
        monitors.append({**row, **_step(conn, w, m, control=control)})
    degraded = [f"{r['family']}:{r.get('reason') or r.get('degraded')}" for r in monitors
                if r["read"] != "ok" or r.get("degraded")]  # fmt: skip
    reads = {r["read"] for r in monitors}
    state = ("config_error" if "config_error" in reads else "error" if "error" in reads
             else "connected")  # fmt: skip
    first_bad = next((r.get("reason") for r in monitors if r["read"] != "ok"), None)
    out = {
        **base,
        "state": state,
        "monitors": monitors,
        "last_error_class": first_bad,
        "last_success_at": _iso(now) if state == "connected" else base["last_success_at"],
    }
    _write_status(status_path, out)
    return {**out, "degraded": degraded}

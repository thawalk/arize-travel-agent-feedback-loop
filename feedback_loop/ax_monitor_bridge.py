"""Read-only bridge from the three native AX quality-rate monitors to the app incidents.

AX owns the rolling 24h rates (clarification, tool_correctness, helpfulness, the families of
rate_monitor.QUALITY). This module only reads each configured monitor's status with a
GraphQL query and turns a trigger episode into one app incident, through the existing
store incidents, outbox and delivery lane. It computes no rate and holds no threshold of its
own: the expected threshold and window come from rate_monitor.

Per configured monitor, each poll:
- validates the monitor's metric source before trusting its status: avg of
  `eval.<fact_eval>.score`, lessThan 1 - rate_monitor.THRESHOLD, moving 24h window, and
  exactly the filters root span, traffic class and (production) decisive labels pass/fail.
  `fact_eval` is the canonical combined per-turn fact eval name from the source-owned
  policy identity. A monitor still pointed at a raw native judge label, another version or
  extra filters is `config_error`, never trusted, since raw native labels miss failures.
- API failure or a missing monitor is a read `error`/`config_error`. Any AX status other
  than a consistent triggered or cleared (noData included) is degraded. Neither changes an
  incident or sends anything, and no no-data alert is invented.
- triggered with no open incident for this monitor opens one through store.monitor_alert
  (one episode, one email). triggered while open changes nothing. cleared closes it through
  store.monitor_recovered, so a re-breach starts a new incident. Retries of the same email
  reuse its Message-ID in the existing outbox lane.
- AX mute (notificationsEnabled false) is respected: no incident is opened and an open
  incident's unsent email is held (outbox status `held_muted`) until AX is unmuted.
  Only control mode overrides mute, and only for CONTROL_MONITORS on a separate DB.
- Failing turns come from an injected `resolve(family, window_start, window_end)` callback
  that reads the app's own fact ledger (AX filtered export cannot see eval columns). The
  window is AX's 24h ending at the monitor's evaluatedAt, and each row must carry its root
  turn time `turn_at` inside it (not the time the fact was written, so an old turn exported
  late is not counted in a new window). A row outside the window or malformed makes the
  whole mapping untrusted. The result is a local correlation, not AX's exact contributing
  rows: an SDK ack does not prove AX counted a row.
- Repair is not decided here. Only for a NEW incident, never in control mode, and only with
  a trusted non-empty mapping, the bridge calls the injected `handoff(conn, incident_id,
  family, turns)` once. The app's adapter maps the turns to its own occurrences and applies
  the existing repair gate (security and unsupported context stay human only). With no
  handoff configured, which is the default, the incident is for a human.

The bridge keeps one small durable status file, the workbench read model (`status`,
schema ax_bridge_status.v1). `poll_interval_s` is how often the bridge reads AX monitor
status. It does not include AX ingestion lag or AX monitor evaluation cadence.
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

from feedback_loop import rate_monitor, store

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
_ID = {"turn_id": re.compile(r"[0-9a-f-]{36}"), "trace_id": re.compile(r"[0-9a-f]{32}"),
       "root_span_id": re.compile(r"[0-9a-f]{16}")}  # fmt: skip
_OUTCOME = re.compile(r"[a-z][a-z_]{0,39}")  # handoff result is a closed code, never text


@dataclass(frozen=True)
class Watch:
    family: str
    monitor_id: str
    fact_eval: str  # canonical combined fact eval name, never a raw native judge label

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
    """None when the monitor computes exactly the canonical fact rate, else a reason code."""
    w = m.get("primaryMetricWindow") or {}
    have = {(f.get("operator"), (f.get("dimension") or {}).get("name"),
             tuple(sorted(v.get("value") for v in f.get("dimensionValues") or [])))
            for f in w.get("filters") or []}  # fmt: skip
    want = {("equals", "parent_id", ("NULL",)),
            ("equals", "attributes.feedback_loop.traffic_class",
             ("capability_probe",) if control else ("live",))}  # fmt: skip
    if not control:  # production facts score unknown as no score: decisive labels only
        want.add(("equals", f"eval.{watch.fact_eval}.label", ("fail", "pass")))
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


def _failing_turns(resolve, family, start, end) -> tuple[list[dict], str]:
    """Local mapping from the resolver callback, trusted only when every row is well formed
    and its root turn time lies in (start, end]. A failure is recorded, never guessed, and
    never blocks the alert itself (AX owns the rate)."""
    lo, hi = dt.datetime.fromisoformat(start), dt.datetime.fromisoformat(end)
    try:
        turns = list(resolve(family, start, end))
    except Exception:  # noqa: BLE001  callback boundary: record a class, no text
        return [], "resolver_error"
    clean = []
    for t in turns:
        at = _turn_at(t.get("turn_at")) if isinstance(t, dict) else None
        if (
            at is None
            or not lo < at <= hi
            or not all(isinstance(t.get(k), str) and rx.fullmatch(t[k]) for k, rx in _ID.items())
        ):
            return [], "resolver_invalid"
        clean.append({**{k: t[k] for k in _ID}, "turn_at": _iso(at)})
    return clean, "resolved" if clean else "resolved_none"


def _handoff(handoff, conn, incident_id, family, turns, resolution, control) -> str:
    """Once per new incident. Every skip leaves the incident with a human."""
    if control:
        return "skipped_control"
    if handoff is None:
        return "not_configured"
    if resolution != "resolved":
        return "skipped_untrusted_mapping"
    try:
        out = handoff(conn, incident_id, family, [dict(t) for t in turns])
    except Exception:  # noqa: BLE001  callback boundary: record a class, no text
        return "handoff_error"
    return out if isinstance(out, str) and _OUTCOME.fullmatch(out) else "handoff_invalid"


def _message(watch, m, control, turns, resolution, start, end) -> tuple[str, str]:
    """Fixed text plus validated identifiers only, no user or model text."""
    tag = "CONTROL" if control else "QUALITY"
    subject = (f"[{tag}][feedback-loop] AX {watch.family} fail rate above"
               f" {rate_monitor.THRESHOLD:.0%} over 24h")  # fmt: skip
    lines = [
        "CONTROL capability probe: synthetic data, NOT agent quality." if control else
        "Native AX monitor triggered on live root turns (one turn is one sample).",
        f"Family: {watch.family}, fact eval: {watch.fact_eval}",
        f"AX monitor: {watch.monitor_id}, evaluated at {m['evaluatedAt']}",
        f"AX value: pass rate {m['latestComputedValue']:.4f} < {m['threshold']}"
        f" (fail rate > {rate_monitor.THRESHOLD:.0%}, unknown excluded)",
        f"Window: {start} to {end} (UTC, moving 24h ending at evaluation)",
        f"Local correlation from the app fact ledger: {resolution}, {len(turns)} failing"
        " turns by root turn time in this window. Not AX's exact contributing rows.",
        *(f"  turn {t['turn_id']} at {t['turn_at']} trace {t['trace_id']} root span"
          f" {t['root_span_id']}" for t in turns[:20]),
        "Repair: decided after this alert by the app's existing repair gate, human by default.",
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


def _step(conn, watch, m, *, control, resolve, handoff) -> dict:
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
    turns, resolution = _failing_turns(resolve, watch.family, start, end)
    subject, body = _message(watch, m, control, turns, resolution, start, end)
    opened = store.monitor_alert(
        conn, key=key, rule=f"ax_{'control' if control else 'rate'}_{watch.family}",
        rule_version=watch.fact_eval, severity="CONTROL" if control else "QUALITY",
        subject=subject, body=body)  # fmt: skip
    if not opened:
        return {"action": "open_unchanged", "incident": None}
    result = _handoff(handoff, conn, opened[0], watch.family, turns, resolution, control)
    out = {"action": "opened", "incident": opened[0], "resolution": resolution,
           "handoff": result}  # fmt: skip
    return {**out, "degraded": result} if result in ("handoff_error", "handoff_invalid") else out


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
    resolve,
    control: bool,
    db_path: Path,
    status_path: Path,
    handoff=None,
    interval_s: float = POLL_S,
    now: dt.datetime | None = None,
) -> dict:
    """One poll of every watched monitor. `fetch(monitor_id)` returns the GraphQL Monitor
    node or None and raises on transport failure. `handoff` is the optional repair handoff
    (None: human only). Never raises for one monitor's failure.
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
        monitors.append(
            {**row, **_step(conn, w, m, control=control, resolve=resolve, handoff=handoff)}
        )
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

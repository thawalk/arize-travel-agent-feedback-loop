"""Read-only staff workbench (plan D11): `make_router(db_path, source=...)`.

- `GET /ops/` HTML, `/ops/app.js`, `/ops/app.css`: fixed files from `web/`, never a path parameter.
- `GET /ops/state`: versioned snapshot of allowlisted columns from the selected SQLite DB,
  opened with `mode=ro` per request (never `store.connect`, which writes the schema).
- `GET /ops/progress/{turn_id}`: server-sent events from an injected progress adapter, or 501.

A column or table the DB does not have is listed under `unavailable`, never reported as 0.
The summary exposes no payloads. The staff evaluation detail route projects selected saved
content only for privacy-passed requests, never SQL, paths, headers, scope or email bodies.
The DB does not record whether it holds live or CONTROL data, so the caller must say which.
"""

import datetime as dt
import json
import re
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

VERSION = "ops.state.v1"
WEB = Path(__file__).resolve().parent / "web"
PROGRESS_EVENTS = ("received", "llm_call_started", "tool_call_started", "tool_call_finished",
                   "reply_ready", "failed", "unknown")  # fmt: skip
EVENT_FIELDS = ("event", "at", "tool", "reason")  # anything else an adapter sends is dropped
FINDING_FIELDS = ("rule", "outcome", "entity", "source", "detail")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
PR_URL = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+/pull/\d+")
_REPO_URL = re.escape("https://github.com/thawalk/arize-travel-agent-feedback-loop")
REPO_RUN_URL = re.compile(_REPO_URL + r"/actions/runs/[0-9]+")
REPO_PR_URL = re.compile(_REPO_URL + r"/pull/[0-9]+")
# Families in the plan (D9, Stage 6), by evaluator key. Each shows as missing until rows
# with its key exist.
PLANNED_FAMILIES = {"price_availability": "Price and availability",
                    "clarification": "Destination and ambiguity", "tool_correctness": "Tool use",
                    "helpfulness": "Helpfulness", "security": "Security"}  # fmt: skip

# table -> allowlisted columns. Turn payloads, email bodies and fingerprints stay out.
COLUMNS = {
    "turns": ("turn_id", "trace_id", "session_id", "traffic_class", "scenario_id",
              "http_status", "privacy_status", "created_at"),
    "evaluations": ("evaluation_id", "turn_id", "family", "evaluator_version", "label",
                    "score", "job_id",
                    "coverage_complete", "contract_sha256", "created_at"),
    "incidents": ("incident_id", "rule", "rule_version", "severity", "status", "revision",
                  "occurrence_count", "repair_status", "delivery_status", "pr_url", "opened_at",
                  "updated_at"),
    "occurrences": ("incident_id", "revision", "turn_id", "trace_id", "tool", "entity", "field",
                    "created_at"),
    "repair_attempts": ("job_id", "incident_id", "status", "base_sha", "agent_source_hash",
                        "llm_calls", "tool_calls", "outcome", "patch_sha256", "created_at",
                        "updated_at"),
    "jobs": ("job_id", "kind", "ref", "status", "attempts", "last_error_class", "incident_id",
             "created_at", "started_at", "finished_at", "next_at"),
    "outbox": ("dedupe_key", "incident_id", "revision", "message_id", "subject", "status",
               "attempts", "smtp_code", "last_error_class", "created_at", "accepted_at",
               "next_at"),
    "derivation": ("created_at",),
    "usage": ("component", "model", "input_tokens", "output_tokens", "cache_read",
              "cache_write", "usd_estimate"),
}  # fmt: skip
# JSON columns read only through these fixed keys.
JSON_FIELDS = {
    ("turns", "record"): {"provider": "$.provider"},
    ("evaluations", "extraction"): {"extraction_status": "$.status", "extraction_model": "$.model",
                                    "extraction_errors": "$.errors", "kind": "$.kind",
                                    "evidence_at": "$.evidence_at",
                                    "native_outcome": "$.native_outcome"},
    ("derivation", "provenance"): {
        "derived_from_schema": "$.source_schema",
        "snapshot_sha256": "$.snapshot_sha256",
    },
    ("repair_attempts", "last_event"): {"last_event": "$.event", "last_tool": "$.tool"},
    ("repair_attempts", "validation"): {"validation_state": "$.state",
                                        "validation_reasons": "$.reasons",
        "validation_qualifications": "$.qualifications",
        "ci_verdict_sha256": "$.ci.verdict_sha256",
        # Written only by the repair lane: its dispatched run and latest CI receipt.
        "ci_run_id": "$.publication.run_id", "ci_receipt_reasons": "$.ci_receipts[#-1].reasons",
        "ci_receipt_at": "$.ci_receipts[#-1].at"},
    ("repair_attempts", "checks"): {
        "regression_on_base": "$.regression_on_base.status",
        "regression_on_candidate": "$.regression_on_candidate.status",
        "unit_on_candidate": "$.unit_on_candidate.status",
        "boundary_base_disagree": "$.ci_boundary.base.failures",
        "boundary_candidate_disagree": "$.ci_boundary.candidate.failures"},
}  # fmt: skip

ProgressAdapter = Callable[[str], AsyncIterator[dict]]


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2,
                           isolation_level=None)  # fmt: skip
    conn.row_factory = sqlite3.Row
    conn.execute("BEGIN")  # one read snapshot for every table, ended by close()
    return conn


def _read(conn, table: str, unavailable: list, order: str | None = None) -> list[dict] | None:
    have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    if not have:
        unavailable.append(table)
        return None
    cols = [c for c in COLUMNS[table] if c in have]
    unavailable += [f"{table}.{c}" for c in COLUMNS[table] if c not in have]
    select = [f'"{c}"' for c in cols]
    for (t, col), fields in JSON_FIELDS.items():
        if t != table:
            continue
        if col not in have:
            unavailable += [f"{table}.{f}" for f in fields]
            continue
        select += [f"json_extract(\"{col}\", '{path}') AS {f}" for f, path in fields.items()]
    sort = f' ORDER BY "{order}"' if order in have else ""
    rows = [dict(r) for r in conn.execute(f"SELECT {', '.join(select)} FROM {table}{sort}")]
    for r in rows:
        for f in (
            "extraction_errors",
            "validation_reasons",
            "validation_qualifications",
            "ci_receipt_reasons",
            "boundary_base_disagree",
            "boundary_candidate_disagree",
        ):
            if isinstance(r.get(f), str):
                r[f] = json.loads(r[f])
    return rows


def _findings(conn, unavailable) -> dict[tuple, dict] | None:
    """Field-level evidence per evaluation row, keyed by its unique (turn, family, evaluator
    version), so each revision keeps its own findings. Restricted to FINDING_FIELDS."""
    have = {r["name"] for r in conn.execute("PRAGMA table_info(evaluations)")}
    if "findings" not in have:
        unavailable.append("evaluations.findings")
        return None
    out = {}
    for r in conn.execute(
        "SELECT turn_id, family, evaluator_version, created_at, findings FROM evaluations"
    ):
        try:
            items = json.loads(r["findings"])
        except (TypeError, ValueError):
            items = None
        out[(r["turn_id"], r["family"], r["evaluator_version"])] = {
            "created_at": r["created_at"],
            "items": None if not isinstance(items, list) else [  # None: shown as unavailable
                {k: (_scalar_detail if k == "detail" else _text)(
                    f.get(k) if k != "rule" else f.get("rule") or f.get("category"))
                 for k in FINDING_FIELDS}
                for f in items
                if isinstance(f, dict)
            ],
        }  # fmt: skip
    return out


def _evidence(findings, occurrence, incident) -> list | None:
    """The findings for this incident's rule from the revisions in effect when the occurrence
    was written: per family, the latest row of the turn created at or before it. An occurrence
    is written in the same transaction as the row that opened it, so a later revision of the
    same turn and family never replaces the original evidence. A tie at that time is
    unavailable, never a pick by row order."""
    at, latest = occurrence.get("created_at"), {}
    if at is None:  # cannot tell which revision opened it: unavailable, never the newest
        return None
    for (t, family, _), v in findings.items():
        if t == occurrence["turn_id"] and v["created_at"] <= at:
            latest.setdefault(family, []).append(v)
    rows = []
    for revs in latest.values():
        top = [v for v in revs if v["created_at"] == max(r["created_at"] for r in revs)]
        if len(top) > 1:  # revisions at the same time: cannot tell which opened it
            return None
        rows.append(top[0]["items"])
    if any(v is None for v in rows):
        return None
    return [f for v in rows for f in v if f["rule"] == incident.get("rule")]


def _text(value):
    return value[:200] if isinstance(value, str) else None if value is None else "[omitted]"


def _scalar_detail(detail):
    """Keep a short string, a list of strings or a flat dict of scalars, nothing nested."""
    if isinstance(detail, str):
        return detail[:200]
    if isinstance(detail, list) and all(isinstance(x, str) for x in detail):
        return [x[:200] for x in detail[:10]]
    if isinstance(detail, dict) and all(
        isinstance(v, str | int | float | bool | None) for v in detail.values()
    ):
        return {str(k)[:40]: v for k, v in list(detail.items())[:10]}
    return None if detail is None else "[omitted]"


def _usage(rows: list[dict] | None) -> list[dict] | None:
    """Per component. USD stays None unless every row in the component carries an estimate."""
    if rows is None:
        return None
    out = {}
    sums = ("input_tokens", "output_tokens", "cache_read", "cache_write", "usd_estimate")
    for r in rows:
        name = r.get("component")
        c = out.setdefault(name, {"component": name, "calls": 0, "models": [],
                                  **dict.fromkeys(sums, 0)})  # fmt: skip
        c["calls"] += 1
        if r.get("model") not in c["models"]:
            c["models"].append(r.get("model"))
        for k in sums:
            v = r.get(k)
            c[k] = None if v is None or c[k] is None else c[k] + v
    return list(out.values())


def _coverage(turns, evaluations) -> dict | None:
    if turns is None or evaluations is None:
        return None
    families, rows = {}, {}

    from feedback_loop import native_quality

    # Local regrades are ordered by their recorded time. AX revisions use their
    # evidence time and active contract, including local security as a fallback.
    revisions = []
    for row in evaluations:
        if row.get("kind") == native_quality.KIND or row["family"] == "security":
            revisions.append(row)
            continue
        try:
            when = dt.datetime.fromisoformat(row["created_at"])
            if when.tzinfo is None:
                when = when.replace(tzinfo=dt.UTC)
            when = when.astimezone(dt.UTC).isoformat()
        except (KeyError, TypeError, ValueError):
            when = None
        revisions.append({**row, "kind": "local", "evidence_at": when})
    for (turn_id, family), result in native_quality.select_current(revisions).items():
        f = families.setdefault(family, {"family": family, "labels": {}})
        label = result["label"]
        f["labels"][label] = f["labels"].get(label, 0) + 1
        rows.setdefault(family, set()).add(turn_id)
    for name, f in families.items():  # pending, not success: no row for this family yet
        f["turns_without_row"] = sum(t["turn_id"] not in rows[name] for t in turns)
    evaluated = {e["turn_id"] for e in evaluations}
    by_class = {}
    for t in turns:
        c = by_class.setdefault(t.get("traffic_class"), {"turns": 0, "without_evaluation": 0})
        c["turns"] += 1
        c["without_evaluation"] += t["turn_id"] not in evaluated
    return {
        "root_turns_by_traffic_class": by_class,
        "families": list(families.values()),
        "planned_without_evaluator": [n for k, n in PLANNED_FAMILIES.items() if k not in families],
    }


def snapshot(db_path: Path, source: str, repair_run: Path | None = None) -> dict:
    unavailable: list[str] = []
    with closing(_connect(db_path)) as conn:
        turns = _read(conn, "turns", unavailable, "created_at")
        evaluations = _read(conn, "evaluations", unavailable, "created_at")
        findings = _findings(conn, unavailable) if evaluations is not None else None
        from feedback_loop.workbench_explain import security_breakdown

        for evaluation in evaluations or []:
            if evaluation.get("family") != "security":
                continue
            audit = None
            if turns is not None and "record" in {
                r["name"] for r in conn.execute("PRAGMA table_info(turns)")
            }:
                row = conn.execute(
                    "SELECT record FROM turns WHERE turn_id=?", (evaluation["turn_id"],)
                ).fetchone()
                try:
                    record = json.loads(row["record"]) if row else {}
                    audit = record.get("security") if isinstance(record, dict) else None
                except (ValueError, TypeError):
                    pass
            evaluation["security_breakdown"] = security_breakdown(
                audit, evaluation.get("native_outcome")
            )
        incidents = _read(conn, "incidents", unavailable, "opened_at")
        occurrences = _read(conn, "occurrences", unavailable, "created_at")
        jobs = _read(conn, "jobs", unavailable, "created_at")
        outbox = _read(conn, "outbox", unavailable, "created_at")
        usage = _read(conn, "usage", unavailable, "created_at")
        attempts = _read(conn, "repair_attempts", unavailable, "created_at")
        derivation = _read(conn, "derivation", [])  # only derived copies have one
        validations = (
            {
                r["job_id"]: r["validation"]
                for r in conn.execute("SELECT job_id,validation FROM repair_attempts")
            }
            if attempts is not None
            else {}
        )
    from feedback_loop import incident_status
    from feedback_loop.workbench_explain import repair_progress

    current_ci = {}
    for a in attempts or []:
        try:
            conn_validation = json.loads(validations.get(a["job_id"]) or "{}")
        except (TypeError, ValueError):
            conn_validation = {}
        a["repair_progress"] = repair_progress(a, conn_validation, repair_run)
        picked = incident_status.current(conn_validation.get("ci_receipts", []))
        if picked is not None:
            previous = current_ci.get(a["incident_id"])
            if previous is None or picked["observed_at"] > previous["observed_at"]:
                current_ci[a["incident_id"]] = picked

    turn_by_id = {t["turn_id"]: t for t in turns or []}
    for e in evaluations or []:
        e["explanation_url"] = (
            "/ops/evaluations/" + e["evaluation_id"]
            if UUID.fullmatch(e.get("evaluation_id") or "")
            else None
        )
        e["turn"] = turn_by_id.get(e["turn_id"])
        key = (e["turn_id"], e["family"], e.get("evaluator_version"))
        row = None if findings is None else findings.get(key)
        e["findings"] = None if row is None else row["items"]
    for i in incidents or []:
        i["occurrences"] = None if occurrences is None else [
            {**o, "turn": turn_by_id.get(o["turn_id"]),
             "evidence": None if findings is None else _evidence(findings, o, i)}
            for o in occurrences if o["incident_id"] == i["incident_id"]]  # fmt: skip
        i["repair_attempts"] = None if attempts is None else [
            a for a in attempts if a["incident_id"] == i["incident_id"]]  # fmt: skip
        if i.get("pr_url") and not PR_URL.fullmatch(i["pr_url"]):
            i["pr_url"] = None
            unavailable.append(f"incidents.pr_url[{i['incident_id']}]: not a GitHub PR URL")
    # Job results belong to exact recorded jobs, never the incident's latest occurrence.
    eval_by_job = {e["job_id"]: e for e in evaluations or [] if e.get("job_id")}
    attempt_by_job = {a["job_id"]: a for a in attempts or []}
    for job in jobs or []:
        evaluation = eval_by_job.get(job["job_id"])
        attempt = attempt_by_job.get(job["job_id"])
        if evaluation:
            turn = turn_by_id.get(evaluation["turn_id"], {})
            job.update(
                turn_id=evaluation["turn_id"],
                session_id=turn.get("session_id"),
                trace_id=turn.get("trace_id"),
                evaluation_label=evaluation["label"],
            )
            linked = {
                o["incident_id"] for o in occurrences or [] if o["turn_id"] == evaluation["turn_id"]
            }
            if len(linked) == 1:
                job["incident_id"] = linked.pop()
        elif attempt:
            job.update(
                validation_state=attempt.get("validation_state"),
                outcome=attempt.get("outcome"),
                repair_progress=attempt.get("repair_progress"),
            )
        job.setdefault("turn_id", None)
        job.setdefault("session_id", None)
        job.setdefault("trace_id", None)
    from feedback_loop.workbench_explain import run_summary, timeline

    for incident in incidents or []:
        incident["current_ci"] = current_ci.get(incident["incident_id"])
        incident["timeline"] = timeline(incident, evaluations, jobs, outbox, validations)
    ci_recorded = any(a.get("ci_run_id") for a in attempts or []) or any(
        c.get("run_id") for c in current_ci.values()
    )
    return {
        "version": VERSION,
        "source": source,
        "run_summary": run_summary(turns, evaluations, usage, source),
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        # Trusted CI results exist only where the repair lane recorded a dispatched run.
        "unavailable": unavailable + ([] if ci_recorded else ["ci_runs"]),
        "turns": turns,
        "incidents": incidents,
        "jobs": jobs,
        "outbox": outbox,
        "evaluations": evaluations,
        "derivation": derivation[0] if derivation else None,
        "coverage": _coverage(turns, evaluations),
        "usage": _usage(usage),
    }


# `config_error`: a monitor is missing or not pointed at the pinned native judge (not green, and
# distinct from `error`, AX unreachable).
BRIDGE_STATES = ("not_configured", "not_started", "checking", "connected", "error", "config_error")
RATE_MONITORS = ("clarification", "tool_correctness", "helpfulness")
PROPOSED_POLL_S = 30  # proposed default, shown only while no bridge is configured
AX_DELAY = ("AX ingestion and native monitor evaluation add their own delay (7-14 minutes was"
            " measured once, not an SLA), so the poll interval is not the total time to an"
            " alert.")  # fmt: skip
_ERROR_CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_:]{0,60}")


def _utc(value):
    try:
        t = dt.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return t.astimezone(dt.UTC) if t.tzinfo else None


def bridge_view(read: Callable[[], dict] | None, now: dt.datetime) -> dict:
    """The AX bridge panel from the bridge's own `ax_bridge_status.v1` read model. Honest by
    construction: `connected` needs a recorded successful query, an old success is `stale`,
    and alerting is `healthy` (ready to alert) only when every configured rate monitor is
    unmuted and reports triggered or cleared. Missing, muted, noData or unknown is not.
    Anything unreadable is an error. Only closed fields are passed through. A monitor's
    `evaluated_at` is AX's own value, shown as reported, with no cadence assumed."""
    view = {"state": "not_configured", "poll_interval_s": None, "proposed_poll_s": None,
            "last_success_at": None, "last_attempt_at": None, "last_error_class": None,
            "monitors": [], "alerting": "not_alerting", "reasons": [],
            "delay_note": AX_DELAY}  # fmt: skip
    if read is None:
        view |= {"proposed_poll_s": PROPOSED_POLL_S,
                 "reasons": ["No AX bridge is configured for this process."]}  # fmt: skip
        return view
    try:
        raw = read()
    except ImportError:
        return view | {"state": "error", "reasons": ["The AX bridge module is not installed."]}
    except Exception:  # noqa: BLE001  constant text, never the exception class or message
        return view | {"state": "error", "reasons": ["The AX bridge state could not be read."]}
    ok = (isinstance(raw, dict) and raw.get("schema") == "ax_bridge_status.v1"
          and raw.get("state") in BRIDGE_STATES)  # fmt: skip
    if not ok:
        return view | {"state": "error", "reasons": ["The AX bridge state has an unknown shape."]}
    poll = raw.get("poll_interval_s")
    poll = (
        poll if isinstance(poll, int | float) and not isinstance(poll, bool) and poll > 0 else None
    )
    success, attempt = _utc(raw.get("last_success_at")), _utc(raw.get("last_attempt_at"))
    err = raw.get("last_error_class")
    view |= {"state": raw["state"], "poll_interval_s": poll,
             "last_success_at": success and success.isoformat(timespec="seconds"),
             "last_attempt_at": attempt and attempt.isoformat(timespec="seconds"),
             "last_error_class": err if isinstance(err, str) and _ERROR_CLASS.fullmatch(err)
             else None}  # fmt: skip
    reasons = []
    if view["state"] == "connected" and success is None:
        view["state"] = "checking"
        reasons.append("No successful AX query is recorded yet.")
    if (
        view["state"] in ("connected", "checking")
        and success
        and poll
        and (now - success).total_seconds() > 3 * poll
    ):
        view["state"] = "stale"
        reasons.append("The last successful AX query is older than three poll intervals.")
    monitors = []
    for m in raw.get("monitors") if isinstance(raw.get("monitors"), list) else []:
        if isinstance(m, dict) and isinstance(m.get("family"), str):
            monitors.append({
                "family": m["family"] if m["family"] in (*PLANNED_FAMILIES, "session_generic_error")
                else "other",
                "notifications_enabled": m.get("notifications_enabled")
                if isinstance(m.get("notifications_enabled"), bool) else None,
                "status": m.get("status") if m.get("status") in (
                    "triggered", "cleared", "noData") else "unknown",
                "evaluated_at": (t := _utc(m.get("evaluated_at")))
                and t.isoformat(timespec="seconds")})  # fmt: skip
    view["monitors"] = monitors
    for family in RATE_MONITORS:
        mine = [m for m in monitors if m["family"] == family]
        if not mine:
            reasons.append(f"No AX monitor is configured for {family}.")
        if any(m["notifications_enabled"] is not True for m in mine):
            reasons.append(f"A {family} AX monitor is muted: AX will not notify for it.")
        if any(m["status"] not in ("triggered", "cleared") for m in mine):
            reasons.append(f"A {family} AX monitor reports no data or an unknown status, so"
                           " it cannot fire.")  # fmt: skip
    if view["state"] != "connected":
        reasons.append(f"The bridge is {view['state'].replace('_', ' ')}, not connected.")
    view["reasons"] = reasons
    view["alerting"] = "healthy" if not reasons else "not_alerting"
    return view


def load_ci_result(path: Path, db_path: Path) -> dict:
    """Read a presenter-selected CI artifact without exposing protected case details.

    The bundle supplies recorded GitHub identity. The sealed verdict supplies all grades.
    This does not contact GitHub or certify its current PR state.
    """
    from feedback_loop import candidate_grade as cg

    bundle = json.loads(Path(path).read_text())
    if (
        bundle.get("schema") != "workbench_ci_result.v1"
        or not REPO_RUN_URL.fullmatch(bundle.get("run_url", ""))
        or not REPO_PR_URL.fullmatch(bundle.get("pr_url", ""))
        or not re.fullmatch(r"[0-9a-f]{40}", bundle.get("candidate_sha", ""))
        or _utc(bundle.get("recorded_at")) is None
        or not isinstance(bundle.get("human_review_pending"), bool)
        or not re.fullmatch(r"[0-9a-f]{64}", bundle.get("incident_fingerprint", ""))
    ):
        raise ValueError(
            "Invalid recorded CI bundle. Check its schema, GitHub links and timestamp."
        )
    verdict_path = Path(bundle["verdict_path"])
    if not verdict_path.is_absolute():
        verdict_path = Path(path).parent / verdict_path
    saved = json.loads(verdict_path.read_text())
    verdict = cg.unsealed(saved, "verdict_sha256", "candidate_verdict")
    if verdict is None or saved.get("verdict_sha256") != bundle.get("verdict_sha256"):
        raise ValueError(
            "Recorded CI verdict failed its checksum. Select the original CI artifact."
        )
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT fingerprint FROM incidents WHERE incident_id=?", (verdict["incident_id"],)
        ).fetchone()
    if row is None or row[0] != bundle["incident_fingerprint"]:
        raise ValueError("Recorded CI result does not match the incident in this database.")
    target = verdict.get("target_case")
    inventory = verdict.get("inventory", {}).get("cases", {})
    if inventory.get(target, {}).get("split") != "dev":
        raise ValueError("Recorded CI result must name a development target case.")
    view = cg.repair_view(saved)
    pair = view["dev_per_case"].get(target)
    # Fresh grades omit mode. Absent stays None ("not recorded"), never assumed live.
    if pair is None or verdict.get("mode") not in (None, "cached_evidence", "live"):
        raise ValueError("Recorded CI verdict has no supported target result or grading mode.")
    coverage = verdict.get("coverage", {})
    from feedback_loop.grade_display import grade_summary

    grade = grade_summary(verdict)
    no_regressions = all(
        p["candidate"]["passes"] >= p["base"]["passes"] for p in verdict["per_case"].values()
    )
    return {
        "incident_id": verdict["incident_id"],
        "verdict": view["verdict"],
        "grading_result": grade["result"],
        **({"suite": grade["suite"]} if "suite" in grade else {}),
        "mode": verdict.get("mode"),
        "target_case": target,
        "base_passes": pair["base"]["passes"],
        "base_repeats": pair["base"]["repeats"],
        "candidate_passes": pair["candidate"]["passes"],
        "candidate_repeats": pair["candidate"]["repeats"],
        "cases_graded": coverage.get("cases_graded"),
        "coverage_complete": coverage.get("base_complete") is True
        and coverage.get("candidate_complete") is True,
        "no_regressions": no_regressions,
        "unit_status": verdict.get("unit", {}).get("status"),
        "new_model_calls": verdict.get("provenance", {}).get("new_model_calls"),
        "base_sha": verdict["base_sha"],
        "patch_sha256": verdict["patch_sha256"],
        "verdict_sha256": saved["verdict_sha256"],
        **{
            k: bundle[k]
            for k in ("run_url", "pr_url", "candidate_sha", "recorded_at", "human_review_pending")
        },
    }


def make_router(
    db_path: Path,
    *,
    source: Literal["live", "control", "development"],
    progress: ProgressAdapter | None = None,
    progress_label: Literal["integrated", "fixture"] = "integrated",
    bridge: Callable[[], dict] | None = None,
    status_refresh: Callable[[], dict] | None = None,
    repair_run: Path | None = None,
) -> APIRouter:
    """`progress(turn_id)` yields dicts with `event` (one of PROGRESS_EVENTS), `at` and
    optionally `tool`, emitted by real wrapper hooks. A fixture adapter must say so."""
    if source not in ("live", "control", "development"):
        raise ValueError("source must be 'live', 'control' or 'development'")
    db_path = Path(db_path)
    router = APIRouter(prefix="/ops")
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    page_headers = {**headers, "Content-Security-Policy": "default-src 'self'; "
                    "frame-ancestors 'none'", "Referrer-Policy": "no-referrer"}  # fmt: skip

    @router.get("/", include_in_schema=False)
    def page():
        return FileResponse(WEB / "index.html", headers=page_headers)

    @router.get("/app.js", include_in_schema=False)
    def script():
        return FileResponse(WEB / "app.js", media_type="text/javascript", headers=headers)

    @router.get("/app.css", include_in_schema=False)
    def style():
        return FileResponse(WEB / "app.css", media_type="text/css", headers=headers)

    @router.get("/favicon.svg", include_in_schema=False)
    def icon():
        return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml", headers=headers)

    @router.get("/state")
    def state():
        refresh_error = None
        if status_refresh is not None:
            try:
                status_refresh()
            except Exception:  # explicit opt-in refresh, no exception text or credentials
                refresh_error = (
                    "Incident status could not be refreshed. Saved observations may be stale."
                )
        try:
            body = snapshot(db_path, source, repair_run)
        except sqlite3.Error as exc:  # missing or unreadable DB: say so, never an empty state
            return JSONResponse(
                {"version": VERSION, "source": source, "error": f"database unreadable "
                 f"({type(exc).__name__}). Check that the selected file exists and is a store DB."},
                status_code=503, headers=headers)  # fmt: skip
        body["progress"] = {"available": progress is not None,
                            "label": progress_label if progress else None}  # fmt: skip
        body["ax_bridge"] = bridge_view(bridge, dt.datetime.now(dt.UTC))
        body["status_refresh_error"] = refresh_error
        if refresh_error:
            for incident in body.get("incidents") or []:
                if incident.get("current_ci"):
                    incident["current_ci"] = {
                        **incident["current_ci"],
                        "ci_status": "read_failed",
                        "reasons": ["github_refresh_failed"],
                    }
        return JSONResponse(body, headers=headers)

    @router.get("/evaluations/{evaluation_id}")
    def evaluation_detail(evaluation_id: str):
        from feedback_loop.workbench_explain import explanation

        if not UUID.fullmatch(evaluation_id):
            raise HTTPException(422, "evaluation_id must be a lowercase UUID.")
        try:
            with closing(_connect(db_path)) as conn:
                detail = explanation(conn, evaluation_id)
        except sqlite3.Error:
            raise HTTPException(503, "Saved evaluation evidence is unavailable.") from None
        if detail is None:
            raise HTTPException(404, "Evaluation not found in the selected database.")
        return JSONResponse(detail, headers=headers)

    @router.get("/progress/{turn_id}")
    async def events(turn_id: str):
        if progress is None:
            raise HTTPException(501, "Progress events are not integrated: the core service has "
                                "not supplied a progress adapter.")  # fmt: skip
        return progress_stream(progress, turn_id, progress_label)

    return router


def progress_stream(progress: ProgressAdapter, turn_id: str, label: str) -> StreamingResponse:
    if not UUID.fullmatch(turn_id):
        raise HTTPException(422, "turn_id must be a lowercase UUID.")

    async def stream():
        yield f"event: source\ndata: {json.dumps({'label': label})}\n\n"
        async for e in progress(turn_id):
            if e.get("event") not in PROGRESS_EVENTS:
                continue  # an unknown name is dropped, not rendered as a step
            data = {k: e[k] for k in EVENT_FIELDS if k in e}
            yield f"event: {e['event']}\ndata: {json.dumps(data)}\n\n"
        yield "event: end\ndata: {}\n\n"

    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)

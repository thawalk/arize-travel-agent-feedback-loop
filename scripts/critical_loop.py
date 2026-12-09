"""Critical alert slice entrypoints: /chat -> durable turn -> evaluation -> incident -> email.

  serve       --provider anthropic [--port 8765]   the unchanged /chat app, plus a durable
              [--workbench development]             sanitised turn, event and eval job
                                                    committed before the reply is released,
                                                    /chat/async with in-memory progress
                                                    events, and /ops/ when a label is given
  worker      --deliver-only [--seconds N]         SMTP delivery only, no paid evaluator
  worker      --extractor opus|stub [--seconds N]  evaluation lane and SMTP lane
              [--repair-lane [--repair-publish]]   plus, only with consent, the host repair
              [--repair-out DIR]                    lane (scripts/repair_coordinator.py)
  probe-opus                                        ONE bounded Opus extractor control call
  export      --turn-id T                           persisted spans -> AX HTTP -> by-ID readback
  status                                            IDs, labels and states, no content
  quality-import --capture DIR --native FILE --run FAMILY=RUN_ID
                                                    once-mode native quality bridge: saved
                                                    AX exports + code checks -> evaluations
  quality-worker --turn-id T --run FAMILY=RUN_ID   the same bridge for stored turns, read once
                                                    from AX (both native formats)
  quality-worker --config FILE --once               discover due turns and completed task
                                                    runs, read and persist one bounded tick
                 [--cursor F] [--rate-state S [--control]]   fair cursor, then one 24h
                                                    rate check (rate_monitor, own state DB)
                 [--alert-mode ax]   AX native judges own the 3 rates, local checks
                                                    report separately, no label uploads

Opt-in scenario context: a loopback `X-Scenario-Id: G16` header names the case whose frozen
request and fixture truth grade the turn. The /chat request and reply bodies are unchanged.
Live steps read only the two named project Keychain items, into memory.
"""

import feedback_loop  # noqa: F401, I001  must run before any agent import (env scrub)

import argparse
import json
import sys
import threading
import time
from types import SimpleNamespace

import anthropic
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

import agent_trace_repro as repro
import v1_baseline as base
from feedback_loop import grounding, native_quality, store, worker

LOOPBACK = {"127.0.0.1", "::1"}
CONTROL_REPLY = "Hotel Lumière is available at $385 per night."  # synthetic CONTROL text


class TraceBuffer(SpanExporter):
    """Finished spans by trace ID, popped once by the sink that persists them."""

    def __init__(self):
        self.spans, self.lock = {}, threading.Lock()

    def export(self, spans):
        with self.lock:
            for s in spans:
                self.spans.setdefault(s.context.trace_id, []).append(s)
        return SpanExportResult.SUCCESS

    def pop(self, trace_id: str) -> list:
        with self.lock:
            return self.spans.pop(int(trace_id, 16), [])

    def shutdown(self):
        pass


def build_app(conn, *, provider_label: str, source_sha: str, canaries=()):
    import agent.loop  # noqa: F401  the caller has already set agent.loop.client
    from feedback_loop import tracing

    buffer = TraceBuffer()
    provider = TracerProvider(
        resource=Resource.create(
            {"openinference.project.name": repro.PROJECT, "arize.project.type": "application"}
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(buffer))
    lock = threading.Lock()

    def sink(record, scope):
        headers = dict(scope.get("headers") or [])
        client = (scope.get("client") or ("",))[0]
        scenario = headers.get(b"x-scenario-id", b"").decode("latin-1")
        scenario_id = scenario if client in LOOPBACK and scenario in worker.CASES else None
        spans = buffer.pop(record["trace_id"]) if record.get("trace_id") else []
        try:
            spans_record = base.trace_record(spans) if spans else None
        except SystemExit:
            raise RuntimeError("span_record") from None
        with lock:
            store.record_turn(
                conn, record, scenario_id=scenario_id, spans=spans_record, source_sha=source_sha
            )

    return tracing.instrument(provider, provider_label=provider_label, sink=sink, canaries=canaries)


def agent_source_sha256() -> str:
    """Hash of the agent source this process serves, the cause key's source version."""
    return base._sha(base._canon(base._files("agent/*.py")))


def _client(timeout: float) -> anthropic.Anthropic:
    base._ca_env()
    return anthropic.Anthropic(
        api_key=repro.keychain("feedback-loop-anthropic"),
        base_url=base.ANTHROPIC_URL,
        max_retries=0,
        timeout=timeout,
    )


def bridge_status(path):
    """The workbench's read of the AX bridge state, or None when no bridge is configured.
    The bridge module owns the read model. A missing module is an error, never green."""
    if path is None:
        return None

    def read():
        from feedback_loop import ax_monitor_bridge

        return ax_monitor_bridge.status(path)

    return read


def with_progress(traced, db, workbench_source=None, ax_bridge_state=None):
    """`/chat/async` and `/turns/*` in front of the traced app, plus `/ops/` with real
    progress events when a workbench source label is given. One process only."""
    from feedback_loop import progress, workbench

    hub = progress.ProgressHub()
    bridge = bridge_status(ax_bridge_state)
    ops = workbench_source and workbench.make_router(
        db, source=workbench_source, progress=hub.events, bridge=bridge
    )
    return progress.make_app(traced, hub, ops or None)


def serve(args) -> int:
    import uvicorn

    import agent.config
    import agent.loop

    if agent.config.MODEL != "claude-haiku-4-5":
        raise SystemExit("serve keeps the starter default model with ANTHROPIC_MODEL unset")
    agent.loop.client = _client(base.AGENT_CALL_TIMEOUT_S)
    app = build_app(store.connect(args.db), provider_label=args.provider,
                    source_sha=agent_source_sha256())  # fmt: skip
    app = with_progress(app, args.db, args.workbench, args.ax_bridge_state)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def run_worker(args) -> int:
    if args.repair_publish and not args.repair_lane:
        raise SystemExit("--repair-publish needs --repair-lane")
    if args.deliver_only and args.repair_lane:
        raise SystemExit("--deliver-only cannot start a repair lane")
    if not args.deliver_only and not args.extractor:
        raise SystemExit("worker needs --extractor unless --deliver-only is selected")
    contract = worker.CONTRACT_SHA256
    store.connect(args.db).close()  # schema and WAL once, before lanes race on a fresh DB
    stop = threading.Event()
    lanes = []
    if not args.deliver_only:
        extract = base.stub_extract if args.extractor == "stub" else base._extractor("opus")
        email = worker.email_builder(contract, repro.PROJECT_ID)
        lanes.append(
            worker.run_lane(
                lambda: store.connect(args.db),
                lambda c: worker.eval_step(c, extract, base.observation_from_record, email),
                stop,
            )
        )
    lanes.append(worker.run_lane(lambda: store.connect(args.db), worker.deliver_step, stop))
    repair = None
    if args.repair_lane:  # imported only with consent: this lane can spend and publish
        import repair_coordinator

        repair = repair_coordinator.Lane(args.db, args.repair_out, publish=args.repair_publish)
        lanes.append(worker.run_lane(lambda: store.connect(args.db), repair.step, stop,
                                     idle_s=repair_coordinator.LANE_IDLE_S))  # fmt: skip
    mode = "off" if repair is None else "publish" if args.repair_publish else "grade_only"
    print(f"worker up: extractor={args.extractor if not args.deliver_only else 'off'} "
          f"contract={contract[:12]} repair_lane={mode}",
          flush=True)  # fmt: skip
    try:
        time.sleep(args.seconds) if args.seconds else stop.wait()
    finally:
        stop.set()
        for lane in lanes:
            lane.join(timeout=5)
        if repair is not None and not lanes[-1].is_alive():  # never while a step still runs
            repair.close()
    return 0


def probe_opus(args) -> int:
    """One extractor call on a synthetic CONTROL reply, graded as G16. No retry, no fallback."""
    case = worker.CASES["G16"]
    started = time.monotonic()
    extraction = base._extractor("opus")(CONTROL_REPLY, case["turns"][:1])
    verdict = grounding.grade_safely(case, 0, {"reply": CONTROL_REPLY, "tool_calls": []},
                                     extraction)  # fmt: skip
    out = {
        "kind": "CONTROL, synthetic reply, not agent behaviour or judge calibration",
        "at": store.now(),
        "requested": grounding.EXTRACTOR,
        "wall_s": round(time.monotonic() - started, 2),
        "status": extraction.status,
        "resolved_model": extraction.model,
        "usage": extraction.usage,
        "errors": extraction.errors,
        "label": verdict.label,
        "findings": verdict.findings,
    }
    conn = store.connect(args.db)
    if extraction.usage:
        with store.tx(conn):
            store._usage_rows(conn, "extractor_control", "probe-opus", [{
                "model": extraction.model, "input_tokens": extraction.usage["input_tokens"],
                "output_tokens": extraction.usage["output_tokens"],
                "cache_read": extraction.usage["cache_read_input_tokens"],
                "cache_write": extraction.usage["cache_creation_input_tokens"]}])  # fmt: skip
    print(json.dumps(out, ensure_ascii=False))
    return 0 if extraction.status == "ok" else 3


def regrade(args) -> int:
    """RETROSPECTIVE regrade of one already captured turn under the current evaluator
    version. Reads the source DB read-only and writes a new artifact: no agent call, no
    DB write, no incident or email, and the old evaluation rows stay as they are."""
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; a regrade artifact is written once")
    import sqlite3

    src = sqlite3.connect(f"file:{args.source_db}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    turn = src.execute("SELECT * FROM turns WHERE turn_id=?", (args.turn_id,)).fetchone()
    if turn is None:
        raise SystemExit("turn not found in the source DB")
    old = [dict(r) for r in src.execute(
        "SELECT evaluation_id, evaluator_version, label, job_id, created_at FROM evaluations"
        " WHERE turn_id=?", (args.turn_id,))]  # fmt: skip
    extract = base.stub_extract if args.extractor == "stub" else base._extractor("opus")
    started = time.monotonic()
    verdict, extraction = worker.evaluate(turn, extract, base.observation_from_record)
    evaluation = worker.evaluation_record(verdict, extraction, worker._reply(turn))
    out = {
        "kind": "RETROSPECTIVE regrade of a captured live reply, not a fresh turn",
        "at": store.now(),
        "source": {"db": str(args.source_db), "turn_id": turn["turn_id"],
                   "trace_id": turn["trace_id"], "scenario_id": turn["scenario_id"],
                   "record_sha256": store.record_sha256(turn), "old_evaluations": old},
        "extractor": {**grounding.EXTRACTOR, "kind": args.extractor},
        "wall_s": round(time.monotonic() - started, 2),
        "evaluation": evaluation,
        "would_alert": [{k: o[k] for k in ("cause_key", "tool", "entity", "field", "rule")}
                        for o in worker.critical_occurrences(turn, verdict)],
    }  # fmt: skip
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    meta = {k: evaluation["extraction"].get(k) for k in ("status", "model", "usage", "errors")}
    summary = {k: out[k] for k in ("kind", "wall_s", "would_alert")}
    summary |= {k: evaluation[k] for k in ("evaluator_version", "label")}
    print(json.dumps({**summary, "extraction": meta}))
    return 0


def send_trace(record) -> bool:
    """Export the existing sanitized spans.v1 pack, with no evaluation SDK or labels."""
    from arize.otel import Endpoint, HTTPSpanExporter

    base._ca_env()
    remote = HTTPSpanExporter(space_id=repro.SPACE_ID,
                              api_key=repro.keychain("feedback-loop-arize"),
                              endpoint=Endpoint.ARIZE)  # fmt: skip
    try:
        return remote.export(base.replay_spans(record)).name == "SUCCESS"
    finally:
        remote.shutdown()


def export(args) -> int:
    """Send one turn's persisted spans to AX over HTTP and read them back by trace ID."""
    row = (
        store.connect(args.db)
        .execute(
            "SELECT trace_id, privacy_status, spans FROM turns WHERE turn_id=?", (args.turn_id,)
        )
        .fetchone()
    )
    if row is None or row["privacy_status"] != "ok" or not row["spans"]:
        print("turn missing, not privacy-ok, or without persisted spans", file=sys.stderr)
        return 3
    record = json.loads(row["spans"])
    accepted = send_trace(record)
    back = base.readback_traces([record]) if accepted else {}
    print(json.dumps({"trace_id": record["trace_id"],
                      "export": "SUCCESS" if accepted else "FAILURE",
                      "unusable": base._unusable(record), "readback": back}))  # fmt: skip
    ok = accepted and back.get(record["trace_id"], {}).get("verified")
    return 0 if ok else 3


def status(args) -> int:
    conn = store.connect(args.db)
    queries = {
        "turns": "SELECT turn_id, trace_id, session_id, traffic_class, scenario_id,"
        " http_status, privacy_status, created_at FROM turns ORDER BY created_at",
        "evaluations": "SELECT turn_id, family, evaluator_version, label, score, job_id,"
        " contract_sha256, source_record_sha256, coverage_complete, created_at FROM evaluations"
        " ORDER BY created_at",
        "incidents": "SELECT incident_id, rule, severity, status, revision, occurrence_count,"
        " repair_status, delivery_status, pr_url, opened_at, updated_at FROM incidents",
        "occurrences": "SELECT occurrence_key, event_id, incident_id, cause_key, turn_id,"
        " trace_id, revision, rule, tool, entity, field, created_at FROM occurrences"
        " ORDER BY created_at",
        "jobs": "SELECT job_id, kind, ref, status, attempts, last_error_class, incident_id,"
        " created_at, started_at, finished_at FROM jobs ORDER BY created_at",
        "outbox": "SELECT dedupe_key, message_id, status, attempts, smtp_code,"
        " last_error_class, created_at, accepted_at FROM outbox ORDER BY created_at",
        "usage": "SELECT component, ref, model, input_tokens, output_tokens, cache_read,"
        " cache_write, usd_estimate, created_at FROM usage ORDER BY created_at",
    }
    out = {k: [dict(r) for r in conn.execute(q)] for k, q in queries.items()}
    if any(e["family"] in native_quality.SPECS for e in out["evaluations"]):
        out["quality_current"] = native_quality.current(conn)  # one per turn and family
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


def quality_import(args) -> int:
    """Once-mode bridge from saved native exports. No model call, no job, no repair."""
    runs = dict(r.split("=", 1) for r in args.run)
    unknown = set(runs) - set(native_quality.SPECS)
    if unknown:
        raise SystemExit(f"unknown families: {sorted(unknown)}")
    out = native_quality.run_once(store.connect(args.db), args.capture, args.native, runs)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


def rate_check(db, state_path, control: bool, alert_mode: str = "legacy") -> dict:
    """One rate_monitor tick after the quality tick (its own state DB, schema v2). An
    unavailable source is reported, never zero. Sends only pending alerts of that state."""
    from datetime import UTC, datetime

    from feedback_loop import rate_monitor

    now = datetime.now(UTC)
    source = rate_monitor.read_source(db)
    report = (rate_monitor.unavailable(source) if isinstance(source, str)
              else rate_monitor.rates(*source, now))  # fmt: skip
    report["control"] = control
    if alert_mode == "ax":  # one owner per family: AX monitors and the bridge alert
        return {"report": report, "monitor": {"owner": "ax", "actions": [], "deliveries": []}}
    state = rate_monitor.connect_state(state_path, control=control)
    try:
        monitor = rate_monitor.tick(state, report, control=control, now=now)
    finally:
        state.close()
    return {"report": report, "monitor": monitor}


def quality_worker(args) -> int:
    """Bounded native readback ticks with optional trace-only export and a repeating loop.
    No direct model or label-upload calls. Missing AX results remain pending."""
    if getattr(args, "loop", False):
        if not args.config or args.interval < 5 or args.once:
            raise SystemExit("--loop needs --config, interval >=5 and no --once")
        once = SimpleNamespace(**(vars(args) | {"loop": False}))
        try:
            while True:
                quality_worker(once)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0
    if args.alert_mode == "ax" and not args.config:
        raise SystemExit("--alert-mode ax needs --config")
    if args.config:  # discovery: one bounded tick, no turn or run IDs from the operator
        try:
            config = native_quality.load_config(args.config.read_text())
        except (OSError, ValueError) as exc:
            raise SystemExit(f"config rejected: {exc}") from None
        traces = None
        if getattr(args, "trace_cursor", None):
            from feedback_loop import trace_export

            try:
                traces = trace_export.tick(
                    args.db,
                    args.trace_cursor,
                    send=send_trace,
                    start_now=args.trace_from_now,
                    valid=lambda r: trace_export.eligible(r, base.replay_spans),
                )
            except (OSError, ValueError):
                traces = {"status": "cursor_error"}
            # Trace delivery health is separate from native-result retrieval. A failed
            # export must not prevent already-completed AX judgments from being read.
        cursor = None
        if args.cursor and args.cursor.exists():  # closed technical state: [created_at, id]
            state = json.loads(args.cursor.read_text())
            if state.get("schema") != "quality_tick_cursor.v1":
                raise SystemExit("cursor rejected")
            cursor = state.get("after")
        out = native_quality.tick(store.connect(args.db), config, cursor=cursor)
        if traces is not None:
            out["trace_export"] = traces
        if args.cursor:
            args.cursor.write_text(json.dumps({"schema": "quality_tick_cursor.v1",
                                               "after": out["cursor"]}))  # fmt: skip
        if args.rate_state:  # then one 24h rate check on the same DB, read-only source
            out["rate_check"] = rate_check(args.db, args.rate_state, args.control,
                                           args.alert_mode)  # fmt: skip
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return 0
    if not args.turn_id:
        raise SystemExit("--config or --turn-id is required")
    runs = dict(r.split("=", 1) for r in args.run)
    unknown = set(runs) - set(native_quality.SPECS)
    if unknown:
        raise SystemExit(f"unknown families: {sorted(unknown)}")
    out = native_quality.run_live(store.connect(args.db), args.turn_id, runs)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    names = ("serve", "worker", "probe-opus", "regrade", "export", "status", "quality-import",
             "quality-worker")  # fmt: skip
    for name in names:
        p = sub.add_parser(name)
        p.add_argument("--db", type=base.Path, default=store.DB_PATH)
    sub.choices["serve"].add_argument("--provider", choices=["anthropic"], required=True)
    sub.choices["serve"].add_argument("--port", type=int, default=8765)
    sub.choices["serve"].add_argument("--workbench", choices=["live", "control", "development"])
    sub.choices["serve"].add_argument(
        "--ax-bridge-state", type=base.Path, help="AX monitor bridge state, shown in the workbench"
    )
    sub.choices["worker"].add_argument("--extractor", choices=["opus", "stub"])
    sub.choices["worker"].add_argument(
        "--deliver-only", action="store_true", help="SMTP delivery only, no evaluation or repair"
    )
    sub.choices["worker"].add_argument("--seconds", type=float, default=0)
    sub.choices["worker"].add_argument(
        "--repair-lane",
        action="store_true",
        help="consent: per due investigate job, one paid repair attempt and one paid host grade",
    )
    sub.choices["worker"].add_argument(
        "--repair-publish",
        action="store_true",
        help="consent: push an ACCEPTed candidate and dispatch trusted CI once, then observe it",
    )
    sub.choices["worker"].add_argument("--repair-out", type=base.Path,
                                       default=store.ROOT / "var" / "repair-runs")  # fmt: skip
    sub.choices["export"].add_argument("--turn-id", required=True)
    sub.choices["regrade"].add_argument("--source-db", type=base.Path, required=True)
    sub.choices["regrade"].add_argument("--turn-id", required=True)
    sub.choices["regrade"].add_argument("--out", type=base.Path, required=True)
    sub.choices["regrade"].add_argument("--extractor", choices=["opus", "stub"], required=True)
    q = sub.choices["quality-import"]
    q.add_argument("--capture", type=base.Path, action="append", required=True)
    q.add_argument("--native", type=base.Path, action="append", required=True)
    q.add_argument("--run", action="append", default=[], help="FAMILY=native task run ID")
    w = sub.choices["quality-worker"]
    w.add_argument("--turn-id", action="append", default=[])
    w.add_argument("--config", type=base.Path, help="native_live_tasks.v1 JSON: one tick")
    w.add_argument("--once", action="store_true", help="one bounded tick")
    w.add_argument(
        "--loop", action="store_true", help="repeat bounded trace-export/native-read ticks"
    )
    w.add_argument("--interval", type=float, default=30, help="seconds between bounded ticks")
    w.add_argument("--trace-cursor", type=base.Path, help="source-bound trace acceptance cursor")
    w.add_argument(
        "--trace-from-now",
        action="store_true",
        help="initialize a new trace cursor at current DB end",
    )
    w.add_argument("--cursor", type=base.Path, help="tick cursor file (own, technical)")
    w.add_argument("--rate-state", type=base.Path, help="rate monitor state DB: one 24h check")
    w.add_argument("--control", action="store_true", help="rate check in CONTROL mode")
    w.add_argument(
        "--alert-mode",
        choices=["legacy", "ax"],
        default="legacy",
        help="ax: AX monitors own the 3 rates, local check reports only",
    )
    w.add_argument("--run", action="append", default=[], help="FAMILY=native task run ID")
    args = parser.parse_args(argv)
    commands = {"serve": serve, "worker": run_worker, "probe-opus": probe_opus, "regrade": regrade,
                "export": export, "status": status,
                "quality-import": quality_import, "quality-worker": quality_worker}  # fmt: skip
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

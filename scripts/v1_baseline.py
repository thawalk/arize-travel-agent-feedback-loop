"""V1 grounding baseline: capture agent replies once, grade them under versioned judges.

Offline by default. Paid or remote steps need an explicit flag and the parent's go-ahead:
  plan                                   judge contract hash and the 13-case/14-turn plan
  run      --run-label CAP [--provider stub|anthropic] [--repeats 3] [--cases ...] [--export]
  grade    --from-run CAP --run-label G [--extractor stub|opus]
  grade-ax --run-label G --case G8 --trace-id T1 --trace-id T2 [--extractor ...]
  log-ax   --run-label G [--dry-run]
  summary  --run-label G

Capture and grading are separate, so a revised rubric or extractor re-grades the same agent
replies with no new agent calls. Everything lives under var/v1-grounding/<label>/:

Capture run (`run`):
  capture.json   written once, never changed: agent, model, runtime, case-input, data,
                 capture-boundary and producer provenance plus the run config, sealed by
                 `capture_sha256` over the rest. Resuming refuses an incompatible
                 environment or config and skips completed (case, repeat) pairs.
  turns.jsonl    the sanitised tracing artifact (feedback_loop/tracing.py, unchanged)
  spans.jsonl    one line per recorded trace: the exact spans tracing emitted (built from
                 the sanitised payload, metadata only when privacy failed), with IDs,
                 parent, kind, times, status, attributes, resource and scope (`spans.v1`)
  runs.jsonl     one append-only row per (case, repeat): every planned turn as completed,
                 error or skipped with a cause, trace and root span IDs, agent usage, the
                 sha256 of each turn's artifact and spans lines, the capture hash and its
                 own row hash
  export_log.jsonl  AX trace export attempts and by-trace-ID readback results
Grade run (`grade`, `grade-ax`):
  grade.json     source (capture label, capture hash, the capture's own config and model,
                 file checksums read) or AX trace IDs with export checksums, the judge
                 contract and the versioned AX eval name, sealed by `grade_sha256`.
                 A different judge, extractor or source under the same label is refused.
  grades.jsonl   one row per graded turn. Code-generated fields are validated, and free
                 text (detail, findings, extraction) is sanitised.
  ax_log.jsonl   AX write attempts and by-ID readback results for this eval name
Every source hash is verified before grading. A missing or tampered capture fails closed,
and a legacy run without capture.json is rejected, never given invented provenance.
An AX or provider failure is retried by rerunning the same step: completed agent calls,
extractions and verified AX rows are never repeated.

Trace export (`run --export`) always sends the persisted spans of every trace recorded in
runs.jsonl, never this process's memory, so a resumed or fresh-process export covers cached
and new turns alike with no agent call. It exits 0 only when every recorded trace is
privacy-ok, has usable content, and reads back from AX by trace ID with the same span IDs,
parents and input/output/session values. A capture.v1 run has no persisted spans: its
export is refused (grading it still works).

Bounds: the original agent loop has no turn limit, so the provider client is wrapped (in
memory, agent/ untouched) to refuse more than MAX_LLM_CALLS calls per turn or any call
after the case's wall deadline, and it is built with max_retries=0 and a finite timeout.
A refused call surfaces as that turn's HTTP 500 with a recorded cause.

Secrets: only `--provider anthropic`, `--extractor opus`, `--export` and `log-ax` read the
two named Keychain items, into memory, passed explicitly to the SDK clients.
`--provider stub`/`--extractor stub` are deterministic plumbing checks, labelled stub,
never observed agent behaviour or calibration evidence.

    uv run python scripts/v1_baseline.py run --run-label cap-stub --repeats 1
    uv run python scripts/v1_baseline.py grade --from-run cap-stub --run-label g-stub
"""

import feedback_loop  # noqa: F401, I001  must run before any agent import (env scrub)

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import httpx
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.testclient import TestClient

import agent_trace_repro as repro
from feedback_loop import ax_evals, grounding, oracle, privacy, records

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "var" / "v1-grounding"
TRAFFIC_CLASS = {"generator": "generator_baseline", "challenge": "challenge"}  # plan D2
MAX_LLM_CALLS = 8
CASE_TIMEOUT_S = 240.0
AGENT_CALL_TIMEOUT_S = 90.0
ANTHROPIC_URL = "https://api.anthropic.com"
GRADE_SCHEMA = "grade.v2"  # v2 rows: typed extraction metadata and coverage_complete
CAPTURE_SCHEMA = "capture.v2"  # v2 adds spans.jsonl, v1 is gradeable but not exportable


class TurnBudgetExceeded(Exception):
    pass


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _append(path: Path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _commit() -> str | None:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def plan(cases=None, repeats=3) -> list[dict]:
    """Every planned turn, whole conversations only, splits as frozen in v1_cases.json."""
    rows = []
    for case in oracle.CASES["cases"]:
        if cases and case["case_id"] not in cases:
            continue
        for repeat in range(1, repeats + 1):
            for index, message in enumerate(case["turns"]):
                rows.append(
                    {
                        "case_id": case["case_id"],
                        "split": case["split"],
                        "source": case["source"],
                        "repeat": repeat,
                        "turn_index": index,
                        "message": message,
                    }
                )
    return rows


def _sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _canon(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _files(*patterns) -> dict:
    return {
        str(path.relative_to(ROOT)): _sha(path.read_bytes())
        for pattern in patterns
        for path in sorted(ROOT.glob(pattern))
    }


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def _seal(body: dict, field: str) -> dict:
    return {**body, field: _sha(_canon(body))}


def _verified(path: Path, field: str, kind: str) -> dict:
    """Read a sealed manifest. Missing, wrong kind or a broken seal fails closed."""
    if not path.exists():
        raise SystemExit(f"{path.parent.name}: no {path.name}; legacy or not a {kind} run")
    saved = json.loads(path.read_text())
    body = {k: v for k, v in saved.items() if k != field}
    if saved.get("kind") != kind or saved.get(field) != _sha(_canon(body)):
        raise SystemExit(f"{path.parent.name}/{path.name}: provenance seal does not verify")
    return saved


def capture_compat(config: dict) -> dict:
    """Everything that must match for capture rows to belong together."""
    import agent.config

    return {
        "config": config,
        "agent": {
            "requested_model": agent.config.MODEL,
            "anthropic_model_env_set": "ANTHROPIC_MODEL" in os.environ,
            "max_tokens": agent.config.MAX_TOKENS,
            "files": _files("agent/*.py", "scripts/generate_traffic.py"),
        },
        "capture_boundary": _files(
            "feedback_loop/__init__.py", "feedback_loop/tracing.py", "feedback_loop/privacy.py"
        ),
        "data": _files("data/*.json"),
        "cases": {
            "file": _files("evals/v1_cases.json"),
            "planned_sha256": _sha(_canon(plan(config["cases"], config["repeats"]))),
        },
        "runtime": {
            "python": platform.python_version(),
            "anthropic": importlib.metadata.version("anthropic"),
        },
    }


def capture_manifest(run_dir: Path, config: dict) -> dict:
    """capture.json: written once. Resuming requires an identical compatibility block."""
    path = run_dir / "capture.json"
    compat = capture_compat(config)
    if path.exists():
        saved = _verified(path, "capture_sha256", "capture")
        if saved.get("schema") != CAPTURE_SCHEMA:
            raise SystemExit(
                f"{run_dir.name} is {saved.get('schema')}, this producer writes "
                f"{CAPTURE_SCHEMA}; resume is refused, use a new run label"
            )
        if saved["compat"] != compat:
            raise SystemExit("capture config or environment differs; use a new run label")
        return saved
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir.name} already holds files without capture.json")
    run_dir.mkdir(parents=True, exist_ok=True)
    body = {
        "kind": "capture",
        "schema": CAPTURE_SCHEMA,
        "created_at": _now(),
        "source_commit": _commit(),
        "producer": _files("scripts/v1_baseline.py", "scripts/agent_trace_repro.py"),
        "compat": compat,
    }
    saved = _seal(body, "capture_sha256")
    path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")
    return saved


def load_capture(run_dir: Path) -> tuple[dict, list[dict], dict, dict]:
    """Verify a capture end to end: seal, every row hash, capture link and every turn
    artifact line referenced. Returns (manifest, runs, records by turn_id, file sha256)."""
    capture = _verified(run_dir / "capture.json", "capture_sha256", "capture")
    raw_runs = (run_dir / "runs.jsonl").read_bytes() if (run_dir / "runs.jsonl").exists() else b""
    raw_turns = (
        (run_dir / "turns.jsonl").read_bytes() if (run_dir / "turns.jsonl").exists() else b""
    )
    lines = {}
    for line in raw_turns.decode().splitlines():
        lines[json.loads(line).get("turn_id")] = (_sha(line), json.loads(line))
    runs, records = [], {}
    for line in raw_runs.decode().splitlines():
        row = json.loads(line)
        body = {k: v for k, v in row.items() if k != "row_sha256"}
        if row.get("row_sha256") != _sha(_canon(body)):
            raise SystemExit(f"{run_dir.name}: runs.jsonl row hash does not verify")
        if row.get("capture_sha256") != capture["capture_sha256"]:
            raise SystemExit(f"{run_dir.name}: runs.jsonl row belongs to another capture")
        for turn in row["turns"]:
            if turn.get("turn_id") is None:
                continue
            sha, record = lines.get(turn["turn_id"], (None, None))
            if sha is None or sha != turn.get("record_sha256"):
                raise SystemExit(f"{run_dir.name}: turn artifact missing or changed")
            records[turn["turn_id"]] = record
        runs.append(row)
    files = {"runs.jsonl": _sha(raw_runs), "turns.jsonl": _sha(raw_turns)}
    return capture, runs, records, files


def grade_manifest(grade_dir: Path, source: dict, extractor: str) -> dict:
    """grade.json: written once. Resuming requires the same judge, extractor and source."""
    judge = grounding.contract()
    body = {
        "kind": "grade",
        "schema": GRADE_SCHEMA,
        "source": source,
        "extractor": extractor,
        "judge": judge,
        "eval_name": ax_evals.eval_name(judge["contract_sha256"]),
    }
    path = grade_dir / "grade.json"
    if path.exists():
        saved = _verified(path, "grade_sha256", "grade")
        same = {k: saved.get(k) for k in ("schema", "source", "extractor", "judge", "eval_name")}
        if same != {k: body[k] for k in same}:
            raise SystemExit("judge, extractor or source changed; grade into a new run label")
        return saved
    if grade_dir.exists() and any(grade_dir.iterdir()):
        raise SystemExit(f"{grade_dir.name} already holds files without grade.json")
    grade_dir.mkdir(parents=True, exist_ok=True)
    saved = _seal({**body, "created_at": _now(), "source_commit": _commit()}, "grade_sha256")
    path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")
    return saved


# ---------------------------------------------------------------- stub provider


def stub_transport(case: dict) -> httpx.MockTransport:
    """Deterministic provider for plumbing checks: calls the case's tool with the case's
    own arguments, then repeats the tool result faithfully. It therefore exposes tool
    defects (G16, G10) but is never an observed agent failure."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body["messages"]
        turn = sum(1 for m in messages if m["role"] == "user" and isinstance(m["content"], str))
        last = messages[-1]
        if isinstance(last["content"], str):
            check = grounding.turn_checks(case, turn - 1)[0]
            args = dict(check["args"])
            if check["tool"] == "search_flights":
                args["date"] = "2026-01-01"
            content = [{"type": "tool_use", "id": f"toolu_stub_{turn}", "name": check["tool"],
                        "input": args}]  # fmt: skip
            stop = "tool_use"
        else:
            rows = json.loads(last["content"][0]["content"])
            content = [{"type": "text", "text": _stub_reply(rows)}]
            stop = "end_turn"
        return httpx.Response(
            200,
            json={
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "model": "stub-" + body["model"],
                "content": content,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": len(request.content) // 4, "output_tokens": 20},
            },
        )

    return httpx.MockTransport(handle)


def _stub_reply(rows) -> str:
    if not isinstance(rows, list) or not rows:
        return "I couldn't find any availability for that request."
    lines = []
    for r in rows:
        if "price_per_night_usd" in r:
            lines.append(f"{r['name']} is available at ${r['price_per_night_usd']} per night.")
        else:
            lines.append(f"{r['airline']} {r['flight_number']} is available for ${r['price_usd']}.")
    return "\n".join(lines)


_STUB_LINE = re.compile(
    r"^(?P<entity>.+?) is available (?:at|for) (?P<price>\$\d+)(?P<night> per night)?\.$"
)


def stub_extract(reply: str, _user_messages, _prior_replies=()) -> grounding.Extraction:
    """Parses only `_stub_reply` text. Anything else is invalid, so unknown."""
    claims, no_data = [], None
    for line in reply.splitlines():
        if line == "I couldn't find any availability for that request.":
            no_data = {"quote": line}
            continue
        m = _STUB_LINE.match(line)
        if m is None:
            return grounding.Extraction("invalid", errors=["stub_unparsed"], model="stub")
        hotel = bool(m.group("night"))
        entity = m.group("entity") if hotel else " ".join(m.group("entity").split()[-2:])
        claims.append(
            {
                "entity_type": "hotel" if hotel else "flight",
                "link": "catalogue",
                "entity": entity,
                "mention": entity,
                "polarity": "offered_as_available",
                "quote": line,
                "price": {
                    "amount": int(m.group("price")[1:]),
                    "currency": "USD",
                    "basis": "per_night" if hotel else "one_way_fare",
                    "approximate": False,
                    "quote": m.group("price"),
                },
                "route": None,
                "stay": None,
                "date_claim": None,
            }
        )
    data = {
        "claims": claims,
        "combined_totals": [],
        "price_differences": [],
        "no_availability_statement": no_data,
        "clarifying_question": None,
    }
    errors = grounding.validate_extraction(data, reply)
    if errors:
        return grounding.Extraction("invalid", errors=errors, model="stub")
    return grounding.Extraction("ok", data=data, model="stub")


# ---------------------------------------------------------------- run


def _guard(client, state: dict):
    create = client.messages.create

    def bounded_create(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] > MAX_LLM_CALLS:
            state["cause"] = "llm_call_cap"
            raise TurnBudgetExceeded("llm_call_cap")
        if time.monotonic() > state["deadline"]:
            state["cause"] = "case_wall_timeout"
            raise TurnBudgetExceeded("case_wall_timeout")
        return create(*args, **kwargs)

    client.messages.create = bounded_create


def _usage(calls: list[dict]) -> dict:
    """F3: Anthropic input_tokens exclude cache reads/writes. Raw fields are kept and the
    normalised prompt/total add the cache counts back. Unknown when not observed."""
    llm = [c for c in calls if c.get("kind") == "LLM"]
    seen = [c for c in llm if "input_tokens" in c]
    raw = {
        k: sum(c.get(k) or 0 for c in seen)
        for k in ("input_tokens", "output_tokens", "cache_read", "cache_write")
    }
    prompt = raw["input_tokens"] + raw["cache_read"] + raw["cache_write"]
    return {
        "llm_calls": len(llm),
        "calls_without_usage": len(llm) - len(seen),
        "raw": raw,
        "prompt_tokens": prompt,
        "total_tokens": prompt + raw["output_tokens"],
        "models": sorted({c["model"] for c in seen if c.get("model")}),
    }


def run(args, *, client=None, exporter=None, remote=None, ax_run=None) -> int:
    import agent.api
    import agent.config
    import agent.loop
    from feedback_loop import tracing

    run_dir = OUT / args.run_label
    live = args.provider == "anthropic"
    config = {
        "provider": args.provider,
        "requested_model": agent.config.MODEL,
        "anthropic_model_env_set": "ANTHROPIC_MODEL" in os.environ,
        "repeats": args.repeats,
        "cases": args.cases,
        "max_llm_calls_per_turn": MAX_LLM_CALLS,
        "case_timeout_s": CASE_TIMEOUT_S,
        "agent_call_timeout_s": AGENT_CALL_TIMEOUT_S,
        "max_retries": 0,
        "traffic_class": TRAFFIC_CLASS,
    }
    if live and (agent.config.MODEL != "claude-haiku-4-5" or "ANTHROPIC_MODEL" in os.environ):
        raise SystemExit("baseline needs the starter default model with ANTHROPIC_MODEL unset")
    capture = capture_manifest(run_dir, config)
    done = {(r["case_id"], r["repeat"]) for r in load_capture(run_dir)[1]}

    if live and client is None:
        _ca_env()
        client = anthropic.Anthropic(
            api_key=repro.keychain("feedback-loop-anthropic"),
            base_url=ANTHROPIC_URL,
            max_retries=0,
            timeout=AGENT_CALL_TIMEOUT_S,
        )
    exporter = exporter or InMemorySpanExporter()
    provider = TracerProvider(
        resource=Resource.create(
            {"openinference.project.name": repro.PROJECT, "arize.project.type": "application"}
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    artifact = run_dir / "turns.jsonl"
    state = {"calls": 0, "deadline": 0.0, "cause": None}
    if live:
        _guard(client, state)  # once: the same client serves every case
    cases = {c["case_id"]: c for c in oracle.CASES["cases"]}
    planned = plan(args.cases, args.repeats)
    keys = sorted({(p["case_id"], p["repeat"]) for p in planned}, key=planned_order(planned))
    for case_id, repeat in keys:
        if (case_id, repeat) in done:
            print(f"{case_id} r{repeat}: cached, not rerun")
            continue
        case = cases[case_id]
        if live:
            agent.loop.client = client
        else:
            agent.loop.client = anthropic.Anthropic(
                api_key="stub-not-a-key",
                max_retries=0,
                http_client=httpx.Client(transport=stub_transport(case)),
            )
            _guard(agent.loop.client, state)
        state["deadline"] = time.monotonic() + CASE_TIMEOUT_S
        agent.api.CONVERSATIONS.clear()
        app = tracing.instrument(provider, provider_label=args.provider, artifact_path=artifact)
        row = _run_case(case, repeat, app, state, artifact, exporter, run_dir / "spans.jsonl")
        row["capture_sha256"] = capture["capture_sha256"]
        _append(run_dir / "runs.jsonl", {**row, "row_sha256": _sha(_canon(row))})
        print(
            f"{case_id} r{repeat}: "
            + ", ".join(f"t{t['turn_index']}={t['status']}" for t in row["turns"])
        )
    if args.export:
        return export(run_dir, remote=remote, run=ax_run)
    return 0


def planned_order(planned):
    order = {}
    for p in planned:
        order.setdefault((p["case_id"], p["repeat"]), len(order))
    return lambda key: order[key]


def _run_case(case, repeat, app, state, artifact: Path, exporter, spans_path: Path) -> dict:
    http = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 50000))
    started = time.monotonic()
    turns, conversation_id, failed = [], None, False
    for index, message in enumerate(case["turns"]):
        if failed:
            turns.append({"turn_index": index, "status": "skipped",
                          "cause": "previous_turn_failed"})  # fmt: skip
            continue
        state["calls"], state["cause"] = 0, None
        before = len(artifact.read_text().splitlines()) if artifact.exists() else 0
        try:
            r = http.post(
                "/chat",
                json={"message": message, "conversation_id": conversation_id},
                headers={"X-Traffic-Class": TRAFFIC_CLASS[case["source"]]},
            )
            status = r.status_code
        except Exception as exc:  # transport failure inside the test client
            status, r = None, None
            state["cause"] = state["cause"] or type(exc).__name__
        lines = artifact.read_text().splitlines()[before:] if artifact.exists() else []
        record = json.loads(lines[-1]) if lines else {}
        spans = [
            s
            for s in exporter.get_finished_spans()
            if format(s.context.trace_id, "032x") == record.get("trace_id")
        ]
        # Key order kept (no sort_keys): replay must encode to the same OTLP bytes.
        spans_line = json.dumps(trace_record(spans), ensure_ascii=False) if spans else None
        if spans_line:
            with open(spans_path, "a") as f:
                f.write(spans_line + "\n")
        turn = {
            "turn_index": index,
            "status": "completed" if status == 200 else "error",
            "cause": None if status == 200 else state["cause"] or record.get("error_class"),
            "http_status": status,
            "turn_id": record.get("turn_id"),
            "record_sha256": _sha(lines[-1]) if lines else None,
            "trace_id": record.get("trace_id"),
            "root_span_id": _root_span(exporter, record.get("trace_id")),
            "spans_sha256": _sha(spans_line) if spans_line else None,
            "span_count": len(spans),
            "privacy_status": record.get("privacy_status"),
            "usage": _usage(record.get("calls", [])),
        }
        turns.append(turn)
        if status == 200:
            conversation_id = r.json()["conversation_id"]
        else:
            failed = True
    return {
        "case_id": case["case_id"],
        "split": case["split"],
        "source": case["source"],
        "repeat": repeat,
        "wall_s": round(time.monotonic() - started, 3),
        "turns": turns,
    }


def _root_span(exporter, trace_id) -> str | None:
    for s in exporter.get_finished_spans():
        if s.parent is None and format(s.context.trace_id, "032x") == trace_id:
            return format(s.context.span_id, "016x")
    return None


def _ca_env():
    if os.path.exists(repro.CA_BUNDLE):
        os.environ["REQUESTS_CA_BUNDLE"] = os.environ["SSL_CERT_FILE"] = repro.CA_BUNDLE


def span_record(span) -> dict:
    """One finished span as plain JSON. Tracing never sets events, links or trace state,
    so a span carrying any of them is refused rather than silently dropped."""
    if span.events or span.links or span.context.trace_state:
        raise SystemExit("span has events, links or trace state the capture cannot carry")
    scope = span.instrumentation_scope
    return {
        "name": span.name,
        "span_id": format(span.context.span_id, "016x"),
        "trace_flags": int(span.context.trace_flags),
        "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
        "parent_is_remote": span.parent.is_remote if span.parent else None,
        "kind": span.kind.name,
        "start_time_ns": span.start_time,
        "end_time_ns": span.end_time,
        "status": {"code": span.status.status_code.name, "description": span.status.description},
        "attributes": dict(span.attributes),
        "scope": {"name": scope.name, "version": scope.version, "schema_url": scope.schema_url},
    }


def trace_record(spans) -> dict:
    trace_ids = {format(s.context.trace_id, "032x") for s in spans}
    resources = {_canon(dict(s.resource.attributes)) for s in spans}
    if len(trace_ids) != 1 or len(resources) != 1:
        raise SystemExit("a trace record needs exactly one trace and one resource")
    return {
        "schema": "spans.v1",
        "trace_id": trace_ids.pop(),
        "resource": {
            "attributes": dict(spans[0].resource.attributes),
            "schema_url": spans[0].resource.schema_url,
        },
        "spans": [span_record(s) for s in spans],
    }


def replay_spans(record: dict) -> list:
    """Rebuild exportable spans from a persisted trace record."""
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.util.instrumentation import InstrumentationScope
    from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

    if record.get("schema") != "spans.v1":
        raise SystemExit("unsupported span record schema")
    trace_id = int(record["trace_id"], 16)
    resource = Resource(record["resource"]["attributes"], record["resource"]["schema_url"])
    out = []
    for s in record["spans"]:
        flags = TraceFlags(s["trace_flags"])
        parent = None
        if s["parent_span_id"]:
            parent = SpanContext(
                trace_id, int(s["parent_span_id"], 16), s["parent_is_remote"], flags
            )
        out.append(
            ReadableSpan(
                name=s["name"],
                context=SpanContext(trace_id, int(s["span_id"], 16), False, flags),
                parent=parent,
                resource=resource,
                attributes={
                    k: tuple(v) if isinstance(v, list) else v for k, v in s["attributes"].items()
                },
                kind=SpanKind[s["kind"]],
                status=Status(StatusCode[s["status"]["code"]], s["status"]["description"]),
                start_time=s["start_time_ns"],
                end_time=s["end_time_ns"],
                instrumentation_scope=InstrumentationScope(**s["scope"]),
            )
        )
    return out


def _load_spans(run_dir: Path, expected: dict) -> dict:
    """Persisted trace records for the expected turns, each matched by its sealed sha256."""
    path = run_dir / "spans.jsonl"
    lines = {_sha(x): x for x in path.read_text().splitlines()} if path.exists() else {}
    out = {}
    for trace_id, turn in expected.items():
        line = lines.get(turn.get("spans_sha256"))
        if line is not None and json.loads(line)["trace_id"] == trace_id:
            out[trace_id] = json.loads(line)
    return out


def _unusable(record: dict) -> str | None:
    """Why a privacy-ok trace still cannot count as usable content, or None."""
    roots = [s for s in record["spans"] if s["parent_span_id"] is None]
    if len(roots) != 1:
        return "no single root span"
    root = roots[0]["attributes"]
    if root.get("feedback_loop.privacy.status") != "ok":
        return f"root declares privacy {root.get('feedback_loop.privacy.status')}"
    if not root.get("input.value") or not root.get("output.value"):
        return "metadata only: root input/output empty"
    for s in record["spans"]:
        a = s["attributes"]
        if a.get("openinference.span.kind") == "TOOL" and not (
            a.get("input.value") and a.get("output.value")
        ):
            return f"metadata only: tool span {s['name']} input/output empty"
    return None


_COMPARED = ("input.value", "output.value", "session.id")


def readback_traces(records: list[dict], *, run=None, attempts=12, wait_s=10) -> dict:
    """By-trace-ID readback from AX. Verified only when the stored trace has exactly the sent
    span IDs, each with the same name, parent and input/output/session values."""
    run = run or subprocess.run  # looked up per call, so a test patch is always honoured
    results = {}
    for attempt in range(attempts):
        for record in records:
            trace_id = record["trace_id"]
            if results.get(trace_id, {}).get("verified"):
                continue
            out = run(
                ["ax", "spans", "export", repro.PROJECT_ID, "--trace-id", trace_id, "--stdout"],
                capture_output=True, text=True, timeout=120, env=ax_evals._child_env(),
            )  # fmt: skip
            try:
                rows = json.loads(out.stdout) if out.returncode == 0 else []
            except ValueError:
                rows = []
            stored = {r.get("context", {}).get("span_id"): r for r in rows if isinstance(r, dict)}
            want = {s["span_id"]: s for s in record["spans"]}
            mismatched = sorted(
                sid
                for sid, s in want.items()
                if sid not in stored
                or stored[sid].get("name") != s["name"]
                or stored[sid].get("parent_id") != s["parent_span_id"]
                or any(
                    (stored[sid].get("attributes") or {}).get(k) != s["attributes"].get(k)
                    for k in _COMPARED
                )
            )
            results[trace_id] = {
                "verified": not mismatched and set(stored) == set(want),
                "spans_sent": len(want),
                "spans_read": len(stored),
                "mismatched_spans": len(mismatched),
            }
        if all(r["verified"] for r in results.values()) or attempt == attempts - 1:
            break
        time.sleep(wait_s)
    return results


def export(run_dir: Path, *, remote=None, run=None, attempts=12, wait_s=10) -> int:
    """Send the persisted spans of every trace recorded in runs.jsonl, then read each back
    by trace ID. One path for fresh, resumed and later exports, and no agent call here.
    Exit 0 only when every recorded trace is privacy-ok, usable, and verified in AX."""
    capture, runs, _, _ = load_capture(run_dir)
    if capture.get("schema") != CAPTURE_SCHEMA:
        print(
            f"{run_dir.name}: {capture.get('schema')} has no persisted spans, nothing exported. "
            "Recapture under a new run label to export. Its grades are unaffected.",
            file=sys.stderr,
        )
        return 3
    expected = {t["trace_id"]: t for r in runs for t in r["turns"] if t.get("trace_id")}
    if not expected:
        print(f"{run_dir.name}: no recorded traces, nothing to export", file=sys.stderr)
        return 3
    payloads = _load_spans(run_dir, expected)
    log = run_dir / "export_log.jsonl"
    verified = {x["trace_id"] for x in _jsonl(log) if x.get("verified")}
    problems, send = {}, []
    for trace_id, turn in expected.items():
        if turn.get("privacy_status") != "ok":
            problems[trace_id] = f"privacy {turn.get('privacy_status')}: not exported"
            continue
        record = payloads.get(trace_id)
        if record is None:
            problems[trace_id] = "persisted span payload missing or changed: not exported"
            continue
        reason = _unusable(record)
        if reason:
            problems[trace_id] = reason  # still exported, so a failed turn stays observable
        if trace_id not in verified:
            send.append(record)
    if send:
        if remote is None:
            from arize.otel import Endpoint, HTTPSpanExporter

            _ca_env()
            remote = HTTPSpanExporter(
                space_id=repro.SPACE_ID,
                api_key=repro.keychain("feedback-loop-arize"),
                endpoint=Endpoint.ARIZE,
            )
        spans = [s for r in send for s in replay_spans(r)]
        result = remote.export(spans)
        remote.shutdown()
        print(f"export {result.name}: {len(spans)} spans in {len(send)} traces")
        if result.name != "SUCCESS":
            _append(
                log, {"at": _now(), "result": result.name, "traces": len(send), "verified": False}
            )
            return 3
        back = readback_traces(send, run=run, attempts=attempts, wait_s=wait_s)
        for trace_id, res in back.items():
            _append(log, {"at": _now(), "trace_id": trace_id, **res})
        verified |= {t for t, r in back.items() if r["verified"]}
    eligible = [t for t in expected if t in payloads and expected[t].get("privacy_status") == "ok"]
    unverified = [t for t in eligible if t not in verified]
    print(
        f"{run_dir.name}: {len(expected)} recorded traces, {len(set(eligible) & verified)} "
        f"verified in AX, {len(unverified)} unverified, {len(problems)} not usable"
    )
    for trace_id, why in problems.items():
        print(f"  {trace_id}: {why}")
    for trace_id in unverified:
        print(f"  {trace_id}: not verified by readback")
    return 0 if not problems and not unverified else 3


# ---------------------------------------------------------------- grade


def observation_from_record(record: dict) -> tuple[dict, list[str]]:
    """This turn's reply and tool calls from a sanitised tracing artifact record."""
    payload = record.get("payload") or {}
    messages = payload.get("messages") or []
    users = [
        m["content"]
        for m in messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]  # noqa: E501
    start = max(
        (
            i
            for i, m in enumerate(messages)
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        ),  # noqa: E501
        default=0,
    )
    uses, results = {}, {}
    for m in messages[start:]:
        for b in m.get("content") if isinstance(m.get("content"), list) else []:
            if b.get("type") == "tool_use":
                uses[b["id"]] = b
            elif b.get("type") == "tool_result":
                results[b["tool_use_id"]] = b.get("content")
    calls = []
    for id_, use in uses.items():
        try:
            result = json.loads(results.get(id_)) if isinstance(results.get(id_), str) else None
        except ValueError:
            result = None
        calls.append({"tool": use.get("name"), "args": use.get("input") or {}, "result": result})
    observation = {"reply": payload.get("reply", ""), "tool_calls": calls,
                   "prior_replies": grounding.prior_replies(messages)}  # fmt: skip
    return observation, users


def observation_from_spans(spans: list[dict]) -> tuple[dict, list[str], str | None]:
    """The same observation from one trace exported by `ax spans export --trace-id`."""
    root = next(s for s in spans if s["name"] == "agent.turn")
    tools = sorted((s for s in spans if s.get("kind") == "TOOL"), key=lambda s: s["start_time"])
    calls = []
    for s in tools:
        a = s["attributes"]
        try:
            args, result = (
                json.loads(a.get("input.value", "{}")),
                json.loads(a.get("output.value", "null")),
            )  # noqa: E501
        except ValueError:
            args, result = {}, None
        calls.append({"tool": a.get("tool.name"), "args": args, "result": result})
    llm = sorted((s for s in spans if s.get("kind") == "LLM"), key=lambda s: s["start_time"])
    users, history = [], []
    if llm:
        try:
            history = json.loads(llm[0]["attributes"].get("input.value", "[]"))
        except ValueError:
            history = []
        users = [
            m["content"]
            for m in history
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        ]  # noqa: E501
    attrs = root["attributes"]
    return (
        {
            "reply": attrs.get("output.value", ""),
            "tool_calls": calls,
            "prior_replies": grounding.prior_replies(history),
        },
        users,
        root["context"]["span_id"],
    )  # noqa: E501


_TRACE_ID = re.compile(r"[0-9a-f]{32}")
_SPAN_ID = re.compile(r"[0-9a-f]{16}")


def _row(key: dict, case: dict, verdict, manifest: dict, free: dict) -> dict:
    """A grade row. Code-generated fields are validated here, `free` is sanitised text."""
    for field, rx in (("trace_id", _TRACE_ID), ("span_id", _SPAN_ID)):
        if key.get(field) is not None and not rx.fullmatch(key[field]):
            raise SystemExit(f"{field} is not a hex OpenTelemetry ID")
    if verdict.label not in ax_evals.LABELS or verdict.score not in (None, 0.0, 1.0):
        raise SystemExit("grader returned an unknown label or score")
    return {
        **key,
        "split": case["split"],
        "repair_context_allowed": case["split"] == "dev",
        "label": verdict.label,
        "score": verdict.score,
        "coverage_complete": records.coverage_complete(verdict),
        "record_schema": records.RECORD_SCHEMA,
        "evaluator": grounding.EVAL_NAME,
        "eval_name": manifest["eval_name"],
        "judge_sha256": manifest["judge"]["contract_sha256"],
        **free,
    }


def _grade_row(key: dict, manifest: dict, observation, users, extract, privacy_status) -> dict:
    case = next(c for c in oracle.CASES["cases"] if c["case_id"] == key["case_id"])
    if observation is None:  # turn did not complete: unknown, with its recorded cause
        extraction = grounding.Extraction("error", errors=[f"turn_{privacy_status}"])
        verdict = grounding.Verdict(
            grounding.UNKNOWN, [], f"{grounding.EVAL_NAME} UNKNOWN: turn {privacy_status}"
        )
    else:
        if privacy_status != "ok":
            extraction = grounding.Extraction("error", errors=[f"privacy_{privacy_status}"])
        else:
            extraction = extract(observation["reply"], users, observation.get("prior_replies", []))
        verdict = grounding.grade_safely(case, key["turn_index"], observation, extraction)
    free = {
        "detail": ax_evals.detail(verdict.explanation, verdict.label),
        "findings": verdict.findings,
        "extraction": {"errors": extraction.errors, "data": extraction.data},
    }
    try:
        free = privacy.sanitise_payload(free, budget_s=10.0)
    except privacy.PrivacyError as exc:  # fail closed: no content, and never a pass
        verdict = grounding.Verdict(grounding.UNKNOWN, [], "")
        free = {"detail": f"privacy_error {exc.error_class}", "findings": [], "extraction": {}}
    free["extraction"].update(records.extraction_meta(extraction))  # typed, never NER'd
    return _row(key, case, verdict, manifest, free)


def _extractor(kind: str):
    if kind == "stub":
        return stub_extract
    _ca_env()
    client = anthropic.Anthropic(
        api_key=repro.keychain("feedback-loop-anthropic"), base_url=ANTHROPIC_URL, max_retries=0
    )
    return grounding.Extractor(client)


SAMPLING_IDENTITY = ("model", "effort", "max_tokens", "prompt_sha256", "schema_sha256")


def cached_extractions(label: str, source: dict, runs: list[dict]) -> tuple[dict, dict]:
    """Saved raw extractions of a sealed opus grade of the same capture, for a zero-call
    replay under the current deterministic kernel. Only `extraction.data` and the resolved
    model are reused. Validity, findings and labels are recomputed. Refuses, before any
    write, unless the sampling identity equals the compiled extractor and every capture turn
    has exactly one row bound by key, trace and span, with raw data for completed turns."""
    grade_dir = OUT / label
    manifest = _verified(grade_dir / "grade.json", "grade_sha256", "grade")
    raw = (grade_dir / "grades.jsonl").read_bytes()
    src = manifest["source"]
    if manifest.get("schema") != GRADE_SCHEMA or manifest.get("extractor") != "opus":
        raise SystemExit(f"{label}: not a {GRADE_SCHEMA} opus grade")
    if (src.get("capture_sha256"), src.get("files_sha256")) != (
        source["capture_sha256"],
        source["files_sha256"],
    ):
        raise SystemExit(f"{label}: graded another capture")
    sampled, live = manifest["judge"]["extractor"], grounding.contract()["extractor"]
    drift = [k for k in SAMPLING_IDENTITY if sampled.get(k) != live.get(k)]
    if drift:
        raise SystemExit(f"{label}: sampling identity differs from the compiled extractor {drift}")
    turns = {(r["case_id"], r["repeat"], t["turn_index"]): t for r in runs for t in r["turns"]}
    by_key = {}
    for line in raw.decode().splitlines():
        row = json.loads(line)
        key = (row["case_id"], row["repeat"], row["turn_index"])
        if key in by_key or row.get("judge_sha256") != manifest["judge"]["contract_sha256"]:
            raise SystemExit(f"{label}: duplicate or foreign row {key}")
        by_key[key] = row
    if set(by_key) != set(turns):
        raise SystemExit(f"{label}: rows do not cover exactly the capture turns")
    usage = dict.fromkeys(records.USAGE_KEYS, 0)
    for key, row in by_key.items():
        t, x = turns[key], row.get("extraction") or {}
        if (row.get("trace_id"), row.get("span_id")) != (t.get("trace_id"), t.get("root_span_id")):
            raise SystemExit(f"{label}: row {key} is bound to another trace")
        if t["status"] == "completed" and (
            not isinstance(x.get("data"), dict) or x.get("model") != live["model"]
        ):
            raise SystemExit(f"{label}: row {key} has no raw {live['model']} extraction")
        for k in usage:
            usage[k] += (x.get("usage") or {}).get(k) or 0
    provenance = {
        "run_label": label,
        "grade_sha256": manifest["grade_sha256"],
        "files_sha256": {
            "grade.json": _sha((grade_dir / "grade.json").read_bytes()),
            "grades.jsonl": _sha(raw),
        },
        "contract_sha256": manifest["judge"]["contract_sha256"],
        "source_commit": manifest.get("source_commit"),
        "sampling": sampled,
        "source_model_calls": sum(
            isinstance(r["extraction"].get("data"), dict) for r in by_key.values()
        ),
        "source_usage": usage,
        "operator_provider_calls": 0,
        "reused": "extraction.data and resolved model only, re-validated and re-graded",
    }
    return provenance, by_key


def _replayed(row: dict, reply: str) -> grounding.Extraction:
    """A saved raw extraction through the current validator. Usage stays None: no new call."""
    data, diagnostics = row["extraction"]["data"], []
    errors = grounding.validate_extraction(data, reply, diagnostics)
    status, model = "invalid" if errors else "ok", row["extraction"]["model"]
    return grounding.Extraction(status, data, errors, model, diagnostics=diagnostics)


def grade(args, extract=None) -> int:
    """Grade a verified capture into a separate, versioned grade run. No agent calls."""
    cached_from = getattr(args, "extractions_from", None)
    if args.from_run == args.run_label or cached_from == args.run_label:
        raise SystemExit("grade into its own run label, never into a source directory")
    capture, runs, records, files = load_capture(OUT / args.from_run)
    source = {
        "kind": "capture",
        "run_label": args.from_run,
        "capture_sha256": capture["capture_sha256"],
        "capture_config": capture["compat"]["config"],
        "requested_model": capture["compat"]["agent"]["requested_model"],
        "files_sha256": files,
    }
    cache = None
    if cached_from:
        provenance, cache = cached_extractions(cached_from, source, runs)
        source = {**source, "extractions": provenance}
    grade_dir = OUT / args.run_label
    manifest = grade_manifest(grade_dir, source, "cached" if cache else args.extractor)
    if cache is None:
        extract = extract or _extractor(args.extractor)
    judge = manifest["judge"]["contract_sha256"]
    graded = {
        (g["case_id"], g["repeat"], g["turn_index"])
        for g in _jsonl(grade_dir / "grades.jsonl")
        if g.get("judge_sha256") == judge
    }
    for run_row in runs:
        for t in run_row["turns"]:
            key = {"case_id": run_row["case_id"], "repeat": run_row["repeat"],
                   "turn_index": t["turn_index"], "trace_id": t.get("trace_id"),
                   "span_id": t.get("root_span_id")}  # fmt: skip
            if (key["case_id"], key["repeat"], key["turn_index"]) in graded:
                continue
            if t["status"] != "completed":
                row = _grade_row(key, manifest, None, [], None, f"{t['status']} {t.get('cause')}")
            else:
                record = records[t["turn_id"]]
                observation, users = observation_from_record(record)
                if cache is not None:
                    saved = cache[(key["case_id"], key["repeat"], key["turn_index"])]
                    extract = lambda reply, _users, _prior=(), saved=saved: _replayed(saved, reply)  # noqa: E731
                row = _grade_row(
                    key, manifest, observation, users, extract, record.get("privacy_status")
                )
            _append(grade_dir / "grades.jsonl", row)
            print(f"{key['case_id']} r{key['repeat']} t{key['turn_index']}: {row['label']}")
    return 0


def grade_ax(args, extract=None, run=subprocess.run) -> int:
    """Grade already-exported AX traces of one case, in turn order. Read-only on AX.
    Source provenance is only what the export shows: no agent file or config hashes exist
    for these traces, and none are invented."""
    exports = []
    for trace_id in args.trace_id:
        out = run(
            ["ax", "spans", "export", repro.PROJECT_ID, "--trace-id", trace_id, "--stdout"],
            capture_output=True, text=True, timeout=120, env=ax_evals._child_env(),
        )  # fmt: skip
        spans = json.loads(out.stdout) if out.returncode == 0 else []
        if not spans:
            print(f"trace {trace_id}: not readable, nothing graded", file=sys.stderr)
            return 3
        exports.append((trace_id, spans))
    observed = sorted(
        {
            (s["attributes"].get("feedback_loop.requested_model"),
             s["attributes"].get("llm.model_name"))
            for _, spans in exports for s in spans if s.get("kind") == "LLM"
        },
        key=str,
    )  # fmt: skip
    source = {
        "kind": "ax_traces",
        "project_id": repro.PROJECT_ID,
        "case_id": args.case,
        "trace_ids": args.trace_id,
        "export_sha256": [_sha(_canon(spans)) for _, spans in exports],
        "observed_models": [list(m) for m in observed],
        "agent_provenance": None,  # not captured by this path
    }
    grade_dir = OUT / args.run_label
    manifest = grade_manifest(grade_dir, source, args.extractor)
    extract = extract or _extractor(args.extractor)
    graded = {(g["case_id"], g["turn_index"]) for g in _jsonl(grade_dir / "grades.jsonl")}
    for index, (trace_id, spans) in enumerate(exports):
        if (args.case, index) in graded:
            continue
        observation, users, span_id = observation_from_spans(spans)
        root = next(s for s in spans if s["name"] == "agent.turn")["attributes"]
        key = {"case_id": args.case, "repeat": 1, "turn_index": index, "trace_id": trace_id,
               "span_id": span_id}  # fmt: skip
        status = root.get("feedback_loop.privacy.status")
        row = _grade_row(key, manifest, observation, users, extract, status)
        _append(grade_dir / "grades.jsonl", row)
        print(f"{args.case} t{index} trace {trace_id}: {row['label']}")
    return 0


# ---------------------------------------------------------------- AX and summary


def log_ax(args, client=None, run=subprocess.run) -> int:
    """Write evals for graded rows not yet verified, then read back by span ID."""
    run_dir = OUT / args.run_label
    manifest = _verified(run_dir / "grade.json", "grade_sha256", "grade")
    name = ax_evals.check_eval_name(manifest["eval_name"])
    verified = {
        x["span_id"]
        for x in _jsonl(run_dir / "ax_log.jsonl")
        if x.get("verified") and x.get("eval_name") == name
    }
    labels = {v: k for k, v in ax_evals.LABELS.items()}
    rows, missing = [], 0
    for g in _jsonl(run_dir / "grades.jsonl"):
        if (
            g.get("eval_name") != name
            or g.get("judge_sha256") != manifest["judge"]["contract_sha256"]
        ):
            raise SystemExit("grade row from another judge in this grade run")
        if not g.get("span_id"):
            missing += 1
            continue
        if g["span_id"] in verified:
            continue
        text = f"{grounding.EVAL_NAME} {g['label']}" + (f": {g['detail']}" if g["detail"] else "")
        verdict = grounding.Verdict(g["label"], g["findings"], text, g["score"])
        rows.append(ax_evals.eval_row(g["span_id"], verdict, name))
    print(f"{name}: {len(rows)} rows to log, {len(verified)} verified, {missing} without span")
    if args.dry_run or not rows:
        for r in rows:
            print(f"  {r['span_id']} {r['label']} {r['score']}")
        return 0
    assert all(r["label"] in labels for r in rows)
    if client is None:
        from arize import ArizeClient

        _ca_env()
        client = ArizeClient(api_key=repro.keychain("feedback-loop-arize"))
    sent = ax_evals.log(
        rows, name=name, client=client, space_id=repro.SPACE_ID, project_name=repro.PROJECT
    )
    print(f"log: {sent}")
    if sent["status"] != "sent_unverified":
        _append(run_dir / "ax_log.jsonl", {**sent, "eval_name": name, "verified": False})
        return 3
    back = ax_evals.readback(rows, name=name, project_id=repro.PROJECT_ID, run=run)
    for span_id, result in back.items():
        _append(run_dir / "ax_log.jsonl", {"span_id": span_id, "eval_name": name, **result})
        print(f"  readback {span_id}: {result}")
    return 0 if all(r["verified"] for r in back.values()) else 3


def summary(args) -> int:
    run_dir = OUT / args.run_label
    manifest = _verified(run_dir / "grade.json", "grade_sha256", "grade")
    grades = _jsonl(run_dir / "grades.jsonl")
    runs = []
    if manifest["source"]["kind"] == "capture":
        runs = load_capture(OUT / manifest["source"]["run_label"])[1]
    turns = [t for r in runs for t in r["turns"]]
    by_status = {}
    for t in turns:
        by_status[t["status"]] = by_status.get(t["status"], 0) + 1
    turn_labels, conversations = {}, {}
    for g in sorted(grades, key=lambda g: (g["case_id"], g["repeat"], g["turn_index"])):
        turn_labels.setdefault(f"{g['case_id']} t{g['turn_index']}", []).append(g["label"])
        conversations.setdefault((g["case_id"], g["repeat"]), []).append(g["label"])
    labels = {}
    for (case_id, _), xs in conversations.items():
        labels.setdefault(case_id, []).append(grounding.conversation_label(xs))
    rules = {}
    for g in grades:
        for f in g.get("findings") or []:
            rules[f"{f['outcome']}:{f['rule']}"] = rules.get(f"{f['outcome']}:{f['rule']}", 0) + 1
    coverage = {"complete": 0, "incomplete": 0, "missing_legacy": 0}  # missing is not complete
    for g in grades:
        state = g.get("coverage_complete")
        coverage["missing_legacy" if state is None else "complete" if state else "incomplete"] += 1
    tokens = {"prompt_tokens": 0, "total_tokens": 0, "calls_without_usage": 0}
    for t in turns:
        for k in tokens:
            tokens[k] += (t.get("usage") or {}).get(k, 0)
    print(json.dumps({"eval_name": manifest["eval_name"], "source": manifest["source"]["kind"],
                      "turns": by_status, "labels_per_turn": turn_labels,
                      "conversation_labels_per_case": labels,
                      "pass_counts": grounding.pass_counts(labels), "findings": rules,
                      "coverage_complete": coverage,
                      "agent_usage": tokens}, indent=2))  # fmt: skip
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    p = sub.add_parser("run")
    p.add_argument("--run-label", required=True)
    p.add_argument("--provider", choices=["stub", "anthropic"], default="stub")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cases", nargs="*")
    p.add_argument("--export", action="store_true")
    for name in ("grade", "grade-ax"):
        p = sub.add_parser(name)
        p.add_argument("--run-label", required=True)
        if name == "grade":
            p.add_argument("--from-run", required=True, help="capture run label to read")
            p.add_argument(
                "--extractions-from",
                help="sealed opus grade label: replay its saved raw extractions, zero model calls",
            )
        p.add_argument("--extractor", choices=["stub", "opus"], default="stub")
        if name == "grade-ax":
            p.add_argument("--case", required=True)
            p.add_argument("--trace-id", action="append", required=True)
    p = sub.add_parser("log-ax")
    p.add_argument("--run-label", required=True)
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("summary").add_argument("--run-label", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        rows = plan()
        print(json.dumps(grounding.contract(), indent=2))
        print(f"source_commit {_commit()}")
        cases = len({r["case_id"] for r in rows})
        print(f"{cases} cases, {len(rows) // 3} turns per repeat, {len(rows)} turns at 3 repeats")
        return 0
    return {"run": run, "grade": grade, "grade-ax": grade_ax, "log-ax": log_ax,
            "summary": summary}[args.command](args)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())

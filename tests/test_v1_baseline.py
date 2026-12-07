"""Capture/grade separation, accounting and the mocked AX eval path. Offline: stub provider,
stub extractor, fake AX client and fake `ax` runner. Nothing here reads Keychain items."""

import dataclasses
import hashlib
import json
import math
import shutil
from types import SimpleNamespace

import httpx
import pytest
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import v1_baseline as cli
from feedback_loop import ax_evals, grounding, privacy

CANARY = "booking-sofia@example.test"
TOKEN = "FLCANARY-7F3A9C21"


@pytest.fixture
def out(monkeypatch, tmp_path):
    import agent.api
    import agent.loop

    # tracing.instrument patches these module attributes in place, restore them afterwards.
    monkeypatch.setattr(agent.loop, "client", agent.loop.client)
    monkeypatch.setattr(agent.loop, "execute_tool", agent.loop.execute_tool)
    monkeypatch.setattr(agent.api, "CONVERSATIONS", {})
    monkeypatch.setattr(cli, "OUT", tmp_path)
    return tmp_path


def capture(label="cap", cases=("G16", "G8"), repeats=1):
    return cli.run(
        SimpleNamespace(
            run_label=label, provider="stub", repeats=repeats, export=False, cases=list(cases)
        )  # fmt: skip
    )


def grade(source="cap", label="g1", extract=cli.stub_extract):
    return cli.grade(
        SimpleNamespace(from_run=source, run_label=label, extractor="stub"), extract=extract
    )


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def tree_sha(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}


def no_agent_calls(monkeypatch):
    """Any agent or provider construction during grading fails the test."""

    def refuse(*a, **k):
        raise AssertionError("grading must not call the agent")

    monkeypatch.setattr(cli, "stub_transport", refuse)
    monkeypatch.setattr(cli.anthropic, "Anthropic", refuse)


def test_plan_preserves_whole_conversations_and_splits():
    planned = cli.plan()
    assert len(planned) == 42 and len({p["case_id"] for p in planned}) == 13
    for case_id in {p["case_id"] for p in planned}:
        assert len({p["split"] for p in planned if p["case_id"] == case_id}) == 1
    assert [p["turn_index"] for p in planned if p["case_id"] == "G8" and p["repeat"] == 1] == [0, 1]


def test_capture_accounts_for_every_turn_resumes_and_refuses_incompatible_config(out):
    assert capture() == 0
    cap = out / "cap"
    manifest = json.loads((cap / "capture.json").read_text())
    assert manifest["kind"] == "capture" and manifest["compat"]["config"]["provider"] == "stub"
    assert manifest["compat"]["agent"]["requested_model"] == "claude-haiku-4-5"
    assert set(manifest["compat"]["agent"]["files"]) >= {"agent/loop.py", "agent/tools.py"}
    assert "evals/v1_cases.json" in manifest["compat"]["cases"]["file"]
    runs = rows(cap / "runs.jsonl")
    turns = [t for r in runs for t in r["turns"]]
    assert [(r["case_id"], len(r["turns"])) for r in runs] == [("G16", 1), ("G8", 2)]
    assert all(t["status"] == "completed" and len(t["root_span_id"]) == 16 for t in turns)
    assert all(t["usage"]["prompt_tokens"] > 0 and t["record_sha256"] for t in turns)
    before = tree_sha(cap)

    assert capture() == 0  # resume: completed (case, repeat) pairs are not rerun
    assert tree_sha(cap) == before
    with pytest.raises(SystemExit, match="differs"):
        capture(repeats=2)
    assert tree_sha(cap) == before


def test_regrade_under_a_changed_judge_reuses_capture_with_zero_agent_calls(out, monkeypatch):
    capture()
    assert grade(label="g1") == 0
    frozen = {"cap": tree_sha(out / "cap"), "g1": tree_sha(out / "g1")}
    first = json.loads((out / "g1" / "grade.json").read_text())
    capture_manifest = json.loads((out / "cap" / "capture.json").read_text())

    no_agent_calls(monkeypatch)
    monkeypatch.setitem(grounding.EXTRACTOR, "effort", "max")  # a judge/rubric revision
    with pytest.raises(SystemExit, match="new run label"):
        grade(label="g1")  # the old grade run is never mixed with a new judge
    assert grade(label="g2") == 0

    assert {"cap": tree_sha(out / "cap"), "g1": tree_sha(out / "g1")} == frozen
    second = json.loads((out / "g2" / "grade.json").read_text())
    src = second["source"]
    assert src["run_label"] == "cap"
    assert src["capture_sha256"] == capture_manifest["capture_sha256"]
    assert src["capture_config"] == capture_manifest["compat"]["config"]
    assert src["requested_model"] == "claude-haiku-4-5"
    assert src["files_sha256"]["runs.jsonl"] == frozen["cap"]["runs.jsonl"]
    assert second["judge"]["contract_sha256"] != first["judge"]["contract_sha256"]
    assert second["eval_name"] != first["eval_name"]
    new_rows = rows(out / "g2" / "grades.jsonl")
    assert len(new_rows) == 3 and {r["eval_name"] for r in new_rows} == {second["eval_name"]}
    old_spans = [r["span_id"] for r in rows(out / "g1" / "grades.jsonl")]
    assert [r["span_id"] for r in new_rows] == old_spans


@pytest.mark.parametrize("tamper", ["turn_line", "runs_row", "capture_seal", "legacy"])
def test_missing_or_tampered_capture_fails_closed(out, tamper):
    capture()
    cap = out / "cap"
    if tamper == "turn_line":
        text = (cap / "turns.jsonl").read_text()
        (cap / "turns.jsonl").write_text(text.replace("Hotel Lumière", "Hotel Lumiere", 1))
    elif tamper == "runs_row":
        text = (cap / "runs.jsonl").read_text()
        (cap / "runs.jsonl").write_text(text.replace('"repeat": 1', '"repeat": 2', 1))
    elif tamper == "capture_seal":
        m = json.loads((cap / "capture.json").read_text())
        m["compat"]["agent"]["requested_model"] = "claude-opus-5-5"
        (cap / "capture.json").write_text(json.dumps(m))
    else:
        (cap / "capture.json").unlink()  # a legacy run: no invented provenance
    with pytest.raises(SystemExit):
        grade()
    assert not (out / "g1" / "grades.jsonl").exists()


class FakeTraceAX:
    """The OTLP exporter and `ax spans export --trace-id` of one in-memory AX project."""

    def __init__(self, drop=0):
        self.batches, self.rows, self.drop = [], [], drop

    def export(self, spans):
        self.batches.append(len(spans))
        for s in spans:
            self.rows.append({
                "name": s.name,
                "context": {"trace_id": format(s.context.trace_id, "032x"),
                            "span_id": format(s.context.span_id, "016x")},
                "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                "attributes": dict(s.attributes),
            })  # fmt: skip
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def run(self, argv, **kw):
        assert argv[:3] == ["ax", "spans", "export"] and "--trace-id" in argv
        assert not any(k.startswith(("ARIZE_", "ANTHROPIC_")) for k in kw["env"])
        trace_id = argv[argv.index("--trace-id") + 1]
        rows = [r for r in self.rows if r["context"]["trace_id"] == trace_id]
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows[self.drop :]))


def count_provider_calls(monkeypatch) -> list:
    calls, original = [], cli.stub_transport

    def counting(case):
        transport = original(case)
        handler = transport.handler
        transport.handler = lambda request: calls.append(1) or handler(request)
        return transport

    monkeypatch.setattr(cli, "stub_transport", counting)
    return calls


def export_run(ax, cases=("G16", "G8")):
    """`run --export` as a new process would do it: fresh in-memory exporter, fakes only."""
    args = SimpleNamespace(run_label="cap", provider="stub", repeats=1, export=True,
                           cases=list(cases))  # fmt: skip
    return cli.run(args, exporter=InMemorySpanExporter(), remote=ax, ax_run=ax.run)


@pytest.mark.parametrize("resume", ["all_cached", "partial_cache"])
def test_export_replays_persisted_spans_for_every_recorded_trace(out, monkeypatch, resume):
    """Before the fix both exited 0: all-cached sent 0 spans, partial-cache 1 of 2 traces."""
    calls = count_provider_calls(monkeypatch)
    memory = InMemorySpanExporter()
    first = SimpleNamespace(run_label="cap", provider="stub", repeats=1, export=False,
                            cases=["G16", "G8"])  # fmt: skip
    if resume == "partial_cache":  # the capture process dies after its first case
        real, seen = cli._run_case, []

        def crash(*a, **k):
            if seen:
                raise KeyboardInterrupt
            seen.append(1)
            return real(*a, **k)

        monkeypatch.setattr(cli, "_run_case", crash)
        with pytest.raises(KeyboardInterrupt):
            cli.run(first, exporter=memory)
        monkeypatch.setattr(cli, "_run_case", real)
    else:
        assert cli.run(first, exporter=memory) == 0
    captured = len(calls)

    ax = FakeTraceAX()
    assert export_run(ax) == 0
    runs = rows(out / "cap" / "runs.jsonl")
    recorded = {t["trace_id"] for r in runs for t in r["turns"]}
    assert len(recorded) == 3 and recorded == {r["context"]["trace_id"] for r in ax.rows}
    assert sum(ax.batches) == sum(t["span_count"] for r in runs for t in r["turns"])
    resumed = len(calls) - captured
    assert resumed == (0 if resume == "all_cached" else 4)  # only G8 ran, G16 was not rerun

    # The replayed spans encode to the same OTLP bytes as the spans tracing emitted.
    records = [json.loads(x) for x in (out / "cap" / "spans.jsonl").read_text().splitlines()]
    first_trace = records[0]["trace_id"]
    original = [s for s in memory.get_finished_spans()
                if format(s.context.trace_id, "032x") == first_trace]  # fmt: skip
    replayed = cli.replay_spans(records[0])
    assert encode_spans(replayed).SerializeToString() == encode_spans(original).SerializeToString()

    again = FakeTraceAX()
    again.rows = ax.rows
    assert export_run(again) == 0 and again.batches == []  # verified traces are not resent
    assert len(calls) - captured == resumed  # a retried export never calls the agent


def _blocked(*a, **k):
    return privacy.SafeTurn("sanitiser_error", None, None, "SanitiserTimeout")


@pytest.mark.parametrize(
    "gap",
    ["missing_payload", "missing_readback", "partial_readback", "privacy_blocked",
     "metadata_only", "capture_v1", "no_traces"],
)  # fmt: skip
def test_export_without_full_usable_coverage_fails_closed(out, monkeypatch, gap, capsys):
    with monkeypatch.context() as m:  # conditions that only hold while capturing
        if gap == "privacy_blocked":
            m.setattr(privacy, "process_turn", _blocked)
        if gap == "metadata_only":  # an errored turn has no reply to show
            m.setattr(cli, "MAX_LLM_CALLS", 0)
        if gap == "no_traces":  # an empty expected set must never count as success
            m.setattr(cli, "plan", lambda *a, **k: [])
        capture(cases=["G16"])
    cap = out / "cap"
    if gap == "missing_payload":
        (cap / "spans.jsonl").unlink()
    if gap == "capture_v1":  # a validly sealed capture written before spans were persisted
        m = json.loads((cap / "capture.json").read_text())
        m = cli._seal({**{k: v for k, v in m.items() if k != "capture_sha256"},
                       "schema": "capture.v1"}, "capture_sha256")  # fmt: skip
        (cap / "capture.json").write_text(json.dumps(m))
        for line in (cap / "runs.jsonl").read_text().splitlines():
            row = {k: v for k, v in json.loads(line).items() if k != "row_sha256"}
            row["capture_sha256"] = m["capture_sha256"]
            (cap / "runs.jsonl").write_text(
                json.dumps({**row, "row_sha256": cli._sha(cli._canon(row))}) + "\n"
            )
    ax = FakeTraceAX(drop={"partial_readback": 1}.get(gap, 0))
    if gap == "missing_readback":
        ax.run = lambda argv, **kw: SimpleNamespace(returncode=0, stdout="[]")
    rc = cli.export(cap, remote=ax, run=ax.run, attempts=1, wait_s=0)
    assert rc == 3
    text = capsys.readouterr()
    reason = {
        "missing_payload": "payload missing",
        "missing_readback": "not verified by readback",
        "partial_readback": "not verified by readback",
        "privacy_blocked": "privacy sanitiser_error",
        "metadata_only": "metadata only",
        "capture_v1": "has no persisted spans",
        "no_traces": "no recorded traces",
    }[gap]
    assert reason in text.out + text.err
    if gap in ("missing_payload", "privacy_blocked", "capture_v1", "no_traces"):
        assert ax.batches == []  # nothing that is unusable or unprovable is sent


def test_runaway_tool_loop_is_bounded_and_followup_is_accounted(out, monkeypatch):
    def always_tool(case):
        def handle(request):
            body = {
                "id": "msg_loop", "type": "message", "role": "assistant", "model": "stub",
                "content": [{"type": "tool_use", "id": "toolu_loop", "name": "search_hotels",
                             "input": {"city": "Miami", "check_in": "2026-08-07",
                                       "check_out": "2026-08-09"}}],
                "stop_reason": "tool_use", "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }  # fmt: skip
            return httpx.Response(200, json=body)

        return httpx.MockTransport(handle)

    monkeypatch.setattr(cli, "stub_transport", always_tool)
    assert capture(cases=["G8"]) == 0
    turns = rows(out / "cap" / "runs.jsonl")[0]["turns"]
    assert [(t["status"], t["cause"]) for t in turns] == [
        ("error", "llm_call_cap"),
        ("skipped", "previous_turn_failed"),
    ]
    grade()
    assert {g["label"] for g in rows(out / "g1" / "grades.jsonl")} == {"UNKNOWN"}


NAME = ax_evals.eval_name("ab" * 32)


def test_eval_frame_passes_the_sdks_own_validators():
    from arize.spans.validation.evals import evals_validation as ev

    verdicts = [
        grounding.Verdict("FAIL", [], "price_availability_v1 FAIL: FAIL:wrong_direction", 0.0),
        grounding.Verdict("UNKNOWN", [], "price_availability_v1 UNKNOWN: extraction_error", None),
    ]  # fmt: skip
    spans = ["0" * 16, "a" * 16]
    frame = ax_evals.eval_frame(
        [ax_evals.eval_row(s, v, NAME) for s, v in zip(spans, verdicts, strict=True)], NAME
    )
    assert list(frame.columns) == ax_evals.columns(NAME)
    assert NAME == "price_availability_v1_abababababab"
    assert ev.validate_argument_types(evals_dataframe=frame, project_name="p") == []
    assert ev.validate_dataframe_form(evals_dataframe=frame) == []
    assert ev.validate_values(evals_dataframe=frame, project_name="p") == []
    for bad in ("price_availability_v1", "price_availability_v1_ABABABABABAB", "x_abababababab"):
        with pytest.raises(ValueError):
            ax_evals.columns(bad)


def test_metric_id_is_kept_while_free_text_is_still_redacted(out, monkeypatch):
    v = grounding.Verdict(
        "PASS", [], f"price_availability_v1 PASS: sent to {CANARY} token {TOKEN}", 1.0
    )
    row = ax_evals.eval_row("b" * 16, v, NAME)
    assert row["explanation"].startswith(f"{NAME} pass: ")
    assert CANARY not in row["explanation"] and TOKEN not in row["explanation"]
    # In stored grade rows the evaluator ID used to become <PERSON>.
    capture(cases=["G16"])
    grade()
    stored = rows(out / "g1" / "grades.jsonl")[0]
    assert stored["evaluator"] == "price_availability_v1"
    assert stored["eval_name"].startswith("price_availability_v1_")
    assert "<PERSON>" not in json.dumps(stored)

    def broken(payload, **kw):
        raise privacy.PrivacyError("SanitiserTimeout")

    monkeypatch.setattr(privacy, "sanitise_payload", broken)
    row = ax_evals.eval_row("b" * 16, v, NAME)
    assert (row["label"], row["score"]) == ("unknown", None)
    assert CANARY not in row["explanation"] and row["explanation"].startswith(NAME)


class FakeAX:
    """An in-memory AX: update_evaluations stores what the frame says, `ax spans export`
    returns what was stored, optionally altered to model a mismatching store."""

    def __init__(self, fail=False, alter=None):
        self.calls, self.fail, self.alter, self.store = [], fail, alter, {}
        self.spans = self

    def update_evaluations(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise ConnectionError("down")
        frame = kwargs["dataframe"]
        name = frame.columns[1][len("eval.") : -len(".label")]
        for _, r in frame.iterrows():
            score = r[f"eval.{name}.score"]
            self.store[r["context.span_id"]] = {
                "name": name,
                "label": r[f"eval.{name}.label"],
                "score": None if math.isnan(score) else float(score),
                "explanation": r[f"eval.{name}.explanation"],
            }
        return {"ok": True}

    def run(self, argv, **kw):
        assert not any(k.startswith(("ARIZE_", "ANTHROPIC_")) for k in kw["env"])
        span_id = argv[argv.index("--span-id") + 1]
        stored = dict(self.store.get(span_id) or {})
        if stored and self.alter:
            stored.update(self.alter)
        body = [{"context": {"span_id": span_id}, "evaluations": [stored] if stored else []}]
        return SimpleNamespace(returncode=0, stdout=json.dumps(body))


def test_log_and_readback_prove_storage_under_versioned_name_and_never_rerun(out, monkeypatch):
    capture(cases=["G16"])
    grade()
    name = json.loads((out / "g1" / "grade.json").read_text())["eval_name"]
    args = SimpleNamespace(run_label="g1", dry_run=False)
    no_agent_calls(monkeypatch)
    original = ax_evals.readback
    monkeypatch.setattr(
        ax_evals, "readback", lambda r, **kw: original(r, **{**kw, "attempts": 2, "wait_s": 0})
    )

    down = FakeAX(fail=True)
    assert cli.log_ax(args, client=down, run=down.run) == 3  # recorded, no raise

    wrong = FakeAX(alter={"label": "pass"})
    assert cli.log_ax(args, client=wrong, run=wrong.run) == 3  # an ack is not proof

    ok = FakeAX()
    assert cli.log_ax(args, client=ok, run=ok.run) == 0
    sent = ok.calls[0]
    assert sent["force_http"] is True and sent["project_name"] == "travel-agent-probe"
    assert list(sent["dataframe"].columns) == ax_evals.columns(name)
    stored = next(iter(ok.store.values()))
    assert stored["name"] == name and stored["label"] == "fail"
    assert stored["explanation"].startswith(f"{name} fail: ")
    log = rows(out / "g1" / "ax_log.jsonl")
    assert log[-1]["verified"] and log[-1]["eval_name"] == name

    again = FakeAX()
    assert cli.log_ax(args, client=again, run=again.run) == 0
    assert again.calls == []  # verified rows are not sent again


def test_grade_ax_rows_use_the_producer_repeat_1(out):
    """CONTROL: a fake `ax` export, no AX or model call. One trace per turn of one repeat."""
    root = {"context": {"span_id": "a" * 16}, "attributes": {"output.value": "CONTROL"}}
    spans = [{"name": "agent.turn", "kind": "CHAIN", "start_time": "1", **root}]
    fake_ax = lambda argv, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(spans))  # noqa: E731
    args = SimpleNamespace(case="G16", trace_id=["b" * 32], run_label="ax", extractor="stub")
    assert cli.grade_ax(args, extract=cli.stub_extract, run=fake_ax) == 0
    assert [(r["repeat"], r["turn_index"]) for r in rows(out / "ax" / "grades.jsonl")] == [(1, 0)]


def test_cached_replay_regrades_saved_extractions_with_zero_calls(out, monkeypatch):
    capture()
    as_opus = lambda reply, users, *_: dataclasses.replace(  # noqa: E731
        cli.stub_extract(reply, users), model=grounding.EXTRACTOR["model"]
    )
    cli.grade(SimpleNamespace(from_run="cap", run_label="src", extractor="opus"), extract=as_opus)
    no_agent_calls(monkeypatch)
    sealed = tree_sha(out / "src")

    def replay(label, source="src"):
        return cli.grade(SimpleNamespace(from_run="cap", run_label=label, extractor="opus",
                                         extractions_from=source))  # fmt: skip

    assert replay("re") == 0 and tree_sha(out / "src") == sealed
    src, got = rows(out / "src" / "grades.jsonl"), rows(out / "re" / "grades.jsonl")
    assert [(r["label"], r["findings"]) for r in got] == [(r["label"], r["findings"]) for r in src]
    assert all(r["extraction"]["usage"] is None for r in got)  # old spend is not new spend
    manifest = json.loads((out / "re" / "grade.json").read_text())
    provenance = manifest["source"]["extractions"]
    assert manifest["extractor"] == "cached" and provenance["operator_provider_calls"] == 0

    shutil.copytree(out / "src", out / "short")
    (out / "short" / "grades.jsonl").write_text("".join(
        json.dumps(r) + "\n" for r in src[:-1]))  # fmt: skip
    with pytest.raises(SystemExit, match="exactly the capture turns"):
        replay("bad1", "short")
    monkeypatch.setattr(grounding, "EXTRACTOR_PROMPT", grounding.EXTRACTOR_PROMPT + " ")
    with pytest.raises(SystemExit, match="prompt_sha256"):
        replay("bad2")
    assert not (out / "bad1").exists() and not (out / "bad2").exists()


def test_grade_row_keeps_typed_metadata_and_still_redacts_free_text():
    """Repro: NER turned model claude-opus-5-5 into <PERSON>-opus-5-5 and output_tokens 1640
    into <PHONE_NUMBER>. Typed fields are validated instead, free text is still redacted."""
    case = next(c for c in cli.oracle.CASES["cases"] if c["case_id"] == "G16")
    reply = "Hotel Lumière is available at $385 per night."
    manifest = {"eval_name": "price_availability_v1_" + "0" * 12,
                "judge": {"contract_sha256": "0" * 64}}  # fmt: skip
    key = {"case_id": "G16", "repeat": 1, "turn_index": 0, "trace_id": "0" * 32,
           "span_id": "0" * 16}  # fmt: skip
    usage = {"input_tokens": 3822, "output_tokens": 1640, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0}  # fmt: skip

    def good(r, users, *_):
        e = cli.stub_extract(r, users)
        e.model, e.usage = "claude-opus-5-5", usage
        return e

    def hostile(r, users, *_):  # free-text canary, untrusted model string, non-integer usage
        bad = {**usage, "cache_read_input_tokens": "Jane Doe", "cache_creation_input_tokens": True}
        return cli.grounding.Extraction(
            "invalid",
            data={"note": "mail jane.doe@example.com"},
            errors=["schema"],
            model="Jane Doe sk-ant-x",
            usage=bad,
        )

    observation = {"reply": reply, "tool_calls": []}
    row = cli._grade_row(key, manifest, observation, case["turns"], good, "ok")
    assert (row["label"], row["coverage_complete"], row["record_schema"]) == (
        "PASS", True, "grade_record.v2")  # fmt: skip
    assert row["extraction"]["model"] == "claude-opus-5-5" and row["extraction"]["usage"] == usage

    row = cli._grade_row(key, manifest, observation, case["turns"], hostile, "ok")
    assert (row["label"], row["coverage_complete"]) == ("UNKNOWN", False)
    assert "jane.doe@example.com" not in json.dumps(row) and "sk-ant" not in json.dumps(row)
    assert row["extraction"]["model"] == "other"
    assert row["extraction"]["usage"] == {**usage, "cache_read_input_tokens": None,
                                          "cache_creation_input_tokens": None}  # fmt: skip

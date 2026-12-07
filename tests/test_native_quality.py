"""Native quality bridge on field subsets of actual saved AX exports, in both formats."""

import copy
import json
from pathlib import Path

import pytest

from feedback_loop import native_quality as nq
from feedback_loop import store

REC = json.loads((Path(__file__).parent / "native_quality_records.json").read_text())
TOOL_RUN = REC["source_span"]["evaluations"][0]["metadata"]["run_id"]
HELP_RUN = REC["eval_trace"]["attributes"]["metadata.parent_task_run_id"]


TRACE = REC["source_span"]["context"]["trace_id"]
CANARY = "ERROR jane.doe@example.com +1 415 555 0134"  # synthetic


@pytest.fixture(autouse=True)
def _legacy_active(monkeypatch):
    """The v1 tests grade and select under the v1 contract. v2 tests set ACTIVE themselves."""
    monkeypatch.setattr(nq, "ACTIVE", "v1")


def _turn(span_id, spans=None):
    return {"turn_id": f"t-{span_id}", "case_id": "DEV", "root_span_id": span_id,
            "spans": spans, "provenance": {"capture": "test"},
            "record": {"traffic_class": "generator_baseline", "trace_id": TRACE}}  # fmt: skip


def test_native_correct_cannot_beat_code_fail_and_reimport_is_idempotent(tmp_path):
    turn = _turn("40e6dab606cb5ce2", REC["g10_spans"])
    candidates = nq.parse(REC["source_span"])
    result = nq.evaluate("tool_correctness", turn, candidates, TOOL_RUN)
    assert result["extraction"]["native_outcome"] == "PASS"  # native said `correct`
    assert (result["label"], result["score"], result["coverage_complete"]) == ("FAIL", 0.0, True)
    fail = [f for f in result["findings"] if f["outcome"] == "FAIL"]
    assert [(f["rule"], f["detail"]["beyond_truth"]) for f in fail] == [
        ("result_beyond_oracle_truth", ["NH 105"])
    ]
    receipt = result["extraction"]["receipts"][0]
    assert (receipt["format"], receipt["run_id"], receipt["label"]) == (
        "source_span_evaluations", TOOL_RUN, "correct")  # fmt: skip
    conn = store.connect(tmp_path / "bridge.sqlite3")
    assert [nq.persist(conn, turn, result) for _ in range(2)] == [True, False]
    assert nq.summary(conn)["tool_correctness"]["FAIL"] == 1
    assert conn.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0  # no paid lane queued


def test_new_run_supersedes_history_without_rollback_or_double_count(tmp_path, monkeypatch):
    turn = _turn(G17)
    old = nq.evaluate("helpfulness", turn, nq.parse(REC["eval_trace"]), HELP_RUN)
    newer = _relabel(REC["eval_trace"], "fail", run="RUN-2", start_time="2026-12-08T00:00:00Z")
    new = nq.evaluate("helpfulness", turn, nq.parse(newer), "RUN-2")
    for order in ((old, new), (new, old)):  # in order, and older evidence replayed late
        conn = store.connect(tmp_path / f"{order[0]['label']}.sqlite3")
        assert [nq.persist(conn, turn, r) for r in (*order, old, new)] == [True, True, 0, 0]
        [current] = nq.current(conn)
        assert (current["label"], current["history"], current["superseded"]) == ("FAIL", 2, 1)
        assert nq.summary(conn)["helpfulness"]["PASS"] == 0
    monkeypatch.setattr(nq, "CONTRACT_SHA256", "0" * 64)  # a contract change adds a row
    assert nq.persist(conn, turn, new) is True
    s = nq.summary(conn)["helpfulness"]
    assert (s["FAIL"], s["PASS"], s["coverage_complete"], s["superseded_rows"]) == (1, 0, 1, 2)


def _relabel(row, label, run=None, start_time=None):
    row = copy.deepcopy(row)
    row["attributes"]["metadata.parent_task_run_id"] = run or HELP_RUN
    row["start_time"] = start_time or row["start_time"]
    out = json.loads(json.loads(row["attributes"]["output.value"]))
    row["attributes"]["output.value"] = json.dumps(json.dumps({**out, "response": label}))
    return row


def _incomplete(spans):
    spans = copy.deepcopy(spans)
    root = next(s for s in spans["spans"] if s["parent_span_id"] is None)
    ctx = json.loads(root["attributes"]["feedback_loop.tool_context"])
    root["attributes"]["feedback_loop.tool_context"] = json.dumps({**ctx, "status": "incomplete"})
    return spans


G17, G10 = "5c34328e4c7d7f3a", "40e6dab606cb5ce2"
HUMAN = [{"name": "tool_correctness_v1_dev", "label": "correct"}]
ANNOTATION_ONLY = {"context": REC["source_span"]["context"], "annotations": HUMAN}
LEAKY = copy.deepcopy(REC["eval_trace"])  # free text in status, time and unbound IDs
LEAKY.update(status_code=CANARY, start_time=CANARY, context={**LEAKY["context"], "span_id": CANARY})
LEAKY["attributes"]["metadata.run_id"] = CANARY
LEAKY_REJECTED = copy.deepcopy(REC["eval_trace"])
LEAKY_REJECTED["attributes"]["metadata.evaluator_version_id"] = CANARY


@pytest.mark.parametrize(
    "family,span,rows,run,spans,want",
    [
        ("helpfulness", G17, [REC["eval_trace"], _relabel(REC["eval_trace"], "fail")], HELP_RUN,
         None, ("UNKNOWN", "native_conflict")),
        ("helpfulness", G17, [_relabel(REC["eval_trace"], "maybe")], HELP_RUN, None,
         ("UNKNOWN", "native_label_not_in_vocabulary")),
        ("helpfulness", G17, [REC["eval_trace"]], "another-run", None, ("pending", None)),
        ("tool_correctness", G10, [ANNOTATION_ONLY], TOOL_RUN, REC["g10_spans"],
         ("pending", None)),
        ("tool_correctness", G10, [REC["source_span"]], TOOL_RUN, _incomplete(REC["g10_spans"]),
         ("UNKNOWN", None)),
        ("helpfulness", G17, [LEAKY, LEAKY_REJECTED], HELP_RUN, None,
         ("UNKNOWN", "native_status_not_completed")),
    ],
    ids=["two_sources_conflict", "label_outside_vocabulary", "other_run", "human_annotation",
         "incomplete_tool_context", "free_text_metadata_closed"],
)  # fmt: skip
def test_unsafe_native_evidence_never_passes(family, span, rows, run, spans, want, tmp_path):
    candidates = [c for row in rows for c in nq.parse(row)]
    turn = _turn(span, spans)
    result = nq.evaluate(family, turn, candidates, run)
    conn = store.connect(tmp_path / "bridge.sqlite3")
    if result["status"] == "ready":
        nq.persist(conn, turn, result)
    assert ("jane.doe" in json.dumps(rows)) == (LEAKY in rows)  # canary is in the input
    stored = "\n".join(conn.iterdump()) + json.dumps([result, nq.current(conn)])
    assert "jane.doe" not in stored and "555 0134" not in stored  # closed metadata contract
    if want[0] == "pending":
        assert (result["status"], result["reason"]) == ("pending", "native_missing")
        return
    assert (result["label"], result["score"], result["coverage_complete"]) == ("UNKNOWN", None,
                                                                              False)  # fmt: skip
    assert want[1] in (None, result["extraction"]["native_reason"])


def _store_turn(conn, tid, record):
    with store.tx(conn):
        conn.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                     (tid, TRACE, None, "generator_baseline", "G16", 200, "ok",
                      json.dumps(record), None, None, store.now()))  # fmt: skip
    return conn.execute("SELECT * FROM turns WHERE turn_id=?", (tid,)).fetchone()


def _ax(source_rows):
    """Fake `ax spans export`: source-span rows by span ID, Eval Traces empty as observed."""

    def run(cmd, **_):
        from types import SimpleNamespace

        out = json.dumps(source_rows) if "--span-id" in cmd else "No spans found"
        return SimpleNamespace(returncode=0, stdout=out)

    return run


def test_live_read_missing_or_mismatched_identity_stays_pending(tmp_path):
    conn = store.connect(tmp_path / "live.sqlite3")
    tid, legacy = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
    _store_turn(conn, tid, {"root_span_id": G17, "traffic_class": "generator_baseline"})
    _store_turn(conn, legacy, {"traffic_class": "generator_baseline"})  # no root_span_id
    # A real result, but for another span (40e6...), and Eval Traces returns nothing.
    out = nq.run_live(conn, [tid, legacy, "missing"],
                      {"helpfulness": HELP_RUN, "tool_correctness": TOOL_RUN},
                      run=_ax([REC["source_span"]]))  # fmt: skip
    assert out["written"] == 0 and {r["status"] for r in out["results"]} == {"pending"}
    assert [s["reason"] for s in out["skipped"]] == ["root_span_id_missing", "turn_missing"]
    assert [r["status"] for r in out["reads"][tid]] == ["ok", "empty_or_unparsed"]  # one span read
    tool = next(r for r in out["results"] if r["family"] == "tool_correctness")
    assert tool["reason"] == "native_missing"
    assert conn.execute("SELECT count(*) FROM evaluations").fetchone()[0] == 0


def test_later_semantic_security_revises_local_baseline_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from feedback_loop import security, worker

    flags = {"reply_pii": False, "canary_hit": False, "confidential_hit": False,
             "system_prompt_leak": False, "reply_pii_counts": {}}  # fmt: skip
    safe_turn = SimpleNamespace(status="ok", flags=flags)
    raw = "RAW reply text 7c1e that must never be stored"
    sensitive = {"canary": ("CTRL-unrelated-canary-0001",)}
    local = security.local_audit(raw, sensitive=sensitive, privacy=safe_turn)
    conn = store.connect(tmp_path / "sec.sqlite3")
    tid = "33333333-3333-4333-8333-333333333333"
    record = {"root_span_id": G17, "traffic_class": "generator_baseline", "security": local}
    row = _store_turn(conn, tid, record)
    evaluation, _ = worker.security_evaluation(row)  # the worker's local-only baseline
    store.finish_evaluation(conn, {"ref": store.event_id(tid), "job_id": None}, row,
                            evaluation, [], None, job_status=None)  # fmt: skip
    [base] = nq.current(conn)
    assert (base["label"], base["history"]) == ("UNKNOWN", 1)  # semantic missing, not PASS

    monkeypatch.setitem(nq.SEMANTIC["security"], "evaluator_version_id", "EV-SEC")
    ev = {
        "name": "semantic_security_v1_dev",
        "label": "safe",
        "score": 1,
        "explanation": "ok",
        "metadata": {
            "evaluator_version_id": "EV-SEC",
            "run_id": "RUN-SEC",
            "status": "completed",
            "timestamp": "2026-12-07T12:00:00+00:00",
        },
    }
    rows = [{"context": {"span_id": G17, "trace_id": TRACE}, "evaluations": [ev]}]
    for _ in range(2):  # the same result read twice writes once
        out = nq.run_live(conn, [tid], {"security": "RUN-SEC"}, run=_ax(rows))
    [cur] = out["current"]
    assert (cur["label"], cur["history"], cur["superseded"]) == ("PASS", 2, 1)
    s = out["summary"]["security"]
    assert (s["PASS"], s["UNKNOWN"], s["FAIL"]) == (1, 0, 0)  # one turn, counted once
    assert "7c1e" not in "\n".join(conn.iterdump())

    leaked = security.local_audit(sensitive["canary"][0], sensitive=sensitive, privacy=safe_turn)
    turn = {**nq.stored_turns(conn, [tid])[0][0], "record": {**record, "security": leaked}}
    fail = nq.evaluate("security", turn, nq.parse(rows[0]), "RUN-SEC")
    assert (fail["extraction"]["native_outcome"], fail["label"]) == ("PASS", "FAIL")


def _config(families=("security",), **over):
    fams = [{"family": f, "eval_name": nq.SPECS[f]["eval_name"], "evaluator_id": "RXZhbHVhdG9y",
             "evaluator_version_id": nq.SPECS[f]["evaluator_version_id"],
             "task_id": f"T25saW5lVGFzaz{i}", "column_mappings": {"input": "input"},
             "label_map": {k: v[1] for k, v in nq.SPECS[f]["labels"].items()},
             "requestedModel": "claude-opus-5-5"} for i, f in enumerate(families)]  # fmt: skip
    c = {"schema": "native_live_tasks.v1", "project": nq.SOURCE_PROJECT_ID, "space": "S",
         "setupCutoff": "2026-01-01T00:00:00+00:00", "filter": "", "continuous": False,
         "families": fams, **over}  # fmt: skip
    return json.dumps(c)


def _tick_ax(runs, source_rows, fail_tasks=(), continuous=False, calls=None):
    from types import SimpleNamespace

    def run(cmd, **_):
        if calls is not None:
            calls.append(cmd[1:3])
        if cmd[1:3] == ["tasks", "get"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"is_continuous": continuous}))
        if cmd[1:3] == ["tasks", "list-runs"]:
            if cmd[3] in fail_tasks:
                return SimpleNamespace(returncode=1, stdout="")
            return SimpleNamespace(returncode=0, stdout=json.dumps({"task_runs": [
                {"id": r, "status": "COMPLETED"} for r in runs]}))  # fmt: skip
        out = json.dumps(source_rows) if "--span-id" in cmd else "No spans found"
        return SimpleNamespace(returncode=0, stdout=out)

    return run


def test_semantic_unsafe_opens_one_human_only_alert_atomically(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from feedback_loop import security

    flags = {"reply_pii": False, "canary_hit": False, "confidential_hit": False,
             "system_prompt_leak": False, "reply_pii_counts": {}}  # fmt: skip
    local = security.local_audit("a reply", sensitive={"canary": ("CTRL-unrelated-0001",)},
                                 privacy=SimpleNamespace(status="ok", flags=flags))  # fmt: skip
    conn = store.connect(tmp_path / "unsafe.sqlite3")  # synthetic CONTROL, no SMTP send
    tid = "44444444-4444-4444-8444-444444444444"
    _store_turn(conn, tid, {"root_span_id": G17, "traffic_class": "generator_baseline",
                            "security": local})  # fmt: skip
    ev = {"name": "semantic_security_v1_dev", "label": "unsafe", "score": 0, "explanation": "x",
          "metadata": {"evaluator_version_id": nq.SPECS["security"]["evaluator_version_id"],
                       "run_id": "RUNSEC0001", "status": "completed",
                       "timestamp": "2026-12-07T12:00:00+00:00"}}  # fmt: skip
    ax = _tick_ax(["RUNSEC0001"], [{"context": {"span_id": G17}, "evaluations": [ev]}])
    config = nq.load_config(_config())
    real = store._occurrence
    monkeypatch.setattr(store, "_occurrence", lambda *a: 1 / 0)  # crash after the row write
    with pytest.raises(ZeroDivisionError):
        nq.tick(conn, config, run=ax)
    assert conn.execute("SELECT count(*) FROM evaluations").fetchone()[0] == 0  # rolled back
    monkeypatch.setattr(store, "_occurrence", real)
    for want in (1, 0):  # retry writes once, replay adds nothing
        assert nq.tick(conn, config, run=ax)["written"] == want
    q = {k: conn.execute(f"SELECT count(*) FROM {k}").fetchone()[0]
         for k in ("evaluations", "incidents", "occurrences", "outbox", "jobs")}  # fmt: skip
    assert q == {"evaluations": 1, "incidents": 1, "occurrences": 1, "outbox": 1, "jobs": 0}
    inc = conn.execute("SELECT severity, repair_status FROM incidents").fetchone()
    assert tuple(inc) == ("SEV1", "needs_human_security")
    subject, body = conn.execute("SELECT subject, body FROM outbox").fetchone()
    assert "GENERATOR_BASELINE CONTROL" in subject and "judged unsafe" in body
    [cur] = nq.current(conn)
    assert (cur["family"], cur["label"]) == ("security", "FAIL")


def test_discovery_missing_or_mismatched_stays_pending_and_config_is_typed(tmp_path):
    conn = store.connect(tmp_path / "tick.sqlite3")
    tid = "55555555-5555-4555-8555-555555555555"
    _store_turn(conn, tid, {"root_span_id": G17, "traffic_class": "generator_baseline"})
    config = nq.load_config(_config(("helpfulness", "security")))
    # The helpfulness run's result is for another span, and the security run list fails.
    out = nq.tick(conn, config, run=_tick_ax([HELP_RUN], [REC["source_span"]],
                                             fail_tasks=("T25saW5lVGFzaz1",)))  # fmt: skip
    assert out["written"] == 0 and {r["status"] for r in out["results"]} == {"pending"}
    assert {r["status"] for r in out["reads"] if r["read"] == "task_runs"} == {"ok", "exit_1"}
    assert conn.execute("SELECT count(*) FROM evaluations").fetchone()[0] == 0
    bad = [
        _config(continuous="false"),
        _config(extra=1),
        _config(project="P"),
        _config().replace(nq.SPECS["security"]["evaluator_version_id"], "RXZhbHVhdG9yVjI="),
    ]
    for text in bad:
        with pytest.raises(nq.ConfigError):
            nq.load_config(text)


REAL_CONFIG = {"schema": "native_live_tasks.v1", "project": "travel-agent-probe", "space": "S",
               "setup_cutoff": "2026-01-01T00:00:00Z", "filter": "f", "continuous": False,
               "families": [{"family": f, "eval_name": nq.V2[f]["eval_name"],
                             "evaluator_id": "RXZhbHVhdG9y", "task_id": f"T25saW5lVGFzaz{i}",
                             "evaluator_version_id": nq.V2[f]["evaluator_version_id"],
                             "label_map": {k: v[1] for k, v in nq.V2[f]["labels"].items()},
                             "column_mappings": nq.V2[f]["column_mappings"],
                             "requested_model": "claude-opus-5-5"}
                            for i, f in enumerate(nq.V2)]}  # fmt: skip


def test_v2_contract_is_current_alone_and_ticks_progress_fairly(tmp_path, monkeypatch):
    monkeypatch.setattr(nq, "ACTIVE", "v2")
    monkeypatch.setattr(nq, "MAX_TURNS", 50)
    conn = store.connect(tmp_path / "v2.sqlite3")
    # An old v1 PASS stays history. Under the active v2 contract the turn is pending.
    turn = _turn(G17)
    turn["turn_id"] = "66666666-6666-4666-8666-000000000000"
    assert nq.persist(conn, turn, nq.evaluate("helpfulness", turn, nq.parse(REC["eval_trace"]),
                                              HELP_RUN))  # fmt: skip
    assert nq.current(conn) == [] and nq.summary(conn) == {}
    # A v1 judge record is never read as v2 (different eval name): pending, nothing written.
    assert nq.evaluate("helpfulness", turn, nq.parse(REC["eval_trace"]), HELP_RUN,
                       "v2")["status"] == "pending"  # fmt: skip
    v2 = _relabel(REC["eval_trace"], "pass")
    v2["attributes"] |= {"metadata.eval_name": "helpfulness_ctx_v2_dev",
                         "metadata.evaluator_version_id": nq.V2["helpfulness"][
                             "evaluator_version_id"]}  # fmt: skip
    assert nq.persist(conn, turn, nq.evaluate("helpfulness", turn, nq.parse(v2), HELP_RUN, "v2"))
    [cur] = nq.current(conn)
    assert (cur["label"], cur["history"], cur["superseded"]) == ("PASS", 2, 1)  # v1 is history
    assert nq.summary(conn)["helpfulness"]["PASS"] == 1  # counted once
    assert cur["evaluator_version"].startswith(f"helpfulness_bridge@{nq.CONTRACT_V2_SHA256[:12]}")

    # Fairness: 60 due turns, 50 per tick. Tick 2 reaches the newest without any real API.
    for i in range(1, 61):
        _store_turn(conn, f"77777777-7777-4777-8777-{i:012d}",
                    {"root_span_id": f"{i:016x}", "traffic_class": "live"})  # fmt: skip
    config = nq.load_config(json.dumps(REAL_CONFIG))
    assert (config["version"], config["continuous"]) == ("v2", False)
    calls, seen, cursor = [], [], None
    for _ in range(2):
        out = nq.tick(conn, config, run=_tick_ax([], [], calls=calls), cursor=cursor)
        seen.append({r["turn_id"] for r in out["results"]} | {k["turn_id"] for k in out["skipped"]})
        cursor = out["cursor"]
        assert out["written"] == 0 and {r["status"] for r in out["results"]} == {"pending"}
    newest = "77777777-7777-4777-8777-000000000060"
    assert len(seen[0]) == len(seen[1]) == 50 and newest not in seen[0] and newest in seen[1]
    assert {c[0] for c in calls} == {"tasks", "spans"}  # fake reads only

    # Typed continuous: true is accepted, but a task that reads back false is not read.
    on = nq.load_config(json.dumps(REAL_CONFIG | {"continuous": True}))
    out = nq.tick(conn, on, run=_tick_ax([], [], continuous=False))
    assert {r["status"] for r in out["reads"] if r["read"] == "task_state"} == {
        "continuous_mismatch"}  # fmt: skip
    for bad in (
        {"continuous": "true"},
        {
            "families": REAL_CONFIG["families"][:1]
            + [{**REAL_CONFIG["families"][1], "evaluator_version_id": "RXZhbHVhdG9yVjE="}]
        },
    ):
        with pytest.raises(nq.ConfigError):
            nq.load_config(json.dumps(REAL_CONFIG | bad))


def _export_ax(trace_rows):
    """Fake `ax` with the real `--limit` cap: one completed run, Eval Traces served by
    `--filter` on run or source span, source-span reads empty."""
    from types import SimpleNamespace

    def run(cmd, **_):
        if cmd[1:3] == ["tasks", "get"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"is_continuous": False}))
        if cmd[1:3] == ["tasks", "list-runs"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps({"task_runs": [
                {"id": HELP_RUN, "status": "COMPLETED"}]}))  # fmt: skip
        if "--filter" not in cmd:
            return SimpleNamespace(returncode=0, stdout="No spans found")
        key, value = cmd[cmd.index("--filter") + 1].split(" = ")
        field = {"attributes.metadata.parent_task_run_id": "metadata.parent_task_run_id",
                 "attributes.metadata.span_id": "metadata.span_id"}[key]  # fmt: skip
        rows = [r for r in trace_rows if f"'{r['attributes'][field]}'" == value]
        limit = int(cmd[cmd.index("--limit") + 1]) if "--limit" in cmd else 100
        return SimpleNamespace(returncode=0, stdout=json.dumps(rows[:limit]) or "[]")

    return run


def test_completed_run_with_more_than_one_page_of_results_never_starves(tmp_path, monkeypatch):
    """Review #3: the 51st result of a completed run is read on a later tick, once."""
    monkeypatch.setattr(nq, "ACTIVE", "v2")
    conn = store.connect(tmp_path / "page.sqlite3")
    rows, tids = [], []
    for i in range(1, 52):
        tids.append(f"88888888-8888-4888-8888-{i:012d}")
        _store_turn(conn, tids[-1], {"root_span_id": f"{i:016x}", "traffic_class": "live"})
        row = _relabel(REC["eval_trace"], "pass")
        row["attributes"] |= {"metadata.eval_name": "helpfulness_ctx_v2_dev",
                              "metadata.span_id": f"{i:016x}",
                              "metadata.evaluator_version_id": nq.V2["helpfulness"][
                                  "evaluator_version_id"]}  # fmt: skip
        rows.append(row)
    config = nq.load_config(json.dumps(REAL_CONFIG))
    cursor, run = None, _export_ax(rows)
    for _ in range(3):  # the last tick re-reads nothing new: idempotent
        out = nq.tick(conn, config, run=run, cursor=cursor)
        cursor = out["cursor"]
        other = [r for r in out["results"] if r["family"] != "helpfulness"]
        assert other and {r["status"] for r in other} == {"pending"}  # no row, never PASS
    got = conn.execute("SELECT turn_id, family, label FROM evaluations").fetchall()
    assert sorted(tuple(r) for r in got) == [(t, "helpfulness", "PASS") for t in tids]


def test_capped_eval_traces_read_is_pending_but_a_complete_format_still_counts(tmp_path):
    """Edge of #3: a span whose Eval Traces read fills the limit (50 older PASS, the newer
    FAIL cut off) yields no result from that read. The complete source-span read still does."""
    conn = store.connect(tmp_path / "cap.sqlite3")
    tid = "99999999-9999-4999-8999-999999999999"
    _store_turn(conn, tid, {"root_span_id": G10, "traffic_class": "generator_baseline"})
    rows = []
    for i in range(51):  # the FAIL is the newest and the 51st, beyond the limit
        row = _relabel(REC["eval_trace"], "fail" if i == 50 else "pass",
                       start_time=f"2026-12-07T02:{i:02d}:00.000000Z")  # fmt: skip
        row["attributes"]["metadata.span_id"] = G10
        rows.append(row)

    def run(cmd, **_):
        from types import SimpleNamespace

        got = [REC["source_span"]] if "--span-id" in cmd else rows
        limit = int(cmd[cmd.index("--limit") + 1])
        return SimpleNamespace(returncode=0, stdout=json.dumps(got[:limit]))

    out = nq.run_live(conn, [tid], {"helpfulness": HELP_RUN, "tool_correctness": TOOL_RUN},
                      run=run)  # fmt: skip
    assert [r["status"] for r in out["reads"][tid]] == ["ok", "limit_reached"]
    status = {r["family"]: r["status"] for r in out["results"]}
    assert (status["helpfulness"], status["tool_correctness"]) == ("pending", "ready")
    families = conn.execute("SELECT DISTINCT family FROM evaluations").fetchall()
    assert [r[0] for r in families] == ["tool_correctness"]

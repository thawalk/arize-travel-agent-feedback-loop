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

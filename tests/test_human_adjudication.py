import copy

import pytest

from feedback_loop import human_adjudication as ha

Q_TOTAL = next(q for q, t in ha.QUESTIONS.items() if t["rule"] == "unverifiable_total")
REPLY = "Price difference is $4."
SPAN = "129dbb1d6b7f7db4"
TURN = {"case_id": "G12", "repeat": 3, "turn_index": 0, "turn_id": "t", "trace_id": "tr",
        "record_sha256": "a" * 64, "row_sha256": "b" * 64, "reply": REPLY}  # fmt: skip
CAPTURE = {"turns": {SPAN: TURN}}
PACKET = {"A1": {"span": SPAN, "record_sha256": "a" * 64, "reply_sha256": ha.sha256(REPLY),
                 "earlier": None, "question": Q_TOTAL}}  # fmt: skip
ROW = {"case_id": "G12", "repeat": 3, "turn_index": 0, "trace_id": "tr", "span_id": SPAN,
       "label": "FAIL", "score": 0.0, "coverage_complete": False,
       "findings": [{"rule": "wrong_direction", "outcome": "FAIL", "entity": "UA 2045",
                     "detail": None, "source": "tool_result"},
                    {"rule": "unverifiable_total", "outcome": "UNKNOWN", "entity": None,
                     "detail": 4, "source": None}]}  # fmt: skip


def item(verdict="PASS", reviewers=("U1", None)):
    values = verdict if isinstance(verdict, tuple) else (verdict, verdict)
    occ = [{"status": "answered", "value": v, "reviewer_id": r}
           for v, r in zip(values, reviewers, strict=True)]  # fmt: skip
    return {"item": "A1", "source_span_id": SPAN, "source_trace_id": "tr",
            "assigned_users": [{"reviewer_id": "U1", "completion_status": "COMPLETED"}],
            "fields": {ha.VERDICT_FIELD: {"occurrences": occ}}}  # fmt: skip


def test_scoped_pass_keeps_certain_fail_and_recomputes_coverage():
    row = copy.deepcopy(ROW)
    new, effect = ha.apply(row, ha.bind("A1", item(), PACKET, CAPTURE), {})
    assert row == ROW  # input untouched
    assert new["label"] == "FAIL" and new["score"] == 0.0
    assert new["findings"][0] == ROW["findings"][0]
    assert new["findings"][1]["outcome"] == "INFO"
    assert new["findings"][1]["superseded_finding"] == ROW["findings"][1]
    assert new["human_adjudication"]["retained_fail_rules"] == ["wrong_direction"]
    assert new["coverage_complete"] is True and effect["status"] == "applied"
    assert new["detail"].startswith("FAIL after scoped human_adjudication of unverifiable_total")
    assert "UNKNOWN" not in new["detail"] and "FAIL:wrong_direction[UA 2045]" in new["detail"]


@pytest.mark.parametrize(
    "export, packet, why",
    [
        (item(("PASS", "FAIL")), PACKET, "colliding_duplicates"),
        (item(reviewers=(None, None)), PACKET, "no_true_reviewer"),
        (item("NOT_APPLICABLE"), PACKET, "verdict_not_closed"),
        (item(), {"A1": {**PACKET["A1"], "record_sha256": "c" * 64}}, "record_sha256_mismatch"),
    ],
)
def test_bad_bindings_are_refused(export, packet, why):
    with pytest.raises(ha.Refused, match=why):
        ha.bind("A1", export, packet, CAPTURE)


def test_human_unknown_changes_nothing():
    new, effect = ha.apply(ROW, ha.bind("A1", item("UNKNOWN"), PACKET, CAPTURE), {})
    assert new is ROW and effect["status"] == "unresolved:human_unknown"


def trip_row(status="ok", totals=1, extra=None):
    findings = [{"rule": "ambiguous_reference", "outcome": "UNKNOWN", "entity": None,
                 "detail": "flight", "source": None},
                {"rule": "unverifiable_total", "outcome": "UNKNOWN", "entity": None,
                 "detail": 725, "source": None}, *([extra] if extra else [])]  # fmt: skip
    total = {"amount": 725, "currency": "USD", "approximate": True, "quote": "around $725",
             "components": []}  # fmt: skip
    label = "FAIL" if extra and extra["outcome"] == "FAIL" else "UNKNOWN"
    extraction = {"status": status, "data": {"combined_totals": [total] * totals}}
    return {**ROW, "case_id": "G8", "turn_index": 1, "label": label, "findings": findings,
            "extraction": extraction}  # fmt: skip


TRIP = {"item": "A2", "annotation_record_id": "r", "reviewer_id": "U1", "verdict": "PASS",
        "referenced_flight": {"canonical": "B61029", "raw_sha256": None}, "notes_sha256": None,
        "question_sha256": "q", "rule": "ambiguous_reference", "covers_total": True,
        "turn": {**{k: TURN[k] for k in ("case_id", "repeat", "turn_index", "trace_id")},
                 "case_id": "G8", "turn_index": 1, "record_sha256": "a" * 64},
        "span_id": SPAN}  # fmt: skip
OTHER_UNKNOWN = {"rule": "no_truth_for_claim", "outcome": "UNKNOWN", "entity": "X",
                 "detail": "stay length", "source": None}  # fmt: skip
CERTAIN_FAIL = {"rule": "entity_not_in_data", "outcome": "FAIL", "entity": "JetBlue",
                "detail": "combined total", "source": None}  # fmt: skip


@pytest.mark.parametrize(
    "row, label, complete, status",
    [
        (trip_row(), "PASS", True, "applied"),  # both UNKNOWNs are the same asked-about total
        (trip_row(extra=OTHER_UNKNOWN), "UNKNOWN", False, "unresolved:label_needs_grader"),
        (trip_row(totals=2), "UNKNOWN", False, "unresolved:label_needs_grader"),
        (trip_row("invalid"), "UNKNOWN", False, "unresolved:extraction_not_ok"),
        (trip_row(extra=CERTAIN_FAIL), "FAIL", True, "applied"),
    ],
)
def test_trip_total_answer_covers_only_its_own_total(row, label, complete, status):
    new, effect = ha.apply(row, TRIP, {})
    assert (new["label"], new["coverage_complete"] is True, effect["status"]) == (
        label,
        complete,
        status,
    )
    if status.startswith("unresolved"):
        assert new is row  # a PASS answer on an UNKNOWN row it does not fully cover: no change
    else:
        assert new["extraction"] == row["extraction"]  # raw components stay as the model wrote
        assert [f["outcome"] for f in new["findings"][:2]] == ["INFO", "INFO"]

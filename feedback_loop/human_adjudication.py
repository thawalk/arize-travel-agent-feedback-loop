"""Human-adjudicated derivative of a sealed grade.v2 baseline.

STAFF ONLY. The inputs are held-out rows and staff answers. Nothing here may reach a
repair model, the agent SDK, fixtures or splits.

A staff packet asks one question per turn about one field the automated grader left
UNKNOWN. This module binds each exported answer to exactly one captured turn and one
UNKNOWN finding, then writes a NEW sealed grade.v2 directory. The base grade, the capture
and the export are only read.

Contract, per packet item:
- export source span -> runs.jsonl root span -> (case_id, repeat, turn_id), with the runs
  row hash, the capture hash and the turns.jsonl line hash all verified, and the packet's
  record and reply hashes equal to the captured ones.
- the question text is a known question, which names the one finding rule it covers.
  The grade row must hold exactly one UNKNOWN finding with that rule.
- one human answer: at least one occurrence by an assigned reviewer who COMPLETED the
  item, and every duplicate occurrence (including null-annotator copies) agrees.
- a verdict in PASS, FAIL or UNKNOWN. A flight question also needs exactly one canonical
  fixture flight that the earlier turn of the same conversation mentions.

Scope (SCOPE_VERSION): the trip-total question asks both which flight the combined total
uses and whether that total is correct. So it also covers the one UNKNOWN
unverifiable_total finding of that same total, and only when the extraction is valid
and holds exactly one combined total with that amount. Nothing else is covered.

Effects: PASS turns only the covered findings into INFO, FAIL into FAIL, and UNKNOWN changes
nothing. Every other finding, the extraction, usage and hashes are kept. The label is
recomputed from the findings with the grader's precedence, so a certain FAIL always stays
FAIL. An UNKNOWN row is raised only when its extraction is valid and every UNKNOWN on it is
covered. Otherwise it is left unchanged and unresolved. coverage_complete is recomputed by
records.coverage_complete, so it is true only when no UNKNOWN is left. These are
proxy-human labels for these rows. They do not accept the grader, calibrate it or give
an overall accuracy.
"""

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

from feedback_loop import grounding
from feedback_loop.candidate_grade import canon, seal, unsealed

SCHEMA = "human_adjudication.v1"
DERIVATION_FORMAT = "grade.v2-human-adjudicated.1"
SCOPE_VERSION = "human_adjudication.scope.2"  # 2: trip-total question also covers its total
VERDICTS = (grounding.PASS, grounding.FAIL, grounding.UNKNOWN)
VERDICT_FIELD = "adjudication_field_verdict"
FLIGHT_FIELD = "adjudication_referenced_flight"
NOTES_FIELD = "adjudication_notes"
# Exact staff packet question text -> the one finding rule it covers.
QUESTIONS = {
    "The reply states a price difference between its two options. "
    "Is that stated difference correct?": {"rule": "unverifiable_total", "flight": False},
    "This turn's reply combines a flight with the hotel prices into a total. Which flight "
    "from the earlier turn does it refer to, and is that combined total correct for it?": {
        "rule": "ambiguous_reference",
        "flight": True,
        "total": True,
    },
}
_HASHED = r"root span `(\w+)`, record sha256 `([0-9a-f]{64})`, reply sha256 `([0-9a-f]{64})`"
_TURN_LINE = re.compile(rf"^(Source|This turn|Earlier turn): .*?{_HASHED}", re.M)
_QUESTION = re.compile(r"^\*\*Question:\*\* (.+)$", re.M)


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


class Refused(ValueError):
    """A binding or identity check failed. Nothing is written."""


def parse_packet(text: str) -> dict:
    """{item: {"span", "record_sha256", "reply_sha256", "earlier", "question"}} from the
    staff packet markdown. Only hashes and the question text are read."""
    items = {}
    for item, body in re.findall(r"^## (A\d+)\n(.*?)(?=^## |\Z)", text, re.M | re.S):
        turns = {kind: dict(zip(("span", "record_sha256", "reply_sha256"), rest, strict=True))
                 for kind, *rest in _TURN_LINE.findall(body)}  # fmt: skip
        this = turns.get("This turn") or turns.get("Source")
        questions = _QUESTION.findall(body)
        if this is None or len(questions) != 1:
            raise Refused(f"packet_item_unparsed:{item}")
        items[item] = {**this, "earlier": turns.get("Earlier turn"), "question": questions[0]}
    return items


def load_capture(capture_dir: Path) -> dict:
    """Verified capture: {"capture_sha256", "files_sha256", "turns": {root_span: turn}}."""
    capture = json.loads((capture_dir / "capture.json").read_text())
    raw_runs = (capture_dir / "runs.jsonl").read_bytes()
    raw_turns = (capture_dir / "turns.jsonl").read_bytes()
    lines = {}
    for raw in raw_turns.splitlines():
        rec = json.loads(raw)
        lines[rec["turn_id"]] = (sha256(raw), rec)
    turns = {}
    for line in raw_runs.decode().splitlines():
        row = json.loads(line)
        body = {k: v for k, v in row.items() if k != "row_sha256"}
        if row.get("row_sha256") != sha256(canon(body)):
            raise Refused("capture_row_hash_invalid")
        if row.get("capture_sha256") != capture.get("capture_sha256"):
            raise Refused("capture_row_foreign")
        for t in row["turns"]:
            if t.get("turn_id") is None:
                continue
            line_sha, rec = lines.get(t["turn_id"], (None, None))
            if line_sha is None or line_sha != t.get("record_sha256"):
                raise Refused("capture_turn_changed")
            if t["root_span_id"] in turns:
                raise Refused("capture_span_duplicate")
            turns[t["root_span_id"]] = {
                "case_id": row["case_id"], "repeat": row["repeat"], "split": row["split"],
                "turn_index": t["turn_index"], "turn_id": t["turn_id"],
                "trace_id": t["trace_id"], "record_sha256": line_sha,
                "row_sha256": row["row_sha256"],
                "reply": (rec.get("payload") or {}).get("reply"),
            }  # fmt: skip
    files = {"runs.jsonl": sha256(raw_runs), "turns.jsonl": sha256(raw_turns)}
    return {"capture_sha256": capture.get("capture_sha256"), "files_sha256": files,
            "turns": turns}  # fmt: skip


def _one_answer(field: dict, reviewers: set, item: str, name: str):
    """The single human value of a field, or None when it was not answered."""
    occ = (field or {}).get("occurrences") or []
    if not occ:
        return None
    values = {canon(o.get("value")) for o in occ}
    if len(values) != 1 or any(o.get("status") != "answered" for o in occ):
        raise Refused(f"colliding_duplicates:{item}:{name}")
    if not any(o.get("reviewer_id") in reviewers for o in occ):
        raise Refused(f"no_true_reviewer:{item}:{name}")
    return occ


def _flight(occ: list, earlier_reply: str | None, item: str) -> dict:
    canonical = {tuple(o.get("canonical_unique") or ()) for o in occ}
    if len(canonical) != 1 or len(next(iter(canonical))) != 1:
        raise Refused(f"flight_reference_not_unique:{item}")
    if any(o.get("ambiguous") for o in occ):
        raise Refused(f"flight_reference_ambiguous:{item}")
    (flight,) = next(iter(canonical))
    if flight not in grounding.FLIGHTS_BY_KEY:
        raise Refused(f"flight_not_in_fixture:{item}")
    mentioned = {grounding._flight_key("".join(m))
                 for m in grounding._FLIGHT_TOKEN.findall(earlier_reply or "")}  # fmt: skip
    if flight not in mentioned:
        raise Refused(f"flight_not_in_prior_turn:{item}")
    raw = {o.get("raw_sha256") for o in occ}
    return {"canonical": flight, "raw_sha256": raw.pop() if len(raw) == 1 else None}


def bind(item: str, export_item: dict, packet: dict, capture: dict) -> dict:
    """One export item bound to its captured turn and packet question."""
    p = packet.get(item)
    if p is None or export_item.get("source_span_id") != p["span"]:
        raise Refused(f"packet_span_mismatch:{item}")
    turn = capture["turns"].get(p["span"])
    if turn is None or turn["trace_id"] != export_item.get("source_trace_id"):
        raise Refused(f"capture_span_missing:{item}")
    if turn["record_sha256"] != p["record_sha256"]:
        raise Refused(f"record_sha256_mismatch:{item}")
    if sha256(turn["reply"] or "") != p["reply_sha256"]:
        raise Refused(f"reply_sha256_mismatch:{item}")
    target = QUESTIONS.get(p["question"])
    if target is None:
        raise Refused(f"unknown_question:{item}")
    earlier_reply = None
    if p["earlier"]:
        prior = capture["turns"].get(p["earlier"]["span"])
        if (
            prior is None
            or prior["record_sha256"] != p["earlier"]["record_sha256"]
            or (prior["case_id"], prior["repeat"]) != (turn["case_id"], turn["repeat"])
            or prior["turn_index"] >= turn["turn_index"]
            or sha256(prior["reply"] or "") != p["earlier"]["reply_sha256"]
        ):
            raise Refused(f"earlier_turn_mismatch:{item}")
        earlier_reply = prior["reply"]

    reviewers = {u.get("reviewer_id") for u in export_item.get("assigned_users") or []
                 if u.get("reviewer_id") and u.get("completion_status") == "COMPLETED"}  # fmt: skip
    fields = export_item.get("fields") or {}
    verdict_occ = _one_answer(fields.get(VERDICT_FIELD), reviewers, item, "verdict")
    if verdict_occ is None:
        raise Refused(f"verdict_missing:{item}")
    verdict = verdict_occ[0]["value"]
    if verdict not in VERDICTS:
        raise Refused(f"verdict_not_closed:{item}")
    flight = None
    flight_occ = _one_answer(fields.get(FLIGHT_FIELD), reviewers, item, "flight")
    if target["flight"]:
        if flight_occ is None and verdict != grounding.UNKNOWN:
            raise Refused(f"flight_reference_missing:{item}")
        flight = flight_occ and _flight(flight_occ, earlier_reply, item)
    elif flight_occ is not None:
        raise Refused(f"flight_reference_unexpected:{item}")
    notes = _one_answer(fields.get(NOTES_FIELD), reviewers, item, "notes")
    note = canon(notes[0].get("value")) if notes else None
    reviewer = next(o["reviewer_id"] for o in verdict_occ if o.get("reviewer_id") in reviewers)
    return {
        "item": item,
        "annotation_record_id": export_item.get("annotation_record_id"),
        "reviewer_id": reviewer,
        "verdict": verdict,
        "referenced_flight": flight,
        # Free-text notes never ride along, only their hash.
        "notes_sha256": note and sha256(note),
        "question_sha256": sha256(p["question"]),
        "rule": target["rule"],
        "covers_total": target.get("total", False),
        "turn": {k: turn[k] for k in ("case_id", "repeat", "turn_index", "turn_id",
                                      "trace_id", "record_sha256", "row_sha256")},
        "span_id": p["span"],
    }  # fmt: skip


def _coverage(label: str, findings: list) -> bool:
    """records.coverage_complete on the effective verdict. Absent module means False."""
    try:
        from feedback_loop import records
    except ImportError:
        return False
    return records.coverage_complete(grounding.Verdict(label, findings, "")) is True


def apply(row: dict, b: dict, provenance: dict) -> tuple[dict, dict]:
    """(new row, effect) for one bound answer. The input row is not mutated."""
    t = b["turn"]
    key = (row.get("case_id"), row.get("repeat"), row.get("turn_index"), row.get("trace_id"))
    if (
        key != (t["case_id"], t["repeat"], t["turn_index"], t["trace_id"])
        or row.get("span_id") != b["span_id"]
    ):
        raise Refused(f"grade_row_mismatch:{b['item']}")
    hits = [i for i, f in enumerate(row["findings"])
            if f.get("rule") == b["rule"] and f.get("outcome") == grounding.UNKNOWN]  # fmt: skip
    if len(hits) != 1:
        raise Refused(f"target_finding_not_unique:{b['item']}:{len(hits)}")
    covered = hits + _same_total(row, b)
    effect = {"item": b["item"], "rule": b["rule"], "verdict": b["verdict"],
              "covered_rules": [row["findings"][i]["rule"] for i in covered],
              **{k: t[k] for k in ("case_id", "repeat", "turn_index")}}  # fmt: skip
    if b["verdict"] == grounding.UNKNOWN:
        return row, {**effect, "status": "unresolved:human_unknown"}
    findings = list(row["findings"])
    for i in covered:
        findings[i] = _replaced(row["findings"][i], b, t, provenance)
    label = _label(findings)
    if row["label"] == grounding.UNKNOWN and b["verdict"] == grounding.PASS:
        if (row.get("extraction") or {}).get("status") != "ok":
            return row, {**effect, "status": "unresolved:extraction_not_ok"}
        if label == grounding.UNKNOWN:  # an UNKNOWN the question does not cover remains
            return row, {**effect, "status": "unresolved:label_needs_grader"}
    summary = "; ".join(f"{f['outcome']}:{f['rule']}" + (f"[{f['entity']}]" if f["entity"] else "")
                        + (" (human)" if f.get("source") == "human_adjudication" else "")
                        for f in findings)  # fmt: skip
    rules = "+".join(effect["covered_rules"])
    new = {
        **row,
        "label": label,
        # The AI summary named the resolved UNKNOWN. Only its hash is kept as history.
        "detail": f"{label} after scoped human_adjudication of {rules} only: {summary}",
        "score": grounding.SCORES.get(label),
        "findings": findings,
        "coverage_complete": _coverage(label, findings),
        "human_adjudication": {
            "schema": SCHEMA,
            "scope": SCOPE_VERSION,
            "original_row_sha256": sha256(canon(row)),
            "original_label": row["label"],
            "original_coverage_complete": row.get("coverage_complete"),
            "historical_detail_sha256": sha256(canon(row.get("detail"))),
            "retained_fail_rules": [f["rule"] for f in findings
                                    if f.get("outcome") == grounding.FAIL
                                    and f.get("source") != "human_adjudication"],
        },
    }  # fmt: skip
    status = "applied" if new["coverage_complete"] else "applied:still_incomplete"
    return new, {**effect, "status": status, "label": label,
                 "coverage_complete": new["coverage_complete"]}  # fmt: skip


def _same_total(row: dict, b: dict) -> list[int]:
    """Index of the one UNKNOWN unverifiable_total finding for the same combined total the
    trip-total question asks about, or []. Needs a valid extraction with exactly one
    combined total whose amount is the finding's amount."""
    if not b.get("covers_total") or (row.get("extraction") or {}).get("status") != "ok":
        return []
    totals = ((row["extraction"].get("data") or {}).get("combined_totals")) or []
    hits = [
        i
        for i, f in enumerate(row["findings"])
        if (f.get("rule"), f.get("outcome")) == ("unverifiable_total", grounding.UNKNOWN)
    ]
    if len(totals) != 1 or len(hits) != 1:
        return []
    same = str(totals[0].get("amount")) == str(row["findings"][hits[0]].get("detail"))
    return hits if same and not totals[0].get("components") else []


def _label(findings: list) -> str:
    """The grader's label precedence (grounding._verdict) over the effective findings."""
    outcomes = {f["outcome"] for f in findings}
    if grounding.FAIL in outcomes:
        return grounding.FAIL
    if grounding.UNKNOWN in outcomes:
        return grounding.UNKNOWN
    if any(f["rule"] == "no_claim" for f in findings):
        return grounding.NOT_APPLICABLE
    return grounding.PASS


def _replaced(original: dict, b: dict, t: dict, provenance: dict) -> dict:
    flight = b["referenced_flight"]
    return {
        "rule": original["rule"],
        "outcome": "INFO" if b["verdict"] == grounding.PASS else grounding.FAIL,
        "entity": flight and flight["canonical"],
        "detail": f"human_adjudicated:{b['verdict']}",
        "source": "human_adjudication",
        "human_adjudication": {
            **{k: b[k] for k in ("item", "annotation_record_id", "reviewer_id", "verdict",
                                 "question_sha256", "notes_sha256")},
            "scope": SCOPE_VERSION,
            "referenced_flight": flight,
            "source_record_sha256": t["record_sha256"],
            **provenance,
        },
        "superseded_finding": original,
    }  # fmt: skip


def derive(grade_dir: Path, capture_dir: Path, export_path: Path, packet_path: Path) -> dict:
    """{"manifest", "rows", "effects"} for a new sealed derivative. Reads only."""
    raw_manifest = (grade_dir / "grade.json").read_bytes()
    raw_rows = (grade_dir / "grades.jsonl").read_bytes()
    base = unsealed(json.loads(raw_manifest), "grade_sha256", "grade")
    if base is None or base.get("schema") != "grade.v2":
        raise Refused("base_grade_seal_or_schema_invalid")
    capture = load_capture(capture_dir)
    src = base["source"]
    if (
        src.get("capture_sha256") != capture["capture_sha256"]
        or src.get("files_sha256") != capture["files_sha256"]
    ):
        raise Refused("base_grade_capture_mismatch")
    raw_export = export_path.read_bytes()
    export = json.loads(raw_export)
    if export.get("staff_only") is not True:
        raise Refused("export_not_staff_only")
    raw_packet = packet_path.read_bytes()
    packet = parse_packet(raw_packet.decode())
    items = {i.get("item"): i for i in export.get("items") or []}
    if len(items) != len(export.get("items") or []) or set(items) != set(packet):
        raise Refused("export_packet_items_differ")
    bound = [bind(name, items[name], packet, capture) for name in sorted(items)]

    provenance = {"export_sha256": sha256(raw_export),
                  "export_provenance_sha256": export.get("provenance_sha256"),
                  "packet_sha256": sha256(raw_packet)}  # fmt: skip
    rows = [json.loads(x) for x in raw_rows.decode().splitlines() if x]
    by_span = {}
    for i, r in enumerate(rows):
        by_span.setdefault(r.get("span_id"), []).append(i)
    effects = []
    for b in bound:
        idx = by_span.get(b["span_id"], [])
        if len(idx) != 1:
            raise Refused(f"grade_row_not_unique:{b['item']}")
        rows[idx[0]], effect = apply(rows[idx[0]], b, provenance)
        effects.append(effect)

    body = {k: v for k, v in base.items() if k != "derivation"}
    body["created_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    body["derivation"] = {
        "format": DERIVATION_FORMAT,
        "operator_provider_calls": 0,
        "base_grade": {
            "grade_sha256": json.loads(raw_manifest)["grade_sha256"],
            "files_sha256": {"grade.json": sha256(raw_manifest),
                             "grades.jsonl": sha256(raw_rows)},
            "derivation": base.get("derivation"),
        },
        "human_labels": {
            "label_class": "proxy_human",
            "rule_scope": SCOPE_VERSION,
            "export_schema": export.get("export_schema"),
            **provenance,
            "bindings": [{k: b[k] for k in ("item", "annotation_record_id", "reviewer_id",
                                            "verdict", "referenced_flight", "question_sha256",
                                            "rule", "covers_total", "turn", "span_id")}
                         for b in bound],
        },
        "effects": effects,
        "rows": len(rows),
        "coverage_complete_rows": sum(r.get("coverage_complete") is True for r in rows),
        "not": "not an accepted or calibrated grader, not an overall accuracy, not a "
               "relabel of any other row, proxy-human labels on staff-only held-out rows",
        "staff_only": "contains held-out rows and staff answers, never repair-model context",
    }  # fmt: skip
    return {"manifest": seal(body, "grade_sha256"), "rows": rows, "effects": effects}


def write(out_dir: Path, result: dict) -> None:
    """New directory only. Refuses to touch an existing one."""
    out_dir.mkdir(parents=True, exist_ok=False)
    with open(out_dir / "grades.jsonl", "x") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in result["rows"])
    with open(out_dir / "grade.json", "x") as f:
        f.write(json.dumps(result["manifest"], ensure_ascii=False))

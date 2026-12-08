"""Log v1 grounding verdicts onto AX spans, then prove them by span-ID readback.

Source-checked against the installed arize 8.67.0 SDK (pinned in pyproject):
- `ArizeClient(api_key=...).spans.update_evaluations(space_id=, project_name=,
  dataframe=, validate=True, force_http=, timeout=)` with a `context.span_id` column and
  `eval.<name>.label|score|explanation` columns (arize/spans/client.py:536,
  arize/spans/columns.py:323-350). Eval names allow only `[a-zA-Z0-9_\\s]`, labels are
  1-100 characters, explanations at most 10,000. A misnamed column is silently ignored by
  the SDK (INFO log, no error), so `eval_frame` checks names itself and fails closed.
- Default transport is Arrow Flight gRPC. gRPC already failed ALPN behind Zscaler for
  OTLP, so we send `force_http=True`. Whether that HTTP path is accepted live is unverified.
- `ax spans export <project_id> --span-id <id> --stdout` returns span rows whose
  `evaluations` list holds name/score/label/explanation (arize/_generated Span and
  Evaluation models). The stored eval name form (with or without the `eval.` prefix)
  is unverified, so readback accepts either form of this run's versioned name only.

Eval names are versioned: `price_availability_v1_<first 12 hex of the judge contract
hash>`, built only from the trusted constant and a validated hash, so a revised judge never
silently overwrites an earlier judge's eval on the same span, and a base and a candidate
graded under the same contract share one metric name.

Privacy: an explanation is a code-generated header (validated eval name and a fixed label)
plus a free-text detail. Only the detail can carry model or user text, and it always passes
`privacy.sanitise_payload`. The header never goes through NER, which had masked the metric
ID itself as <PERSON>. No allow-list or threshold changes: the detail is filtered as before.
If sanitising fails, the row becomes label `unknown` with no score and only the error
class, so a PASS can never be logged with its evidence silently dropped.
A transport or readback failure never reruns a model: verdicts are cached on disk and
`log` can be called again with the same rows.
"""

import json
import math
import os
import re
import subprocess
import time

from feedback_loop import privacy
from feedback_loop.grounding import EVAL_NAME, FAIL, NOT_APPLICABLE, PASS, UNKNOWN

LABELS = {PASS: "pass", FAIL: "fail", UNKNOWN: "unknown", NOT_APPLICABLE: "not_applicable"}
_SPAN_ID = re.compile(r"[0-9a-f]{16}")
# The price judge's name, or one of the customer family fact names (ax_facts.eval_name).
FACT_FAMILIES = ("price_availability", "clarification", "tool_correctness", "helpfulness",
                 "security", "session_generic_error")  # fmt: skip
_EVAL_NAME = re.compile(
    rf"(?:{re.escape(EVAL_NAME)}|(?:{'|'.join(FACT_FAMILIES)})_fact)_[0-9a-f]{{12}}"
)


def eval_name(contract_sha256: str) -> str:
    """Versioned AX metric name from the trusted base name and a judge contract hash."""
    if not re.fullmatch(r"[0-9a-f]{64}", contract_sha256 or ""):
        raise ValueError("contract hash must be 64 lowercase hex")
    return f"{EVAL_NAME}_{contract_sha256[:12]}"


def check_eval_name(name: str) -> str:
    if not _EVAL_NAME.fullmatch(name or ""):
        raise ValueError("eval name is not a trusted versioned judge or family fact name")
    return name


def columns(name: str) -> list[str]:
    prefix = f"eval.{check_eval_name(name)}"
    return ["context.span_id", f"{prefix}.label", f"{prefix}.score", f"{prefix}.explanation"]


def detail(explanation: str, label: str) -> str:
    """The free-text part of a grounding explanation, without its code-generated header."""
    header = f"{EVAL_NAME} {label}"
    if explanation == header:
        return ""
    if explanation.startswith(header + ": "):
        return explanation[len(header) + 2 :]
    return explanation  # unknown shape: all of it is treated as free text


def explanation(name: str, label: str, free: str) -> str:
    """Trusted header (validated name, fixed label) plus already-sanitised detail."""
    head = f"{check_eval_name(name)} {LABELS[label]}"
    return (head + (": " + free if free else ""))[:10_000]


def eval_row(span_id: str, verdict, name: str) -> dict:
    """One eval row for an AGENT root span. Only the detail is free text, and it is
    sanitised here. Fails closed to unknown."""
    if not _SPAN_ID.fullmatch(span_id or ""):
        raise ValueError("span_id must be a 16-hex OpenTelemetry span ID")
    check_eval_name(name)
    try:
        free = privacy.sanitise_payload({"detail": detail(verdict.explanation, verdict.label)})
    except privacy.PrivacyError as exc:
        return {
            "span_id": span_id,
            "label": LABELS[UNKNOWN],
            "score": None,
            "explanation": explanation(name, UNKNOWN, f"privacy_error {exc.error_class}"),
        }
    return {
        "span_id": span_id,
        "label": LABELS[verdict.label],
        "score": verdict.score,
        "explanation": explanation(name, verdict.label, free["detail"]),
    }


def eval_frame(rows: list[dict], name: str):
    """The SDK dataframe. Column names are checked against the SDK's own patterns."""
    import pandas as pd
    from arize.spans.columns import (
        EVAL_EXPLANATION_PATTERN,
        EVAL_LABEL_PATTERN,
        EVAL_SCORE_PATTERN,
    )

    cols = columns(name)
    for column, pattern in zip(
        cols[1:],
        (EVAL_LABEL_PATTERN, EVAL_SCORE_PATTERN, EVAL_EXPLANATION_PATTERN),
        strict=True,
    ):
        if not re.match(pattern, column):
            raise ValueError("eval column name would be ignored by the SDK")
    return pd.DataFrame(
        {
            cols[0]: [r["span_id"] for r in rows],
            cols[1]: [r["label"] for r in rows],
            cols[2]: [math.nan if r["score"] is None else float(r["score"]) for r in rows],
            cols[3]: [r["explanation"] for r in rows],
        }
    )


def log(
    rows: list[dict], *, name: str, client, space_id: str, project_name: str, timeout=60.0
) -> dict:
    """One update_evaluations call. Never raises and never reruns models. An SDK ack is
    not proof of storage: only `readback` verifies."""
    try:
        response = client.spans.update_evaluations(
            space_id=space_id,
            project_name=project_name,
            dataframe=eval_frame(rows, name),
            validate=True,
            force_http=True,
            timeout=timeout,
        )
    except Exception as exc:
        return {"status": "failed", "error_class": type(exc).__name__, "rows": len(rows)}
    return {
        "status": "sent_unverified",
        "response_type": type(response).__name__,
        "rows": len(rows),
    }


def _child_env() -> dict:
    """The ax CLI uses its own profile. No project key reaches the child environment."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "ARIZE_"))}


def _stored(rows: list, name: str) -> dict | None:
    for row in rows if isinstance(rows, list) else []:
        for ev in row.get("evaluations") or []:
            if ev.get("name") in (name, f"eval.{name}"):
                return ev
    return None


def _same(row: dict, stored: dict) -> bool:
    score = stored.get("score")
    want = row["score"]
    score_ok = (
        want is None and (score is None or (isinstance(score, float) and math.isnan(score)))
    ) or (want is not None and score is not None and float(score) == float(want))
    return (
        stored.get("label") == row["label"]
        and score_ok
        and stored.get("explanation") == row["explanation"]
    )


def readback(
    rows: list[dict], *, name: str, project_id: str, run=subprocess.run, attempts=12, wait_s=10
):
    """By-span-ID readback from the primary store (not the delayed time-range index).
    Verified only when the stored label, score and explanation equal what was written.
    Bounded: `attempts` polls, then the remaining rows are reported unverified."""
    results = {}
    for attempt in range(attempts):
        for row in rows:
            if results.get(row["span_id"], {}).get("verified"):
                continue
            out = run(
                ["ax", "spans", "export", project_id, "--span-id", row["span_id"], "--stdout"],
                capture_output=True,
                text=True,
                timeout=120,
                env=_child_env(),
            )
            try:
                spans = json.loads(out.stdout) if out.returncode == 0 else []
            except ValueError:
                spans = []
            stored = _stored(spans, check_eval_name(name))
            results[row["span_id"]] = {
                "verified": stored is not None and _same(row, stored),
                "found": stored is not None,
                "stored_name": None if stored is None else stored.get("name"),
                "stored_label": None if stored is None else stored.get("label"),
            }
        if all(r["verified"] for r in results.values()) or attempt == attempts - 1:
            break
        time.sleep(wait_s)
    return results

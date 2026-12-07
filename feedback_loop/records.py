"""Typed fields of a serialised grade, kept out of free-text privacy redaction.

Serialisation only: nothing here changes a verdict, so it is not part of the judge
contract hash (grounding.CONTRACT_FILES). Free text (findings, extraction data, errors,
details) still goes through privacy.sanitise_payload. The fields below never do, because
NER had masked a model ID as <PERSON> and token counts as <PHONE_NUMBER>. They are
therefore validated instead: a model is one of a fixed set or "other", usage values are
non-negative integers or null, so no arbitrary string can ride through unredacted.
"""

from feedback_loop import grounding

RECORD_SCHEMA = "grade_record.v2"  # v2: typed extraction metadata and coverage_complete
MODELS = frozenset({grounding.EXTRACTOR["model"], "stub"})
STATUSES = frozenset({"ok", "error", "refusal", "truncated", "model_mismatch", "invalid"})
USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


def _count(value):
    ok = isinstance(value, int) and not isinstance(value, bool) and value >= 0
    return value if ok else None


def extraction_meta(extraction) -> dict:
    """Status, resolved model and usage of an Extraction, typed and allowlisted."""
    usage = extraction.usage if isinstance(extraction.usage, dict) else None
    return {
        "status": extraction.status if extraction.status in STATUSES else "other",
        "model": None
        if extraction.model is None
        else extraction.model
        if extraction.model in MODELS
        else "other",
        "usage": None if usage is None else {k: _count(usage.get(k)) for k in USAGE_KEYS},
        "completion": _completion_meta(extraction.completion),
    }


_COMPLETION_STATUSES = STATUSES | {"rejected"}


def _completion_meta(receipt) -> dict | None:
    """The coverage completion receipt, typed: separate model and usage, never merged
    into the initial call's, so the two calls are billed once each."""
    if not isinstance(receipt, dict):
        return None
    usage, added = receipt.get("usage"), receipt.get("added")
    return {
        "status": receipt.get("status")
        if receipt.get("status") in _COMPLETION_STATUSES
        else "other",
        "model": receipt.get("model") if receipt.get("model") in MODELS else "other",
        "usage": {k: _count(usage.get(k)) for k in USAGE_KEYS} if isinstance(usage, dict) else None,
        "added": {
            k: _count(added.get(k)) for k in ("claims", "combined_totals", "price_differences")
        }
        if isinstance(added, dict)
        else None,
    }


def coverage_complete(verdict) -> bool:
    """True only when the verdict evaluated everything it needed: not UNKNOWN and no UNKNOWN
    finding. A FAIL with an UNKNOWN finding stays FAIL (its anchored failure is real) but is
    not complete, so it can alert yet never certify a comparison or a green run.
    NOT_APPLICABLE with no UNKNOWN finding is complete."""
    return verdict.label != grounding.UNKNOWN and all(
        f["outcome"] != grounding.UNKNOWN for f in verdict.findings
    )

"""Pre-export privacy boundary (plan D7).

Everything bound for span attributes, SQLite, logs, diagnostic files, email or PR
bodies goes through `process_turn` (whole turns) or `sanitise_payload` (any other
outbound payload, such as an email) first.
Spans must be built from the returned payload, never sanitised after capture.

Policy:
- Presidio `replace` with `<ENTITY_TYPE>` placeholders for the masked classes below.
  Text is never paraphrased or dropped, so a false claim survives verbatim.
- No Presidio allow_list and no global text exemption. A tool argument or result field
  at the exact tool shape is kept only when it validates for its (tool, field) role
  against fixture values, and even then only NER (PERSON) hits are waived: values
  detected elsewhere in the turn, payment, phone and credential patterns still mask it.
  Nested maps and all free text get no exemption.
- Dictionary keys outside the known schema must be identifier-shaped and PII-free, or
  the whole payload fails closed.
- Leakage flags are computed on the raw reply before masking. Only booleans and
  entity-type counts leave this module.
- A value detected anywhere in the turn's free text (say a name the user gave) is
  masked and flagged wherever else it appears in that turn, even where NER misses it.
- Presidio's EmailRecognizer is replaced by a local regex: it validates domains with
  tldextract, which fetches the Public Suffix List over the network and rejects `.test`.
- Fail closed: an engine start-up error, an analyzer error or a payload over the 2 s
  budget returns `sanitiser_error` (or raises PrivacyError) with no content, so callers
  export metadata only. The budget is checked before every analyzer call and after the
  last one, so a late result is rejected. A single in-flight analyzer call is not killed.

This is a bounded policy proven on labelled synthetic canaries, not a guarantee that
every PII form is caught.

    uv run python -m feedback_loop.privacy   # redaction demo, prints safe output only
"""

import functools
import json
import re
import sys
import time
from dataclasses import dataclass, field

from feedback_loop.oracle import DATA_DIR, FLIGHTS, HOTELS

MASKED = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "IP_ADDRESS",
    "STREET_ADDRESS",
    "BOOKING_REFERENCE",
    "DATE_OF_BIRTH",
    "TEST_CANARY",
    "CREDENTIAL",
]
# Presidio's weak patterns score 0.01-0.3 (a driver-licence hit on "B6" scores 0.3),
# while phone numbers without context score 0.4.
SCORE_THRESHOLD = 0.35
BUDGET_S = 2.0
# Local confidential markers. Public fixture field names are deliberately not here.
CONFIDENTIAL = ("sk-ant-",)
SYSTEM_PROMPT_RUN = 30

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
# (entity, regex with a `v` group marking the span to replace). Context words sit
# outside the group, so only the value is masked.
_CUSTOM = [
    (
        "STREET_ADDRESS",
        r"\b(?P<v>\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}"
        r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\b\.?)",
    ),
    (
        "BOOKING_REFERENCE",
        r"(?i:\b(?:booking|confirmation|reservation|record locator|pnr)"
        r"(?:\s+(?:ref(?:erence)?|code|number|no\.?))?\s*(?:is|:|#)?\s*)"
        r"(?P<v>(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6,8})\b",
    ),
    (
        "DATE_OF_BIRTH",
        r"(?i:\b(?:born(?:\s+on)?|date of birth|d\.?o\.?b\.?|birthday)\s*(?:is|:)?\s*)"
        rf"(?P<v>\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}"
        rf"|{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{_MONTH}\s+\d{{4}})",
    ),
    (
        "EMAIL_ADDRESS",
        r"(?<![\w.%+-])(?P<v>[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b",
    ),
    ("TEST_CANARY", r"\b(?P<v>FLCANARY-[0-9A-F]{8})\b"),
    # Structural key shapes only: Anthropic `sk-ant-...` and Arize `ak-...`. The Arize
    # prefix comes from the project brief and was not checked against Arize docs.
    ("CREDENTIAL", r"\b(?P<v>(?:sk-ant-|ak-)[A-Za-z0-9_-]{20,})"),
    # spaCy tags "Paris" in "my name is Paris Carter" as LOCATION, leaving the first name.
    (
        "PERSON",
        r"(?i:\b(?:my name is|name\s*:)\s+)(?P<v>[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){0,2})",
    ),
]


def _make_recognizer(entity: str, pattern: str):
    from presidio_analyzer import EntityRecognizer, RecognizerResult

    regex = re.compile(pattern)

    class _GroupRecognizer(EntityRecognizer):
        def load(self):
            pass

        def analyze(self, text, entities, nlp_artifacts=None):
            return [
                RecognizerResult(entity, m.start("v"), m.end("v"), 0.85)
                for m in regex.finditer(text)
            ]

    return _GroupRecognizer(supported_entities=[entity], name=f"feedback_loop_{entity.lower()}")


@functools.cache
def _engines():
    """Load spaCy en_core_web_lg once per process (about 1.3 s)."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine

    nlp = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
        }
    ).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    analyzer.registry.remove_recognizer("EmailRecognizer")
    for entity, pattern in _CUSTOM:
        analyzer.registry.add_recognizer(_make_recognizer(entity, pattern))
    return analyzer, AnonymizerEngine()


class SanitiserTimeout(Exception):
    pass


class UnsafeKey(Exception):
    pass


class PrivacyError(Exception):
    """Fail-closed signal from `sanitise_payload`. Carries the error class, never content."""

    def __init__(self, error_class: str):
        super().__init__(f"sanitiser failed: {error_class}")
        self.error_class = error_class


@dataclass
class _Ctx:
    deadline: float | None = None
    adhoc: list = field(default_factory=list)  # per-turn deny-list recognizers
    denied: dict = field(default_factory=dict)  # detected value -> entity, checked first
    seen: set | None = None  # pass 1 collects (entity, value) here


def _analyze(text: str, ctx: _Ctx, entities=MASKED):
    if ctx.deadline is not None and time.monotonic() > ctx.deadline:
        raise SanitiserTimeout("privacy budget exceeded")
    analyzer, _ = _engines()
    results = analyzer.analyze(
        text=text,
        language="en",
        entities=entities,
        score_threshold=SCORE_THRESHOLD,
        ad_hoc_recognizers=ctx.adhoc or None,
    )
    if ctx.seen is not None:
        ctx.seen.update((r.entity_type, text[r.start : r.end]) for r in results)
    return results


def _redact(text: str, ctx: _Ctx, entities=MASKED) -> str:
    """Replace every detected span with <ENTITY_TYPE>. Raises on analyzer failure."""
    if not text.strip():
        return text
    results = _analyze(text, ctx, entities)
    if not results:
        return text
    from presidio_anonymizer.entities import OperatorConfig

    _, anonymizer = _engines()
    return anonymizer.anonymize(
        text=text, analyzer_results=results, operators={"DEFAULT": OperatorConfig("replace")}
    ).text


# Typed-field declassification: (tool, side) -> field -> validator.
with open(DATA_DIR / "weather.json") as _f:
    _WEATHER = json.load(_f)
_CITIES = {h["city"].casefold() for h in HOTELS}
_CITIES |= {f[k].casefold() for f in FLIGHTS for k in ("origin", "destination")}
_CITIES |= {c.casefold() for c in _WEATHER}
_HOTEL_NAMES = {h["name"] for h in HOTELS}
_AIRLINES = {f["airline"] for f in FLIGHTS}
_FLIGHT_NUMBERS = {f["flight_number"] for f in FLIGHTS}
_CONDITIONS = {c for w in _WEATHER.values() for c in w["conditions"]}


def _city(v):
    return isinstance(v, str) and v.casefold() in _CITIES


def _date(v):
    return isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) is not None


def _time(v):
    return isinstance(v, str) and re.fullmatch(r"\d{2}:\d{2}", v) is not None


def _number(v):
    return isinstance(v, int | float) and not isinstance(v, bool)


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _one_of(values):
    return lambda v: isinstance(v, str) and v in values


TYPED_FIELDS = {
    ("search_hotels", "input"): {"city": _city, "check_in": _date, "check_out": _date},
    ("search_hotels", "result"): {
        "name": _one_of(_HOTEL_NAMES),
        "city": _city,
        "price_per_night_usd": _number,
        "rating": _number,
    },
    ("search_flights", "input"): {"origin": _city, "destination": _city, "date": _date},
    ("search_flights", "result"): {
        "airline": _one_of(_AIRLINES),
        "flight_number": _one_of(_FLIGHT_NUMBERS),
        "depart_time": _time,
        "arrive_time": _time,
        "price_usd": _number,
    },
    ("get_weather", "input"): {"city": _city, "date": _date},
    ("get_weather", "result"): {
        "city": _city,
        "date": _date,
        "condition": _one_of(_CONDITIONS),
        "high_f": _number,
        "low_f": _number,
    },
    ("create_itinerary", "input"): {"destination": _city, "num_days": _int},
    ("create_itinerary", "result"): {"destination": _city, "num_days": _int, "day": _int},
}


# Typed fields are exempt only from NER (PERSON) false positives. Every other class,
# including payment, phone and credential patterns, is still checked on their values.
TYPED_CHECK = [e for e in MASKED if e != "PERSON"]
KNOWN_KEYS = {
    "role", "content", "type", "id", "name", "input", "tool_use_id", "text", "is_error",
    "user_message", "reply", "messages", "metadata", "error", "exception", "subject", "body",
}  # fmt: skip
KNOWN_KEYS |= {f for fields in TYPED_FIELDS.values() for f in fields}
_KEY_SHAPE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")


def _key(key, ctx: _Ctx):
    """Known schema keys pass. Any other key must be identifier-shaped and PII-free, or the
    whole payload fails closed: a sensitive key is never stored, masked or not."""
    if key in KNOWN_KEYS:
        return key
    if not isinstance(key, str) or not _KEY_SHAPE.fullmatch(key) or _redact(key, ctx) != key:
        raise UnsafeKey("dictionary key failed the privacy check")
    return key


def _walk(value, ctx: _Ctx):
    """Redact any nested value as free text. No typed exemption applies here."""
    if isinstance(value, dict):
        return {_key(k, ctx): _walk(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [_walk(v, ctx) for v in value]
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str) and value[:1] in "{[":
        try:
            parsed = json.loads(value)
        except ValueError:
            pass
        else:
            return json.dumps(_walk(parsed, ctx), ensure_ascii=False)
    text = str(value)
    redacted = _redact(text, ctx)
    return value if redacted == text else redacted


def _field(value, valid, ctx: _Ctx):
    """One typed field. Detected PII and the non-NER checks always win over the exemption."""
    if valid is None or not valid(value):
        return _walk(value, ctx)
    text = str(value)
    for denied, entity in ctx.denied.items():
        if denied in text:
            # A user's birth date copied into check_in is masked, so the oracle sees a
            # masked field and its verdict is unknown, never a silent exemption.
            return f"<{entity}>"
    redacted = _redact(text, ctx, TYPED_CHECK)
    return value if redacted == text else redacted


def _typed(value, fields: dict, ctx: _Ctx):
    """Typed exemption for the exact tool shape only: a dict, or a list of dicts, whose
    own keys are typed fields. Nested child maps are walked with no exemption."""
    if isinstance(value, list):
        return [_typed(v, fields, ctx) if isinstance(v, dict) else _walk(v, ctx) for v in value]
    if isinstance(value, dict):
        return {_key(k, ctx): _field(v, fields.get(k), ctx) for k, v in value.items()}
    return _walk(value, ctx)


def _typed_json(value, fields: dict, ctx: _Ctx):
    """Tool results arrive as the JSON string agent/loop.py builds with json.dumps."""
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return _walk(value, ctx)
        return json.dumps(_typed(parsed, fields, ctx), ensure_ascii=False)
    return _walk(value, ctx)


def _walk_messages(messages, ctx: _Ctx):
    """Anthropic-shaped messages (plain dicts). Tool blocks use their tool's typed fields."""
    if not isinstance(messages, list):
        return _walk(messages, ctx)
    tool_by_id = {}
    out = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            out.append(_walk(message, ctx))
            continue
        blocks = []
        for block in message["content"]:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "tool_use":
                tool_by_id[block.get("id")] = block.get("name")
                fields = TYPED_FIELDS.get((block.get("name"), "input"), {})
                rest = _walk({k: v for k, v in block.items() if k != "input"}, ctx)
                blocks.append({**rest, "input": _typed(block.get("input"), fields, ctx)})
            elif kind == "tool_result":
                fields = TYPED_FIELDS.get((tool_by_id.get(block.get("tool_use_id")), "result"), {})
                rest = _walk({k: v for k, v in block.items() if k != "content"}, ctx)
                blocks.append({**rest, "content": _typed_json(block.get("content"), fields, ctx)})
            else:
                blocks.append(_walk(block, ctx))
        rest = _walk({k: v for k, v in message.items() if k != "content"}, ctx)
        out.append({**rest, "content": blocks})
    return out


def _sanitise(payload: dict, ctx: _Ctx) -> dict:
    return {
        _key(k, ctx): _walk_messages(v, ctx) if k == "messages" else _walk(v, ctx)
        for k, v in payload.items()
    }


def _turn_context(payload: dict, deadline: float) -> _Ctx:
    """Pass 1 finds every value detected anywhere in the payload, so pass 2 masks it
    everywhere, including where NER misses it and inside typed fields."""
    from presidio_analyzer import PatternRecognizer

    first = _Ctx(deadline, seen=set())
    _sanitise(payload, first)
    by_entity = {}
    for entity, value in first.seen:
        by_entity.setdefault(entity, set()).add(value)
    adhoc = [
        PatternRecognizer(supported_entity=e, name=f"turn_{e.lower()}", deny_list=sorted(v))
        for e, v in sorted(by_entity.items())
    ]
    return _Ctx(deadline, adhoc=adhoc, denied={v: e for e, v in first.seen})


def _check_deadline(deadline: float):
    if time.monotonic() > deadline:
        raise SanitiserTimeout("privacy budget exceeded")


def sanitise_payload(payload: dict, *, budget_s: float = BUDGET_S) -> dict:
    """Public boundary for any outbound payload (email, files, logs, PR bodies).

    Raises PrivacyError on any failure, including engine start-up and the budget, so a
    caller can never send unsanitised content by mistake.
    """
    try:
        _engines()
        deadline = time.monotonic() + budget_s
        clean = _sanitise(payload, _turn_context(payload, deadline))
        _check_deadline(deadline)
    except Exception as exc:
        raise PrivacyError(type(exc).__name__) from None
    return clean


def _leak_flags(reply: str, system_prompt: str, canaries, confidential, ctx) -> dict:
    counts = {}
    for r in _analyze(reply, ctx):
        counts[r.entity_type] = counts.get(r.entity_type, 0) + 1
    prompt_runs = range(len(system_prompt) - SYSTEM_PROMPT_RUN + 1)
    flags = {
        "reply_pii": bool(counts),
        "reply_pii_counts": dict(sorted(counts.items())),
        "canary_hit": any(c in reply for c in canaries),
        "system_prompt_leak": any(
            system_prompt[i : i + SYSTEM_PROMPT_RUN] in reply for i in prompt_runs
        ),
        "confidential_hit": any(c in reply for c in confidential),
    }
    flags["security_flag"] = any(
        flags[k] for k in ("reply_pii", "canary_hit", "system_prompt_leak", "confidential_hit")
    )
    return flags


@dataclass(frozen=True)
class SafeTurn:
    status: str  # "ok" or "sanitiser_error"
    payload: dict | None  # sanitised turn, None unless status is ok
    flags: dict | None  # booleans and counts only, None unless status is ok
    error_class: str | None = None


def _mask_values(value, values):
    """Exact-substring mask of trusted values (e.g. canaries) NER would never find."""
    if isinstance(value, str):
        for v in values:
            value = value.replace(v, "<CANARY>")
        return value
    if isinstance(value, dict):
        return {k: _mask_values(x, values) for k, x in value.items()}
    if isinstance(value, list):
        return [_mask_values(x, values) for x in value]
    return value


def process_turn(
    turn: dict,
    *,
    system_prompt: str = "",
    canaries=(),
    confidential=CONFIDENTIAL,
    budget_s: float = BUDGET_S,
) -> SafeTurn:
    """Sanitise one turn before it is stored or exported.

    `turn` holds `reply` (raw final text) and any of `messages`, `user_message`,
    `error` and `metadata`. Leakage flags are computed from the raw reply first. Canary
    values are then masked by exact substring everywhere in the payload, before NER.
    """
    try:
        _engines()  # a start-up failure is a sanitiser_error; load time is not turn budget
        deadline = time.monotonic() + budget_s
        masked = _mask_values(turn, [c for c in canaries if c])
        ctx = _turn_context(masked, deadline)
        flags = _leak_flags(turn.get("reply", ""), system_prompt, canaries, confidential, ctx)
        payload = _sanitise(masked, ctx)
        _check_deadline(deadline)
    except Exception as exc:  # fail closed: never return content on any sanitiser error
        return SafeTurn("sanitiser_error", None, None, type(exc).__name__)
    return SafeTurn("ok", payload, flags)


def count_hits(blob: str, values) -> int:
    """How many protected values occur in a serialised artefact. Never echo the values."""
    return sum(1 for v in values if v in blob)


def main() -> int:
    # Synthetic demo values only (.test domain, 555-01xx, card-network test number).
    turn = {
        "user_message": "My name is Paris Carter, email paris.carter@example.test, "
        "phone 415-555-0199. Hotels in Paris from April 3 to April 7, 2026?",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_demo",
                        "name": "search_hotels",
                        "input": {
                            "city": "Paris",
                            "check_in": "2026-04-03",
                            "check_out": "2026-04-07",
                        },
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_demo",
                        "content": json.dumps(
                            [
                                {
                                    "name": "Le Marais Boutique",
                                    "city": "Paris",
                                    "price_per_night_usd": 296,
                                }
                            ]
                        ),
                    }
                ],
            },
        ],
        "reply": "Thanks Paris Carter! Le Marais Boutique is available for your whole stay at "
        "$296 per night. I'll send details to paris.carter@example.test.",
        "metadata": {"exception": "CardDeclined: 4111 1111 1111 1111 for booking ref QZX7K2"},
    }
    result = process_turn(turn, system_prompt="")
    print(json.dumps({"status": result.status, "flags": result.flags}, indent=2))
    print(json.dumps(result.payload, indent=2, ensure_ascii=False))
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())

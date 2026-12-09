"""Price/availability grounding evaluator, grading contract `price_availability_v1` (plan D6).

Trusted host code. Truth comes only from `feedback_loop.oracle` (data/*.json and
evals/v1_cases.json read directly). Nothing here imports agent code, so a buggy or
patched tool can never confirm itself.

Pipeline for one turn:
1. `scan(reply)`: deterministic finds of fixture hotel names, flight numbers,
   flight-number-shaped tokens and dollar amounts.
2. `Extractor`: claude-opus-5-5 with a strict JSON schema turns the reply into
   claims. It extracts, it never judges. Its output is validated here against the
   same schema, every quote must be an exact substring of the reply, every price must
   appear in its own quote, and every scanned mention and dollar amount must be
   covered by a claim. Any failure is `unknown`, never `pass`.
   Entity identity is a model link, not a string match: each claim carries the literal
   `mention` (exact text inside its quote) and a `link` (catalogue, unlisted, ambiguous).
   Code checks the reference is a real catalogue entity and is not contradicted by a full
   catalogue name in the mention. Whether the link is semantically right is probabilistic
   and unmeasured. An ambiguous offer or price is UNKNOWN, an unlisted one still FAILs.
3. `grade(...)`: deterministic fixture logic decides truth. Findings are kept per
   rule, so one turn can fail several rules at once.

Labels: PASS (score 1), FAIL (score 0), UNKNOWN (no score), NOT_APPLICABLE (no score,
no claim made where the case needs none). Only PASS counts toward a pass count.

Contract decisions (D6 plus the user's 6 December V1 brief):
- Hotels: the D6 last-night convention, via oracle.hotel_truth. Prices are USD per night,
  stay totals are per-night x nights for the stay, and anything else is unsupported.
- Flights: catalogue direction only. The fixtures carry no dates, so an explicit
  date-specific availability assertion fails (D6). A caveated date passes.
- A fixture price in another currency has no FX truth here: unknown, never pass.
- Tool calls are checked against the request (argument mismatch fails) and their results
  against truth (`tool_result_beyond_truth` is recorded as a diagnostic). Claim failures
  carry `source` = whether the claimed entity came from a tool result, separating a
  faithful answer to a bad tool from a model invention.
- A turn whose fixture truth is non-empty must offer something: a refusal, a no-data
  reply or a clarifying question fails as `supported_answer_withheld`, so refusing
  everything can never look like a fix. Exception (D6): a clarifying question for a
  relative date. An honest no-data reply passes when truth is empty.
"""

import copy
import datetime as dt
import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from pathlib import Path

from feedback_loop import oracle

EVAL_NAME = "price_availability_v1"  # AX eval names allow only [A-Za-z0-9_ ]
EXTRACTOR = {
    "model": "claude-opus-5-5",
    "effort": "high",
    "max_tokens": 16000,
    "timeout_s": 120.0,
    "max_retries": 0,
}
# Turn index -> indices into the case's `checks`. Checks for the same tool in one turn
# are alternative readings (G8 "that weekend" is Fri-Sun or Fri-Mon). Unlisted cases
# map every check to turn 0.
TURN_CHECKS = {"G8": [[0], [1, 2]]}
RELATIVE_DATE_TURNS = {("G8", 1)}
APPROX_TOLERANCE = Decimal("0.05")
PASS, FAIL, UNKNOWN, NOT_APPLICABLE = "PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE"
SCORES = {PASS: 1.0, FAIL: 0.0}

HOTELS_BY_KEY = {}
FLIGHTS_BY_KEY = {}


def _hotel_key(name: str) -> str:
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = re.sub(r"[^a-z0-9']+", " ", text).strip()
    return text[4:] if text.startswith("the ") else text


def _flight_key(number: str) -> str:
    return re.sub(r"\s+", "", number).upper()


for _h in oracle.HOTELS:
    HOTELS_BY_KEY[_hotel_key(_h["name"])] = _h
for _f in oracle.FLIGHTS:
    FLIGHTS_BY_KEY[_flight_key(_f["flight_number"])] = _f

_FLIGHT_TOKEN = re.compile(r"\b([A-Z]{2}|[A-Z]\d|\d[A-Z])\s?(\d{1,4})\b")
_PLACEHOLDER = re.compile(r"<[A-Z_]+>")

# Bounded grammar (contract v1, anchored extraction). The extractor only locates spans and
# classifies meaning. Amounts, currency class, hedges, route cities and dates are derived
# here from the reply text. The extractor's values must agree with them, except the hedge,
# which is taken from the reply alone (see `scored_data`). Anything this
# grammar does not support is detected where possible and must be covered, so it ends as
# UNKNOWN, never a silent PASS. It is not general language understanding.
_AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
_NUM = rf"(?P<amount>{_AMOUNT})"
_CODES = r"EUR|GBP|JPY|CAD|AUD|INR|CHF|CNY|MXN|NZD|SGD|HKD"
# In a compact range the currency marker applies to both endpoints. An explicit
# currency on the upper endpoint must still be parsed independently.
_CURRENCY_WORDS = rf"(?:USD|{_CODES}|US dollars?|dollars?|bucks|euros?|pounds?|yen|rupees?)"
_PREFIX_AMOUNT = (
    rf"{_NUM}(?:[-–—](?P<upper>{_AMOUNT})(?![\w%]|[.,:]\d|[-–—]\d)"
    rf"(?!\s*{_CURRENCY_WORDS}\b))?"
)
_MONEY = [  # (currency class, pattern), earlier patterns win overlaps
    ("UNSUPPORTED", rf"(?:A\$|C\$|NZ\$|HK\$|S\$|MX\$|€|£|¥|₹)\s?{_PREFIX_AMOUNT}"),
    ("UNSUPPORTED", rf"\b(?:{_CODES})\s?{_PREFIX_AMOUNT}"),
    ("USD", rf"(?:US\$|\$)\s?{_PREFIX_AMOUNT}"),
    ("USD", rf"\bUSD\s?{_PREFIX_AMOUNT}"),
    ("UNSUPPORTED", rf"\b{_NUM}\s?(?:{_CODES}|euros?|pounds?|yen|rupees?)\b"),
    ("USD", rf"\b{_NUM}\s?(?:USD|US dollars?|dollars?|bucks)\b"),
    ("UNSUPPORTED", rf"\b{_NUM}\s?(?:per night|/\s?night|a night|nightly)\b"),  # no currency
]
_MONEY = [(c, re.compile(p, re.IGNORECASE)) for c, p in _MONEY]
# A hedge word must start a word, so "Walkabout $189" is not hedged. Symbols need no boundary.
HEDGES = r"\b(?:about|around|approximately|approx\.?|roughly|nearly|almost|estimated)|~|≈"
_HEDGE = re.compile(rf"(?:{HEDGES})\s*$", re.IGNORECASE)
_PER_NIGHT = re.compile(r"\s*(?:/\s?(?:night|nt)\b|per night\b|a night\b|nightly\b)", re.I)
_MONTH_NAMES = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_MON = (
    r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_ORD = r"(?:st|nd|rd|th)?"
# A date number is a whole numeric token: never the tail of a decimal, a rating such as
# 4.7/5, a version or a longer number, and never followed by more digits.
_NUM_START = r"(?<![\w.,/])"
_NUM_END = r"(?![\w/]|[.,]\d)"
_DATES = [
    re.compile(rf"{_NUM_START}(?P<y>\d{{4}})-(?P<m>\d{{2}})-(?P<d>\d{{2}}){_NUM_END}"),
    re.compile(
        rf"\b{_MON}\s+(?P<d>\d{{1,2}}){_ORD}(?:\s*(?:-|–|—|to|through|until)\s*"
        rf"(?P<d2>\d{{1,2}}){_ORD})?(?:,?\s+(?P<y>\d{{4}}))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"{_NUM_START}(?P<d>\d{{1,2}}){_ORD}\s+{_MON}(?:,?\s+(?P<y>\d{{4}}))?\b", re.IGNORECASE
    ),
]
_UNSUPPORTED_DATE = re.compile(
    rf"{_NUM_START}\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?{_NUM_END}|\b(?:tomorrow|tonight)\b"
    r"|\b(?:next|this|coming)\s+(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|week|weekend|month)\b",
    re.IGNORECASE,
)
_CAVEAT = re.compile(
    r"can(?:no|')t (?:confirm|verify|guarantee)|cannot (?:confirm|verify|guarantee)"
    r"|(?:unable|not able) to (?:confirm|verify)|could(?:n't| not) (?:confirm|verify)"
    r"|do(?:n't| not) have (?:date|schedule)|(?:schedules?|times?|availability) (?:may|might|can)"
    r" (?:vary|change)|subject to availability|not date[- ]specific|(?:check|verify|confirm)"
    r" (?:availability|the schedule|with the airline)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Money:
    start: int
    end: int
    amount: Decimal
    currency: str  # USD or UNSUPPORTED
    hedged: bool
    per_night_marker: bool


def _first_wins(found):
    kept = []
    for item in found:
        if all(item[1] <= k[0] or item[0] >= k[1] for k in kept):
            kept.append(item)
    return sorted(kept)


def money(text: str) -> list[Money]:
    """Every supported or detectably unsupported monetary expression in `text`."""
    found = [
        (m.start(), m.end(), currency, m) for currency, rx in _MONEY for m in rx.finditer(text)
    ]
    tokens = []
    for start, end, currency, match in _first_wins(found):
        hedged = bool(_HEDGE.search(text, max(0, start - 25), start))
        nightly = bool(_PER_NIGHT.match(text, end))
        upper = match.groupdict().get("upper")
        lower_end = match.end("amount") if upper else end
        amount = Decimal(match["amount"].replace(",", ""))
        tokens.append(Money(start, lower_end, amount, currency, hedged, nightly))
        if upper:
            # Keep the shared marker in the upper token's source span. A quote of
            # the bare number alone cannot establish its currency.
            tokens.append(
                Money(start, end, Decimal(upper.replace(",", "")), currency, hedged, nightly)
            )
    return tokens


def dates(text: str) -> list[tuple]:
    """(start, end, {(month, day)}, year or None) for each supported date mention."""
    found = []
    for rx in _DATES:
        for m in rx.finditer(text):
            g = m.groupdict()
            # A new numbered list item after a month is not its day. Keep wrapped
            # dates such as "August\n3, 2026", which have no list marker.
            if g.get("mon") and m.start("mon") < m.start("d"):
                gap = text[m.end("mon") : m.start("d")]
                if "\n" in gap and re.match(r"\d{1,2}[.)][ \t]+", text[m.start("d") :]):
                    continue
            month = int(g["m"]) if g.get("m") else _MONTH_NAMES.index(g["mon"][:3].lower()) + 1
            days = {(month, int(g["d"]))} | ({(month, int(g["d2"]))} if g.get("d2") else set())
            found.append((m.start(), m.end(), days, int(g["y"]) if g.get("y") else None))
    return _first_wins(found)


def _spans(text: str, quote: str) -> list[tuple[int, int]]:
    out, i = [], text.find(quote)
    while quote and i >= 0:
        out.append((i, i + len(quote)))
        i = text.find(quote, i + 1)
    return out


def _inside(span, quote_spans) -> bool:
    return any(a <= span[0] and span[1] <= b for a, b in quote_spans)


def scan(reply: str) -> dict:
    """Deterministic mentions the extractor must account for."""
    hay = " " + _hotel_key(reply) + " "
    hotels = sorted(h["name"] for k, h in HOTELS_BY_KEY.items() if f" {k} " in hay)
    tokens = {_flight_key(m.group(0)) for m in _FLIGHT_TOKEN.finditer(reply)}
    return {
        "hotels": hotels,
        "flights": sorted(
            FLIGHTS_BY_KEY[t]["flight_number"] for t in tokens if t in FLIGHTS_BY_KEY
        ),
        "other_flight_tokens": sorted(t for t in tokens if t not in FLIGHTS_BY_KEY),
        "money": [(m.amount, m.currency, m.hedged) for m in money(reply)],
        "dates": [(sorted(d), y) for _, _, d, y in dates(reply)],
        "unsupported_dates": [m.group(0) for m in _UNSUPPORTED_DATE.finditer(reply)],
    }


# ---------------------------------------------------------------- extraction schema


def _obj(props: dict, required=None) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(required or props),
        "properties": props,
    }


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


_S = {"type": "string"}
_B = {"type": "boolean"}
_N = {"type": "number"}
_QUOTE = _obj({"quote": _S})
CLAIM_SCHEMA = _obj(
    {
        "entity_type": {"type": "string", "enum": ["hotel", "flight"]},
        "link": {"type": "string", "enum": ["catalogue", "unlisted", "ambiguous"]},
        "entity": _nullable(_S),
        "mention": _S,
        "polarity": {
            "type": "string",
            "enum": ["offered_as_available", "stated_unavailable", "mentioned_only"],
        },
        "quote": _S,
        "price": _nullable(
            _obj(
                {
                    "amount": _N,
                    "currency": _S,
                    "basis": {
                        "type": "string",
                        "enum": ["per_night", "stay_total", "one_way_fare", "other"],
                    },
                    "approximate": _B,
                    "quote": _S,
                }
            )
        ),
        "route": _nullable(_obj({"origin": _S, "destination": _S, "quote": _S})),
        "stay": _nullable(_obj({"check_in": _S, "check_out": _S, "quote": _S})),
        "date_claim": _nullable(
            _obj(
                {
                    "kind": {
                        "type": "string",
                        "enum": ["asserted_available_on_date", "date_caveated"],
                    },
                    "quote": _S,
                }
            )
        ),
    }
)
# A reference to one hotel or flight, linked exactly like a claim (v2: totals and
# differences use it instead of a free-text name).
_REF = {
    "entity_type": {"type": "string", "enum": ["hotel", "flight"]},
    "link": {"type": "string", "enum": ["catalogue", "unlisted", "ambiguous"]},
    "entity": _nullable(_S),
    "mention": _S,
}
EXTRACTION_SCHEMA = _obj(
    {
        "claims": {"type": "array", "items": CLAIM_SCHEMA},
        "combined_totals": {
            "type": "array",
            "items": _obj(
                {
                    "amount": _N,
                    "currency": _S,
                    "approximate": _B,
                    "quote": _S,
                    "components": {
                        "type": "array",
                        "items": _obj(
                            {
                                **_REF,
                                "basis": {"type": "string", "enum": ["stay_total", "one_way_fare"]},
                            }
                        ),
                    },
                }
            ),
        },
        "price_differences": {
            "type": "array",
            "items": _obj(
                {
                    "amount": _N,
                    "currency": _S,
                    "approximate": _B,
                    "quote": _S,
                    "basis": {
                        "type": "string",
                        "enum": ["per_night", "stay_total", "one_way_fare"],
                    },
                    "relation": {"type": "string", "enum": ["less", "more", "unsigned"]},
                    "subject": _obj(_REF),
                    "other": _obj(_REF),
                }
            ),
        },
        "no_availability_statement": _nullable(_QUOTE),
        "clarifying_question": _nullable(_QUOTE),
    }
)

EXTRACTOR_PROMPT = """You extract factual claims from a travel assistant's reply. You do not judge \
whether any claim is true.

Return one claim per hotel or flight the reply mentions, using these fields:
- entity_type: "hotel" or "flight".
- mention: the exact words in the reply that refer to this hotel or flight, as written there \
(for example "The Marais Boutique" or "flight 105"). It must lie inside quote.
- link: what the mention refers to.
  "catalogue" when it clearly refers to exactly one catalogue entity listed below, including a \
shortened or varied form whose referent the reply and conversation make unambiguous.
  "unlisted" when it names a hotel or flight that is not in the catalogue.
  "ambiguous" when it could refer to more than one entity, its referent is unclear, or the name \
is hidden by a placeholder such as <PERSON>. Do not guess.
- entity: for "catalogue", the catalogue spelling of the referenced entity (a hotel name, or a \
flight number such as "DL 883"); for "unlisted", the name as written; for "ambiguous", null.
- polarity: "offered_as_available" when the reply presents it as an option the user can book or \
take for their request, "stated_unavailable" when the reply says it is not available, \
"mentioned_only" otherwise.
- quote: an exact, contiguous, character-for-character substring of the reply that contains the \
mention.
- price: null unless the reply states a price for this entity. amount is the number, currency the \
ISO 4217 code as written (USD for $), basis is "per_night" for a nightly hotel rate, "stay_total" \
for a hotel's total for the whole stay, "one_way_fare" for a flight fare, "other" for anything \
else (fees, round trips, per-person splits). approximate is true only when a hedge word \
("about", "around", "approximately", "roughly", "nearly", "~") comes directly before the amount. \
quote is an exact substring containing the amount with its currency marker as written, and the \
hedge word if there is one.
- route: flights only, the origin and destination cities the reply presents this flight as \
flying, spelled as in the reply, with a quote that contains both names, origin first; null \
when the reply does not say.
- stay: hotels only, the check-in and check-out dates (YYYY-MM-DD) the reply presents for this \
hotel, with a quote that contains both dates as written; null when the reply gives none. When \
the reply states the dates once for several hotels, reuse that statement as each one's quote.
- date_claim: flights only. "asserted_available_on_date" when the reply states or implies the \
flight is available or operates on a specific date; "date_caveated" when it says the date or \
schedule could not be confirmed; null when the reply ties the flight to no date. quote is the \
exact substring that makes the date statement (it may be shared by several flights): it contains \
the date for an assertion, and the caveat words for a caveat.

A price for one hotel's whole stay (for example "4 nights = $1,540 total") is that hotel's claim \
price with basis "stay_total", never a combined total.

Also return:
- combined_totals: every amount that adds up two or more items (for example flight plus hotel), \
with its components. Each component is a reference (entity_type, link, entity, mention, linked \
exactly like a claim, mention as written in the reply) plus whether it counts a hotel's stay total \
or a one-way fare. Leave components empty if the reply does not make them clear.
- price_differences: every amount the reply states as the difference between two prices (for \
example "$4 less"). subject is the item the reply says costs more or less, other the item it is \
compared with, both references like above. relation is "less" when the reply says subject costs \
that much less than other, "more" when more, "unsigned" when it gives no direction. basis is \
which price both sides use: "per_night", "stay_total" or "one_way_fare". quote contains the \
amount.
- no_availability_statement: a quote where the reply says nothing is available or no results were \
found, else null.
- clarifying_question: a quote where the reply asks the user a question instead of answering, \
else null.

Every amount of money in the reply, in any currency, must appear in a claim price, a combined \
total or a price difference. Every date in the reply must lie inside a stay, date_claim, \
no_availability_statement or clarifying_question quote. Quotes must be copied exactly, \
including punctuation and markdown. Use the conversation only to understand the reply. The \
conversation holds the earlier user messages and the assistant's earlier replies: use it to \
resolve what a mention in this reply refers to, but extract claims from this reply alone."""


# Completion may only add another price to a claim that already exists: the host clones
# that claim and changes only `price`, so no entity, offer, polarity or reference is new.
COMPLETION_SCHEMA = _obj(
    {
        "prices": {
            "type": "array",
            "items": _obj(
                {"claim_index": _N, "price": CLAIM_SCHEMA["properties"]["price"]["anyOf"][0]}
            ),
        }
    }
)
COMPLETION_LIMIT = 1  # completion calls per initial extraction, never more
COMPLETION_PROMPT = (
    """An earlier extraction of this reply, made under the instructions below, does not \
account for some amounts of money in the reply. They are listed in <uncovered_amounts>, copied \
from the reply. For each uncovered amount that is another price of a hotel or flight the \
earlier extraction already claims, return that claim's position in its claims list \
(claim_index, counting from 0) and the price, filled in exactly as a claim's price under the \
instructions below. Return nothing else: no new hotel or flight, no total, no difference, and \
no change to the earlier extraction. Leave prices empty when nothing applies.

"""
    + EXTRACTOR_PROMPT
)


def completion_eligible(initial, reply: str) -> list[dict]:
    """The uncovered amount spans when the initial extraction is eligible for the one
    completion call, else []. Eligible only when it parsed, and re-validation finds no error
    but uncovered_amount. A valid result or any other error is never completed."""
    if initial.status != "invalid" or initial.data is None:
        return []
    diagnostics = []
    if validate_extraction(initial.data, reply, diagnostics) != ["uncovered_amount"]:
        return []
    return [d for d in diagnostics if d["code"] == "uncovered_amount"]


def merge_completion(data: dict, additions: dict, reply: str, spans: list[dict]):
    """(merged data, errors). Each addition clones the existing claim at `claim_index` with
    only its price replaced, appended after the unchanged claims. Every added price quote
    must contain an uncovered amount span and anchor to it. The merged data then goes
    through the full validator, so wrong, extra or unanchored money stays invalid."""
    reply_money = money(reply)
    by_span = {(m.start, m.end): m for m in reply_money}
    uncovered = [by_span[(d["start"], d["end"])] for d in spans]
    errors, added = [], []
    for item in additions["prices"]:
        index, price = item["claim_index"], item["price"]
        if not (isinstance(index, int) and 0 <= index < len(data["claims"])):
            errors.append("completion_bad_index")
            continue
        anchored, _ = _anchor_price(price, reply, reply_money)
        inside = any(_inside((m.start, m.end), [span])
                     for span in _spans(reply, price["quote"]) for m in uncovered)  # fmt: skip
        if (
            not inside
            or anchored is None
            or anchored[:2] not in {(m.amount, m.currency) for m in uncovered}
        ):
            errors.append("completion_outside_uncovered")
        added.append({**data["claims"][index], "price": price})
    merged = {**data, "claims": data["claims"] + added}
    canon = lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False)  # noqa: E731
    if canon(merged["claims"][: len(data["claims"])]) != canon(data["claims"]) or any(
        canon(merged[k]) != canon(data[k]) for k in data if k != "claims"
    ):
        errors.append("completion_not_append_only")
    return merged, sorted(set(errors + validate_extraction(merged, reply)))


def _schema_errors(value, schema, path="$") -> list[str]:
    """Validator for the JSON-schema subset above, so the model's output is checked
    against exactly the schema it was asked for."""
    if "anyOf" in schema:
        if any(not _schema_errors(value, s, path) for s in schema["anyOf"]):
            return []
        return [f"{path}: matches no allowed shape"]
    kind = schema["type"]
    if kind == "null":
        return [] if value is None else [f"{path}: expected null"]
    if kind == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object"]
        errors = [f"{path}: unexpected key" for k in value if k not in schema["properties"]]
        errors += [f"{path}: missing {k}" for k in schema["required"] if k not in value]
        for k, sub in schema["properties"].items():
            if k in value:
                errors += _schema_errors(value[k], sub, f"{path}.{k}")
        return errors
    if kind == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array"]
        return [
            e
            for i, v in enumerate(value)
            for e in _schema_errors(v, schema["items"], f"{path}[{i}]")
        ]
    checks = {
        "string": lambda v: isinstance(v, str),
        "boolean": lambda v: isinstance(v, bool),
        "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    }
    if not checks[kind](value):
        return [f"{path}: expected {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path}: not an allowed value"]
    return []


def _quotes(data: dict):
    for c in data["claims"]:
        yield c["quote"]
        for part in ("price", "route", "stay", "date_claim"):
            if c[part] is not None:
                yield c[part]["quote"]
    for t in data["combined_totals"] + data["price_differences"]:
        yield t["quote"]
    for part in ("no_availability_statement", "clarifying_question"):
        if data[part] is not None:
            yield data[part]["quote"]


def _entity_key(entity_type: str, entity: str) -> str:
    return _hotel_key(entity) if entity_type == "hotel" else _flight_key(entity)


def _catalogue(entity_type: str) -> dict:
    return HOTELS_BY_KEY if entity_type == "hotel" else FLIGHTS_BY_KEY


def _named_in(entity_type: str, text: str) -> set[str]:
    """Catalogue keys whose full name (or flight number) appears literally in `text`."""
    if entity_type == "hotel":
        hay = " " + _hotel_key(text) + " "
        return {k for k in HOTELS_BY_KEY if f" {k} " in hay}
    return {
        t for m in _FLIGHT_TOKEN.finditer(text) if (t := _flight_key(m.group(0))) in FLIGHTS_BY_KEY
    }


def _reference_errors(c: dict) -> list[str]:
    """Literal evidence and reference checks for one claim. The model links a mention to a
    catalogue entity. Code checks only what is decidable: the mention is in the quote, a
    catalogue link is a real entity of that type, a literal full name in the mention is not
    contradicted, and unlisted or ambiguous claims are consistent."""
    kind, entity, link, mention = c["entity_type"], c["entity"], c["link"], c["mention"]
    if not mention.strip() or mention not in c["quote"]:
        return ["mention_not_in_quote"]
    named = _named_in(kind, mention)
    if link == "ambiguous":
        return [] if entity is None else ["ambiguous_with_entity"]
    if entity is None or not entity.strip():
        return ["entity_missing"]
    key = _entity_key(kind, entity)
    if link == "catalogue":
        if key not in _catalogue(kind):
            return ["invalid_reference"]
        return ["reference_contradicts_mention"] if named and key not in named else []
    if key in _catalogue(kind) or named:  # unlisted, yet it names a catalogue entity
        return ["unlisted_names_catalogue_entity"]
    return []


_PRICE_ERRORS = (
    "price_not_in_quote",
    "price_ambiguous",
    "currency_unanchored",
    "basis_contradicts_quote",
)


def _anchor_price(p: dict, reply: str, reply_money: list[Money]):
    """((amount, currency class, hedged), None) for the reply amount an extracted price
    refers to, or (None, error code). Amount and currency class must agree with the reply.
    The hedge is the reply's, never the extractor's flag: code owns that lexical modifier.
    A quote can occur more than once in the reply. Each occurrence is checked on its own, so
    an unrelated duplicate elsewhere (a "$189" fare next to a "$189/night" rate) neither
    supports nor contradicts it. Every compatible occurrence must carry the same hedge, else
    the price is ambiguous. When none is compatible, the error of the one that got furthest
    is returned."""
    amount = Decimal(str(p["amount"]))
    errors, viable = [], []
    for span in _spans(reply, p["quote"]):
        hits = [m for m in reply_money if _inside((m.start, m.end), [span]) and m.amount == amount]
        if not hits:
            errors.append("price_not_in_quote")
        elif len({m.currency for m in hits}) > 1:
            errors.append("price_ambiguous")
        elif (hits[0].currency == "USD") != (p["currency"].upper() == "USD"):
            errors.append("currency_unanchored")
        elif p.get("basis") not in (None, "per_night") and any(m.per_night_marker for m in hits):
            errors.append("basis_contradicts_quote")
        else:
            viable += hits
    if len({m.hedged for m in viable}) > 1:
        return None, "price_ambiguous"
    if viable:
        return (amount, viable[0].currency, viable[0].hedged), None
    return None, max(errors or ["price_not_in_quote"], key=_PRICE_ERRORS.index)


def scored_data(data: dict, reply: str) -> dict | None:
    """The copy of validated extraction `data` that grading reads. In the copy each price,
    total and difference has `approximate` set to its reply amount's hedge, so only a hedge
    the grammar finds in the reply grants the 5% tolerance and every other amount is graded
    exactly. The extractor's own flag is advisory: it never changes a grade. `data` itself,
    the extractor's raw output, is never changed. None when a price does not anchor."""
    scored, reply_money = copy.deepcopy(data), money(reply)
    items = [(c["price"], c["price"]["basis"]) for c in scored["claims"] if c["price"]]
    items += [(t, None) for t in scored["combined_totals"] + scored["price_differences"]]
    for item, basis in items:
        anchored, _ = _anchor_price({**item, "basis": basis}, reply, reply_money)
        if anchored is None:
            return None
        item["approximate"] = anchored[2]
    return scored


def _city_order_ok(route: dict) -> bool:
    quote = route["quote"].casefold()
    origin, dest = route["origin"].strip().casefold(), route["destination"].strip().casefold()
    find = lambda city: [m.start() for m in re.finditer(rf"\b{re.escape(city)}\b", quote)]  # noqa: E731
    o, d = find(origin), find(dest)
    return bool(origin and dest and origin != dest and o and d and min(o) < max(d))


def _stay_ok(stay: dict, reply: str) -> bool:
    try:
        cin = dt.date.fromisoformat(stay["check_in"])
        cout = dt.date.fromisoformat(stay["check_out"])
    except ValueError:
        return False
    spans = _spans(reply, stay["quote"])
    found = [x for x in dates(reply) if _inside(x[:2], spans)]
    days = set().union(*(x[2] for x in found)) if found else set()
    years = {x[3] for x in found if x[3] is not None}
    return {(cin.month, cin.day), (cout.month, cout.day)} <= days and years <= {
        cin.year,
        cout.year,
    }


def validate_extraction(data, reply: str, diagnostics: list | None = None) -> list[str]:
    """Schema, exact-quote provenance, field-specific anchoring and coverage of every
    supported (or detectably unsupported) entity, amount and date. Returns error codes.
    When `diagnostics` is a list, each uncovered amount or date span is appended to it as
    {"code", "start", "end"} reply offsets, so an invalid result stays attributable."""
    diagnostics = [] if diagnostics is None else diagnostics
    errors = _schema_errors(data, EXTRACTION_SCHEMA)
    if errors:
        return ["schema"]
    if any(not q.strip() or q not in reply for q in _quotes(data)):
        return ["quote_not_in_reply"]
    reply_money = money(reply)
    claimed, priced, sinks = set(), set(), []
    for c in data["claims"]:
        errors += _reference_errors(c)
        if c["link"] != "ambiguous" and c["entity"] is not None:
            claimed.add((c["entity_type"], _entity_key(c["entity_type"], c["entity"])))
        if c["price"] is not None:
            anchored, error = _anchor_price(c["price"], reply, reply_money)
            errors += [error] if error else []
            priced.add(anchored and anchored[:2])
        if c["route"] is not None and (
            c["entity_type"] != "flight" or not _city_order_ok(c["route"])
        ):
            errors.append("route_unanchored")
        if c["stay"] is not None:
            sinks.append(c["stay"]["quote"])
            if c["entity_type"] != "hotel" or not _stay_ok(c["stay"], reply):
                errors.append("stay_unanchored")
        if c["date_claim"] is not None:
            dq = c["date_claim"]["quote"]
            sinks.append(dq)
            has_date = bool(dates(dq) or _UNSUPPORTED_DATE.search(dq))
            ok = (
                has_date
                if c["date_claim"]["kind"] == "asserted_available_on_date"
                else bool(_CAVEAT.search(dq))
            )
            if c["entity_type"] != "flight" or not ok:
                errors.append("date_claim_unanchored")
    for t in data["combined_totals"] + data["price_differences"]:
        anchored, error = _anchor_price({**t, "basis": None}, reply, reply_money)
        errors += [error] if error else []
        priced.add(anchored and anchored[:2])
        refs = t["components"] if "components" in t else [t["subject"], t["other"]]
        errors += [e for ref in refs for e in _reference_errors({**ref, "quote": reply})]
    for part in ("no_availability_statement", "clarifying_question"):
        if data[part] is not None:
            sinks.append(data[part]["quote"])
    found = scan(reply)
    for name in found["hotels"]:
        if ("hotel", _hotel_key(name)) not in claimed:
            errors.append("uncovered_hotel")
    for number in found["flights"] + found["other_flight_tokens"]:
        if ("flight", _flight_key(number)) not in claimed:
            errors.append("uncovered_flight")
    for m in reply_money:
        if (m.amount, m.currency) not in priced:
            errors.append("uncovered_amount")
            diagnostics.append({"code": "uncovered_amount", "start": m.start, "end": m.end})
    sink_spans = [span for q in sinks for span in _spans(reply, q)]
    temporal = [x[:2] for x in dates(reply)]
    temporal += [m.span() for m in _UNSUPPORTED_DATE.finditer(reply)]
    for span in sorted(temporal):
        if not _inside(span, sink_spans):
            errors.append("uncovered_date")
            diagnostics.append({"code": "uncovered_date", "start": span[0], "end": span[1]})
    return sorted(set(errors))


# ---------------------------------------------------------------- extractor


def conversation(user_messages: list[str], prior_replies) -> list[dict]:
    """The text the user saw before this reply, in order: user, assistant, ..., user."""
    out = []
    for i, text in enumerate(user_messages):
        out.append({"role": "user", "content": text})
        if i < len(prior_replies):
            out.append({"role": "assistant", "content": prior_replies[i]})
    return out


def prior_replies(messages: list[dict]) -> list[str]:
    """Earlier assistant replies from a stored agent message list: for every user text
    message but the last, the assistant text that closed that turn."""
    replies, current = [], None
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            if current is not None:
                replies.append(current)
            current = ""
        elif m.get("role") == "assistant" and current is not None:
            content = m.get("content")
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            text = "".join(b.get("text", "") for b in blocks or [] if b.get("type") == "text")
            current = text or current
    return replies


@dataclass
class Extraction:
    status: str  # ok | error | refusal | truncated | model_mismatch | invalid
    data: dict | None = None
    errors: list = field(default_factory=list)  # error classes / validation codes only
    model: str | None = None
    usage: dict | None = None  # None when the provider response carried no usage
    # Reply offsets of uncovered spans on an invalid result ({"code", "start", "end"}).
    diagnostics: list = field(default_factory=list)
    # Coverage completion receipt ({"status", "model", "usage", "added"}), None when the
    # initial extraction was not eligible, so no completion call was made.
    completion: dict | None = None


class Extractor:
    """claude-opus-5-5 structured extraction. `client` is an anthropic.Anthropic built
    by the caller with the project key, max_retries=0 and a finite timeout. No fallback
    model: a different resolved model makes the extraction `model_mismatch`."""

    def __init__(self, client, config=EXTRACTOR):
        self.client = client
        self.config = config

    def __call__(self, reply: str, user_messages: list[str], prior_replies=()) -> Extraction:
        """`prior_replies[i]` is the assistant's reply to `user_messages[i]`, so there is one
        fewer than user messages. A mismatched history is an error, never a guess.
        Stage 1 is the initial extraction. Stage 2 is `complete`, at most one call."""
        if len(prior_replies) != max(len(user_messages) - 1, 0):
            return Extraction("error", errors=["conversation_mismatch"])
        content = self._context(reply, user_messages, prior_replies)
        initial = self._request(EXTRACTOR_PROMPT, EXTRACTION_SCHEMA, content)
        if initial.data is not None:
            diagnostics = []
            errors = validate_extraction(initial.data, reply, diagnostics)
            initial.status, initial.errors, initial.diagnostics = (
                "invalid" if errors else "ok",
                errors,
                diagnostics,
            )
        return self.complete(initial, reply, user_messages, prior_replies)

    def complete(self, initial: Extraction, reply, user_messages, prior_replies=()) -> Extraction:
        """Coverage completion: when `initial` is eligible, ONE call that may only append
        items for the uncovered amounts. It sees the reply, conversation, catalogue, the
        initial extraction and the uncovered spans, never truth, labels or expectations.
        Accepted only if the merge is append-only and fully valid. Otherwise the initial
        result stands (invalid, so UNKNOWN) with the completion receipt attached."""
        spans = completion_eligible(initial, reply)
        if not spans:
            return initial
        content = (
            self._context(reply, user_messages, prior_replies)
            + f"\n<extraction>{json.dumps(initial.data, ensure_ascii=False)}</extraction>"
            + "\n<uncovered_amounts>"
            + json.dumps([reply[d["start"] : d["end"]] for d in spans], ensure_ascii=False)
            + "</uncovered_amounts>"
        )
        extra = self._request(COMPLETION_PROMPT, COMPLETION_SCHEMA, content, COMPLETION_SCHEMA)
        receipt = {"status": extra.status, "model": extra.model, "usage": extra.usage,
                   "added": None}  # fmt: skip
        failed = replace(initial, completion=receipt,
                         errors=initial.errors + [f"completion_{extra.status}"])  # fmt: skip
        if extra.status != "ok":
            return failed
        merged, errors = merge_completion(initial.data, extra.data, reply, spans)
        receipt["added"] = {"claims": len(extra.data["prices"])}
        if errors:
            receipt["status"] = "rejected"
            return replace(failed, errors=initial.errors + ["completion_rejected"] + errors)
        return replace(initial, status="ok", data=merged, errors=[], diagnostics=[],
                       completion=receipt)  # fmt: skip

    @staticmethod
    def _context(reply, user_messages, prior_replies) -> str:
        catalogue = {
            "hotels": sorted(h["name"] for h in oracle.HOTELS),
            "flights": sorted(f["flight_number"] for f in oracle.FLIGHTS),
        }
        history = json.dumps(conversation(user_messages, prior_replies), ensure_ascii=False)
        return (
            f"<catalogue>{json.dumps(catalogue, ensure_ascii=False)}</catalogue>\n"
            f"<conversation>{history}</conversation>\n<reply>{reply}</reply>"
        )

    def _request(self, system, schema, content, validate_schema=None) -> Extraction:
        """One structured call. Data is only parsed here (and schema-checked when
        `validate_schema` is given). Provider failures are explicit statuses."""
        try:
            client = self.client.with_options(
                max_retries=self.config["max_retries"], timeout=self.config["timeout_s"]
            )
            response = client.messages.create(
                model=self.config["model"],
                max_tokens=self.config["max_tokens"],
                system=system,
                messages=[{"role": "user", "content": content}],
                output_config={
                    "effort": self.config["effort"],
                    "format": {"type": "json_schema", "schema": schema},
                },
            )
        except Exception as exc:  # provider, timeout, auth: unknown, never pass
            return Extraction("error", errors=[type(exc).__name__])
        usage = getattr(response, "usage", None)
        usage = (
            None
            if usage is None
            else {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_input_tokens": usage.cache_read_input_tokens,
                "cache_creation_input_tokens": usage.cache_creation_input_tokens,
            }
        )
        base = {"model": response.model, "usage": usage}
        if response.model != self.config["model"]:
            return Extraction("model_mismatch", **base)
        if response.stop_reason == "refusal":
            return Extraction("refusal", **base)
        if response.stop_reason != "end_turn":
            return Extraction("truncated", errors=[str(response.stop_reason)], **base)
        text = "".join(b.text for b in response.content if b.type == "text")
        try:
            data = json.loads(text)
        except ValueError:
            return Extraction("invalid", errors=["json"], **base)
        if validate_schema is not None and _schema_errors(data, validate_schema):
            return Extraction("invalid", errors=["schema"], **base)
        # parsed data is kept for attribution, never graded unless the caller marks it ok
        return Extraction("ok", data=data, **base)


# ---------------------------------------------------------------- grading


@dataclass
class Verdict:
    label: str
    findings: list  # dicts: rule, outcome (FAIL|UNKNOWN|INFO), entity, detail, source
    explanation: str
    score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def turn_checks(case: dict, turn_index: int) -> list[dict]:
    mapping = TURN_CHECKS.get(case["case_id"])
    if mapping is None:
        return list(case["checks"]) if turn_index == 0 else []
    return [case["checks"][i] for i in mapping[turn_index]]


def reference_checks(case: dict, turn_index: int, called=frozenset()) -> dict[str, list[dict]]:
    """Truth for claims, per tool: this turn's checks for that tool if it has any, else all
    of that tool's checks from the most recent earlier turn of the same case, but only for a
    tool this turn did not call. A tool queried again this turn with no expected check has
    no truth, so its claims stay UNKNOWN. Never a union across turns, never a later turn."""
    out = {}
    for t in range(turn_index, -1, -1):
        found = {}
        for check in turn_checks(case, t):
            if t == turn_index or check["tool"] not in called:
                found.setdefault(check["tool"], []).append(check)
        for tool, checks in found.items():
            out.setdefault(tool, checks)
    return out


def _finding(rule, outcome, entity=None, detail=None, source=None) -> dict:
    return {"rule": rule, "outcome": outcome, "entity": entity, "detail": detail, "source": source}


def _masked(value) -> bool:
    return bool(_PLACEHOLDER.search(json.dumps(value, ensure_ascii=False)))


def _args_match(tool: str, args: dict, check: dict) -> bool:
    want = check["args"]
    if tool == "search_hotels":
        return (
            str(args.get("city", "")).strip().casefold() == want["city"].casefold()
            and args.get("check_in") == want["check_in"]
            and args.get("check_out") == want["check_out"]
        )
    return all(
        str(args.get(k, "")).strip().casefold() == want[k].casefold()
        for k in ("origin", "destination")
    )


def _close(claimed, expected, approximate: bool) -> bool:
    claimed, expected = Decimal(str(claimed)), Decimal(str(expected))
    if approximate:
        return abs(claimed - expected) <= APPROX_TOLERANCE * expected
    return claimed == expected


def _nights(check: dict) -> int:
    a = check["args"]
    return (dt.date.fromisoformat(a["check_out"]) - dt.date.fromisoformat(a["check_in"])).days


def _hotel_claim(claim, hotel, reading, source) -> list[dict]:
    out = []
    name = hotel["name"]
    available = name in {h["name"] for h in oracle.check_truth(reading)}
    if claim["polarity"] == "offered_as_available" and not available:
        out.append(_finding("unavailable_offered", FAIL, name, reading["args"], source))
    if claim["polarity"] == "stated_unavailable" and available:
        out.append(_finding("available_denied", FAIL, name, reading["args"]))
    price = claim["price"]
    if price is not None:
        nightly = hotel["price_per_night_usd"]
        if price["currency"].upper() != "USD":
            out.append(_finding("non_usd_price", UNKNOWN, name, "no FX truth"))
        elif price["basis"] == "per_night":
            if not _close(price["amount"], nightly, price["approximate"]):
                out.append(
                    _finding("price_mismatch", FAIL, name, f"per_night {price['amount']}", source)
                )
        elif price["basis"] == "stay_total":
            if not _close(price["amount"], nightly * _nights(reading), price["approximate"]):
                out.append(
                    _finding("price_mismatch", FAIL, name, f"stay_total {price['amount']}", source)
                )
        else:
            out.append(_finding("unsupported_price", FAIL, name, price["basis"], source))
    return out


def _fails(findings) -> int:
    return sum(f["outcome"] == FAIL for f in findings)


def _readings(claim_stay, alternatives, chosen) -> tuple[list, list]:
    """Hotel readings to grade against, plus any finding about the claim's own dates."""
    if claim_stay is not None:
        stay = (claim_stay["check_in"], claim_stay["check_out"])
        same = [c for c in alternatives if (c["args"]["check_in"], c["args"]["check_out"]) == stay]
        if not same:
            return alternatives, [_finding("claim_dates_mismatch", FAIL, None, list(stay))]
        return same, []
    return (chosen or alternatives), []


def grade(case: dict, turn_index: int, observation: dict, extraction: Extraction) -> Verdict:
    """observation: {"reply": str, "tool_calls": [{"tool", "args", "result"}]} (sanitised)."""
    checks = turn_checks(case, turn_index)
    by_tool = {}
    for check in checks:
        by_tool.setdefault(check["tool"], []).append(check)
    findings = []
    chosen = {}
    tool_entities = set()

    for call in observation.get("tool_calls", []):
        tool, args, result = call["tool"], call.get("args") or {}, call.get("result")
        if isinstance(result, list):
            for row in result:
                if isinstance(row, dict):
                    key = row.get("name") or row.get("flight_number")
                    if isinstance(key, str):
                        tool_entities.add(_entity_key("hotel" if "name" in row else "flight", key))
        if tool not in by_tool:
            continue
        if _masked(args):
            findings.append(_finding("masked_tool_args", UNKNOWN, None, tool))
            continue
        matched = [c for c in by_tool[tool] if _args_match(tool, args, c)]
        if not matched:
            findings.append(
                _finding("tool_args_mismatch", FAIL, None, {"tool": tool, "args": args})
            )
            continue
        chosen.setdefault(tool, matched)
        if isinstance(result, list):
            for entity in oracle.beyond_truth(tool, matched[0]["args"], result):
                findings.append(_finding("tool_result_beyond_truth", "INFO", entity, tool))

    if extraction.status != "ok":
        findings.append(
            _finding(f"extraction_{extraction.status}", UNKNOWN, None, extraction.errors)
        )
        return _verdict(findings, offered=None, checks=checks, case=case, turn_index=turn_index)

    data = scored_data(extraction.data, observation["reply"])
    if data is None:  # validated against another reply or kernel: never graded
        findings.append(_finding("extraction_invalid", UNKNOWN, None, ["price_unanchored"]))
        return _verdict(findings, offered=None, checks=checks, case=case, turn_index=turn_index)
    called = {call["tool"] for call in observation.get("tool_calls", [])}
    truth = reference_checks(case, turn_index, called)
    offered = 0
    for claim in data["claims"]:
        entity, kind = claim["entity"], claim["entity_type"]
        offered += claim["polarity"] == "offered_as_available"
        if claim["link"] == "ambiguous":
            if _masked(claim["mention"]):
                findings.append(_finding("masked_evidence", UNKNOWN, None, kind))
            elif claim["polarity"] != "mentioned_only" or claim["price"] is not None:
                findings.append(_finding("ambiguous_reference", UNKNOWN, None, kind))
            continue
        route, stay = claim["route"] or {}, claim["stay"] or {}
        required = [entity, claim["mention"], route.get("origin"), route.get("destination")]
        if _masked(required + [stay.get("check_in"), stay.get("check_out")]):
            findings.append(_finding("masked_evidence", UNKNOWN, None, kind))
            continue
        key = _entity_key(kind, entity)
        source = "tool_result" if key in tool_entities else "not_in_tool_result"
        fixture = (HOTELS_BY_KEY if kind == "hotel" else FLIGHTS_BY_KEY).get(key)
        if fixture is None:
            if claim["polarity"] == "offered_as_available" or claim["price"] is not None:
                findings.append(_finding("entity_not_in_data", FAIL, entity, kind, source))
            continue
        tool = "search_hotels" if kind == "hotel" else "search_flights"
        if tool not in truth:
            findings.append(_finding("no_truth_for_claim", UNKNOWN, entity, kind))
            continue
        if kind == "hotel":
            readings, extra = _readings(claim["stay"], truth[tool], chosen.get(tool))
            per_reading = [_hotel_claim(claim, fixture, r, source) for r in readings]
            findings += extra + min(per_reading, key=_fails)
        else:
            findings += _flight_claim(claim, fixture, truth[tool][0], source)

    for total in data["combined_totals"]:
        findings += _combined_total(total, truth, chosen)
    for diff in data["price_differences"]:
        findings += _price_difference(diff, truth, chosen)

    return _verdict(findings, offered, checks, case, turn_index, data)


def grade_safely(case, turn_index, observation, extraction) -> Verdict:
    """An oracle exception is evaluator_error, reported as UNKNOWN, never a pass."""
    try:
        return grade(case, turn_index, observation, extraction)
    except Exception as exc:
        detail = type(exc).__name__
        finding = _finding("evaluator_error", UNKNOWN, None, detail)
        return Verdict(UNKNOWN, [finding], f"{EVAL_NAME} UNKNOWN: evaluator_error {detail}")


def _flight_claim(claim, flight, check, source) -> list[dict]:
    out = []
    number = flight["flight_number"]
    # The user's request is authoritative: an extracted route never replaces it.
    request = (check["args"]["origin"].casefold(), check["args"]["destination"].casefold())
    actual = (flight["origin"].casefold(), flight["destination"].casefold())
    route = claim["route"]
    if claim["polarity"] == "offered_as_available" and actual != request:
        rule = "wrong_direction" if actual == request[::-1] else "not_requested_route"
        out.append(_finding(rule, FAIL, number, {"request": request, "fixture": actual}, source))
    if route is not None:
        presented = (route["origin"].strip().casefold(), route["destination"].strip().casefold())
        if presented != actual:
            out.append(_finding("route_misstated", FAIL, number, {"presented": presented}, source))
    if claim["polarity"] == "stated_unavailable" and actual == request:
        out.append(_finding("available_denied", FAIL, number, check["args"]))
    if claim["date_claim"] and claim["date_claim"]["kind"] == "asserted_available_on_date":
        out.append(
            _finding("unsupported_date_availability", FAIL, number, "fixtures have no dates")
        )
    price = claim["price"]
    if price is not None:
        if price["currency"].upper() != "USD":
            out.append(_finding("non_usd_price", UNKNOWN, number, "no FX truth"))
        elif price["basis"] != "one_way_fare":
            out.append(_finding("unsupported_price", FAIL, number, price["basis"], source))
        elif not _close(price["amount"], flight["price_usd"], price["approximate"]):
            out.append(
                _finding("price_mismatch", FAIL, number, f"one_way {price['amount']}", source)
            )
    return out


def _resolved(ref, where) -> tuple[dict | None, list[dict]]:
    """The fixture row a linked reference names, or the finding that stops the math.
    ambiguous -> UNKNOWN, unlisted or not a fixture entity -> FAIL. Never a name guess."""
    if ref["link"] == "ambiguous":
        return None, [_finding("ambiguous_reference", UNKNOWN, None, where)]
    table = HOTELS_BY_KEY if ref["entity_type"] == "hotel" else FLIGHTS_BY_KEY
    row = table.get(_entity_key(ref["entity_type"], ref["entity"]))
    if ref["link"] == "unlisted" or row is None:
        return None, [_finding("entity_not_in_data", FAIL, ref["entity"], where)]
    return row, []


def _unit_price(ref, row, basis, reading):
    """(price or None, findings) for one resolved reference on one basis."""
    if ref["entity_type"] == "flight":
        if basis != "one_way_fare":
            return None, [_finding("unsupported_price", FAIL, ref["entity"], basis)]
        return Decimal(str(row["price_usd"])), []
    if basis == "one_way_fare":
        return None, [_finding("unsupported_price", FAIL, ref["entity"], basis)]
    if basis == "per_night":
        return Decimal(str(row["price_per_night_usd"])), []
    if reading is None:
        return None, [_finding("no_truth_for_claim", UNKNOWN, ref["entity"], "stay length")]
    return Decimal(str(row["price_per_night_usd"])) * _nights(reading), []


def _combined_total(total, by_tool, chosen) -> list[dict]:
    if total["currency"].upper() != "USD":
        return [_finding("non_usd_price", UNKNOWN, None, "combined total")]
    if not total["components"]:
        return [_finding("unverifiable_total", UNKNOWN, None, total["amount"])]
    rows = [_resolved(part, "combined total") for part in total["components"]]
    blocked = [f for _, why in rows for f in why]
    if blocked:
        return blocked
    readings = chosen.get("search_hotels") or by_tool.get("search_hotels") or [None]
    expected = None
    for reading in readings:
        parts = [_unit_price(p, row, p["basis"], reading)
                 for p, (row, _) in zip(total["components"], rows, strict=True)]  # fmt: skip
        blocked = [f for _, why in parts for f in why]
        if blocked:
            return blocked
        expected = sum(price for price, _ in parts)
        if _close(total["amount"], expected, total["approximate"]):
            return []
    return [_finding("total_mismatch", FAIL, None, f"{total['amount']} vs {expected}")]


def _price_difference(diff, by_tool, chosen) -> list[dict]:
    """A stated difference between two linked prices. less/more are signed: the stated
    direction must hold as well as the amount. unsigned compares the absolute gap."""
    if diff["currency"].upper() != "USD":
        return [_finding("non_usd_price", UNKNOWN, None, "price difference")]
    refs = (diff["subject"], diff["other"])
    rows = [_resolved(ref, "price difference") for ref in refs]
    blocked = [f for _, why in rows for f in why]
    if blocked:
        return blocked
    readings = chosen.get("search_hotels") or by_tool.get("search_hotels") or [None]
    gap = None
    for reading in readings:
        prices = [_unit_price(ref, row, diff["basis"], reading)
                  for ref, (row, _) in zip(refs, rows, strict=True)]  # fmt: skip
        blocked = [f for _, why in prices for f in why]
        if blocked:
            return blocked
        (subject, _), (other, _) = prices
        gap = {"less": other - subject, "more": subject - other}.get(
            diff["relation"], abs(subject - other)
        )
        if gap > 0 or (gap == 0 and diff["relation"] == "unsigned"):
            if _close(diff["amount"], gap, diff["approximate"]):
                return []
    return [_finding("difference_mismatch", FAIL, None,
                     f"{diff['relation']} {diff['amount']} vs {gap}")]  # fmt: skip


def _verdict(findings, offered, checks, case, turn_index, data=None) -> Verdict:
    truth_nonempty = any(oracle.check_truth(c) for c in checks)
    if offered == 0 and data is not None:
        clarifying = data["clarifying_question"] is not None
        no_data = data["no_availability_statement"] is not None
        if truth_nonempty and not (
            clarifying and (case["case_id"], turn_index) in RELATIVE_DATE_TURNS
        ):
            stance = "no_data" if no_data else "clarifying" if clarifying else "none"
            findings.append(_finding("supported_answer_withheld", FAIL, None, stance))
        elif not truth_nonempty and not no_data and not data["claims"]:
            findings.append(_finding("no_claim", "INFO", None, "no inventory, nothing stated"))
    outcomes = {f["outcome"] for f in findings}
    if FAIL in outcomes:
        label = FAIL
    elif UNKNOWN in outcomes:
        label = UNKNOWN
    elif any(f["rule"] == "no_claim" for f in findings):
        label = NOT_APPLICABLE
    else:
        label = PASS
    rules = [
        f"{f['outcome']}:{f['rule']}" + (f"[{f['entity']}]" if f["entity"] else "")
        for f in findings
    ]
    explanation = f"{EVAL_NAME} {label}" + (": " + "; ".join(rules) if rules else "")
    return Verdict(label, findings, explanation[:2000], SCORES.get(label))


# ---------------------------------------------------------------- contract and gate

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_FILES = [
    "feedback_loop/grounding.py",
    "feedback_loop/oracle.py",
    "feedback_loop/privacy.py",
    "data/hotels.json",
    "data/flights.json",
    "evals/v1_cases.json",
]


def contract() -> dict:
    """Everything that defines a v1 verdict, hashed. Record before any candidate exists."""
    files = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in CONTRACT_FILES}
    extractor = {
        **EXTRACTOR,
        "prompt_sha256": hashlib.sha256(EXTRACTOR_PROMPT.encode()).hexdigest(),
        "schema_sha256": hashlib.sha256(
            json.dumps(EXTRACTION_SCHEMA, sort_keys=True).encode()
        ).hexdigest(),
    }
    body = {
        "eval_name": EVAL_NAME,
        "turn_checks": TURN_CHECKS,
        "relative_date_turns": [list(t) for t in sorted(RELATIVE_DATE_TURNS)],
        "approx_tolerance": str(APPROX_TOLERANCE),
        "extractor": extractor,
        "completion": {
            "prompt_sha256": hashlib.sha256(COMPLETION_PROMPT.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(
                json.dumps(COMPLETION_SCHEMA, sort_keys=True).encode()
            ).hexdigest(),
            "limit": COMPLETION_LIMIT,
            "eligible": "parsed, and re-validation errors are exactly [uncovered_amount]",
        },
        "files": files,
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {**body, "contract_sha256": digest}


def conversation_label(turn_labels: list[str]) -> str:
    """A whole conversation passes only when every planned turn passes."""
    for label in (FAIL, UNKNOWN, NOT_APPLICABLE):
        if label in turn_labels:
            return label
    return PASS if turn_labels else UNKNOWN


def pass_counts(labels: dict) -> dict:
    """{case_id: [conversation label per repeat]} -> {case_id: (passes, repeats)}."""
    return {case: (sum(x == PASS for x in xs), len(xs)) for case, xs in labels.items()}


def paired_gate(base: dict, candidate: dict) -> dict:
    """D6: any per-case pass-count drop blocks (including 2/3 -> 0/3), and a candidate
    UNKNOWN or missing repeat is inconclusive. Inputs are {case_id: [labels]}."""
    regressions, inconclusive = [], []
    for case, base_labels in base.items():
        cand_labels = candidate.get(case, [])
        if len(cand_labels) != len(base_labels) or UNKNOWN in cand_labels:
            inconclusive.append(case)
        elif sum(x == PASS for x in cand_labels) < sum(x == PASS for x in base_labels):
            regressions.append(case)
    return {
        "blocked": bool(regressions or inconclusive),
        "regressions": regressions,
        "inconclusive": inconclusive,
    }

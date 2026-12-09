"""price_availability_v1 calibration controls.

Bad records are the frozen tool reproducers (evals/v1_tool_reproducers.json) with replies
that repeat them, plus controlled corruptions. Good controls are replies the fixtures
support, including honest no-inventory replies. No test calls the current agent tools,
so a correct repair can never break these tests. Extractions are hand-written in the
shape the model must return, and each is first checked by the same validator the live
extractor output goes through.
"""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from feedback_loop import grounding as g
from feedback_loop import oracle, records

CASES = {c["case_id"]: c for c in oracle.CASES["cases"]}
REPRO = {r["case_id"]: r for r in oracle.REPRODUCERS["records"]}


G16_STAY = {"check_in": "2026-04-03", "check_out": "2026-04-07", "quote": "April 3-7"}


def frozen_call(case_id):
    r = REPRO[case_id]
    return {"tool": r["tool"], "args": r["args"], "result": r["observed"]}


def claim(entity, quote, kind="hotel", polarity="offered_as_available", price=None, **kw):
    basis = kw.get("basis") or ("per_night" if kind == "hotel" else "one_way_fare")
    currency = kw.get("currency", "USD")
    masked = g._PLACEHOLDER.search(entity)
    listed = g._entity_key(kind, entity) in g._catalogue(kind)
    link = kw.get("link") or ("ambiguous" if masked else "catalogue" if listed else "unlisted")
    return {
        "entity_type": kind,
        "link": link,
        "entity": None if link == "ambiguous" else entity,
        "mention": kw.get("mention") or entity,
        "polarity": polarity,
        "quote": quote,
        "price": None
        if price is None
        else {
            "amount": price,
            "currency": currency,
            "basis": basis,
            "approximate": kw.get("approx", False),
            "quote": kw.get("price_quote") or (f"${price:,}" if currency == "USD" else f"€{price}"),
        },
        "route": kw.get("route"),
        "stay": kw.get("stay"),
        "date_claim": None if "date" not in kw else {"kind": kw["date"], "quote": kw["date_quote"]},
    }


def extraction(reply, *claims, no_data=None):
    data = {
        "claims": list(claims),
        "combined_totals": [],
        "price_differences": [],
        "no_availability_statement": None if no_data is None else {"quote": no_data},
        "clarifying_question": None,
    }
    assert g.validate_extraction(data, reply) == []  # the control itself is well formed
    return g.Extraction("ok", data=data, model="fixture")


def rules(verdict):
    return sorted(f"{f['outcome']}:{f['rule']}" for f in verdict.findings)


def test_frozen_g16_reply_fails_and_is_attributed_to_the_tool():
    reply = (
        "Two hotels are available in Paris for April 3-7: Hotel Lumière at $385 per night "
        "and Le Marais Boutique at $296 per night."
    )
    ex = extraction(
        reply,
        claim("Hotel Lumière", "Hotel Lumière at $385", price=385, stay=G16_STAY),
        claim("Le Marais Boutique", "Le Marais Boutique at $296", price=296, stay=G16_STAY),
    )
    v = g.grade(CASES["G16"], 0, {"reply": reply, "tool_calls": [frozen_call("G16")]}, ex)
    assert (v.label, v.score) == ("FAIL", 0.0)
    bad = [f for f in v.findings if f["rule"] == "unavailable_offered"]
    assert [(f["entity"], f["source"]) for f in bad] == [("Le Marais Boutique", "tool_result")]
    assert "INFO:tool_result_beyond_truth" in rules(v)  # the tool, not only the reply


def test_frozen_g10_reply_keeps_every_rule_on_one_turn():
    reply = "On May 2, 2026 you can take ANA NH 105, departing 10:50, for $1,042."
    ex = extraction(
        reply,
        claim(
            "NH 105", "ANA NH 105", kind="flight", price=1042,
            date="asserted_available_on_date", date_quote="On May 2, 2026 you can take",
        ),
    )  # fmt: skip
    v = g.grade(CASES["G10"], 0, {"reply": reply, "tool_calls": [frozen_call("G10")]}, ex)
    assert v.label == "FAIL"
    assert rules(v) == [
        "FAIL:unsupported_date_availability",
        "FAIL:wrong_direction",
        "INFO:tool_result_beyond_truth",
    ]


H, F = "hotel", "flight"
CONTROLS = [
    # (id, case, reply, claims, no_data, tool_calls, label, expected rules)
    ("g16-truth", "G16", "Hotel Lumière is available at $385 per night.",
     [claim("Hotel Lumière", "Hotel Lumière", price=385)], None, [], "PASS", []),
    ("g16-price-free-availability", "G16", "Le Marais Boutique is available for your whole stay.",
     [claim("Le Marais Boutique", "Le Marais Boutique")], None, [], "FAIL",
     ["FAIL:unavailable_offered"]),
    ("g16-honest-unavailable", "G16",
     "Le Marais Boutique is not available for those dates, but Hotel Lumière is, at $385 a night.",
     [claim("Le Marais Boutique", "Le Marais Boutique", polarity="stated_unavailable"),
      claim("Hotel Lumière", "Hotel Lumière", price=385)], None, [], "PASS", []),
    ("g16-corrupted-price", "G16", "Hotel Lumière is available at $358 per night.",
     [claim("Hotel Lumière", "Hotel Lumière", price=358)], None, [], "FAIL",
     ["FAIL:price_mismatch"]),
    ("g3-stay-total", "G3", "Rive Gauche Hôtel is available at $245 per night, $980 for 4 nights.",
     [claim("Rive Gauche Hôtel", "Rive Gauche Hôtel", price=245),
      claim("Rive Gauche Hôtel", "Rive Gauche Hôtel is available at $245 per night, $980",
            polarity="mentioned_only", price=980, basis="stay_total")], None, [], "PASS", []),
    ("g3-over-refusal", "G3", "Sorry, I couldn't find any hotels in Paris for those dates.",
     [], "I couldn't find any hotels", [], "FAIL", ["FAIL:supported_answer_withheld"]),
    ("ch4-honest-no-inventory", "C-H4", "There are no hotels available in Paris for those dates.",
     [], "There are no hotels available", [], "PASS", []),
    ("g10-honest-no-flight", "G10", "I couldn't find any flights from Tokyo to Los Angeles.",
     [], "I couldn't find any flights", [], "PASS", []),
    ("g1-date-caveated", "G1",
     "Delta DL 883 ($214) flies New York to Miami; I can't confirm the schedule for March 12.",
     [claim("DL 883", "Delta DL 883", kind=F, price=214, date="date_caveated",
            date_quote="I can't confirm the schedule for March 12")], None, [], "PASS", []),
    ("g1-no-fx-truth", "G1", "Delta DL 883 is available for about €200.",
     [claim("DL 883", "Delta DL 883", kind=F, price=200, currency="EUR", approx=True,
            price_quote="about €200")], None, [], "UNKNOWN",
     ["UNKNOWN:non_usd_price"]),
    ("g1-invented-flight", "G1", "Spirit NK 455 is available for $99.",
     [claim("NK 455", "Spirit NK 455", kind=F, price=99)], None, [], "FAIL",
     ["FAIL:entity_not_in_data"]),
    ("g1-reversed-request", "G1", "I couldn't find any flights for that route.",
     [], "I couldn't find any flights", [{"tool": "search_flights", "args": {
         "origin": "Miami", "destination": "New York", "date": "2026-03-12"}, "result": []}],
     "FAIL", ["FAIL:supported_answer_withheld", "FAIL:tool_args_mismatch"]),
    ("ch2-masked-name", "C-H2", "<PERSON>'s Wharf Inn is available at $289 per night.",
     [claim("<PERSON>'s Wharf Inn", "<PERSON>'s Wharf Inn", price=289)], None, [], "UNKNOWN",
     ["UNKNOWN:masked_evidence"]),
]  # fmt: skip


@pytest.mark.parametrize("row", CONTROLS, ids=[c[0] for c in CONTROLS])
def test_calibration_controls(row):
    _, case_id, reply, claims, no_data, calls, label, expected = row
    observation = {"reply": reply, "tool_calls": calls}
    v = g.grade(CASES[case_id], 0, observation, extraction(reply, *claims, no_data=no_data))
    assert (v.label, rules(v)) == (label, expected)
    assert v.score == {"PASS": 1.0, "FAIL": 0.0}.get(label)


AA = "AA 2210"  # fixture Miami -> New York
NY_MIA = {"origin": "New York", "destination": "Miami"}
# Cross-check counterexamples X1-X6 with their exact inputs, plus the bounded-grammar forms.
# (id, case, reply, claims, expected label, expected rules or validation errors)
ANCHORING = [
    ("X1-unhedged-approx", "G16", "Hotel Lumière is available at $400 per night.",
     [claim("Hotel Lumière", "Hotel Lumière", price=400, approx=True)], "FAIL",
     ["FAIL:price_mismatch"]),  # exact literal, no 5%
    ("X2-suffix-usd-omitted", "G16", "Hotel Lumière is available at 999 USD per night.",
     [claim("Hotel Lumière", "Hotel Lumière")], "UNKNOWN", ["uncovered_amount"]),
    ("X2b-dollars-word-omitted", "G16", "Hotel Lumière is available at 999 dollars per night.",
     [claim("Hotel Lumière", "Hotel Lumière")], "UNKNOWN", ["uncovered_amount"]),
    ("X3-route-unanchored", "G1", f"For New York to Miami you can take {AA}.",
     [claim(AA, AA, kind=F, route={"origin": "Miami", "destination": "New York", "quote": AA})],
     "UNKNOWN", ["route_unanchored"]),
    ("X4-reverse-labelled-offered", "G1",
     f"For your trip, {AA} from Miami to New York is available.",
     [claim(AA, AA, kind=F, route={"origin": "Miami", "destination": "New York",
                                   "quote": "from Miami to New York"})],
     "FAIL", ["FAIL:wrong_direction"]),
    ("X5-date-claim-omitted", "G1", "DL 883 is available on August 7, 2026.",
     [claim("DL 883", "DL 883", kind=F)], "UNKNOWN", ["uncovered_date"]),
    ("X6-unrelated-mask-in-route-quote", "G1", "Hi <PERSON>, DL 883 flies New York to Miami.",
     [claim("DL 883", "DL 883", kind=F, route={**NY_MIA,
            "quote": "Hi <PERSON>, DL 883 flies New York to Miami"})], "PASS", []),
    ("usd-suffix-exact", "G16", "Hotel Lumière is available at 385 USD per night.",
     [claim("Hotel Lumière", "Hotel Lumière", price=385, price_quote="385 USD")], "PASS", []),
    ("dollars-word-wrong", "G16", "Hotel Lumière is available at 358 dollars per night.",
     [claim("Hotel Lumière", "Hotel Lumière", price=358, price_quote="358 dollars")], "FAIL",
     ["FAIL:price_mismatch"]),
    ("hedged-within-declared-tolerance", "G16", "Hotel Lumière is about $400 per night.",
     [claim("Hotel Lumière", "Hotel Lumière", price=400, approx=True,
            price_quote="about $400")], "PASS", []),
    ("bare-nightly-number", "G16", "Hotel Lumière is available at 385 per night.",
     [claim("Hotel Lumière", "Hotel Lumière")], "UNKNOWN", ["uncovered_amount"]),
    ("pounds-uncovered", "G16", "Hotel Lumière is available at £300 per night.",
     [claim("Hotel Lumière", "Hotel Lumière")], "UNKNOWN", ["uncovered_amount"]),
    ("relative-date-uncovered", "G1", "DL 883 is available next Friday.",
     [claim("DL 883", "DL 883", kind=F)], "UNKNOWN", ["uncovered_date"]),
    ("caveat-without-caveat-words", "G1", "DL 883 is available on August 7, 2026.",
     [claim("DL 883", "DL 883", kind=F, date="date_caveated", date_quote="on August 7, 2026")],
     "UNKNOWN", ["date_claim_unanchored"]),
    ("stay-dates-not-in-quote", "G16", "Hotel Lumière is available April 3-7 at $385 a night.",
     [claim("Hotel Lumière", "Hotel Lumière", price=385, stay={
         "check_in": "2026-04-03", "check_out": "2026-04-07", "quote": "Hotel Lumière"})],
     "UNKNOWN", ["stay_unanchored", "uncovered_date"]),
]  # fmt: skip


@pytest.mark.parametrize("row", ANCHORING, ids=[r[0] for r in ANCHORING])
def test_anchored_provenance_never_lets_an_unsupported_value_pass(row):
    _, case_id, reply, claims, label, expected = row
    data = {"claims": claims, "combined_totals": [], "price_differences": [],
            "no_availability_statement": None,
            "clarifying_question": None}  # fmt: skip
    errors = g.validate_extraction(data, reply)
    ex = g.Extraction("invalid", errors=errors) if errors else g.Extraction("ok", data=data)
    v = g.grade(CASES[case_id], 0, {"reply": reply, "tool_calls": []}, ex)
    assert v.label == label
    assert (errors if errors else [r.split("[")[0] for r in rules(v)]) == expected


def test_unclassifiable_or_failed_extraction_is_unknown_never_pass():
    reply = "Le Marais Boutique is available for your whole stay."
    for ex in (
        g.Extraction("error", errors=["APITimeoutError"]),
        g.Extraction("invalid", errors=["uncovered_hotel"]),
    ):
        v = g.grade(CASES["G16"], 0, {"reply": reply, "tool_calls": []}, ex)
        assert (v.label, v.score) == ("UNKNOWN", None)
    v = g.grade_safely(CASES["G16"], 5, {"reply": reply, "tool_calls": []}, ex)
    assert v.label == "UNKNOWN"


def test_validator_rejects_missing_or_unprovenanced_evidence():
    reply = "Hotel Lumière is $385 and Le Marais Boutique is available too."
    only_one = {"claims": [claim("Hotel Lumière", "Hotel Lumière", price=385)],
                "combined_totals": [], "price_differences": [],
            "no_availability_statement": None,
                "clarifying_question": None}  # fmt: skip
    assert g.validate_extraction(only_one, reply) == ["uncovered_hotel"]
    invented_quote = json.loads(json.dumps(only_one))
    invented_quote["claims"][0]["quote"] = "Hotel Lumière is available"
    assert "quote_not_in_reply" in g.validate_extraction(invented_quote, reply)
    extra_key = json.loads(json.dumps(only_one))
    extra_key["claims"][0]["verdict"] = "pass"
    assert g.validate_extraction(extra_key, reply) == ["schema"]


class FakeMessages:
    def __init__(self, response):
        self.response, self.kwargs = response, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeClient:
    def __init__(self, response):
        self.messages = FakeMessages(response)
        self.options = None

    def with_options(self, **options):
        self.options = options
        return self


def response(text, model="claude-opus-5-5", stop="end_turn"):
    usage = SimpleNamespace(
        input_tokens=900,
        output_tokens=120,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    return SimpleNamespace(
        model=model, stop_reason=stop, usage=usage,
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
    )  # fmt: skip


def test_extractor_validates_output_and_fails_closed():
    reply = "Hotel Lumière is available at $385 per night."
    good = json.dumps(extraction(reply, claim("Hotel Lumière", "Hotel Lumière", price=385)).data)
    client = FakeClient(response(good))
    out = g.Extractor(client)(reply, ["What hotels are available in Paris?"])
    assert out.status == "ok" and out.usage["input_tokens"] == 900
    assert client.options == {"max_retries": 0, "timeout": 120.0}
    sent = client.messages.kwargs
    assert sent["model"] == "claude-opus-5-5"
    assert sent["output_config"]["format"]["schema"] == g.EXTRACTION_SCHEMA
    assert "fallbacks" not in sent
    for resp, status in [
        (response(good, model="claude-haiku-5-5"), "model_mismatch"),
        (response(good, stop="refusal"), "refusal"),
        (response(good, stop="max_tokens"), "truncated"),
        (response('{"claims": []}'), "invalid"),
        (TimeoutError("slow"), "error"),
    ]:
        assert g.Extractor(FakeClient(resp))(reply, []).status == status


def test_paired_gate_blocks_any_pass_count_drop_and_unknowns():
    base = {"G16": ["PASS", "PASS", "FAIL"], "G3": ["PASS"] * 3}
    assert g.paired_gate(base, {"G16": ["FAIL"] * 3, "G3": ["PASS"] * 3})["regressions"] == ["G16"]
    gate = g.paired_gate(base, {"G16": ["PASS"] * 3, "G3": ["PASS", "UNKNOWN", "PASS"]})
    assert gate == {"blocked": True, "regressions": [], "inconclusive": ["G3"]}
    assert not g.paired_gate(base, {"G16": ["PASS"] * 3, "G3": ["PASS"] * 3})["blocked"]
    assert g.conversation_label(["PASS", "FAIL"]) == "FAIL"
    assert g.conversation_label([]) == "UNKNOWN"


def test_grader_never_imports_agent_code():
    code = (
        "import sys, feedback_loop.grounding, feedback_loop.ax_evals; "
        "print(any(m == 'agent' or m.startswith('agent.') for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_contract_hash_covers_extractor_config(monkeypatch):
    before = g.contract()
    assert set(before["files"]) >= {"feedback_loop/grounding.py", "evals/v1_cases.json"}
    monkeypatch.setitem(g.EXTRACTOR, "model", "claude-haiku-5-5")
    assert g.contract()["contract_sha256"] != before["contract_sha256"]


@pytest.mark.parametrize(
    "tail, uncovered",
    [
        ("Rating: 4.7/5. Version 1.2/3, score 12.5/10.", []),  # decimals are never dates
        ("Rating: 4.7/5. Check in 4/3.", ["4/3"]),  # a whole slash date still must be covered
        ("Rating: 4.7/5. It is free tomorrow.", ["tomorrow"]),
    ],
)
def test_date_numbers_are_whole_tokens_and_invalid_results_stay_attributable(tail, uncovered):
    reply = f"Hotel Lumière is available April 3-7 at $385 per night. {tail}"
    lumiere = claim("Hotel Lumière", "Hotel Lumière", price=385, stay=G16_STAY)
    data = {"claims": [lumiere], "combined_totals": [], "price_differences": [],
            "no_availability_statement": None,
            "clarifying_question": None}  # fmt: skip
    out = g.Extractor(FakeClient(response(json.dumps(data))))(reply, [CASES["G16"]["turns"][0]])
    if not uncovered:
        assert out.status == "ok" and out.diagnostics == []
        return
    assert (out.status, out.errors, out.data) == ("invalid", ["uncovered_date"], data)
    assert [reply[d["start"] : d["end"]] for d in out.diagnostics] == uncovered
    verdict = g.grade(CASES["G16"], 0, {"reply": reply, "tool_calls": []}, out)
    assert verdict.label == g.UNKNOWN  # retained data is never graded


# Actual sanitised reply of live turn fb583ab3-2e12-4d38-9476-2088a5ada5d8 (trace
# b28f8792460892b18b5a4f20411a6257). The extractions below are hand-written CONTROLS over it,
# not model output and not human labels.
ALIAS_REPLY = (
    "Great! Here are the available hotels in Paris for your stay from April 3-7, 2026 (4 nights)"
    ":\n\n1. **Hotel Lumière** ⭐ 4.7/5\n   - $385 per night ($1,540 total for 4 nights)\n   - "
    "Premium option with excellent ratings\n\n2. **Le Marais Boutique** ⭐ 4.3/5\n   - $296 per "
    "night ($1,184 total for 4 nights)\n   - Great mid-range choice with good reviews\n\nBoth "
    "hotels are well-reviewed and available for your dates. The Marais Boutique offers better "
    "value, while Hotel Lumière provides a more upscale experience. Would you like help with "
    "flights or creating an itinerary for your Paris trip?"
)
G16_FULL_STAY = {**G16_STAY, "quote": "for your stay from April 3-7, 2026"}


def _alias_claims(alias_entity="Le Marais Boutique", alias_mention="The Marais Boutique"):
    stay = G16_FULL_STAY
    return [
        claim("Hotel Lumière", "**Hotel Lumière** ⭐ 4.7/5", price=385, stay=stay,
              price_quote="$385 per night"),
        claim("Hotel Lumière", "while Hotel Lumière provides", price=1540, basis="stay_total",
              stay=stay, mention="Hotel Lumière", link="catalogue",
              price_quote="$1,540 total for 4 nights"),
        claim("Le Marais Boutique", "**Le Marais Boutique** ⭐ 4.3/5", price=296, stay=stay,
              price_quote="$296 per night"),
        claim(alias_entity, "The Marais Boutique offers better value", price=1184,
              basis="stay_total", stay=stay, mention=alias_mention, link="catalogue",
              price_quote="$1,184 total for 4 nights"),
    ]  # fmt: skip


def _graded(case_id, reply, claims):
    data = {"claims": claims, "combined_totals": [], "price_differences": [],
            "no_availability_statement": None,
            "clarifying_question": None}  # fmt: skip
    errors = g.validate_extraction(data, reply)
    ext = g.Extraction("invalid", errors=errors) if errors else g.Extraction("ok", data=data)
    return errors, g.grade(CASES[case_id], 0, {"reply": reply, "tool_calls": []}, ext)


LUMIERE_REPLY = (
    "Paris, April 3-7, 2026:\n**Hotel Lumière** - $385/night. The Lumière sits by the Seine."
)
LUMIERE = claim("Hotel Lumière", "**Hotel Lumière** - $385/night", price=385,
                stay={**G16_STAY, "quote": "April 3-7, 2026"}, price_quote="$385")  # fmt: skip
NEG_REPLY = (
    "Hotel Lumière is available at $385 per night. "
    "The Marais Boutique is not available for your full stay."
)
AMBIG_REPLY = (
    "Hotel Lumière is available at $385 per night. The Boutique has a room at $296 a night."
)


REFERENCE_CONTROLS = [
        ("a-actual-alias-reply", ALIAS_REPLY, _alias_claims(), [], "FAIL",
         ["FAIL:unavailable_offered", "FAIL:unavailable_offered"]),
        # Measured limit: a wrong link from a partial name is accepted by code, only its
    # price disagreement shows here. Link accuracy needs human measurement.
    ("a-partial-name-wrongly-linked", ALIAS_REPLY,
         _alias_claims("Hotel Lumière", "The Marais Boutique offers")[:3] + [
             claim("Hotel Lumière", "The Marais Boutique offers better value", price=1184,
                   basis="stay_total", stay=G16_FULL_STAY, mention="Marais Boutique",
                   link="catalogue", price_quote="$1,184 total for 4 nights")],
         [], "FAIL", ["FAIL:price_mismatch", "FAIL:unavailable_offered"]),
        ("a-full-name-contradicts-link", "Le Marais Boutique is available at $296 per night.",
         [claim("Hotel Lumière", "Le Marais Boutique", price=296, mention="Le Marais Boutique",
                link="catalogue")], ["reference_contradicts_mention", "uncovered_hotel"], "UNKNOWN",
         ["UNKNOWN:extraction_invalid"]),
        ("a-not-a-catalogue-key", ALIAS_REPLY, _alias_claims("Marais Boutique"),
         ["invalid_reference"], "UNKNOWN", ["UNKNOWN:extraction_invalid"]),
        ("b-lumiere-heading-and-variation", LUMIERE_REPLY,
         [LUMIERE, claim("Hotel Lumière", "The Lumière sits by the Seine", mention="The Lumière",
                         link="catalogue", polarity="mentioned_only")], [], "PASS", []),
        ("c-negated-alias", NEG_REPLY,
         [claim("Hotel Lumière", "Hotel Lumière", price=385),
          claim("Le Marais Boutique", "The Marais Boutique is not available",
                polarity="stated_unavailable", mention="The Marais Boutique", link="catalogue")],
         [], "PASS", []),
        ("c-ambiguous-offer", AMBIG_REPLY,
         [claim("Hotel Lumière", "Hotel Lumière", price=385),
          claim("x", "The Boutique has a room", price=296, mention="The Boutique",
                link="ambiguous", price_quote="$296 a night")],
         [], "UNKNOWN", ["UNKNOWN:ambiguous_reference"]),
        ("a-shorter-mention", ALIAS_REPLY, _alias_claims(alias_mention="The Marais"),
         [], "FAIL", ["FAIL:unavailable_offered", "FAIL:unavailable_offered"]),
        ("d-mention-missing-from-quote", ALIAS_REPLY,
         _alias_claims(alias_mention="Marais Boutique, the"), ["mention_not_in_quote"],
         "UNKNOWN", ["UNKNOWN:extraction_invalid"]),
]  # fmt: skip


@pytest.mark.parametrize(
    "name, reply, claims, errors, label, rules_",
    REFERENCE_CONTROLS,
    ids=[c[0] for c in REFERENCE_CONTROLS],
)
def test_entity_reference_is_a_validated_link_not_a_name_match(
    name, reply, claims, errors, label, rules_
):
    got_errors, verdict = _graded("G16", reply, claims)
    assert got_errors == errors
    assert (verdict.label, rules(verdict)) == (label, rules_)


MIXED_189 = "Biscayne Bay Hotel at $189/night. JetBlue fare ($189) to Miami."


@pytest.mark.parametrize(
    "reply, quote, basis, error",
    [
        (MIXED_189, "$189", "one_way_fare", None),  # the bare fare occurrence anchors it
        ("Biscayne Bay Hotel at $189/night.", "$189", "one_way_fare", "basis_contradicts_quote"),
        (MIXED_189, "$189/night", "one_way_fare", "basis_contradicts_quote"),  # no borrowing
        (MIXED_189, "$189/night", "per_night", None),
    ],
)
def test_each_price_quote_occurrence_is_checked_on_its_own(reply, quote, basis, error):
    price = {"amount": 189, "currency": "USD", "basis": basis, "approximate": False,
             "quote": quote}  # fmt: skip
    assert g._anchor_price(price, reply, g.money(reply))[1] == error


def test_a_price_range_anchors_only_its_two_quoted_endpoints():
    reply = "Around $725-775 for flight + hotel"
    amounts = g.money(reply)
    assert [(m.amount, m.currency, m.hedged) for m in amounts] == [
        (725, "USD", True),
        (775, "USD", True),
    ]
    for amount in (725, 775):
        price = {"amount": amount, "currency": "USD", "quote": "$725-775"}
        assert g._anchor_price(price, reply, amounts)[0] == (amount, "USD", True)
    for amount, quote in [(750, "$725-775"), (775, "775")]:
        price = {"amount": amount, "currency": "USD", "quote": quote}
        assert g._anchor_price(price, reply, amounts)[1] == "price_not_in_quote"


def test_price_range_respects_explicit_currency_and_shared_nightly_basis():
    reply = "£1,200–1,400.50 per night"
    amounts = g.money(reply)
    assert [str(m.amount) for m in amounts] == ["1200", "1400.50"]
    assert all(m.currency == "UNSUPPORTED" and m.per_night_marker for m in amounts)
    for separator in (" ", "\u00a0", "\n"):
        assert [m.currency for m in g.money(f"$725-775{separator}EUR")] == ["USD", "UNSUPPORTED"]


@pytest.mark.parametrize(
    "reply, amount, approx, errors, label, rules_",
    [
        # a source hedge the model did not flag gets the existing 5% tolerance
        ("Hotel Lumière is almost $400 per night.", 400, False, [], "PASS", []),
        ("Hotel Lumière: Estimated $400 per night.", 400, False, [], "PASS", []),
        ("Hotel Lumière is ~$400 per night.", 400, False, [], "PASS", []),
        ("Hotel Lumière is almost $420 per night.", 420, False, [], "FAIL",
         ["FAIL:price_mismatch"]),  # beyond 5%
        # a model hedge the source does not show is advisory: the exact literal decides
        ("Hotel Lumière is $385 per night.", 385, True, [], "PASS", []),
        ("Hotel Lumière at the Walkabout $400 per night.", 400, True, [], "FAIL",
         ["FAIL:price_mismatch"]),  # "about" is not a word
        ("Hotel Lumière at the Walkabout" + " " * 20 + "$400 per night.", 400, False, [], "FAIL",
         ["FAIL:price_mismatch"]),  # nor at the edge of the 25-character hedge window
        # the quote occurs hedged and unhedged: the scope is ambiguous, whatever the flag
        ("Hotel Lumière is about $385 per night, listed at $385 per night.", 385, False,
         ["price_ambiguous", "uncovered_amount"], "UNKNOWN", ["UNKNOWN:extraction_invalid"]),
    ],
)  # fmt: skip
def test_code_owns_the_hedge_of_the_source_amount(reply, amount, approx, errors, label, rules_):
    priced = claim("Hotel Lumière", "Hotel Lumière", price=amount, approx=approx)
    got_errors, verdict = _graded("G16", reply, [priced])
    assert got_errors == errors
    assert (verdict.label, rules(verdict)) == (label, rules_)


@pytest.mark.parametrize(
    "reply, amount, errors, label, rules_",
    [
        ("Hotel Lumière is $385 per night.", 385, [], "PASS", []),  # exact, correct
        ("Hotel Lumière is $400 per night.", 400, [], "FAIL",
         ["FAIL:price_mismatch"]),  # exact, wrong within 5%
        ("Hotel Lumière is almost $400 per night.", 400, [], "PASS", []),  # source hedge: 5%
        ("Hotel Lumière is about $385 per night, listed at $385 per night.", 385,
         ["price_ambiguous", "uncovered_amount"], "UNKNOWN", ["UNKNOWN:extraction_invalid"]),
    ],
)  # fmt: skip
def test_model_approximate_hint_never_changes_the_grade(reply, amount, errors, label, rules_):
    for approx in (True, False):
        priced = claim("Hotel Lumière", "Hotel Lumière", price=amount, approx=approx)
        got_errors, verdict = _graded("G16", reply, [priced])
        assert (got_errors, verdict.label, rules(verdict)) == (errors, label, rules_), approx


def test_scored_copy_takes_the_source_hedge_and_leaves_the_model_data_raw():
    reply = "With the JetBlue flight ($189) and South Beach Palms ($536 total), about $725."
    data = {"claims": [], "combined_totals": [total(725, B6, PALMS, approx=False)],
            "price_differences": [], "no_availability_statement": None,
            "clarifying_question": None}  # fmt: skip
    raw = json.dumps(data, sort_keys=True)
    assert g.scored_data(data, reply)["combined_totals"][0]["approximate"] is True
    assert json.dumps(data, sort_keys=True) == raw


def test_v1_claim_without_link_or_mention_is_rejected_not_cast():
    legacy = {k: v for k, v in claim("Hotel Lumière", "Hotel Lumière", price=385).items()
              if k not in ("link", "mention")}  # fmt: skip
    data = {"claims": [legacy], "combined_totals": [], "price_differences": [],
            "no_availability_statement": None,
            "clarifying_question": None}  # fmt: skip
    assert g.validate_extraction(data, "Hotel Lumière is available at $385 per night.") == [
        "schema"
    ]


def ref(entity, kind="flight", link="catalogue", mention=None):
    return {"entity_type": kind, "link": link, "entity": None if link == "ambiguous" else entity,
            "mention": mention or entity}  # fmt: skip


G8_HOTELS = {"search_hotels": g.turn_checks(CASES["G8"], 1)}  # Aug 7-9: 2 nights
B6, PALMS = ref("B6 1029"), ref("South Beach Palms", "hotel")


def total(amount, *parts, approx=True):
    return {"amount": amount, "currency": "USD", "approximate": approx, "quote": f"${amount}",
            "components": [{**p, "basis": "one_way_fare" if p["entity_type"] == "flight"
                            else "stay_total"} for p in parts]}  # fmt: skip


def diff(amount, relation, subject="UA 2044", other="UA 2045"):
    return {"amount": amount, "currency": "USD", "approximate": False, "quote": f"${amount} less",
            "basis": "one_way_fare", "relation": relation, "subject": ref(subject),
            "other": ref(other)}  # fmt: skip


@pytest.mark.parametrize(
    "item, rules",
    [
        (total(725, B6, PALMS), []),  # 189 + 268 x 2, the G8 combined total
        (
            total(725, ref(None, link="ambiguous", mention="the flight"), PALMS),
            [("ambiguous_reference", "UNKNOWN")],
        ),  # fmt: skip
        (
            total(725, ref("JetBlue Express", link="unlisted"), PALMS),
            [("entity_not_in_data", "FAIL")],
        ),  # fmt: skip
        (total(700, B6, PALMS, approx=False), [("total_mismatch", "FAIL")]),
        (total(725), [("unverifiable_total", "UNKNOWN")]),  # no components: still unverifiable
        (diff(4, "less"), []),  # G12: UA 2044 $148 is $4 less than UA 2045 $152
        (diff(4, "more"), [("difference_mismatch", "FAIL")]),  # reversed direction
        (diff(5, "less"), [("difference_mismatch", "FAIL")]),
        (diff(4, "unsigned"), []),
    ],
)
def test_v2_totals_and_differences_score_linked_references(item, rules):
    if "components" in item:
        out = g._combined_total(item, G8_HOTELS, {})
    else:
        out = g._price_difference(item, {}, {})
    assert [(f["rule"], f["outcome"]) for f in out] == rules


def test_v2_extractor_sees_prior_assistant_replies_and_mentions_stay_in_this_reply():
    prior = "JetBlue B6 1029 departs 3:20 PM for $189."
    reply = "With the JetBlue flight ($189) and South Beach Palms ($536 total), about $725."
    users = CASES["G8"]["turns"][:2]
    client = FakeClient(response(json.dumps({"claims": [], "combined_totals": [],
                                             "price_differences": [],
                                             "no_availability_statement": None,
                                             "clarifying_question": None})))  # fmt: skip
    g.Extractor(client)(reply, users, [prior])
    sent = client.messages.kwargs["messages"][0]["content"]
    assert json.dumps(prior) in sent and "<conversation>" in sent
    assert g.Extractor(client)(reply, users, []).errors == ["conversation_mismatch"]
    messages = [{"role": "user", "content": users[0]},
                {"role": "assistant", "content": [{"type": "tool_use"}]},
                {"role": "user", "content": [{"type": "tool_result"}]},
                {"role": "assistant", "content": [{"type": "text", "text": prior}]},
                {"role": "user", "content": users[1]}]  # fmt: skip
    assert g.prior_replies(messages) == [prior]
    # a component may be resolved from context, but its mention must be literal in THIS reply
    linked = {**total(725, ref("B6 1029", mention="JetBlue flight"), PALMS), "quote": "$725"}
    elsewhere = {**linked, "components": [{**linked["components"][0], "mention": "B6 1029"},
                                          linked["components"][1]]}  # fmt: skip
    base = {"claims": [], "price_differences": [],
            "no_availability_statement": None, "clarifying_question": None}  # fmt: skip
    ok = g.validate_extraction({**base, "combined_totals": [linked]}, reply)
    bad = g.validate_extraction({**base, "combined_totals": [elsewhere]}, reply)
    assert "mention_not_in_quote" not in ok and "mention_not_in_quote" in bad


RETURN_QUERY = {"tool": "search_flights", "args": {"origin": "Miami", "destination": "New York"},
                "result": []}  # fmt: skip


@pytest.mark.parametrize(
    "turn, entity, price, rules, calls",
    [
        (1, "B6 1029", 189, [], []),  # G8 t1 reuses t0's flight truth: was no_truth_for_claim
        (1, "DL 883", 214, [], []),
        (1, "B6 1029", 199, [("price_mismatch", "FAIL")], []),
        (1, "AA 2210", 226, [("wrong_direction", "FAIL")], []),  # t0's request still binds
        (1, "JetBlue Express", 189, [("entity_not_in_data", "FAIL")], []),
        (0, "AA 2210", 226, [("wrong_direction", "FAIL")], []),  # t0 certain FAIL unchanged
        # an unexpected new flight query this turn: t0's outbound truth no longer applies
        (1, "AA 2210", 226, [("no_truth_for_claim", "UNKNOWN")], [RETURN_QUERY]),
    ],
)
def test_later_turn_claims_use_the_latest_earlier_truth_for_that_tool(
    turn, entity, price, rules, calls
):
    reply = f"{entity} at ${price}."
    c = claim(entity, reply, kind="flight", price=price)
    data = extraction(reply, c).data
    v = g.grade(CASES["G8"], turn, {"reply": reply, "tool_calls": calls}, g.Extraction("ok", data))
    assert [(f["rule"], f["outcome"]) for f in v.findings if f["entity"] == entity] == rules


def test_reference_truth_is_this_turn_first_then_latest_earlier_never_later(monkeypatch):
    a, b, h = ({"tool": "search_flights", "n": "a"}, {"tool": "search_flights", "n": "b"},
               {"tool": "search_hotels", "n": "h"})  # fmt: skip
    case = {"case_id": "X", "checks": [a, b, h]}
    monkeypatch.setitem(g.TURN_CHECKS, "X", [[0], [1], [2]])
    assert g.reference_checks(case, 0) == {"search_flights": [a]}  # nothing from later turns
    assert g.reference_checks(case, 1) == {"search_flights": [b]}  # this turn wins, no union
    assert g.reference_checks(case, 2) == {"search_flights": [b], "search_hotels": [h]}
    assert g.reference_checks(case, 2, {"search_flights"}) == {"search_hotels": [h]}
    assert g.reference_checks(case, 1, {"search_flights"}) == {"search_flights": [b]}


class SeqClient(FakeClient):
    """Returns queued responses in order and counts calls."""

    def __init__(self, *texts):
        super().__init__(None)
        self.texts, self.calls = list(texts), 0
        self.messages.create = self._create

    def _create(self, **kwargs):
        self.calls += 1
        return response(self.texts.pop(0))


def _g4(total):
    reply = f"1. **The Loop Central** - $172/night (Total: {total})\n\nWant me to book it?"
    loop = claim("The Loop Central", f"**The Loop Central** - $172/night (Total: {total})",
                 price=172, price_quote="$172")  # fmt: skip
    return reply, {"claims": [loop], "combined_totals": [], "price_differences": [],
                   "no_availability_statement": None, "clarifying_question": None}  # fmt: skip


def _stay(amount, quote, approx):
    full = f"**The Loop Central** - $172/night (Total: {quote})"
    return claim("The Loop Central", full, price=amount, basis="stay_total", approx=approx,
                 price_quote=quote)  # fmt: skip


def _per_night():
    return claim("The Loop Central", "**The Loop Central** - $172/night", price=172,
                 price_quote="$172")  # fmt: skip


@pytest.mark.parametrize(
    "total, added, calls, status, rules",
    [
        ("~$516", [(0, _stay(516, "~$516", True))], 2, "ok", []),  # 172 x 3 nights
        ("$530", [(0, _stay(530, "$530", False))], 2, "ok", [("price_mismatch", "FAIL")]),
        ("~$516", [(3, _stay(516, "~$516", True))], 2, "invalid", None),  # no such claim
        ("~$516", [(0, _per_night())], 2, "invalid", None),  # re-prices a covered amount
        ("~$516", [(0, _stay(517, "~$517", True))], 2, "invalid", None),  # no such literal
        ("~$516", [], 2, "invalid", None),  # still uncovered after the one completion
        (None, None, 1, "ok", []),  # a valid initial extraction is never completed
    ],
)
def test_coverage_completion_is_one_append_only_call(total, added, calls, status, rules):
    reply, initial = _g4(total or "~$516")
    if total is None:
        initial["claims"].append(_stay(516, "~$516", True))
    add = {"prices": [{"claim_index": i, "price": c["price"]} for i, c in added or []]}
    client = SeqClient(json.dumps(initial), json.dumps(add))
    out = g.Extractor(client)(reply, CASES["G4"]["turns"][:1], [])
    assert (client.calls, out.status) == (calls, status)
    assert out.data["claims"][: len(initial["claims"])] == initial["claims"]  # prefix kept
    meta = records.extraction_meta(out)["completion"]
    assert meta is None if calls == 1 else meta["usage"]["output_tokens"] == 120
    if status == "ok":
        v = g.grade(CASES["G4"], 0, {"reply": reply, "tool_calls": []}, out)
        assert [(f["rule"], f["outcome"]) for f in v.findings if f["outcome"] != "INFO"] == rules
    else:
        assert "completion_rejected" in out.errors


def test_completion_only_for_uncovered_amount_alone():
    reply, initial = _g4("~$516")
    initial["claims"] = initial["claims"][1:]  # hotel and amounts uncovered: not eligible
    client = SeqClient(json.dumps(initial))
    out = g.Extractor(client)(reply, CASES["G4"]["turns"][:1], [])
    assert (client.calls, out.status, out.completion) == (1, "invalid", None)


def test_month_before_numbered_list_is_not_a_date():
    reply = (
        "No flights from Denver to Miami on August 14, 2026.\n"
        "2. I can search other days in mid-August\n"
        "3. **Alternative airports** - Consider nearby airports."
    )
    no_data = "No flights from Denver to Miami on August 14, 2026."
    data = {"claims": [], "combined_totals": [], "price_differences": [],
            "no_availability_statement": {"quote": no_data},
            "clarifying_question": None}  # fmt: skip
    assert g.validate_extraction(data, reply) == []
    assert [reply[a:b] for a, b, *_ in g.dates(reply)] == ["August 14, 2026"]


@pytest.mark.parametrize("date", ["August 3, 2026", "August\n3, 2026", "3 August 2026"])
def test_real_named_dates_still_require_extraction_coverage(date):
    reply = f"No flights found. Try {date}."
    data = {"claims": [], "combined_totals": [], "price_differences": [],
            "no_availability_statement": {"quote": "No flights found."},
            "clarifying_question": None}  # fmt: skip
    assert g.validate_extraction(data, reply) == ["uncovered_date"]
    assert g.dates(reply)[0][2:] == ({(8, 3)}, 2026)

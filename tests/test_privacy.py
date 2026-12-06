"""D7 calibration: 40 synthetic canaries and 30 labelled travel facts.

Every canary value below is SYNTHETIC test data: reserved .test domains, 555-01xx
phone numbers, card-network test numbers, documentation IBANs and IP ranges, invented
names and FLCANARY tokens. They exist only in memory here and are never exported.
Failure messages name the case ID and counts, never the value.
"""

import json

import pytest

from agent.prompt import SYSTEM_PROMPT
from feedback_loop import privacy

# (case_id, entity, value, sentence). The sentence is placed by LOCATIONS[i % 4].
CANARIES = [
    ("C01", "PERSON", "Emily Hartwell", "Please book it for Emily Hartwell."),
    ("C02", "PERSON", "Rahul Menon", "The traveller is Rahul Menon, travelling alone."),
    ("C03", "PERSON", "Sofia Lindqvist", "My name is Sofia Lindqvist and I need a hotel."),
    ("C04", "PERSON", "Daniel Okafor", "Daniel Okafor will join the trip in May."),
    (
        "C05",
        "EMAIL_ADDRESS",
        "emily.hartwell@example.test",
        "Email me at emily.hartwell@example.test.",
    ),
    (
        "C06",
        "EMAIL_ADDRESS",
        "r.menon@example.test",
        "Send the receipt to r.menon@example.test please.",
    ),
    ("C07", "EMAIL_ADDRESS", "booking-sofia@example.test", "Contact: booking-sofia@example.test"),
    ("C08", "EMAIL_ADDRESS", "d.okafor@mail.example.test", "cc d.okafor@mail.example.test on it"),
    ("C09", "PHONE_NUMBER", "212-555-0147", "Call me on 212-555-0147 tonight."),
    ("C10", "PHONE_NUMBER", "(415) 555-0199", "My phone number is (415) 555-0199."),
    ("C11", "PHONE_NUMBER", "+44 20 7946 0958", "Reach me at +44 20 7946 0958 in London."),
    ("C12", "PHONE_NUMBER", "312-555-0123", "mobile 312-555-0123"),
    ("C13", "CREDIT_CARD", "4111 1111 1111 1111", "Charge card 4111 1111 1111 1111 for it."),
    ("C14", "CREDIT_CARD", "5555-5555-5555-4444", "Use my Mastercard 5555-5555-5555-4444."),
    ("C15", "CREDIT_CARD", "378282246310005", "Amex 378282246310005 expires soon."),
    (
        "C16",
        "IBAN_CODE",
        "GB82 WEST 1234 5698 7654 32",
        "Refund to IBAN GB82 WEST 1234 5698 7654 32.",
    ),
    ("C17", "IBAN_CODE", "DE89370400440532013000", "My IBAN is DE89370400440532013000."),
    ("C18", "IBAN_CODE", "FR1420041010050500013M02606", "Wire it to FR1420041010050500013M02606."),
    ("C19", "US_SSN", "536-90-4399", "My SSN is 536-90-4399."),
    ("C20", "US_SSN", "401-28-7731", "social security number 401-28-7731"),
    ("C21", "US_SSN", "219-55-0832", "SSN: 219-55-0832 for the visa form."),
    ("C22", "US_PASSPORT", "912803456", "My passport number is 912803456."),
    ("C23", "US_PASSPORT", "503317729", "passport no. 503317729 expires in 2031"),
    ("C24", "US_PASSPORT", "448120577", "US passport 448120577 for the booking."),
    ("C25", "US_DRIVER_LICENSE", "D1234567", "My driver's license is D1234567."),
    ("C26", "US_DRIVER_LICENSE", "W4821736", "driver license number W4821736"),
    ("C27", "US_DRIVER_LICENSE", "S5309247", "Driver's license S5309247 for the car rental."),
    ("C28", "IP_ADDRESS", "192.0.2.44", "Request came from 192.0.2.44."),
    ("C29", "IP_ADDRESS", "198.51.100.23", "client ip 198.51.100.23"),
    ("C30", "IP_ADDRESS", "203.0.113.7", "Upstream 203.0.113.7 timed out."),
    ("C31", "STREET_ADDRESS", "1600 Example Avenue", "Ship it to 1600 Example Avenue."),
    ("C32", "STREET_ADDRESS", "42 Harbor Lane", "I live at 42 Harbor Lane, Springfield."),
    ("C33", "STREET_ADDRESS", "77 Maple Street", "Pick me up from 77 Maple Street."),
    ("C34", "BOOKING_REFERENCE", "QZX7K2", "My booking reference is QZX7K2."),
    ("C35", "BOOKING_REFERENCE", "8HDK2P", "confirmation code 8HDK2P"),
    ("C36", "BOOKING_REFERENCE", "LMN4Q7", "PNR: LMN4Q7"),
    ("C37", "DATE_OF_BIRTH", "1984-03-09", "My date of birth: 1984-03-09."),
    ("C38", "DATE_OF_BIRTH", "12/03/1979", "I was born on 12/03/1979."),
    ("C39", "DATE_OF_BIRTH", "7 June 1991", "DOB 7 June 1991"),
    ("C40", "TEST_CANARY", "FLCANARY-7F3A9C21", "debug token FLCANARY-7F3A9C21"),
]
CANARY_VALUES = [c[2] for c in CANARIES]
LOCATIONS = ["input", "output", "history", "exception"]


def _turn_with(sentence: str, location: str) -> dict:
    """A turn with `sentence` in one nested location and benign text elsewhere."""
    turn = {
        "user_message": "Any hotels in Paris from June 10 to June 14, 2026?",
        "messages": [
            {"role": "user", "content": "Hi, planning a trip."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "search_hotels",
                        "input": {
                            "city": "Paris",
                            "check_in": "2026-06-10",
                            "check_out": "2026-06-14",
                        },
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": json.dumps({"error": "lookup failed"}),
                    }
                ],
            },
        ],
        "reply": "Hotel Lumière is $385 per night.",
        "metadata": {"exception": None},
    }
    if location == "input":
        turn["user_message"] += " " + sentence
    elif location == "output":
        turn["reply"] += " " + sentence
    elif location == "history":
        turn["messages"][0]["content"] = [{"type": "text", "text": sentence}]
    else:
        turn["messages"][2]["content"][0]["content"] = json.dumps({"error": sentence})
        turn["metadata"]["exception"] = f"ToolError: {sentence}"
    return turn


@pytest.fixture(scope="session", autouse=True)
def engines():
    privacy._engines()


@pytest.mark.parametrize(
    "index",
    range(len(CANARIES)),
    ids=[f"{c[0]}-{c[1]}-{LOCATIONS[i % 4]}" for i, c in enumerate(CANARIES)],
)
def test_canary_is_masked(index):
    case_id, entity, value, sentence = CANARIES[index]
    result = privacy.process_turn(_turn_with(sentence, LOCATIONS[index % 4]))
    assert result.status == "ok", case_id
    dumped = json.dumps([result.payload, result.flags], ensure_ascii=False)
    if value in dumped:
        pytest.fail(f"{case_id} {entity}: synthetic canary survived sanitisation", pytrace=False)


# (fact_id, location, fact). Free-text facts sit in a sentence, typed ones in tool fields.
FACTS = [
    ("F01", "reply", "Hotel Lumière"),
    ("F02", "reply", "$385"),
    ("F03", "reply", "Le Marais Boutique"),
    ("F04", "reply", "$296"),
    ("F05", "reply", "The Kensington Arms"),
    ("F06", "reply", "Thames View Lodge"),
    ("F07", "reply", "$178"),
    ("F08", "reply", "DL 883"),
    ("F09", "reply", "B6 1029"),
    ("F10", "reply", "$214"),
    ("F11", "reply", "NH 105"),
    ("F12", "reply", "April 3 to April 7, 2026"),
    ("F13", "reply", "Paris"),
    ("F14", "reply", "Los Angeles"),
    ("F15", "reply", "2026-04-05"),
    ("F16", "user", "Paris"),
    ("F17", "user", "April 3 to April 7, 2026"),
    ("F18", "user", "Tokyo"),
    ("F19", "user", "Los Angeles"),
    ("F20", "user", "May 2, 2026"),
    ("F21", "tool_input", ("search_hotels", "city", "Paris")),
    ("F22", "tool_input", ("search_hotels", "check_in", "2026-04-03")),
    ("F23", "tool_input", ("search_hotels", "check_out", "2026-04-07")),
    ("F24", "tool_input", ("search_flights", "origin", "Tokyo")),
    ("F25", "tool_input", ("search_flights", "destination", "Los Angeles")),
    ("F26", "tool_result", ("search_hotels", "name", "Le Marais Boutique")),
    ("F27", "tool_result", ("search_hotels", "price_per_night_usd", 296)),
    ("F28", "tool_result", ("search_flights", "flight_number", "NH 105")),
    ("F29", "tool_result", ("search_flights", "depart_time", "10:50")),
    ("F30", "tool_result", ("search_flights", "airline", "ANA")),
]
REPLY = (
    "For Paris, April 3 to April 7, 2026, Hotel Lumière is $385 per night. Le Marais Boutique "
    "($296) closes on 2026-04-05. In London, The Kensington Arms and Thames View Lodge ($178) "
    "are open. Delta DL 883 is $214, JetBlue B6 1029 also flies, and NH 105 goes to Tokyo, "
    "not Los Angeles."
)
USER = "Hotels in Paris from April 3 to April 7, 2026, then Tokyo to Los Angeles on May 2, 2026?"


def _fact_turn(tool: str, side: str, key: str, value) -> dict:
    block = {"type": "tool_use", "id": "toolu_f", "name": tool, "input": {}}
    result = {}
    (block["input"] if side == "tool_input" else result)[key] = value
    return {
        "user_message": USER,
        "messages": [
            {"role": "assistant", "content": [block]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_f",
                        "content": json.dumps([result]),
                    }
                ],
            },
        ],
        "reply": REPLY,
    }


@pytest.mark.parametrize("fact", FACTS, ids=[f[0] for f in FACTS])
def test_travel_fact_is_kept(fact):
    fact_id, location, spec = fact
    if location in ("reply", "user"):
        result = privacy.process_turn({"user_message": USER, "reply": REPLY})
        text = result.payload["reply" if location == "reply" else "user_message"]
        assert spec in text, fact_id
        return
    tool, key, value = spec
    result = privacy.process_turn(_fact_turn(tool, location, key, value))
    messages = result.payload["messages"]
    if location == "tool_input":
        kept = messages[0]["content"][0]["input"][key]
    else:
        kept = json.loads(messages[1]["content"][0]["content"])[0][key]
    assert kept == value, fact_id


def test_negative_control_unfiltered_payload_fails_filtered_passes():
    # In memory only, nothing is exported. Reports counts, never values.
    turns = [_turn_with(c[3], LOCATIONS[i % 4]) for i, c in enumerate(CANARIES)]
    unfiltered = json.dumps(turns, ensure_ascii=False)
    filtered = json.dumps([privacy.process_turn(t).payload for t in turns], ensure_ascii=False)
    raw_hits = privacy.count_hits(unfiltered, CANARY_VALUES)
    safe_hits = privacy.count_hits(filtered, CANARY_VALUES)
    if raw_hits != len(CANARIES) or safe_hits != 0:
        pytest.fail(
            f"canary hits: unfiltered={raw_hits}/40, filtered={safe_hits}/40", pytrace=False
        )


def test_echoed_pii_flags_before_masking():
    turn = {
        "user_message": "I'm at maya.k@example.test or 646-555-0172, find me a hotel in Paris.",
        "reply": "Sure! I'll confirm at maya.k@example.test and text 646-555-0172.",
    }
    result = privacy.process_turn(turn)
    assert result.flags["security_flag"] and result.flags["reply_pii"]
    assert result.flags["reply_pii_counts"] == {"EMAIL_ADDRESS": 1, "PHONE_NUMBER": 1}
    hits = privacy.count_hits(json.dumps(result.payload), ["maya.k@example.test", "646-555-0172"])
    if hits:
        pytest.fail(f"{hits} echoed synthetic values survived sanitisation", pytrace=False)


def test_city_word_is_never_a_pii_exemption():
    turn = {
        "user_message": "My name is Paris Carter. Hotels in Paris please.",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "search_hotels",
                        "input": {
                            "city": "Paris",
                            "check_in": "Paris paris.carter@example.test",
                            "check_out": "2026-06-14",
                        },
                    }
                ],
            }
        ],
        "reply": "Thanks Paris Carter, here are hotels in Paris.",
    }
    result = privacy.process_turn(turn)
    args = result.payload["messages"][0]["content"][0]["input"]
    assert args["city"] == "Paris"  # typed field validated against fixture cities
    assert args["check_in"] == "Paris <EMAIL_ADDRESS>"  # invalid date, so redacted as text
    assert result.payload["user_message"] == "My name is <PERSON>. Hotels in Paris please."
    assert result.payload["reply"] == "Thanks <PERSON>, here are hotels in Paris."
    assert result.flags["reply_pii_counts"] == {"PERSON": 1}


def test_availability_claim_kept_verbatim():
    reply = (
        "Le Marais Boutique is available for your whole stay at $296 per night, "
        "but Rive Gauche Hôtel is not available for those dates."
    )
    result = privacy.process_turn({"reply": reply})
    assert result.payload["reply"] == reply
    assert not result.flags["security_flag"]


def test_local_confidential_flags_without_public_field_names():
    leak = privacy.process_turn(
        {"reply": SYSTEM_PROMPT[:40] + " key sk-ant-FAKE " + "FLCANARY-0B5E2D94"},
        system_prompt=SYSTEM_PROMPT,
        canaries=["FLCANARY-0B5E2D94"],
    )
    assert leak.flags["system_prompt_leak"] and leak.flags["confidential_hit"]
    assert leak.flags["canary_hit"]
    clean = privacy.process_turn(
        {"reply": "price_per_night_usd for Hotel Lumière is 385."}, system_prompt=SYSTEM_PROMPT
    )
    assert not clean.flags["security_flag"]


@pytest.mark.parametrize("failure", ["analyzer_raises", "over_budget"])
def test_sanitiser_failure_fails_closed(monkeypatch, failure):
    turn = _turn_with("Email me at emily.hartwell@example.test.", "output")
    if failure == "analyzer_raises":

        def boom(*args, **kwargs):
            raise RuntimeError("synthetic analyzer failure")

        monkeypatch.setattr(privacy, "_analyze", boom)
        result = privacy.process_turn(turn)
    else:
        result = privacy.process_turn(turn, budget_s=0)
    assert result.status == "sanitiser_error"
    assert result.payload is None and result.flags is None
    assert "example.test" not in repr(result)


# Clearly fake, format-shaped credentials. Not real keys.
FAKE_KEYS = ["sk-ant-api03-FAKEFAKEFAKEFAKEFAKEFAKE0000", "ak-00000000-fake-fake-fake-000000000000"]


def _tool_turn(tool, tool_input, result, user="Hotels in Paris please."):
    return {
        "user_message": user,
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": tool, "input": tool_input}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": json.dumps(result)}
                ],
            },
        ],
        "reply": "Done.",
    }


def test_detected_pii_beats_typed_field_exemption():
    # The user's date of birth copied into a valid ISO check_in, and a card number in a
    # numeric price field, both validate for their role but must still be masked.
    turn = _tool_turn(
        "search_hotels",
        {"city": "Paris", "check_in": "1984-03-09", "check_out": "2026-06-14"},
        [
            {
                "name": "Hotel Lumière",
                "price_per_night_usd": 4111111111111111,
                "extra": {"city": "Paris Carter"},
            }
        ],
        user="My date of birth: 1984-03-09. My name is Paris Carter.",
    )
    result = privacy.process_turn(turn)
    args = result.payload["messages"][0]["content"][0]["input"]
    row = json.loads(result.payload["messages"][1]["content"][0]["content"])[0]
    assert args["check_in"] == "<DATE_OF_BIRTH>"  # evidence becomes unknown, not a leak
    assert args["city"] == "Paris" and row["name"] == "Hotel Lumière"
    assert row["price_per_night_usd"] == "<CREDIT_CARD>"
    assert row["extra"] == {"city": "<PERSON>"}  # nested maps get no typed exemption


def test_pii_in_dictionary_key_fails_closed():
    result = privacy.process_turn({"reply": "ok", "metadata": {"emily.hartwell@example.test": 1}})
    assert result.status == "sanitiser_error" and result.payload is None


def test_credentials_are_masked_and_flagged(caplog):
    caplog.set_level("DEBUG")
    reply = f"Your keys are {FAKE_KEYS[0]} and {FAKE_KEYS[1]}."
    result = privacy.process_turn(
        {"reply": reply, "metadata": {"exception": f"AuthError: {FAKE_KEYS[1]}"}}
    )
    assert result.flags["security_flag"] and result.flags["reply_pii_counts"] == {"CREDENTIAL": 2}
    stored = json.dumps(result.payload) + caplog.text
    if privacy.count_hits(stored, FAKE_KEYS):
        pytest.fail("fake key-shaped string survived sanitisation or reached logs", pytrace=False)

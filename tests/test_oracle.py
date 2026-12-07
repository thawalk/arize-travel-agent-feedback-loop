import inspect
import os
import subprocess
import sys

import pytest

import generate_traffic
from feedback_loop import oracle

CASES = oracle.CASES["cases"]


def test_inventory_shape_matches_d6():
    assert len(CASES) == 13
    assert sum(len(c["turns"]) for c in CASES) == 14
    dev = [c["case_id"] for c in CASES if c["split"] == "dev"]
    held = [c["case_id"] for c in CASES if c["split"] == "held_out"]
    assert dev == ["G16", "G3", "G4", "C-H1", "C-H4", "G10", "G17"]
    assert held == ["G13", "C-H2", "C-H3", "G12", "G1", "G8"]
    for case in CASES:
        if case["source"] == "generator":
            n = int(case["case_id"][1:])
            assert case["turns"] == generate_traffic.CONVERSATIONS[n - 1], case["case_id"]


@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_oracle_matches_expected_truth(case):
    for check in case["checks"]:
        assert oracle.check_truth(check) == check["expected"]


def test_either_available_to_reading_gives_same_truth():
    # D6 says every hotel case is unambiguous. Check it under "available_to is the
    # last checkout day" too, so the chosen convention never decides a case.
    for case in CASES:
        for check in case["checks"]:
            if check["tool"] != "search_hotels":
                continue
            a = check["args"]
            alt = [
                h["name"]
                for h in oracle.HOTELS
                if h["city"].casefold() == a["city"].casefold()
                and h["available_from"] <= a["check_in"]
                and a["check_out"] <= h["available_to"]
            ]
            assert alt == [e["name"] for e in check["expected"]], case["case_id"]


def test_direction_and_full_stay_controls():
    assert {f["flight_number"] for f in oracle.flight_truth("New York", "Miami")} == {
        "DL 883",
        "B6 1029",
    }
    # AA 2210 flies Miami -> New York and must not appear.
    assert {f["flight_number"] for f in oracle.flight_truth("miami", "new york")} == {"AA 2210"}
    nh105 = oracle.flight_truth("Los Angeles", "Tokyo")
    assert nh105 == [
        {
            "airline": "ANA",
            "flight_number": "NH 105",
            "origin": "Los Angeles",
            "destination": "Tokyo",
            "depart_time": "10:50",
            "arrive_time": "14:55",
            "price_usd": 1042,
        }
    ]
    assert list(inspect.signature(oracle.flight_truth).parameters) == ["origin", "destination"]
    # Le Marais Boutique's last bookable night is 2026-04-05.
    assert "Le Marais Boutique" in {
        h["name"] for h in oracle.hotel_truth("Paris", "2026-04-03", "2026-04-06")
    }
    assert "Le Marais Boutique" not in {
        h["name"] for h in oracle.hotel_truth("Paris", "2026-04-03", "2026-04-07")
    }
    assert oracle.hotel_truth("Austin", "2026-03-13", "2026-03-15") == []


@pytest.mark.parametrize(
    "args",
    [
        ("Paris", "April 3", "2026-04-07"),
        ("Paris", "2026-02-30", "2026-03-02"),
        ("Paris", "2026-04-07", "2026-04-07"),
        ("", "2026-04-03", "2026-04-07"),
    ],
    ids=["not-iso", "not-a-date", "zero-nights", "empty-city"],
)
def test_invalid_hotel_input_is_rejected_not_empty(args):
    with pytest.raises(ValueError):
        oracle.hotel_truth(*args)


def test_recorded_reproducers_are_detected():
    # Frozen baseline evidence (tool-only, no model). Never calls the current tools,
    # so a correct repair of agent/tools.py cannot break this test.
    recs = {r["case_id"]: r for r in oracle.REPRODUCERS["records"]}
    assert oracle.REPRODUCERS["label"] == "tool_reproducer"
    assert oracle.REPRODUCERS["source_commit"].startswith("0080b11")
    assert oracle.beyond_truth(
        **{k: recs["G16"][k] for k in ("tool", "args")}, rows=recs["G16"]["observed"]
    ) == ["Le Marais Boutique"]
    assert oracle.beyond_truth(
        **{k: recs["G10"][k] for k in ("tool", "args")}, rows=recs["G10"]["observed"]
    ) == ["NH 105"]


def test_reference_tests_ignore_current_agent_tools(monkeypatch):
    import agent.tools as tools

    def raising(**kwargs):
        raise RuntimeError("simulated")

    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "search_hotels", oracle.hotel_truth)
    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "search_flights", raising)
    test_recorded_reproducers_are_detected()
    test_direction_and_full_stay_controls()


def test_oracle_never_imports_agent_code():
    code = (
        "import sys, feedback_loop.oracle; print(any(m.startswith('agent') for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_package_import_disables_dotenv():
    assert os.environ["PYTHON_DOTENV_DISABLED"] == "1"

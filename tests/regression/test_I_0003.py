from agent.tools import FLIGHTS, search_flights


def test_search_flights_respects_direction():
    results = search_flights("Tokyo", "Los Angeles", "2026-05-02")
    numbers = [r["flight_number"] for r in results]
    assert "NH 105" not in numbers
    expected = [
        f["flight_number"]
        for f in FLIGHTS
        if f["origin"].lower() == "tokyo" and f["destination"].lower() == "los angeles"
    ]
    assert sorted(numbers) == sorted(expected)


def test_search_flights_reverse_direction_still_found():
    results = search_flights("Los Angeles", "Tokyo", "2026-05-02")
    assert "NH 105" in [r["flight_number"] for r in results]

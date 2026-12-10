from agent.tools import search_hotels


def _names(city, check_in, check_out):
    return {h["name"] for h in search_hotels(city, check_in, check_out)}


def test_hotel_not_offered_when_stay_runs_past_availability():
    # Le Marais Boutique is available 2025-01-15..2026-04-05; the last night of
    # a 2026-04-03 -> 2026-04-07 stay is 2026-04-06, so it must be excluded.
    names = _names("Paris", "2026-04-03", "2026-04-07")
    assert "Le Marais Boutique" not in names
    assert "Hotel Lumière" in names


def test_hotel_offered_when_last_night_is_last_available_date():
    # Check-out 2026-04-06 -> last night 2026-04-05 == available_to: available.
    names = _names("Paris", "2026-04-03", "2026-04-06")
    assert "Le Marais Boutique" in names

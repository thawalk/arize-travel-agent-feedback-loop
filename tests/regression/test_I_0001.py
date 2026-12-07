from agent.tools import search_hotels


def _names(city, check_in, check_out):
    return {h["name"] for h in search_hotels(city, check_in, check_out)}


def test_hotel_unavailable_for_full_stay_is_excluded():
    names = _names("Paris", "2026-04-03", "2026-04-07")
    assert "Le Marais Boutique" not in names
    assert "Hotel Lumière" in names


def test_last_night_on_available_to_is_included():
    # Le Marais available_to is 2026-04-05; checking out 04-06 means last night is 04-05.
    assert "Le Marais Boutique" in _names("Paris", "2026-04-03", "2026-04-06")
    assert "Le Marais Boutique" not in _names("Paris", "2026-04-03", "2026-04-07")

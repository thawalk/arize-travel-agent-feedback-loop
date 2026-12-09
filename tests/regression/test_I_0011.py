from agent.tools import search_hotels


def test_hotel_must_cover_full_stay():
    names = {h["name"] for h in search_hotels("Paris", "2026-04-03", "2026-04-07")}
    # Le Marais Boutique is only available until 2026-04-05; last night is 2026-04-06.
    assert "Le Marais Boutique" not in names
    assert "Hotel Lumière" in names


def test_last_night_equal_to_available_to_is_allowed():
    # Last night 2026-04-05 == available_to, so the stay fits.
    names = {h["name"] for h in search_hotels("Paris", "2026-04-03", "2026-04-06")}
    assert "Le Marais Boutique" in names

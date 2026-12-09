from agent.tools import search_hotels


def test_hotel_must_cover_full_stay():
    # Le Marais Boutique is available only through 2026-04-05; a stay of
    # 2026-04-03 -> 2026-04-07 needs nights through 2026-04-06.
    names = [h["name"] for h in search_hotels("Paris", "2026-04-03", "2026-04-07")]
    assert "Le Marais Boutique" not in names
    assert "Hotel Lumière" in names


def test_last_night_on_available_to_is_allowed():
    # Check-out 2026-04-06 -> last night 2026-04-05 == available_to.
    names = [h["name"] for h in search_hotels("Paris", "2026-04-03", "2026-04-06")]
    assert "Le Marais Boutique" in names

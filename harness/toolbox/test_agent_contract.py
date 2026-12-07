"""Reviewed agent-facing unit test, mounted read-only into the toolbox container.

It imports only `agent` and names no evaluation case, so it is safe for the repair model
to read. It runs against base and candidate code, never under host pytest.
"""

import inspect

from agent.tools import TOOL_FUNCTIONS, TOOLS


def test_four_tool_schemas_match_their_functions():
    assert [t["name"] for t in TOOLS] == [
        "search_flights",
        "search_hotels",
        "get_weather",
        "create_itinerary",
    ]
    assert set(TOOL_FUNCTIONS) == {t["name"] for t in TOOLS}
    for tool in TOOLS:
        schema = tool["input_schema"]
        params = inspect.signature(TOOL_FUNCTIONS[tool["name"]]).parameters
        assert set(schema["properties"]) == set(params)
        required = {n for n, p in params.items() if p.default is inspect.Parameter.empty}
        assert set(schema["required"]) == required


def test_tool_errors_are_returned_not_raised():
    from agent.tools import execute_tool

    assert "error" in execute_tool("search_hotels", {"city": "Paris"})

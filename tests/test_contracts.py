"""Pin the starter's contracts so later changes show up as deliberate diffs."""

import inspect

import generate_traffic
from agent import config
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


def test_traffic_generator_inventory():
    convs = generate_traffic.CONVERSATIONS
    assert len(convs) == 22
    assert sum(len(c) for c in convs) == 23
    assert [len(c) for c in convs].count(2) == 1


def test_default_model_is_haiku():
    assert config.MODEL == "claude-haiku-4-5"

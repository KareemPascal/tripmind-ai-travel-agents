"""Offline tests for the LangGraph orchestration (no API key or dataset needed).

Agents are replaced with stubs so we can exercise the graph wiring and the
failure paths deterministically.
"""
import pytest

import src.graph as graph_mod
from src.config import parse_llm_json, coerce_agent_output


class _StubParser:
    def __init__(self, **_):
        pass

    def parse(self, record, use_llm=False):
        return {"origin": "A", "destination": "B", "days": 1, "budget": 500, "dates": ["2022-03-02"]}


def _failing(name):
    class _Failing:
        def __init__(self, *_, **__):
            pass

        def recommend(self, constraints):
            raise RuntimeError(f"{name} exploded")

    return _Failing


class _StubPlanner:
    def __init__(self, **_):
        pass

    def plan(self, constraints, restaurant_result, accommodation_result, attraction_result):
        # The planner must always receive dicts, even when sub-agents fail.
        for r in (restaurant_result, accommodation_result, attraction_result):
            assert isinstance(r, dict)
        return {"travel_plan": {"origin": constraints["origin"]}}


@pytest.fixture
def stub_agents(monkeypatch):
    monkeypatch.setattr(graph_mod, "QueryParserAgent", _StubParser)
    monkeypatch.setattr(graph_mod, "RestaurantAgent", _failing("restaurant"))
    monkeypatch.setattr(graph_mod, "AccommodationAgent", _failing("accommodation"))
    monkeypatch.setattr(graph_mod, "AttractionAgent", _failing("attraction"))
    monkeypatch.setattr(graph_mod, "PlannerAgent", _StubPlanner)


def test_parallel_branch_failures_are_all_recorded(stub_agents):
    """Three parallel search nodes fail in the same super-step.

    Without a reducer on `errors`, LangGraph rejects concurrent writes to the
    same key (InvalidUpdateError). With the reducer, every error is kept.
    """
    graph, _ = graph_mod.build_travel_planner_graph(None, None, None, {})
    state = graph_mod.run_travel_planner(graph, {"org": "A", "dest": "B"})

    assert len(state["errors"]) == 3
    assert {e.split(":")[0] for e in state["errors"]} == {
        "RestaurantAgent", "AccommodationAgent", "AttractionAgent"}
    assert state["travel_plan"]["travel_plan"]["origin"] == "A"


def test_bare_json_array_is_wrapped_under_expected_key():
    """Small models sometimes answer with a bare list instead of an object."""
    raw = '[{"name": "Pho 99", "average_cost": 12}]'
    out = coerce_agent_output(parse_llm_json(raw), list_key="selected_restaurants")
    assert out == {"selected_restaurants": [{"name": "Pho 99", "average_cost": 12}]}


def test_list_without_known_key_is_rejected_so_agent_retries():
    with pytest.raises(ValueError):
        coerce_agent_output(["not", "a", "plan"], list_key=None)


def test_dict_passes_through_unchanged():
    d = {"selected_attractions": []}
    assert coerce_agent_output(d, list_key="selected_attractions") is d

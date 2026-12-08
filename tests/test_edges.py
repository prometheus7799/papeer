"""The routing functions, on hand-built states."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from backend.config import MAX_QUERY_REWRITES, MAX_RETRIEVAL_ATTEMPTS
from backend.rag_graph import after_agent, after_relevancy, route_query

TOOL_CALL = {"name": "retrieve_from_vectorstore", "args": {"query": "q", "k": 4}, "id": "call_1"}


def agent_state(last_message: AIMessage, attempts: int) -> dict:
    return {"messages": [HumanMessage(content="q"), last_message], "retrieval_attempts": attempts}


@pytest.mark.parametrize("route", ["retrieve", "verify_claim", "direct_answer"])
def test_route_query_follows_the_router(route):
    assert route_query({"route": route}) == route


@pytest.mark.parametrize("attempts", [0, MAX_RETRIEVAL_ATTEMPTS - 1, MAX_RETRIEVAL_ATTEMPTS])
def test_after_agent_pending_tool_calls_always_win(attempts):
    state = agent_state(AIMessage(content="", tool_calls=[TOOL_CALL]), attempts)
    assert after_agent(state) == "retrieval"


@pytest.mark.parametrize("attempts", [0, MAX_RETRIEVAL_ATTEMPTS - 1])
def test_after_agent_done_gathering_goes_to_relevancy_check(attempts):
    assert after_agent(agent_state(AIMessage(content="done"), attempts)) == "relevancy_check"


def test_after_agent_capped_turn_still_goes_to_relevancy_check():
    state = agent_state(AIMessage(content="done"), MAX_RETRIEVAL_ATTEMPTS)
    assert after_agent(state) == "relevancy_check"


@pytest.mark.parametrize(
    "is_relevant, rewrites, expected",
    [
        (True, 0, "generate_answer"),
        (True, MAX_QUERY_REWRITES, "generate_answer"),
        (False, 0, "query_rewrite"),
        (None, 0, "query_rewrite"),
        (False, MAX_QUERY_REWRITES, "generate_answer"),
    ],
)
def test_after_relevancy(is_relevant, rewrites, expected):
    state = {"is_relevant": is_relevant, "rewrite_count": rewrites}
    assert after_relevancy(state) == expected

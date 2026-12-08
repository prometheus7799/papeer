"""Whole turns through the compiled graph, with every model call scripted.

Nothing here reaches Gemini, Qdrant or Tavily: both module-level models are
replaced by one ScriptedChatModel, and both search backends by stubs.
"""

from itertools import count

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from backend import rag_graph
from backend.config import MAX_RETRIEVAL_ATTEMPTS
from backend.models import RelevancyDecision, RouterDecision

RETRIEVE = RouterDecision(route="retrieve")
RELEVANT = RelevancyDecision(reason="on topic", is_relevant=True)
NOT_RELEVANT = RelevancyDecision(reason="off topic", is_relevant=False)

_call_ids = count(1)


class ScriptedChatModel:
    """A fake chat model that replays a fixed list of outputs, in call order.

    Plain .invoke() calls take the next AIMessage; .with_structured_output()
    calls take the next pydantic object, which must be of the schema asked for.
    One instance stands in for both `llm` and `retrieval_llm`, so a test's
    script reads top to bottom as the turn's sequence of model calls.
    """

    def __init__(self, outputs: list):
        self.outputs = list(outputs)

    def _next(self, expected_type: type):
        assert self.outputs, "the graph made more model calls than the script has"
        output = self.outputs.pop(0)
        assert isinstance(output, expected_type), (
            f"the graph asked for a {expected_type.__name__}, the script has {output!r}"
        )
        return output

    def invoke(self, messages, *args, **kwargs) -> AIMessage:
        return self._next(AIMessage)

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: self._next(schema))


def tool_calls(*calls: tuple[str, dict]) -> AIMessage:
    """One AIMessage carrying every given call — several means parallel calls."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"call_{next(_call_ids)}"} for name, args in calls],
    )


def vectorstore(query: str) -> tuple[str, dict]:
    return ("retrieve_from_vectorstore", {"query": query, "k": 2})


def web(query: str) -> tuple[str, dict]:
    return ("web_search", {"optimized_query": query, "max_results": 2})


def contents(state: dict) -> list[str]:
    return [doc.page_content for doc in state["retrieved_docs"]]


@pytest.fixture
def searches(monkeypatch):
    """Both search backends, stubbed. Every search also returns one shared chunk,
    so dedup across calls is always exercised. Returns the queries each saw."""
    seen = {"vectorstore": [], "web": []}

    def fake_vectorstore(query, session_id, k):
        seen["vectorstore"].append(query)
        return [Document(page_content=f"paper: {query}"), Document(page_content="shared chunk")]

    def fake_web(query, max_results):
        seen["web"].append(query)
        return [
            {"url": "https://example.com/a", "title": "A", "content": f"web: {query}"},
            {"url": "https://example.com/b", "title": "B", "content": "shared chunk"},
        ]

    monkeypatch.setattr(rag_graph, "vectorstore_search", fake_vectorstore)
    monkeypatch.setattr(rag_graph.web, "search", fake_web)
    return seen


@pytest.fixture
def run_turn(tmp_path, monkeypatch, searches):
    """Run one turn through the real graph and SQLite checkpointer."""
    graph = rag_graph.build_graph(str(tmp_path / "checkpoints.db"))

    def run(script: list, query: str = "How well calibrated are modern networks?", thread: str = "t1"):
        model = ScriptedChatModel(script)
        monkeypatch.setattr(rag_graph, "llm", model)
        monkeypatch.setattr(rag_graph, "retrieval_llm", model)
        config = {"configurable": {"thread_id": thread}}
        state = graph.invoke(rag_graph.initial_state(query, thread), config)
        assert not model.outputs, f"the graph never made these model calls: {model.outputs}"
        return state

    yield run
    graph.checkpointer.conn.close()


def test_parallel_tool_calls_merge_their_docs(run_turn, searches):
    state = run_turn(
        [
            RETRIEVE,
            tool_calls(vectorstore("calibration"), web("calibration 2026")),
            AIMessage(content="enough context"),
            RELEVANT,
            AIMessage(content="final answer"),
        ]
    )

    assert state["answer"] == "final answer"
    assert searches == {"vectorstore": ["calibration"], "web": ["calibration 2026"]}
    # Both calls' chunks are kept, and the chunk both returned is kept once.
    assert sorted(contents(state)) == ["paper: calibration", "shared chunk", "web: calibration 2026"]
    assert sum(isinstance(m, ToolMessage) for m in state["messages"]) == 2
    assert state["retrieval_attempts"] == 1  # one round, however many calls it held


def test_capped_turn_still_gets_the_relevancy_check(run_turn, searches):
    rounds = [tool_calls(vectorstore(f"round {i}")) for i in range(1, MAX_RETRIEVAL_ATTEMPTS + 1)]
    state = run_turn(
        [
            RETRIEVE,
            *rounds,
            # At the cap the model asks for yet another tool; agent_node strips it.
            tool_calls(vectorstore("one round too many")),
            RELEVANT,
            AIMessage(content="final answer"),
        ]
    )

    assert state["retrieval_attempts"] == MAX_RETRIEVAL_ATTEMPTS
    assert len(searches["vectorstore"]) == MAX_RETRIEVAL_ATTEMPTS  # the extra call never ran
    assert state["is_relevant"] is True  # None if the check was skipped
    assert state["answer"] == "final answer"


def test_rejected_docs_are_dropped_before_the_rewritten_query_retrieves(run_turn, searches):
    state = run_turn(
        [
            RETRIEVE,
            tool_calls(vectorstore("first try")),
            AIMessage(content="done"),
            NOT_RELEVANT,
            AIMessage(content="rewritten query"),
            tool_calls(vectorstore("second try")),
            AIMessage(content="done"),
            RELEVANT,
            AIMessage(content="final answer"),
        ]
    )

    assert state["rewrite_count"] == 1
    assert state["query"] == "rewritten query"
    assert sorted(contents(state)) == ["paper: second try", "shared chunk"]


def test_query_is_rewritten_only_once(run_turn):
    state = run_turn(
        [
            RETRIEVE,
            tool_calls(vectorstore("first try")),
            AIMessage(content="done"),
            NOT_RELEVANT,
            AIMessage(content="rewritten query"),
            tool_calls(vectorstore("second try")),
            AIMessage(content="done"),
            NOT_RELEVANT,
            # No answer call: the exhausted-rewrites reply is canned.
        ]
    )

    assert state["rewrite_count"] == 1
    assert state["answer"].startswith("I wasn't able to find relevant information")


def test_each_turn_starts_with_no_docs(run_turn):
    def turn(topic: str) -> list:
        return [
            RETRIEVE,
            tool_calls(vectorstore(topic)),
            AIMessage(content="done"),
            RELEVANT,
            AIMessage(content=f"answer about {topic}"),
        ]

    run_turn(turn("turn one"), thread="same-session")
    second = run_turn(turn("turn two"), thread="same-session")

    assert sorted(contents(second)) == ["paper: turn two", "shared chunk"]

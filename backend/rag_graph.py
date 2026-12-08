"""The LangGraph workflow behind every non-`/btw` message.

Shape of the graph:

    router ─┬─ direct_answer ────────────────────────────► generate_answer
            ├─ verify_claim ─────────────────────────────► generate_answer
            └─ retrieve ──► agent ⇄ tools ──► relevancy ──► generate_answer
                              ▲                   │
                              └── query_rewrite ◄─┘  (once)

The agent picks its own tools and arguments; the relevancy check is the safety
net that catches a retrieval that came back with nothing useful.
"""

import sqlite3
import warnings
from typing import Annotated

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool

# This filter is wedged between the two import groups on purpose. langchain_core
# registers an "always" filter for its own deprecation warnings when it is
# imported, and Python checks filters most-recently-added first — so ours only
# wins if it lands after that import. It has to land before langgraph's, because
# that is what emits the (unactionable) allowed_objects warning.
warnings.filterwarnings("ignore", message="The default value of `allowed_objects`")

from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402
from langgraph.graph import END, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition  # noqa: E402
from langgraph.types import Command, Overwrite  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from backend import prompts, web
from backend.config import (
    CHECKPOINT_DB,
    CLAIM_SEARCH_RESULTS,
    DEFAULT_K,
    MAX_ANSWER_DOCS,
    MAX_QUERY_REWRITES,
    MAX_RETRIEVAL_ATTEMPTS,
    MAX_SUPERSEDING_PAPERS,
    WEB_RESULTS_DEFAULT,
)
from backend.llm import chat_model, message_text
from backend.models import ClaimVerificationResult, RelevancyDecision, RouterDecision
from backend.vector_store import list_papers
from backend.vector_store import search as vectorstore_search

llm = chat_model()


def _merge_docs(current: list | None, new: list[Document]) -> list[Document]:
    """Reducer for `retrieved_docs`: append only chunks not yet collected this turn.

    Successive retrieval rounds re-surface the same top chunks, and every copy
    is paid for again in the answer prompt — one observed turn carried 295 docs
    covering 102 distinct chunks.

    Merging here rather than inside each tool is also what makes parallel tool
    calls safe. Two calls in one AIMessage run in the same step, and without a
    reducer LangGraph rejects the second write to the key (InvalidUpdateError).
    """
    merged = list(current or [])
    seen = {doc.page_content for doc in merged}
    for doc in new:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            merged.append(doc)
    return merged


class RAGState(MessagesState):
    session_id: str
    query: str
    route: str | None
    # Tools write only their new chunks; the reducer merges them in. Clearing
    # the key takes Overwrite([]) — a plain [] merges in as "nothing new".
    retrieved_docs: Annotated[list[Document], _merge_docs]
    retrieval_attempts: int
    claim_verdict: str | None
    claim_source: str | None
    superseding_papers: list[dict] | None
    answer: str | None
    is_relevant: bool | None
    rewrite_count: int


def initial_state(query: str, session_id: str) -> dict:
    """A fully populated starting state — every key the nodes may read."""
    return {
        "messages": [HumanMessage(content=query)],
        "session_id": session_id,
        "query": query,
        "route": None,
        # Otherwise the reducer would carry the previous turn's chunks over
        # from the checkpoint.
        "retrieved_docs": Overwrite([]),
        "retrieval_attempts": 0,
        "claim_verdict": None,
        "claim_source": None,
        "superseding_papers": [],
        "answer": None,
        "is_relevant": None,
        "rewrite_count": 0,
    }


# ------------------------------------------------------------------ retrieval tools


class RetrieverInput(BaseModel):
    query: str = Field(description="Semantic query to search research paper chunks")
    k: int = Field(default=DEFAULT_K, ge=1, le=10, description="Number of chunks to retrieve")


class WebSearchInput(BaseModel):
    optimized_query: str = Field(description="Query rewritten and optimized for web search")
    max_results: int = Field(
        default=WEB_RESULTS_DEFAULT, ge=1, le=10, description="Number of web results to return"
    )


@tool(args_schema=RetrieverInput)
def retrieve_from_vectorstore(
    query: str,
    k: int,
    session_id: Annotated[str, InjectedState("session_id")],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> list:
    """Search the uploaded research paper vector store for relevant passages."""
    docs = vectorstore_search(query=query, session_id=session_id, k=k)
    if not docs:
        return [ToolMessage("No relevant documents found in the vector store.", tool_call_id=tool_call_id)]
    return [
        ToolMessage(f"Retrieved {len(docs)} chunk(s) from the vector store.", tool_call_id=tool_call_id),
        Command(update={"retrieved_docs": docs}),
    ]


@tool(args_schema=WebSearchInput)
def web_search(
    optimized_query: str,
    max_results: int,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> list:
    """Search the web for current or supplementary information using Tavily."""
    results = web.search(optimized_query, max_results=max_results)
    if not results:
        return [ToolMessage("No web results found.", tool_call_id=tool_call_id)]

    web_docs = [
        Document(
            page_content=r["content"],
            metadata={"url": r["url"], "title": r.get("title", "Web Result")},
        )
        for r in results
    ]
    return [
        ToolMessage(f"Found {len(web_docs)} web result(s) for: {optimized_query}", tool_call_id=tool_call_id),
        Command(update={"retrieved_docs": web_docs}),
    ]


RETRIEVAL_TOOLS = [retrieve_from_vectorstore, web_search]
# No parallel_tool_calls flag here — Gemini's API rejects it outright. The
# RETRIEVAL_AGENT prompt asks for one tool per turn, but nothing enforces that:
# when the model emits several calls in one message, ToolNode runs them in the
# same step and the retrieved_docs reducer merges what they return.
retrieval_llm = llm.bind_tools(RETRIEVAL_TOOLS)


# ------------------------------------------------------------------------- nodes


def router_node(state: RAGState) -> dict:
    decision: RouterDecision = llm.with_structured_output(RouterDecision).invoke(
        [
            {"role": "system", "content": prompts.ROUTER},
            {"role": "user", "content": state["messages"][-1].content},
        ]
    )
    return {"route": decision.route}


def agent_node(state: RAGState) -> dict:
    attempts = state.get("retrieval_attempts", 0)
    at_cap = attempts >= MAX_RETRIEVAL_ATTEMPTS
    model = llm if at_cap else retrieval_llm

    response = model.invoke(
        [{"role": "system", "content": prompts.RETRIEVAL_AGENT}, *state["messages"]]
    )

    # Binding no tools is not enough to stop the loop. Gemini keeps emitting
    # functionCall parts once the history is full of them, tools declared or
    # not, and ToolNode executes whatever arrives because it owns the tools
    # independently of what the model was bound to. Left alone this runs until
    # the recursion limit — observed at 36 retrieval rounds against a cap of 3.
    #
    # So drop the tool calls from the message itself. Rewriting rather than
    # routing around it keeps the history valid: an AIMessage carrying
    # tool_calls with no matching ToolMessage corrupts the checkpoint for every
    # later turn in the session.
    if at_cap and getattr(response, "tool_calls", None):
        response = AIMessage(content=message_text(response))
        return {"messages": [response]}

    updates: dict = {"messages": [response]}
    if getattr(response, "tool_calls", None):
        updates["retrieval_attempts"] = attempts + 1
    return updates


def relevancy_check_node(state: RAGState) -> dict:
    docs = state.get("retrieved_docs") or []
    snippets = "\n\n---\n\n".join(doc.page_content[:300] for doc in docs[:3])
    if not snippets:
        return {"is_relevant": False}

    decision: RelevancyDecision = llm.with_structured_output(RelevancyDecision).invoke(
        [
            {"role": "system", "content": prompts.RELEVANCY_CHECK},
            {
                "role": "user",
                "content": (
                    f"Question: {state['query']}\n\nRetrieved chunks:\n{snippets}\n\n"
                    "Are these chunks relevant to answering the question?"
                ),
            },
        ]
    )
    return {"is_relevant": decision.is_relevant}


def query_rewrite_node(state: RAGState) -> dict:
    response = llm.invoke(
        [
            {"role": "system", "content": prompts.QUERY_REWRITE},
            {
                "role": "user",
                "content": f"Original query: {state['query']}\n\nWrite an improved search query.",
            },
        ]
    )
    rewritten = message_text(response).strip()
    # Reset the retrieval budget so the rewritten query gets a fair shot, and
    # drop the chunks the relevancy check just rejected.
    return {
        "messages": [HumanMessage(content=rewritten)],
        "query": rewritten,
        "retrieved_docs": Overwrite([]),
        "retrieval_attempts": 0,
        "rewrite_count": state.get("rewrite_count", 0) + 1,
        "is_relevant": None,
    }


def _format_search_results(heading: str, results: list[dict]) -> str:
    lines = [heading]
    for r in results:
        lines.append(
            f"Title: {r.get('title', '')}\n"
            f"URL: {r['url']}\n"
            f"Snippet: {r.get('content', '')[:300]}\n"
        )
    return "\n".join(lines)


def verify_claim_node(state: RAGState) -> dict:
    claim = state["messages"][-1].content

    # Two searches, because they surface different things: the general web finds
    # commentary and news, the arxiv.org filter finds the actual superseding work.
    general = web.search(f"recent research superseding: {claim[:200]}", CLAIM_SEARCH_RESULTS)
    arxiv = web.search(f"site:arxiv.org {claim[:200]}", CLAIM_SEARCH_RESULTS)

    context = "\n".join(
        [
            _format_search_results("=== General Web Search Results ===", general),
            _format_search_results("=== arXiv Paper Search Results ===", arxiv),
        ]
    )

    result: ClaimVerificationResult = llm.with_structured_output(ClaimVerificationResult).invoke(
        [
            {
                "role": "user",
                "content": (
                    f"{prompts.CLAIM_ANALYSIS}\n\n"
                    f"Claim to verify:\n{claim}\n\n"
                    f"Search Results:\n{context}"
                ),
            }
        ]
    )

    papers = [p.model_dump() for p in result.superseding_papers[:MAX_SUPERSEDING_PAPERS]]
    return {
        "claim_verdict": result.verdict_summary,
        "claim_source": papers[0]["url"] if papers else None,
        "superseding_papers": papers,
    }


def _no_documents_message(session_id: str) -> str:
    """Explain *why* there's nothing to answer from.

    An empty session and a session whose documents simply didn't match are very
    different problems for the user, and the old blanket "I don't know" hid the
    difference — most often when a paper had been added to a different session.
    """
    try:
        has_papers = bool(list_papers(session_id))
    except Exception:
        has_papers = True  # on a lookup failure, prefer the vaguer message

    if has_papers:
        return (
            "I couldn't find anything relevant to that question in this session's "
            "documents. Try rephrasing it, or ask about a different part of the paper."
        )
    return (
        "No documents have been loaded into **this** session yet.\n\n"
        "Each chat session keeps its own separate document collection, so papers "
        "added in another session aren't visible here. To load one: pick a file in "
        "the sidebar, then press **Add Files** — selecting a file on its own "
        "doesn't load it."
    )


def _answer_from_docs(state: RAGState) -> str:
    exhausted = state.get("is_relevant") is False and state.get("rewrite_count", 0) >= MAX_QUERY_REWRITES
    if exhausted:
        return (
            "I wasn't able to find relevant information in the uploaded papers "
            "to answer your question. You may want to rephrase your question "
            "or upload additional papers."
        )

    docs = state.get("retrieved_docs") or []
    if not docs:
        return _no_documents_message(state["session_id"])

    context = "\n\n---\n\n".join(doc.page_content for doc in docs[:MAX_ANSWER_DOCS])
    prompt = f"Answer the question using this context:\n\n{context}\n\nQuestion: {state['query']}"
    return message_text(llm.invoke([{"role": "user", "content": prompt}]))


def _format_claim_verdict(state: RAGState) -> str:
    claim = state["query"]
    verdict = state.get("claim_verdict", "")
    papers = state.get("superseding_papers") or []

    header = f"**Claim Verification Result**\n\n> {claim}\n\n**Verdict:** {verdict}\n\n"
    if not papers:
        return header + "*No papers directly superseding this claim were found in recent literature.*"

    listing = "\n\n".join(
        f"{i}. **{p['title']}**\n   {p['summary']}\n   Link: {p['url']}"
        for i, p in enumerate(papers, start=1)
    )
    return (
        f"{header}**Superseding Papers:**\n\n{listing}\n\n"
        "---\n"
        "*You can load any of these papers into your knowledge base "
        "to continue your research with the latest findings.*"
    )


def generate_answer_node(state: RAGState) -> dict:
    route = state.get("route")
    if route == "retrieve":
        answer = _answer_from_docs(state)
    elif route == "verify_claim":
        answer = _format_claim_verdict(state)
    else:
        answer = message_text(
            llm.invoke(
                [{"role": "user", "content": f"Answer from your knowledge.\n\nQuestion: {state['query']}"}]
            )
        )

    return {"answer": answer, "messages": [AIMessage(content=answer)]}


# ------------------------------------------------------------------------- edges


def route_query(state: RAGState) -> str:
    return state["route"]


def after_agent(state: RAGState) -> str:
    # Pending tool calls always win. Skipping them here would leave an
    # AIMessage with unmatched tool_calls in the checkpointer — see agent_node.
    if tools_condition(state) == "tools":
        return "retrieval"
    # Capped turns go through the relevancy check too. The cap needs no branch
    # here: agent_node strips tool calls at the cap, so no further round can
    # start. Routing capped turns straight to the answer skipped the check for
    # every turn that used all its rounds — all ten in the last evaluation.
    return "relevancy_check"


def after_relevancy(state: RAGState) -> str:
    if state.get("is_relevant", False):
        return "generate_answer"
    if state.get("rewrite_count", 0) < MAX_QUERY_REWRITES:
        return "query_rewrite"
    return "generate_answer"


def build_graph(db_path: str = CHECKPOINT_DB):
    # check_same_thread=False because Streamlit reruns hit this from worker threads.
    conn = sqlite3.connect(db_path, check_same_thread=False)

    graph = StateGraph(RAGState)
    graph.add_node("router", router_node)
    graph.add_node("agent_node", agent_node)
    graph.add_node("retrieval", ToolNode(RETRIEVAL_TOOLS))
    graph.add_node("relevancy_check", relevancy_check_node)
    graph.add_node("query_rewrite", query_rewrite_node)
    graph.add_node("verify_claim", verify_claim_node)
    graph.add_node("generate_answer", generate_answer_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        route_query,
        {
            "retrieve": "agent_node",
            "verify_claim": "verify_claim",
            "direct_answer": "generate_answer",
        },
    )
    graph.add_conditional_edges(
        "agent_node",
        after_agent,
        {"retrieval": "retrieval", "relevancy_check": "relevancy_check"},
    )
    graph.add_conditional_edges(
        "relevancy_check",
        after_relevancy,
        {"query_rewrite": "query_rewrite", "generate_answer": "generate_answer"},
    )
    graph.add_edge("retrieval", "agent_node")
    graph.add_edge("query_rewrite", "agent_node")
    graph.add_edge("verify_claim", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile(checkpointer=SqliteSaver(conn))

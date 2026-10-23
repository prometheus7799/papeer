"""The `/btw` side channel.

Deliberately isolated from the RAG graph: no vector store, no checkpointer, no
session history. These are throwaway off-topic questions, and letting them into
the conversation state would muddy the paper-focused context.
"""

from typing import Iterator

from backend import prompts, web
from backend.llm import chat_model, message_text
from backend.models import BtwRouteDecision

_llm = chat_model()


def _needs_web_search(query: str) -> bool:
    decision: BtwRouteDecision = _llm.with_structured_output(BtwRouteDecision).invoke(
        [
            {"role": "system", "content": prompts.BTW_ROUTER},
            {"role": "user", "content": query},
        ]
    )
    return decision.needs_web_search


def _system_prompt(query: str) -> str:
    """Pick between a grounded web answer and a straight knowledge answer."""
    if not _needs_web_search(query):
        return prompts.BTW_ANSWER_DIRECT

    results = web.search(query)
    if not results:
        return prompts.BTW_ANSWER_DIRECT

    return prompts.BTW_ANSWER_FROM_WEB.format(
        context="\n\n".join(r["content"] for r in results),
        sources="\n".join(f"- {r['url']}" for r in results),
    )


def handle_btw(query: str) -> Iterator[str]:
    """Stream an answer to an off-topic question, searching the web if needed."""
    messages = [
        {"role": "system", "content": _system_prompt(query)},
        {"role": "user", "content": query},
    ]
    for chunk in _llm.stream(messages):
        text = message_text(chunk)
        if text:
            yield text

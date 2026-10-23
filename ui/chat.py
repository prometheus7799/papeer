"""The chat pane: header, transcript, and running a turn through the graph."""

import streamlit as st

from backend.btw_handler import handle_btw
from backend.llm import message_text
from backend.rag_graph import initial_state
from ui import sessions

BTW_PREFIX = "/btw"
_CURSOR = "▌"
_SIDE_CHANNEL_NOTE = "Side channel — not saved to session history."


def render_header() -> None:
    st.title("📚 Papeer — Research Paper Assistant")
    st.markdown(
        "🔍 **Ask questions** from your uploaded papers &nbsp;·&nbsp; "
        "✅ **Verify claims** against recent literature &nbsp;·&nbsp; "
        "🌐 **Search the web** for the latest findings\n\n"
        "> Upload documents in the sidebar and start chatting below."
    )
    st.divider()


def render_history(active_sid: str) -> None:
    for msg in st.session_state.chats.get(active_sid, []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Restored-from-checkpoint turns carry no snapshot; skip the expander.
            if msg.get("graph_state"):
                _state_inspector(msg["turn"], msg["graph_state"])


def handle_input(active_sid: str) -> None:
    prompt = st.chat_input("Ask about your papers, verify a claim, or search the web…")
    if not prompt:
        return

    if prompt.strip().lower().startswith(BTW_PREFIX):
        _run_btw_turn(prompt)
    else:
        _run_graph_turn(active_sid, prompt)


def _state_inspector(turn: int, snapshot: dict) -> None:
    with st.expander(f"📊 Graph state · turn {turn}", expanded=False):
        st.json(snapshot)


def _stream_into(placeholder, chunks) -> str:
    """Render chunks as they arrive, then return the assembled text."""
    text = ""
    for chunk in chunks:
        text += chunk
        placeholder.markdown(text + _CURSOR)
    placeholder.markdown(text)
    return text


def _run_btw_turn(prompt: str) -> None:
    """`/btw` bypasses the graph entirely and is never written to history."""
    query = prompt.strip()[len(BTW_PREFIX):].strip()

    with st.chat_message("user"):
        st.markdown(prompt)
        st.caption(_SIDE_CHANNEL_NOTE)

    with st.chat_message("assistant"):
        if not query:
            st.markdown(f"Please add a question after `{BTW_PREFIX}`, e.g. `{BTW_PREFIX} What is attention?`")
        else:
            _stream_into(st.empty(), handle_btw(query))
        st.caption(_SIDE_CHANNEL_NOTE)


def _run_graph_turn(active_sid: str, prompt: str) -> None:
    chats = st.session_state.chats.setdefault(active_sid, [])
    st.session_state.turns.setdefault(active_sid, 0)
    is_first_message = not chats

    with st.chat_message("user"):
        st.markdown(prompt)

    chats.append({"role": "user", "content": prompt})
    st.session_state.turns[active_sid] += 1
    turn = st.session_state.turns[active_sid]

    if is_first_message:
        sessions.maybe_rename(active_sid, prompt)

    graph = st.session_state.graph
    config = {"configurable": {"thread_id": active_sid}}

    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer = _stream_into(
            placeholder, _answer_chunks(graph, initial_state(prompt, active_sid), config)
        )

        final_values = graph.get_state(config).values
        if not answer:
            # Non-streaming routes (verify_claim, canned fallbacks) only ever
            # land in state, so read the answer back from there.
            answer = final_values.get("answer") or "No response generated."
            placeholder.markdown(answer)

        snapshot = sessions.snapshot_state(final_values)
        _state_inspector(turn, snapshot)

    chats.append(
        {"role": "assistant", "content": answer, "graph_state": snapshot, "turn": turn}
    )

    if is_first_message:
        st.rerun()  # pick up the freshly generated session name in the sidebar


def _answer_chunks(graph, state: dict, config: dict):
    """Yield only the tokens the user should see — the final answer, not tool chatter."""
    for chunk, metadata in graph.stream(state, config, stream_mode="messages"):
        if metadata.get("langgraph_node") != "generate_answer":
            continue
        text = message_text(chunk)
        if text:
            yield text

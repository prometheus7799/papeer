"""Session bookkeeping.

Two stores, deliberately separate:
  - sessions.json holds the lightweight metadata the sidebar needs (id, name,
    created_at) so the list renders without touching the graph.
  - The LangGraph SQLite checkpointer holds the actual conversation, keyed by
    thread_id == session_id. It is the source of truth after a restart.
"""

import json
import uuid
from datetime import datetime

import streamlit as st

from backend import prompts
from backend.config import SESSIONS_FILE
from backend.llm import chat_model, message_text

_SNIPPET_CHARS = 300  # how much of each message/doc we keep in the state inspector

_naming_llm = chat_model()


def _load_metadata() -> dict:
    try:
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_metadata() -> None:
    SESSIONS_FILE.write_text(
        json.dumps(st.session_state.sessions_meta, indent=2), encoding="utf-8"
    )


def create() -> str:
    """Start a new empty session and return its id."""
    sid = str(uuid.uuid4())
    st.session_state.sessions_meta[sid] = {
        "id": sid,
        "name": "New Session",
        "created_at": datetime.now().isoformat(),
        "is_named": False,
    }
    _save_metadata()
    st.session_state.chats[sid] = []
    st.session_state.turns[sid] = 0
    return sid


def switch(session_id: str) -> None:
    """Make a session active, restoring its history from the checkpointer if needed."""
    st.session_state.active_session_id = session_id
    if session_id not in st.session_state.chats:
        st.session_state.chats[session_id] = _restore_history(session_id)
    if session_id not in st.session_state.turns:
        st.session_state.turns[session_id] = sum(
            1 for m in st.session_state.chats[session_id] if m["role"] == "assistant"
        )


def sorted_sessions() -> list[dict]:
    """Newest first — what the sidebar renders."""
    return sorted(
        st.session_state.sessions_meta.values(),
        key=lambda s: s["created_at"],
        reverse=True,
    )


def bootstrap(graph) -> None:
    """Populate session_state on first load and pick an active session."""
    st.session_state.setdefault("graph", graph)
    st.session_state.setdefault("sessions_meta", _load_metadata())
    st.session_state.setdefault("chats", {})
    st.session_state.setdefault("turns", {})

    if "active_session_id" in st.session_state:
        return

    if st.session_state.sessions_meta:
        latest = max(sorted_sessions(), key=lambda s: s["created_at"])
        switch(latest["id"])
    else:
        st.session_state.active_session_id = create()


# ---------------------------------------------------------------------- naming


def maybe_rename(session_id: str, first_message: str) -> None:
    """Name a session from its opening message. Runs once per session."""
    meta = st.session_state.sessions_meta.get(session_id, {})
    if meta.get("is_named"):
        return

    meta["name"] = _generate_name(first_message)
    meta["is_named"] = True
    _save_metadata()


def _generate_name(first_message: str) -> str:
    try:
        response = _naming_llm.invoke(
            [
                {"role": "system", "content": prompts.SESSION_TITLE},
                {"role": "user", "content": first_message[:500]},
            ]
        )
        return message_text(response).strip()
    except Exception:
        # A missing title is cosmetic; never let it break the first message.
        return "New Session"


# ------------------------------------------------------------------- history


def _restore_history(session_id: str) -> list[dict]:
    """Rebuild the visible chat log from the checkpointer after a restart.

    Only user and assistant turns are surfaced — tool traffic stays hidden.
    Restored turns have no graph snapshot, so the inspector is simply omitted.
    """
    graph = st.session_state.graph
    try:
        state = graph.get_state({"configurable": {"thread_id": session_id}})
    except Exception:
        return []
    if not state or not state.values:
        return []

    history: list[dict] = []
    turn = 0
    for msg in state.values.get("messages", []):
        kind = type(msg).__name__
        # Checkpointed Gemini replies store content as block lists, so this has
        # to flatten rather than str() — otherwise restored chats render as
        # raw Python dicts.
        content = message_text(msg)
        if kind == "HumanMessage":
            history.append({"role": "user", "content": content})
        elif kind in ("AIMessage", "AIMessageChunk"):
            turn += 1
            history.append({"role": "assistant", "content": content, "turn": turn})
    return history


def snapshot_state(values: dict) -> dict:
    """Make a graph state JSON-serializable for the debug inspector.

    Messages and documents are truncated — the inspector is for orientation,
    not for reading whole papers back.
    """
    out = {}
    for key, value in values.items():
        if key == "messages":
            out[key] = [
                {
                    "type": type(m).__name__,
                    "content": (
                        m.content[:_SNIPPET_CHARS]
                        if isinstance(m.content, str)
                        else repr(m.content)[:_SNIPPET_CHARS]
                    ),
                }
                for m in (value or [])
            ]
        elif key == "retrieved_docs":
            out[key] = [
                {"content": d.page_content[:_SNIPPET_CHARS], "metadata": d.metadata}
                for d in (value or [])
            ]
        else:
            out[key] = value
    return out

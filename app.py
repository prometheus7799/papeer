"""Papeer — Streamlit entry point.

Wiring only. The RAG workflow lives in backend/, the rendering in ui/.
Run with: streamlit run app.py
"""

import streamlit as st

from backend.rag_graph import build_graph
from ui import chat, sessions, sidebar

st.set_page_config(page_title="Papeer", page_icon="📚", layout="centered")


@st.cache_resource
def get_graph():
    """Built once per process — compiling it on every rerun would be wasteful."""
    return build_graph()


sessions.bootstrap(get_graph())
active_sid = st.session_state.active_session_id

sidebar.render(active_sid)
chat.render_header()
chat.render_history(active_sid)
chat.handle_input(active_sid)

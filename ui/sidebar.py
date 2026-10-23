"""Sidebar: session switcher plus the three ways to get a paper into a session."""

import tempfile
from pathlib import Path

import streamlit as st

from backend.paper_loader import load_arxiv, load_document, load_webpage
from backend.vector_store import add_paper, list_papers
from ui import sessions


def render(active_sid: str) -> None:
    with st.sidebar:
        _session_controls()
        st.divider()
        st.markdown("## 📄 Documents")
        _file_uploader(active_sid)
        _url_loader(active_sid)
        _arxiv_loader(active_sid)
        st.divider()
        _document_list(active_sid)


def _session_controls() -> None:
    if st.button("+ New Chat", use_container_width=True):
        st.session_state.active_session_id = sessions.create()
        st.rerun()

    st.divider()
    st.markdown("## 💬 Sessions")

    for session in sessions.sorted_sessions():
        sid = session["id"]
        is_active = sid == st.session_state.active_session_id
        clicked = st.button(
            session["name"],
            key=f"sess_{sid}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        )
        if clicked and not is_active:
            sessions.switch(sid)
            st.rerun()


def _ingest(label: str, session_id: str, loader, *args) -> bool:
    """Run a loader and push the chunks into the session's collection.

    Returns True on success. Failures are reported inline rather than raised —
    one bad URL in a batch shouldn't take down the others.
    """
    try:
        docs = loader(*args)
        add_paper(docs, session_id)
        st.success(f"Loaded: {label}")
        return True
    except Exception as exc:
        st.error(f"Failed: {label} — {exc}")
        return False


def _file_uploader(active_sid: str) -> None:
    st.markdown("**Upload Files**")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or Markdown",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
        key=f"uploader_{active_sid}",
        label_visibility="collapsed",
    )

    # Streamlit hands back the same files on every rerun, so track what we've
    # already embedded to avoid paying for it twice.
    processed_key = f"processed_files_{active_sid}"
    processed = st.session_state.setdefault(processed_key, set())

    # A picked file looks identical to a loaded one in Streamlit's file card, so
    # say plainly that it isn't loaded until the button is pressed.
    pending = [f.name for f in (uploaded_files or []) if f.name not in processed]
    if pending:
        st.warning(f"{len(pending)} file(s) selected but not loaded — press **Add Files**.")

    if not st.button("Add Files", use_container_width=True, key="btn_add_files"):
        return
    if not uploaded_files:
        st.warning("No files selected.")
        return

    with st.spinner("Processing files…"):
        for f in uploaded_files:
            if f.name in processed:
                st.info(f"Already loaded: {f.name}")
                continue
            if _load_upload(f, active_sid):
                processed.add(f.name)
    st.rerun()


def _load_upload(uploaded_file, session_id: str) -> bool:
    """Spool an upload to disk (the loaders need a real path), then ingest it."""
    tmp_path = None
    try:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        docs = load_document(tmp_path)
        # The loader titles chunks after the temp file, which is a random name.
        title = Path(uploaded_file.name).stem
        for doc in docs:
            doc.metadata["title"] = title

        add_paper(docs, session_id)
        st.success(f"Added: {uploaded_file.name}")
        return True
    except Exception as exc:
        st.error(f"Failed: {uploaded_file.name} — {exc}")
        return False
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def _url_loader(active_sid: str) -> None:
    st.markdown("**Web Pages**")
    url_input = st.text_area(
        "URLs (one per line)",
        key=f"url_area_{active_sid}",
        height=80,
        label_visibility="collapsed",
        placeholder="https://example.com/paper",
    )

    if not st.button("Load URLs", use_container_width=True, key="btn_load_urls"):
        return

    urls = [u.strip() for u in url_input.splitlines() if u.strip()]
    if not urls:
        st.warning("Enter at least one URL.")
        return

    with st.spinner("Loading web pages…"):
        for url in urls:
            _ingest(url[:60], active_sid, load_webpage, url)
    st.rerun()


def _arxiv_loader(active_sid: str) -> None:
    st.markdown("**ArXiv Papers**")
    query = st.text_input(
        "Paper title or ArXiv ID",
        key=f"arxiv_input_{active_sid}",
        label_visibility="collapsed",
        placeholder="1706.03762  or  Attention Is All You Need",
    )

    if not st.button("Load ArXiv Paper", use_container_width=True, key="btn_load_arxiv"):
        return
    if not query.strip():
        st.warning("Enter a paper title or ArXiv ID.")
        return

    with st.spinner("Loading from ArXiv…"):
        _ingest(query.strip(), active_sid, load_arxiv, query.strip())
    st.rerun()


def _document_list(active_sid: str) -> None:
    st.markdown("### Loaded Documents")
    try:
        titles = list_papers(active_sid)
    except Exception:
        st.caption("Could not load document list — try refreshing.")
        return

    if not titles:
        st.caption("No documents in this session yet. Documents are per-session — a new chat starts empty.")
        return
    for title in titles:
        st.markdown(f"- {title}")

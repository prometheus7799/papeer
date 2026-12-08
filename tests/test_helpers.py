from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, AIMessageChunk

from backend.llm import message_text
from backend.paper_loader import _extract_arxiv_id
from backend.rag_graph import _merge_docs
from backend.vector_store import _collection_name


def doc(text: str, **metadata) -> Document:
    return Document(page_content=text, metadata=metadata)


# ------------------------------------------------------------------ _merge_docs


def test_merge_docs_appends_new_chunks_in_order():
    merged = _merge_docs([doc("a")], [doc("b"), doc("c")])
    assert [d.page_content for d in merged] == ["a", "b", "c"]


def test_merge_docs_drops_chunks_already_collected():
    merged = _merge_docs([doc("a", source="first")], [doc("a", source="second"), doc("b")])
    assert [d.page_content for d in merged] == ["a", "b"]
    assert merged[0].metadata["source"] == "first"  # the earlier copy wins


def test_merge_docs_drops_duplicates_within_one_batch():
    merged = _merge_docs([], [doc("a"), doc("a"), doc("b")])
    assert [d.page_content for d in merged] == ["a", "b"]


def test_merge_docs_treats_none_as_empty():
    assert [d.page_content for d in _merge_docs(None, [doc("a")])] == ["a"]


def test_merge_docs_leaves_its_inputs_alone():
    current, new = [doc("a")], [doc("b")]
    _merge_docs(current, new)
    assert [d.page_content for d in current] == ["a"]
    assert [d.page_content for d in new] == ["b"]


# ------------------------------------------------------------- _collection_name


def test_collection_name_replaces_uuid_hyphens():
    name = _collection_name("1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed")
    assert name == "papeer_1b9d6bcd_bbfd_4b2d_9b5d_ab8dfbbd4bed"
    assert "-" not in name


def test_collection_name_keeps_ids_without_hyphens():
    assert _collection_name("evaluation_session_42") == "papeer_evaluation_session_42"


# ------------------------------------------------------------ _extract_arxiv_id


@pytest.mark.parametrize(
    "query, expected",
    [
        ("1706.03762", "1706.03762"),
        ("1706.03762v5", "1706.03762"),
        ("https://arxiv.org/abs/2310.06825v1", "2310.06825"),
        ("load arXiv:1501.0001 please", "1501.0001"),
        ("Attention Is All You Need", None),
        ("section 12.3 of the paper", None),
    ],
)
def test_extract_arxiv_id(query, expected):
    assert _extract_arxiv_id(query) == expected


# ----------------------------------------------------------------- message_text


def test_message_text_plain_string_content():
    assert message_text(AIMessage(content="hello")) == "hello"


def test_message_text_joins_text_blocks_and_skips_the_rest():
    message = AIMessage(
        content=[
            {"type": "text", "text": "Hel"},
            {"type": "reasoning", "reasoning": "not for the user"},
            {"type": "text", "text": "lo", "extras": {"signature": "abc"}},
        ]
    )
    assert message_text(message) == "Hello"


def test_message_text_returns_a_plain_str():
    # .text is a str subclass; downstream code checkpoints and JSON-dumps this.
    assert type(message_text(AIMessage(content="hello"))) is str


def test_message_text_stream_chunk():
    assert message_text(AIMessageChunk(content="tok")) == "tok"


def test_message_text_block_list_without_text_attribute():
    message = SimpleNamespace(content=[{"text": "a"}, "not a block", {"type": "image"}, {"text": "b"}])
    assert message_text(message) == "ab"


def test_message_text_bare_string():
    assert message_text("raw") == "raw"

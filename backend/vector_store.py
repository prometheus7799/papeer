"""Qdrant-backed vector store, one collection per chat session.

Session isolation is the whole point of the per-collection layout: papers
uploaded in one chat can never surface in another. Embeddings are cached on
disk, so re-uploading the same paper costs no further embedding calls.
"""

import os

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from backend.config import (
    DEFAULT_K,
    EMBEDDING_CACHE_DIR,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
)

_base_embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
# The namespace keys the cache by model, so switching embedding models can never
# serve up vectors produced by the previous one.
embeddings = CacheBackedEmbeddings.from_bytes_store(
    _base_embeddings,
    LocalFileStore(EMBEDDING_CACHE_DIR),
    namespace=EMBEDDING_MODEL,
    query_embedding_cache=True,
    key_encoder="blake2b",
)

# Embedding a large PDF can take a while, hence the generous timeout.
_client = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=120,
)


def _collection_name(session_id: str) -> str:
    # Qdrant rejects hyphens in collection names; session IDs are UUIDs.
    return f"papeer_{session_id.replace('-', '_')}"


def _vectorstore(session_id: str) -> QdrantVectorStore:
    name = _collection_name(session_id)
    if not _client.collection_exists(name):
        _client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    return QdrantVectorStore(client=_client, collection_name=name, embedding=embeddings)


def add_paper(docs: list[Document], session_id: str) -> None:
    _vectorstore(session_id).add_documents(docs)


def search(query: str, session_id: str, k: int = DEFAULT_K) -> list[Document]:
    return _vectorstore(session_id).similarity_search(query, k=k)


def list_papers(session_id: str) -> list[str]:
    """Distinct paper titles in this session, in the order they were added."""
    name = _collection_name(session_id)
    if not _client.collection_exists(name):
        return []

    titles: list[str] = []
    seen: set[str] = set()
    offset = None
    while True:
        points, offset = _client.scroll(
            collection_name=name, with_payload=True, limit=100, offset=offset
        )
        for point in points:
            title = (point.payload or {}).get("metadata", {}).get("title")
            if title and title not in seen:
                seen.add(title)
                titles.append(title)
        if offset is None:
            return titles

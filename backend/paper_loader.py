"""Turn a source (file, URL, or ArXiv reference) into chunked LangChain Documents.

Every loader stamps a human-readable `title` into each chunk's metadata — that
title is what the sidebar lists and what makes retrieved chunks traceable back
to a paper.
"""

import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE

ARXIV_ID = r"\d{4}\.\d{4,5}(?:v\d+)?"
_ARXIV_ID_RE = re.compile(f"({ARXIV_ID})")
_ARXIV_ABS_RE = re.compile(rf"<id>https?://arxiv\.org/abs/({ARXIV_ID})</id>")
_VERSION_SUFFIX_RE = re.compile(r"v\d+$")

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
)
_md_splitter = RecursiveCharacterTextSplitter.from_language(
    "markdown", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
)


def _chunk(docs: list[Document], title: str, splitter=_splitter) -> list[Document]:
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        chunk.metadata["title"] = title
    return chunks


# ---------------------------------------------------------------- file sources


def load_pdf(file_path: str) -> list[Document]:
    return _chunk(PyMuPDFLoader(file_path).load(), Path(file_path).stem)


def load_text(file_path: str) -> list[Document]:
    return _chunk(TextLoader(file_path, encoding="utf-8").load(), Path(file_path).stem)


def load_markdown(file_path: str) -> list[Document]:
    docs = TextLoader(file_path, encoding="utf-8").load()
    return _chunk(docs, Path(file_path).stem, _md_splitter)


def load_webpage(url: str) -> list[Document]:
    docs = WebBaseLoader(url, requests_kwargs={"timeout": 30}).load()
    title = (docs[0].metadata.get("title") or url) if docs else url
    return _chunk(docs, title)


# --------------------------------------------------------------------- ArXiv
#
# These hit the ArXiv Atom API with urllib rather than the `arxiv` package —
# the package proved unreliable for title search and pulls in a dependency we
# would otherwise not need.


def _strip_version(arxiv_id: str) -> str:
    return _VERSION_SUFFIX_RE.sub("", arxiv_id)


def _extract_arxiv_id(query: str) -> str | None:
    """Pull a bare ArXiv ID out of the query, if the user typed one."""
    match = _ARXIV_ID_RE.search(query)
    return _strip_version(match.group(1)) if match else None


def _lookup_title(arxiv_id: str) -> str:
    """Fetch a paper's title by ID. Falls back to the ID if the feed looks odd."""
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    with urllib.request.urlopen(url, timeout=10) as resp:
        xml = resp.read().decode()
    # The feed's own title is <title> #1; the paper's is #2.
    titles = re.findall(r"<title>(.*?)</title>", xml, re.DOTALL)
    return titles[1].strip() if len(titles) > 1 else arxiv_id


def _search_by_title(query: str) -> str:
    """Resolve a paper title to its ArXiv ID via the API's title-phrase search."""
    phrase = query.strip('"')
    search_query = urllib.parse.quote(f'ti:"{phrase}"')
    url = (
        f"https://export.arxiv.org/api/query?search_query={search_query}"
        "&max_results=1&sortBy=relevance"
    )
    with urllib.request.urlopen(url, timeout=15) as resp:
        xml = resp.read().decode()
    match = _ARXIV_ABS_RE.search(xml)
    if not match:
        raise ValueError(f"No ArXiv paper found for: {query}")
    return _strip_version(match.group(1))


def _load_by_arxiv_id(arxiv_id: str) -> list[Document]:
    with urllib.request.urlopen(f"https://arxiv.org/pdf/{arxiv_id}", timeout=60) as resp:
        pdf_bytes = resp.read()

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        docs = PyMuPDFLoader(tmp_path).load()
        if not docs:
            raise ValueError(f"Could not load PDF for ArXiv ID: {arxiv_id}")
        # Many ArXiv PDFs carry no embedded title, so fall back to the API.
        title = (docs[0].metadata.get("title") or "").strip() or _lookup_title(arxiv_id)
        return _chunk(docs, title)
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def load_arxiv(query: str) -> list[Document]:
    """Load an ArXiv paper from either an ID (`1706.03762`) or a title phrase."""
    return _load_by_arxiv_id(_extract_arxiv_id(query) or _search_by_title(query))


# ------------------------------------------------------------------- dispatch

_EXTENSION_LOADERS = {
    ".pdf": load_pdf,
    ".txt": load_text,
    ".md": load_markdown,
    ".markdown": load_markdown,
}


def load_document(source: str) -> list[Document]:
    """Pick a loader from the URL scheme or file extension."""
    if source.startswith(("http://", "https://")):
        return load_webpage(source)

    ext = Path(source).suffix.lower()
    loader = _EXTENSION_LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader(source)

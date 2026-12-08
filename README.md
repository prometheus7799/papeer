# Papeer — Research Paper Assistant

A conversational AI assistant for students and researchers to upload, explore, and verify academic papers through natural language chat.

---

## Project Description

Papeer is a Retrieval-Augmented Generation (RAG) application built with LangGraph, LangChain, and Streamlit. Users upload research papers (PDF, TXT, Markdown, web URL, or ArXiv ID) into isolated sessions, then ask questions about them. The system routes each query intelligently — answering directly from paper content, searching the web for current developments, or verifying whether a claim from a paper has been superseded by newer research.

---

## Target Users

- **Students** reading and trying to understand dense academic papers
- **Researchers** who want to quickly cross-reference claims across multiple papers
- **Literature reviewers** checking whether findings or methods from older papers still hold today
- **Anyone** who wants a conversational interface to a set of documents without manual reading

---

## Features

| Feature | Description |
|---|---|
| **Paper Q&A** | Ask questions about uploaded papers; the system retrieves relevant chunks and generates grounded answers |
| **Claim Verification** | Ask the assistant to verify a claim — it searches the web and ArXiv to determine if the claim is current or superseded, and returns links to newer papers if applicable |
| **Web Search** | For questions about current developments or explicit search requests, live Tavily results are incorporated |
| **Direct Answers** | General knowledge questions are answered without retrieval or web calls |
| **`/btw` Command** | A side-channel for off-topic questions outside the session context. The LLM decides to answer directly or search the web. These exchanges are **not stored in session history** |
| **Multi-session UI** | Open multiple independent sessions simultaneously, each with its own paper collection and conversation history |
| **Auto Session Naming** | Session titles are automatically generated (3–5 words) from the first message using the LLM |
| **Multiple Paper Sources** | Load papers via file upload (PDF, TXT, MD), web URL, or ArXiv ID/title search |
| **Graph State Inspector** | Each assistant turn exposes an expandable JSON view of the LangGraph state for debugging |
| **Streaming Responses** | Assistant responses stream token-by-token with a cursor animation |

---

## How to Use

### 1. Start a session
Launch the app and a default session is created automatically. Use **New Chat** in the sidebar to start additional sessions.

### 2. Upload papers
In the sidebar, choose one of three loading methods:
- **File Upload** — drag and drop a PDF, TXT, or MD file
- **Web URL** — paste one or more URLs (one per line)
- **ArXiv** — enter a paper title or ArXiv ID (e.g. `2303.08774`)

Selecting a file is not the same as loading it — press **Add Files** to embed
it. Loaded papers then appear under "Loaded Documents" in the sidebar.

> **Documents belong to one session.** Each session has its own Qdrant
> collection, so a paper added in one chat is invisible in another, and a new
> chat starts empty. If answers come back saying nothing is loaded, check which
> session is selected before re-uploading.

### 3. Ask questions
Type in the chat input. Example queries:
- *"What methodology does the paper use for evaluation?"*
- *"Verify the claim that encoder-decoder models are the best approach for translation."*
- *"What are the latest developments in diffusion models?"*

### 4. Use `/btw` for off-topic questions
Prefix any message with `/btw` to ask a question outside the current paper context. These exchanges are not saved to the session:
```
/btw What is the difference between RLHF and DPO?
```

---

## Installation

Papeer uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repository
git clone https://github.com/prometheus7799/papeer.git
cd papeer

# Install all dependencies
uv sync

# Copy the example env file and fill in your keys
cp .env.example .env

# Run the Streamlit app
uv run streamlit run app.py
```

To add a new dependency:
```bash
uv add <package-name>
```

Tunables — model names, chunk sizes, retrieval limits — all live in
[`backend/config.py`](backend/config.py). Model names can also be overridden
per-deployment with `PAPEER_CHAT_MODEL` / `PAPEER_EVAL_MODEL`.

The unit tests need no API keys and no network: model calls are scripted, and
Qdrant and Tavily are stubbed out.

```bash
uv run pytest
```

---

## Required API Keys

All keys are loaded from a `.env` file in the project root via `python-dotenv`.

| Variable | Purpose | Where to Get It |
|---|---|---|
| `GOOGLE_API_KEY` | Gemini inference (`gemini-3.5-flash-lite`) and embeddings (`gemini-embedding-001`) | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `TAVILY_API_KEY` | Web search for current developments and claim verification | [tavily.com](https://tavily.com) |
| `QDRANT_URL` | Qdrant Cloud endpoint for the vector store | [cloud.qdrant.io](https://cloud.qdrant.io) |
| `QDRANT_API_KEY` | Authentication for Qdrant Cloud | [cloud.qdrant.io](https://cloud.qdrant.io) |

See [`.env.example`](.env.example) for the file format and the optional model overrides.

### A note on the free tier

The free tier limits both requests per minute and **requests per day**, and the
daily cap is the one that bites. It varies enormously by model: Google's newest
Flash models allow around 20 requests/day, while the Flash-Lite tier allows
roughly 1,000.

That matters because one chat turn is not one request. A `retrieve` query costs
four model calls — router, retrieval agent, relevancy check, answer — so a
20/day model is exhausted after about five messages. Hence the
`gemini-3.5-flash-lite` default in [`backend/config.py`](backend/config.py).

Two consequences worth planning around:

- **Model retirement.** Google withdraws older models from *new* API keys while
  they remain listed by `models.list()`. A sudden `404 ... no longer available
  to new users` means exactly this; the fix is picking a current model, not
  debugging your key.
- **`evaluate.py` is quota-hungry.** Five metrics per test case, each an LLM
  judge call, on top of the RAG calls. The free tier also caps each model at 15
  requests per minute, so the app and the judge share one limiter set to
  `REQUESTS_PER_MINUTE = 12`, and the judge waits out any 429 for the delay the
  API asks for. A 10-question run takes about 25 minutes. Raise
  `REQUESTS_PER_MINUTE` and `MAX_CONCURRENT` once you're on a paid key.

---

## Architecture

```
app.py                     — Streamlit entry point; wiring only
│
├── backend/               — everything that talks to an LLM or a datastore
│   ├── config.py          — every tunable in one place (models, chunking, limits)
│   ├── prompts.py         — all prompt text, kept out of the node logic
│   ├── models.py          — Pydantic schemas for structured LLM outputs
│   ├── rag_graph.py       — LangGraph workflow (router → retrieve/verify/direct → answer)
│   ├── btw_handler.py     — off-topic /btw side channel (streaming, not stored)
│   ├── vector_store.py    — Qdrant Cloud store, one collection per session
│   ├── paper_loader.py    — multi-source loader (PDF, TXT, MD, URL, ArXiv)
│   ├── llm.py             — chat-model factory and response-text flattening
│   └── web.py             — Tavily client wrapper
│
└── ui/                    — Streamlit rendering; no LLM logic
    ├── sessions.py        — session metadata, naming, history restore
    ├── sidebar.py         — session switcher and the three document loaders
    └── chat.py            — transcript rendering and turn execution
```

The dependency rule is one-directional: `ui` imports from `backend`, never the
reverse. `evaluate.py` drives the same graph as the app, so what it scores is
what users get.

### RAG Graph Decision Flow

```
User Query
    │
    ▼
 Router (LLM)
    │
    ├── direct_answer ──────────────────────────► Generate Answer
    │
    ├── retrieve ──► Agent ⇄ Tools (max 3 rounds) ──► Relevancy Check ──► Generate Answer
    │                  ▲                                    │
    │                  └────── Query Rewrite (once) ◄───────┘
    │
    └── verify_claim ──► Web Search + ArXiv Search ──► Verdict + Paper Links
```

---

## How the Project Is Production Optimized

| Optimization | Details |
|---|---|
| **Embedding cache** | `CacheBackedEmbeddings` writes to `./embedding_cache/` so identical text is never re-embedded across sessions — saves API calls and latency, which matters on a rate-limited free tier |
| **Session isolation** | Each session gets its own Qdrant collection (`papeer_{session_id}`) and a separate LangGraph SQLite checkpointer thread — prevents cross-session data leakage |
| **Graph caching** | The LangGraph graph is built once with `@st.cache_resource` and reused across all Streamlit reruns |
| **Streaming responses** | `graph.stream()` is used with message mode so responses appear token-by-token rather than waiting for the full generation |
| **Session persistence** | `sessions.json` persists session metadata; SQLite stores full conversation state — app restarts restore the previous session seamlessly |
| **Temp file cleanup** | Uploaded files are written to a temp path, processed, then deleted regardless of success or failure |
| **Async evaluation** | The evaluation pipeline uses throttled concurrency (2 workers, 10 s throttle) to stay within the Gemini free-tier rate limits |
| **ArXiv reliability** | Claim verification uses two targeted Tavily searches (general web + `site:arxiv.org`) instead of the `arxiv` Python library, which had reliability issues |

---

## Constraints and Why

| Constraint | Why |
|---|---|
| **Max 3 retrieval rounds** | `MAX_RETRIEVAL_ATTEMPTS` caps how many rounds of tool calls the agent may make per turn, so an ambiguous query can't burn tokens indefinitely. Enforced by stripping `tool_calls` off the response at the cap — see below for why binding no tools isn't enough. A capped turn still goes through the relevancy check |
| **The cap is enforced on the message, not the binding** | The obvious implementation — swap in a model with no tools bound — is provider-dependent and silently fails on Gemini, which keeps emitting `functionCall` parts once the history contains them, and `ToolNode` executes them because it owns the tools regardless of the binding. Observed looping 36 times against a cap of 3. Rewriting the message is provider-neutral, and rewriting rather than routing around the calls keeps history valid: an `AIMessage` whose `tool_calls` have no matching `ToolMessage` corrupts the checkpoint for every later turn in that session |
| **One query rewrite** | If the relevancy check rejects the retrieved chunks, the query is rewritten and retried exactly once (`MAX_QUERY_REWRITES`). A second rewrite rarely rescues a query and doubles the wait |
| **Chunk size 1000 / overlap 200** | Balances retrieval precision (smaller = more focused) against context preservation across chunk boundaries. The 200-char overlap ensures sentences split across chunks are still retrievable |
| **Tavily max 3 results for `/btw`** | Keeps the context window manageable for side-channel queries that are intentionally lightweight and unsaved |
| **`/btw` exchanges not stored** | These are deliberately out-of-context questions. Storing them would pollute session history and confuse the LLM's understanding of the paper-focused conversation |
| **Session-scoped Qdrant collections** | Prevents papers from one session leaking into another. Each collection is namespaced by session UUID |
| **Claim verification uses two searches** | A general web search catches blog posts and news; an `arxiv.org`-targeted search catches academic superseding work. One search alone misses one of these two important source types |
| **`k=4` default retrieval chunks** | Balances context richness against prompt length. Too few chunks miss relevant content; too many dilute focus and increase cost |
| **Max 20 chunks in the answer prompt** | `MAX_ANSWER_DOCS`. Several retrieval rounds accumulate more context than an answer needs; chunks arrive in relevance order, so the tail is mostly noise that costs latency and tokens |
| **Retrieved chunks are deduplicated** | Successive rounds re-surface the same top chunks. Without dedup one turn was observed carrying 295 docs covering only 102 distinct chunks — every copy paid for again in the prompt. The dedup is the `retrieved_docs` reducer, so when the model makes two tool calls in one message their results merge instead of colliding |

---

## Evaluation

Papeer includes an automated RAG evaluation pipeline (`evaluate.py`) built on [DeepEval](https://github.com/confident-ai/deepeval).

### Metrics (threshold: 0.7)

| Metric | What It Measures |
|---|---|
| **Contextual Precision** | Are the retrieved chunks relevant to the query? |
| **Contextual Recall** | Does the retrieved context cover all expected information? |
| **Contextual Relevancy** | Is the context relevant to both the input and the expected output? |
| **Answer Relevancy** | Does the generated answer actually address the question? |
| **Faithfulness** | Is the answer grounded in the retrieved context (no hallucination)? |

### Running Evaluation

The evaluation corpus is **not** part of the repository — supply a PDF of your
own, either at `documents/` or via an override:

```bash
PAPEER_EVAL_PDF=path/to/your-paper.pdf uv run python evaluate.py
```

- On first run, synthetic golden test cases are generated from that PDF and cached to `goldens.json`
- Results are written to `eval_results.json` with per-test metric scores, pass/fail status, and failure reasons
- Subsequent runs reuse cached goldens unless `goldens.json` is deleted
- Both the judge and the golden synthesizer are passed an explicit `GeminiModel`. DeepEval defaults to OpenAI when handed a bare model string, and would demand an `OPENAI_API_KEY` that this project no longer uses. Context construction has its own critic model and embedder settings that also default to OpenAI, so those get the Gemini judge and a wrapper around the app's cached Gemini embeddings
- Golden generation needs `chromadb` (a dev dependency, so the Docker image stays lean)
- The PDF's file name may contain only letters, digits, `.`, `_` and `-`. DeepEval names a Chroma collection after the file, and any other character makes generation silently produce zero goldens; `evaluate.py` now stops with an error instead

### Latest results

23 Oct 2026, `gemini-3.5-flash-lite` as both app model and judge, 10 goldens synthesized from
*On Calibration of Modern Neural Networks* (Guo et al., ICML 2017):

| Metric | Mean | Passed (≥ 0.7) |
|---|---|---|
| Faithfulness | 1.000 | 10 / 10 |
| Contextual Recall | 1.000 | 10 / 10 |
| Answer Relevancy | 0.932 | 10 / 10 |
| Contextual Precision | 0.851 | 8 / 10 |
| Contextual Relevancy | 0.581 | 4 / 10 |

Every query used all three retrieval rounds, and deduplication dropped 55% of the
chunks those rounds returned (130 returned, 58 kept). Contextual relevancy is the weak
spot: the right passages are retrieved (recall 1.0), but extra rounds add loosely related
ones around them. Ten goldens is a small sample, so read these as indicative.

This run predates the fix that sends capped turns through the relevancy check.
All ten turns hit the cap, so none of them were relevancy-checked or rewritten.

---

## Deployment

### Docker

```bash
docker build -t papeer .
```

The image installs dependencies with `uv sync --locked` from `uv.lock`, so it
gets exactly the versions resolved locally. If the lock file and
`pyproject.toml` have drifted, the build fails rather than installing something
you never tested — run `uv lock` and rebuild.

Anything the app writes (chat history, session list, embedding cache) lives in
the container's filesystem and is lost on restart unless mounted. Uploaded
papers survive regardless, since they live in Qdrant Cloud. The three paths are
env-overridable so they can be pointed at a volume — full command in
[docs/docker.md](docs/docker.md).

### Streamlit Community Cloud

Streamlit Cloud installs from `requirements.txt`, not `uv.lock`, so regenerate
it after any dependency change or the deploy will install stale packages:

```bash
uv export --no-hashes --no-emit-project --format requirements-txt -o requirements.txt
```

Set the four API keys as **Secrets** in the Streamlit Cloud dashboard rather
than committing them.

---

## Further Documentation

| Document | Contents |
|---|---|
| [docs/docker.md](docs/docker.md) | Building and running the container |
| [docs/docker-install-aws.md](docs/docker-install-aws.md) | Installing Docker on an AWS EC2 host |
| [docs/qdrant-setup.md](docs/qdrant-setup.md) | Creating a Qdrant Cloud cluster and getting credentials |
| [docs/graph.png](docs/graph.png) | Rendered LangGraph workflow diagram |

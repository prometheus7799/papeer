"""Single place for every tunable in the app.

Anything you might reasonably want to change per-deployment reads from the
environment first, so containers can be reconfigured without a rebuild.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Models — Google Gemini throughout, on the free AI Studio tier.
# Needs GOOGLE_API_KEY in the environment; nothing here takes a key directly.
#
# A -lite model on purpose. Google's newest Flash models carry a free-tier quota
# of ~20 requests/day, and one chat turn here costs four calls (router, agent,
# relevancy, answer) — barely five messages before it locks out. The Lite tier
# allows ~1000/day, which is the difference between usable and not.
#
# Pinned to a concrete version rather than the `gemini-flash-lite-latest` alias
# so a rollout can't silently change routing behaviour. Google retires models
# for new API keys, so if this starts returning 404, list what yours can reach:
#   uv run python -c "from dotenv import load_dotenv; load_dotenv(); from google import genai; [print(m.name) for m in genai.Client().models.list()]"
CHAT_MODEL = os.getenv("PAPEER_CHAT_MODEL", "gemini-3.5-flash-lite")
EVAL_MODEL = os.getenv("PAPEER_EVAL_MODEL", CHAT_MODEL)

# gemini-embedding-001 returns 3072 dims unless you ask for fewer, and asking
# for fewer means passing output_dimensionality down through every embed call —
# which CacheBackedEmbeddings and Qdrant don't forward. Taking the default keeps
# that plumbing out of the codebase.
EMBEDDING_MODEL = os.getenv("PAPEER_EMBEDDING_MODEL", "models/gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("PAPEER_EMBEDDING_DIM", "3072"))  # must match the model

# Chunking. 1000/200 trades retrieval precision against keeping sentences that
# straddle a chunk boundary findable.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval
DEFAULT_K = 4
# The agent gets this many tool calls to gather context; after that it answers
# with whatever it has. Without a cap, a vague query loops forever.
MAX_RETRIEVAL_ATTEMPTS = 3
# One rewrite only — a second attempt almost never rescues a query and it
# doubles the latency the user sits through.
MAX_QUERY_REWRITES = 1
# Ceiling on chunks fed into the answer prompt. Several retrieval rounds can
# accumulate far more context than an answer needs, and on the free tier a
# bloated prompt costs latency and runs at the per-minute token limit. Chunks
# arrive in relevance order, so this keeps the best ones.
MAX_ANSWER_DOCS = 20

# Web search result counts
WEB_RESULTS_DEFAULT = 3
CLAIM_SEARCH_RESULTS = 5
MAX_SUPERSEDING_PAPERS = 3

# Paths. Overridable so a container can point all mutable state at one mounted
# volume — otherwise every chat history dies with the container.
SESSIONS_FILE = Path(os.getenv("PAPEER_SESSIONS_FILE", "sessions.json"))
CHECKPOINT_DB = os.getenv("PAPEER_CHECKPOINT_DB", "checkpoints.db")
EMBEDDING_CACHE_DIR = os.getenv("PAPEER_EMBEDDING_CACHE_DIR", "./embedding_cache/")

"""Offline RAG evaluation against DeepEval metrics.

Run: uv run python evaluate.py

First run synthesizes golden question/answer pairs from the reference PDF and
caches them to goldens.json. Delete that file to regenerate. Scores land in
eval_results.json.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

# DeepEval's console writer grabs stdout at import time, and the default Windows
# code page chokes on the unicode in its tables. Must happen before the imports.
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# Calls now wait out rate limits inside a task (see _FreeTierGemini), so the
# per-task deadline (180 s by default) has to allow for those waits.
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "900")

from deepeval import evaluate as run_deepeval  # noqa: E402
from deepeval.evaluate import AsyncConfig  # noqa: E402
from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseEmbeddingModel, GeminiModel  # noqa: E402
from deepeval.synthesizer import Synthesizer  # noqa: E402
from deepeval.synthesizer.config import ContextConstructionConfig  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402
from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402

from backend.config import EMBEDDING_MODEL, EVAL_MODEL  # noqa: E402
from backend.paper_loader import load_document  # noqa: E402
from backend.rag_graph import build_graph, initial_state  # noqa: E402
from backend.rag_graph import llm as app_llm  # noqa: E402
from backend.vector_store import add_paper, embeddings  # noqa: E402

# Not shipped with the repository — point this at whatever document you want to
# score the pipeline against.
PDF_PATH = os.getenv("PAPEER_EVAL_PDF", "documents/Openclaw_Research_Report.pdf")
GOLDENS_FILE = Path("goldens.json")
RESULTS_FILE = Path("eval_results.json")
CHECKPOINT_DB = "eval_checkpoints.db"

MAX_CONTEXTS = 5
GOLDENS_PER_CONTEXT = 2
METRIC_THRESHOLD = 0.7

# Tuned for the Gemini free tier, which is far tighter than a paid OpenAI key
# (roughly 10 requests/minute). Five metrics fire per test case, so keep the
# concurrency low — raise both of these if you move to a paid key.
MAX_CONCURRENT = 2
THROTTLE_SECONDS = 10

# The free tier allows 15 requests/minute per model, and the app and the judge
# use the same model. One limiter paces both a little under that cap.
REQUESTS_PER_MINUTE = 12
_PACE = InMemoryRateLimiter(
    requests_per_second=REQUESTS_PER_MINUTE / 60, check_every_n_seconds=0.2, max_bucket_size=1
)
MAX_RATE_LIMIT_RETRIES = 6


def _retry_delay(e: Exception) -> float:
    """Seconds the API asked us to wait ("Please retry in 43.09s"), else 30."""
    match = re.search(r"retry in ([\d.]+)s", str(e))
    return float(match.group(1)) + 1 if match else 30.0


def _is_rate_limit(e: Exception) -> bool:
    return isinstance(e, genai_errors.ClientError) and getattr(e, "code", None) == 429


class _FreeTierGemini(GeminiModel):
    """Judge that respects the shared pace and waits out 429s.

    DeepEval's own retry gave up on the first free-tier 429, ending the run.
    """

    def generate(self, *args, **kwargs):
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            _PACE.acquire()
            try:
                return super().generate(*args, **kwargs)
            except Exception as e:
                if not _is_rate_limit(e) or attempt == MAX_RATE_LIMIT_RETRIES:
                    raise
                time.sleep(_retry_delay(e))

    async def a_generate(self, *args, **kwargs):
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            await _PACE.aacquire()
            try:
                return await super().a_generate(*args, **kwargs)
            except Exception as e:
                if not _is_rate_limit(e) or attempt == MAX_RATE_LIMIT_RETRIES:
                    raise
                await asyncio.sleep(_retry_delay(e))


def _judge() -> GeminiModel:
    return _FreeTierGemini(model=EVAL_MODEL, temperature=0)


class _GeminiEmbedder(DeepEvalBaseEmbeddingModel):
    """DeepEval ships no Gemini embedder; wrap the app's own cached embeddings."""

    def __init__(self):
        super().__init__(model=EMBEDDING_MODEL)

    def load_model(self):
        return embeddings

    def embed_text(self, text: str) -> list[float]:
        return self.model.embed_query(text)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.model.embed_documents(texts)

    async def a_embed_text(self, text: str) -> list[float]:
        return await self.model.aembed_query(text)

    async def a_embed_texts(self, texts: list[str]) -> list[list[float]]:
        return await self.model.aembed_documents(texts)

    def get_model_name(self) -> str:
        return EMBEDDING_MODEL


def _generate_goldens() -> list[dict]:
    # Same story as the metrics: without an explicit model the synthesizer
    # falls back to OpenAI. So does context construction — its critic model and
    # embedder are separate settings that default to OpenAI too.
    judge = _judge()
    synthesizer = Synthesizer(model=judge, max_concurrent=MAX_CONCURRENT)
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=[PDF_PATH],
        include_expected_output=True,
        max_goldens_per_context=GOLDENS_PER_CONTEXT,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=MAX_CONTEXTS,
            critic_model=judge,
            embedder=_GeminiEmbedder(),
        ),
    )
    pairs = [
        {"input": g.input, "expected_output": g.expected_output}
        for g in goldens
        if g.input and g.expected_output
    ]
    GOLDENS_FILE.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    return pairs


def _load_goldens() -> list[dict]:
    if GOLDENS_FILE.exists():
        return json.loads(GOLDENS_FILE.read_text(encoding="utf-8"))
    return _generate_goldens()


def _build_metrics() -> list:
    # A bare model string would send DeepEval to OpenAI; the judge has to be an
    # explicit GeminiModel. It reads GOOGLE_API_KEY from the environment.
    judge = _judge()
    metric_types = [
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        AnswerRelevancyMetric,
        FaithfulnessMetric,
    ]
    return [m(threshold=METRIC_THRESHOLD, model=judge) for m in metric_types]


def _run_query(graph, query: str, session_id: str) -> tuple[str, list[str]]:
    config = {"configurable": {"thread_id": session_id}}
    final_state = graph.invoke(initial_state(query, session_id), config=config)
    answer = final_state.get("answer") or ""
    context = [doc.page_content for doc in (final_state.get("retrieved_docs") or [])]
    return answer, context


def _build_test_cases(graph, docs, pairs: list[dict]) -> list[LLMTestCase]:
    cases = []
    for pair in pairs:
        # A fresh collection per case, so no case can retrieve another's context.
        session_id = f"evaluation_session_{uuid4()}"
        add_paper(docs, session_id)

        # The suffix nudges the router toward `retrieve` instead of answering
        # these from general knowledge, which is what we actually want to score.
        answer, context = _run_query(
            graph, pair["input"] + " as per the report in knowledge base", session_id
        )
        cases.append(
            LLMTestCase(
                input=pair["input"],
                actual_output=answer,
                expected_output=pair["expected_output"],
                retrieval_context=context,
            )
        )
    return cases


def _summarize(results) -> list[dict]:
    return [
        {
            "input": r.input,
            "actual_output": r.actual_output,
            "success": r.success,
            "metrics": [
                {"name": m.name, "score": m.score, "passed": m.success, "reason": m.reason}
                for m in r.metrics_data
            ],
        }
        for r in results.test_results
    ]


def main() -> None:
    if not Path(PDF_PATH).exists() and not GOLDENS_FILE.exists():
        raise SystemExit(
            f"No evaluation document at {PDF_PATH!r}.\n"
            "The corpus is not shipped with the repository. Point PAPEER_EVAL_PDF "
            "at a PDF of your own, or drop one at that path, then re-run."
        )

    # DeepEval names a Chroma collection after the file, and Chroma accepts only
    # [A-Za-z0-9._-]. Any other character fails silently and yields zero goldens.
    if not GOLDENS_FILE.exists() and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", Path(PDF_PATH).stem):
        raise SystemExit(
            f"Rename {Path(PDF_PATH).name!r}: the file name may contain only letters, "
            "digits, '.', '_' and '-'."
        )

    pairs = _load_goldens()
    docs = load_document(PDF_PATH)
    app_llm.rate_limiter = _PACE  # the app's calls share the judge's budget
    graph = build_graph(db_path=CHECKPOINT_DB)

    results = run_deepeval(
        _build_test_cases(graph, docs, pairs),
        _build_metrics(),
        async_config=AsyncConfig(max_concurrent=MAX_CONCURRENT, throttle_value=THROTTLE_SECONDS),
    )

    RESULTS_FILE.write_text(
        json.dumps(_summarize(results), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nResults saved to {RESULTS_FILE}.")


if __name__ == "__main__":
    main()

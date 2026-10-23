"""Tavily access, wrapped so the API key and client live in exactly one place."""

import os
from functools import lru_cache

from tavily import TavilyClient

from backend.config import WEB_RESULTS_DEFAULT


@lru_cache(maxsize=1)
def _client() -> TavilyClient:
    return TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


def search(query: str, max_results: int = WEB_RESULTS_DEFAULT) -> list[dict]:
    """Return Tavily hits as raw dicts, or an empty list if nothing matched."""
    return _client().search(query, max_results=max_results).get("results", [])

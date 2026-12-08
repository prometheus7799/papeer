"""Make the backend importable with no API keys and no network.

The backend builds its clients at import time: Gemini models in rag_graph and
a Qdrant client in vector_store, which also contacts the server to compare
versions as soon as it is constructed. So before any test module imports the
backend, this sets fake credentials and swaps the Qdrant client class out.

The credentials are set outright rather than defaulted. load_dotenv() never
overrides a variable that is already set, so this also keeps the real keys in
.env out of the test run.
"""

import os
from unittest import mock

os.environ.update(
    {
        "GOOGLE_API_KEY": "test-google-key",
        "TAVILY_API_KEY": "test-tavily-key",
        "QDRANT_URL": "http://qdrant.invalid:6333",
        "QDRANT_API_KEY": "test-qdrant-key",
        "LANGSMITH_TRACING": "false",  # graph tests must not ship traces anywhere
    }
)

# vector_store looks the class up once, when it is first imported.
mock.patch("qdrant_client.QdrantClient").start()

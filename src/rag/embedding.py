"""Embedding client for EmbeddingGemma-300m served behind an OpenAI-compatible
HTTP server (llama-server). This module does not load any model itself — it
just calls the /embeddings endpoint. Start the server separately with
./run_embedding_server.sh.
"""

import requests

from rag.config import EMBED_REQUEST_TIMEOUT, EMBED_SERVER_URL

# EmbeddingGemma is trained with task-specific prompt prefixes; using them
# noticeably improves retrieval quality vs. embedding raw text.
_QUERY_PREFIX = "task: search result | query: "
_DOCUMENT_PREFIX = "title: none | text: "


class EmbeddingModel:
    def __init__(self, server_url: str = EMBED_SERVER_URL, timeout: float = EMBED_REQUEST_TIMEOUT):
        self._endpoint = f"{server_url.rstrip('/')}/embeddings"
        self._timeout = timeout

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            self._endpoint,
            json={"input": texts},
            timeout=self._timeout,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([_DOCUMENT_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([_QUERY_PREFIX + text])[0]

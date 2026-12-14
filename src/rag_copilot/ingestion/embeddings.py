"""Dense (Gemini) and sparse (FastEmbed BM25) embedding adapters."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rag_copilot.config import Settings


@dataclass
class SparseVectorData:
    """Sparse vector representation with integer token indices and float weights."""

    indices: list[int]
    values: list[float]


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True when an exception represents HTTP 429 or RESOURCE_EXHAUSTED."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 429 or status_code == 429:
        return True
    message = str(exc).upper()
    return "429" in message or "RESOURCE_EXHAUSTED" in message


class GeminiEmbedder:
    """Dense embedder backed by Google Gemini ``gemini-embedding-001``."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dim: int = 768,
        batch_size: int = 20,
        max_retries: int = 4,
        client: Any = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")

        self.api_key = api_key
        self.model = model
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings, client: Any = None) -> GeminiEmbedder:
        """Construct a ``GeminiEmbedder`` from application ``Settings``."""
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embed_model,
            output_dim=settings.embedding_dim,
            client=client,
        )

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        from google.genai import types

        client = self._get_client()
        config = types.EmbedContentConfig(output_dimensionality=self.output_dim)

        response: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=config,
                )
                break
            except Exception as exc:
                if attempt < self.max_retries and _is_rate_limit_error(exc):
                    time.sleep(2**attempt)
                    continue
                raise

        embeddings = getattr(response, "embeddings", None)
        if not embeddings or len(embeddings) != len(texts):
            got = 0 if not embeddings else len(embeddings)
            raise RuntimeError(
                f"Expected {len(texts)} embeddings from Gemini, got {got}"
            )

        return [[float(v) for v in emb.values] for emb in embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in batches with exponential backoff on 429."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query string."""
        return self.embed_documents([text])[0]


class BM25Embedder:
    """Local sparse BM25 embedder backed by FastEmbed."""

    def __init__(self, model_name: str = "Qdrant/bm25", model: Any = None) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    @staticmethod
    def _to_sparse_vector(emb: Any) -> SparseVectorData:
        return SparseVectorData(
            indices=[int(i) for i in emb.indices],
            values=[float(v) for v in emb.values],
        )

    def embed_sparse(self, texts: list[str]) -> list[SparseVectorData]:
        """Compute BM25 sparse vectors for a list of document texts."""
        if not texts:
            return []
        model = self._get_model()
        return [self._to_sparse_vector(emb) for emb in model.embed(texts)]

    def embed_query_sparse(self, text: str) -> SparseVectorData:
        """Compute a BM25 sparse vector for a single search query."""
        model = self._get_model()
        iterator = (
            model.query_embed(text)
            if hasattr(model, "query_embed")
            else model.embed([text])
        )
        first = next(iter(iterator), None)
        if first is None:
            raise RuntimeError("BM25 model returned no sparse embedding for query")
        return self._to_sparse_vector(first)

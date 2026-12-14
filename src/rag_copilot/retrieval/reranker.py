"""Local CPU ONNX cross-encoder reranker backed by FastEmbed."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from rag_copilot.retrieval.models import RetrievedChunk


class CrossEncoderReranker:
    """Rerank retrieved chunks locally with FastEmbed ``TextCrossEncoder``."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def _score_pairs(self, query: str, documents: list[str]) -> list[float]:
        """Compute cross-encoder relevance logits for ``(query, document)`` pairs."""
        if not documents:
            return []
        model = self._get_model()
        return [float(score) for score in model.rerank(query, documents)]

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
        threshold: float = -4.0,
    ) -> list[RetrievedChunk]:
        """Score ``chunks``, filter out scores below ``threshold``, and return top-k descending."""
        if not chunks or top_k <= 0:
            return []

        scores = self._score_pairs(query, [chunk.content for chunk in chunks])
        if len(scores) != len(chunks):
            raise RuntimeError(
                f"Expected {len(chunks)} rerank scores, got {len(scores)}"
            )

        filtered = [
            replace(chunk, score=float(score))
            for chunk, score in zip(chunks, scores, strict=True)
            if float(score) >= threshold
        ]
        filtered.sort(key=lambda item: item.score, reverse=True)
        return filtered[:top_k]

"""RBAC-enforced hybrid and vector-only retrieval pipeline."""

from __future__ import annotations

import time
from typing import Any, ClassVar, Literal

from rag_copilot.db.qdrant_store import QdrantStore
from rag_copilot.ingestion.embeddings import BM25Embedder, GeminiEmbedder
from rag_copilot.retrieval.models import RetrievedChunk
from rag_copilot.retrieval.reranker import CrossEncoderReranker
from rag_copilot.retrieval.sanitizer import sanitize_query

SearchMode = Literal["hybrid_rerank", "vector_only"]


class Retriever:
    """Orchestrate query sanitization, RBAC Qdrant search, and optional cross-encoder reranking."""

    HYBRID_CANDIDATE_LIMIT: ClassVar[int] = 25

    def __init__(
        self,
        qdrant: QdrantStore,
        embedder: GeminiEmbedder,
        bm25: BM25Embedder,
        reranker: CrossEncoderReranker,
        rerank_threshold: float = -4.0,
    ) -> None:
        self.qdrant = qdrant
        self.embedder = embedder
        self.bm25 = bm25
        self.reranker = reranker
        self.rerank_threshold = rerank_threshold

    @staticmethod
    def _to_chunks(rows: list[dict[str, Any]]) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=str(row["chunk_id"]),
                doc_id=str(row["doc_id"]),
                content=str(row["content"]),
                score=float(row["score"]),
                domain=str(row["domain"]),
                allowed_roles=list(row["allowed_roles"]),
            )
            for row in rows
        ]

    def retrieve(
        self,
        question: str,
        user_role: str,
        search_mode: SearchMode = "hybrid_rerank",
        domain: str | None = None,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], int, int]:
        """Retrieve RBAC-filtered chunks and return ``(chunks, retrieval_ms, rerank_ms)``."""
        sanitized = sanitize_query(question)
        if not user_role or not user_role.strip():
            raise ValueError("user_role must not be empty")
        if search_mode not in ("hybrid_rerank", "vector_only"):
            raise ValueError(f"Unsupported search_mode: {search_mode}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        t_retrieval_start = time.perf_counter()
        dense_vec = self.embedder.embed_query(sanitized)

        if search_mode == "vector_only":
            raw_rows = self.qdrant.search_dense_only(
                dense_vec=dense_vec,
                user_role=user_role,
                domain=domain,
                limit=top_k,
            )
            retrieval_ms = int((time.perf_counter() - t_retrieval_start) * 1000)
            return self._to_chunks(raw_rows), retrieval_ms, 0

        sparse_vec = self.bm25.embed_query_sparse(sanitized)
        candidate_limit = max(self.HYBRID_CANDIDATE_LIMIT, top_k)
        raw_rows = self.qdrant.search_hybrid(
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            user_role=user_role,
            domain=domain,
            limit=candidate_limit,
        )
        retrieval_ms = int((time.perf_counter() - t_retrieval_start) * 1000)

        candidates = self._to_chunks(raw_rows)
        t_rerank_start = time.perf_counter()
        reranked = self.reranker.rerank(
            query=sanitized,
            chunks=candidates,
            top_k=top_k,
            threshold=self.rerank_threshold,
        )
        rerank_ms = int((time.perf_counter() - t_rerank_start) * 1000)
        return reranked, retrieval_ms, rerank_ms

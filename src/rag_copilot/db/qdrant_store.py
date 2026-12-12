"""Qdrant hybrid vector store with RBAC payload filtering and RRF fusion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from qdrant_client import models

from rag_copilot.ingestion.chunker import TextChunk
from rag_copilot.ingestion.embeddings import SparseVectorData

if TYPE_CHECKING:
    from rag_copilot.config import Settings


def build_rbac_filter(user_role: str, domain: str | None = None) -> models.Filter:
    """Build a Qdrant filter enforcing ``allowed_roles`` membership and optional ``domain``."""
    conditions: list[models.Condition] = [
        models.FieldCondition(
            key="allowed_roles",
            match=models.MatchAny(any=[user_role]),
        )
    ]
    if domain:
        conditions.append(
            models.FieldCondition(
                key="domain",
                match=models.MatchValue(value=domain),
            )
        )
    return models.Filter(must=conditions)


class QdrantStore:
    """Qdrant repository supporting dense + BM25 sparse storage and hybrid RRF search."""

    DENSE_VECTOR_NAME: ClassVar[str] = "dense"
    SPARSE_VECTOR_NAME: ClassVar[str] = "bm25"

    def __init__(
        self,
        url: str,
        collection_name: str = "enterprise_rag",
        embedding_dim: int = 768,
        client: Any = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings, client: Any = None) -> QdrantStore:
        """Construct a ``QdrantStore`` from application ``Settings``."""
        return cls(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            embedding_dim=settings.embedding_dim,
            client=client,
        )

    def _get_client(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=self.url)
        return self._client

    def ensure_collection(self) -> None:
        """Create the hybrid dense+sparse collection if it does not already exist."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.embedding_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        dense_vecs: list[list[float]],
        sparse_vecs: list[SparseVectorData],
        payloads: list[dict[str, Any]],
    ) -> None:
        """Upsert chunk points with named dense and BM25 sparse vectors."""
        lengths = {len(chunks), len(dense_vecs), len(sparse_vecs), len(payloads)}
        if len(lengths) != 1:
            raise ValueError(
                "chunks, dense_vecs, sparse_vecs, and payloads must have the same length"
            )
        if not chunks:
            return

        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    self.DENSE_VECTOR_NAME: dense_vec,
                    self.SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                },
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "heading_path": chunk.heading_path,
                    "content": chunk.content,
                    **payload,
                },
            )
            for chunk, dense_vec, sparse_vec, payload in zip(
                chunks, dense_vecs, sparse_vecs, payloads, strict=True
            )
        ]
        self._get_client().upsert(collection_name=self.collection_name, points=points)

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all stored chunk points belonging to ``doc_id``."""
        self._get_client().delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
        )

    @staticmethod
    def _format_points(points: Sequence[Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for point in points:
            payload = point.payload or {}
            results.append(
                {
                    "chunk_id": str(payload.get("chunk_id", point.id)),
                    "doc_id": str(payload.get("doc_id", "")),
                    "content": str(payload.get("content", "")),
                    "score": float(point.score),
                    "domain": str(payload.get("domain", "")),
                    "allowed_roles": list(payload.get("allowed_roles", [])),
                }
            )
        return results

    def search_hybrid(
        self,
        dense_vec: list[float],
        sparse_vec: SparseVectorData,
        user_role: str,
        domain: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Execute RBAC-filtered dense + BM25 hybrid search fused with RRF."""
        rbac_filter = build_rbac_filter(user_role=user_role, domain=domain)
        prefetch_limit = max(limit * 2, limit)
        response = self._get_client().query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=self.DENSE_VECTOR_NAME,
                    filter=rbac_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices,
                        values=sparse_vec.values,
                    ),
                    using=self.SPARSE_VECTOR_NAME,
                    filter=rbac_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return self._format_points(response.points)

    def search_dense_only(
        self,
        dense_vec: list[float],
        user_role: str,
        domain: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Execute RBAC-filtered dense-only vector search."""
        rbac_filter = build_rbac_filter(user_role=user_role, domain=domain)
        response = self._get_client().query_points(
            collection_name=self.collection_name,
            query=dense_vec,
            using=self.DENSE_VECTOR_NAME,
            query_filter=rbac_filter,
            limit=limit,
            with_payload=True,
        )
        return self._format_points(response.points)

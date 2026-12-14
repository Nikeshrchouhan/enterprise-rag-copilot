from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
from qdrant_client import QdrantClient

from rag_copilot.db.qdrant_store import QdrantStore
from rag_copilot.ingestion.chunker import TextChunk
from rag_copilot.ingestion.embeddings import SparseVectorData
from rag_copilot.retrieval import (
    CrossEncoderReranker,
    RetrievedChunk,
    Retriever,
    sanitize_query,
)


def test_sanitize_query_rejects_empty_and_whitespace():
    with pytest.raises(ValueError, match="empty"):
        sanitize_query("")
    with pytest.raises(ValueError, match="empty"):
        sanitize_query("    ")
    with pytest.raises(ValueError, match="empty"):
        sanitize_query("\x00\t\n\r   ")


def test_sanitize_query_strips_control_chars_redacts_pii_and_truncates():
    raw = (
        "  Check \x00logs\x07 for alice.smith+ops@corp.co.uk "
        "using AIzaSyDummyKey123456789, sk-proj-secret987654, "
        "and Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.xyz\n"
    )
    cleaned = sanitize_query(raw)
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert "\n" not in cleaned
    assert "alice.smith+ops@corp.co.uk" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "AIzaSyDummyKey123456789" not in cleaned
    assert "sk-proj-secret987654" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9.abc.xyz" not in cleaned
    assert cleaned.count("[REDACTED_KEY]") == 3

    long_query = "word " * 300
    truncated = sanitize_query(long_query)
    assert len(truncated) == 1000

    with pytest.raises(ValueError, match="max_chars"):
        sanitize_query("valid query", max_chars=0)


def test_sanitize_query_normalizes_newlines_and_tabs_without_word_concatenation():
    assert (
        sanitize_query("Fix this error:\n\tERR_BQ_403_SA_TOKEN")
        == "Fix this error: ERR_BQ_403_SA_TOKEN"
    )
    assert sanitize_query("Line1\r\nLine2\t\tLine3") == "Line1 Line2 Line3"
    assert sanitize_query("  foo\x00bar\n   baz  ") == "foobar baz"


def test_reranker_filters_threshold_sorts_descending_and_caps_top_k(
    monkeypatch: pytest.MonkeyPatch,
):
    reranker = CrossEncoderReranker(model=None)
    calls: list[tuple[str, list[str]]] = []

    def fake_score_pairs(query: str, documents: list[str]) -> list[float]:
        calls.append((query, list(documents)))
        return [-4.01, -4.0, 2.5, 0.75, -1.2, 4.1]

    monkeypatch.setattr(reranker, "_score_pairs", fake_score_pairs)

    chunks = [
        RetrievedChunk("c1", "d1", "below threshold", 0.9, "runbook", ["analyst"]),
        RetrievedChunk("c2", "d2", "exact threshold", 0.1, "runbook", ["analyst"]),
        RetrievedChunk("c3", "d3", "high match", 0.2, "runbook", ["analyst"]),
        RetrievedChunk("c4", "d4", "medium match", 0.3, "runbook", ["analyst"]),
        RetrievedChunk("c5", "d5", "low match", 0.4, "runbook", ["analyst"]),
        RetrievedChunk("c6", "d6", "top match", 0.5, "runbook", ["analyst"]),
    ]

    result = reranker.rerank("restart airflow", chunks, top_k=4, threshold=-4.0)
    assert calls == [("restart airflow", [c.content for c in chunks])]
    assert [c.chunk_id for c in result] == ["c6", "c3", "c4", "c5"]
    assert [c.score for c in result] == [4.1, 2.5, 0.75, -1.2]
    # Original chunks are not mutated
    assert chunks[5].score == 0.5

    # Exact threshold -4.0 is kept when top_k allows it
    all_kept = reranker.rerank("restart airflow", chunks, top_k=10, threshold=-4.0)
    assert [c.chunk_id for c in all_kept] == ["c6", "c3", "c4", "c5", "c2"]
    assert all_kept[-1].score == -4.0

    # Empty chunks short-circuits without calling _score_pairs
    calls.clear()
    assert reranker.rerank("restart airflow", [], top_k=5) == []
    assert calls == []


def test_reranker_score_pairs_with_injected_model():
    class _FakeCrossEncoder:
        def __init__(self) -> None:
            self.calls: list[tuple[str, list[str]]] = []

        def rerank(self, query: str, documents: list[str]):
            self.calls.append((query, list(documents)))
            return iter([0.2, 1.8])

    fake_model = _FakeCrossEncoder()
    reranker = CrossEncoderReranker(model=fake_model)

    assert reranker._score_pairs("q", []) == []
    assert fake_model.calls == []

    scores = reranker._score_pairs("q", ["doc a", "doc b"])
    assert scores == [0.2, 1.8]
    assert fake_model.calls == [("q", ["doc a", "doc b"])]


@dataclass
class _StubEmbedder:
    calls: list[str]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return [0.25, 0.75]


@dataclass
class _StubBM25:
    calls: list[str]

    def embed_query_sparse(self, text: str) -> SparseVectorData:
        self.calls.append(text)
        return SparseVectorData(indices=[7, 9], values=[1.2, 0.8])


class _StubQdrant:
    def __init__(self) -> None:
        self.dense_calls: list[dict[str, Any]] = []
        self.hybrid_calls: list[dict[str, Any]] = []

    def search_dense_only(
        self,
        dense_vec: list[float],
        user_role: str,
        domain: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        self.dense_calls.append(
            {
                "dense_vec": dense_vec,
                "user_role": user_role,
                "domain": domain,
                "limit": limit,
            }
        )
        return [
            {
                "chunk_id": "c-dense-1",
                "doc_id": "runbooks/dag.md",
                "content": "Dense match",
                "score": 0.88,
                "domain": "runbook",
                "allowed_roles": ["analyst", "admin"],
            }
        ]

    def search_hybrid(
        self,
        dense_vec: list[float],
        sparse_vec: SparseVectorData,
        user_role: str,
        domain: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        self.hybrid_calls.append(
            {
                "dense_vec": dense_vec,
                "sparse_vec": sparse_vec,
                "user_role": user_role,
                "domain": domain,
                "limit": limit,
            }
        )
        return [
            {
                "chunk_id": "c-hyb-1",
                "doc_id": "runbooks/dag.md",
                "content": "Irrelevant candidate",
                "score": 0.03,
                "domain": "runbook",
                "allowed_roles": ["data_engineer"],
            },
            {
                "chunk_id": "c-hyb-2",
                "doc_id": "runbooks/spark.md",
                "content": "Relevant candidate",
                "score": 0.02,
                "domain": "runbook",
                "allowed_roles": ["data_engineer"],
            },
        ]


def test_retriever_dispatches_vector_only_and_hybrid_rerank(
    monkeypatch: pytest.MonkeyPatch,
):
    qdrant = _StubQdrant()
    embedder = _StubEmbedder(calls=[])
    bm25 = _StubBM25(calls=[])
    reranker = CrossEncoderReranker(model=None)
    rerank_calls: list[tuple[str, list[str], int, float]] = []

    def fake_score_pairs(query: str, documents: list[str]) -> list[float]:
        rerank_calls.append((query, list(documents), len(documents), -4.0))
        return [-5.5, 3.2]

    monkeypatch.setattr(reranker, "_score_pairs", fake_score_pairs)

    retriever = Retriever(
        qdrant=qdrant,  # type: ignore[arg-type]
        embedder=embedder,  # type: ignore[arg-type]
        bm25=bm25,  # type: ignore[arg-type]
        reranker=reranker,
        rerank_threshold=-4.0,
    )

    # 1. vector_only skips BM25 and reranker
    vec_chunks, vec_ret_ms, vec_rerank_ms = retriever.retrieve(
        question="Contact alice@corp.com about DAG",
        user_role="analyst",
        search_mode="vector_only",
        domain="runbook",
        top_k=5,
    )
    assert embedder.calls == ["Contact [REDACTED_EMAIL] about DAG"]
    assert bm25.calls == []
    assert rerank_calls == []
    assert len(qdrant.dense_calls) == 1
    assert qdrant.dense_calls[0] == {
        "dense_vec": [0.25, 0.75],
        "user_role": "analyst",
        "domain": "runbook",
        "limit": 5,
    }
    assert qdrant.hybrid_calls == []
    assert len(vec_chunks) == 1
    assert vec_chunks[0] == RetrievedChunk(
        chunk_id="c-dense-1",
        doc_id="runbooks/dag.md",
        content="Dense match",
        score=0.88,
        domain="runbook",
        allowed_roles=["analyst", "admin"],
    )
    assert isinstance(vec_ret_ms, int) and vec_ret_ms >= 0
    assert vec_rerank_ms == 0

    # 2. hybrid_rerank fetches top 25 hybrid candidates and reranks to top_k above threshold
    hyb_chunks, hyb_ret_ms, hyb_rerank_ms = retriever.retrieve(
        question="Spark failure with sk-secret123456",
        user_role="data_engineer",
        search_mode="hybrid_rerank",
        domain=None,
        top_k=5,
    )
    assert embedder.calls[-1] == "Spark failure with [REDACTED_KEY]"
    assert bm25.calls == ["Spark failure with [REDACTED_KEY]"]
    assert len(qdrant.hybrid_calls) == 1
    assert qdrant.hybrid_calls[0]["limit"] == 25
    assert qdrant.hybrid_calls[0]["user_role"] == "data_engineer"
    assert qdrant.hybrid_calls[0]["domain"] is None
    assert len(rerank_calls) == 1
    assert rerank_calls[0][0] == "Spark failure with [REDACTED_KEY]"
    assert [c.chunk_id for c in hyb_chunks] == ["c-hyb-2"]
    assert hyb_chunks[0].score == 3.2
    assert isinstance(hyb_ret_ms, int) and hyb_ret_ms >= 0
    assert isinstance(hyb_rerank_ms, int) and hyb_rerank_ms >= 0


def test_retriever_validates_inputs():
    retriever = Retriever(
        qdrant=_StubQdrant(),  # type: ignore[arg-type]
        embedder=_StubEmbedder(calls=[]),  # type: ignore[arg-type]
        bm25=_StubBM25(calls=[]),  # type: ignore[arg-type]
        reranker=CrossEncoderReranker(model=None),
    )
    with pytest.raises(ValueError, match="empty"):
        retriever.retrieve("   ", user_role="analyst")
    with pytest.raises(ValueError, match="user_role"):
        retriever.retrieve("valid question", user_role="  ")
    with pytest.raises(ValueError, match="search_mode"):
        retriever.retrieve("valid question", user_role="analyst", search_mode="bm25_only")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("valid question", user_role="analyst", top_k=0)


def test_retriever_rbac_pre_filtering_with_in_memory_qdrant(
    monkeypatch: pytest.MonkeyPatch,
):
    mem_client = QdrantClient(":memory:")
    store = QdrantStore(
        url="http://localhost:6333",
        collection_name="enterprise_rag",
        embedding_dim=4,
        client=mem_client,
    )
    store.ensure_collection()

    chunks = [
        TextChunk(
            chunk_id=str(uuid5(NAMESPACE_URL, "policies/exec_comp.md::0")),
            doc_id="policies/exec_comp.md",
            chunk_index=0,
            heading_path="Compensation",
            content="Executive bonus pool details.",
        ),
        TextChunk(
            chunk_id=str(uuid5(NAMESPACE_URL, "runbooks/airflow.md::0")),
            doc_id="runbooks/airflow.md",
            chunk_index=0,
            heading_path="Airflow",
            content="Restart scheduler pod to recover stuck DAG.",
        ),
    ]
    store.upsert_chunks(
        chunks=chunks,
        dense_vecs=[[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]],
        sparse_vecs=[
            SparseVectorData(indices=[1], values=[1.0]),
            SparseVectorData(indices=[2], values=[1.0]),
        ],
        payloads=[
            {"domain": "policy", "allowed_roles": ["admin"]},
            {"domain": "runbook", "allowed_roles": ["analyst", "admin"]},
        ],
    )

    class _MemEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

    class _MemBM25:
        def embed_query_sparse(self, text: str) -> SparseVectorData:
            return SparseVectorData(indices=[1, 2], values=[1.0, 1.0])

    reranker = CrossEncoderReranker(model=None)
    monkeypatch.setattr(
        reranker,
        "_score_pairs",
        lambda query, docs: [2.0 for _ in docs],
    )

    retriever = Retriever(
        qdrant=store,
        embedder=_MemEmbedder(),  # type: ignore[arg-type]
        bm25=_MemBM25(),  # type: ignore[arg-type]
        reranker=reranker,
    )

    analyst_chunks, _, _ = retriever.retrieve(
        question="Tell me about bonus and airflow",
        user_role="analyst",
        search_mode="hybrid_rerank",
    )
    assert [c.doc_id for c in analyst_chunks] == ["runbooks/airflow.md"]

    admin_chunks, _, _ = retriever.retrieve(
        question="Tell me about bonus and airflow",
        user_role="admin",
        search_mode="hybrid_rerank",
    )
    assert {c.doc_id for c in admin_chunks} == {
        "policies/exec_comp.md",
        "runbooks/airflow.md",
    }

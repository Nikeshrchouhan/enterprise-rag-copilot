from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
from qdrant_client import QdrantClient, models

from rag_copilot.config import Settings
from rag_copilot.db.qdrant_store import QdrantStore, build_rbac_filter
from rag_copilot.ingestion.chunker import TextChunk
from rag_copilot.ingestion.embeddings import BM25Embedder, GeminiEmbedder, SparseVectorData


@dataclass
class _FakeSparseEmbedding:
    indices: list[int]
    values: list[float]


class _FakeGeminiModels:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        return self._handler(model, contents, config)


class _FakeGeminiClient:
    def __init__(self, handler) -> None:
        self.models = _FakeGeminiModels(handler)


def test_gemini_embedder_batches_texts_and_passes_output_dimensionality():
    def handler(model: str, contents: list[str], config: Any) -> Any:
        assert model == "gemini-embedding-001"
        assert config.output_dimensionality == 768
        embeddings = [
            SimpleNamespace(values=[float(len(text)), 0.5]) for text in contents
        ]
        return SimpleNamespace(embeddings=embeddings)

    client = _FakeGeminiClient(handler)
    embedder = GeminiEmbedder(api_key="test-key", batch_size=2, client=client)

    assert embedder.embed_documents([]) == []
    assert len(client.models.calls) == 0

    vectors = embedder.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert vectors == [[1.0, 0.5], [2.0, 0.5], [3.0, 0.5], [4.0, 0.5], [5.0, 0.5]]
    assert [c["contents"] for c in client.models.calls] == [
        ["a", "bb"],
        ["ccc", "dddd"],
        ["eeeee"],
    ]

    query_vec = embedder.embed_query("lookup")
    assert query_vec == [6.0, 0.5]


def test_gemini_embedder_exponential_backoff_on_rate_limit(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []
    monkeypatch.setattr("rag_copilot.ingestion.embeddings.time.sleep", sleeps.append)

    attempts = 0

    def flaky_handler(model: str, contents: list[str], config: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("HTTP 429 Too Many Requests")
        if attempts == 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])

    embedder = GeminiEmbedder(
        api_key="test-key",
        max_retries=4,
        client=_FakeGeminiClient(flaky_handler),
    )

    result = embedder.embed_documents(["hello"])
    assert result == [[0.1, 0.2]]
    assert attempts == 3
    assert sleeps == [1, 2]


def test_gemini_embedder_exhausts_retries_and_does_not_retry_non_429(
    monkeypatch: pytest.MonkeyPatch,
):
    sleeps: list[float] = []
    monkeypatch.setattr("rag_copilot.ingestion.embeddings.time.sleep", sleeps.append)

    def always_429(model: str, contents: list[str], config: Any) -> Any:
        raise RuntimeError("RESOURCE_EXHAUSTED")

    exhausted = GeminiEmbedder(
        api_key="test-key",
        max_retries=2,
        client=_FakeGeminiClient(always_429),
    )
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        exhausted.embed_documents(["hello"])
    assert sleeps == [1, 2]

    sleeps.clear()
    non_retry_attempts = 0

    def invalid_request(model: str, contents: list[str], config: Any) -> Any:
        nonlocal non_retry_attempts
        non_retry_attempts += 1
        raise ValueError("400 INVALID_ARGUMENT")

    bad_embedder = GeminiEmbedder(
        api_key="test-key",
        max_retries=3,
        client=_FakeGeminiClient(invalid_request),
    )
    with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
        bad_embedder.embed_query("hello")
    assert non_retry_attempts == 1
    assert sleeps == []


def test_bm25_embedder_converts_sparse_embeddings_with_injected_model():
    class _FakeBM25Model:
        def __init__(self) -> None:
            self.embed_calls: list[list[str]] = []
            self.query_calls: list[str] = []

        def embed(self, documents: list[str]):
            self.embed_calls.append(list(documents))
            return [
                _FakeSparseEmbedding(indices=[10, 42], values=[1.25, 0.75])
                for _ in documents
            ]

        def query_embed(self, query: str):
            self.query_calls.append(query)
            return iter([_FakeSparseEmbedding(indices=[42], values=[1.0])])

    fake_model = _FakeBM25Model()
    embedder = BM25Embedder(model=fake_model)

    assert embedder.embed_sparse([]) == []
    assert fake_model.embed_calls == []

    docs_sparse = embedder.embed_sparse(["first chunk", "second chunk"])
    assert docs_sparse == [
        SparseVectorData(indices=[10, 42], values=[1.25, 0.75]),
        SparseVectorData(indices=[10, 42], values=[1.25, 0.75]),
    ]
    assert all(isinstance(i, int) for i in docs_sparse[0].indices)
    assert all(isinstance(v, float) for v in docs_sparse[0].values)

    query_sparse = embedder.embed_query_sparse("second")
    assert query_sparse == SparseVectorData(indices=[42], values=[1.0])
    assert fake_model.query_calls == ["second"]


def test_build_rbac_filter_with_and_without_domain():
    role_only = build_rbac_filter("analyst")
    assert isinstance(role_only, models.Filter)
    assert role_only.must is not None
    assert len(role_only.must) == 1
    assert role_only.must[0].key == "allowed_roles"
    assert isinstance(role_only.must[0].match, models.MatchAny)
    assert role_only.must[0].match.any == ["analyst"]

    with_domain = build_rbac_filter("data_engineer", domain="runbook")
    assert with_domain.must is not None
    assert len(with_domain.must) == 2
    by_key = {cond.key: cond.match for cond in with_domain.must}
    assert by_key["allowed_roles"] == models.MatchAny(any=["data_engineer"])
    assert by_key["domain"] == models.MatchValue(value="runbook")


def test_qdrant_store_fake_client_hybrid_and_dense_result_mapping():
    class _FakeQdrantClient:
        def __init__(self) -> None:
            self.exists = False
            self.created: list[dict[str, Any]] = []
            self.upserted: list[dict[str, Any]] = []
            self.deleted: list[dict[str, Any]] = []
            self.queries: list[dict[str, Any]] = []

        def collection_exists(self, collection_name: str) -> bool:
            return self.exists

        def create_collection(self, **kwargs: Any) -> bool:
            self.created.append(kwargs)
            self.exists = True
            return True

        def upsert(self, **kwargs: Any) -> Any:
            self.upserted.append(kwargs)
            return SimpleNamespace(status="completed")

        def delete(self, **kwargs: Any) -> Any:
            self.deleted.append(kwargs)
            return SimpleNamespace(status="completed")

        def query_points(self, **kwargs: Any) -> Any:
            self.queries.append(kwargs)
            point = models.ScoredPoint(
                id="00000000-0000-0000-0000-000000000001",
                version=1,
                score=0.91,
                payload={
                    "chunk_id": "00000000-0000-0000-0000-000000000001",
                    "doc_id": "runbooks/airflow.md",
                    "content": "Restart scheduler pod",
                    "domain": "runbook",
                    "allowed_roles": ["data_engineer", "admin"],
                },
            )
            return SimpleNamespace(points=[point])

    fake = _FakeQdrantClient()
    store = QdrantStore.from_settings(Settings(), client=fake)

    store.ensure_collection()
    store.ensure_collection()  # idempotent when exists=True
    assert len(fake.created) == 1
    created = fake.created[0]
    assert created["collection_name"] == "enterprise_rag"
    assert created["vectors_config"]["dense"] == models.VectorParams(
        size=768,
        distance=models.Distance.COSINE,
    )
    assert created["sparse_vectors_config"]["bm25"] == models.SparseVectorParams(
        modifier=models.Modifier.IDF,
    )

    chunk = TextChunk(
        chunk_id="00000000-0000-0000-0000-000000000001",
        doc_id="runbooks/airflow.md",
        chunk_index=0,
        heading_path="Recovery",
        content="Restart scheduler pod",
    )
    store.upsert_chunks(
        chunks=[chunk],
        dense_vecs=[[0.1, 0.2]],
        sparse_vecs=[SparseVectorData(indices=[3], values=[1.5])],
        payloads=[{"domain": "runbook", "allowed_roles": ["data_engineer", "admin"]}],
    )
    assert len(fake.upserted) == 1
    upserted_point = fake.upserted[0]["points"][0]
    assert upserted_point.id == chunk.chunk_id
    assert upserted_point.vector["dense"] == [0.1, 0.2]
    assert upserted_point.vector["bm25"] == models.SparseVector(indices=[3], values=[1.5])
    assert upserted_point.payload["doc_id"] == "runbooks/airflow.md"
    assert upserted_point.payload["allowed_roles"] == ["data_engineer", "admin"]

    hybrid_results = store.search_hybrid(
        dense_vec=[0.1, 0.2],
        sparse_vec=SparseVectorData(indices=[3], values=[1.0]),
        user_role="data_engineer",
        domain="runbook",
        limit=10,
    )
    assert hybrid_results == [
        {
            "chunk_id": "00000000-0000-0000-0000-000000000001",
            "doc_id": "runbooks/airflow.md",
            "content": "Restart scheduler pod",
            "score": 0.91,
            "domain": "runbook",
            "allowed_roles": ["data_engineer", "admin"],
        }
    ]
    hybrid_call = fake.queries[0]
    assert hybrid_call["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    assert hybrid_call["limit"] == 10
    assert len(hybrid_call["prefetch"]) == 2
    assert hybrid_call["prefetch"][0].using == "dense"
    assert hybrid_call["prefetch"][1].using == "bm25"
    assert hybrid_call["prefetch"][0].filter == build_rbac_filter("data_engineer", "runbook")

    dense_results = store.search_dense_only(
        dense_vec=[0.1, 0.2],
        user_role="data_engineer",
        domain=None,
        limit=5,
    )
    assert dense_results == hybrid_results
    dense_call = fake.queries[1]
    assert dense_call["using"] == "dense"
    assert dense_call["query_filter"] == build_rbac_filter("data_engineer", None)
    assert dense_call["limit"] == 5

    store.delete_by_doc_id("runbooks/airflow.md")
    assert len(fake.deleted) == 1
    selector = fake.deleted[0]["points_selector"]
    assert isinstance(selector, models.FilterSelector)
    assert selector.filter.must[0].key == "doc_id"
    assert selector.filter.must[0].match == models.MatchValue(value="runbooks/airflow.md")


def test_qdrant_store_in_memory_rbac_domain_and_delete_lifecycle():
    mem_client = QdrantClient(":memory:")
    store = QdrantStore(
        url="http://localhost:6333",
        collection_name="enterprise_rag",
        embedding_dim=4,
        client=mem_client,
    )
    store.ensure_collection()
    info = mem_client.get_collection("enterprise_rag")
    assert info.config.params.vectors["dense"].size == 4
    assert info.config.params.vectors["dense"].distance == models.Distance.COSINE
    assert info.config.params.sparse_vectors["bm25"].modifier == models.Modifier.IDF

    chunks = [
        TextChunk(
            chunk_id=str(uuid5(NAMESPACE_URL, "policies/policy_executive_comp.md::0")),
            doc_id="policies/policy_executive_comp.md",
            chunk_index=0,
            heading_path="Compensation",
            content="Executive bonus schedule.",
        ),
        TextChunk(
            chunk_id=str(uuid5(NAMESPACE_URL, "policies/policy_pii_handling.md::0")),
            doc_id="policies/policy_pii_handling.md",
            chunk_index=0,
            heading_path="Masking",
            content="Hash customer SSN before storage.",
        ),
        TextChunk(
            chunk_id=str(uuid5(NAMESPACE_URL, "runbooks/dag_recovery.md::0")),
            doc_id="runbooks/dag_recovery.md",
            chunk_index=0,
            heading_path="Steps",
            content="Clear failed task state and retry.",
        ),
    ]
    dense_vecs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
    ]
    sparse_vecs = [
        SparseVectorData(indices=[1], values=[1.5]),
        SparseVectorData(indices=[2], values=[1.5]),
        SparseVectorData(indices=[3], values=[1.5]),
    ]
    payloads = [
        {"domain": "policy", "allowed_roles": ["admin"]},
        {"domain": "policy", "allowed_roles": ["data_engineer", "admin"]},
        {"domain": "runbook", "allowed_roles": ["analyst", "data_engineer", "admin"]},
    ]
    store.upsert_chunks(chunks, dense_vecs, sparse_vecs, payloads)

    analyst_hits = store.search_hybrid(
        dense_vec=[1.0, 0.0, 0.0, 0.0],
        sparse_vec=SparseVectorData(indices=[1, 2, 3], values=[1.0, 1.0, 1.0]),
        user_role="analyst",
    )
    assert [h["doc_id"] for h in analyst_hits] == ["runbooks/dag_recovery.md"]

    de_policy_hits = store.search_dense_only(
        dense_vec=[1.0, 0.0, 0.0, 0.0],
        user_role="data_engineer",
        domain="policy",
    )
    assert [h["doc_id"] for h in de_policy_hits] == ["policies/policy_pii_handling.md"]

    admin_hits = store.search_hybrid(
        dense_vec=[1.0, 0.0, 0.0, 0.0],
        sparse_vec=SparseVectorData(indices=[1], values=[1.0]),
        user_role="admin",
    )
    assert len(admin_hits) == 3

    store.delete_by_doc_id("policies/policy_executive_comp.md")
    admin_after_delete = store.search_dense_only(
        dense_vec=[1.0, 0.0, 0.0, 0.0],
        user_role="admin",
    )
    assert {h["doc_id"] for h in admin_after_delete} == {
        "policies/policy_pii_handling.md",
        "runbooks/dag_recovery.md",
    }

    with pytest.raises(ValueError, match="length"):
        store.upsert_chunks(chunks[:1], dense_vecs[:2], sparse_vecs[:1], payloads[:1])

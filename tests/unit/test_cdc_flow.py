from __future__ import annotations

import json
from typing import Any

from fpdf import FPDF
from prefect import Flow
import pytest
from qdrant_client import QdrantClient

from rag_copilot.config import Settings
from rag_copilot.db.postgres import DocSyncRecord
from rag_copilot.db.qdrant_store import QdrantStore
from rag_copilot.ingestion.chunker import TextChunk
from rag_copilot.ingestion.embeddings import SparseVectorData
from rag_copilot.pipelines import (
    CDCDiff,
    compute_cdc_diff,
    run_incremental_ingest,
    trigger_incremental_ingest_flow,
)
from rag_copilot.storage.base import InMemoryObjectStore, ObjectMeta


class _FakePostgresRepo:
    def __init__(self) -> None:
        self.schema_ensured = False
        self.records: dict[str, DocSyncRecord] = {}
        self.marked_deleted: list[str] = []

    def ensure_schema(self) -> None:
        self.schema_ensured = True

    def get_sync_states(self) -> dict[str, DocSyncRecord]:
        return dict(self.records)

    def upsert_sync_state(self, record: DocSyncRecord) -> None:
        self.records[record.doc_id] = record

    def mark_deleted(self, doc_id: str) -> None:
        self.marked_deleted.append(doc_id)
        existing = self.records[doc_id]
        self.records[doc_id] = DocSyncRecord(
            doc_id=existing.doc_id,
            domain=existing.domain,
            doc_type=existing.doc_type,
            content_hash=existing.content_hash,
            status="deleted",
            chunk_count=0,
            allowed_roles=list(existing.allowed_roles),
            last_synced_at=existing.last_synced_at,
        )


class _SpyQdrantStore(QdrantStore):
    def __init__(self, embedding_dim: int = 4) -> None:
        super().__init__(
            url="http://localhost:6333",
            collection_name="test_cdc",
            embedding_dim=embedding_dim,
            client=QdrantClient(":memory:"),
        )
        self.operations: list[tuple[str, Any]] = []

    def ensure_collection(self) -> None:
        self.operations.append(("ensure_collection", self.collection_name))
        super().ensure_collection()

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.operations.append(("delete_by_doc_id", doc_id))
        super().delete_by_doc_id(doc_id)

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        dense_vecs: list[list[float]],
        sparse_vecs: list[SparseVectorData],
        payloads: list[dict[str, Any]],
    ) -> None:
        self.operations.append(("upsert_chunks", [c.doc_id for c in chunks]))
        super().upsert_chunks(chunks, dense_vecs, sparse_vecs, payloads)

    def reset_operations(self) -> None:
        self.operations.clear()


class _FakeGeminiEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[1.0, float(len(t) % 10) / 10.0, 0.2, 0.1] for t in texts]


class _FakeBM25Embedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_sparse(self, texts: list[str]) -> list[SparseVectorData]:
        self.calls.append(list(texts))
        return [SparseVectorData(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]


def _make_pdf_bytes(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, text)
    return bytes(pdf.output())


def test_compute_cdc_diff_handles_new_modified_unchanged_deleted_and_failed_retry():
    object_hashes = {
        "runbooks/new.md": "h_new",
        "runbooks/unchanged.md": "h_same",
        "policies/modified.md": "h_v2",
        "incidents/retry_failed.pdf": "h_bad",
        "runbooks/reappeared.md": "h_re",
    }
    synced_state = {
        "runbooks/unchanged.md": DocSyncRecord(
            "runbooks/unchanged.md", "runbook", "md", "h_same", "synced", 2, ["analyst"]
        ),
        "policies/modified.md": DocSyncRecord(
            "policies/modified.md", "policy", "md", "h_v1", "synced", 3, ["admin"]
        ),
        "incidents/retry_failed.pdf": DocSyncRecord(
            "incidents/retry_failed.pdf", "incident", "pdf", "h_bad", "failed", 0, ["analyst"]
        ),
        "runbooks/reappeared.md": DocSyncRecord(
            "runbooks/reappeared.md", "runbook", "md", "h_re", "deleted", 0, ["analyst"]
        ),
        "catalog/deleted.sql": DocSyncRecord(
            "catalog/deleted.sql", "catalog", "sql", "h_del", "synced", 4, ["analyst"]
        ),
        "catalog/already_deleted.sql": DocSyncRecord(
            "catalog/already_deleted.sql", "catalog", "sql", "h_old", "deleted", 0, ["analyst"]
        ),
        "incidents/removed_failed.pdf": DocSyncRecord(
            "incidents/removed_failed.pdf", "incident", "pdf", "h_err", "failed", 0, ["analyst"]
        ),
    }

    diff = compute_cdc_diff(object_hashes, synced_state)

    assert diff == CDCDiff(
        to_upsert=[
            "incidents/retry_failed.pdf",
            "policies/modified.md",
            "runbooks/new.md",
            "runbooks/reappeared.md",
        ],
        to_delete=["catalog/deleted.sql"],
        unchanged=["runbooks/unchanged.md"],
    )


def test_run_incremental_ingest_skips_staging_paths_and_zero_embeds_on_unchanged_rescan():
    store = InMemoryObjectStore()
    store.put_object_bytes(
        "runbooks/dag_recovery.md",
        b"# DAG Recovery\n\nRestart scheduler when heartbeat stalls.\n",
        "text/markdown",
    )
    store.put_object_bytes(
        "policies/policy_executive_comp.md",
        b"# Executive Comp\n\nAdmin-only compensation policy.\n",
        "text/markdown",
    )
    store.put_object_bytes("v2_changes/policy_data_retention_2026.md", b"# Staging", "text/markdown")
    store.put_object_bytes("v2_changes/DELETE_LIST.txt", b"runbooks/dag_recovery.md\n", "text/plain")
    store.put_object_bytes("DELETE_LIST.txt", b"runbooks/dag_recovery.md\n", "text/plain")

    postgres = _FakePostgresRepo()
    qdrant = _SpyQdrantStore()
    embedder = _FakeGeminiEmbedder()
    bm25 = _FakeBM25Embedder()

    first = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)

    assert first == {"upserted": 2, "deleted": 0, "unchanged": 0, "failed": 0}
    assert postgres.schema_ensured is True
    assert len(embedder.calls) == 2
    assert len(bm25.calls) == 2
    assert set(postgres.records.keys()) == {
        "policies/policy_executive_comp.md",
        "runbooks/dag_recovery.md",
    }
    assert postgres.records["policies/policy_executive_comp.md"].allowed_roles == ["admin"]
    assert postgres.records["policies/policy_executive_comp.md"].status == "synced"
    assert postgres.records["runbooks/dag_recovery.md"].chunk_count == 1

    # Second scan with no changes must trigger 0 embeddings and 0 Qdrant mutations
    embedder.calls.clear()
    bm25.calls.clear()
    qdrant.reset_operations()

    second = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)

    assert second == {"upserted": 0, "deleted": 0, "unchanged": 2, "failed": 0}
    assert embedder.calls == []
    assert bm25.calls == []
    assert all(op[0] == "ensure_collection" for op in qdrant.operations)


def test_run_incremental_ingest_modified_doc_deletes_prior_points_before_upsert():
    store = InMemoryObjectStore()
    store.put_object_bytes(
        "policies/policy_data_retention_2026.md",
        (
            b"# Data Retention Policy\n\n## Orders\nRetain orders for 90 days.\n\n"
            b"## Logs\nRetain logs for 30 days.\n"
        ),
        "text/markdown",
    )

    postgres = _FakePostgresRepo()
    qdrant = _SpyQdrantStore()
    embedder = _FakeGeminiEmbedder()
    bm25 = _FakeBM25Embedder()

    first = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert first == {"upserted": 1, "deleted": 0, "unchanged": 0, "failed": 0}
    assert postgres.records["policies/policy_data_retention_2026.md"].chunk_count == 2

    # Update document to shorter 1-section v2 content
    store.put_object_bytes(
        "policies/policy_data_retention_2026.md",
        b"# Data Retention Policy\n\n## Orders\nRetain orders for 180 days.\n",
        "text/markdown",
    )
    qdrant.reset_operations()

    second = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert second == {"upserted": 1, "deleted": 0, "unchanged": 0, "failed": 0}

    doc_ops = [
        op for op in qdrant.operations if op[0] in {"delete_by_doc_id", "upsert_chunks"}
    ]
    assert doc_ops == [
        ("delete_by_doc_id", "policies/policy_data_retention_2026.md"),
        ("upsert_chunks", ["policies/policy_data_retention_2026.md"]),
    ]

    hits = qdrant.search_dense_only(
        dense_vec=[1.0, 0.0, 0.2, 0.1],
        user_role="analyst",
        limit=10,
    )
    assert len(hits) == 1
    assert "180 days" in hits[0]["content"]
    assert "90 days" not in hits[0]["content"]
    assert postgres.records["policies/policy_data_retention_2026.md"].chunk_count == 1


def test_run_incremental_ingest_deleted_doc_creates_tombstone_and_purges_qdrant():
    store = InMemoryObjectStore()
    store.put_object_bytes("runbooks/a.md", b"# Runbook A\n\nStep 1.\n", "text/markdown")
    store.put_object_bytes("runbooks/b.md", b"# Runbook B\n\nStep 2.\n", "text/markdown")

    postgres = _FakePostgresRepo()
    qdrant = _SpyQdrantStore()
    embedder = _FakeGeminiEmbedder()
    bm25 = _FakeBM25Embedder()

    run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    store.delete_object("runbooks/a.md")
    qdrant.reset_operations()

    result = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert result == {"upserted": 0, "deleted": 1, "unchanged": 1, "failed": 0}
    assert ("delete_by_doc_id", "runbooks/a.md") in qdrant.operations
    assert postgres.marked_deleted == ["runbooks/a.md"]
    assert postgres.records["runbooks/a.md"].status == "deleted"
    assert postgres.records["runbooks/a.md"].chunk_count == 0

    hits = qdrant.search_dense_only(dense_vec=[1.0, 0.0, 0.2, 0.1], user_role="analyst", limit=10)
    assert [h["doc_id"] for h in hits] == ["runbooks/b.md"]

    # Subsequent scan must not re-delete tombstoned doc
    postgres.marked_deleted.clear()
    third = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert third == {"upserted": 0, "deleted": 0, "unchanged": 1, "failed": 0}
    assert postgres.marked_deleted == []


def test_run_incremental_ingest_isolates_corrupt_doc_and_retries_when_repaired():
    store = InMemoryObjectStore()
    store.put_object_bytes("incidents/corrupt.pdf", b"%PDF-1.4\ncorrupt-payload", "application/pdf")
    store.put_object_bytes("runbooks/healthy.md", b"# Healthy\n\nAll good.\n", "text/markdown")

    postgres = _FakePostgresRepo()
    qdrant = _SpyQdrantStore()
    embedder = _FakeGeminiEmbedder()
    bm25 = _FakeBM25Embedder()

    first = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert first == {"upserted": 1, "deleted": 0, "unchanged": 0, "failed": 1}

    failed_rec = postgres.records["incidents/corrupt.pdf"]
    assert failed_rec.status == "failed"
    assert failed_rec.chunk_count == 0
    assert failed_rec.domain == "incident"
    assert failed_rec.doc_type == "pdf"
    assert postgres.records["runbooks/healthy.md"].status == "synced"

    # Repair the PDF and re-run; only the previously failed doc should be processed
    store.put_object_bytes(
        "incidents/corrupt.pdf",
        _make_pdf_bytes("Incident INC-2026-099 resolved after cache flush."),
        "application/pdf",
    )
    embedder.calls.clear()

    second = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert second == {"upserted": 1, "deleted": 0, "unchanged": 1, "failed": 0}
    assert len(embedder.calls) == 1
    assert postgres.records["incidents/corrupt.pdf"].status == "synced"
    assert postgres.records["incidents/corrupt.pdf"].chunk_count >= 1


def test_run_incremental_ingest_is_prefect_flow_and_respects_prefix_scope():
    assert isinstance(run_incremental_ingest, Flow)

    store = InMemoryObjectStore()
    store.put_object_bytes("catalog/fct_orders.sql", b"SELECT 1 AS order_id;", "application/sql")
    store.put_object_bytes("runbooks/b.md", b"# B\n\nRunbook B.\n", "text/markdown")

    postgres = _FakePostgresRepo()
    qdrant = _SpyQdrantStore()
    embedder = _FakeGeminiEmbedder()
    bm25 = _FakeBM25Embedder()

    run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    store.delete_object("runbooks/b.md")

    scoped = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25, prefix="runbooks/")
    assert scoped == {"upserted": 0, "deleted": 1, "unchanged": 0, "failed": 0}
    assert postgres.records["catalog/fct_orders.sql"].status == "synced"
    assert postgres.records["runbooks/b.md"].status == "deleted"


def test_run_incremental_ingest_falls_back_to_sha256_when_etag_is_none_and_isolates_embed_error():
    class _NoEtagStore(InMemoryObjectStore):
        def list_objects(self, prefix: str = "") -> list[ObjectMeta]:
            return [
                ObjectMeta(key=meta.key, size=meta.size, etag=None)
                for meta in super().list_objects(prefix=prefix)
            ]

    class _FlakyEmbedder(_FakeGeminiEmbedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if any("BOOM" in text for text in texts):
                raise RuntimeError("transient embedding failure")
            return super().embed_documents(texts)

    store = _NoEtagStore()
    store.put_object_bytes("runbooks/bad_embed.md", b"# Bad\n\nBOOM payload.\n", "text/markdown")
    store.put_object_bytes("runbooks/good.md", b"# Good\n\nHealthy payload.\n", "text/markdown")

    postgres = _FakePostgresRepo()
    qdrant = _SpyQdrantStore()
    embedder = _FlakyEmbedder()
    bm25 = _FakeBM25Embedder()

    first = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert first == {"upserted": 1, "deleted": 0, "unchanged": 0, "failed": 1}
    assert postgres.records["runbooks/bad_embed.md"].status == "failed"
    assert postgres.records["runbooks/bad_embed.md"].chunk_count == 0
    assert len(postgres.records["runbooks/good.md"].content_hash) == 64
    assert postgres.records["runbooks/good.md"].status == "synced"

    # Re-running with no changes skips good.md (SHA-256 unchanged) and retries bad_embed.md
    embedder.calls.clear()
    second = run_incremental_ingest.fn(store, postgres, qdrant, embedder, bm25)
    assert second == {"upserted": 0, "deleted": 0, "unchanged": 1, "failed": 1}
    assert embedder.calls == []


def test_trigger_incremental_ingest_flow_serializes_zero_credentials(
    monkeypatch: pytest.MonkeyPatch,
):
    assert isinstance(trigger_incremental_ingest_flow, Flow)

    serialized = trigger_incremental_ingest_flow.serialize_parameters(
        {"chunk_max_chars": 1800, "chunk_overlap_chars": 240, "prefix": ""}
    )
    assert serialized == {"chunk_max_chars": 1800, "chunk_overlap_chars": 240, "prefix": ""}
    dumped = json.dumps(serialized).lower()
    for secret_key in (
        "gemini_api_key",
        "minio_secret_key",
        "minio_access_key",
        "postgres_dsn",
        "api_key",
        "secret_key",
        "dsn",
    ):
        assert secret_key not in dumped

    store = InMemoryObjectStore()
    postgres = _FakePostgresRepo()
    qdrant = _SpyQdrantStore()
    embedder = _FakeGeminiEmbedder()
    bm25 = _FakeBM25Embedder()
    test_settings = Settings(
        gemini_api_key="super-secret-gemini-key",
        minio_secret_key="super-secret-minio-key",
        postgres_dsn="postgresql://user:supersecret@db:5432/rag",
        chunk_max_chars=1200,
        chunk_overlap_chars=150,
    )

    monkeypatch.setattr("rag_copilot.pipelines.ingest_flow.get_settings", lambda: test_settings)
    monkeypatch.setattr("rag_copilot.pipelines.ingest_flow.MinIOStore.from_settings", lambda s: store)
    monkeypatch.setattr("rag_copilot.pipelines.ingest_flow.PostgresRepo.from_settings", lambda s: postgres)
    monkeypatch.setattr("rag_copilot.pipelines.ingest_flow.QdrantStore.from_settings", lambda s: qdrant)
    monkeypatch.setattr("rag_copilot.pipelines.ingest_flow.GeminiEmbedder.from_settings", lambda s: embedder)
    monkeypatch.setattr("rag_copilot.pipelines.ingest_flow.BM25Embedder", lambda: bm25)

    captured: dict[str, Any] = {}

    def fake_run_fn(**kwargs: Any) -> dict[str, int]:
        captured.update(kwargs)
        return {"upserted": 0, "deleted": 0, "unchanged": 0, "failed": 0}

    monkeypatch.setattr(run_incremental_ingest, "fn", fake_run_fn)

    summary = trigger_incremental_ingest_flow.fn(
        chunk_max_chars=1200,
        chunk_overlap_chars=150,
        prefix="runbooks/",
    )
    assert summary == {"upserted": 0, "deleted": 0, "unchanged": 0, "failed": 0}
    assert captured["store"] is store
    assert captured["postgres"] is postgres
    assert captured["qdrant"] is qdrant
    assert captured["embedder"] is embedder
    assert captured["bm25"] is bm25
    assert captured["chunk_max_chars"] == 1200
    assert captured["chunk_overlap_chars"] == 150
    assert captured["prefix"] == "runbooks/"

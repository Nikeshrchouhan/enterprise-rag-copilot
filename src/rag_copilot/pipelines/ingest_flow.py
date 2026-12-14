"""Prefect 3 incremental CDC and tombstone ingestion flow."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
from typing import Any

from prefect import flow, task
from prefect.context import FlowRunContext

from rag_copilot.config import get_settings
from rag_copilot.db.postgres import DocSyncRecord, PostgresRepo
from rag_copilot.db.qdrant_store import QdrantStore
from rag_copilot.ingestion.chunker import chunk_markdown
from rag_copilot.ingestion.embeddings import BM25Embedder, GeminiEmbedder
from rag_copilot.ingestion.metadata import resolve_metadata
from rag_copilot.ingestion.parser import DocumentParseError, parse_document
from rag_copilot.storage.base import ObjectMeta, ObjectStorePort
from rag_copilot.storage.minio_store import MinIOStore

logger = logging.getLogger(__name__)


@dataclass
class CDCDiff:
    """Change-data-capture diff between object store and Postgres sync state."""

    to_upsert: list[str]
    to_delete: list[str]
    unchanged: list[str]


def _is_ignored_key(key: str) -> bool:
    """Return True for staging directories, delete manifests, and folder markers."""
    norm = key.replace("\\", "/").lstrip("/")
    if not norm or norm.endswith("/"):
        return True
    if norm == "v2_changes" or norm.startswith("v2_changes/"):
        return True
    if norm == "DELETE_LIST.txt" or norm.endswith("/DELETE_LIST.txt"):
        return True
    return False


def _compute_object_hash(store: ObjectStorePort, obj: ObjectMeta) -> str:
    """Return object ETag when available, falling back to SHA-256 of raw bytes."""
    if obj.etag:
        cleaned = obj.etag.strip('"')
        if cleaned:
            return cleaned
    return hashlib.sha256(store.get_object_bytes(obj.key)).hexdigest()


def compute_cdc_diff(
    object_hashes: dict[str, str],
    synced_state: dict[str, DocSyncRecord],
) -> CDCDiff:
    """Classify documents into ``to_upsert``, ``to_delete``, and ``unchanged``."""
    to_upsert: list[str] = []
    to_delete: list[str] = []
    unchanged: list[str] = []

    for doc_id, current_hash in sorted(object_hashes.items()):
        stored = synced_state.get(doc_id)
        if stored is None or stored.status != "synced" or stored.content_hash != current_hash:
            to_upsert.append(doc_id)
        else:
            unchanged.append(doc_id)

    for doc_id, stored in sorted(synced_state.items()):
        if stored.status == "synced" and doc_id not in object_hashes:
            to_delete.append(doc_id)

    return CDCDiff(to_upsert=to_upsert, to_delete=to_delete, unchanged=unchanged)


@task(name="scan-object-store")
def scan_object_hashes_task(store: ObjectStorePort, prefix: str = "") -> dict[str, str]:
    """List corpus objects under ``prefix`` and collect their content hashes."""
    objects = store.list_objects(prefix=prefix)
    return {
        obj.key: _compute_object_hash(store, obj)
        for obj in objects
        if not _is_ignored_key(obj.key)
    }


@task(name="ingest-document")
def ingest_document_task(
    doc_id: str,
    content_hash: str,
    store: ObjectStorePort,
    postgres: PostgresRepo,
    qdrant: QdrantStore,
    embedder: GeminiEmbedder,
    bm25: BM25Embedder,
    chunk_max_chars: int,
    chunk_overlap_chars: int,
) -> str:
    """Parse, chunk, embed, and upsert a single document with failure isolation."""
    meta: dict[str, Any] | None = None
    try:
        raw_bytes = store.get_object_bytes(doc_id)
        markdown = parse_document(doc_id, raw_bytes)
        meta = resolve_metadata(doc_id, markdown)
        chunks = chunk_markdown(
            doc_id,
            markdown,
            max_chars=chunk_max_chars,
            overlap_chars=chunk_overlap_chars,
        )
        if not chunks:
            raise DocumentParseError(f"Document {doc_id} produced no chunks")

        texts = [chunk.content for chunk in chunks]
        dense_vecs = embedder.embed_documents(texts)
        sparse_vecs = bm25.embed_sparse(texts)
        payloads = [
            {
                "domain": meta["domain"],
                "doc_type": meta["doc_type"],
                "allowed_roles": list(meta["allowed_roles"]),
                "content_hash": content_hash,
            }
            for _ in chunks
        ]

        # Delete stale chunks before upserting updated chunks so shorter v2 docs leave no orphans.
        qdrant.delete_by_doc_id(doc_id)
        qdrant.upsert_chunks(
            chunks=chunks,
            dense_vecs=dense_vecs,
            sparse_vecs=sparse_vecs,
            payloads=payloads,
        )
        postgres.upsert_sync_state(
            DocSyncRecord(
                doc_id=doc_id,
                domain=meta["domain"],
                doc_type=meta["doc_type"],
                content_hash=content_hash,
                status="synced",
                chunk_count=len(chunks),
                allowed_roles=list(meta["allowed_roles"]),
            )
        )
        return "upserted"
    except Exception as exc:
        logger.warning("Failed to ingest document %s: %s", doc_id, exc)
        fallback_meta = meta if meta is not None else resolve_metadata(doc_id, "")
        postgres.upsert_sync_state(
            DocSyncRecord(
                doc_id=doc_id,
                domain=fallback_meta["domain"],
                doc_type=fallback_meta["doc_type"],
                content_hash=content_hash,
                status="failed",
                chunk_count=0,
                allowed_roles=list(fallback_meta["allowed_roles"]),
            )
        )
        return "failed"


@task(name="delete-document")
def delete_document_task(
    doc_id: str,
    postgres: PostgresRepo,
    qdrant: QdrantStore,
) -> str:
    """Delete Qdrant points for ``doc_id`` and record a Postgres tombstone."""
    try:
        qdrant.delete_by_doc_id(doc_id)
        postgres.mark_deleted(doc_id)
        return "deleted"
    except Exception as exc:
        logger.warning("Failed to delete tombstoned document %s: %s", doc_id, exc)
        return "failed"


def _invoke_task(task_fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a Prefect task natively inside a flow run or via .fn in direct unit calls."""
    if FlowRunContext.get() is not None:
        return task_fn(*args, **kwargs)
    return task_fn.fn(*args, **kwargs)


@flow(name="incremental-cdc-ingest")
def run_incremental_ingest(
    store: ObjectStorePort,
    postgres: PostgresRepo,
    qdrant: QdrantStore,
    embedder: GeminiEmbedder,
    bm25: BM25Embedder,
    chunk_max_chars: int = 1800,
    chunk_overlap_chars: int = 240,
    prefix: str = "",
) -> dict[str, int]:
    """Run incremental CDC synchronization from ``store`` into Qdrant and Postgres."""
    postgres.ensure_schema()
    qdrant.ensure_collection()

    object_hashes = _invoke_task(scan_object_hashes_task, store, prefix)
    all_synced = postgres.get_sync_states()
    scoped_synced = (
        {doc_id: rec for doc_id, rec in all_synced.items() if doc_id.startswith(prefix)}
        if prefix
        else all_synced
    )
    diff = compute_cdc_diff(object_hashes, scoped_synced)

    upserted = 0
    deleted = 0
    failed = 0

    for doc_id in diff.to_upsert:
        outcome = _invoke_task(
            ingest_document_task,
            doc_id=doc_id,
            content_hash=object_hashes[doc_id],
            store=store,
            postgres=postgres,
            qdrant=qdrant,
            embedder=embedder,
            bm25=bm25,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )
        if outcome == "upserted":
            upserted += 1
        else:
            failed += 1

    for doc_id in diff.to_delete:
        outcome = _invoke_task(
            delete_document_task,
            doc_id=doc_id,
            postgres=postgres,
            qdrant=qdrant,
        )
        if outcome == "deleted":
            deleted += 1
        else:
            failed += 1

    return {
        "upserted": upserted,
        "deleted": deleted,
        "unchanged": len(diff.unchanged),
        "failed": failed,
    }


@flow(name="incremental-cdc-ingest-managed")
def trigger_incremental_ingest_flow(
    chunk_max_chars: int = 1800,
    chunk_overlap_chars: int = 240,
    prefix: str = "",
) -> dict[str, int]:
    """Build service adapters from settings inside the flow so no secrets are serialized."""
    settings = get_settings()
    store = MinIOStore.from_settings(settings)
    postgres = PostgresRepo.from_settings(settings)
    qdrant = QdrantStore.from_settings(settings)
    embedder = GeminiEmbedder.from_settings(settings)
    bm25 = BM25Embedder()
    return run_incremental_ingest.fn(
        store=store,
        postgres=postgres,
        qdrant=qdrant,
        embedder=embedder,
        bm25=bm25,
        chunk_max_chars=chunk_max_chars,
        chunk_overlap_chars=chunk_overlap_chars,
        prefix=prefix,
    )

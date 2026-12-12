# Enterprise Data Catalog & Incident Copilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible, Dockerized Enterprise Data Catalog & Incident Copilot RAG platform with incremental CDC ingestion, hybrid search (Dense + BM25), cross-encoder reranking, RBAC pre-filtering, automated evaluation, and a 3-tab Streamlit UI using only free resources (`GEMINI_API_KEY` + local Docker).

**Architecture:** Two decoupled pipelines share Qdrant and PostgreSQL: a Prefect-orchestrated incremental CDC flow pulls synthetic enterprise documents from MinIO via an `ObjectStorePort` interface, parses and chunks them with RBAC metadata, generates Gemini dense + local FastEmbed BM25 vectors, and upserts/tombstones Qdrant and Postgres; a FastAPI service serves grounded Gemini Flash answers using RBAC-filtered hybrid search + local cross-encoder reranking while logging telemetry and evaluation metrics for the Streamlit dashboard.

**Tech Stack:** Python 3.11, Docker Compose, MinIO, Qdrant (`qdrant-client`), PostgreSQL 16 (`psycopg`), Prefect 3, FastAPI, Streamlit, Google GenAI SDK (`google-genai`: `gemini-embedding-001` 768-dim & `gemini-2.5-flash`), FastEmbed (`Qdrant/bm25`, `Xenova/ms-marco-MiniLM-L-6-v2`), `pymupdf4llm`, `fpdf2` (synthetic PDF generation), `pytest`.

**Spec:** [2026-12-12-enterprise-rag-copilot-design.md](file:///c:/Users/nikes/Documents/RAG%20learning/docs/superpowers/specs/2026-12-12-enterprise-rag-copilot-design.md)

## Global Constraints

- **Python & Packaging:** Python `>=3.11`; `src/` layout under `src/rag_copilot/`; configuration via `pydantic-settings` reading `.env`.
- **Zero Paid Services:** Only external API is Google AI Studio free tier (`GEMINI_API_KEY`); BM25 and Cross-Encoder run locally on CPU via `fastembed`.
- **Docker Compose Services (7):** `minio` (`9000`/`9001`), `minio-init`, `qdrant` (`6333`/`6334`), `postgres` (`5432`), `prefect-server` (`4200`), `api` (`8000`), `ui` (`8501`).
- **Vector Dimensions & Collection:** Qdrant collection `enterprise_rag` with named dense vector `"dense"` (`size=768`, `Cosine`) and named sparse vector `"bm25"` (`Modifier.IDF`), deterministic UUIDv5 point IDs from `f"{doc_id}::{chunk_index}"`.
- **Chunking Spec:** Heading-aware split targeting `~450` tokens (`1800` chars) with `~60` tokens (`240` chars) overlap, prepending `[Source: {doc_id} | Section: {heading_path}]` to every chunk.
- **RBAC Pre-Filtering:** Mandatory `allowed_roles` payload filter inside Qdrant (`MatchAny`) before scoring/reranking; never post-filter via LLM prompt.
- **Search Modes:** Every query and evaluation supports `"hybrid_rerank"` (Top 25 Dense + Top 25 BM25 via RRF -> Cross-Encoder Top 5) and `"vector_only"` (Top 5 Dense, no reranker).

## Review Focus

1. **Empty, oversized, or secret-containing user queries:** `sanitize_query` must reject empty/whitespace queries with `ValueError`, truncate/reject queries > `1000` chars, and redact emails/API keys (`[REDACTED_EMAIL]`, `[REDACTED_KEY]`) before logging or LLM calls (tested in Task 7).
2. **Corrupted or zero-byte files during ingestion:** `parse_document` must raise a typed `DocumentParseError` on unreadable/empty inputs so `ingest_flow` marks Postgres `doc_sync_state.status = 'failed'` without advancing `content_hash` (tested in Tasks 4 & 6).
3. **Gemini free-tier 429 rate limits during embedding or generation:** `GeminiEmbedder` must exponentially back off on 429s; `GroundedGenerator` must fall back after 3 retries to returning formatted Top-5 chunks with `fallback_used=True` (tested in Tasks 5 & 8).
4. **Unchanged re-scans and modified/deleted files (CDC):** Re-running ingestion on unchanged MinIO objects must trigger `0` embedding calls; modified files must delete prior Qdrant points by `doc_id` before upserting; deleted files must delete Qdrant points and set `status = 'deleted'` (tested in Task 6).
5. **Unauthorized role queries & unanswerable questions:** `analyst` querying `policies/policy_executive_compensation_table_access.md` must return `0` chunks from Qdrant and yield a refusal; questions outside the corpus must fall below rerank threshold (`-4.0`) or trigger strict grounded refusal (tested in Tasks 7, 8 & 9).

---

## File Structure Overview

- `pyproject.toml`, `.env.example`, `docker-compose.yml`, `Dockerfile.api`, `Dockerfile.ui`, `src/rag_copilot/config.py` — packaging, settings, and container orchestration.
- `data_gen/generate_corpus.py`, `data_gen/apply_cdc_demo.py` — deterministic 24-file NovaCart Retail corpus (`.md`, `.yml`, `.sql`, `.pdf`) + `v2_changes/`.
- `src/rag_copilot/storage/{base.py, minio_store.py, cloud_stubs.py}` — `ObjectStorePort` protocol, MinIO adapter, GCS/ADLS stubs.
- `src/rag_copilot/db/{postgres.py, qdrant_store.py}` — Postgres schema/repository (`doc_sync_state`, `query_logs`, `eval_runs`) and Qdrant hybrid collection client.
- `src/rag_copilot/ingestion/{parser.py, chunker.py, metadata.py, embeddings.py}` — layout-aware parsing, breadcrumb chunking, RBAC metadata, Gemini + FastEmbed BM25 embedders.
- `src/rag_copilot/pipelines/ingest_flow.py` — Prefect CDC diff, upsert, tombstone delete, and failure-isolation flow.
- `src/rag_copilot/retrieval/{sanitizer.py, retriever.py, reranker.py, generator.py}` — PII/input guardrails, `vector_only` vs `hybrid_rerank`, local Cross-Encoder, grounded Gemini generator with fallback.
- `src/rag_copilot/api/main.py` — FastAPI routes (`/health`, `/api/v1/query`, `/api/v1/feedback`, `/api/v1/sync/*`, `/api/v1/eval/*`).
- `eval/{golden_dataset.json, run_eval.py}` — 30-case golden benchmark + metric computation (`Recall@5`, `MRR@5`, `RBAC Isolation`, `Faithfulness`, `Answer Relevance`).
- `ui/app.py` — 3-tab Streamlit UI (Copilot Chat, CDC Inspector, Evaluation Dashboard).
- `tests/unit/*`, `tests/integration/test_end_to_end_pipeline.py`, `README.md`.

---

### Task 1: Project Scaffolding, Config & Docker Compose Stack

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `src/rag_copilot/__init__.py`
- Create: `src/rag_copilot/config.py`
- Create: `docker-compose.yml`
- Create: `Dockerfile.api`
- Create: `Dockerfile.ui`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: Environment variables / `.env`
- Produces: `Settings` (Pydantic `BaseSettings`) and `get_settings() -> Settings` in `src/rag_copilot/config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_config.py
from rag_copilot.config import Settings


def test_settings_defaults_and_env_override(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("QDRANT_COLLECTION", "enterprise_rag")
    cfg = Settings()
    assert cfg.gemini_api_key == "test-key-123"
    assert cfg.qdrant_collection == "enterprise_rag"
    assert cfg.embedding_dim == 768
    assert cfg.chunk_max_chars == 1800
    assert cfg.chunk_overlap_chars == 240
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_config.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'rag_copilot'`

- [ ] **Step 3: Create `pyproject.toml`, `.env.example`, and `src/rag_copilot/config.py`**

Create `pyproject.toml` with Python `>=3.11`, dependencies (`fastapi`, `uvicorn[standard]`, `pydantic-settings`, `psycopg[binary]`, `qdrant-client`, `minio`, `prefect>=3.0`, `google-genai`, `fastembed`, `pymupdf4llm`, `fpdf2`, `pyyaml`, `streamlit`, `httpx`, `pytest`), and `[tool.pytest.ini_options]` setting `pythonpath = ["src", "."]`.  
Implement `Settings(BaseSettings)` and `@lru_cache def get_settings() -> Settings` in `src/rag_copilot/config.py` with fields for `gemini_api_key`, `gemini_embed_model="gemini-embedding-001"`, `gemini_llm_model="gemini-2.5-flash"`, `embedding_dim=768`, `chunk_max_chars=1800`, `chunk_overlap_chars=240`, `rerank_score_threshold=-4.0`, `minio_endpoint`, `minio_access_key`, `minio_secret_key`, `minio_bucket="enterprise-docs"`, `qdrant_url`, `qdrant_collection="enterprise_rag"`, `postgres_dsn`, `prefect_api_url`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_config.py -v`  
Expected: PASS

- [ ] **Step 5: Create `docker-compose.yml`, `Dockerfile.api`, `Dockerfile.ui` and validate syntax**

Define all 7 services from the spec (`minio`, `minio-init`, `qdrant`, `postgres`, `prefect-server`, `api`, `ui`) with healthchecks (`pg_isready`, MinIO `/minio/health/live`, Qdrant `/readyz`) and shared network.  
Run: `docker compose config -q`  
Expected: Exit code `0` (valid compose config).

- [ ] **Step 6: Initialize git (if needed) and commit**

```bash
git init
git add pyproject.toml .env.example src/rag_copilot/__init__.py src/rag_copilot/config.py docker-compose.yml Dockerfile.api Dockerfile.ui tests/unit/test_config.py
git commit -m "chore: scaffold project config and 7-service docker-compose stack"
```

---

### Task 2: Synthetic Enterprise Corpus Generator ("NovaCart Retail")

**Files:**
- Create: `data_gen/__init__.py`
- Create: `data_gen/generate_corpus.py`
- Create: `data_gen/apply_cdc_demo.py`
- Test: `tests/unit/test_corpus_generator.py`

**Interfaces:**
- Consumes: `ObjectStorePort` (from Task 3, or local `Path` output dir)
- Produces: `generate_corpus(output_dir: Path) -> list[Path]` and `apply_cdc_demo_changes(store: ObjectStorePort, corpus_dir: Path) -> dict[str, list[str]]`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_corpus_generator.py
from pathlib import Path
from data_gen.generate_corpus import generate_corpus


def test_generate_corpus_creates_24_baseline_files_and_v2_changes(tmp_path: Path):
    files = generate_corpus(tmp_path)
    assert len(files) == 24
    rel = {f.relative_to(tmp_path).as_posix() for f in files}
    assert "runbooks/runbook_bq_403_permission.md" in rel
    assert "incidents/INC-2026-041_black_friday_latency.pdf" in rel
    assert "incidents/INC-2026-058_net_mrr_discrepancy.pdf" in rel
    assert "policies/policy_executive_compensation_table_access.md" in rel
    assert (tmp_path / "v2_changes" / "policy_data_retention_2026.md").exists()
    assert (tmp_path / "v2_changes" / "runbook_composer_scheduler_heartbeat.md").exists()
    # Verify exact error tokens exist for BM25 tests
    bq403 = (tmp_path / "runbooks" / "runbook_bq_403_permission.md").read_text(encoding="utf-8")
    assert "ERR_BQ_403_SA_TOKEN" in bq403
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_corpus_generator.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'data_gen'`

- [ ] **Step 3: Implement `generate_corpus` and `apply_cdc_demo_changes`**

In `data_gen/generate_corpus.py`, deterministically write the 24 baseline files across `catalog/` (8 files), `runbooks/` (6 files), `incidents/` (5 files, using `fpdf2` to render clean multi-column metric tables in `INC-2026-041_black_friday_latency.pdf` and `INC-2026-058_net_mrr_discrepancy.pdf`), and `policies/` (5 files with distinct RBAC sensitivity), plus `v2_changes/` (updated `policy_data_retention_2026.md` changing 90 -> 180 days, new `runbook_composer_scheduler_heartbeat.md` with `ERR_AIRFLOW_HB_501`, and `DELETE_LIST.txt` naming `incidents/INC-2026-063_schema_drift_checkout.md`).  
In `data_gen/apply_cdc_demo.py`, implement `apply_cdc_demo_changes(store, corpus_dir)` to upload the 2 `v2_changes` docs and delete `incidents/INC-2026-063_schema_drift_checkout.md`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_corpus_generator.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add data_gen/ tests/unit/test_corpus_generator.py
git commit -m "feat: add deterministic NovaCart Retail synthetic corpus and CDC demo generator"
```

---

### Task 3: Storage Port Abstraction & PostgreSQL Repository

**Files:**
- Create: `src/rag_copilot/storage/__init__.py`
- Create: `src/rag_copilot/storage/base.py`
- Create: `src/rag_copilot/storage/minio_store.py`
- Create: `src/rag_copilot/storage/cloud_stubs.py`
- Create: `src/rag_copilot/db/__init__.py`
- Create: `src/rag_copilot/db/postgres.py`
- Test: `tests/unit/test_storage_and_postgres.py`

**Interfaces:**
- Consumes: `Settings`
- Produces:
  - `ObjectMeta(key: str, size: int, etag: str | None)`
  - `ObjectStorePort` (`list_objects`, `get_object_bytes`, `put_object_bytes`, `delete_object`)
  - `MinIOStore`, `InMemoryObjectStore` (for unit tests), `GCSStore` / `ADLSStore` stubs
  - `PostgresRepo` (`ensure_schema()`, `get_sync_states() -> dict[str, DocSyncRecord]`, `upsert_sync_state(record: DocSyncRecord)`, `mark_deleted(doc_id: str)`, `log_query(...)`, `update_feedback(trace_id: str, feedback: int)`, `save_eval_run(...)`, `get_latest_eval_runs() -> list[dict]`)

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_storage_and_postgres.py
from rag_copilot.storage.base import InMemoryObjectStore, ObjectStorePort
from rag_copilot.storage.cloud_stubs import ADLSStore, GCSStore
from rag_copilot.db.postgres import PostgresRepo


def test_in_memory_store_satisfies_object_store_port():
    store: ObjectStorePort = InMemoryObjectStore()
    store.put_object_bytes("runbooks/a.md", b"hello", "text/markdown")
    assert [o.key for o in store.list_objects("runbooks/")] == ["runbooks/a.md"]
    assert store.get_object_bytes("runbooks/a.md") == b"hello"
    store.delete_object("runbooks/a.md")
    assert store.list_objects() == []


def test_cloud_stubs_raise_not_implemented_with_guidance():
    import pytest
    for cls in (GCSStore, ADLSStore):
        with pytest.raises(NotImplementedError):
            cls().list_objects()


def test_postgres_ddl_contains_all_spec_tables():
    sql = PostgresRepo.SCHEMA_SQL
    for table in ("doc_sync_state", "query_logs", "eval_runs"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_storage_and_postgres.py -v`  
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `ObjectStorePort`, `MinIOStore`, `cloud_stubs.py`, and `PostgresRepo`**

Implement `ObjectStorePort` + `InMemoryObjectStore` in `base.py`, `MinIOStore` wrapping `minio.Minio` in `minio_store.py`, documented `GCSStore` / `ADLSStore` adapters in `cloud_stubs.py`, and `PostgresRepo` (using `psycopg`) with exact DDL from Section 5.1 of the spec in `db/postgres.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_storage_and_postgres.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/rag_copilot/storage/ src/rag_copilot/db/postgres.py tests/unit/test_storage_and_postgres.py
git commit -m "feat: add ObjectStorePort abstraction, MinIO/cloud stubs, and Postgres repo"
```

---

### Task 4: Document Parsing, Structure-Aware Chunking & RBAC Metadata

**Files:**
- Create: `src/rag_copilot/ingestion/__init__.py`
- Create: `src/rag_copilot/ingestion/parser.py`
- Create: `src/rag_copilot/ingestion/chunker.py`
- Create: `src/rag_copilot/ingestion/metadata.py`
- Test: `tests/unit/test_parser_chunker_metadata.py`

**Interfaces:**
- Consumes: Raw file bytes + `doc_id: str`
- Produces:
  - `DocumentParseError(Exception)`
  - `parse_document(doc_id: str, raw_bytes: bytes) -> str`
  - `TextChunk(chunk_id: str, doc_id: str, chunk_index: int, heading_path: str, content: str)`
  - `chunk_markdown(doc_id: str, text: str, max_chars: int = 1800, overlap_chars: int = 240) -> list[TextChunk]`
  - `resolve_metadata(doc_id: str, text: str) -> dict` returning `{"domain": str, "doc_type": str, "allowed_roles": list[str]}`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_parser_chunker_metadata.py
import pytest
from rag_copilot.ingestion.parser import DocumentParseError, parse_document
from rag_copilot.ingestion.chunker import chunk_markdown
from rag_copilot.ingestion.metadata import resolve_metadata


def test_parse_document_rejects_empty_and_corrupt_pdf():
    with pytest.raises(DocumentParseError):
        parse_document("runbooks/empty.md", b"   ")
    with pytest.raises(DocumentParseError):
        parse_document("incidents/bad.pdf", b"not-a-valid-pdf-stream")


def test_chunk_markdown_prepends_breadcrumb_and_respects_size():
    md = "# BQ Runbook\n\n## Immediate Fix\n\n" + ("Check IAM roles. " * 200)
    chunks = chunk_markdown("runbooks/bq.md", md, max_chars=500, overlap_chars=80)
    assert len(chunks) >= 2
    for idx, c in enumerate(chunks):
        assert c.chunk_index == idx
        assert c.content.startswith("[Source: runbooks/bq.md | Section: BQ Runbook > Immediate Fix]")


def test_resolve_metadata_assigns_rbac_roles():
    assert resolve_metadata("policies/policy_executive_compensation_table_access.md", "")["allowed_roles"] == ["admin"]
    assert resolve_metadata("policies/policy_pii_encryption_keys.md", "")["allowed_roles"] == ["data_engineer", "admin"]
    assert resolve_metadata("runbooks/runbook_bq_403_permission.md", "")["allowed_roles"] == ["analyst", "data_engineer", "admin"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_parser_chunker_metadata.py -v`  
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `parser.py`, `chunker.py`, and `metadata.py`**

- `parser.py`: Parse `.pdf` via `pymupdf4llm.to_markdown(fitz.open(stream=raw_bytes, filetype="pdf"))` raising `DocumentParseError` on empty/corrupt files; decode `.md`/`.txt`/`.yml`/`.sql` UTF-8 and annotate `.sql`/`.yml` blocks with Markdown headings (`## Model:` / `## CTE:`).
- `chunker.py`: Split on Markdown headings tracking active `h1 > h2 > h3` breadcrumb, recursively split oversized sections at `\n\n` -> `\n` -> `. ` with `overlap_chars` overlap, and prepend `[Source: {doc_id} | Section: {heading_path}]`. Generate deterministic UUIDv5 `chunk_id` from `f"{doc_id}::{idx}"`.
- `metadata.py`: Infer `domain` (`catalog`, `runbook`, `incident`, `policy`), `doc_type`, and `allowed_roles` from optional YAML frontmatter or deterministic path rules matching Spec Section 4.1.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_parser_chunker_metadata.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/rag_copilot/ingestion/ tests/unit/test_parser_chunker_metadata.py
git commit -m "feat: add layout-aware parser, breadcrumb chunker, and RBAC metadata resolver"
```

---

### Task 5: Dual Embeddings (Gemini + FastEmbed BM25) & Qdrant Hybrid Store

**Files:**
- Create: `src/rag_copilot/ingestion/embeddings.py`
- Create: `src/rag_copilot/db/qdrant_store.py`
- Test: `tests/unit/test_embeddings_and_qdrant.py`

**Interfaces:**
- Consumes: `Settings`, `TextChunk`, Qdrant client
- Produces:
  - `GeminiEmbedder` (`embed_documents(texts: list[str]) -> list[list[float]]`, `embed_query(text: str) -> list[float]`)
  - `BM25Embedder` (`embed_sparse(texts: list[str]) -> list[SparseVectorData]`)
  - `QdrantStore` (`ensure_collection()`, `upsert_chunks(chunks, dense_vecs, sparse_vecs, payloads)`, `delete_by_doc_id(doc_id: str)`, `search_hybrid(...)`, `search_dense_only(...)`)

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_embeddings_and_qdrant.py
from unittest.mock import MagicMock
from qdrant_client.models import Filter
from rag_copilot.ingestion.embeddings import GeminiEmbedder
from rag_copilot.db.qdrant_store import build_rbac_filter


def test_gemini_embedder_retries_on_429_rate_limit(monkeypatch):
    calls = {"n": 0}
    fake_client = MagicMock()

    def side_effect(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        resp = MagicMock()
        resp.embeddings = [MagicMock(values=[0.1] * 768)]
        return resp

    fake_client.models.embed_content.side_effect = side_effect
    monkeypatch.setattr("time.sleep", lambda _: None)
    embedder = GeminiEmbedder(api_key="k", client=fake_client, batch_size=20)
    vecs = embedder.embed_documents(["hello"])
    assert calls["n"] == 3
    assert len(vecs) == 1 and len(vecs[0]) == 768


def test_build_rbac_filter_enforces_allowed_roles_and_domain():
    flt = build_rbac_filter(user_role="analyst", domain="policy")
    assert isinstance(flt, Filter)
    keys = [c.key for c in flt.must]
    assert "allowed_roles" in keys
    assert "domain" in keys
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_embeddings_and_qdrant.py -v`  
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `embeddings.py` and `qdrant_store.py`**

- `embeddings.py`: `GeminiEmbedder` batches requests (`batch_size=20`) using `google.genai.Client`, requests `output_dimensionality=768`, and retries HTTP 429 / transient rate errors with exponential backoff (`2**attempt`). `BM25Embedder` wraps `fastembed.SparseTextEmbedding(model_name="Qdrant/bm25")`.
- `qdrant_store.py`: `ensure_collection()` creates `enterprise_rag` (`"dense"` 768 Cosine + `"bm25"` `Modifier.IDF`) and keyword payload indexes on `doc_id`, `domain`, `allowed_roles`. `build_rbac_filter(user_role, domain)` builds Qdrant `Filter(must=[FieldCondition(key="allowed_roles", match=MatchAny(any=[user_role])), ...])`. `search_hybrid` issues `query_points` with `prefetch` (25 Dense + 25 BM25) and `FusionQuery(fusion=Fusion.RRF)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_embeddings_and_qdrant.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/rag_copilot/ingestion/embeddings.py src/rag_copilot/db/qdrant_store.py tests/unit/test_embeddings_and_qdrant.py
git commit -m "feat: add Gemini/BM25 embedders with 429 backoff and Qdrant hybrid store"
```

---

### Task 6: Prefect Incremental CDC & Tombstone Ingestion Flow

**Files:**
- Create: `src/rag_copilot/pipelines/__init__.py`
- Create: `src/rag_copilot/pipelines/ingest_flow.py`
- Test: `tests/unit/test_cdc_flow.py`

**Interfaces:**
- Consumes: `ObjectStorePort`, `PostgresRepo`, `QdrantStore`, `parse_document`, `chunk_markdown`, `resolve_metadata`, `GeminiEmbedder`, `BM25Embedder`
- Produces:
  - `CDCDiff(to_upsert: list[str], to_delete: list[str], unchanged: list[str])`
  - `compute_cdc_diff(object_hashes: dict[str, str], synced_state: dict[str, DocSyncRecord]) -> CDCDiff`
  - `run_incremental_ingest(...) -> dict[str, int]` (Prefect `@flow`)

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_cdc_flow.py
from rag_copilot.db.postgres import DocSyncRecord
from rag_copilot.pipelines.ingest_flow import compute_cdc_diff, run_incremental_ingest
from rag_copilot.storage.base import InMemoryObjectStore


def test_compute_cdc_diff_detects_new_modified_unchanged_and_deleted():
    current = {"a.md": "h1", "b.md": "h2_new", "c.md": "h3"}
    stored = {
        "a.md": DocSyncRecord("a.md", "runbook", "md", "h1", "synced", 2, ["analyst"]),
        "b.md": DocSyncRecord("b.md", "policy", "md", "h2_old", "synced", 3, ["admin"]),
        "old.md": DocSyncRecord("old.md", "incident", "md", "h9", "synced", 1, ["analyst"]),
    }
    diff = compute_cdc_diff(current, stored)
    assert diff.unchanged == ["a.md"]
    assert set(diff.to_upsert) == {"b.md", "c.md"}
    assert diff.to_delete == ["old.md"]


def test_incremental_ingest_skips_unchanged_and_isolates_corrupt_doc(fake_deps):
    store = InMemoryObjectStore()
    store.put_object_bytes("runbooks/good.md", b"# Fix\nCheck logs.", "text/markdown")
    store.put_object_bytes("incidents/bad.pdf", b"corrupt", "application/pdf")
    summary = run_incremental_ingest(store=store, **fake_deps)
    assert summary["upserted"] == 1
    assert summary["failed"] == 1
    # Re-run: good.md must be skipped (0 new embeddings), bad.pdf retried
    summary2 = run_incremental_ingest(store=store, **fake_deps)
    assert summary2["unchanged"] == 1
    assert fake_deps["embedder"].embed_calls == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_cdc_flow.py -v`  
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `compute_cdc_diff` and Prefect `run_incremental_ingest` flow**

In `src/rag_copilot/pipelines/ingest_flow.py`, implement `compute_cdc_diff` (retrying any previous `'failed'` docs if still present in MinIO) and Prefect `@flow def run_incremental_ingest(...)`:
1. Compute SHA-256 of each object in `store`.
2. Delete `to_delete` docs from Qdrant (`delete_by_doc_id`) and mark `'deleted'` in Postgres.
3. For each `to_upsert` doc, delete old Qdrant points first, parse -> chunk -> resolve RBAC metadata -> embed dense + BM25 -> upsert Qdrant -> mark `'synced'` in Postgres; catch `DocumentParseError` / transient failures per doc, mark `'failed'` in Postgres without blocking other docs, and return `{"upserted": ..., "deleted": ..., "unchanged": ..., "failed": ...}`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_cdc_flow.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/rag_copilot/pipelines/ tests/unit/test_cdc_flow.py
git commit -m "feat: implement Prefect incremental CDC ingestion and tombstone delete flow"
```

---

### Task 7: Query Sanitizer, RBAC Hybrid Retriever & Local Cross-Encoder Reranker

**Files:**
- Create: `src/rag_copilot/retrieval/__init__.py`
- Create: `src/rag_copilot/retrieval/sanitizer.py`
- Create: `src/rag_copilot/retrieval/retriever.py`
- Create: `src/rag_copilot/retrieval/reranker.py`
- Test: `tests/unit/test_retrieval_pipeline.py`

**Interfaces:**
- Consumes: `QdrantStore`, `GeminiEmbedder`, `BM25Embedder`
- Produces:
  - `sanitize_query(question: str, max_chars: int = 1000) -> str`
  - `RetrievedChunk(chunk_id: str, doc_id: str, content: str, score: float, domain: str, allowed_roles: list[str])`
  - `Retriever` (`retrieve(question: str, user_role: str, search_mode: Literal["hybrid_rerank", "vector_only"], domain: str | None = None) -> tuple[list[RetrievedChunk], int, int]`)
  - `CrossEncoderReranker` (`rerank(query: str, chunks: list[RetrievedChunk], top_k: int = 5, threshold: float = -4.0) -> list[RetrievedChunk]`)

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_retrieval_pipeline.py
import pytest
from rag_copilot.retrieval.sanitizer import sanitize_query
from rag_copilot.retrieval.reranker import CrossEncoderReranker
from rag_copilot.retrieval.retriever import RetrievedChunk


def test_sanitize_query_rejects_empty_truncates_and_redacts_pii():
    with pytest.raises(ValueError):
        sanitize_query("   ")
    cleaned = sanitize_query("Check user alice@novacart.io with key AIzaSyD1234567890123456789012345")
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_KEY]" in cleaned
    long_q = sanitize_query("a" * 1500, max_chars=1000)
    assert len(long_q) == 1000


def test_reranker_filters_below_threshold_and_sorts_descending(monkeypatch):
    reranker = CrossEncoderReranker(model=None)
    monkeypatch.setattr(reranker, "_score_pairs", lambda q, docs: [-5.5, 1.8, 0.4])
    chunks = [
        RetrievedChunk("1", "low.md", "irrelevant", 0.1, "runbook", ["analyst"]),
        RetrievedChunk("2", "best.md", "exact match", 0.2, "runbook", ["analyst"]),
        RetrievedChunk("3", "mid.md", "partial", 0.3, "runbook", ["analyst"]),
    ]
    top = reranker.rerank("ERR_BQ_403", chunks, top_k=5, threshold=-4.0)
    assert [c.doc_id for c in top] == ["best.md", "mid.md"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_retrieval_pipeline.py -v`  
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `sanitizer.py`, `reranker.py`, and `retriever.py`**

- `sanitizer.py`: Strip control chars, raise `ValueError` if empty after strip, truncate to `max_chars`, redact emails and common API-key/token patterns (`AIza...`, `sk-...`).
- `reranker.py`: Wrap `fastembed.rerank.cross_encoder.TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")`, sort descending, drop chunks with score `< threshold`, return `top_k`.
- `retriever.py`: Dispatch `"vector_only"` (Top 5 dense via `QdrantStore.search_dense_only`) vs `"hybrid_rerank"` (Top 25 RRF via `QdrantStore.search_hybrid` -> `CrossEncoderReranker.rerank`), returning `(chunks, retrieval_ms, rerank_ms)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_retrieval_pipeline.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/rag_copilot/retrieval/ tests/unit/test_retrieval_pipeline.py
git commit -m "feat: add query sanitizer, RBAC hybrid retriever, and local cross-encoder reranker"
```

---

### Task 8: Grounded Gemini Generator (with 429 Fallback) & FastAPI Service

**Files:**
- Create: `src/rag_copilot/retrieval/generator.py`
- Create: `src/rag_copilot/api/__init__.py`
- Create: `src/rag_copilot/api/main.py`
- Test: `tests/unit/test_generator_and_api.py`

**Interfaces:**
- Consumes: `Settings`, `Retriever`, `PostgresRepo`, `run_incremental_ingest`, `apply_cdc_demo_changes`
- Produces:
  - `GenerationResult(answer: str, citations: list[str], fallback_used: bool, llm_ms: int)`
  - `GroundedGenerator` (`rewrite_if_needed(question, history) -> str`, `generate(question, chunks) -> GenerationResult`)
  - FastAPI `app` in `src/rag_copilot/api/main.py` with all 7 routes from Spec Section 6.4

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_generator_and_api.py
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from rag_copilot.retrieval.generator import GroundedGenerator
from rag_copilot.retrieval.retriever import RetrievedChunk


def test_generator_returns_refusal_when_no_chunks_retrieved():
    gen = GroundedGenerator(api_key="k", client=MagicMock())
    res = gen.generate("What is executive salary?", [])
    assert res.fallback_used is False
    assert "could not find" in res.answer.lower()
    assert res.citations == []


def test_generator_falls_back_to_top_chunks_on_429(monkeypatch):
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    monkeypatch.setattr("time.sleep", lambda _: None)
    gen = GroundedGenerator(api_key="k", client=fake_client)
    chunks = [RetrievedChunk("1", "runbooks/bq.md", "Grant roles/bigquery.jobUser.", 0.9, "runbook", ["analyst"])]
    res = gen.generate("How to fix 403?", chunks)
    assert res.fallback_used is True
    assert "runbooks/bq.md" in res.answer
    assert res.citations == ["runbooks/bq.md"]


def test_api_query_rejects_empty_question_and_logs_valid_query(test_api_client: TestClient):
    bad = test_api_client.post("/api/v1/query", json={"question": "  ", "user_role": "analyst"})
    assert bad.status_code == 422
    ok = test_api_client.post("/api/v1/query", json={"question": "Fix ERR_BQ_403?", "user_role": "analyst"})
    assert ok.status_code == 200
    body = ok.json()
    assert "trace_id" in body and "answer" in body and "latency" in body
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_generator_and_api.py -v`  
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `generator.py` and `api/main.py`**

- `generator.py`: Return immediate grounded refusal when `chunks == []` (zero LLM cost). Otherwise prompt `gemini-2.5-flash` with strict `[doc_id]` citation instructions; on 429 retry 3 times then return `fallback_used=True` with formatted top chunks and citations.
- `api/main.py`: FastAPI app with lifespan initializing `PostgresRepo.ensure_schema()` & `QdrantStore.ensure_collection()`, plus routes `/health`, `/api/v1/query`, `/api/v1/feedback`, `/api/v1/sync/state`, `/api/v1/sync/trigger`, `/api/v1/sync/simulate-cdc`, `/api/v1/eval/latest`, `/api/v1/eval/run`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_generator_and_api.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/rag_copilot/retrieval/generator.py src/rag_copilot/api/ tests/unit/test_generator_and_api.py
git commit -m "feat: add grounded Gemini generator with 429 fallback and FastAPI endpoints"
```

---

### Task 9: 30-Question Golden Dataset & Automated Evaluation Harness

**Files:**
- Create: `eval/__init__.py`
- Create: `eval/golden_dataset.json`
- Create: `eval/run_eval.py`
- Test: `tests/unit/test_eval_metrics.py`

**Interfaces:**
- Consumes: `Retriever`, `GroundedGenerator`, `PostgresRepo`
- Produces:
  - `compute_retrieval_metrics(expected_docs: list[str], retrieved_docs: list[str], restricted_docs: list[str]) -> tuple[float, float, float]` (`recall_at_5`, `mrr_at_5`, `rbac_isolated`)
  - `run_evaluation(search_mode: Literal["hybrid_rerank", "vector_only"], ...) -> dict`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_eval_metrics.py
import json
from pathlib import Path
from eval.run_eval import compute_retrieval_metrics


def test_golden_dataset_has_30_cases_across_5_categories():
    data = json.loads(Path("eval/golden_dataset.json").read_text(encoding="utf-8"))
    assert len(data) == 30
    categories = {row["category"] for row in data}
    assert categories == {"error_code", "dbt_catalog", "pdf_table", "rbac_isolation", "unanswerable"}


def test_compute_retrieval_metrics_scores_recall_mrr_and_rbac():
    recall, mrr, rbac_ok = compute_retrieval_metrics(
        expected_docs=["runbooks/bq.md"],
        retrieved_docs=["other.md", "runbooks/bq.md", "third.md"],
        restricted_docs=["policies/exec.md"],
    )
    assert recall == 1.0
    assert mrr == 0.5
    assert rbac_ok == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_eval_metrics.py -v`  
Expected: FAIL with `FileNotFoundError` / `ModuleNotFoundError`

- [ ] **Step 3: Author `eval/golden_dataset.json` (30 cases) and `eval/run_eval.py`**

Create `eval/golden_dataset.json` with 30 cases aligned strictly to Task 2's synthetic corpus (7 `error_code`, 8 `dbt_catalog`, 5 `pdf_table`, 5 `rbac_isolation`, 5 `unanswerable`).  
Implement `eval/run_eval.py` computing deterministic `Recall@5`, `MRR@5`, `RBAC Isolation Rate` + Gemini Flash LLM-as-a-Judge `Faithfulness` & `Answer Relevance` (with rate-limit pacing), persisting both `vector_only` and `hybrid_rerank` runs to `eval_runs` and `eval/latest_report.json`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_eval_metrics.py -v`  
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/ tests/unit/test_eval_metrics.py
git commit -m "feat: add 30-case golden dataset and automated RAG evaluation runner"
```

---

### Task 10: 3-Tab Streamlit UI, Integration Smoke Test & Portfolio README

**Files:**
- Create: `ui/__init__.py`
- Create: `ui/app.py`
- Create: `tests/integration/test_end_to_end_pipeline.py`
- Create: `README.md`

**Interfaces:**
- Consumes: FastAPI HTTP endpoints (`http://api:8000` inside Docker or `http://localhost:8000`)
- Produces: Interactive 3-tab Streamlit UI, Docker integration test suite, portfolio-ready `README.md`

- [ ] **Step 1: Write the failing integration test**

```python
# tests/integration/test_end_to_end_pipeline.py
import os
import httpx
import pytest

API_URL = os.getenv("TEST_API_URL", "http://localhost:8000")


@pytest.mark.integration
def test_end_to_end_cdc_rbac_and_query_flow():
    with httpx.Client(base_url=API_URL, timeout=60.0) as client:
        assert client.get("/health").status_code == 200
        sync_res = client.post("/api/v1/sync/trigger")
        assert sync_res.status_code == 200
        assert sync_res.json()["upserted"] + sync_res.json()["unchanged"] >= 24

        # RBAC check: analyst cannot access executive compensation policy
        denied = client.post("/api/v1/query", json={
            "question": "What is the executive compensation bonus structure?",
            "user_role": "analyst",
            "search_mode": "hybrid_rerank",
        }).json()
        assert all("executive_compensation" not in d for d in denied["citations"])

        # CDC simulation: v2 update + tombstone delete
        cdc = client.post("/api/v1/sync/simulate-cdc").json()
        assert cdc["upserted"] >= 2
        assert cdc["deleted"] >= 1
```

- [ ] **Step 2: Run integration test marker check (or verify skip/fail before UI/wiring)**

Run: `pytest tests/integration/test_end_to_end_pipeline.py --collect-only`  
Expected: Collects `test_end_to_end_cdc_rbac_and_query_flow`.

- [ ] **Step 3: Implement `ui/app.py` (3 tabs) and `README.md`**

- `ui/app.py`:
  1. **Tab 1 — Copilot Chat:** Role selector (`analyst`, `data_engineer`, `admin`), domain filter, `hybrid_rerank` vs `vector_only` toggle, cited answer display, expandable chunks & latency breakdown (`retrieval_ms`, `rerank_ms`, `llm_ms`), 👍/👎 feedback buttons.
  2. **Tab 2 — Data Pipeline & CDC Inspector:** Table of `doc_sync_state` (`synced` / `deleted` / `failed`, hashes, chunk counts), **"Trigger Incremental Sync"** button, and **"Simulate v2 Update & Delete"** button.
  3. **Tab 3 — Evaluation & Telemetry Dashboard:** Bar chart comparing `vector_only` vs `hybrid_rerank` across `Recall@5`, `MRR@5`, `RBAC Isolation`, `Faithfulness`, `Answer Relevance`, plus recent `query_logs`.
- `README.md`: Architecture diagram, GCP/Azure cloud-mapping table, 3-step `docker compose up --build` quickstart, CDC & RBAC walkthrough, and evaluation results table.

- [ ] **Step 4: Run full unit test suite (and Docker integration test if `GEMINI_API_KEY` is configured)**

Run: `pytest tests/unit -v`  
Expected: All unit tests PASS.  
Run (with Docker stack up): `pytest tests/integration -m integration -v`  
Expected: Integration test PASSES end-to-end.

- [ ] **Step 5: Commit**

```bash
git add ui/ tests/integration/ README.md
git commit -m "feat: add 3-tab Streamlit UI, e2e integration test, and portfolio README"
```

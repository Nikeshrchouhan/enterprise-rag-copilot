# Design Specification: Enterprise Data Catalog & Incident Copilot (Production RAG Portfolio Project)

**Date:** 2026-12-12  
**Status:** Draft for Spec Review  
**Target Role Alignment:** Data Engineer / Senior Data Engineer / AI Data Platform Engineer (GCP & Azure)

---

## 1. Purpose, Scope & Success Criteria

### 1.1 Purpose
Build an industry-grade, fully reproducible **Enterprise Data Catalog & Incident Copilot** using **100% free resources** (local Docker Compose stack + 1 free Google AI Studio Gemini API key). The system demonstrates production Data Engineering rigor for RAG: event-style incremental CDC ingestion, tombstone deletions, layout-aware parsing, hybrid search (Dense + Sparse BM25), cross-encoder reranking, RBAC metadata pre-filtering, automated RAG evaluation, and cloud-portable storage abstractions (GCP GCS / Azure ADLS Gen2).

### 1.2 Success Criteria
1. **One-Command Reproducibility:** Anyone cloning the repo can run the entire platform via `docker compose up --build` with only a `GEMINI_API_KEY` in `.env`.
2. **Demonstrated Data Engineering Rigor:**
   * Incremental CDC detects `new`, `modified`, and `deleted` (tombstoned) documents via SHA-256 content hashing.
   * No full-corpus re-embedding when unchanged documents are re-scanned.
3. **Measurable Retrieval Lift:** Automated evaluation on a 30-question Golden Dataset proves `hybrid_rerank` outperforms `vector_only` on `Recall@5`, `MRR@5`, and `Faithfulness`.
4. **Zero-Leak RBAC Enforcement:** Queries executed as `analyst` never retrieve chunks restricted to `["data_engineer", "admin"]`.
5. **Cloud Portability:** Ingestion accesses object storage through an `ObjectStorePort` interface so swapping local `MinIOStore` for `GCSStore` or `ADLSStore` requires no pipeline rewrite.

---

## 2. Tech Stack & Docker Architecture

### 2.1 Services (`docker-compose.yml`)
| Service | Image / Build | Port | Purpose | GCP / Azure Equivalent |
| :--- | :--- | :--- | :--- | :--- |
| `minio` | `minio/minio:latest` | `9000` (API), `9001` (Console) | Raw document object storage (`enterprise-docs` bucket) | GCS / ADLS Gen2 |
| `minio-init` | `minio/mc:latest` | — | Creates `enterprise-docs` bucket & seeds initial synthetic corpus on startup | Terraform / Bucket Init |
| `qdrant` | `qdrant/qdrant:latest` | `6333` (HTTP), `6334` (gRPC) | Hybrid vector index (Dense + Sparse BM25 + ACL payload filters) | Vertex AI Vector Search / Azure AI Search |
| `postgres` | `postgres:16-alpine` | `5432` | CDC sync state (`doc_sync_state`), query telemetry (`query_logs`), eval results (`eval_runs`) | Cloud SQL / AlloyDB / Azure Postgres |
| `prefect-server` | `prefecthq/prefect:3-latest` | `4200` | Pipeline orchestration UI, task retries, scheduled/manual CDC & eval flows | Cloud Composer / Azure Data Factory |
| `api` | Python 3.11 + FastAPI | `8000` | Ingestion triggers, `/api/v1/query` RAG endpoint, `/api/v1/eval`, `/api/v1/feedback` | Cloud Run / Azure Container Apps |
| `ui` | Python 3.11 + Streamlit | `8501` | 3-tab Copilot Chat, CDC Inspector, and Evaluation Dashboard | Streamlit on Cloud Run / App Service |

### 2.2 AI & Retrieval Libraries (Zero Paid APIs Beyond Gemini Free Tier)
* **Dense Embeddings:** Google AI Studio `gemini-embedding-001` (768 dimensions via `google-genai` SDK; batched + exponential backoff).
* **Sparse BM25 Vectors:** Local CPU `fastembed` (`Qdrant/bm25`).
* **Cross-Encoder Reranker:** Local CPU ONNX `fastembed` (`Xenova/ms-marco-MiniLM-L-6-v2`).
* **LLM Generation & Eval Judge:** Google AI Studio `gemini-2.5-flash`.
* **Document Parsing:** `pymupdf4llm` (layout-aware PDF-to-Markdown tables), `pyyaml` + custom SQL/Markdown structural splitter.

---

## 3. High-Level System Architecture

```text
+-------------------------------------------------------------------------+
|                  OFFLINE / INCREMENTAL INGESTION PIPELINE               |
|                                                                         |
|  [Synthetic Corpus Generator] ---> [MinIO: enterprise-docs]             |
|                                            |                            |
|                                    (ObjectStorePort)                    |
|                                            v                            |
|                              [Prefect CDC Ingestion Flow]               |
|                                1. List & SHA-256 Hash                   |
|                                2. Diff vs Postgres doc_sync_state       |
|                                3. Delete old/tombstoned Qdrant points   |
|                                4. Parse -> Structural Chunk + ACLs      |
|                                5. Gemini Dense + FastEmbed BM25         |
|                                6. Upsert Qdrant + Update Postgres       |
+-------------------------------------------------------------------------+
                                      |
                                      v
                        +---------------------------+
                        |  Qdrant (enterprise_rag)  |
                        |  Dense + BM25 + Payloads  |
                        +---------------------------+
                                      ^
                                      |
+-------------------------------------------------------------------------+
|                  ONLINE RETRIEVAL & GENERATION PIPELINE                 |
|                                                                         |
|  [Streamlit UI] ---> [FastAPI /api/v1/query]                            |
|                        1. Input validation & PII masking                |
|                        2. Optional conversational query rewrite         |
|                        3. Qdrant Hybrid Search (Dense + BM25 + RRF)     |
|                           with mandatory allowed_roles pre-filter       |
|                        4. Local Cross-Encoder Reranker (Top 25 -> Top 5)|
|                        5. Gemini Flash grounded prompt + [doc_id] cites |
|                        6. Persist telemetry to Postgres query_logs      |
+-------------------------------------------------------------------------+
```

---

## 4. Synthetic Enterprise Corpus ("NovaCart Retail")

A deterministic Python generator (`data_gen/generate_corpus.py`) creates **24 realistic enterprise files** (`.md`, `.yml`, `.sql`, `.pdf`) inside `sample_corpus/` and uploads them to MinIO, plus a **`v2_changes/`** scenario folder for live CDC demonstrations.

### 4.1 Initial Baseline Corpus (24 Files)
1. **dbt & Warehouse Catalog (`catalog/`, 8 files):**
   * `dbt_models.yml`: Definitions for `fct_orders_daily`, `dim_customers`, `fct_refunds_net_mrr`, `dim_products`, `agg_monthly_cohort_retention`, including owners, SLA tiers, partition keys, and column descriptions.
   * `fct_orders_daily.sql`, `fct_refunds_net_mrr.sql`, `dim_customers.sql`: Realistic BigQuery/Warehouse SQL transformations with comments explaining business rules (e.g., excluding `status = 'fraud_cancelled'`).
   * `warehouse_naming_standards.md`, `bigquery_partitioning_guide.md`, `azure_synapse_migration_notes.md`, `metric_definitions_glossary.md`.
2. **Pipeline Runbooks (`runbooks/`, 6 files):**
   * `runbook_bq_403_permission.md` (exact error token: `ERR_BQ_403_SA_TOKEN`)
   * `runbook_composer_oom_orders.md` (exact DAG/error tokens: `dag_orders_daily`, `EXIT_CODE_137_OOM`)
   * `runbook_adf_shir_timeout.md` (exact code: `ERR_ADF_SHIR_2204`)
   * `runbook_dataflow_watermark_lag.md` (`ERR_DF_WM_902`)
   * `runbook_qdrant_upsert_backoff.md`
   * `runbook_pii_dlp_quarantine.md`
3. **Incident Post-Mortems (`incidents/`, 5 files including 2 PDFs with multi-column tables):**
   * `INC-2026-041_black_friday_latency.pdf`: Contains a multi-column Markdown/PDF metrics table (Stage, P95 Latency Before/After, Root Cause).
   * `INC-2026-058_net_mrr_discrepancy.pdf`: Multi-column reconciliation table comparing legacy vs v2 refund calculation.
   * `INC-2026-063_schema_drift_checkout.md`
   * `INC-2026-071_adf_parquet_corrupt.md`
   * `INC-2026-079_bigquery_slot_contention.md`
4. **Governance & Security Policies (`policies/`, 5 files — testing RBAC):**
   * `policy_general_analytics_access.md` -> `allowed_roles: ["analyst", "data_engineer", "admin"]`
   * `policy_data_retention_2026.md` -> `allowed_roles: ["analyst", "data_engineer", "admin"]`
   * `policy_pii_encryption_keys.md` -> `allowed_roles: ["data_engineer", "admin"]`
   * `policy_incident_escalation_secrets.md` -> `allowed_roles: ["data_engineer", "admin"]`
   * `policy_executive_compensation_table_access.md` -> `allowed_roles: ["admin"]`

### 4.2 CDC Demo Simulation (`v2_changes/`)
* **Update (1 modified doc):** `policy_data_retention_2026.md` changes raw log retention from **90 days** to **180 days** (new `content_hash`).
* **Add (1 new doc):** `runbook_composer_scheduler_heartbeat.md` (`ERR_AIRFLOW_HB_501`).
* **Delete (1 removed doc):** `INC-2026-063_schema_drift_checkout.md` removed from MinIO -> triggers tombstone delete in Qdrant and `status = 'deleted'` in Postgres.

---

## 5. Data Models & Schemas

### 5.1 PostgreSQL Schema
```sql
CREATE TABLE IF NOT EXISTS doc_sync_state (
    doc_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('synced', 'deleted', 'failed')),
    chunk_count INTEGER NOT NULL DEFAULT 0,
    allowed_roles TEXT[] NOT NULL,
    last_synced_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS query_logs (
    trace_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    question TEXT NOT NULL,
    rewritten_question TEXT,
    user_role TEXT NOT NULL,
    search_mode TEXT NOT NULL CHECK (search_mode IN ('hybrid_rerank', 'vector_only')),
    retrieved_doc_ids TEXT[] NOT NULL,
    top_score DOUBLE PRECISION,
    retrieval_ms INTEGER NOT NULL,
    rerank_ms INTEGER NOT NULL,
    llm_ms INTEGER NOT NULL,
    total_ms INTEGER NOT NULL,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    feedback SMALLINT CHECK (feedback IN (-1, 1))
);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_run_id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    search_mode TEXT NOT NULL CHECK (search_mode IN ('hybrid_rerank', 'vector_only')),
    total_questions INTEGER NOT NULL,
    recall_at_5 DOUBLE PRECISION NOT NULL,
    mrr_at_5 DOUBLE PRECISION NOT NULL,
    rbac_isolation_rate DOUBLE PRECISION NOT NULL,
    faithfulness DOUBLE PRECISION NOT NULL,
    answer_relevance DOUBLE PRECISION NOT NULL,
    avg_latency_ms INTEGER NOT NULL
);
```

### 5.2 Qdrant Collection (`enterprise_rag`)
* **Named Vectors:**
  * `"dense"`: `VectorParams(size=768, distance=Distance.COSINE)`
  * `"bm25"`: `SparseVectorParams(modifier=Modifier.IDF)`
* **Point ID:** Deterministic UUIDv5 derived from `f"{doc_id}::{chunk_index}"`.
* **Payload Schema:**
  ```json
  {
    "doc_id": "runbooks/runbook_bq_403_permission.md",
    "chunk_index": 0,
    "content": "[Source: runbooks/runbook_bq_403_permission.md | Section: Immediate Fix]\n...",
    "domain": "runbook",
    "doc_type": "md",
    "allowed_roles": ["analyst", "data_engineer", "admin"],
    "content_hash": "sha256:...",
    "updated_at": "2026-12-12T15:30:00Z"
  }
  ```
* **Payload Indexes:** Keyword index on `doc_id`, `domain`, `allowed_roles` for fast pre-filtering and fast `doc_id` deletion.

---

## 6. Component & Interface Design

### 6.1 `ObjectStorePort` (`src/rag_copilot/storage/base.py`)
```python
class ObjectStorePort(Protocol):
    def list_objects(self, prefix: str = "") -> list[ObjectMeta]: ...
    def get_object_bytes(self, key: str) -> bytes: ...
    def put_object_bytes(self, key: str, data: bytes, content_type: str) -> None: ...
    def delete_object(self, key: str) -> None: ...
```
* **Implementations:** `MinIOStore` (active), plus documented stub adapters (`GCSStore`, `ADLSStore`) illustrating zero-change pipeline portability.

### 6.2 Document Parsing & Chunking (`src/rag_copilot/ingestion/`)
* **Parser (`parser.py`):**
  * `.pdf` -> `pymupdf4llm.to_markdown()` preserving table rows/columns.
  * `.md` -> raw Markdown text with heading tree extraction.
  * `.yml` / `.sql` -> wrapped with structured section markers per model/CTE so schemas stay together.
* **Chunker (`chunker.py`):**
  * Splits on Markdown headings (`#`, `##`, `###`) first; sub-splits sections exceeding `450` approximate tokens (`~1,800` chars) with `60`-token (`~240` char) overlap on paragraph/sentence boundaries.
  * Prepends breadcrumb header: `[Source: {doc_id} | Section: {heading_path}]` to every chunk before embedding.
* **RBAC Role Assignment (`metadata.py`):**
  * Deterministic path/frontmatter rule: reads optional YAML frontmatter `allowed_roles` or maps folder defaults (`policies/policy_executive_*` -> `["admin"]`, `policies/policy_pii_*` & `policy_incident_*` -> `["data_engineer", "admin"]`, others -> `["analyst", "data_engineer", "admin"]`).

### 6.3 Incremental CDC Ingestion Flow (`src/rag_copilot/pipelines/ingest_flow.py`)
* Implemented as a **Prefect `@flow`** with `@task(retries=3, retry_delay_seconds=5)` steps:
  1. `scan_object_store()` -> computes `sha256` per object.
  2. `compute_cdc_diff(objects, postgres_state)` -> returns `to_upsert` (new or changed hash), `to_delete` (in Postgres `'synced'` state but absent from MinIO), `unchanged_count`.
  3. `delete_stale_docs(to_delete)` -> deletes Qdrant points by `doc_id` filter, sets Postgres `status = 'deleted'`, `chunk_count = 0`.
  4. `process_and_upsert_doc(doc)` -> deletes old points for `doc_id` (if modified), parses, chunks, generates Gemini dense embeddings (batches of 20 with exponential backoff on HTTP 429) + FastEmbed BM25 sparse vectors, upserts to Qdrant, updates Postgres `doc_sync_state` (`status = 'synced'`).
  5. **Failure isolation:** If any single doc fails after retries, record `status = 'failed'` (keeping old hash out of `'synced'`) so the next run automatically retries it without blocking healthy documents.

### 6.4 Retrieval, Reranking & Generation (`src/rag_copilot/retrieval/` & `api/`)
* **API Endpoints (`src/rag_copilot/api/main.py`):**
  * `GET /health` -> verifies Postgres, Qdrant, MinIO connectivity.
  * `POST /api/v1/query` -> runs RAG pipeline, logs to `query_logs`, returns answer, citations, retrieved chunks, latency breakdown.
  * `POST /api/v1/feedback` -> updates `feedback` (`1` or `-1`) in `query_logs`.
  * `GET /api/v1/sync/state` -> returns `doc_sync_state` rows.
  * `POST /api/v1/sync/trigger` -> runs Prefect incremental CDC flow.
  * `POST /api/v1/sync/simulate-cdc` -> applies `v2_changes/` to MinIO and runs CDC flow (for live demo).
  * `GET /api/v1/eval/latest` & `POST /api/v1/eval/run` -> runs/fetches evaluation benchmarks.
* **Query Pipeline Details:**
  1. **Sanitizer:** Strips control characters, checks max length (1,000 chars), masks regex-detected secrets/emails (`[REDACTED_EMAIL]`, `[REDACTED_KEY]`) before logging/sending to LLM.
  2. **Query Rewriter:** Only called if `chat_history` is non-empty; turns follow-up questions into standalone search queries via Gemini Flash.
  3. **Retrieval:**
     * `vector_only`: Dense-only Qdrant query (`limit=5`) with `allowed_roles` (+ optional `domain`) pre-filter, no reranker.
     * `hybrid_rerank`: Qdrant `prefetch` Dense (`limit=25`) + Sparse BM25 (`limit=25`) fused with `Fusion.RRF` -> top 25 candidates -> local Cross-Encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`) -> keep **Top 5** with score >= threshold (`-4.0` logit or calibrated cutoff, returning empty if no relevant chunks).
  4. **Grounded Generation:** Gemini 2.5 Flash with strict system instructions to cite `[doc_id]` and refuse if context is missing/insufficient.
  5. **Rate-Limit Fallback:** If Gemini API returns 429 after 3 short retries, set `fallback_used = True` and return a formatted fallback summary containing the Top 5 retrieved & reranked chunks with citations.

---

## 7. Automated Evaluation Suite (`eval/`)

### 7.1 Golden Dataset (`eval/golden_dataset.json`)
30 curated test cases across 5 categories:
1. **Exact Token / Error Code Lookup (7 cases):** e.g., *"How do I resolve ERR_BQ_403_SA_TOKEN?"* (designed to highlight BM25 + Hybrid superiority).
2. **dbt Catalog & SQL Logic (8 cases):** e.g., *"Which table is the source of truth for net MRR and how are fraud orders handled?"*
3. **PDF Table Extraction (5 cases):** e.g., *"What was the P95 latency before and after optimization in INC-2026-041?"*
4. **RBAC Isolation Checks (5 cases):** Queries as `analyst` asking about executive compensation or PII encryption keys -> expects `0` unauthorized chunks retrieved and a safe refusal.
5. **Negative / Unanswerable Cases (5 cases):** Questions outside the corpus -> expects refusal rather than hallucination.

### 7.2 Evaluation Runner (`eval/run_eval.py`)
Runs both `vector_only` and `hybrid_rerank` over the 30 questions (throttled safely under Gemini free-tier RPM limits) and persists aggregate metrics to Postgres `eval_runs` plus a JSON report artifact for Streamlit and README charts.

---

## 8. Repository Structure

```text
rag-data-catalog-copilot/
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── README.md
├── docs/
│   └── superpowers/specs/
├── data_gen/
│   ├── generate_corpus.py
│   └── apply_cdc_demo.py
├── src/rag_copilot/
│   ├── config.py
│   ├── storage/
│   │   ├── base.py              # ObjectStorePort
│   │   ├── minio_store.py       # MinIO implementation
│   │   └── cloud_stubs.py       # GCS / ADLS Gen2 adapter blueprints
│   ├── db/
│   │   ├── postgres.py          # CDC state, query_logs, eval_runs
│   │   └── qdrant_store.py      # Collection setup, hybrid search, delete by doc_id
│   ├── ingestion/
│   │   ├── parser.py            # PDF/MD/YML/SQL -> structured Markdown
│   │   ├── chunker.py           # Heading-aware + breadcrumb prepending
│   │   ├── metadata.py          # RBAC role + domain assignment
│   │   └── embeddings.py        # Gemini dense (batched/backoff) + FastEmbed BM25
│   ├── pipelines/
│   │   └── ingest_flow.py       # Prefect CDC flow (upsert + tombstone delete)
│   ├── retrieval/
│   │   ├── sanitizer.py         # PII masking + input validation
│   │   ├── retriever.py         # vector_only vs hybrid + RBAC filter
│   │   ├── reranker.py          # Local FastEmbed Cross-Encoder
│   │   └── generator.py         # Grounded Gemini Flash + fallback
│   └── api/
│       └── main.py              # FastAPI service
├── eval/
│   ├── golden_dataset.json
│   └── run_eval.py
├── ui/
│   └── app.py                   # Streamlit 3-tab Copilot + CDC + Eval UI
└── tests/
    ├── unit/
    │   ├── test_chunker.py
    │   ├── test_cdc_diff.py
    │   ├── test_rbac_filter.py
    │   └── test_sanitizer.py
    └── integration/
        └── test_end_to_end_pipeline.py
```

---

## 9. Testing & Verification Plan
1. **Unit Tests (`pytest tests/unit`):** Fast, zero-network tests verifying heading-aware chunk breadcrumbs, SHA-256 CDC diff (`new`/`modified`/`deleted`), Qdrant RBAC filter construction, PII redaction, and evaluation metric math (`Recall@5`, `MRR@5`).
2. **Integration Tests (`pytest tests/integration`):** Against running Docker services (`minio`, `qdrant`, `postgres`, `api`):
   * Upload synthetic corpus -> trigger CDC -> assert `doc_sync_state` has 24 `'synced'` rows.
   * Re-run CDC unchanged -> assert `0` documents re-embedded.
   * Apply `v2_changes/` -> trigger CDC -> assert 1 updated (`180 days`), 1 added, 1 tombstoned (`status = 'deleted'` and `0` points in Qdrant).
   * Query restricted policy as `analyst` vs `admin` -> assert `0` restricted chunks returned to `analyst`.
3. **Evaluation Benchmark:** Run `eval/run_eval.py` and verify `hybrid_rerank` metrics are recorded in `eval_runs` and rendered in the Streamlit Evaluation Dashboard.

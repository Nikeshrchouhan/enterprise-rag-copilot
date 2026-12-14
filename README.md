# Enterprise Data Catalog & Incident Copilot

A production-style, 100% reproducible Retrieval-Augmented Generation (RAG) data platform built with **zero paid infrastructure** (local Docker Compose stack + a single free Google AI Studio `GEMINI_API_KEY`).

Designed around the synthetic **NovaCart Retail** enterprise corpus (24 baseline documents across dbt catalog models, pipeline runbooks, multi-column PDF incident post-mortems, and RBAC governance policies), the platform demonstrates end-to-end data engineering rigor for RAG:

- **Incremental CDC & Tombstone Deletions** via Prefect 3 + SHA-256 content hashing + PostgreSQL `doc_sync_state`
- **Hybrid Search + Local Cross-Encoder Reranking** combining Gemini dense embeddings (`768d`), local `Qdrant/bm25` sparse vectors (RRF fusion), and ONNX `Xenova/ms-marco-MiniLM-L-6-v2` reranking
- **Zero-Leak RBAC Pre-Filtering** enforced inside Qdrant payload filters (`analyst`, `data_engineer`, `admin`)
- **Automated 30-Question Evaluation Harness** comparing `vector_only` vs `hybrid_rerank` across retrieval, RBAC isolation, and LLM-as-a-Judge faithfulness/relevance
- **Cloud-Portable Storage Port** (`ObjectStorePort`) with `MinIOStore` active locally and blueprint adapters (`GCSStore`, `ADLSStore`) for GCP/Azure

---

## System Architecture

```text
+-------------------------------------------------------------------------+
|                  OFFLINE / INCREMENTAL INGESTION PIPELINE               |
|                                                                         |
|  [data_gen/generate_corpus.py] ---> [MinIO: enterprise-docs]            |
|                                            |                            |
|                                    (ObjectStorePort)                    |
|                                            v                            |
|                              [Prefect CDC Ingestion Flow]               |
|                                1. List & SHA-256 Hash                   |
|                                2. Diff vs Postgres doc_sync_state       |
|                                3. Delete stale/tombstoned Qdrant points |
|                                4. Parse (pymupdf4llm/YAML/SQL) + ACLs   |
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
|  [Streamlit UI :8501] ---> [FastAPI :8000 /api/v1/query]                |
|                              1. Sanitize input & redact secrets/emails  |
|                              2. Conditional follow-up query rewrite     |
|                              3. Qdrant Hybrid (Dense+BM25+RRF) or Dense |
|                                 with mandatory allowed_roles pre-filter |
|                              4. Local Cross-Encoder Rerank (25 -> 5)    |
|                              5. Gemini 2.5 Flash + [doc_id] citations   |
|                                 (429 exponential backoff -> top-5 fallback)
|                              6. Persist telemetry to Postgres query_logs |
+-------------------------------------------------------------------------+
```

---

## Cloud Portability: GCP & Azure Service Mapping

| Local Component | Purpose | GCP Equivalent | Azure Equivalent |
| :--- | :--- | :--- | :--- |
| `MinIO` (`ObjectStorePort`) | Raw corpus object storage (`enterprise-docs`) | Cloud Storage (`GCSStore`) | ADLS Gen2 (`ADLSStore`) |
| `Qdrant` | Hybrid Dense + BM25 vector index & RBAC payload filters | Vertex AI Vector Search | Azure AI Search |
| `PostgreSQL 16` | CDC `doc_sync_state`, `query_logs`, `eval_runs` | Cloud SQL / AlloyDB | Azure Database for PostgreSQL |
| `Prefect 3` | Incremental CDC & tombstone orchestration (`ingest_flow.py`) | Cloud Composer (Airflow) | Azure Data Factory / Synapse Pipelines |
| `FastAPI` (`api`) | RAG query, feedback, sync, and eval HTTP API | Cloud Run | Azure Container Apps |
| `Streamlit` (`ui`) | 3-tab Copilot Chat, CDC Inspector, Eval Dashboard | Cloud Run | Azure App Service |
| `Gemini` + `FastEmbed` | `gemini-embedding-001`, `gemini-2.5-flash`, local BM25/ONNX | Vertex AI Embeddings & Gemini | Azure OpenAI / Azure AI Foundry |

Swapping `MinIOStore` for `GCSStore` or `ADLSStore` in `src/rag_copilot/storage/cloud_stubs.py` leaves the Prefect ingestion pipeline (`src/rag_copilot/pipelines/ingest_flow.py`) untouched.

---

## 3-Step Quickstart (`docker compose up --build`)

### 1. Configure Environment
```bash
cp .env.example .env
```
Edit `.env` and set your free Google AI Studio key:
```dotenv
GEMINI_API_KEY=your-actual-gemini-api-key
```

### 2. Start the Full Stack
```bash
docker compose up --build -d
```

Services started:
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Backend:** `http://localhost:8000` (`/docs` for OpenAPI)
- **Prefect Server:** `http://localhost:4200`
- **MinIO Console:** `http://localhost:9001` (API on `9000`, default credentials `minioadmin` / `minioadmin`)
- **Qdrant:** `http://localhost:6333`
- **PostgreSQL:** `localhost:5432` (`rag_copilot`)

### 3. Initial Sync (Auto-Seeded on Startup)
On first startup, the `corpus-init` service checks the `enterprise-docs` bucket in MinIO and, if empty, automatically generates and uploads the 24 baseline documents (excluding `v2_changes/`). Subsequent `docker compose up` restarts skip seeding when the bucket already contains objects so CDC demo state is preserved.

Open **Tab 2 — Data Pipeline & CDC Inspector** in `http://localhost:8501` and click **Trigger Incremental Sync** (or `curl -X POST http://localhost:8000/api/v1/sync/trigger`).

<details>
<summary>Optional: generate or re-seed the corpus manually from your host</summary>

```bash
python -m data_gen.generate_corpus --output-dir sample_corpus
python -c "from pathlib import Path; from rag_copilot.config import get_settings; from rag_copilot.storage.minio_store import MinIOStore; s = get_settings(); s.minio_endpoint='localhost:9000'; store = MinIOStore.from_settings(s); store.ensure_bucket(); root = Path('sample_corpus'); [store.put_object_bytes(p.relative_to(root).as_posix(), p.read_bytes(), 'application/pdf' if p.suffix == '.pdf' else 'text/plain') for p in root.rglob('*') if p.is_file() and 'v2_changes' not in p.parts]"
```

</details>

---

## Feature Walkthrough: CDC, RBAC & Hybrid Reranking

### 1. Incremental CDC & Tombstone Deletions
- Re-clicking **Trigger Incremental Sync** reports `upserted: 0, unchanged: 24` because `doc_sync_state` compares SHA-256/ETag hashes and skips unchanged files.
- Clicking **Simulate v2 Update & Delete** (`POST /api/v1/sync/simulate-cdc`) applies `sample_corpus/v2_changes/`:
  - **Update:** `policies/policy_data_retention_2026.md` updates raw log retention from `90 days` to `180 days` (deletes old Qdrant chunks first, re-embeds, and upserts).
  - **Add:** `runbooks/runbook_composer_scheduler_heartbeat.md` (`ERR_AIRFLOW_HB_501`) is ingested.
  - **Tombstone Delete:** `incidents/INC-2026-063_schema_drift_checkout.md` is deleted from MinIO, purged from Qdrant, and marked `status = 'deleted'` with `chunk_count = 0` in PostgreSQL.

### 2. RBAC Metadata Pre-Filtering
Select a role in the Streamlit sidebar before querying:
- `analyst`: Can query catalog, runbook, incident, and general policy docs (`policy_general_analytics_access.md`, `policy_data_retention_2026.md`).
- `data_engineer`: Unlocks PII key & incident escalation secret policies (`policy_pii_encryption_keys.md`, `policy_incident_escalation_secrets.md`).
- `admin`: Unlocks executive compensation policy (`policy_executive_compensation_table_access.md`).

Qdrant enforces `allowed_roles` as a mandatory pre-filter before scoring; if zero authorized chunks pass the reranker threshold (`-4.0`), `GroundedGenerator` refuses immediately with zero LLM calls.

### 3. Hybrid Search + Cross-Encoder Reranking
Toggle between `hybrid_rerank` and `vector_only` in the sidebar and inspect **Retrieved Chunks & Latency Breakdown** under each answer:
- `vector_only`: Top 5 dense vectors only (no BM25, no cross-encoder rerank).
- `hybrid_rerank`: Prefetches Top 25 dense + Top 25 BM25 sparse candidates, fuses with Reciprocal Rank Fusion (RRF), and reranks locally on CPU with `Xenova/ms-marco-MiniLM-L-6-v2` down to the Top 5 chunks.

---

## Evaluation Benchmark (`eval/`)

`eval/golden_dataset.json` contains **30 curated questions** across 5 categories:
- **7 `error_code` cases** (exact tokens like `ERR_BQ_403_SA_TOKEN`, `EXIT_CODE_137_OOM`, `ERR_ADF_SHIR_2204`, `ERR_DF_WM_902`)
- **8 `dbt_catalog` cases** (partition keys, SLA tiers, SQL business logic in `fct_refunds_net_mrr.sql`, `fct_orders_daily.sql`, `dim_customers.sql`)
- **5 `pdf_table` cases** (multi-column latency and reconciliation tables in `INC-2026-041` and `INC-2026-058`)
- **5 `rbac_isolation` cases** (`analyst` blocked from restricted `data_engineer`/`admin` policies)
- **5 `unanswerable` cases** (verifying grounded refusal when evidence is absent)

Run the side-by-side benchmark (`vector_only` vs `hybrid_rerank`) from the CLI or via **Tab 3 — Evaluation & Telemetry Dashboard** (**Run Evaluation Benchmark**):
```bash
python -m eval.run_eval --delay-seconds 4.0
```
Outputs are persisted to PostgreSQL (`eval_runs`) and `eval/latest_report.json`, tracking:
- `recall_at_5`
- `mrr_at_5`
- `rbac_isolation_rate`
- `faithfulness`
- `answer_relevance`
- `avg_latency_ms`

---

## Local Development & Testing

### Offline Unit Tests (No Docker or API Key Required)
```bash
pytest tests/unit -v
```
*(On Windows with a virtual environment: `.\.venv\Scripts\python.exe -m pytest tests/unit -v`.)*

### End-to-End Integration Smoke Test (Live Docker Stack)
With `docker compose up --build -d` running and the baseline corpus seeded in MinIO:
```bash
pytest tests/integration -m integration -v
```

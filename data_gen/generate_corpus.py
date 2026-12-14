"""Deterministic generator for the NovaCart Retail synthetic enterprise corpus."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from fpdf import FPDF

if TYPE_CHECKING:
    from rag_copilot.storage.base import ObjectStorePort

_FIXED_PDF_TIMESTAMP = datetime(2026, 12, 12, 0, 0, 0, tzinfo=timezone.utc)


def _write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


def _build_pdf(
    path: Path,
    title: str,
    metadata_lines: list[str],
    sections: list[tuple[str, str]],
    table_title: str,
    table_rows: list[list[str]],
    col_widths: tuple[int, ...],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_creation_date(_FIXED_PDF_TIMESTAMP)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", style="B", size=15)
    pdf.multi_cell(pdf.epw, 8, title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", size=10)
    for line in metadata_lines:
        pdf.multi_cell(pdf.epw, 5, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    for heading, body in sections:
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.multi_cell(pdf.epw, 7, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(pdf.epw, 5, body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    pdf.set_font("Helvetica", style="B", size=12)
    pdf.multi_cell(pdf.epw, 7, table_title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    pdf.set_font("Helvetica", size=9)
    with pdf.table(
        col_widths=col_widths,
        text_align="LEFT",
        line_height=5,
        padding=2,
    ) as table:
        for row_idx, row_values in enumerate(table_rows):
            row = table.row()
            for cell_text in row_values:
                if row_idx == 0:
                    pdf.set_font("Helvetica", style="B", size=9)
                else:
                    pdf.set_font("Helvetica", size=9)
                row.cell(cell_text)

    pdf.output(str(path))
    return path


def _catalog_documents() -> dict[str, str]:
    dbt_models_yml = """
version: 2

models:
  - name: fct_orders_daily
    description: "Daily grain order fact table combining checkout transactions, shipping fees, and net order totals."
    meta:
      owner: "data-eng-orders@novacart.io"
      sla_tier: "tier_1"
      partition_key: "order_date"
      cluster_keys: ["store_region", "order_status"]
    columns:
      - name: order_id
        description: "Primary surrogate key for each customer order."
      - name: order_date
        description: "UTC calendar date when checkout completed; BigQuery daily partition column."
      - name: customer_id
        description: "Foreign key referencing dim_customers.customer_id."
      - name: gross_amount_usd
        description: "Total order value in USD prior to promotional discounts and refunds."
      - name: net_revenue_usd
        description: "Recognized order revenue in USD after discounts and confirmed cancellations."

  - name: dim_customers
    description: "Conformed customer dimension with acquisition channel, loyalty tier, and tokenized contact attributes."
    meta:
      owner: "data-eng-crm@novacart.io"
      sla_tier: "tier_1"
      partition_key: "signup_date"
      cluster_keys: ["loyalty_tier", "country_code"]
    columns:
      - name: customer_id
        description: "Immutable internal customer identifier."
      - name: signup_date
        description: "UTC date when the customer account was created."
      - name: loyalty_tier
        description: "Current NovaCart loyalty status (bronze, silver, gold, platinum)."
      - name: email_token
        description: "HMAC-SHA256 deterministic token replacing raw customer email per PII policy."

  - name: fct_refunds_net_mrr
    description: "Authoritative source of truth for Net MRR and refund adjustments across subscription and retail plans."
    meta:
      owner: "finops-data@novacart.io"
      sla_tier: "tier_1"
      partition_key: "refund_date"
      cluster_keys: ["currency_code", "refund_reason"]
    columns:
      - name: refund_id
        description: "Unique refund event identifier from the payments ledger."
      - name: refund_date
        description: "UTC settlement date of the refund; BigQuery partition column."
      - name: order_id
        description: "Associated order identifier in fct_orders_daily."
      - name: refund_amount_usd
        description: "Refunded amount in USD excluding fraud-cancelled ledger reversals."
      - name: net_mrr_impact_usd
        description: "Signed Net MRR impact used by FinOps executive reporting."

  - name: dim_products
    description: "Product catalog dimension covering SKU hierarchy, category, supplier, and unit margin metadata."
    meta:
      owner: "merchandising-data@novacart.io"
      sla_tier: "tier_2"
      partition_key: null
      cluster_keys: ["department", "brand_name"]
    columns:
      - name: product_id
        description: "Unique SKU identifier in the NovaCart PIM system."
      - name: department
        description: "Top-level merchandising category."
      - name: unit_cost_usd
        description: "Latest landed unit cost in USD for gross margin reporting."

  - name: agg_monthly_cohort_retention
    description: "Monthly customer cohort retention matrix tracking active repeat purchasers from signup month."
    meta:
      owner: "growth-analytics@novacart.io"
      sla_tier: "tier_2"
      partition_key: "cohort_month"
      cluster_keys: ["acquisition_channel"]
    columns:
      - name: cohort_month
        description: "First day of the customer's signup month."
      - name: months_since_signup
        description: "Integer offset (0..24) from cohort_month."
      - name: retention_rate
        description: "Fraction of cohort customers placing at least one valid order in the period."
"""

    fct_orders_daily_sql = """
-- Model: fct_orders_daily
-- Owner: data-eng-orders@novacart.io | SLA: Tier 1
{{
  config(
    materialized='incremental',
    unique_key='order_id',
    partition_by={'field': 'order_date', 'data_type': 'date', 'granularity': 'day'},
    cluster_by=['store_region', 'order_status'],
    require_partition_filter=true
  )
}}

WITH raw_orders AS (
    SELECT
        order_id,
        DATE(created_at, 'UTC') AS order_date,
        customer_id,
        store_region,
        order_status,
        CAST(gross_amount_cents AS NUMERIC) / 100.0 AS gross_amount_usd,
        CAST(discount_amount_cents AS NUMERIC) / 100.0 AS discount_amount_usd,
        updated_at
    FROM {{ source('raw_checkout', 'orders') }}
    WHERE is_test_account = FALSE
    {% if is_incremental() %}
      AND DATE(created_at, 'UTC') >= DATE_SUB(CURRENT_DATE(), INTERVAL 3 DAY)
    {% endif %}
)

SELECT
    order_id,
    order_date,
    customer_id,
    store_region,
    order_status,
    gross_amount_usd,
    discount_amount_usd,
    GREATEST(gross_amount_usd - discount_amount_usd, 0) AS net_revenue_usd,
    updated_at
FROM raw_orders
"""

    fct_refunds_net_mrr_sql = """
-- Model: fct_refunds_net_mrr
-- Owner: finops-data@novacart.io | SLA: Tier 1
-- Business Rule: Explicitly excludes status = 'fraud_cancelled' and internal test accounts
-- so blocked fraudulent authorizations are never counted as customer churn or MRR refunds.
{{
  config(
    materialized='incremental',
    unique_key='refund_id',
    partition_by={'field': 'refund_date', 'data_type': 'date', 'granularity': 'day'},
    cluster_by=['currency_code', 'refund_reason'],
    require_partition_filter=true
  )
}}

WITH validated_refunds AS (
    SELECT
        r.refund_id,
        DATE(r.settled_at, 'UTC') AS refund_date,
        r.order_id,
        r.customer_id,
        r.currency_code,
        r.refund_reason,
        r.status,
        CAST(r.amount_cents AS NUMERIC) / 100.0 AS refund_amount_usd
    FROM {{ source('raw_payments', 'refund_events') }} AS r
    LEFT JOIN {{ ref('dim_customers') }} AS c
        ON r.customer_id = c.customer_id
    WHERE
        -- CRITICAL: Exclude status = 'fraud_cancelled' because pre-settlement fraud holds
        -- are voided at the gateway and never recognized in gross MRR.
        r.status != 'fraud_cancelled'
        AND COALESCE(c.is_test_account, FALSE) = FALSE
    {% if is_incremental() %}
      AND DATE(r.settled_at, 'UTC') >= DATE_SUB(CURRENT_DATE(), INTERVAL 7 DAY)
    {% endif %}
)

SELECT
    refund_id,
    refund_date,
    order_id,
    customer_id,
    currency_code,
    refund_reason,
    refund_amount_usd,
    -1 * refund_amount_usd AS net_mrr_impact_usd
FROM validated_refunds
"""

    dim_customers_sql = """
-- Model: dim_customers
-- Owner: data-eng-crm@novacart.io | SLA: Tier 1
{{
  config(
    materialized='table',
    partition_by={'field': 'signup_date', 'data_type': 'date', 'granularity': 'month'},
    cluster_by=['loyalty_tier', 'country_code']
  )
}}

WITH latest_profile AS (
    SELECT
        customer_id,
        DATE(created_at, 'UTC') AS signup_date,
        LOWER(loyalty_tier) AS loyalty_tier,
        UPPER(country_code) AS country_code,
        email_hmac_token AS email_token,
        is_test_account,
        ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY updated_at DESC) AS rn
    FROM {{ source('raw_crm', 'customer_profiles') }}
)

SELECT
    customer_id,
    signup_date,
    loyalty_tier,
    country_code,
    email_token,
    COALESCE(is_test_account, FALSE) AS is_test_account
FROM latest_profile
WHERE rn = 1
"""

    warehouse_naming = """
# NovaCart Warehouse Naming & Modeling Standards

## 1. BigQuery Dataset Topology
- `raw_*`: Immutable landing tables populated by Dataflow, ADF, and Fivetran connectors.
- `stg_*`: 1:1 cleaned views per source table (type casting, UTC normalization, renaming).
- `int_*`: Intermediate business joins not exposed to BI dashboards.
- `analytics_core`: Certified `dim_*` and `fct_*` tables with Tier 1 SLAs.
- `analytics_finops`: Finance-audited models including `fct_refunds_net_mrr`.

## 2. Table & Column Naming Conventions
- Fact tables begin with `fct_` and reflect their grain (e.g., `fct_orders_daily`).
- Dimension tables begin with `dim_` (e.g., `dim_customers`, `dim_products`).
- Aggregate tables begin with `agg_` (e.g., `agg_monthly_cohort_retention`).
- Surrogate and natural keys end with `_id`; UTC timestamps end with `_at`; calendar dates end with `_date`.
- Monetary amounts are standardized in USD and end with `_usd`.
- Booleans use `is_` or `has_` prefixes (e.g., `is_test_account`).
"""

    bq_partitioning = """
# BigQuery Partitioning & Clustering Guide

## 1. Mandatory Partitioning Rules
All Tier 1 fact tables exceeding 10 GB must define a `DATE` or `TIMESTAMP_TRUNC` partition key and set `require_partition_filter = true`.
- `fct_orders_daily`: partitioned by `order_date` (`DAY`), clustered by `store_region, order_status`.
- `fct_refunds_net_mrr`: partitioned by `refund_date` (`DAY`), clustered by `currency_code, refund_reason`.
- `agg_monthly_cohort_retention`: partitioned by `cohort_month` (`MONTH`), clustered by `acquisition_channel`.

## 2. Clustering Best Practices
- Limit clustering to at most 4 columns ordered from highest-selectivity filter to lowest.
- Never cluster on monotonically increasing UUID columns like `order_id`.
- For `dim_customers` (under 50M rows), monthly partitioning on `signup_date` paired with clustering on `loyalty_tier, country_code` reduces BI scan bytes by ~78%.
"""

    synapse_migration = """
# Azure Synapse to BigQuery Migration Notes

## 1. Legacy-to-Target Object Mapping
NovaCart completed the Q3 2026 migration from Azure Synapse Dedicated SQL Pools (`novacart_synapse_prod`) to Google BigQuery (`novacart-prod-dw`):
- `dbo.FactOrders` (HASH distributed on `OrderId`) -> `analytics_core.fct_orders_daily` (partitioned by `order_date`, clustered by `store_region, order_status`).
- `dbo.DimCustomer` (REPLICATE) -> `analytics_core.dim_customers`.
- `dbo.VwNetMrrRefunds` -> `analytics_finops.fct_refunds_net_mrr` (adds mandatory filter excluding `status = 'fraud_cancelled'`).

## 2. SQL Dialect & Ingestion Differences
- Synapse `DATETIME2(3)` columns were converted to BigQuery `TIMESTAMP` in UTC.
- Legacy Azure Data Factory (ADF) Self-Hosted Integration Runtime (`shir-novacart-erp-01`) pipelines still extract on-prem ERP inventory snapshots into ADLS Gen2 before cross-cloud GCS transfer.
- Any discrepancy between legacy Synapse revenue exports and BigQuery must check `INC-2026-058` for the `fraud_cancelled` adjustment rule.
"""

    metric_glossary = """
# NovaCart Enterprise Metric Definitions Glossary

## Gross Merchandise Value (GMV)
Sum of `gross_amount_usd` across all completed, non-test orders in `analytics_core.fct_orders_daily`.

## Net Monthly Recurring Revenue (Net MRR)
Authoritative source of truth: `analytics_finops.fct_refunds_net_mrr` joined with `analytics_core.fct_orders_daily`.
Net MRR subtracts settled customer refunds (`refund_amount_usd`) while **explicitly excluding** ledger rows where `status = 'fraud_cancelled'` or `is_test_account = TRUE`.

## Monthly Cohort Retention Rate
Defined in `analytics_core.agg_monthly_cohort_retention` as the percentage of customers in a `cohort_month` who place at least one non-cancelled order at `months_since_signup = N`.
"""

    return {
        "catalog/dbt_models.yml": dbt_models_yml,
        "catalog/fct_orders_daily.sql": fct_orders_daily_sql,
        "catalog/fct_refunds_net_mrr.sql": fct_refunds_net_mrr_sql,
        "catalog/dim_customers.sql": dim_customers_sql,
        "catalog/warehouse_naming_standards.md": warehouse_naming,
        "catalog/bigquery_partitioning_guide.md": bq_partitioning,
        "catalog/azure_synapse_migration_notes.md": synapse_migration,
        "catalog/metric_definitions_glossary.md": metric_glossary,
    }


def _runbook_documents() -> dict[str, str]:
    bq_403 = """
# Runbook: BigQuery 403 Permission Denied (`ERR_BQ_403_SA_TOKEN`)

## Symptoms
- Airflow/Cloud Composer or dbt tasks fail with `google.api_core.exceptions.Forbidden: 403`.
- Structured logs emit error code `ERR_BQ_403_SA_TOKEN` for service account `sa-dbt-prod@novacart-prod-dw.iam.gserviceaccount.com`.

## Root Cause
1. Short-lived OAuth impersonation token expired during long-running dbt incremental builds (>60 min), or
2. Dataset-level IAM binding (`roles/bigquery.dataEditor` or `roles/bigquery.jobUser`) was overwritten by a Terraform drift apply.

## Immediate Fix
1. Verify current bindings:
   `gcloud projects get-iam-policy novacart-prod-dw --flatten="bindings[].members" --filter="bindings.members:sa-dbt-prod"`
2. Grant missing roles if stripped:
   `gcloud projects add-iam-policy-binding novacart-prod-dw --member="serviceAccount:sa-dbt-prod@novacart-prod-dw.iam.gserviceaccount.com" --role="roles/bigquery.jobUser"`
3. Confirm dataset ACL on `analytics_core` and `analytics_finops` includes `WRITER` for `sa-dbt-prod`.
4. Clear and retry the failed Airflow task instance.
"""

    composer_oom = """
# Runbook: Cloud Composer Worker OOM (`EXIT_CODE_137_OOM`) in `dag_orders_daily`

## Symptoms
- Task `transform_orders_enrichment` inside DAG `dag_orders_daily` terminates abruptly with `EXIT_CODE_137_OOM` (SIGKILL from Linux cgroup OOM killer).
- Airflow UI marks the task as `failed` without a Python traceback.

## Root Cause
Loading an unpartitioned BigQuery result set into a worker-local pandas DataFrame exceeded the KubernetesPodOperator `4Gi` memory limit during peak retail volume.

## Immediate Fix
1. Confirm pod eviction reason: `kubectl describe pod <task-pod> -n composer-user-workloads`.
2. Push aggregation into BigQuery SQL (`fct_orders_daily.sql`) instead of pulling raw rows into Python worker memory.
3. For temporary mitigation on `dag_orders_daily`, bump `container_resources.limits.memory` from `4Gi` to `8Gi` and trigger a manual DAG clear.
"""

    adf_shir = """
# Runbook: Azure Data Factory SHIR Timeout (`ERR_ADF_SHIR_2204`)

## Symptoms
- ADF pipeline `pl_erp_inventory_ingest` fails during `Copy_ERP_Stock_To_ADLS` with error code `ERR_ADF_SHIR_2204`.
- Self-Hosted Integration Runtime node `shir-novacart-erp-01` reports heartbeat delay > 120 seconds.

## Root Cause
Concurrent SQL Server extraction threads saturated the SHIR VM CPU/memory, causing ODBC read socket timeouts and partial Parquet staging writes.

## Immediate Fix
1. Check SHIR node queue depth in Azure Portal -> Integration Runtimes -> `shir-novacart-erp-01`.
2. Reduce `parallelCopies` on the Copy activity from `16` to `4` and enable `queryTimeout: "02:00:00"`.
3. Restart the `DIAHostService` Windows service on `shir-novacart-erp-01` if memory remains above 90%, then rerun from the failed activity.
"""

    dataflow_wm = """
# Runbook: Dataflow Streaming Watermark Lag (`ERR_DF_WM_902`)

## Symptoms
- Streaming pipeline `df-clickstream-enrich` alerts with `ERR_DF_WM_902`: data watermark lag exceeds 15 minutes.
- Pub/Sub subscription `sub-checkout-events-df` shows rising `oldest_unacked_message_age`.

## Root Cause
A burst of malformed JSON payloads from a regional edge gateway caused repeated element retries in `ParseCheckoutEventDoFn`, pinning the global watermark and blocking downstream windowed BigQuery writes.

## Immediate Fix
1. Inspect Dataflow job step `ParseCheckoutEvent` error logs in Cloud Logging.
2. Verify dead-letter routing is enabled (`--dlq_topic=projects/novacart-prod-dw/topics/clickstream-dlq`) so poison pills do not block window progression.
3. Temporarily raise `--max_num_workers` from `12` to `24` via `gcloud dataflow jobs update-options` until backlog drains.
"""

    qdrant_backoff = """
# Runbook: Qdrant Upsert Rate-Limit & Timeout Backoff

## Symptoms
- Ingestion pipeline logs `UnexpectedResponse: 429` or gRPC `DEADLINE_EXCEEDED` while upserting embeddings into Qdrant collection `enterprise_rag`.

## Root Cause
Oversized batch payloads (>100 points with dense + sparse BM25 vectors) or concurrent backfill workers overwhelmed single-node Qdrant CPU during HNSW segment indexing.

## Immediate Fix
1. Reduce upsert batch size from `100` to `20` points per request.
2. Enable exponential backoff with jitter (`base=1.0s`, `max_retries=5`) around `client.upsert(...)`.
3. Because Qdrant point IDs are deterministic UUIDv5 hashes of `{doc_id}::{chunk_index}`, retrying failed batches is strictly idempotent.
"""

    pii_dlp = """
# Runbook: Cloud DLP PII Quarantine Protocol

## Symptoms
- Automated landing bucket scanner detects unmasked `EMAIL_ADDRESS`, `US_SOCIAL_SECURITY_NUMBER`, or `CREDIT_CARD_NUMBER` infoTypes in `gs://novacart-raw-landing/`.
- Affected objects are automatically moved to `gs://novacart-quarantine-pii/` and downstream ingestion halts for that partition.

## Immediate Fix
1. Do NOT copy quarantined files to local workstations.
2. Notify `#secops-data` and file a Jira ticket referencing the Cloud DLP job ID.
3. Request the upstream producer to re-export with deterministic HMAC-SHA256 tokenization enabled (per `policies/policy_pii_encryption_keys.md`).
4. Once clean files land, trigger incremental CDC sync and purge the quarantined object after 72-hour audit sign-off.
"""

    return {
        "runbooks/runbook_bq_403_permission.md": bq_403,
        "runbooks/runbook_composer_oom_orders.md": composer_oom,
        "runbooks/runbook_adf_shir_timeout.md": adf_shir,
        "runbooks/runbook_dataflow_watermark_lag.md": dataflow_wm,
        "runbooks/runbook_qdrant_upsert_backoff.md": qdrant_backoff,
        "runbooks/runbook_pii_dlp_quarantine.md": pii_dlp,
    }


def _incident_markdown_documents() -> dict[str, str]:
    inc_063 = """
# Incident Post-Mortem: INC-2026-063 — Checkout Schema Drift

- **Date:** 2026-08-19
- **Severity:** SEV-2
- **Affected Pipeline:** `df-clickstream-enrich` -> `raw_checkout.orders`

## Summary
Upstream checkout service v3.4 introduced a nested `promo_bundle_id` struct inside `cart_metadata`, causing strict Parquet schema validation in the staging loader to reject 14% of checkout events for 95 minutes.

## Resolution
1. Enabled `ignore_unknown_values` on raw staging JSON ingestion while routing unparsed fields to `checkout_dlq`.
2. Added backward-compatible nullable `promo_bundle_id STRING` column to `stg_checkout_orders`.
3. Backfilled all 41,200 quarantined events from GCS dead-letter storage.
"""

    inc_071 = """
# Incident Post-Mortem: INC-2026-071 — Corrupt Parquet Staging Files in ADF

- **Date:** 2026-09-28
- **Severity:** SEV-2
- **Affected Pipeline:** `pl_erp_inventory_ingest` (`ERR_ADF_SHIR_2204`)

## Summary
An unexpected spot VM eviction on `shir-novacart-erp-01` left zero-byte and truncated `.parquet` files in the ADLS Gen2 staging container. Downstream BigQuery Omni load jobs failed with Parquet magic-header validation errors.

## Resolution
1. Configured ADF Copy activity to write to `_staging/` and atomically rename only after `_SUCCESS` checksum validation.
2. Added pre-ingestion zero-byte and Parquet footer validation in the ingestion parser (`DocumentParseError` / schema guard).
"""

    inc_079 = """
# Incident Post-Mortem: INC-2026-079 — BigQuery Slot Contention During Morning SLA

- **Date:** 2026-11-04
- **Severity:** SEV-3
- **Affected Pipeline:** `dag_orders_daily`

## Summary
Unbounded ad-hoc analyst `SELECT *` queries against unpartitioned historical staging views consumed 92% of the shared 500-slot BigQuery reservation between 06:00 and 06:45 UTC, delaying `fct_orders_daily` SLA completion by 28 minutes.

## Resolution
1. Split BigQuery slot reservations into isolated `elt-prod` (350 baseline slots) and `bi-adhoc` (150 baseline slots) pools.
2. Enforced `require_partition_filter = true` across all Tier 1 tables in `analytics_core`.
"""

    return {
        "incidents/INC-2026-063_schema_drift_checkout.md": inc_063,
        "incidents/INC-2026-071_adf_parquet_corrupt.md": inc_071,
        "incidents/INC-2026-079_bigquery_slot_contention.md": inc_079,
    }


def _generate_incident_pdfs(output_dir: Path) -> list[Path]:
    pdf_041 = _build_pdf(
        path=output_dir / "incidents" / "INC-2026-041_black_friday_latency.pdf",
        title="INC-2026-041: Black Friday Analytics Pipeline Latency Spike",
        metadata_lines=[
            "Incident ID: INC-2026-041 | Severity: SEV-1 | Date: 2026-11-27",
            "Owner: Platform Data Engineering | Affected System: Checkout & Order Analytics",
        ],
        sections=[
            (
                "Executive Summary",
                "During peak Black Friday traffic (18x normal checkout throughput), end-to-end "
                "order analytics freshness degraded from 3 minutes to 46 minutes. Root causes "
                "included unindexed Kafka-to-PubSub batching, Dataflow watermark stalls, and "
                "full-table scans on fct_orders_daily.",
            ),
            (
                "Remediation & Outcome",
                "Engineering enabled partition pruning on order_date, scaled Dataflow workers to 24, "
                "and tuned Qdrant/BigQuery micro-batch sizes. P95 end-to-end latency dropped back "
                "within the 3-minute Tier-1 SLA.",
            ),
        ],
        table_title="Stage-by-Stage Latency Optimization Metrics",
        table_rows=[
            ["Stage", "P95 Before", "P95 After", "Root Cause"],
            [
                "Pub/Sub Ingestion",
                "420 ms",
                "65 ms",
                "Small batch flush disabled under peak burst",
            ],
            [
                "Dataflow Enrich",
                "18.4 min",
                "1.2 min",
                "Watermark lag from unrouted DLQ poison payloads",
            ],
            [
                "BigQuery Merge",
                "21.5 min",
                "1.4 min",
                "Missing partition filter scanned 4.2 TB per run",
            ],
            [
                "BI Cache Refresh",
                "5.8 min",
                "0.4 min",
                "Sequential dashboard queries without BI Engine",
            ],
        ],
        col_widths=(36, 26, 26, 92),
    )

    pdf_058 = _build_pdf(
        path=output_dir / "incidents" / "INC-2026-058_net_mrr_discrepancy.pdf",
        title="INC-2026-058: Net MRR Reconciliation Discrepancy (Legacy vs v2)",
        metadata_lines=[
            "Incident ID: INC-2026-058 | Severity: SEV-2 | Date: 2026-10-14",
            "Owner: FinOps Data Engineering | Model: analytics_finops.fct_refunds_net_mrr",
        ],
        sections=[
            (
                "Executive Summary",
                "Monthly FinOps close identified a $142,800 gap between the legacy Azure Synapse "
                "refund view (dbo.VwNetMrrRefunds) and the BigQuery dbt model fct_refunds_net_mrr. "
                "Investigation confirmed the legacy view erroneously subtracted gateway void events "
                "with status = 'fraud_cancelled' as customer refunds.",
            ),
            (
                "Authoritative Ruling",
                "Per Finance Controller sign-off, fct_refunds_net_mrr (v2) is the single source "
                "of truth: it explicitly excludes status = 'fraud_cancelled' and test accounts.",
            ),
        ],
        table_title="Reconciliation Table: Legacy vs v2 Refund Calculation",
        table_rows=[
            ["Segment", "Legacy Calculation", "v2 Calculation", "Variance & Explanation"],
            [
                "Settled Customer Refunds",
                "$612,400",
                "$612,400",
                "$0 variance; standard settled refunds match",
            ],
            [
                "Fraud Cancelled Voids",
                "$142,800",
                "$0 (Excluded)",
                "v2 excludes status = 'fraud_cancelled' rows",
            ],
            [
                "Test Account Reversals",
                "$4,150",
                "$0 (Excluded)",
                "v2 filters is_test_account = FALSE",
            ],
            [
                "Net MRR Reported",
                "$4,840,650",
                "$4,987,600",
                "+$146,950 corrected Net MRR in v2",
            ],
        ],
        col_widths=(38, 36, 36, 70),
    )

    return [pdf_041, pdf_058]


def _policy_documents() -> dict[str, str]:
    general_access = """
---
allowed_roles: ["analyst", "data_engineer", "admin"]
---
# Policy: General Analytics Warehouse Access

## Scope
Applies to all NovaCart Retail employees querying `analytics_core` and `analytics_finops` datasets in BigQuery.

## Role Permissions
- **analyst:** Read-only (`roles/bigquery.dataViewer`) access to certified `dim_*`, `fct_*`, and `agg_*` tables; no access to `raw_*` PII landing buckets or KMS keys.
- **data_engineer:** Read/write in staging and dev schemas plus production pipeline execution via CI/CD service accounts.
- **admin:** Full governance, IAM policy review, and restricted HR/compensation schema oversight.
"""

    retention_v1 = """
---
allowed_roles: ["analyst", "data_engineer", "admin"]
---
# Policy: Data Retention & Lifecycle Governance (2026 Baseline)

## Retention Tiers
1. **Raw Application & Pipeline Logs:** Raw operational logs stored in GCS and BigQuery `raw_logs` are retained for **90 days** before automatic lifecycle deletion.
2. **Curated Warehouse Facts & Dimensions:** Retained for **7 years** to satisfy statutory financial audit requirements.
3. **Deleted Customer DSR Requests:** Upon verified GDPR/CCPA erasure request, customer identifiers are purged or cryptographically shredded within **30 days**.
"""

    pii_keys = """
---
allowed_roles: ["data_engineer", "admin"]
---
# Policy: PII Tokenization & Encryption Key Management

## Restricted Access
This policy is restricted to `data_engineer` and `admin` roles.

## Key Management Controls
- Customer emails, phone numbers, and tax IDs must be tokenized using deterministic HMAC-SHA256 with secret salt stored in Google Cloud Secret Manager (`sm-novacart-pii-hmac-salt`).
- Customer-Managed Encryption Keys (CMEK) in Cloud KMS keyring `kr-novacart-pii-prod` (`us-central1`) rotate automatically every **90 days**.
- Direct unmasked reads against `raw_crm.customer_profiles` require break-glass approval in Jira (`SEC-BREAKGLASS`).
"""

    escalation_secrets = """
---
allowed_roles: ["data_engineer", "admin"]
---
# Policy: Incident Escalation & Production Secrets Handling

## Restricted Access
This policy is restricted to `data_engineer` and `admin` roles.

## Escalation Matrix & Secret Hygiene
- **SEV-1 (Revenue/Checkout SLA):** Page `@oncall-data-platform` via PagerDuty within 5 minutes; escalate to VP of Data Engineering after 30 minutes.
- **Credential Incidents (`ERR_BQ_403_SA_TOKEN` or exposed API keys):** Immediately revoke the compromised service account key in GCP IAM, rotate Secret Manager versions, and log an audit event.
- Engineers must NEVER paste service account JSON keys, Gemini API keys (`AIza...`), or connection strings into Slack channels or incident Markdown files.
"""

    exec_comp = """
---
allowed_roles: ["admin"]
---
# Policy: Executive Compensation Table Access (`hr_confidential`)

## Strictly Restricted — `admin` Role Only
Access to `hr_confidential.fct_executive_compensation` (including C-suite base salaries, annual bonus multipliers, equity refresh grants, and severance schedules) is strictly limited to users with the `admin` role and explicit Finance/People-Ops VP approval.

## Prohibited Roles
- Users with `analyst` or `data_engineer` roles MUST be blocked at both BigQuery IAM and RAG retrieval layers (`allowed_roles: ["admin"]`).
- Any unauthorized query attempt against executive compensation tables triggers an immediate SecOps audit alert.
"""

    return {
        "policies/policy_general_analytics_access.md": general_access,
        "policies/policy_data_retention_2026.md": retention_v1,
        "policies/policy_pii_encryption_keys.md": pii_keys,
        "policies/policy_incident_escalation_secrets.md": escalation_secrets,
        "policies/policy_executive_compensation_table_access.md": exec_comp,
    }


def _v2_change_documents() -> dict[str, str]:
    retention_v2 = """
---
allowed_roles: ["analyst", "data_engineer", "admin"]
---
# Policy: Data Retention & Lifecycle Governance (2026 v2 Update)

## Retention Tiers
1. **Raw Application & Pipeline Logs:** Effective immediately under the v2 compliance addendum, raw operational logs stored in GCS and BigQuery `raw_logs` are retained for **180 days** (increased from 90 days) before automatic lifecycle deletion.
2. **Curated Warehouse Facts & Dimensions:** Retained for **7 years** to satisfy statutory financial audit requirements.
3. **Deleted Customer DSR Requests:** Upon verified GDPR/CCPA erasure request, customer identifiers are purged or cryptographically shredded within **30 days**.
"""

    heartbeat_runbook = """
# Runbook: Cloud Composer Scheduler Heartbeat Timeout (`ERR_AIRFLOW_HB_501`)

## Symptoms
- Monitoring alerts fire with `ERR_AIRFLOW_HB_501`: Airflow scheduler heartbeat age exceeds 90 seconds in `composer-prod-us`.
- Queued DAG runs (`dag_orders_daily`) remain in `scheduled` state without dispatching worker pods.

## Root Cause
Cloud SQL Postgres metadata connection pool saturation or long-running DAG file parsing (>30s) starved the scheduler main loop.

## Immediate Fix
1. Check scheduler health: `gcloud composer environments run composer-prod-us --location us-central1 jobs check -- --job-type SchedulerJob`.
2. Inspect active Postgres metadata connections (`pg_stat_activity`) and terminate idle-in-transaction locks older than 5 minutes.
3. Roll the `airflow-scheduler` deployment in the Composer GKE cluster if heartbeat does not recover within 2 minutes.
"""

    delete_list = "incidents/INC-2026-063_schema_drift_checkout.md"

    return {
        "v2_changes/policy_data_retention_2026.md": retention_v2,
        "v2_changes/runbook_composer_scheduler_heartbeat.md": heartbeat_runbook,
        "v2_changes/DELETE_LIST.txt": delete_list,
    }


def generate_corpus(output_dir: Path) -> list[Path]:
    """Generate the 24-file NovaCart Retail baseline corpus plus v2_changes/.

    Returns the sorted list of the 24 baseline file paths (excluding v2_changes/).
    """
    output_dir = Path(output_dir)
    baseline_files: list[Path] = []

    text_groups = [
        _catalog_documents(),
        _runbook_documents(),
        _incident_markdown_documents(),
        _policy_documents(),
    ]
    for group in text_groups:
        for rel_path, content in group.items():
            baseline_files.append(_write_text(output_dir / rel_path, content))

    baseline_files.extend(_generate_incident_pdfs(output_dir))

    for rel_path, content in _v2_change_documents().items():
        _write_text(output_dir / rel_path, content)

    return sorted(baseline_files)


def _content_type_for_path(path: Path) -> str:
    """Return an appropriate MIME content type for a generated corpus file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix == ".md":
        return "text/markdown"
    if suffix in {".yml", ".yaml"}:
        return "text/yaml"
    if suffix == ".sql":
        return "application/sql"
    return "text/plain"


def seed_baseline_corpus_if_empty(
    store: ObjectStorePort,
    output_dir: Path = Path("sample_corpus"),
) -> int:
    """Generate and upload the 24 baseline files only when ``store`` is empty.

    Returns the number of uploaded baseline objects (``0`` if already seeded).
    """
    ensure_bucket = getattr(store, "ensure_bucket", None)
    if callable(ensure_bucket):
        ensure_bucket()

    if store.list_objects():
        return 0

    output_dir = Path(output_dir)
    baseline_files = generate_corpus(output_dir)
    for file_path in baseline_files:
        key = file_path.relative_to(output_dir).as_posix()
        store.put_object_bytes(
            key,
            file_path.read_bytes(),
            _content_type_for_path(file_path),
        )
    return len(baseline_files)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate NovaCart Retail synthetic enterprise corpus."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("sample_corpus"),
        help="Destination directory for the generated corpus (default: sample_corpus)",
    )
    parser.add_argument(
        "--seed-minio",
        action="store_true",
        help="Seed the 24 baseline files into MinIO when the bucket is empty.",
    )
    args = parser.parse_args()
    if args.seed_minio:
        from rag_copilot.config import get_settings
        from rag_copilot.storage.minio_store import MinIOStore

        store = MinIOStore.from_settings(get_settings())
        seeded = seed_baseline_corpus_if_empty(store, args.output_dir)
        if seeded:
            print(f"Seeded {seeded} baseline files into MinIO from {args.output_dir}")
        else:
            print("MinIO bucket already contains objects; skipped baseline seeding")
        return

    files = generate_corpus(args.output_dir)
    print(f"Generated {len(files)} baseline files and v2_changes/ in {args.output_dir}")


if __name__ == "__main__":
    main()

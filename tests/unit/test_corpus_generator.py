from pathlib import Path
import yaml
import pymupdf4llm

from data_gen.apply_cdc_demo import apply_cdc_demo_changes
from data_gen.generate_corpus import generate_corpus, seed_baseline_corpus_if_empty
from rag_copilot.storage.base import InMemoryObjectStore


EXPECTED_BASELINE_FILES = {
    # catalog/ (8)
    "catalog/dbt_models.yml",
    "catalog/fct_orders_daily.sql",
    "catalog/fct_refunds_net_mrr.sql",
    "catalog/dim_customers.sql",
    "catalog/warehouse_naming_standards.md",
    "catalog/bigquery_partitioning_guide.md",
    "catalog/azure_synapse_migration_notes.md",
    "catalog/metric_definitions_glossary.md",
    # runbooks/ (6)
    "runbooks/runbook_bq_403_permission.md",
    "runbooks/runbook_composer_oom_orders.md",
    "runbooks/runbook_adf_shir_timeout.md",
    "runbooks/runbook_dataflow_watermark_lag.md",
    "runbooks/runbook_qdrant_upsert_backoff.md",
    "runbooks/runbook_pii_dlp_quarantine.md",
    # incidents/ (5)
    "incidents/INC-2026-041_black_friday_latency.pdf",
    "incidents/INC-2026-058_net_mrr_discrepancy.pdf",
    "incidents/INC-2026-063_schema_drift_checkout.md",
    "incidents/INC-2026-071_adf_parquet_corrupt.md",
    "incidents/INC-2026-079_bigquery_slot_contention.md",
    # policies/ (5)
    "policies/policy_general_analytics_access.md",
    "policies/policy_data_retention_2026.md",
    "policies/policy_pii_encryption_keys.md",
    "policies/policy_incident_escalation_secrets.md",
    "policies/policy_executive_compensation_table_access.md",
}


class _FakeObjectStore:
    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.deleted: list[str] = []

    def put_object_bytes(self, key: str, data: bytes, content_type: str) -> None:
        self.objects[key] = (data, content_type)

    def delete_object(self, key: str) -> None:
        self.deleted.append(key)
        self.objects.pop(key, None)


def test_generate_corpus_creates_exact_24_baseline_files_and_v2_changes(tmp_path: Path):
    files = generate_corpus(tmp_path)
    assert len(files) == 24
    assert all(f.is_file() for f in files)

    rel = {f.relative_to(tmp_path).as_posix() for f in files}
    assert rel == EXPECTED_BASELINE_FILES

    # v2_changes must exist separately and not be counted in baseline files
    v2_dir = tmp_path / "v2_changes"
    assert (v2_dir / "policy_data_retention_2026.md").is_file()
    assert (v2_dir / "runbook_composer_scheduler_heartbeat.md").is_file()
    assert (v2_dir / "DELETE_LIST.txt").is_file()


def test_corpus_contains_required_tokens_sql_rules_and_retention_versions(tmp_path: Path):
    generate_corpus(tmp_path)

    # Exact error tokens for BM25 tests
    assert "ERR_BQ_403_SA_TOKEN" in (
        tmp_path / "runbooks" / "runbook_bq_403_permission.md"
    ).read_text(encoding="utf-8")
    oom_text = (tmp_path / "runbooks" / "runbook_composer_oom_orders.md").read_text(
        encoding="utf-8"
    )
    assert "dag_orders_daily" in oom_text
    assert "EXIT_CODE_137_OOM" in oom_text
    assert "ERR_ADF_SHIR_2204" in (
        tmp_path / "runbooks" / "runbook_adf_shir_timeout.md"
    ).read_text(encoding="utf-8")
    assert "ERR_DF_WM_902" in (
        tmp_path / "runbooks" / "runbook_dataflow_watermark_lag.md"
    ).read_text(encoding="utf-8")

    # dbt_models.yml defines all 5 models with owners, SLA tiers, partition keys, column descriptions
    dbt_yaml = yaml.safe_load(
        (tmp_path / "catalog" / "dbt_models.yml").read_text(encoding="utf-8")
    )
    models = {m["name"]: m for m in dbt_yaml["models"]}
    assert set(models.keys()) == {
        "fct_orders_daily",
        "dim_customers",
        "fct_refunds_net_mrr",
        "dim_products",
        "agg_monthly_cohort_retention",
    }
    for model in models.values():
        meta = model["meta"]
        assert meta["owner"]
        assert meta["sla_tier"]
        assert "partition_key" in meta
        assert len(model["columns"]) >= 3
        assert all(col.get("description") for col in model["columns"])

    # fct_refunds_net_mrr.sql explains excluding fraud_cancelled
    refunds_sql = (tmp_path / "catalog" / "fct_refunds_net_mrr.sql").read_text(
        encoding="utf-8"
    )
    assert "status = 'fraud_cancelled'" in refunds_sql

    # Baseline retention 90 days vs v2_changes 180 days
    baseline_retention = (
        tmp_path / "policies" / "policy_data_retention_2026.md"
    ).read_text(encoding="utf-8")
    v2_retention = (
        tmp_path / "v2_changes" / "policy_data_retention_2026.md"
    ).read_text(encoding="utf-8")
    assert "90 days" in baseline_retention
    assert "180 days" in v2_retention

    v2_runbook = (
        tmp_path / "v2_changes" / "runbook_composer_scheduler_heartbeat.md"
    ).read_text(encoding="utf-8")
    assert "ERR_AIRFLOW_HB_501" in v2_runbook

    delete_list = (tmp_path / "v2_changes" / "DELETE_LIST.txt").read_text(
        encoding="utf-8"
    )
    assert "incidents/INC-2026-063_schema_drift_checkout.md" in delete_list


def test_incident_pdfs_extract_clean_multicolumn_tables_via_pymupdf4llm(tmp_path: Path):
    generate_corpus(tmp_path)

    pdf_041 = tmp_path / "incidents" / "INC-2026-041_black_friday_latency.pdf"
    md_041 = pymupdf4llm.to_markdown(str(pdf_041))
    assert "Stage" in md_041
    assert "P95 Before" in md_041
    assert "P95 After" in md_041
    assert "Root Cause" in md_041
    assert "|" in md_041

    pdf_058 = tmp_path / "incidents" / "INC-2026-058_net_mrr_discrepancy.pdf"
    md_058 = pymupdf4llm.to_markdown(str(pdf_058))
    assert "Legacy" in md_058
    assert "v2" in md_058 or "V2" in md_058
    assert "fraud_cancelled" in md_058
    assert "|" in md_058


def test_generate_corpus_is_deterministic(tmp_path: Path):
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    files_a = generate_corpus(dir_a)
    files_b = generate_corpus(dir_b)

    rel_a = {f.relative_to(dir_a).as_posix(): f for f in files_a}
    rel_b = {f.relative_to(dir_b).as_posix(): f for f in files_b}
    assert set(rel_a.keys()) == set(rel_b.keys())
    for key in rel_a:
        assert rel_a[key].read_bytes() == rel_b[key].read_bytes(), f"Mismatch in {key}"


def test_apply_cdc_demo_changes_uploads_v2_and_deletes_tombstones(tmp_path: Path):
    generate_corpus(tmp_path)
    store = _FakeObjectStore()
    store.put_object_bytes(
        "incidents/INC-2026-063_schema_drift_checkout.md",
        b"baseline",
        "text/markdown",
    )

    result = apply_cdc_demo_changes(store, tmp_path)

    assert sorted(result["upserted"]) == [
        "policies/policy_data_retention_2026.md",
        "runbooks/runbook_composer_scheduler_heartbeat.md",
    ]
    assert result["deleted"] == ["incidents/INC-2026-063_schema_drift_checkout.md"]

    assert "policies/policy_data_retention_2026.md" in store.objects
    data, content_type = store.objects["policies/policy_data_retention_2026.md"]
    assert content_type == "text/markdown"
    assert b"180 days" in data

    assert "runbooks/runbook_composer_scheduler_heartbeat.md" in store.objects
    hb_data, _ = store.objects["runbooks/runbook_composer_scheduler_heartbeat.md"]
    assert b"ERR_AIRFLOW_HB_501" in hb_data

    assert "incidents/INC-2026-063_schema_drift_checkout.md" not in store.objects
    assert store.deleted == ["incidents/INC-2026-063_schema_drift_checkout.md"]


def test_seed_baseline_corpus_if_empty_is_idempotent(tmp_path: Path):
    store = InMemoryObjectStore()

    seeded = seed_baseline_corpus_if_empty(store, output_dir=tmp_path)
    assert seeded == 24
    listed = store.list_objects()
    assert len(listed) == 24
    assert {obj.key for obj in listed} == EXPECTED_BASELINE_FILES
    assert all(not obj.key.startswith("v2_changes/") for obj in listed)
    assert b"90 days" in store.get_object_bytes("policies/policy_data_retention_2026.md")

    # Simulate v2 CDC updates; repeat seeding must not overwrite existing bucket state
    apply_cdc_demo_changes(store, tmp_path)
    seeded_again = seed_baseline_corpus_if_empty(store, output_dir=tmp_path)
    assert seeded_again == 0
    assert b"180 days" in store.get_object_bytes("policies/policy_data_retention_2026.md")
    keys_after = {obj.key for obj in store.list_objects()}
    assert "incidents/INC-2026-063_schema_drift_checkout.md" not in keys_after
    assert "runbooks/runbook_composer_scheduler_heartbeat.md" in keys_after

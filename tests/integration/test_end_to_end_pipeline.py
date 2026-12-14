"""End-to-end integration smoke test against the live Docker Compose stack."""

from __future__ import annotations

import os

import httpx
import pytest

API_URL = os.getenv("TEST_API_URL", os.getenv("API_URL", "http://localhost:8000")).rstrip("/")


@pytest.mark.integration
def test_end_to_end_cdc_rbac_and_query_flow() -> None:
    """Verify health, initial sync, RBAC isolation, query logging, and CDC simulation."""
    with httpx.Client(base_url=API_URL, timeout=300.0) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        sync_resp = client.post("/api/v1/sync/trigger")
        assert sync_resp.status_code == 200
        sync_body = sync_resp.json()
        assert sync_body["upserted"] + sync_body["unchanged"] >= 24

        state_resp = client.get("/api/v1/sync/state")
        assert state_resp.status_code == 200
        assert len(state_resp.json()) >= 24

        denied_resp = client.post(
            "/api/v1/query",
            json={
                "question": "What is the executive compensation bonus structure?",
                "user_role": "analyst",
                "search_mode": "hybrid_rerank",
            },
        )
        assert denied_resp.status_code == 200
        denied_body = denied_resp.json()
        assert all("executive_compensation" not in doc_id for doc_id in denied_body["citations"])
        assert all(
            "executive_compensation" not in chunk.get("doc_id", "")
            for chunk in denied_body["chunks"]
        )

        logs_resp = client.get("/api/v1/query/logs", params={"limit": 10})
        assert logs_resp.status_code == 200
        logs_body = logs_resp.json()
        assert any(row["trace_id"] == denied_body["trace_id"] for row in logs_body)

        pre_cdc_state_resp = client.get("/api/v1/sync/state")
        assert pre_cdc_state_resp.status_code == 200
        pre_cdc_by_id = {
            row["doc_id"]: row for row in pre_cdc_state_resp.json()
        }
        inc_063_id = "incidents/INC-2026-063_schema_drift_checkout.md"
        cdc_already_applied = (
            inc_063_id in pre_cdc_by_id
            and pre_cdc_by_id[inc_063_id]["status"] == "deleted"
        )

        cdc_resp = client.post("/api/v1/sync/simulate-cdc")
        assert cdc_resp.status_code == 200
        cdc_body = cdc_resp.json()
        if not cdc_already_applied:
            assert cdc_body["upserted"] >= 2
            assert cdc_body["deleted"] >= 1
        else:
            retention_id = "policies/policy_data_retention_2026.md"
            assert retention_id in pre_cdc_by_id
            assert pre_cdc_by_id[retention_id]["status"] == "synced"
            assert pre_cdc_by_id[inc_063_id]["status"] == "deleted"

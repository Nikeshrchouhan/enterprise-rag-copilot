"""Unit tests for Streamlit UI pure helpers and FastAPI HTTP client wrappers."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest


def test_ui_app_imports_without_side_effects() -> None:
    import ui
    import ui.app as ui_app

    assert ui is not None
    assert callable(ui_app.main)


def test_get_api_url_uses_env_and_strips_trailing_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    from ui.app import get_api_url

    monkeypatch.delenv("API_URL", raising=False)
    assert get_api_url() == "http://localhost:8000"

    monkeypatch.setenv("API_URL", "http://api:8000/")
    assert get_api_url() == "http://api:8000"


def test_build_query_payload_maps_all_domain_to_none_and_preserves_specific_domain() -> None:
    from ui.app import build_query_payload

    all_payload = build_query_payload(
        question="How is Net MRR computed?",
        user_role="analyst",
        domain="all",
        search_mode="hybrid_rerank",
        chat_history=[{"role": "user", "content": "Hi"}],
    )
    assert all_payload == {
        "question": "How is Net MRR computed?",
        "user_role": "analyst",
        "domain": None,
        "search_mode": "hybrid_rerank",
        "chat_history": [{"role": "user", "content": "Hi"}],
    }

    scoped_payload = build_query_payload(
        question="Fix ERR_BQ_403_SA_TOKEN",
        user_role="data_engineer",
        domain="runbook",
        search_mode="vector_only",
        chat_history=[],
    )
    assert scoped_payload["domain"] == "runbook"
    assert scoped_payload["search_mode"] == "vector_only"


def test_summarize_sync_counts_aggregates_statuses() -> None:
    from ui.app import summarize_sync_counts

    records = [
        {"doc_id": "a.md", "status": "synced"},
        {"doc_id": "b.md", "status": "synced"},
        {"doc_id": "c.md", "status": "deleted"},
        {"doc_id": "d.md", "status": "failed"},
    ]
    assert summarize_sync_counts(records) == {
        "total": 4,
        "synced": 2,
        "deleted": 1,
        "failed": 1,
    }
    assert summarize_sync_counts([]) == {
        "total": 0,
        "synced": 0,
        "deleted": 0,
        "failed": 0,
    }


def test_prepare_eval_chart_data_aligns_vector_only_and_hybrid_rerank_metrics() -> None:
    from ui.app import EVAL_METRICS, prepare_eval_chart_data

    eval_runs = [
        {
            "eval_run_id": "new-hybrid",
            "created_at": "2026-12-13T12:00:00+00:00",
            "search_mode": "hybrid_rerank",
            "recall_at_5": 0.96,
            "mrr_at_5": 0.91,
            "rbac_isolation_rate": 1.0,
            "faithfulness": 0.94,
            "answer_relevance": 0.92,
            "avg_latency_ms": 480,
        },
        {
            "eval_run_id": "new-vector",
            "created_at": "2026-12-13T11:55:00+00:00",
            "search_mode": "vector_only",
            "recall_at_5": 0.72,
            "mrr_at_5": 0.64,
            "rbac_isolation_rate": 1.0,
            "faithfulness": 0.78,
            "answer_relevance": 0.75,
            "avg_latency_ms": 310,
        },
        {
            "eval_run_id": "old-hybrid",
            "created_at": "2026-12-12T10:00:00+00:00",
            "search_mode": "hybrid_rerank",
            "recall_at_5": 0.50,
            "mrr_at_5": 0.40,
            "rbac_isolation_rate": 1.0,
            "faithfulness": 0.50,
            "answer_relevance": 0.50,
            "avg_latency_ms": 999,
        },
    ]

    rows = prepare_eval_chart_data(eval_runs)
    assert [row["metric"] for row in rows] == list(EVAL_METRICS)
    recall_row = rows[0]
    assert recall_row == {
        "metric": "recall_at_5",
        "vector_only": 0.72,
        "hybrid_rerank": 0.96,
    }
    assert prepare_eval_chart_data([]) == []


def test_format_latency_metrics_extracts_all_stages() -> None:
    from ui.app import format_latency_metrics

    assert format_latency_metrics(
        {"retrieval_ms": 14, "rerank_ms": 22, "llm_ms": 180, "total_ms": 216}
    ) == {
        "retrieval_ms": 14,
        "rerank_ms": 22,
        "llm_ms": 180,
        "total_ms": 216,
    }
    assert format_latency_metrics({}) == {
        "retrieval_ms": 0,
        "rerank_ms": 0,
        "llm_ms": 0,
        "total_ms": 0,
    }


def test_http_helpers_call_expected_fastapi_endpoints() -> None:
    from ui.app import (
        fetch_health,
        fetch_latest_eval,
        fetch_query_logs,
        fetch_sync_state,
        post_feedback,
        post_query,
        run_eval_benchmark,
        simulate_cdc,
        trigger_sync,
    )

    recorded: list[tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append((request.method, request.url.raw_path.decode("ascii"), body))

        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "services": {"postgres": "ok"}})
        if path == "/api/v1/query":
            return httpx.Response(200, json={"trace_id": "t-1", "answer": "ok [doc.md]"})
        if path == "/api/v1/feedback":
            return httpx.Response(200, json={"status": "ok", "trace_id": "t-1", "feedback": 1})
        if path == "/api/v1/sync/state":
            return httpx.Response(200, json=[{"doc_id": "doc.md", "status": "synced"}])
        if path == "/api/v1/sync/trigger":
            return httpx.Response(200, json={"upserted": 24, "deleted": 0, "unchanged": 0, "failed": 0})
        if path == "/api/v1/sync/simulate-cdc":
            return httpx.Response(200, json={"upserted": 2, "deleted": 1, "unchanged": 22, "failed": 0})
        if path == "/api/v1/eval/latest":
            return httpx.Response(200, json=[{"search_mode": "hybrid_rerank", "recall_at_5": 0.95}])
        if path == "/api/v1/eval/run":
            return httpx.Response(200, json={"status": "ok", "results": []})
        if path == "/api/v1/query/logs":
            return httpx.Response(200, json=[{"trace_id": "t-1", "question": "Hello"}])
        return httpx.Response(404)

    with httpx.Client(base_url="http://api:8000", transport=httpx.MockTransport(handler)) as client:
        assert fetch_health("http://api:8000", client=client)["status"] == "ok"
        assert post_query("http://api:8000", {"question": "Hi"}, client=client)["trace_id"] == "t-1"
        assert post_feedback("http://api:8000", "t-1", 1, client=client)["feedback"] == 1
        assert len(fetch_sync_state("http://api:8000", client=client)) == 1
        assert trigger_sync("http://api:8000", client=client)["upserted"] == 24
        assert simulate_cdc("http://api:8000", client=client)["deleted"] == 1
        assert fetch_latest_eval("http://api:8000", client=client)[0]["recall_at_5"] == 0.95
        assert run_eval_benchmark("http://api:8000", client=client)["status"] == "ok"
        assert fetch_query_logs("http://api:8000", limit=15, client=client)[0]["trace_id"] == "t-1"

    assert recorded == [
        ("GET", "/health", None),
        ("POST", "/api/v1/query", {"question": "Hi"}),
        ("POST", "/api/v1/feedback", {"trace_id": "t-1", "feedback": 1}),
        ("GET", "/api/v1/sync/state", None),
        ("POST", "/api/v1/sync/trigger", None),
        ("POST", "/api/v1/sync/simulate-cdc", None),
        ("GET", "/api/v1/eval/latest", None),
        ("POST", "/api/v1/eval/run", None),
        ("GET", "/api/v1/query/logs?limit=15", None),
    ]

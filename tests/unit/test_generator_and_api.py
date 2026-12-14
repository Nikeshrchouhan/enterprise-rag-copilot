from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest

from rag_copilot.config import Settings
from rag_copilot.db.postgres import DocSyncRecord
from rag_copilot.retrieval.generator import GenerationResult, GroundedGenerator
from rag_copilot.retrieval.models import RetrievedChunk
from rag_copilot.storage.base import InMemoryObjectStore


class _FakeGenAIModels:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(**kwargs)


class _FakeGenAIClient:
    def __init__(self, handler) -> None:
        self.models = _FakeGenAIModels(handler)


def _sample_chunks(count: int = 3) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=f"chunk-{idx}",
            doc_id=f"doc-{idx}",
            content=f"Evidence content for document {idx}.",
            score=1.0 - idx * 0.1,
            domain="catalog",
            allowed_roles=["analyst", "data_engineer", "admin"],
        )
        for idx in range(1, count + 1)
    ]


def test_generator_refuses_immediately_when_chunks_empty():
    def fail_if_called(**kwargs: Any) -> Any:
        raise AssertionError("Gemini must not be called when chunks are empty")

    generator = GroundedGenerator(
        api_key="test-key",
        client=_FakeGenAIClient(fail_if_called),
    )
    result = generator.generate("What is executive salary?", [])

    assert isinstance(result, GenerationResult)
    assert result.fallback_used is False
    assert result.citations == []
    assert result.llm_ms == 0
    assert "cannot answer" in result.answer.lower()


def test_generator_returns_grounded_answer_with_deduplicated_citations():
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="catalog/fct_refunds_net_mrr.sql",
            content="Excludes status = 'fraud_cancelled'.",
            score=3.5,
            domain="catalog",
            allowed_roles=["analyst"],
        ),
        RetrievedChunk(
            chunk_id="c2",
            doc_id="incidents/INC-2026-058_net_mrr_discrepancy.pdf",
            content="Reconciliation variance was $142,800.",
            score=2.9,
            domain="incident",
            allowed_roles=["analyst"],
        ),
        RetrievedChunk(
            chunk_id="c3",
            doc_id="catalog/fct_refunds_net_mrr.sql",
            content="Net MRR impact is -1 * refund_amount_usd.",
            score=2.1,
            domain="catalog",
            allowed_roles=["analyst"],
        ),
    ]
    client = _FakeGenAIClient(
        lambda **kwargs: SimpleNamespace(
            text="Net MRR excludes fraud_cancelled rows [catalog/fct_refunds_net_mrr.sql]."
        )
    )
    generator = GroundedGenerator(api_key="test-key", client=client)

    result = generator.generate("How is Net MRR calculated?", chunks)

    assert len(client.models.calls) == 1
    sent_prompt = client.models.calls[0]["contents"]
    assert "catalog/fct_refunds_net_mrr.sql" in sent_prompt
    assert "Excludes status = 'fraud_cancelled'." in sent_prompt
    assert result.fallback_used is False
    assert result.citations == [
        "catalog/fct_refunds_net_mrr.sql",
        "incidents/INC-2026-058_net_mrr_discrepancy.pdf",
    ]
    assert result.llm_ms >= 0
    assert "excludes fraud_cancelled" in result.answer.lower()


def test_generator_429_retries_then_falls_back_to_top5_chunks(
    monkeypatch: pytest.MonkeyPatch,
):
    sleeps: list[float] = []
    monkeypatch.setattr("rag_copilot.retrieval.generator.time.sleep", sleeps.append)

    def always_429(**kwargs: Any) -> Any:
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    client = _FakeGenAIClient(always_429)
    generator = GroundedGenerator(api_key="test-key", max_retries=3, client=client)
    chunks = _sample_chunks(6)

    result = generator.generate("Summarize top docs", chunks)

    assert len(client.models.calls) == 4
    assert sleeps == [1, 2, 4]
    assert result.fallback_used is True
    assert result.citations == ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    for idx in range(1, 6):
        assert f"doc-{idx}" in result.answer
        assert f"Evidence content for document {idx}." in result.answer
    assert "doc-6" not in result.answer
    assert "doc-6" not in result.citations


def test_generator_retries_429_and_recovers_or_raises_non_429(
    monkeypatch: pytest.MonkeyPatch,
):
    sleeps: list[float] = []
    monkeypatch.setattr("rag_copilot.retrieval.generator.time.sleep", sleeps.append)

    attempts = 0

    def flaky_handler(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("HTTP 429 Too Many Requests")
        return SimpleNamespace(text="Recovered answer [doc-1].")

    generator = GroundedGenerator(
        api_key="test-key",
        max_retries=3,
        client=_FakeGenAIClient(flaky_handler),
    )
    recovered = generator.generate("Question?", _sample_chunks(1))
    assert recovered.fallback_used is False
    assert recovered.answer == "Recovered answer [doc-1]."
    assert sleeps == [1, 2]

    sleeps.clear()

    def bad_request(**kwargs: Any) -> Any:
        raise ValueError("400 INVALID_ARGUMENT")

    bad_gen = GroundedGenerator(
        api_key="test-key",
        max_retries=3,
        client=_FakeGenAIClient(bad_request),
    )
    with pytest.raises(ValueError, match="INVALID_ARGUMENT"):
        bad_gen.generate("Question?", _sample_chunks(1))
    assert sleeps == []


def test_generator_rewrite_if_needed_passthrough_and_history_rewrite():
    def handler(**kwargs: Any) -> Any:
        assert "Net MRR" in kwargs["contents"]
        return SimpleNamespace(text="How does fct_refunds_net_mrr handle fraud_cancelled?")

    client = _FakeGenAIClient(handler)
    generator = GroundedGenerator(api_key="test-key", client=client)

    assert generator.rewrite_if_needed("How is Net MRR computed?", None) == "How is Net MRR computed?"
    assert generator.rewrite_if_needed("How is Net MRR computed?", []) == "How is Net MRR computed?"
    assert client.models.calls == []

    rewritten = generator.rewrite_if_needed(
        "What about fraud rows?",
        history=[
            {"role": "user", "content": "Where is Net MRR defined?"},
            {"role": "assistant", "content": "In fct_refunds_net_mrr."},
        ],
    )
    assert rewritten == "How does fct_refunds_net_mrr handle fraud_cancelled?"
    assert len(client.models.calls) == 1

    failing_gen = GroundedGenerator.from_settings(
        Settings(gemini_api_key="test-key", gemini_llm_model="gemini-2.5-flash"),
        client=_FakeGenAIClient(lambda **kwargs: (_ for _ in ()).throw(RuntimeError("429"))),
    )
    assert failing_gen.model == "gemini-2.5-flash"
    assert (
        failing_gen.rewrite_if_needed(
            "What about fraud rows?",
            history=[{"role": "user", "content": "Where is Net MRR defined?"}],
        )
        == "What about fraud rows?"
    )


def test_generator_rewrite_if_needed_handles_none_content_and_redacts_history():
    client = _FakeGenAIClient(
        lambda **kwargs: SimpleNamespace(text="Standalone query without PII")
    )
    generator = GroundedGenerator(api_key="test-key", client=client)

    # All-None / whitespace history skips LLM call
    assert (
        generator.rewrite_if_needed(
            "What happened?",
            history=[
                {"role": "user", "content": None},  # type: ignore[dict-item]
                {"role": "assistant", "content": "  \n\t "},
            ],
        )
        == "What happened?"
    )
    assert client.models.calls == []

    rewritten = generator.rewrite_if_needed(
        "Follow-up question",
        history=[
            {"role": "user", "content": None},  # type: ignore[dict-item]
            {
                "role": "user",
                "content": "Check alice@corp.com using AIzaSyDummyKey123456 and sk-secret987654",
            },
        ],
    )
    assert rewritten == "Standalone query without PII"
    assert len(client.models.calls) == 1
    sent_prompt = client.models.calls[0]["contents"]
    assert "alice@corp.com" not in sent_prompt
    assert "AIzaSyDummyKey123456" not in sent_prompt
    assert "sk-secret987654" not in sent_prompt
    assert "[REDACTED_EMAIL]" in sent_prompt
    assert sent_prompt.count("[REDACTED_KEY]") == 2


class _FakePostgres:
    def __init__(self) -> None:
        self.logged_queries: list[dict[str, Any]] = []
        self.feedback_updates: list[tuple[str, int]] = []
        self.sync_states: dict[str, DocSyncRecord] = {
            "policies/policy_data_retention_2026.md": DocSyncRecord(
                doc_id="policies/policy_data_retention_2026.md",
                domain="policy",
                doc_type="md",
                content_hash="abc123",
                status="synced",
                chunk_count=2,
                allowed_roles=["analyst", "data_engineer", "admin"],
                last_synced_at=datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc),
            )
        }
        self.eval_runs: list[dict[str, Any]] = [
            {
                "eval_run_id": "00000000-0000-0000-0000-000000000099",
                "created_at": datetime(2026, 12, 12, 11, 0, tzinfo=timezone.utc),
                "search_mode": "hybrid_rerank",
                "total_questions": 15,
                "recall_at_5": 0.93,
                "mrr_at_5": 0.85,
                "rbac_isolation_rate": 1.0,
                "faithfulness": 0.91,
                "answer_relevance": 0.89,
                "avg_latency_ms": 420,
            }
        ]

    def get_sync_states(self) -> dict[str, DocSyncRecord]:
        return dict(self.sync_states)

    def log_query(self, **kwargs: Any) -> None:
        record = {
            **kwargs,
            "created_at": datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc),
            "feedback": kwargs.get("feedback"),
        }
        self.logged_queries.append(record)

    def update_feedback(self, trace_id: str, feedback: int) -> None:
        self.feedback_updates.append((trace_id, feedback))
        for entry in self.logged_queries:
            if entry.get("trace_id") == trace_id:
                entry["feedback"] = feedback

    def get_latest_eval_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        return self.eval_runs[:limit]

    def get_recent_query_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(reversed(self.logged_queries))[:limit]


class _FakeQdrantHealth:
    collection_name = "enterprise_rag"

    class _InnerClient:
        def collection_exists(self, name: str) -> bool:
            return True

    def _get_client(self) -> _InnerClient:
        return self._InnerClient()


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        question: str,
        user_role: str,
        search_mode: str = "hybrid_rerank",
        domain: str | None = None,
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], int, int]:
        self.calls.append(
            {
                "question": question,
                "user_role": user_role,
                "search_mode": search_mode,
                "domain": domain,
                "top_k": top_k,
            }
        )
        return self.chunks, 12, 8


def _build_test_deps(tmp_path: Path, chunks: list[RetrievedChunk] | None = None):
    from rag_copilot.api.main import AppDependencies

    store = InMemoryObjectStore()
    postgres = _FakePostgres()
    qdrant = _FakeQdrantHealth()
    retriever = _FakeRetriever(chunks if chunks is not None else _sample_chunks(2))
    generator = GroundedGenerator(
        api_key="test-key",
        client=_FakeGenAIClient(
            lambda **kwargs: SimpleNamespace(
                text=(
                    "Rewritten query"
                    if "Rewrite the follow-up" in kwargs["contents"]
                    else "Grounded answer [doc-1]."
                )
            )
        ),
    )
    ingest_calls: list[dict[str, Any]] = []

    def fake_ingest(**kwargs: Any) -> dict[str, int]:
        ingest_calls.append(kwargs)
        return {"upserted": 2, "deleted": 1, "unchanged": 21, "failed": 0}

    deps = AppDependencies(
        settings=Settings(gemini_api_key="test-key"),
        store=store,
        postgres=postgres,  # type: ignore[arg-type]
        qdrant=qdrant,  # type: ignore[arg-type]
        embedder=object(),  # type: ignore[arg-type]
        bm25=object(),  # type: ignore[arg-type]
        reranker=object(),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        generator=generator,
        corpus_dir=tmp_path / "corpus",
        ingest_fn=fake_ingest,
    )
    return deps, postgres, retriever, store, ingest_calls


def test_api_module_import_does_not_connect_to_live_services():
    import rag_copilot.api.main as api_main

    assert api_main.app is not None


def test_api_query_rejects_whitespace_with_422_and_returns_expected_json_shape(
    tmp_path: Path,
):
    from rag_copilot.api.main import create_app

    deps, postgres, retriever, _, _ = _build_test_deps(tmp_path)
    with TestClient(create_app(deps=deps)) as client:
        bad_resp = client.post(
            "/api/v1/query",
            json={
                "question": "   \t\n  ",
                "user_role": "analyst",
                "search_mode": "hybrid_rerank",
            },
        )
        assert bad_resp.status_code == 422
        assert retriever.calls == []
        assert postgres.logged_queries == []

        ok_resp = client.post(
            "/api/v1/query",
            json={
                "question": "How is Net MRR computed?",
                "user_role": "analyst",
                "domain": "catalog",
                "search_mode": "hybrid_rerank",
                "chat_history": [],
            },
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["trace_id"]
        assert body["answer"] == "Grounded answer [doc-1]."
        assert body["citations"] == ["doc-1", "doc-2"]
        assert len(body["chunks"]) == 2
        assert set(body["latency"].keys()) == {
            "retrieval_ms",
            "rerank_ms",
            "llm_ms",
            "total_ms",
        }
        assert body["latency"]["retrieval_ms"] == 12
        assert body["latency"]["rerank_ms"] == 8
        assert body["fallback_used"] is False
        assert body["rewritten_question"] is None

        assert len(postgres.logged_queries) == 1
        logged = postgres.logged_queries[0]
        assert logged["trace_id"] == body["trace_id"]
        assert logged["user_role"] == "analyst"
        assert logged["retrieved_doc_ids"] == ["doc-1", "doc-2"]
        assert logged["fallback_used"] is False

        followup_resp = client.post(
            "/api/v1/query",
            json={
                "question": "What about refunds?",
                "user_role": "data_engineer",
                "chat_history": [{"role": "user", "content": "Tell me about Net MRR"}],
            },
        )
        assert followup_resp.status_code == 200
        assert followup_resp.json()["rewritten_question"] == "Rewritten query"
        assert retriever.calls[-1]["question"] == "Rewritten query"


def test_api_health_feedback_sync_and_eval_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from rag_copilot.api.main import create_app

    deps, postgres, _, store, ingest_calls = _build_test_deps(tmp_path)
    with TestClient(create_app(deps=deps)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "services": {"postgres": "ok", "qdrant": "ok", "minio": "ok"},
        }

        fb = client.post(
            "/api/v1/feedback",
            json={"trace_id": "00000000-0000-0000-0000-000000000001", "feedback": 1},
        )
        assert fb.status_code == 200
        assert postgres.feedback_updates == [
            ("00000000-0000-0000-0000-000000000001", 1)
        ]

        sync_state = client.get("/api/v1/sync/state")
        assert sync_state.status_code == 200
        states = sync_state.json()
        assert isinstance(states, list)
        assert len(states) == 1
        assert states[0]["doc_id"] == "policies/policy_data_retention_2026.md"
        assert states[0]["status"] == "synced"

        trigger = client.post("/api/v1/sync/trigger")
        assert trigger.status_code == 200
        assert trigger.json() == {
            "upserted": 2,
            "deleted": 1,
            "unchanged": 21,
            "failed": 0,
        }
        assert len(ingest_calls) == 1

        # Seed deleted doc so simulate-cdc exercises tombstone deletion + v2 upserts
        store.put_object_bytes(
            "incidents/INC-2026-063_schema_drift_checkout.md",
            b"# v1",
            "text/markdown",
        )
        sim_cdc = client.post("/api/v1/sync/simulate-cdc")
        assert sim_cdc.status_code == 200
        sim_body = sim_cdc.json()
        assert sim_body["upserted"] == 2
        assert sim_body["deleted"] == 1
        assert sim_body["changes"]["deleted"] == [
            "incidents/INC-2026-063_schema_drift_checkout.md"
        ]
        assert (
            "policies/policy_data_retention_2026.md"
            in sim_body["changes"]["upserted"]
        )
        assert (
            "180 days"
            in store.get_object_bytes("policies/policy_data_retention_2026.md").decode(
                "utf-8"
            )
        )

        eval_latest = client.get("/api/v1/eval/latest")
        assert eval_latest.status_code == 200
        assert len(eval_latest.json()) == 1
        assert eval_latest.json()[0]["search_mode"] == "hybrid_rerank"

        # Before Task 9 creates eval/run_eval.py, /api/v1/eval/run returns 501
        monkeypatch.setitem(sys.modules, "eval.run_eval", None)
        eval_missing = client.post("/api/v1/eval/run")
        assert eval_missing.status_code == 501

        # When eval.run_eval is present, /api/v1/eval/run passes live dependencies and returns 200
        fake_eval_mod = ModuleType("eval.run_eval")
        eval_calls: list[dict[str, Any]] = []

        def fake_run_both_modes(**kwargs: Any) -> dict[str, Any]:
            eval_calls.append(kwargs)
            return {"hybrid_rerank": {"recall_at_5": 0.95}}

        fake_eval_mod.run_both_modes = fake_run_both_modes  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "eval.run_eval", fake_eval_mod)
        eval_ok = client.post("/api/v1/eval/run")
        assert eval_ok.status_code == 200
        assert eval_ok.json()["results"] == {"hybrid_rerank": {"recall_at_5": 0.95}}
        assert eval_calls[0]["retriever"] is deps.retriever
        assert eval_calls[0]["generator"] is deps.generator
        assert eval_calls[0]["postgres"] is deps.postgres


def test_api_query_empty_chunks_refusal_invalid_feedback_and_degraded_health(
    tmp_path: Path,
):
    from rag_copilot.api.main import create_app

    deps, postgres, _, _, _ = _build_test_deps(tmp_path, chunks=[])
    with TestClient(create_app(deps=deps)) as client:
        resp = client.post(
            "/api/v1/query",
            json={
                "question": "Show executive compensation",
                "user_role": "analyst",
                "search_mode": "hybrid_rerank",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["chunks"] == []
        assert body["citations"] == []
        assert body["fallback_used"] is False
        assert "cannot answer" in body["answer"].lower()
        assert postgres.logged_queries[-1]["top_score"] is None

        bad_fb = client.post(
            "/api/v1/feedback",
            json={"trace_id": body["trace_id"], "feedback": 0},
        )
        assert bad_fb.status_code == 422

    class _DownQdrant:
        collection_name = "enterprise_rag"

        def _get_client(self):
            raise ConnectionError("qdrant down")

    deps.qdrant = _DownQdrant()  # type: ignore[assignment]
    with TestClient(create_app(deps=deps)) as client:
        degraded = client.get("/health")
        assert degraded.status_code == 200
        data = degraded.json()
        assert data["status"] == "degraded"
        assert data["services"]["postgres"] == "ok"
        assert data["services"]["minio"] == "ok"
        assert data["services"]["qdrant"].startswith("error:")


def test_api_query_logs_returns_recent_logs_and_validates_limit(tmp_path: Path):
    from rag_copilot.api.main import create_app

    deps, _, _, _, _ = _build_test_deps(tmp_path)
    with TestClient(create_app(deps=deps)) as client:
        first = client.post(
            "/api/v1/query",
            json={
                "question": "How is Net MRR computed?",
                "user_role": "analyst",
                "search_mode": "hybrid_rerank",
            },
        )
        assert first.status_code == 200
        first_trace = first.json()["trace_id"]

        second = client.post(
            "/api/v1/query",
            json={
                "question": "Fix ERR_BQ_403_SA_TOKEN",
                "user_role": "data_engineer",
                "search_mode": "vector_only",
            },
        )
        assert second.status_code == 200
        second_trace = second.json()["trace_id"]

        client.post("/api/v1/feedback", json={"trace_id": second_trace, "feedback": 1})

        logs_resp = client.get("/api/v1/query/logs")
        assert logs_resp.status_code == 200
        logs = logs_resp.json()
        assert len(logs) == 2
        assert logs[0]["trace_id"] == second_trace
        assert logs[0]["feedback"] == 1
        assert isinstance(logs[0]["created_at"], str)
        assert logs[1]["trace_id"] == first_trace

        limited_resp = client.get("/api/v1/query/logs", params={"limit": 1})
        assert limited_resp.status_code == 200
        assert len(limited_resp.json()) == 1

        invalid_resp = client.get("/api/v1/query/logs", params={"limit": 0})
        assert invalid_resp.status_code == 422


def test_api_query_chat_history_sanitization_unchanged_rewrite_and_managed_prefect_ingest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from rag_copilot.api.main import _run_ingest, create_app

    seen_prompts: list[str] = []
    rewrite_outputs = iter(
        [
            "What about fraud rows?",
            "How does fct_refunds_net_mrr handle bob@corp.com?\n",
            "   \n\t  ",
        ]
    )

    def handler(**kwargs: Any) -> Any:
        prompt = kwargs["contents"]
        seen_prompts.append(prompt)
        if "Rewrite the follow-up" in prompt:
            return SimpleNamespace(text=next(rewrite_outputs))
        return SimpleNamespace(text="Grounded answer [doc-1].")

    deps, postgres, retriever, _, _ = _build_test_deps(tmp_path)
    deps.generator = GroundedGenerator(api_key="test-key", client=_FakeGenAIClient(handler))

    with TestClient(create_app(deps=deps)) as client:
        # 1. History with None + PII is sanitized before rewrite; unchanged rewrite reports None
        resp_unchanged = client.post(
            "/api/v1/query",
            json={
                "question": "What about fraud rows?",
                "user_role": "analyst",
                "chat_history": [
                    {"role": "user", "content": None},
                    {"role": "user", "content": "Contact alice@corp.com with sk-secret123456"},
                ],
            },
        )
        assert resp_unchanged.status_code == 200
        assert resp_unchanged.json()["rewritten_question"] is None
        assert retriever.calls[-1]["question"] == "What about fraud rows?"
        assert postgres.logged_queries[-1]["rewritten_question"] is None
        rewrite_prompt = seen_prompts[0]
        assert "alice@corp.com" not in rewrite_prompt
        assert "sk-secret123456" not in rewrite_prompt
        assert "[REDACTED_EMAIL]" in rewrite_prompt
        assert "[REDACTED_KEY]" in rewrite_prompt

        # 2. Rewritten query itself is re-sanitized via sanitize_query
        resp_resanitized = client.post(
            "/api/v1/query",
            json={
                "question": "What about fraud rows?",
                "user_role": "analyst",
                "chat_history": [{"role": "user", "content": "Tell me about Net MRR"}],
            },
        )
        assert resp_resanitized.status_code == 200
        expected_clean = "How does fct_refunds_net_mrr handle [REDACTED_EMAIL]?"
        assert resp_resanitized.json()["rewritten_question"] == expected_clean
        assert retriever.calls[-1]["question"] == expected_clean

        # 3. Empty rewritten output falls back to sanitized_question and reports None
        resp_empty_rewrite = client.post(
            "/api/v1/query",
            json={
                "question": "What about fraud rows?",
                "user_role": "analyst",
                "chat_history": [{"role": "user", "content": "Tell me about Net MRR"}],
            },
        )
        assert resp_empty_rewrite.status_code == 200
        assert resp_empty_rewrite.json()["rewritten_question"] is None
        assert retriever.calls[-1]["question"] == "What about fraud rows?"

    # 4. _run_ingest calls config-only managed flow when Prefect is reachable
    deps.ingest_fn = None
    managed_calls: list[dict[str, Any]] = []
    monkeypatch.setattr("rag_copilot.api.main._is_prefect_reachable", lambda url: True)
    monkeypatch.setattr(
        "rag_copilot.pipelines.ingest_flow.trigger_incremental_ingest_flow",
        lambda **kwargs: managed_calls.append(kwargs)
        or {"upserted": 1, "deleted": 0, "unchanged": 23, "failed": 0},
    )
    ingest_result = _run_ingest(deps)
    assert ingest_result == {"upserted": 1, "deleted": 0, "unchanged": 23, "failed": 0}
    assert managed_calls == [
        {
            "chunk_max_chars": deps.settings.chunk_max_chars,
            "chunk_overlap_chars": deps.settings.chunk_overlap_chars,
        }
    ]

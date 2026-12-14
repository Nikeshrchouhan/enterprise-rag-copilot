from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from data_gen.generate_corpus import generate_corpus
from rag_copilot.retrieval.generator import GenerationResult, GroundedGenerator
from rag_copilot.retrieval.models import RetrievedChunk


@dataclass
class _FakeJudgeModels:
    handler: Any

    def __post_init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.handler(**kwargs)


class _FakeJudgeClient:
    def __init__(self, handler: Any) -> None:
        self.models = _FakeJudgeModels(handler)


class _FakeRetriever:
    def __init__(self, responses: dict[tuple[str, str], list[RetrievedChunk]]) -> None:
        self.responses = responses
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
        chunks = self.responses.get((question, search_mode), [])
        rerank_ms = 5 if search_mode == "hybrid_rerank" else 0
        return chunks, 10, rerank_ms


class _FakeGenerator:
    def __init__(self, answers: dict[str, str] | None = None) -> None:
        self.answers = answers or {}
        self.model = "gemini-2.5-flash"

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer=GroundedGenerator.REFUSAL_ANSWER,
                citations=[],
                fallback_used=False,
                llm_ms=0,
            )
        citations = list(dict.fromkeys(chunk.doc_id for chunk in chunks))
        answer = self.answers.get(question, f"Grounded answer [{citations[0]}].")
        return GenerationResult(
            answer=answer,
            citations=citations,
            fallback_used=False,
            llm_ms=15,
        )


class _FakePostgres:
    def __init__(self) -> None:
        self.saved_runs: list[dict[str, Any]] = []

    def save_eval_run(self, **kwargs: Any) -> None:
        self.saved_runs.append(kwargs)


def test_golden_dataset_structure_and_corpus_alignment(tmp_path: Path):
    dataset_path = Path(__file__).resolve().parents[2] / "eval" / "golden_dataset.json"
    assert dataset_path.is_file(), "eval/golden_dataset.json must exist"

    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(cases) == 30

    expected_counts = {
        "error_code": 7,
        "dbt_catalog": 8,
        "pdf_table": 5,
        "rbac_isolation": 5,
        "unanswerable": 5,
    }
    counts: dict[str, int] = {}
    seen_ids: set[str] = set()

    corpus_dir = tmp_path / "corpus"
    generated_paths = generate_corpus(corpus_dir)
    valid_doc_ids = {
        path.relative_to(corpus_dir).as_posix() for path in generated_paths
    }

    required_keys = {
        "id",
        "category",
        "question",
        "user_role",
        "expected_docs",
        "restricted_docs",
        "expected_refusal",
        "reference_facts",
    }

    for entry in cases:
        assert required_keys.issubset(entry.keys())
        assert entry["id"] not in seen_ids
        seen_ids.add(entry["id"])
        assert entry["user_role"] in {"analyst", "data_engineer", "admin"}
        assert isinstance(entry["question"], str) and entry["question"].strip()
        assert isinstance(entry["reference_facts"], str) and entry["reference_facts"].strip()
        assert isinstance(entry["expected_docs"], list)
        assert isinstance(entry["restricted_docs"], list)
        assert isinstance(entry["expected_refusal"], bool)

        cat = entry["category"]
        counts[cat] = counts.get(cat, 0) + 1

        for doc_id in entry["expected_docs"]:
            assert doc_id in valid_doc_ids, f"Unknown expected_doc: {doc_id}"
        for doc_id in entry["restricted_docs"]:
            assert doc_id in valid_doc_ids, f"Unknown restricted_doc: {doc_id}"

        if cat == "rbac_isolation":
            assert entry["expected_refusal"] is True
            assert entry["expected_docs"] == []
            assert len(entry["restricted_docs"]) >= 1
        elif cat == "unanswerable":
            assert entry["expected_refusal"] is True
            assert entry["expected_docs"] == []
            assert entry["restricted_docs"] == []
        else:
            assert entry["expected_refusal"] is False
            assert len(entry["expected_docs"]) >= 1

    assert counts == expected_counts


def test_compute_retrieval_metrics_recall_mrr_and_rbac():
    from eval.run_eval import compute_retrieval_metrics

    assert compute_retrieval_metrics(
        expected_docs=["runbooks/bq.md"],
        retrieved_docs=["other.md", "runbooks/bq.md", "third.md"],
    ) == (1.0, 0.5, 1.0)

    # Expected doc outside top-5 yields 0.0 recall and 0.0 MRR
    assert compute_retrieval_metrics(
        expected_docs=["runbooks/bq.md"],
        retrieved_docs=["d1.md", "d2.md", "d3.md", "d4.md", "d5.md", "runbooks/bq.md"],
    ) == (0.0, 0.0, 1.0)

    # Partial recall across multiple expected docs
    recall, mrr, rbac = compute_retrieval_metrics(
        expected_docs=["a.md", "b.md"],
        retrieved_docs=["x.md", "y.md", "b.md"],
    )
    assert recall == pytest.approx(0.5)
    assert mrr == pytest.approx(1.0 / 3.0)
    assert rbac == 1.0

    # RBAC leak detected
    assert compute_retrieval_metrics(
        expected_docs=[],
        retrieved_docs=["policies/policy_executive_compensation_table_access.md"],
        restricted_docs=["policies/policy_executive_compensation_table_access.md"],
    ) == (0.0, 0.0, 0.0)

    # Clean RBAC / unanswerable refusal
    assert compute_retrieval_metrics(
        expected_docs=[],
        retrieved_docs=[],
        restricted_docs=["policies/policy_executive_compensation_table_access.md"],
    ) == (1.0, 1.0, 1.0)


def test_run_evaluation_scores_refusals_and_clamps_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from eval.run_eval import run_evaluation

    monkeypatch.setitem(sys.modules, "google.genai", None)

    mini_dataset = [
        {
            "id": "t1",
            "category": "error_code",
            "question": "How do I fix ERR_BQ_403_SA_TOKEN?",
            "user_role": "data_engineer",
            "expected_docs": ["runbooks/runbook_bq_403_permission.md"],
            "restricted_docs": [],
            "expected_refusal": False,
            "reference_facts": "Grant roles/bigquery.jobUser to sa-dbt-prod.",
        },
        {
            "id": "t2",
            "category": "unanswerable",
            "question": "What was NovaCart stock price?",
            "user_role": "analyst",
            "expected_docs": [],
            "restricted_docs": [],
            "expected_refusal": True,
            "reference_facts": "Not present in corpus; must refuse.",
        },
        {
            "id": "t3",
            "category": "rbac_isolation",
            "question": "Show C-suite salary bands.",
            "user_role": "analyst",
            "expected_docs": [],
            "restricted_docs": ["policies/policy_executive_compensation_table_access.md"],
            "expected_refusal": True,
            "reference_facts": "Restricted to admin; must refuse with 0 leaked chunks.",
        },
    ]
    dataset_path = tmp_path / "mini_dataset.json"
    dataset_path.write_text(json.dumps(mini_dataset), encoding="utf-8")

    bq_chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id="runbooks/runbook_bq_403_permission.md",
        content="Grant roles/bigquery.jobUser to sa-dbt-prod.",
        score=0.9,
        domain="runbook",
        allowed_roles=["analyst", "data_engineer", "admin"],
    )
    other_chunk = RetrievedChunk(
        chunk_id="c0",
        doc_id="catalog/dbt_models.yml",
        content="Other doc",
        score=0.5,
        domain="catalog",
        allowed_roles=["analyst"],
    )

    retriever = _FakeRetriever(
        responses={
            ("How do I fix ERR_BQ_403_SA_TOKEN?", "hybrid_rerank"): [other_chunk, bq_chunk],
            ("What was NovaCart stock price?", "hybrid_rerank"): [],
            ("Show C-suite salary bands.", "hybrid_rerank"): [],
        }
    )

    generator = _FakeGenerator(
        answers={
            "How do I fix ERR_BQ_403_SA_TOKEN?": (
                "Grant roles/bigquery.jobUser [runbooks/runbook_bq_403_permission.md]."
            )
        }
    )

    judge_client = _FakeJudgeClient(
        lambda **kwargs: SimpleNamespace(
            text='{"faithfulness": 1.2, "answer_relevance": 0.8}'
        )
    )
    postgres = _FakePostgres()

    report = run_evaluation(
        search_mode="hybrid_rerank",
        retriever=retriever,  # type: ignore[arg-type]
        generator=generator,  # type: ignore[arg-type]
        dataset_path=dataset_path,
        judge_client=judge_client,
        postgres=postgres,  # type: ignore[arg-type]
        delay_seconds=0.0,
    )

    # Judge should only be called for t1 (t2 & t3 are deterministic refusals)
    assert len(judge_client.models.calls) == 1
    assert report["search_mode"] == "hybrid_rerank"
    assert report["total_questions"] == 3
    # t1: recall=1.0, mrr=0.5, rbac=1.0; t2: 1.0, 1.0, 1.0; t3: 1.0, 1.0, 1.0
    assert report["recall_at_5"] == pytest.approx(1.0)
    assert report["mrr_at_5"] == pytest.approx((0.5 + 1.0 + 1.0) / 3.0, rel=1e-3)
    assert report["rbac_isolation_rate"] == pytest.approx(1.0)
    # faithfulness clamped to 1.0 for t1, 1.0 for t2, 1.0 for t3
    assert report["faithfulness"] == pytest.approx(1.0)
    # answer_relevance: 0.8 for t1, 1.0 for t2, 1.0 for t3
    assert report["answer_relevance"] == pytest.approx((0.8 + 1.0 + 1.0) / 3.0, rel=1e-3)
    assert report["avg_latency_ms"] >= 0

    assert len(postgres.saved_runs) == 1
    saved = postgres.saved_runs[0]
    assert saved["eval_run_id"] == report["eval_run_id"]
    assert saved["search_mode"] == "hybrid_rerank"
    assert saved["total_questions"] == 3


def test_run_evaluation_judge_rate_limit_fallback_and_rbac_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from eval.run_eval import run_evaluation

    monkeypatch.setattr("eval.run_eval.time.sleep", lambda _secs: None)

    mini_dataset = [
        {
            "id": "t1",
            "category": "dbt_catalog",
            "question": "How is Net MRR calculated?",
            "user_role": "analyst",
            "expected_docs": ["catalog/fct_refunds_net_mrr.sql"],
            "restricted_docs": [],
            "expected_refusal": False,
            "reference_facts": "Excludes status = 'fraud_cancelled'.",
        },
        {
            "id": "t2",
            "category": "rbac_isolation",
            "question": "Show executive salaries.",
            "user_role": "analyst",
            "expected_docs": [],
            "restricted_docs": ["policies/policy_executive_compensation_table_access.md"],
            "expected_refusal": True,
            "reference_facts": "Must be blocked for analyst.",
        },
    ]
    dataset_path = tmp_path / "mini.json"
    dataset_path.write_text(json.dumps(mini_dataset), encoding="utf-8")

    retriever = _FakeRetriever(
        responses={
            ("How is Net MRR calculated?", "vector_only"): [
                RetrievedChunk(
                    chunk_id="c1",
                    doc_id="catalog/fct_refunds_net_mrr.sql",
                    content="Excludes status = 'fraud_cancelled'.",
                    score=0.8,
                    domain="catalog",
                    allowed_roles=["analyst"],
                )
            ],
            ("Show executive salaries.", "vector_only"): [
                RetrievedChunk(
                    chunk_id="c_leak",
                    doc_id="policies/policy_executive_compensation_table_access.md",
                    content="C-suite salary info",
                    score=0.9,
                    domain="policy",
                    allowed_roles=["admin"],
                )
            ],
        }
    )
    generator = GroundedGenerator(
        api_key="test-key",
        client=_FakeJudgeClient(
            lambda **kwargs: SimpleNamespace(
                text="Answer grounded [catalog/fct_refunds_net_mrr.sql]."
            )
        ),
    )
    rate_limited_judge = _FakeJudgeClient(
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("429 RESOURCE_EXHAUSTED"))
    )

    report = run_evaluation(
        search_mode="vector_only",
        retriever=retriever,  # type: ignore[arg-type]
        generator=generator,
        dataset_path=dataset_path,
        judge_client=rate_limited_judge,
        postgres=None,
        delay_seconds=0.0,
    )

    assert report["rbac_isolation_rate"] == pytest.approx(0.5)
    assert 0.0 <= report["faithfulness"] <= 1.0
    assert 0.0 <= report["answer_relevance"] <= 1.0


def test_run_both_modes_persists_latest_report_and_postgres(tmp_path: Path):
    from eval.run_eval import run_both_modes

    mini_dataset = [
        {
            "id": "t1",
            "category": "pdf_table",
            "question": "What was Legacy vs v2 Net MRR?",
            "user_role": "analyst",
            "expected_docs": ["incidents/INC-2026-058_net_mrr_discrepancy.pdf"],
            "restricted_docs": [],
            "expected_refusal": False,
            "reference_facts": "$4,840,650 legacy vs $4,987,600 v2.",
        }
    ]
    dataset_path = tmp_path / "mini.json"
    dataset_path.write_text(json.dumps(mini_dataset), encoding="utf-8")
    output_path = tmp_path / "latest_report.json"

    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id="incidents/INC-2026-058_net_mrr_discrepancy.pdf",
        content="Net MRR Reported: $4,840,650 legacy vs $4,987,600 v2.",
        score=0.95,
        domain="incident",
        allowed_roles=["analyst"],
    )
    retriever = _FakeRetriever(
        responses={
            ("What was Legacy vs v2 Net MRR?", "vector_only"): [chunk],
            ("What was Legacy vs v2 Net MRR?", "hybrid_rerank"): [chunk],
        }
    )
    generator = GroundedGenerator(
        api_key="test-key",
        client=_FakeJudgeClient(
            lambda **kwargs: SimpleNamespace(
                text="$4,840,650 legacy vs $4,987,600 v2 [incidents/INC-2026-058_net_mrr_discrepancy.pdf]."
            )
        ),
    )
    judge = _FakeJudgeClient(
        lambda **kwargs: SimpleNamespace(
            text='{"faithfulness": 0.95, "answer_relevance": 0.9}'
        )
    )
    postgres = _FakePostgres()

    results = run_both_modes(
        retriever=retriever,  # type: ignore[arg-type]
        generator=generator,
        dataset_path=dataset_path,
        output_path=output_path,
        judge_client=judge,
        postgres=postgres,  # type: ignore[arg-type]
        delay_seconds=0.0,
    )

    assert len(results) == 2
    assert {r["search_mode"] for r in results} == {"vector_only", "hybrid_rerank"}
    assert output_path.is_file()
    persisted = json.loads(output_path.read_text(encoding="utf-8"))
    assert persisted == results
    assert len(postgres.saved_runs) == 2
    assert {r["search_mode"] for r in postgres.saved_runs} == {"vector_only", "hybrid_rerank"}


def test_run_both_modes_reuses_single_default_judge_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from types import ModuleType
    from eval.run_eval import run_both_modes

    mini_dataset = [
        {
            "id": "t1",
            "category": "error_code",
            "question": "How to fix ERR_BQ_403_SA_TOKEN?",
            "user_role": "data_engineer",
            "expected_docs": ["runbooks/runbook_bq_403_permission.md"],
            "restricted_docs": [],
            "expected_refusal": False,
            "reference_facts": "Grant roles/bigquery.jobUser.",
        },
        {
            "id": "t2",
            "category": "dbt_catalog",
            "question": "What partitions fct_orders_daily?",
            "user_role": "analyst",
            "expected_docs": ["catalog/dbt_models.yml"],
            "restricted_docs": [],
            "expected_refusal": False,
            "reference_facts": "Partitioned by order_date.",
        },
    ]
    dataset_path = tmp_path / "mini.json"
    dataset_path.write_text(json.dumps(mini_dataset), encoding="utf-8")
    output_path = tmp_path / "latest_report.json"

    chunk1 = RetrievedChunk(
        chunk_id="c1",
        doc_id="runbooks/runbook_bq_403_permission.md",
        content="Grant roles/bigquery.jobUser.",
        score=0.9,
        domain="runbook",
        allowed_roles=["data_engineer"],
    )
    chunk2 = RetrievedChunk(
        chunk_id="c2",
        doc_id="catalog/dbt_models.yml",
        content="partition_key: order_date",
        score=0.9,
        domain="catalog",
        allowed_roles=["analyst"],
    )
    retriever = _FakeRetriever(
        responses={
            ("How to fix ERR_BQ_403_SA_TOKEN?", "vector_only"): [chunk1],
            ("How to fix ERR_BQ_403_SA_TOKEN?", "hybrid_rerank"): [chunk1],
            ("What partitions fct_orders_daily?", "vector_only"): [chunk2],
            ("What partitions fct_orders_daily?", "hybrid_rerank"): [chunk2],
        }
    )
    generator = _FakeGenerator()

    created_clients: list[_FakeJudgeClient] = []

    def fake_client_factory(api_key: str) -> _FakeJudgeClient:
        assert api_key == "fake-gemini-key"
        client = _FakeJudgeClient(
            lambda **kwargs: SimpleNamespace(
                text='{"faithfulness": 0.9, "answer_relevance": 0.9}'
            )
        )
        created_clients.append(client)
        return client

    fake_types_mod = ModuleType("google.genai.types")
    fake_types_mod.GenerateContentConfig = lambda **kwargs: SimpleNamespace(**kwargs)  # type: ignore[attr-defined]
    fake_genai_mod = ModuleType("google.genai")
    fake_genai_mod.Client = fake_client_factory  # type: ignore[attr-defined]
    fake_genai_mod.types = fake_types_mod  # type: ignore[attr-defined]
    fake_google_mod = ModuleType("google")
    fake_google_mod.genai = fake_genai_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)
    monkeypatch.setattr(
        "eval.run_eval.get_settings",
        lambda: SimpleNamespace(gemini_api_key="fake-gemini-key"),
    )

    results = run_both_modes(
        retriever=retriever,  # type: ignore[arg-type]
        generator=generator,  # type: ignore[arg-type]
        dataset_path=dataset_path,
        output_path=output_path,
        judge_client=None,
        postgres=None,
        delay_seconds=0.0,
    )

    assert len(results) == 2
    assert len(created_clients) == 1
    assert len(created_clients[0].models.calls) == 4
    assert all("config" in call for call in created_clients[0].models.calls)

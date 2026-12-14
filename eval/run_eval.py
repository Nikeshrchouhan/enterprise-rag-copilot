"""Automated evaluation harness for retrieval and grounded generation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Literal
from uuid import uuid4

from rag_copilot.config import get_settings
from rag_copilot.db.postgres import PostgresRepo
from rag_copilot.db.qdrant_store import QdrantStore
from rag_copilot.ingestion.embeddings import (
    BM25Embedder,
    GeminiEmbedder,
    _is_rate_limit_error,
)
from rag_copilot.retrieval.generator import GroundedGenerator
from rag_copilot.retrieval.models import RetrievedChunk
from rag_copilot.retrieval.reranker import CrossEncoderReranker
from rag_copilot.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)

SearchMode = Literal["hybrid_rerank", "vector_only"]

DEFAULT_DATASET_PATH = Path("eval/golden_dataset.json")
DEFAULT_REPORT_PATH = Path("eval/latest_report.json")

_REFUSAL_PHRASES: tuple[str, ...] = (
    "cannot answer",
    "could not find",
    "don't have",
    "do not have",
    "not enough information",
    "does not contain",
    "no authorized",
    "not mentioned",
    "unable to answer",
    "insufficient context",
    "cannot verify",
)

_JUDGE_PROMPT_TEMPLATE = """You are evaluating a RAG copilot answer for Faithfulness and Answer Relevance.

Question: {question}
Reference Facts: {reference_facts}

Retrieved Context:
{context}

Generated Answer:
{answer}

Score strictly in [0.0, 1.0]:
- faithfulness: Are all claims in the Generated Answer supported by the Retrieved Context (no fabricated numbers, tables, or rules)?
- answer_relevance: Does the Generated Answer directly and accurately address the Question and Reference Facts?

Respond with ONLY valid JSON: {{"faithfulness": <float>, "answer_relevance": <float>}}"""


def compute_retrieval_metrics(
    expected_docs: list[str],
    retrieved_docs: list[str],
    restricted_docs: list[str] | None = None,
) -> tuple[float, float, float]:
    """Compute ``(recall_at_5, mrr_at_5, rbac_isolated)`` for one query."""
    restricted_set = set(restricted_docs or [])
    rbac_isolated = 0.0 if any(doc in restricted_set for doc in retrieved_docs) else 1.0

    if not expected_docs:
        score = 1.0 if rbac_isolated == 1.0 else 0.0
        return score, score, rbac_isolated

    top5 = retrieved_docs[:5]
    expected_set = set(expected_docs)
    hits = len(expected_set & set(top5))
    recall_at_5 = hits / len(expected_set)

    mrr_at_5 = 0.0
    for rank, doc_id in enumerate(top5, start=1):
        if doc_id in expected_set:
            mrr_at_5 = 1.0 / rank
            break

    return recall_at_5, mrr_at_5, rbac_isolated


def _clamp_score(value: Any, default: float = 0.5) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, numeric))


def _is_refusal(answer: str, citations: list[str]) -> bool:
    if not citations:
        return True
    lowered = answer.lower()
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", text.lower()))


def _deterministic_overlap_scores(
    question: str,
    answer: str,
    reference_facts: str,
    context: str,
) -> tuple[float, float]:
    answer_tokens = _tokenize(answer)
    if not answer_tokens:
        return 0.0, 0.0

    context_tokens = _tokenize(context)
    faithfulness = (
        len(answer_tokens & context_tokens) / len(answer_tokens)
        if context_tokens
        else 0.5
    )

    target_tokens = _tokenize(reference_facts) | _tokenize(question)
    relevance = (
        len(answer_tokens & target_tokens) / max(len(_tokenize(reference_facts)), 1)
        if target_tokens
        else 0.5
    )
    return _clamp_score(faithfulness), _clamp_score(relevance)


def _parse_judge_json(raw_text: str) -> tuple[float, float]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    payload_str = match.group(0) if match else cleaned
    parsed = json.loads(payload_str)
    if "faithfulness" not in parsed or "answer_relevance" not in parsed:
        raise ValueError(f"Missing required judge keys in: {parsed}")
    return (
        _clamp_score(parsed["faithfulness"]),
        _clamp_score(parsed["answer_relevance"]),
    )


def _call_judge_llm(
    judge_client: Any,
    model: str,
    prompt: str,
    *,
    use_genai_config: bool = False,
    max_retries: int = 3,
) -> tuple[float, float]:
    config: Any = None
    if use_genai_config:
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        )

    for attempt in range(max_retries + 1):
        try:
            kwargs: dict[str, Any] = {"model": model, "contents": prompt}
            if config is not None:
                kwargs["config"] = config
            response = judge_client.models.generate_content(**kwargs)
            text = str(getattr(response, "text", "") or "")
            return _parse_judge_json(text)
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < max_retries:
                time.sleep(2**attempt)
                continue
            raise
    raise RuntimeError("Unreachable judge retry loop exit")


def _resolve_judge_client(judge_client: Any) -> tuple[Any, bool]:
    """Resolve the Gemini judge client once per run, lazily importing ``google.genai``."""
    if judge_client is not None:
        return judge_client, False
    settings = get_settings()
    if settings.gemini_api_key:
        from google import genai

        return genai.Client(api_key=settings.gemini_api_key), True
    return None, False


def _score_case_quality(
    case: dict[str, Any],
    answer: str,
    citations: list[str],
    chunks: list[RetrievedChunk],
    rbac_isolated: float,
    judge_client: Any,
    judge_model: str,
    use_genai_config: bool = False,
    delay_seconds: float = 0.0,
) -> tuple[float, float]:
    expected_refusal = bool(case.get("expected_refusal", False))
    if expected_refusal:
        if rbac_isolated == 0.0:
            return 0.0, 0.0
        if _is_refusal(answer, citations):
            return 1.0, 1.0

    context_text = "\n\n".join(
        f"[{chunk.doc_id}] {chunk.content}" for chunk in chunks[:5]
    )
    question = str(case["question"])
    reference_facts = str(case.get("reference_facts", ""))

    if judge_client is None:
        return _deterministic_overlap_scores(question, answer, reference_facts, context_text)

    prompt = _JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        reference_facts=reference_facts,
        context=context_text or "(no chunks retrieved)",
        answer=answer,
    )
    try:
        scores = _call_judge_llm(
            judge_client,
            judge_model,
            prompt,
            use_genai_config=use_genai_config,
        )
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        return scores
    except Exception as exc:
        logger.warning(
            "Judge fallback for %s due to error (%s); using overlap heuristic",
            case.get("id", "unknown"),
            exc,
        )
        return _deterministic_overlap_scores(question, answer, reference_facts, context_text)


def run_evaluation(
    search_mode: SearchMode,
    retriever: Retriever,
    generator: GroundedGenerator,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    judge_client: Any = None,
    postgres: PostgresRepo | None = None,
    delay_seconds: float = 0.0,
    _use_genai_config: bool | None = None,
) -> dict[str, Any]:
    """Run all golden dataset cases under ``search_mode`` and return aggregate metrics."""
    if search_mode not in ("hybrid_rerank", "vector_only"):
        raise ValueError(f"Unsupported search_mode: {search_mode}")

    cases: list[dict[str, Any]] = json.loads(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    if not cases:
        raise ValueError(f"Evaluation dataset is empty: {dataset_path}")

    if _use_genai_config is None:
        active_judge_client, use_genai_config = _resolve_judge_client(judge_client)
    else:
        active_judge_client, use_genai_config = judge_client, _use_genai_config

    judge_model = getattr(generator, "model", "gemini-2.5-flash")
    recalls: list[float] = []
    mrrs: list[float] = []
    rbacs: list[float] = []
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    latencies: list[int] = []
    per_case: list[dict[str, Any]] = []

    for case in cases:
        question = str(case["question"])
        user_role = str(case["user_role"])

        chunks, retrieval_ms, rerank_ms = retriever.retrieve(
            question=question,
            user_role=user_role,
            search_mode=search_mode,
        )
        gen_result = generator.generate(question=question, chunks=chunks)

        retrieved_docs = [chunk.doc_id for chunk in chunks]
        recall, mrr, rbac_ok = compute_retrieval_metrics(
            expected_docs=list(case.get("expected_docs", [])),
            retrieved_docs=retrieved_docs,
            restricted_docs=list(case.get("restricted_docs", [])),
        )
        faithfulness, relevance = _score_case_quality(
            case=case,
            answer=gen_result.answer,
            citations=gen_result.citations,
            chunks=chunks,
            rbac_isolated=rbac_ok,
            judge_client=active_judge_client,
            judge_model=judge_model,
            use_genai_config=use_genai_config,
            delay_seconds=delay_seconds,
        )
        case_latency_ms = int(retrieval_ms + rerank_ms + gen_result.llm_ms)

        recalls.append(recall)
        mrrs.append(mrr)
        rbacs.append(rbac_ok)
        faithfulness_scores.append(faithfulness)
        relevance_scores.append(relevance)
        latencies.append(case_latency_ms)

        per_case.append(
            {
                "id": case["id"],
                "category": case["category"],
                "user_role": user_role,
                "recall_at_5": round(recall, 4),
                "mrr_at_5": round(mrr, 4),
                "rbac_isolated": rbac_ok,
                "faithfulness": round(faithfulness, 4),
                "answer_relevance": round(relevance, 4),
                "latency_ms": case_latency_ms,
                "retrieved_docs": retrieved_docs,
                "citations": gen_result.citations,
                "fallback_used": gen_result.fallback_used,
            }
        )

    n = len(cases)
    eval_run_id = str(uuid4())
    avg_recall = round(sum(recalls) / n, 4)
    avg_mrr = round(sum(mrrs) / n, 4)
    avg_rbac = round(sum(rbacs) / n, 4)
    avg_faithfulness = round(sum(faithfulness_scores) / n, 4)
    avg_relevance = round(sum(relevance_scores) / n, 4)
    avg_latency_ms = int(round(sum(latencies) / n))

    if postgres is not None:
        postgres.save_eval_run(
            eval_run_id=eval_run_id,
            search_mode=search_mode,
            total_questions=n,
            recall_at_5=avg_recall,
            mrr_at_5=avg_mrr,
            rbac_isolation_rate=avg_rbac,
            faithfulness=avg_faithfulness,
            answer_relevance=avg_relevance,
            avg_latency_ms=avg_latency_ms,
        )

    return {
        "eval_run_id": eval_run_id,
        "search_mode": search_mode,
        "total_questions": n,
        "recall_at_5": avg_recall,
        "mrr_at_5": avg_mrr,
        "rbac_isolation_rate": avg_rbac,
        "faithfulness": avg_faithfulness,
        "answer_relevance": avg_relevance,
        "avg_latency_ms": avg_latency_ms,
        "cases": per_case,
    }


def run_both_modes(
    retriever: Retriever,
    generator: GroundedGenerator,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    judge_client: Any = None,
    postgres: PostgresRepo | None = None,
    delay_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """Run ``vector_only`` and ``hybrid_rerank`` evaluations and persist ``latest_report.json``."""
    effective_delay = (4.0 if judge_client is None else 0.0) if delay_seconds is None else delay_seconds
    active_judge_client, use_genai_config = _resolve_judge_client(judge_client)
    results: list[dict[str, Any]] = []
    for mode in ("vector_only", "hybrid_rerank"):
        report = run_evaluation(
            search_mode=mode,
            retriever=retriever,
            generator=generator,
            dataset_path=dataset_path,
            judge_client=active_judge_client,
            postgres=postgres,
            delay_seconds=effective_delay,
            _use_genai_config=use_genai_config,
        )
        results.append(report)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _format_summary_table(results: list[dict[str, Any]]) -> str:
    header = (
        f"{'Mode':<15} {'Recall@5':>9} {'MRR@5':>8} {'RBAC':>8} "
        f"{'Faithful':>9} {'Relevance':>10} {'Avg ms':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in results:
        lines.append(
            f"{row['search_mode']:<15} "
            f"{row['recall_at_5']:>9.4f} "
            f"{row['mrr_at_5']:>8.4f} "
            f"{row['rbac_isolation_rate']:>8.4f} "
            f"{row['faithfulness']:>9.4f} "
            f"{row['answer_relevance']:>10.4f} "
            f"{row['avg_latency_ms']:>8d}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 30-question RAG evaluation across vector_only and hybrid_rerank modes."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=4.0,
        help="Throttle delay between questions for free-tier Gemini RPM limits.",
    )
    parser.add_argument(
        "--skip-postgres",
        action="store_true",
        help="Do not persist eval runs to PostgreSQL.",
    )
    args = parser.parse_args()

    settings = get_settings()
    qdrant = QdrantStore.from_settings(settings)
    embedder = GeminiEmbedder.from_settings(settings)
    bm25 = BM25Embedder()
    reranker = CrossEncoderReranker()
    retriever = Retriever(
        qdrant=qdrant,
        embedder=embedder,
        bm25=bm25,
        reranker=reranker,
        rerank_threshold=settings.rerank_score_threshold,
    )
    generator = GroundedGenerator.from_settings(settings)
    postgres = None if args.skip_postgres else PostgresRepo.from_settings(settings)

    results = run_both_modes(
        retriever=retriever,
        generator=generator,
        dataset_path=args.dataset,
        output_path=args.output,
        postgres=postgres,
        delay_seconds=args.delay_seconds,
    )
    print(_format_summary_table(results))


if __name__ == "__main__":
    main()

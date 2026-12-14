"""FastAPI application and route handlers for the Enterprise RAG Copilot."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import time
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request
import httpx
from pydantic import BaseModel, Field

from rag_copilot.config import Settings, get_settings
from rag_copilot.db.postgres import DocSyncRecord, PostgresRepo
from rag_copilot.db.qdrant_store import QdrantStore
from rag_copilot.ingestion.embeddings import BM25Embedder, GeminiEmbedder
from rag_copilot.retrieval.generator import GroundedGenerator
from rag_copilot.retrieval.reranker import CrossEncoderReranker
from rag_copilot.retrieval.retriever import Retriever
from rag_copilot.retrieval.sanitizer import sanitize_chat_history, sanitize_query
from rag_copilot.storage.base import ObjectStorePort
from rag_copilot.storage.minio_store import MinIOStore

logger = logging.getLogger(__name__)


@dataclass
class AppDependencies:
    """Container of service dependencies injected into FastAPI app state."""

    settings: Settings
    store: ObjectStorePort
    postgres: PostgresRepo
    qdrant: QdrantStore
    embedder: GeminiEmbedder
    bm25: BM25Embedder
    reranker: CrossEncoderReranker
    retriever: Retriever
    generator: GroundedGenerator
    corpus_dir: Path = Path("sample_corpus")
    ingest_fn: Callable[..., dict[str, int]] | None = None


class QueryRequest(BaseModel):
    """Request body for ``POST /api/v1/query``."""

    question: str
    user_role: Literal["analyst", "data_engineer", "admin"]
    domain: str | None = None
    search_mode: Literal["hybrid_rerank", "vector_only"] = "hybrid_rerank"
    chat_history: list[dict[str, str | None]] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    """Request body for ``POST /api/v1/feedback``."""

    trace_id: str
    feedback: Literal[-1, 1]


def _build_live_dependencies(settings: Settings) -> AppDependencies:
    store = MinIOStore.from_settings(settings)
    postgres = PostgresRepo.from_settings(settings)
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
    return AppDependencies(
        settings=settings,
        store=store,
        postgres=postgres,
        qdrant=qdrant,
        embedder=embedder,
        bm25=bm25,
        reranker=reranker,
        retriever=retriever,
        generator=generator,
    )


def _get_deps(request: Request) -> AppDependencies:
    deps: AppDependencies | None = getattr(request.app.state, "deps", None)
    if deps is None:
        raise HTTPException(status_code=503, detail="Application dependencies are not initialized")
    return deps


def _check_postgres(postgres: PostgresRepo) -> str:
    try:
        if hasattr(postgres, "_fetch_dicts"):
            postgres._fetch_dicts("SELECT 1", ())
        else:
            postgres.get_sync_states()
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _check_qdrant(qdrant: QdrantStore) -> str:
    try:
        client = qdrant._get_client()
        client.collection_exists(qdrant.collection_name)
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _check_minio(store: ObjectStorePort) -> str:
    try:
        if hasattr(store, "_get_client"):
            store._get_client().bucket_exists(getattr(store, "bucket", "enterprise-docs"))
        else:
            store.list_objects()
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _is_prefect_reachable(prefect_api_url: str) -> bool:
    if not prefect_api_url:
        return False
    try:
        resp = httpx.get(f"{prefect_api_url.rstrip('/')}/health", timeout=1.0)
        return resp.status_code < 400
    except Exception:
        return False


def _run_ingest(deps: AppDependencies) -> dict[str, int]:
    kwargs: dict[str, Any] = {
        "store": deps.store,
        "postgres": deps.postgres,
        "qdrant": deps.qdrant,
        "embedder": deps.embedder,
        "bm25": deps.bm25,
        "chunk_max_chars": deps.settings.chunk_max_chars,
        "chunk_overlap_chars": deps.settings.chunk_overlap_chars,
    }
    if deps.ingest_fn is not None:
        return deps.ingest_fn(**kwargs)
    from rag_copilot.pipelines.ingest_flow import (
        run_incremental_ingest,
        trigger_incremental_ingest_flow,
    )

    if _is_prefect_reachable(deps.settings.prefect_api_url):
        return trigger_incremental_ingest_flow(
            chunk_max_chars=deps.settings.chunk_max_chars,
            chunk_overlap_chars=deps.settings.chunk_overlap_chars,
        )
    return run_incremental_ingest.fn(**kwargs)


def _serialize_sync_record(record: DocSyncRecord | dict[str, Any]) -> dict[str, Any]:
    data = dict(record) if isinstance(record, dict) else asdict(record)
    synced_at = data.get("last_synced_at")
    if synced_at is not None and hasattr(synced_at, "isoformat"):
        data["last_synced_at"] = synced_at.isoformat()
    return data


def _serialize_query_log(record: dict[str, Any]) -> dict[str, Any]:
    data = dict(record)
    if data.get("trace_id") is not None:
        data["trace_id"] = str(data["trace_id"])
    created_at = data.get("created_at")
    if created_at is not None and hasattr(created_at, "isoformat"):
        data["created_at"] = created_at.isoformat()
    return data


def create_app(deps: AppDependencies | None = None) -> FastAPI:
    """Create the FastAPI application, deferring live client setup until lifespan."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if getattr(application.state, "deps", None) is None:
            live_deps = _build_live_dependencies(get_settings())
            try:
                live_deps.postgres.ensure_schema()
            except Exception as exc:
                logger.warning("Could not ensure Postgres schema at startup: %s", exc)
            application.state.deps = live_deps
        yield

    application = FastAPI(
        title="Enterprise Data Catalog & Incident Copilot",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.deps = deps

    @application.get("/health")
    def health(request: Request) -> dict[str, Any]:
        current_deps = _get_deps(request)
        services = {
            "postgres": _check_postgres(current_deps.postgres),
            "qdrant": _check_qdrant(current_deps.qdrant),
            "minio": _check_minio(current_deps.store),
        }
        overall = "ok" if all(status == "ok" for status in services.values()) else "degraded"
        return {"status": overall, "services": services}

    @application.post("/api/v1/query")
    def query_copilot(payload: QueryRequest, request: Request) -> dict[str, Any]:
        current_deps = _get_deps(request)
        t_total_start = time.perf_counter()

        try:
            sanitized_question = sanitize_query(payload.question)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        sanitized_history = sanitize_chat_history(payload.chat_history)

        rewritten_question: str | None = None
        retrieval_question = sanitized_question
        if sanitized_history:
            candidate = current_deps.generator.rewrite_if_needed(
                sanitized_question,
                history=sanitized_history,
            )
            try:
                candidate_clean = sanitize_query(candidate)
            except ValueError:
                candidate_clean = sanitized_question
            if candidate_clean != sanitized_question:
                rewritten_question = candidate_clean
                retrieval_question = candidate_clean

        try:
            chunks, retrieval_ms, rerank_ms = current_deps.retriever.retrieve(
                question=retrieval_question,
                user_role=payload.user_role,
                search_mode=payload.search_mode,
                domain=payload.domain,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        gen_result = current_deps.generator.generate(
            question=retrieval_question,
            chunks=chunks,
        )
        total_ms = int((time.perf_counter() - t_total_start) * 1000)
        trace_id = str(uuid4())
        retrieved_doc_ids = [chunk.doc_id for chunk in chunks]
        top_score = chunks[0].score if chunks else None

        current_deps.postgres.log_query(
            trace_id=trace_id,
            question=sanitized_question,
            rewritten_question=rewritten_question,
            user_role=payload.user_role,
            search_mode=payload.search_mode,
            retrieved_doc_ids=retrieved_doc_ids,
            top_score=top_score,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            llm_ms=gen_result.llm_ms,
            total_ms=total_ms,
            fallback_used=gen_result.fallback_used,
        )

        return {
            "trace_id": trace_id,
            "answer": gen_result.answer,
            "citations": gen_result.citations,
            "chunks": [asdict(chunk) for chunk in chunks],
            "latency": {
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "llm_ms": gen_result.llm_ms,
                "total_ms": total_ms,
            },
            "fallback_used": gen_result.fallback_used,
            "rewritten_question": rewritten_question,
        }

    @application.post("/api/v1/feedback")
    def submit_feedback(payload: FeedbackRequest, request: Request) -> dict[str, Any]:
        current_deps = _get_deps(request)
        current_deps.postgres.update_feedback(
            trace_id=payload.trace_id,
            feedback=payload.feedback,
        )
        return {
            "status": "ok",
            "trace_id": payload.trace_id,
            "feedback": payload.feedback,
        }

    @application.get("/api/v1/query/logs")
    def get_query_logs(
        request: Request,
        limit: int = Query(default=20, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        current_deps = _get_deps(request)
        rows = current_deps.postgres.get_recent_query_logs(limit=limit)
        return [_serialize_query_log(row) for row in rows]

    @application.get("/api/v1/sync/state")
    def get_sync_state(request: Request) -> list[dict[str, Any]]:
        current_deps = _get_deps(request)
        raw_states = current_deps.postgres.get_sync_states()
        records = list(raw_states.values()) if isinstance(raw_states, dict) else list(raw_states)
        serialized = [_serialize_sync_record(rec) for rec in records]
        serialized.sort(key=lambda item: str(item.get("doc_id", "")))
        return serialized

    @application.post("/api/v1/sync/trigger")
    def trigger_sync(request: Request) -> dict[str, int]:
        current_deps = _get_deps(request)
        return _run_ingest(current_deps)

    @application.post("/api/v1/sync/simulate-cdc")
    def simulate_cdc(request: Request) -> dict[str, Any]:
        from data_gen.apply_cdc_demo import apply_cdc_demo_changes
        from data_gen.generate_corpus import generate_corpus

        current_deps = _get_deps(request)
        corpus_dir = Path(current_deps.corpus_dir)
        if not (corpus_dir / "v2_changes").is_dir():
            generate_corpus(corpus_dir)

        changes = apply_cdc_demo_changes(current_deps.store, corpus_dir)
        summary = _run_ingest(current_deps)
        return {"changes": changes, **summary}

    @application.get("/api/v1/eval/latest")
    def get_latest_eval(request: Request) -> list[dict[str, Any]]:
        current_deps = _get_deps(request)
        return current_deps.postgres.get_latest_eval_runs()

    @application.post("/api/v1/eval/run")
    def run_eval(request: Request) -> dict[str, Any]:
        try:
            from eval.run_eval import run_both_modes
        except ImportError as exc:
            raise HTTPException(
                status_code=501,
                detail="Evaluation runner (eval.run_eval) is not available yet.",
            ) from exc

        current_deps = _get_deps(request)
        results = run_both_modes(
            retriever=current_deps.retriever,
            generator=current_deps.generator,
            postgres=current_deps.postgres,
        )
        return {"status": "ok", "results": results}

    return application


app = create_app()

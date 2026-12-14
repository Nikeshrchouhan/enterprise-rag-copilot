"""PostgreSQL repository for CDC sync state, query telemetry, and evaluation runs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import UUID

try:
    import psycopg
except ImportError as exc:  # pragma: no cover - host missing libpq or blocked by OS policy
    _PSYCOPG_IMPORT_ERROR: ImportError | None = exc

    class _UnavailablePsycopg:
        """Deferred error proxy when native psycopg/libpq cannot load on host."""

        @staticmethod
        def connect(*args: Any, **kwargs: Any) -> Any:
            raise ImportError(
                "psycopg native driver is unavailable in this environment"
            ) from _PSYCOPG_IMPORT_ERROR

    psycopg = _UnavailablePsycopg()  # type: ignore[assignment]
else:
    _PSYCOPG_IMPORT_ERROR = None

if TYPE_CHECKING:
    from rag_copilot.config import Settings


@dataclass
class DocSyncRecord:
    """Synchronization record for a document tracked in ``doc_sync_state``."""

    doc_id: str
    domain: str
    doc_type: str
    content_hash: str
    status: str
    chunk_count: int
    allowed_roles: list[str]
    last_synced_at: datetime | None = None


class PostgresRepo:
    """Repository wrapping PostgreSQL tables for CDC, telemetry, and evaluations."""

    SCHEMA_SQL: ClassVar[str] = """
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
""".strip()

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    @classmethod
    def from_settings(cls, settings: Settings) -> PostgresRepo:
        """Construct a ``PostgresRepo`` from application ``Settings``."""
        return cls(dsn=settings.postgres_dsn)

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        """Open a context-managed psycopg connection that commits on clean exit."""
        with psycopg.connect(self.dsn) as conn:
            yield conn

    def _fetch_dicts(self, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        """Execute a parameterized SELECT query and return rows as dictionaries."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            if not cur.description:
                return []
            columns = [desc[0] for desc in cur.description]
            return [dict(zip(columns, row)) for row in cur.fetchall()]

    def ensure_schema(self) -> None:
        """Create required database tables if they do not exist."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(self.SCHEMA_SQL)

    def get_sync_states(self) -> dict[str, DocSyncRecord]:
        """Return all document sync records keyed by ``doc_id``."""
        sql = """
            SELECT doc_id, domain, doc_type, content_hash, status,
                   chunk_count, allowed_roles, last_synced_at
            FROM doc_sync_state
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
        return {
            row[0]: DocSyncRecord(
                doc_id=row[0],
                domain=row[1],
                doc_type=row[2],
                content_hash=row[3],
                status=row[4],
                chunk_count=row[5],
                allowed_roles=list(row[6]),
                last_synced_at=row[7],
            )
            for row in rows
        }

    def upsert_sync_state(self, record: DocSyncRecord) -> None:
        """Insert or update a document's CDC synchronization record."""
        sql = """
            INSERT INTO doc_sync_state (
                doc_id, domain, doc_type, content_hash,
                status, chunk_count, allowed_roles, last_synced_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, COALESCE(%s, NOW()))
            ON CONFLICT (doc_id) DO UPDATE SET
                domain = EXCLUDED.domain,
                doc_type = EXCLUDED.doc_type,
                content_hash = EXCLUDED.content_hash,
                status = EXCLUDED.status,
                chunk_count = EXCLUDED.chunk_count,
                allowed_roles = EXCLUDED.allowed_roles,
                last_synced_at = COALESCE(%s, NOW())
        """
        params = (
            record.doc_id,
            record.domain,
            record.doc_type,
            record.content_hash,
            record.status,
            record.chunk_count,
            record.allowed_roles,
            record.last_synced_at,
            record.last_synced_at,
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)

    def mark_deleted(self, doc_id: str) -> None:
        """Mark a document as tombstoned (deleted) with zero active chunks."""
        sql = """
            UPDATE doc_sync_state
            SET status = 'deleted',
                chunk_count = 0,
                last_synced_at = NOW()
            WHERE doc_id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (doc_id,))

    def log_query(
        self,
        trace_id: str | UUID,
        question: str,
        user_role: str,
        search_mode: str,
        retrieved_doc_ids: list[str],
        retrieval_ms: int,
        rerank_ms: int,
        llm_ms: int,
        total_ms: int,
        rewritten_question: str | None = None,
        top_score: float | None = None,
        fallback_used: bool = False,
        feedback: int | None = None,
    ) -> None:
        """Persist a RAG query telemetry record to ``query_logs``."""
        sql = """
            INSERT INTO query_logs (
                trace_id, question, rewritten_question, user_role, search_mode,
                retrieved_doc_ids, top_score, retrieval_ms, rerank_ms, llm_ms,
                total_ms, fallback_used, feedback
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        params = (
            str(trace_id),
            question,
            rewritten_question,
            user_role,
            search_mode,
            retrieved_doc_ids,
            top_score,
            retrieval_ms,
            rerank_ms,
            llm_ms,
            total_ms,
            fallback_used,
            feedback,
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)

    def update_feedback(self, trace_id: str | UUID, feedback: int) -> None:
        """Record user thumbs-up (1) or thumbs-down (-1) feedback on a query."""
        if feedback not in (-1, 1):
            raise ValueError(f"feedback must be -1 or 1, got {feedback}")
        sql = """
            UPDATE query_logs
            SET feedback = %s
            WHERE trace_id = %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (feedback, str(trace_id)))

    def save_eval_run(
        self,
        eval_run_id: str | UUID,
        search_mode: str,
        total_questions: int,
        recall_at_5: float,
        mrr_at_5: float,
        rbac_isolation_rate: float,
        faithfulness: float,
        answer_relevance: float,
        avg_latency_ms: int,
    ) -> None:
        """Persist aggregate metrics for an evaluation run to ``eval_runs``."""
        sql = """
            INSERT INTO eval_runs (
                eval_run_id, search_mode, total_questions, recall_at_5,
                mrr_at_5, rbac_isolation_rate, faithfulness,
                answer_relevance, avg_latency_ms
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        params = (
            str(eval_run_id),
            search_mode,
            total_questions,
            recall_at_5,
            mrr_at_5,
            rbac_isolation_rate,
            faithfulness,
            answer_relevance,
            avg_latency_ms,
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)

    def get_latest_eval_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Fetch recent evaluation runs ordered newest first."""
        sql = """
            SELECT eval_run_id::text, created_at, search_mode, total_questions,
                   recall_at_5, mrr_at_5, rbac_isolation_rate, faithfulness,
                   answer_relevance, avg_latency_ms
            FROM eval_runs
            ORDER BY created_at DESC
            LIMIT %s
        """
        return self._fetch_dicts(sql, (limit,))

    def get_recent_query_logs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Fetch recent query telemetry records ordered newest first."""
        sql = """
            SELECT trace_id::text, created_at, question, rewritten_question,
                   user_role, search_mode, retrieved_doc_ids, top_score,
                   retrieval_ms, rerank_ms, llm_ms, total_ms,
                   fallback_used, feedback
            FROM query_logs
            ORDER BY created_at DESC
            LIMIT %s
        """
        return self._fetch_dicts(sql, (limit,))

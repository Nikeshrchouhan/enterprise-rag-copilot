from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest

from rag_copilot.config import Settings
from rag_copilot.db.postgres import DocSyncRecord, PostgresRepo
from rag_copilot.storage.base import InMemoryObjectStore, ObjectMeta, ObjectStorePort
from rag_copilot.storage.cloud_stubs import ADLSStore, GCSStore
from rag_copilot.storage.minio_store import MinIOStore


def test_in_memory_store_satisfies_object_store_port_and_crud():
    store: ObjectStorePort = InMemoryObjectStore()
    assert isinstance(store, ObjectStorePort)

    store.put_object_bytes("runbooks/b.md", b"second", "text/markdown")
    store.put_object_bytes("runbooks/a.md", b"hello", "text/markdown")
    store.put_object_bytes("policies/p.md", b"secret", "text/markdown")

    runbooks = store.list_objects("runbooks/")
    assert [o.key for o in runbooks] == ["runbooks/a.md", "runbooks/b.md"]
    assert all(isinstance(o, ObjectMeta) for o in runbooks)
    assert runbooks[0].size == 5
    assert runbooks[0].etag

    assert store.get_object_bytes("runbooks/a.md") == b"hello"

    # Overwriting updates content, size, and etag
    old_etag = runbooks[0].etag
    store.put_object_bytes("runbooks/a.md", b"hello world", "text/markdown")
    assert store.get_object_bytes("runbooks/a.md") == b"hello world"
    updated = store.list_objects("runbooks/a.md")[0]
    assert updated.size == 11
    assert updated.etag != old_etag

    store.delete_object("runbooks/a.md")
    assert [o.key for o in store.list_objects("runbooks/")] == ["runbooks/b.md"]
    # Idempotent delete on missing key does not raise
    store.delete_object("runbooks/missing.md")

    with pytest.raises(KeyError):
        store.get_object_bytes("runbooks/a.md")


def test_minio_store_wraps_client_operations_and_releases_connections():
    class FakeResponse:
        def __init__(self, payload: bytes, fail_read: bool = False) -> None:
            self.payload = payload
            self.fail_read = fail_read
            self.closed = False
            self.released = False

        def read(self) -> bytes:
            if self.fail_read:
                raise RuntimeError("stream error")
            return self.payload

        def close(self) -> None:
            self.closed = True

        def release_conn(self) -> None:
            self.released = True

    class FakeMinioClient:
        def __init__(self) -> None:
            self.buckets: set[str] = set()
            self.put_calls: list[tuple] = []
            self.removed: list[tuple[str, str]] = []
            self.responses: list[FakeResponse] = []

        def bucket_exists(self, bucket: str) -> bool:
            return bucket in self.buckets

        def make_bucket(self, bucket: str) -> None:
            self.buckets.add(bucket)

        def list_objects(self, bucket: str, prefix: str = "", recursive: bool = True):
            assert bucket == "enterprise-docs"
            assert recursive is True
            return [
                SimpleNamespace(object_name=f"{prefix}one.md", size=12, etag="etag-1"),
            ]

        def get_object(self, bucket: str, key: str) -> FakeResponse:
            resp = FakeResponse(b"pdf-bytes", fail_read=(key == "broken.pdf"))
            self.responses.append(resp)
            return resp

        def put_object(
            self,
            bucket: str,
            key: str,
            data: BytesIO,
            length: int,
            content_type: str,
        ) -> None:
            self.put_calls.append((bucket, key, data.read(), length, content_type))

        def remove_object(self, bucket: str, key: str) -> None:
            self.removed.append((bucket, key))

    fake = FakeMinioClient()
    store = MinIOStore(
        endpoint="minio:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
        bucket="enterprise-docs",
        secure=False,
        client=fake,
    )
    assert isinstance(store, ObjectStorePort)

    store.ensure_bucket()
    assert "enterprise-docs" in fake.buckets
    # Second call should not fail or recreate
    store.ensure_bucket()

    listed = store.list_objects("catalog/")
    assert listed == [ObjectMeta(key="catalog/one.md", size=12, etag="etag-1")]

    assert store.get_object_bytes("catalog/one.md") == b"pdf-bytes"
    assert fake.responses[-1].closed is True
    assert fake.responses[-1].released is True

    with pytest.raises(RuntimeError, match="stream error"):
        store.get_object_bytes("broken.pdf")
    assert fake.responses[-1].closed is True
    assert fake.responses[-1].released is True

    store.put_object_bytes("catalog/two.sql", b"SELECT 1;", "application/sql")
    assert fake.put_calls == [
        ("enterprise-docs", "catalog/two.sql", b"SELECT 1;", 9, "application/sql")
    ]

    store.delete_object("catalog/two.sql")
    assert fake.removed == [("enterprise-docs", "catalog/two.sql")]

    cfg = Settings(minio_bucket="custom-bucket", minio_endpoint="localhost:9000")
    from_cfg = MinIOStore.from_settings(cfg)
    assert from_cfg.bucket == "custom-bucket"
    assert from_cfg.endpoint == "localhost:9000"
    assert from_cfg.secure is False


def test_minio_store_initializes_client_lazily_from_config(monkeypatch):
    init_calls: list[dict] = []

    class FakeMinioConstructor:
        def __init__(self, **kwargs):
            init_calls.append(kwargs)

        def list_objects(self, bucket: str, prefix: str = "", recursive: bool = True):
            return []

    monkeypatch.setattr("rag_copilot.storage.minio_store.Minio", FakeMinioConstructor)
    cfg = Settings(
        minio_endpoint="minio:9000",
        minio_access_key="ak",
        minio_secret_key="sk",
        minio_bucket="docs",
        minio_secure=True,
    )
    store = MinIOStore.from_settings(cfg)
    assert init_calls == []
    assert store.list_objects() == []
    assert init_calls == [
        {
            "endpoint": "minio:9000",
            "access_key": "ak",
            "secret_key": "sk",
            "secure": True,
        }
    ]


def test_cloud_stubs_implement_port_and_raise_not_implemented_with_guidance():
    for cls, expected_hint in ((GCSStore, "google-cloud-storage"), (ADLSStore, "azure-storage-file-datalake")):
        instance = cls()
        assert isinstance(instance, ObjectStorePort)
        with pytest.raises(NotImplementedError, match=expected_hint):
            instance.list_objects()
        with pytest.raises(NotImplementedError, match=expected_hint):
            instance.get_object_bytes("k")
        with pytest.raises(NotImplementedError, match=expected_hint):
            instance.put_object_bytes("k", b"v", "text/plain")
        with pytest.raises(NotImplementedError, match=expected_hint):
            instance.delete_object("k")


def test_doc_sync_record_accepts_seven_positional_args_and_optional_timestamp():
    rec = DocSyncRecord("a.md", "runbook", "md", "h1", "synced", 2, ["analyst"])
    assert rec.doc_id == "a.md"
    assert rec.domain == "runbook"
    assert rec.doc_type == "md"
    assert rec.content_hash == "h1"
    assert rec.status == "synced"
    assert rec.chunk_count == 2
    assert rec.allowed_roles == ["analyst"]
    assert rec.last_synced_at is None

    now = datetime.now(timezone.utc)
    rec_with_ts = DocSyncRecord("b.md", "policy", "md", "h2", "synced", 3, ["admin"], now)
    assert rec_with_ts.last_synced_at == now


def test_postgres_ddl_contains_all_spec_tables_and_constraints():
    sql = PostgresRepo.SCHEMA_SQL
    for table in ("doc_sync_state", "query_logs", "eval_runs"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql
    assert "CHECK (status IN ('synced', 'deleted', 'failed'))" in sql
    assert "CHECK (search_mode IN ('hybrid_rerank', 'vector_only'))" in sql
    assert "CHECK (feedback IN (-1, 1))" in sql


def test_postgres_repo_executes_parameterized_queries(monkeypatch):
    executed: list[tuple[str, object]] = []
    rows_to_return: list[tuple] = []

    class FakeCursor:
        def __init__(self) -> None:
            self.description: list[tuple[str, ...]] = []

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def execute(self, sql: str, params=None) -> None:
            executed.append((sql, params))
            normalized = " ".join(sql.split()).lower()
            if "from doc_sync_state" in normalized:
                self.description = [
                    ("doc_id",),
                    ("domain",),
                    ("doc_type",),
                    ("content_hash",),
                    ("status",),
                    ("chunk_count",),
                    ("allowed_roles",),
                    ("last_synced_at",),
                ]
            elif "from eval_runs" in normalized:
                self.description = [
                    ("eval_run_id",),
                    ("created_at",),
                    ("search_mode",),
                    ("total_questions",),
                    ("recall_at_5",),
                    ("mrr_at_5",),
                    ("rbac_isolation_rate",),
                    ("faithfulness",),
                    ("answer_relevance",),
                    ("avg_latency_ms",),
                ]
            elif "from query_logs" in normalized:
                self.description = [
                    ("trace_id",),
                    ("created_at",),
                    ("question",),
                    ("rewritten_question",),
                    ("user_role",),
                    ("search_mode",),
                    ("retrieved_doc_ids",),
                    ("top_score",),
                    ("retrieval_ms",),
                    ("rerank_ms",),
                    ("llm_ms",),
                    ("total_ms",),
                    ("fallback_used",),
                    ("feedback",),
                ]

        def fetchall(self) -> list[tuple]:
            return list(rows_to_return)

    class FakeConnection:
        def __enter__(self) -> FakeConnection:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def cursor(self) -> FakeCursor:
            return FakeCursor()

    def fake_connect(dsn: str):
        assert dsn == "postgresql://postgres:postgres@localhost:5432/rag_copilot"
        return FakeConnection()

    monkeypatch.setattr("rag_copilot.db.postgres.psycopg.connect", fake_connect)

    repo = PostgresRepo("postgresql://postgres:postgres@localhost:5432/rag_copilot")
    repo.ensure_schema()
    assert executed[-1][0] == PostgresRepo.SCHEMA_SQL
    assert executed[-1][1] is None

    now = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
    rows_to_return = [
        ("runbooks/bq.md", "runbook", "md", "sha256:abc", "synced", 3, ["analyst", "admin"], now),
    ]
    states = repo.get_sync_states()
    assert list(states.keys()) == ["runbooks/bq.md"]
    assert states["runbooks/bq.md"] == DocSyncRecord(
        "runbooks/bq.md", "runbook", "md", "sha256:abc", "synced", 3, ["analyst", "admin"], now
    )

    rec = DocSyncRecord("policies/p.md", "policy", "md", "sha256:xyz", "synced", 4, ["admin"])
    repo.upsert_sync_state(rec)
    upsert_sql, upsert_params = executed[-1]
    assert "%s" in upsert_sql
    assert "policies/p.md" not in upsert_sql
    assert "policies/p.md" in upsert_params

    repo.mark_deleted("incidents/old.md")
    del_sql, del_params = executed[-1]
    assert "%s" in del_sql
    assert "incidents/old.md" not in del_sql
    assert del_params == ("incidents/old.md",)

    trace_id = str(uuid4())
    repo.log_query(
        trace_id=trace_id,
        question="Fix ERR_BQ_403?",
        user_role="analyst",
        search_mode="hybrid_rerank",
        retrieved_doc_ids=["runbooks/bq.md"],
        retrieval_ms=25,
        rerank_ms=40,
        llm_ms=300,
        total_ms=365,
        top_score=1.8,
        fallback_used=False,
    )
    log_sql, log_params = executed[-1]
    assert "%s" in log_sql
    assert trace_id not in log_sql
    assert trace_id in log_params

    repo.update_feedback(trace_id, 1)
    fb_sql, fb_params = executed[-1]
    assert fb_params == (1, trace_id)

    with pytest.raises(ValueError, match="feedback"):
        repo.update_feedback(trace_id, 0)

    eval_id = str(uuid4())
    repo.save_eval_run(
        eval_run_id=eval_id,
        search_mode="hybrid_rerank",
        total_questions=30,
        recall_at_5=0.93,
        mrr_at_5=0.87,
        rbac_isolation_rate=1.0,
        faithfulness=0.95,
        answer_relevance=0.91,
        avg_latency_ms=420,
    )
    eval_sql, eval_params = executed[-1]
    assert "%s" in eval_sql
    assert eval_id in eval_params

    rows_to_return = [
        (eval_id, now, "hybrid_rerank", 30, 0.93, 0.87, 1.0, 0.95, 0.91, 420),
    ]
    eval_runs = repo.get_latest_eval_runs(limit=5)
    assert eval_runs == [
        {
            "eval_run_id": eval_id,
            "created_at": now,
            "search_mode": "hybrid_rerank",
            "total_questions": 30,
            "recall_at_5": 0.93,
            "mrr_at_5": 0.87,
            "rbac_isolation_rate": 1.0,
            "faithfulness": 0.95,
            "answer_relevance": 0.91,
            "avg_latency_ms": 420,
        }
    ]
    assert executed[-1][1] == (5,)

    rows_to_return = [
        (
            trace_id,
            now,
            "Fix ERR_BQ_403?",
            None,
            "analyst",
            "hybrid_rerank",
            ["runbooks/bq.md"],
            1.8,
            25,
            40,
            300,
            365,
            False,
            1,
        ),
    ]
    recent_logs = repo.get_recent_query_logs(limit=10)
    assert len(recent_logs) == 1
    assert recent_logs[0]["trace_id"] == trace_id
    assert recent_logs[0]["feedback"] == 1
    assert executed[-1][1] == (10,)

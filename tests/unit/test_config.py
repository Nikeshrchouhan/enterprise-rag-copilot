from rag_copilot.config import Settings, get_settings


def test_settings_defaults_and_env_override(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("QDRANT_COLLECTION", "enterprise_rag")
    cfg = Settings()
    assert cfg.gemini_api_key == "test-key-123"
    assert cfg.gemini_embed_model == "gemini-embedding-001"
    assert cfg.gemini_llm_model == "gemini-2.5-flash"
    assert cfg.qdrant_collection == "enterprise_rag"
    assert cfg.embedding_dim == 768
    assert cfg.chunk_max_chars == 1800
    assert cfg.chunk_overlap_chars == 240
    assert cfg.rerank_score_threshold == -4.0
    assert cfg.minio_bucket == "enterprise-docs"
    assert cfg.minio_secure is False


def test_get_settings_returns_cached_settings(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    first = get_settings()
    second = get_settings()
    assert isinstance(first, Settings)
    assert first is second
    get_settings.cache_clear()

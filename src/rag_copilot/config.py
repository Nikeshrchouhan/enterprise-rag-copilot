from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_llm_model: str = "gemini-2.5-flash"
    embedding_dim: int = 768
    chunk_max_chars: int = 1800
    chunk_overlap_chars: int = 240
    rerank_score_threshold: float = -4.0

    minio_endpoint: str = "minio:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "enterprise-docs"
    minio_secure: bool = False

    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "enterprise_rag"

    postgres_dsn: str = "postgresql://postgres:postgres@postgres:5432/rag_copilot"
    prefect_api_url: str = "http://prefect-server:4200/api"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

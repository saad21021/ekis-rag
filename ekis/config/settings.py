"""
Pydantic-based application settings for EKIS.

All configuration is loaded from environment variables with sensible
defaults for local development. Uses Pydantic v2 BaseSettings with
``model_config`` for env-prefix support.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ekis.config.constants import LLMProvider, RerankerProvider, SparseEncoderType


class Settings(BaseSettings):
    """
    Application-wide configuration loaded from environment variables.

    All variables are prefixed with ``EKIS_`` in the environment.
    """

    model_config = SettingsConfigDict(
        env_prefix="EKIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── PostgreSQL ──────────────────────────────────────────────────

    postgres_dsn: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/ekis",
        description="Async SQLAlchemy DSN for PostgreSQL.",
    )
    postgres_pool_size: int = Field(default=10, ge=1, le=100)
    postgres_max_overflow: int = Field(default=20, ge=0, le=100)
    postgres_pool_timeout: int = Field(default=30, ge=1)
    postgres_echo_sql: bool = Field(default=False)

    # ── Qdrant ──────────────────────────────────────────────────────

    qdrant_host: str = Field(default="localhost")
    qdrant_port: int = Field(default=6333)
    qdrant_grpc_port: int = Field(default=6334)
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection_name: str = Field(default="ekis_chunks")
    qdrant_prefer_grpc: bool = Field(default=True)
    qdrant_timeout: int = Field(default=30)

    # ── Embeddings ──────────────────────────────────────────────────

    dense_model_name: str = Field(default="all-MiniLM-L6-v2")
    dense_vector_size: int = Field(default=384, ge=1)
    sparse_encoder_type: SparseEncoderType = Field(default=SparseEncoderType.BM25)

    # ── Reranking ───────────────────────────────────────────────────

    reranker_provider: RerankerProvider = Field(default=RerankerProvider.COHERE)
    cohere_api_key: str | None = Field(default=None)

    # ── LLM ─────────────────────────────────────────────────────────

    llm_provider: LLMProvider = Field(default=LLMProvider.ANTHROPIC)
    anthropic_api_key: str | None = Field(default=None)
    openai_api_key: str | None = Field(default=None)


def get_settings() -> Settings:
    """Factory function for settings (cacheable via FastAPI Depends)."""
    return Settings()

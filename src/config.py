"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for database, RAG embeddings, and Google ADK agents."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "medical-bill-appeal-engine"
    app_version: str = "0.1.0"

    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/appeal_engine",
        description="PostgreSQL + pgvector SQLAlchemy connection string.",
    )
    allow_inmemory_store_fallback: bool = Field(
        default=True,
        description="Fall back to in-memory cosine vector store if Postgres is unreachable.",
    )

    google_api_key: str | None = Field(default=None)
    use_llm_agents: bool = Field(
        default=False,
        description="When true and GOOGLE_API_KEY is set, invoke live Gemini ADK LlmAgents.",
    )
    gemini_model: str = Field(default="gemini-2.5-flash")

    embedding_dim: int = Field(default=384, ge=64, le=3072)
    top_k_chunks: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    chunk_max_chars: int = Field(default=900, ge=200, le=4000)
    chunk_overlap_chars: int = Field(default=120, ge=0, le=1000)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from CITEWISE_* environment variables or a .env file."""

    model_config = SettingsConfigDict(env_prefix="CITEWISE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./citewise.db"

    # Providers. "extractive" and "hashing" are fully offline and deterministic.
    llm_provider: Literal["extractive", "openai"] = "extractive"
    embedder: Literal["hashing", "openai"] = "hashing"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = Field(default=512, ge=32, le=4096)

    # Chunking
    chunk_max_words: int = Field(default=90, ge=20, le=2000)
    chunk_overlap_sentences: int = Field(default=1, ge=0, le=10)

    # Retrieval / answering
    top_k: int = Field(default=4, ge=1, le=50)
    abstain_threshold: float = Field(default=0.3, ge=0.0, le=1.0)

    # Ingestion queue
    inline_ingest: bool = False
    worker_poll_seconds: float = 1.0
    job_max_attempts: int = 3
    job_visibility_timeout_seconds: int = 300


@lru_cache
def get_settings() -> Settings:
    return Settings()

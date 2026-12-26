import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    vector_store: str = "faiss"
    index_dir: str = "faiss_index"

    llm_provider: str = "google_genai"
    llm_config: dict[str, Any] = Field(default_factory=dict)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_provider: str = "auto"
    google_embedding_model: str = "models/gemini-embedding-001"

    chunk_size: int = 1000
    chunk_overlap: int = 100
    top_k: int = 5
    max_upload_size_mb: int = 20

    data_dir: str | None = None
    database_url: str = "sqlite:///./rag_app.db"
    embedding_max_tokens: int | None = None

    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    nli_entailment_threshold: float = 0.7
    nli_contradiction_threshold: float = 0.6
    verification_enabled: bool = True
    upload_dir: str = "uploads"

    redis_url: str = "redis://localhost:6379/0"
    rq_queue_name: str = "rag-verification"
    rq_enabled: bool = True

    auth_enabled: bool = False
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    retrieval_mode: str = "hybrid"
    rrf_k: int = 60
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retrieval_candidate_k: int = 20

    @field_validator("llm_config", mode="after")
    @classmethod
    def normalize_llm_config_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        return {
            (k.lower() if isinstance(k, str) else k): v
            for k, v in value.items()
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()


def validate_config(settings: Settings) -> None:
    # Check Gemini API key
    api_key = settings.llm_config.get("api_key")
    if not api_key or not str(api_key).strip():
        raise ValueError(
            "Gemini API key missing! Check LLM_CONFIG__API_KEY in .env"
        )

    # Check and create FAISS index directory
    try:
        os.makedirs(settings.index_dir, exist_ok=True)
    except OSError as e:
        raise RuntimeError(
            f"Cannot create FAISS index directory: {e}"
        ) from e

    # Validate chunk configuration
    if settings.chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero")

    if not 0 <= settings.chunk_overlap < settings.chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE"
        )

    print("Configuration validated successfully!")

"""Application configuration.

All runtime configuration is defined here and loaded from the environment
(or a local ``.env`` file). Nothing in the codebase should read ``os.environ``
directly -- import :data:`settings` instead.

The single most important value here is :attr:`Settings.model_name`. Every
generation call in the system resolves its model tag from that one field, so
swapping the base model for a fine-tuned GGUF is a one-line ``.env`` change
with no code edits anywhere else.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Repo layout: <root>/backend/app/config.py -> <root>
_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _BACKEND_DIR.parent


class Environment(StrEnum):
    LOCAL = "local"
    DEV = "dev"
    PROD = "prod"


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Settings(BaseSettings):
    """Typed application settings, loaded from environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=(_PROJECT_ROOT / ".env", _BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        # `model_` is a protected namespace in pydantic v2; we deliberately use
        # `model_name`, so clear the protection to avoid spurious warnings.
        protected_namespaces=(),
    )

    # ------------------------------------------------------------------ app
    environment: Environment = Environment.LOCAL
    log_level: LogLevel = LogLevel.INFO
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    # `NoDecode` stops pydantic-settings from JSON-decoding this before our
    # validator runs, so a plain comma-separated `.env` value is accepted.
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000"]
    )

    # ------------------------------------------------------- generation LLM
    # THE single source of truth for which model generates answers.
    # Change this one value to swap in a fine-tuned model.
    model_name: str = "llama3.1:8b-instruct-q4_K_M"
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192
    llm_timeout_s: int = 120

    # Smaller/faster model for mechanical graph tasks (routing, grading,
    # query rewriting). Defaults to the same tag as `model_name` so a fresh
    # install works with a single pulled model.
    utility_model_name: str | None = None

    # ------------------------------------------------------------ embedding
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    embedding_device: str = "cpu"  # "cuda" if you have the VRAM headroom
    embedding_batch_size: int = 4
    embedding_max_length: int = 1024
    use_fp16: bool = False

    # -------------------------------------------------------------- Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "medical_chunks"
    qdrant_timeout_s: int = 60

    # --------------------------------------------------------------- Redis
    redis_url: str = "redis://localhost:6379/0"
    session_ttl_s: int = 60 * 60 * 24 * 7  # 7 days

    # ------------------------------------------------------------ Postgres
    postgres_url: str = "postgresql://medagent:medagent@localhost:5432/medagent"

    # ----------------------------------------------------------- retrieval
    chunk_target_tokens: int = 512
    chunk_overlap_sentences: int = 1
    semantic_breakpoint_percentile: float = 92.0
    retrieval_top_k: int = 20
    rerank_top_n: int = 5
    rrf_k: int = 60
    max_rewrite_retries: int = 2

    # A "unsupported" claim whose cosine similarity to some context sentence
    # exceeds this is treated as a paraphrase the verifier mis-flagged, not a
    # real finding. Measured on bge-m3: paraphrases score 0.89-0.97 while
    # genuine fabrications score 0.58-0.67, so this sits inside a wide gap.
    faithfulness_paraphrase_similarity: float = 0.78

    # -------------------------------------------------------------- paths
    corpus_dir: Path = _PROJECT_ROOT / "data" / "corpus"
    data_dir: Path = _PROJECT_ROOT / "data"

    # ------------------------------------------------------- external APIs
    tavily_api_key: str | None = None
    langsmith_api_key: str | None = None
    langsmith_project: str = "medagent-pro"

    # ------------------------------------------------------------ security
    jwt_secret: str = "dev-only-insecure-change-me"
    jwt_algorithm: str = "HS256"
    rate_limit: str = "30/minute"

    # ------------------------------------------------------------ validators
    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        """Allow CORS origins as a comma-separated string in ``.env``."""
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @field_validator("model_name", "embedding_model", "reranker_model")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("model tag must not be empty")
        return v.strip()

    @field_validator(
        "qdrant_api_key",
        "utility_model_name",
        "tavily_api_key",
        "langsmith_api_key",
        mode="before",
    )
    @classmethod
    def _blank_to_none(cls, v: object) -> object:
        """Treat an unset `KEY=` in `.env` as absent rather than as `""`.

        Passing an empty string through as a credential makes clients warn about
        (or attempt) authenticated connections that were never configured.
        """
        if isinstance(v, str) and not v.strip():
            return None
        return v

    # ------------------------------------------------------------ derived
    @property
    def utility_model(self) -> str:
        """Model tag used for routing/grading/rewriting.

        Falls back to :attr:`model_name` so the system runs with one pulled model.
        """
        return self.utility_model_name or self.model_name

    @property
    def is_prod(self) -> bool:
        return self.environment is Environment.PROD


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings singleton."""
    return Settings()


settings = get_settings()

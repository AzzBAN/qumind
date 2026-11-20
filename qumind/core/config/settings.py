"""The root ``Settings`` (env prefix ``QUMIND_``)."""

from enum import StrEnum
from pathlib import Path
from typing import Self
from urllib.parse import urlparse

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from qumind.core.config.egress import MAX_PORT, FetchSettings, WebhookSettings
from qumind.core.config.models import ModelRetrySettings, ModelRole, ModelRoleSettings
from qumind.core.config.operations import (
    ChunkingSettings,
    PurgeSettings,
    RateLimitSettings,
    RedisClientSettings,
    RetrievalSettings,
    SimilaritySettings,
    SweepSettings,
    TopicSettings,
)

DEFAULT_EMBEDDING_DIMENSIONS = 1024
DEFAULT_MAX_DOCUMENT_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_FILE_BYTES = 8 * 1024 * 1024  # below the body limit, which also covers form overhead
DEFAULT_MAX_CHUNKS_PER_DOCUMENT = 2000
DEFAULT_MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024
DEFAULT_FILE_STORAGE_ROOT = Path("./data/files")
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_JOB_TIMEOUT_S = 900.0
DEFAULT_TASK_MAX_ATTEMPTS = 3  # spec §6.7: up to 3 attempts on transient errors
MAX_TASK_ATTEMPTS = 10
DEFAULT_TASK_RETRY_BASE_S = 5.0
DEFAULT_TASK_RETRY_MAX_S = 120.0
DEFAULT_WORKER_MAX_JOBS = 16
HOSTED_MODEL_HOSTS: frozenset[str] = frozenset(
    {
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "api.cohere.ai",
        "api.cohere.com",
        "api.voyageai.com",
        "api.mistral.ai",
    }
)


class Env(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


def _is_hosted_host(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower().rstrip(".")
    return any(host == h or host.endswith(f".{h}") for h in HOSTED_MODEL_HOSTS)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="QUMIND_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    env: Env = Env.DEVELOPMENT

    otlp_endpoint: str | None = Field(
        default=None,
        description="OTLP/HTTP collector base URL; tracing and metrics are off when unset",
    )
    otel_service_name: str = Field(default="qumind", min_length=1)

    database_url: SecretStr
    # Privileged role (migrations, purge, admin CLI). Optional: the API process never needs it.
    admin_database_url: SecretStr | None = None
    redis_url: SecretStr

    api_host: str = Field(default=DEFAULT_API_HOST, min_length=1)
    api_port: int = Field(default=DEFAULT_API_PORT, ge=1, le=MAX_PORT)

    models: dict[ModelRole, ModelRoleSettings] = Field(default_factory=dict)
    model_retry: ModelRetrySettings = Field(default_factory=ModelRetrySettings)
    embedding_dimensions: int = Field(default=DEFAULT_EMBEDDING_DIMENSIONS, ge=1)
    cost_currency: str = Field(default="USD", min_length=3, max_length=3)

    fetch: FetchSettings = Field(default_factory=FetchSettings)
    webhook: WebhookSettings = Field(default_factory=WebhookSettings)

    job_timeout_s: float = Field(
        default=DEFAULT_JOB_TIMEOUT_S,
        gt=0,
        description="Per-attempt job timeout; also the running attempt's lease (D17)",
    )
    task_max_attempts: int = Field(
        default=DEFAULT_TASK_MAX_ATTEMPTS,
        ge=1,
        le=MAX_TASK_ATTEMPTS,
        description="Attempts for a job, index, or fetch task on transient errors (spec §6.7)",
    )
    task_retry_base_s: float = Field(
        default=DEFAULT_TASK_RETRY_BASE_S,
        ge=0,
        description="Delay before the first task retry; doubles per attempt, with jitter",
    )
    task_retry_max_s: float = Field(
        default=DEFAULT_TASK_RETRY_MAX_S,
        ge=0,
        description="Cap on a task retry delay; must stay below sweep.stale_queued_job_age_s",
    )
    worker_max_jobs: int = Field(
        default=DEFAULT_WORKER_MAX_JOBS, ge=1, description="Tasks one worker process runs at once"
    )
    sweep: SweepSettings = Field(default_factory=SweepSettings)
    purge: PurgeSettings = Field(default_factory=PurgeSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    redis: RedisClientSettings = Field(default_factory=RedisClientSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    similarity: SimilaritySettings = Field(default_factory=SimilaritySettings)

    max_document_bytes: int = Field(default=DEFAULT_MAX_DOCUMENT_BYTES, ge=1)
    max_file_bytes: int = Field(
        default=DEFAULT_MAX_FILE_BYTES,
        ge=1,
        description=(
            "Largest uploaded file accepted (413 above it, never truncated). Requests are also "
            "capped by max_request_body_bytes, so a value at or above that cap is never reached"
        ),
    )
    max_chunks_per_document: int = Field(default=DEFAULT_MAX_CHUNKS_PER_DOCUMENT, ge=1)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    topics: TopicSettings = Field(default_factory=TopicSettings)
    max_request_body_bytes: int = Field(default=DEFAULT_MAX_REQUEST_BODY_BYTES, ge=1)
    file_storage_root: Path = Field(
        default=DEFAULT_FILE_STORAGE_ROOT,
        description="Root directory for original uploaded files (LocalDiskFileStore)",
    )

    api_key_pepper: SecretStr
    secret_encryption_key: SecretStr

    @model_validator(mode="after")
    def _check_retry_backoff(self) -> Self:
        if self.task_retry_max_s < self.task_retry_base_s:
            raise ValueError("task_retry_max_s must not be below task_retry_base_s")
        if self.task_retry_max_s >= self.sweep.stale_queued_job_age_s:
            # A longer retry delay would look like a lost enqueue to the sweeper.
            raise ValueError("task_retry_max_s must stay below sweep.stale_queued_job_age_s")
        return self

    @model_validator(mode="after")
    def _reject_hosted_models_in_production(self) -> Self:
        if self.env is not Env.PRODUCTION:
            return self
        hosted = sorted(r.value for r, s in self.models.items() if _is_hosted_host(s.base_url))
        if hosted:
            msg = (
                f"hosted model providers are not allowed in production (roles: {', '.join(hosted)})"
            )
            raise ValueError(msg)
        return self

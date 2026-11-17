"""Model role and retry settings."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, SecretStr

DEFAULT_ROLE_CONCURRENCY = 4
DEFAULT_ROLE_TIMEOUT_S = 120.0
DEFAULT_ROLE_BATCH_SIZE = 32
DEFAULT_MODEL_MAX_ATTEMPTS = 3
MAX_MODEL_ATTEMPTS = 10
DEFAULT_MODEL_BACKOFF_MULTIPLIER_S = 0.5
DEFAULT_MODEL_BACKOFF_MAX_S = 10.0
DEFAULT_MODEL_BACKOFF_JITTER_S = 0.5


class ModelRole(StrEnum):
    GENERATOR = "generator"
    VERIFIER = "verifier"
    TOPIC_EXTRACTOR = "topic_extractor"
    EMBEDDER = "embedder"
    RERANKER = "reranker"


class StructuredOutputMode(StrEnum):
    JSON_SCHEMA = "json_schema"
    JSON_OBJECT = "json_object"
    NONE = "none"


class ModelRoleSettings(BaseModel):
    """Connection and capacity settings for one model role.

    ``max_concurrency`` is a **per-process** cap: each API or worker process enforces it on
    its own, so the load a server sees is ``max_concurrency`` times the number of processes.

    Cost rates are integer micros of ``Settings.cost_currency`` per 1M tokens. ``None`` means
    "not configured" (metering records zero cost and warns); ``0`` means genuinely free.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str = Field(
        description="OpenAI-compatible server base URL", examples=["http://localhost:8000/v1"]
    )
    model: str = Field(description="Model name as known by the inference server")
    api_key: SecretStr | None = Field(
        default=None,
        description="Bearer token for the inference server, if it requires one",
    )
    max_concurrency: int = Field(
        default=DEFAULT_ROLE_CONCURRENCY,
        ge=1,
        description="Max in-flight requests for this role, per process",
    )
    timeout_s: float = Field(default=DEFAULT_ROLE_TIMEOUT_S, gt=0)
    structured_output: StructuredOutputMode = StructuredOutputMode.JSON_SCHEMA
    batch_size: int = Field(
        default=DEFAULT_ROLE_BATCH_SIZE,
        ge=1,
        description="Max inputs per request for batched roles (embedder, reranker)",
    )
    input_cost_micros_per_1m_tokens: int | None = Field(default=None, ge=0)
    output_cost_micros_per_1m_tokens: int | None = Field(default=None, ge=0)


class ModelRetrySettings(BaseModel):
    """Gateway retry policy for transient model-server failures (timeouts, 429, 5xx).

    ``max_attempts`` counts the first try. Backoff is exponential with jitter, capped at
    ``backoff_max_s``; a server ``Retry-After`` is honoured up to the same cap.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = Field(default=DEFAULT_MODEL_MAX_ATTEMPTS, ge=1, le=MAX_MODEL_ATTEMPTS)
    backoff_multiplier_s: float = Field(default=DEFAULT_MODEL_BACKOFF_MULTIPLIER_S, ge=0)
    backoff_max_s: float = Field(default=DEFAULT_MODEL_BACKOFF_MAX_S, ge=0)
    backoff_jitter_s: float = Field(default=DEFAULT_MODEL_BACKOFF_JITTER_S, ge=0)

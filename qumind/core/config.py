"""Runtime configuration (pydantic-settings, env prefix ``QUMIND_``, nested delimiter ``__``).

Model roles have no default model name or URL: models are deployment decisions. A role
that is not configured is simply absent from ``Settings.models``.

Production guard: when ``QUMIND_ENV=production`` any role whose ``base_url`` points at a
known hosted-model provider is rejected with a validation error (fail fast at startup),
because Qumind only talks to self-hosted OpenAI-compatible servers.
"""

import ipaddress
from enum import StrEnum
from pathlib import Path
from typing import Self
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_EMBEDDING_DIMENSIONS = 1024
DEFAULT_MAX_DOCUMENT_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_FILE_BYTES = 8 * 1024 * 1024  # below the body limit, which also covers form overhead
DEFAULT_MAX_CHUNKS_PER_DOCUMENT = 2000
DEFAULT_CHUNK_MIN_TOKENS = 300  # spec §6.5 step 2
DEFAULT_CHUNK_MAX_TOKENS = 800
DEFAULT_CHUNK_OVERLAP_TOKENS = 64
MIN_CHUNK_MAX_TOKENS = 32
# Overlap may take at most this share (1/N) of a chunk, so a split always leaves room for body.
CHUNK_OVERLAP_MAX_SHARE_DIVISOR = 4
DEFAULT_TOPIC_WINDOW_TOKENS = 6000
DEFAULT_TOPIC_WINDOW_OVERLAP_CHUNKS = 1
DEFAULT_TOPIC_MAX_OUTPUT_TOKENS = 1536
# Conservative start (a wrong merge conflates concepts; a missed one only adds a duplicate).
# Tuned with evals per embedding model (spec §9).
DEFAULT_TOPIC_MERGE_SIMILARITY = 0.85
DEFAULT_MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024
DEFAULT_FILE_STORAGE_ROOT = Path("./data/files")
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
MAX_PORT = 65535
DEFAULT_ROLE_CONCURRENCY = 4
DEFAULT_ROLE_TIMEOUT_S = 120.0
DEFAULT_ROLE_BATCH_SIZE = 32
DEFAULT_MODEL_MAX_ATTEMPTS = 3
MAX_MODEL_ATTEMPTS = 10
DEFAULT_MODEL_BACKOFF_MULTIPLIER_S = 0.5
DEFAULT_MODEL_BACKOFF_MAX_S = 10.0
DEFAULT_MODEL_BACKOFF_JITTER_S = 0.5
DEFAULT_FETCH_PORT = 443
DEFAULT_FETCH_CONNECT_TIMEOUT_S = 5.0
DEFAULT_FETCH_READ_TIMEOUT_S = 30.0
DEFAULT_FETCH_TOTAL_TIMEOUT_S = 120.0
DEFAULT_FETCH_MAX_REDIRECTS = 3
MAX_FETCH_REDIRECTS = 10
MAX_FETCH_DNS_THREADS = 64
DEFAULT_FETCH_MAX_CONCURRENCY = 4
DEFAULT_FETCH_USER_AGENT = "Qumind-Fetch/1"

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


class ChunkingSettings(BaseModel):
    """Chunk sizing for indexing (spec §6.5 step 2), in core heuristic tokens (plan B6).

    ``min_tokens`` is a target, not a guarantee: a section that is small on its own stays one
    small chunk, because chunks never cross top-level headings. ``max_tokens`` is a hard cap.
    ``overlap_tokens`` is repeated from the end of a chunk at the start of the next one when a
    section is split, and may be at most a quarter of ``max_tokens``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_tokens: int = Field(default=DEFAULT_CHUNK_MIN_TOKENS, ge=1)
    max_tokens: int = Field(default=DEFAULT_CHUNK_MAX_TOKENS, ge=MIN_CHUNK_MAX_TOKENS)
    overlap_tokens: int = Field(default=DEFAULT_CHUNK_OVERLAP_TOKENS, ge=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> Self:
        if self.min_tokens >= self.max_tokens:
            raise ValueError("chunking min_tokens must be below max_tokens")
        if self.overlap_tokens * CHUNK_OVERLAP_MAX_SHARE_DIVISOR > self.max_tokens:
            msg = f"chunking overlap_tokens may be at most 1/{CHUNK_OVERLAP_MAX_SHARE_DIVISOR}"
            raise ValueError(f"{msg} of max_tokens")
        return self


class TopicSettings(BaseModel):
    """Topic extraction sizing and collection merge (spec §6.5 steps 4-5, plan B20).

    A document whose chunks fit ``window_tokens`` is extracted in one model call. A longer one
    is cut into windows of whole chunks that fit ``window_tokens`` (a single oversized chunk
    gets a window of its own), each repeating the last ``window_overlap_chunks`` chunks of the
    previous one. Tokens are counted with the gateway's conservative estimator.

    A new topic merges into an existing canonical topic of the same collection and embedding
    model when their cosine similarity is at least ``merge_similarity_threshold``. Environment:
    ``QUMIND_TOPICS__<FIELD>``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_tokens: int = Field(
        default=DEFAULT_TOPIC_WINDOW_TOKENS,
        ge=1,
        description="Max estimated source tokens per extraction call",
    )
    window_overlap_chunks: int = Field(
        default=DEFAULT_TOPIC_WINDOW_OVERLAP_CHUNKS,
        ge=0,
        description="Chunks repeated at the start of the next window",
    )
    max_output_tokens: int = Field(
        default=DEFAULT_TOPIC_MAX_OUTPUT_TOKENS,
        ge=1,
        description="Completion token cap for one extraction call",
    )
    merge_similarity_threshold: float = Field(
        default=DEFAULT_TOPIC_MERGE_SIMILARITY,
        gt=0,
        le=1,
        description="Min cosine similarity for a new topic to merge into an existing one",
    )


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


class FetchSettings(BaseModel):
    """Egress policy and limits for server-side HTTP requests to client-supplied URLs (D30).

    Environment: ``QUMIND_FETCH__<FIELD>``; list fields are JSON, e.g. ``[443]``.
    ``allowed_hosts`` empty means any public host; when set, only those exact host names pass.
    ``deny_cidrs`` adds to the built-in non-public address checks, never replaces them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_ports: tuple[int, ...] = Field(default=(DEFAULT_FETCH_PORT,), min_length=1)
    deny_cidrs: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()
    connect_timeout_s: float = Field(default=DEFAULT_FETCH_CONNECT_TIMEOUT_S, gt=0)
    read_timeout_s: float = Field(default=DEFAULT_FETCH_READ_TIMEOUT_S, gt=0)
    total_timeout_s: float = Field(default=DEFAULT_FETCH_TOTAL_TIMEOUT_S, gt=0)
    max_redirects: int = Field(default=DEFAULT_FETCH_MAX_REDIRECTS, ge=0, le=MAX_FETCH_REDIRECTS)
    max_concurrency: int = Field(default=DEFAULT_FETCH_MAX_CONCURRENCY, ge=1)
    dns_max_threads: int = Field(
        default=DEFAULT_FETCH_MAX_CONCURRENCY,
        ge=1,
        le=MAX_FETCH_DNS_THREADS,
        description=(
            "Threads dedicated to name resolution; abandoned lookups keep theirs until the "
            "system call returns, so this also caps stuck lookups"
        ),
    )
    user_agent: str = Field(default=DEFAULT_FETCH_USER_AGENT, min_length=1)

    @field_validator("allowed_ports")
    @classmethod
    def _check_ports(cls, ports: tuple[int, ...]) -> tuple[int, ...]:
        if any(not 1 <= port <= MAX_PORT for port in ports):
            raise ValueError(f"fetch ports must be between 1 and {MAX_PORT}")
        return ports

    @field_validator("deny_cidrs")
    @classmethod
    def _check_cidrs(cls, cidrs: tuple[str, ...]) -> tuple[str, ...]:
        for cidr in cidrs:
            ipaddress.ip_network(cidr, strict=False)  # raises ValueError on garbage
        return cidrs

    @field_validator("allowed_hosts")
    @classmethod
    def _normalize_hosts(cls, hosts: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(h.strip().lower().rstrip(".") for h in hosts)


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

    database_url: SecretStr
    admin_database_url: SecretStr
    redis_url: SecretStr

    api_host: str = Field(default=DEFAULT_API_HOST, min_length=1)
    api_port: int = Field(default=DEFAULT_API_PORT, ge=1, le=MAX_PORT)

    models: dict[ModelRole, ModelRoleSettings] = Field(default_factory=dict)
    model_retry: ModelRetrySettings = Field(default_factory=ModelRetrySettings)
    embedding_dimensions: int = Field(default=DEFAULT_EMBEDDING_DIMENSIONS, ge=1)
    cost_currency: str = Field(default="USD", min_length=3, max_length=3)

    fetch: FetchSettings = Field(default_factory=FetchSettings)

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

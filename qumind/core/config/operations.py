"""Settings for ingestion, topics, sweeps, purge, and API rate limiting."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_CHUNK_MIN_TOKENS = 300  # spec §6.5 step 2
DEFAULT_CHUNK_MAX_TOKENS = 800
DEFAULT_CHUNK_OVERLAP_TOKENS = 64
MIN_CHUNK_MAX_TOKENS = 32
CHUNK_OVERLAP_MAX_SHARE_DIVISOR = 4
DEFAULT_TOPIC_WINDOW_TOKENS = 6000
DEFAULT_TOPIC_WINDOW_OVERLAP_CHUNKS = 1
DEFAULT_TOPIC_MAX_OUTPUT_TOKENS = 1536
DEFAULT_TOPIC_MERGE_SIMILARITY = 0.85
DEFAULT_RATE_LIMIT = 600
DEFAULT_MAX_COLLECTION_KEYS = 20  # option B spec §1.1
DEFAULT_MAX_RETRIEVAL_TOKENS = 32000
DEFAULT_SIMILARITY_MAX_TEXTS = 200  # spec §6.8 block 4, option B §1.4
DEFAULT_SIMILARITY_MAX_TEXT_CHARS = 2000
DEFAULT_SIMILARITY_MAX_TOTAL_CHARS = 100_000
DEFAULT_SIMILARITY_MAX_PAIRS = 1000
DEFAULT_RATE_LIMIT_WINDOW_S = 60
DEFAULT_REDIS_TIMEOUT_S = 1.0
DEFAULT_ENQUEUE_TIMEOUT_S = 3.0
DEFAULT_SWEEP_INTERVAL_S = 30.0
DEFAULT_SWEEP_BATCH_LIMIT = 100
DEFAULT_STALE_QUEUED_JOB_AGE_S = 600.0
DEFAULT_JOB_LEASE_GRACE_S = 60.0
DEFAULT_STALE_PENDING_AGE_S = 600.0
DEFAULT_PENDING_FETCH_EXPIRE_S = 2 * 24 * 3600.0
DEFAULT_PURGE_POLL_S = 5.0
DEFAULT_PURGE_LOCK_TIMEOUT_S = 10.0
DEFAULT_PURGE_MAX_TRIES = 5000  # at the default poll, over 6 hours; the resume scan covers more
DEFAULT_PURGE_TASK_TIMEOUT_S = 1800.0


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


class SweepSettings(BaseModel):
    """Sweeper cadence and age thresholds (spec D28, D29; plan B16, P1-41).

    Environment: ``QUMIND_SWEEP__<FIELD>``. ``stale_pending_age_s`` is how long a document (or
    fetch) may stay ``pending`` before the sweeper re-enqueues it. ``pending_fetch_expire_s``
    bounds that: a fetch still ``pending`` after it is parked as ``fetch_failed`` instead of
    being re-enqueued forever (C3). ``stale_queued_job_age_s`` is how long a job may sit
    ``queued`` before its ``run_job`` task is re-enqueued. ``job_lease_grace_s`` is added to
    ``job_timeout_s`` to form the running-job lease: a job ``running`` for longer than that
    (its worker crashed) is swept too.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    interval_s: float = Field(default=DEFAULT_SWEEP_INTERVAL_S, gt=0)
    batch_limit: int = Field(default=DEFAULT_SWEEP_BATCH_LIMIT, ge=1)
    stale_queued_job_age_s: float = Field(default=DEFAULT_STALE_QUEUED_JOB_AGE_S, gt=0)
    job_lease_grace_s: float = Field(default=DEFAULT_JOB_LEASE_GRACE_S, ge=0)
    stale_pending_age_s: float = Field(default=DEFAULT_STALE_PENDING_AGE_S, gt=0)
    pending_fetch_expire_s: float = Field(default=DEFAULT_PENDING_FETCH_EXPIRE_S, gt=0)

    @model_validator(mode="after")
    def _check_expiry_after_age(self) -> Self:
        if self.pending_fetch_expire_s <= self.stale_pending_age_s:
            raise ValueError("sweep pending_fetch_expire_s must exceed stale_pending_age_s")
        return self


class PurgeSettings(BaseModel):
    """Namespace purge pacing (spec §6.13, D17; plan P1-44).

    Environment: ``QUMIND_PURGE__<FIELD>``. ``poll_s`` is how long the purge task defers while
    it waits for running jobs or a busy namespace row. ``lock_timeout_s`` bounds the wait for
    the namespace row lock in the delete phase (a timeout defers the task, it never fails it).
    ``max_tries`` is generous because every wait is a deferral; ``task_timeout_s`` must outlast
    the delete phase of the largest namespace.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    poll_s: float = Field(default=DEFAULT_PURGE_POLL_S, gt=0)
    lock_timeout_s: float = Field(default=DEFAULT_PURGE_LOCK_TIMEOUT_S, gt=0)
    max_tries: int = Field(default=DEFAULT_PURGE_MAX_TRIES, ge=1)
    task_timeout_s: float = Field(default=DEFAULT_PURGE_TASK_TIMEOUT_S, gt=0)


class RetrievalSettings(BaseModel):
    """Limits of the sync retrieval route (option B spec §1.1).

    Environment: ``QUMIND_RETRIEVAL__<FIELD>``. A request over a limit is a ``422``, never
    truncated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_collection_keys: int = Field(
        default=DEFAULT_MAX_COLLECTION_KEYS, ge=1, description="Most collection keys per request"
    )
    max_tokens: int = Field(
        default=DEFAULT_MAX_RETRIEVAL_TOKENS,
        ge=1,
        description="Largest `token_budget` a request may ask for",
    )


class SimilaritySettings(BaseModel):
    """Limits of the sync similarity route (spec §6.8 block 4, D38; option B §1.4).

    Environment: ``QUMIND_SIMILARITY__<FIELD>``. ``max_texts``, ``max_text_chars``, and
    ``max_total_chars`` apply independently to ``texts`` and (when supplied) ``against``
    ("optional ``against`` (same limits)"). A request over any limit fails with ``422``,
    never truncated. Embedding batch sizing is owned by ``QUMIND_MODELS__EMBEDDER__BATCH_SIZE``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_texts: int = Field(
        default=DEFAULT_SIMILARITY_MAX_TEXTS,
        ge=1,
        description="Most texts per list (`texts` and `against` each)",
    )
    max_text_chars: int = Field(
        default=DEFAULT_SIMILARITY_MAX_TEXT_CHARS,
        ge=1,
        description="Most characters allowed in one text",
    )
    max_total_chars: int = Field(
        default=DEFAULT_SIMILARITY_MAX_TOTAL_CHARS,
        ge=1,
        description="Most total characters per list (`texts` and `against` each)",
    )
    max_pairs: int = Field(
        default=DEFAULT_SIMILARITY_MAX_PAIRS,
        ge=1,
        description="Largest `max_pairs` a request may ask for",
    )


class RateLimitSettings(BaseModel):
    """Per-client-app API rate limit (spec A8; plan P1-45): a Redis fixed window.

    Environment: ``QUMIND_RATE_LIMIT__<FIELD>``. ``limit`` requests are allowed per
    ``window_s`` seconds for each client app (never per namespace or IP). When Redis is
    unreachable the limiter fails open (requests pass; a warning is logged).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    limit: int = Field(default=DEFAULT_RATE_LIMIT, ge=1)
    window_s: int = Field(default=DEFAULT_RATE_LIMIT_WINDOW_S, ge=1)
    check_timeout_s: float = Field(
        default=DEFAULT_REDIS_TIMEOUT_S,
        gt=0,
        description="Upper bound on one limiter check; a slower Redis fails open",
    )


class RedisClientSettings(BaseModel):
    """Timeouts for the API's Redis clients (limiter, readiness, arq pool).

    Environment: ``QUMIND_REDIS__<FIELD>``. Without them a hung Redis would hang requests.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    connect_timeout_s: float = Field(default=DEFAULT_REDIS_TIMEOUT_S, gt=0)
    socket_timeout_s: float = Field(default=DEFAULT_REDIS_TIMEOUT_S, gt=0)
    enqueue_timeout_s: float = Field(
        default=DEFAULT_ENQUEUE_TIMEOUT_S,
        gt=0,
        description="Upper bound on one enqueue; exceeding it maps to queue unavailable",
    )

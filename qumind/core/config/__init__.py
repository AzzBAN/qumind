"""Runtime configuration (pydantic-settings, env prefix ``QUMIND_``, nested delimiter ``__``).

Model roles have no default model name or URL: models are deployment decisions. A role
that is not configured is simply absent from ``Settings.models``.

Production guard: when ``QUMIND_ENV=production`` any role whose ``base_url`` points at a
known hosted-model provider is rejected with a validation error (fail fast at startup),
because Qumind only talks to self-hosted OpenAI-compatible servers."""

from qumind.core.config.egress import (
    DEFAULT_FETCH_CONNECT_TIMEOUT_S as DEFAULT_FETCH_CONNECT_TIMEOUT_S,
)
from qumind.core.config.egress import (
    DEFAULT_FETCH_MAX_CONCURRENCY as DEFAULT_FETCH_MAX_CONCURRENCY,
)
from qumind.core.config.egress import (
    DEFAULT_FETCH_MAX_REDIRECTS as DEFAULT_FETCH_MAX_REDIRECTS,
)
from qumind.core.config.egress import (
    DEFAULT_FETCH_PORT as DEFAULT_FETCH_PORT,
)
from qumind.core.config.egress import (
    DEFAULT_FETCH_READ_TIMEOUT_S as DEFAULT_FETCH_READ_TIMEOUT_S,
)
from qumind.core.config.egress import (
    DEFAULT_FETCH_TOTAL_TIMEOUT_S as DEFAULT_FETCH_TOTAL_TIMEOUT_S,
)
from qumind.core.config.egress import (
    DEFAULT_FETCH_USER_AGENT as DEFAULT_FETCH_USER_AGENT,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_CONNECT_TIMEOUT_S as DEFAULT_WEBHOOK_CONNECT_TIMEOUT_S,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_MAX_ATTEMPTS as DEFAULT_WEBHOOK_MAX_ATTEMPTS,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_MAX_CONCURRENCY as DEFAULT_WEBHOOK_MAX_CONCURRENCY,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_READ_TIMEOUT_S as DEFAULT_WEBHOOK_READ_TIMEOUT_S,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_RETRY_BASE_S as DEFAULT_WEBHOOK_RETRY_BASE_S,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_RETRY_MAX_S as DEFAULT_WEBHOOK_RETRY_MAX_S,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_TOTAL_TIMEOUT_S as DEFAULT_WEBHOOK_TOTAL_TIMEOUT_S,
)
from qumind.core.config.egress import (
    DEFAULT_WEBHOOK_USER_AGENT as DEFAULT_WEBHOOK_USER_AGENT,
)
from qumind.core.config.egress import (
    MAX_FETCH_DNS_THREADS as MAX_FETCH_DNS_THREADS,
)
from qumind.core.config.egress import (
    MAX_FETCH_REDIRECTS as MAX_FETCH_REDIRECTS,
)
from qumind.core.config.egress import (
    MAX_PORT as MAX_PORT,
)
from qumind.core.config.egress import (
    MAX_WEBHOOK_ATTEMPTS as MAX_WEBHOOK_ATTEMPTS,
)
from qumind.core.config.egress import (
    FetchSettings as FetchSettings,
)
from qumind.core.config.egress import (
    WebhookSettings as WebhookSettings,
)
from qumind.core.config.models import (
    DEFAULT_MODEL_BACKOFF_JITTER_S as DEFAULT_MODEL_BACKOFF_JITTER_S,
)
from qumind.core.config.models import (
    DEFAULT_MODEL_BACKOFF_MAX_S as DEFAULT_MODEL_BACKOFF_MAX_S,
)
from qumind.core.config.models import (
    DEFAULT_MODEL_BACKOFF_MULTIPLIER_S as DEFAULT_MODEL_BACKOFF_MULTIPLIER_S,
)
from qumind.core.config.models import (
    DEFAULT_MODEL_MAX_ATTEMPTS as DEFAULT_MODEL_MAX_ATTEMPTS,
)
from qumind.core.config.models import (
    DEFAULT_ROLE_BATCH_SIZE as DEFAULT_ROLE_BATCH_SIZE,
)
from qumind.core.config.models import (
    DEFAULT_ROLE_CONCURRENCY as DEFAULT_ROLE_CONCURRENCY,
)
from qumind.core.config.models import (
    DEFAULT_ROLE_TIMEOUT_S as DEFAULT_ROLE_TIMEOUT_S,
)
from qumind.core.config.models import (
    MAX_MODEL_ATTEMPTS as MAX_MODEL_ATTEMPTS,
)
from qumind.core.config.models import (
    ModelRetrySettings as ModelRetrySettings,
)
from qumind.core.config.models import (
    ModelRole as ModelRole,
)
from qumind.core.config.models import (
    ModelRoleSettings as ModelRoleSettings,
)
from qumind.core.config.models import (
    StructuredOutputMode as StructuredOutputMode,
)
from qumind.core.config.operations import (
    CHUNK_OVERLAP_MAX_SHARE_DIVISOR as CHUNK_OVERLAP_MAX_SHARE_DIVISOR,
)
from qumind.core.config.operations import (
    DEFAULT_CHUNK_MAX_TOKENS as DEFAULT_CHUNK_MAX_TOKENS,
)
from qumind.core.config.operations import (
    DEFAULT_CHUNK_MIN_TOKENS as DEFAULT_CHUNK_MIN_TOKENS,
)
from qumind.core.config.operations import (
    DEFAULT_CHUNK_OVERLAP_TOKENS as DEFAULT_CHUNK_OVERLAP_TOKENS,
)
from qumind.core.config.operations import (
    DEFAULT_ENQUEUE_TIMEOUT_S as DEFAULT_ENQUEUE_TIMEOUT_S,
)
from qumind.core.config.operations import (
    DEFAULT_JOB_LEASE_GRACE_S as DEFAULT_JOB_LEASE_GRACE_S,
)
from qumind.core.config.operations import (
    DEFAULT_PENDING_FETCH_EXPIRE_S as DEFAULT_PENDING_FETCH_EXPIRE_S,
)
from qumind.core.config.operations import (
    DEFAULT_PURGE_LOCK_TIMEOUT_S as DEFAULT_PURGE_LOCK_TIMEOUT_S,
)
from qumind.core.config.operations import (
    DEFAULT_PURGE_MAX_TRIES as DEFAULT_PURGE_MAX_TRIES,
)
from qumind.core.config.operations import (
    DEFAULT_PURGE_POLL_S as DEFAULT_PURGE_POLL_S,
)
from qumind.core.config.operations import (
    DEFAULT_PURGE_TASK_TIMEOUT_S as DEFAULT_PURGE_TASK_TIMEOUT_S,
)
from qumind.core.config.operations import (
    DEFAULT_RATE_LIMIT as DEFAULT_RATE_LIMIT,
)
from qumind.core.config.operations import (
    DEFAULT_RATE_LIMIT_WINDOW_S as DEFAULT_RATE_LIMIT_WINDOW_S,
)
from qumind.core.config.operations import (
    DEFAULT_REDIS_TIMEOUT_S as DEFAULT_REDIS_TIMEOUT_S,
)
from qumind.core.config.operations import (
    DEFAULT_SIMILARITY_MAX_PAIRS as DEFAULT_SIMILARITY_MAX_PAIRS,
)
from qumind.core.config.operations import (
    DEFAULT_SIMILARITY_MAX_TEXT_CHARS as DEFAULT_SIMILARITY_MAX_TEXT_CHARS,
)
from qumind.core.config.operations import (
    DEFAULT_SIMILARITY_MAX_TEXTS as DEFAULT_SIMILARITY_MAX_TEXTS,
)
from qumind.core.config.operations import (
    DEFAULT_SIMILARITY_MAX_TOTAL_CHARS as DEFAULT_SIMILARITY_MAX_TOTAL_CHARS,
)
from qumind.core.config.operations import (
    DEFAULT_STALE_PENDING_AGE_S as DEFAULT_STALE_PENDING_AGE_S,
)
from qumind.core.config.operations import (
    DEFAULT_STALE_QUEUED_JOB_AGE_S as DEFAULT_STALE_QUEUED_JOB_AGE_S,
)
from qumind.core.config.operations import (
    DEFAULT_SWEEP_BATCH_LIMIT as DEFAULT_SWEEP_BATCH_LIMIT,
)
from qumind.core.config.operations import (
    DEFAULT_SWEEP_INTERVAL_S as DEFAULT_SWEEP_INTERVAL_S,
)
from qumind.core.config.operations import (
    DEFAULT_TOPIC_MAX_OUTPUT_TOKENS as DEFAULT_TOPIC_MAX_OUTPUT_TOKENS,
)
from qumind.core.config.operations import (
    DEFAULT_TOPIC_MERGE_SIMILARITY as DEFAULT_TOPIC_MERGE_SIMILARITY,
)
from qumind.core.config.operations import (
    DEFAULT_TOPIC_WINDOW_OVERLAP_CHUNKS as DEFAULT_TOPIC_WINDOW_OVERLAP_CHUNKS,
)
from qumind.core.config.operations import (
    DEFAULT_TOPIC_WINDOW_TOKENS as DEFAULT_TOPIC_WINDOW_TOKENS,
)
from qumind.core.config.operations import (
    MIN_CHUNK_MAX_TOKENS as MIN_CHUNK_MAX_TOKENS,
)
from qumind.core.config.operations import (
    ChunkingSettings as ChunkingSettings,
)
from qumind.core.config.operations import (
    PurgeSettings as PurgeSettings,
)
from qumind.core.config.operations import (
    RateLimitSettings as RateLimitSettings,
)
from qumind.core.config.operations import (
    RedisClientSettings as RedisClientSettings,
)
from qumind.core.config.operations import (
    RetrievalSettings as RetrievalSettings,
)
from qumind.core.config.operations import (
    SimilaritySettings as SimilaritySettings,
)
from qumind.core.config.operations import (
    SweepSettings as SweepSettings,
)
from qumind.core.config.operations import (
    TopicSettings as TopicSettings,
)
from qumind.core.config.pipeline import (
    ENV_NAMESPACE as ENV_NAMESPACE,
)
from qumind.core.config.pipeline import (
    PipelineSettings as PipelineSettings,
)
from qumind.core.config.settings import (
    DEFAULT_API_HOST as DEFAULT_API_HOST,
)
from qumind.core.config.settings import (
    DEFAULT_API_PORT as DEFAULT_API_PORT,
)
from qumind.core.config.settings import (
    DEFAULT_EMBEDDING_DIMENSIONS as DEFAULT_EMBEDDING_DIMENSIONS,
)
from qumind.core.config.settings import (
    DEFAULT_FILE_STORAGE_ROOT as DEFAULT_FILE_STORAGE_ROOT,
)
from qumind.core.config.settings import (
    DEFAULT_JOB_TIMEOUT_S as DEFAULT_JOB_TIMEOUT_S,
)
from qumind.core.config.settings import (
    DEFAULT_MAX_CHUNKS_PER_DOCUMENT as DEFAULT_MAX_CHUNKS_PER_DOCUMENT,
)
from qumind.core.config.settings import (
    DEFAULT_MAX_DOCUMENT_BYTES as DEFAULT_MAX_DOCUMENT_BYTES,
)
from qumind.core.config.settings import (
    DEFAULT_MAX_FILE_BYTES as DEFAULT_MAX_FILE_BYTES,
)
from qumind.core.config.settings import (
    DEFAULT_MAX_REQUEST_BODY_BYTES as DEFAULT_MAX_REQUEST_BODY_BYTES,
)
from qumind.core.config.settings import (
    DEFAULT_TASK_MAX_ATTEMPTS as DEFAULT_TASK_MAX_ATTEMPTS,
)
from qumind.core.config.settings import (
    DEFAULT_TASK_RETRY_BASE_S as DEFAULT_TASK_RETRY_BASE_S,
)
from qumind.core.config.settings import (
    DEFAULT_TASK_RETRY_MAX_S as DEFAULT_TASK_RETRY_MAX_S,
)
from qumind.core.config.settings import (
    DEFAULT_WORKER_MAX_JOBS as DEFAULT_WORKER_MAX_JOBS,
)
from qumind.core.config.settings import (
    HOSTED_MODEL_HOSTS as HOSTED_MODEL_HOSTS,
)
from qumind.core.config.settings import (
    MAX_TASK_ATTEMPTS as MAX_TASK_ATTEMPTS,
)
from qumind.core.config.settings import (
    Env as Env,
)
from qumind.core.config.settings import (
    Settings as Settings,
)

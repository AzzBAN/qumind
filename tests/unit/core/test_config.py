import base64
from pathlib import Path

import pytest
from pydantic import ValidationError

from qumind.core.config import (
    DEFAULT_MAX_FILE_BYTES,
    ChunkingSettings,
    Env,
    ModelRole,
    Settings,
    StructuredOutputMode,
    SweepSettings,
    WebhookSettings,
)

_REQUIRED = {
    "QUMIND_DATABASE_URL": "postgresql+asyncpg://app:x@localhost:5432/qumind",
    "QUMIND_ADMIN_DATABASE_URL": "postgresql+asyncpg://admin:x@localhost:5432/qumind",
    "QUMIND_REDIS_URL": "redis://localhost:6379/0",
    "QUMIND_API_KEY_PEPPER": "fake-pepper",
    "QUMIND_SECRET_ENCRYPTION_KEY": "fake-encryption-key",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in list(os.environ):
        if key.startswith("QUMIND_"):
            monkeypatch.delenv(key)
    for key, value in _REQUIRED.items():
        monkeypatch.setenv(key, value)


def _load() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]  # pydantic-settings init kwarg


def test_settings_load_roles_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__MODEL", "local-gen")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__MAX_CONCURRENCY", "3")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__STRUCTURED_OUTPUT", "json_object")

    settings = _load()

    gen = settings.models[ModelRole.GENERATOR]
    assert gen.base_url == "http://localhost:8000/v1"
    assert gen.model == "local-gen"
    assert gen.max_concurrency == 3
    assert gen.structured_output is StructuredOutputMode.JSON_OBJECT
    assert gen.timeout_s > 0


def test_settings_have_no_default_model_names() -> None:
    settings = _load()

    assert settings.models == {}
    assert settings.embedding_dimensions == 1024
    assert settings.env is Env.DEVELOPMENT


@pytest.mark.parametrize(
    "host",
    [
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "api.cohere.ai",
        "api.voyageai.com",
        "api.mistral.ai",
    ],
)
def test_settings_reject_non_local_scheme_when_production(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv("QUMIND_ENV", "production")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__BASE_URL", f"https://{host}/v1")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__MODEL", "m")

    with pytest.raises(ValidationError, match="hosted"):
        _load()


def test_hosted_host_with_subdomain_or_case_is_rejected_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUMIND_ENV", "production")
    monkeypatch.setenv("QUMIND_MODELS__EMBEDDER__BASE_URL", "https://EU.API.OpenAI.com/v1")
    monkeypatch.setenv("QUMIND_MODELS__EMBEDDER__MODEL", "m")

    with pytest.raises(ValidationError, match="hosted"):
        _load()


def test_local_model_server_is_accepted_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_ENV", "production")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__BASE_URL", "http://vllm:8000/v1")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__MODEL", "m")

    assert _load().env is Env.PRODUCTION


def test_secrets_are_not_exposed_in_repr() -> None:
    assert "fake-pepper" not in repr(_load())


def test_missing_required_secret_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUMIND_API_KEY_PEPPER")

    with pytest.raises(ValidationError):
        _load()


def test_env_example_has_only_placeholder_values() -> None:
    text = (Path(__file__).parents[3] / ".env.example").read_text()

    assert "QUMIND_API_KEY_PEPPER=" in text
    assert "sk-" not in text
    line = next(ln for ln in text.splitlines() if ln.startswith("QUMIND_SECRET_ENCRYPTION_KEY="))
    key = line.split("=", 1)[1]
    assert base64.b64decode(key, altchars=b"-_", validate=True) == bytes(32)


def test_settings_load_model_retry_and_batch_size_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUMIND_MODELS__EMBEDDER__BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("QUMIND_MODELS__EMBEDDER__MODEL", "local-embed")
    monkeypatch.setenv("QUMIND_MODELS__EMBEDDER__BATCH_SIZE", "16")
    monkeypatch.setenv("QUMIND_MODEL_RETRY__MAX_ATTEMPTS", "5")
    monkeypatch.setenv("QUMIND_MODEL_RETRY__BACKOFF_MAX_S", "2.5")

    settings = _load()

    assert settings.models[ModelRole.EMBEDDER].batch_size == 16
    assert settings.model_retry.max_attempts == 5
    assert settings.model_retry.backoff_max_s == 2.5


def test_model_retry_defaults_are_bounded() -> None:
    retry = _load().model_retry

    assert 1 <= retry.max_attempts <= 10
    assert retry.backoff_max_s >= retry.backoff_multiplier_s


@pytest.mark.parametrize("attempts", ["0", "11"])
def test_model_retry_rejects_out_of_range_attempts(
    monkeypatch: pytest.MonkeyPatch, attempts: str
) -> None:
    monkeypatch.setenv("QUMIND_MODEL_RETRY__MAX_ATTEMPTS", attempts)

    with pytest.raises(ValidationError):
        _load()


FAKE_SERVER_API_KEY = "fake-model-server-key-123"


def _set_generator(monkeypatch: pytest.MonkeyPatch, **fields: str) -> None:
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("QUMIND_MODELS__GENERATOR__MODEL", "local-gen")
    for name, value in fields.items():
        monkeypatch.setenv(f"QUMIND_MODELS__GENERATOR__{name.upper()}", value)


def test_role_cost_rates_default_to_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_generator(monkeypatch)

    gen = _load().models[ModelRole.GENERATOR]

    assert gen.input_cost_micros_per_1m_tokens is None
    assert gen.output_cost_micros_per_1m_tokens is None


def test_role_cost_rates_load_per_million_tokens_and_zero_means_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_generator(
        monkeypatch,
        input_cost_micros_per_1m_tokens="0",
        output_cost_micros_per_1m_tokens="1500000",
    )

    gen = _load().models[ModelRole.GENERATOR]

    assert gen.input_cost_micros_per_1m_tokens == 0
    assert gen.output_cost_micros_per_1m_tokens == 1_500_000


@pytest.mark.parametrize(
    "field", ["input_cost_micros_per_1m_tokens", "output_cost_micros_per_1m_tokens"]
)
def test_role_cost_rates_reject_negative_values(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    _set_generator(monkeypatch, **{field: "-1"})

    with pytest.raises(ValidationError):
        _load()


@pytest.mark.parametrize("field", ["input_cost_micros_per_1k", "output_cost_micros_per_1k"])
def test_legacy_per_1k_cost_rate_fields_are_rejected(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    _set_generator(monkeypatch, **{field: "10"})

    with pytest.raises(ValidationError):
        _load()


def test_role_api_key_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_generator(monkeypatch)

    assert _load().models[ModelRole.GENERATOR].api_key is None


def test_role_api_key_loads_as_secret_and_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_generator(monkeypatch, api_key=FAKE_SERVER_API_KEY)

    settings = _load()

    api_key = settings.models[ModelRole.GENERATOR].api_key
    assert api_key is not None
    assert api_key.get_secret_value() == FAKE_SERVER_API_KEY
    for rendered in (repr(settings), str(settings), settings.model_dump_json()):
        assert FAKE_SERVER_API_KEY not in rendered


def test_chunking_defaults_match_the_spec_bounds() -> None:
    chunking = _load().chunking

    assert (chunking.min_tokens, chunking.max_tokens) == (300, 800)
    assert 0 < chunking.overlap_tokens < chunking.min_tokens


def test_settings_load_chunking_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_CHUNKING__MAX_TOKENS", "600")
    monkeypatch.setenv("QUMIND_CHUNKING__OVERLAP_TOKENS", "0")

    chunking = _load().chunking

    assert chunking.max_tokens == 600
    assert chunking.overlap_tokens == 0


@pytest.mark.parametrize(
    ("min_tokens", "max_tokens", "overlap_tokens"),
    [(800, 800, 64), (900, 800, 64), (300, 800, 201), (300, 16, 0)],
)
def test_chunking_rejects_inconsistent_bounds(
    min_tokens: int, max_tokens: int, overlap_tokens: int
) -> None:
    with pytest.raises(ValidationError):
        ChunkingSettings(
            min_tokens=min_tokens, max_tokens=max_tokens, overlap_tokens=overlap_tokens
        )


def test_max_file_bytes_defaults_below_request_body_limit() -> None:
    settings = _load()

    assert settings.max_file_bytes == DEFAULT_MAX_FILE_BYTES
    assert settings.max_file_bytes < settings.max_request_body_bytes


def test_max_file_bytes_is_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_MAX_FILE_BYTES", "1234")

    assert _load().max_file_bytes == 1234


def test_max_file_bytes_must_be_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_MAX_FILE_BYTES", "0")

    with pytest.raises(ValidationError):
        _load()


def test_fetch_settings_defaults() -> None:
    fetch = _load().fetch

    assert fetch.allowed_ports == (443,)
    assert fetch.deny_cidrs == ()
    assert fetch.allowed_hosts == ()
    assert (fetch.connect_timeout_s, fetch.read_timeout_s, fetch.total_timeout_s) == (5, 30, 120)
    assert fetch.max_redirects == 3
    assert fetch.max_concurrency == 4
    assert fetch.dns_max_threads == fetch.max_concurrency
    assert fetch.user_agent == "Qumind-Fetch/1"


def test_fetch_settings_load_from_nested_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_FETCH__ALLOWED_PORTS", "[443, 8443]")
    monkeypatch.setenv("QUMIND_FETCH__DENY_CIDRS", '["8.8.8.0/24"]')
    monkeypatch.setenv("QUMIND_FETCH__ALLOWED_HOSTS", '["Files.Example.com"]')
    monkeypatch.setenv("QUMIND_FETCH__MAX_REDIRECTS", "1")
    monkeypatch.setenv("QUMIND_FETCH__DNS_MAX_THREADS", "8")

    fetch = _load().fetch

    assert fetch.allowed_ports == (443, 8443)
    assert fetch.deny_cidrs == ("8.8.8.0/24",)
    assert fetch.allowed_hosts == ("files.example.com",)
    assert fetch.max_redirects == 1
    assert fetch.dns_max_threads == 8


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DENY_CIDRS", '["not-a-cidr"]'),
        ("ALLOWED_PORTS", "[0]"),
        ("ALLOWED_PORTS", "[70000]"),
        ("ALLOWED_PORTS", "[]"),
        ("CONNECT_TIMEOUT_S", "0"),
        ("MAX_CONCURRENCY", "0"),
        ("DNS_MAX_THREADS", "0"),
        ("DNS_MAX_THREADS", "65"),
        ("MAX_REDIRECTS", "-1"),
        ("MAX_REDIRECTS", "11"),
    ],
)
def test_fetch_settings_reject_invalid_values(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(f"QUMIND_FETCH__{name}", value)

    with pytest.raises(ValidationError):
        _load()


def test_topic_settings_defaults_are_positive() -> None:
    topics = _load().topics

    assert topics.window_tokens > 0
    assert topics.window_overlap_chunks >= 0
    assert topics.max_output_tokens > 0


def test_settings_load_topic_windowing_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_TOPICS__WINDOW_TOKENS", "2000")
    monkeypatch.setenv("QUMIND_TOPICS__WINDOW_OVERLAP_CHUNKS", "0")

    topics = _load().topics

    assert (topics.window_tokens, topics.window_overlap_chunks) == (2000, 0)


def test_topic_merge_threshold_defaults_to_a_conservative_similarity() -> None:
    threshold = _load().topics.merge_similarity_threshold

    assert 0.5 < threshold < 1.0


def test_settings_load_topic_merge_threshold_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_TOPICS__MERGE_SIMILARITY_THRESHOLD", "0.9")

    assert _load().topics.merge_similarity_threshold == 0.9


@pytest.mark.parametrize("value", ["0", "-0.1", "1.01"])
def test_topic_merge_threshold_rejects_out_of_range(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("QUMIND_TOPICS__MERGE_SIMILARITY_THRESHOLD", value)

    with pytest.raises(ValidationError):
        _load()


def test_sweep_expiry_must_exceed_pending_age() -> None:
    with pytest.raises(ValueError, match="pending_fetch_expire_s"):
        SweepSettings(stale_pending_age_s=100, pending_fetch_expire_s=100)


def test_job_and_task_limits_come_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_JOB_TIMEOUT_S", "42")
    monkeypatch.setenv("QUMIND_TASK_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("QUMIND_FETCH__MAX_CONCURRENCY", "7")
    monkeypatch.setenv("QUMIND_SWEEP__STALE_PENDING_AGE_S", "90")

    settings = _load()

    assert (settings.job_timeout_s, settings.task_max_attempts) == (42, 5)
    assert settings.fetch.max_concurrency == 7
    assert settings.sweep.stale_pending_age_s == 90


def test_task_retry_backoff_defaults_stay_below_the_stale_queued_age() -> None:
    settings = _load()

    assert 0 < settings.task_retry_base_s <= settings.task_retry_max_s
    assert settings.task_retry_max_s < settings.sweep.stale_queued_job_age_s


def test_task_retry_backoff_comes_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_TASK_RETRY_BASE_S", "2")
    monkeypatch.setenv("QUMIND_TASK_RETRY_MAX_S", "30")

    settings = _load()

    assert (settings.task_retry_base_s, settings.task_retry_max_s) == (2, 30)


@pytest.mark.parametrize(
    ("base", "cap"),
    [("10", "5"), ("1", "600"), ("1", "9999")],  # cap below base; cap at/above stale queued age
)
def test_task_retry_backoff_rejects_inconsistent_bounds(
    monkeypatch: pytest.MonkeyPatch, base: str, cap: str
) -> None:
    monkeypatch.setenv("QUMIND_TASK_RETRY_BASE_S", base)
    monkeypatch.setenv("QUMIND_TASK_RETRY_MAX_S", cap)

    with pytest.raises(ValidationError):
        _load()


def test_webhook_settings_defaults_are_https_port_443_only() -> None:
    webhook = _load().webhook

    assert webhook.allowed_ports == (443,)
    assert webhook.max_attempts == 6
    assert webhook.egress_settings().allowed_ports == (443,)


def test_webhook_egress_policy_ignores_the_fetch_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_FETCH__ALLOWED_PORTS", "[443, 8443]")
    monkeypatch.setenv("QUMIND_FETCH__ALLOWED_HOSTS", '["files.example.com"]')

    settings = _load()

    assert settings.fetch.allowed_ports == (443, 8443)
    assert settings.webhook.egress_settings().allowed_ports == (443,)
    assert settings.webhook.egress_settings().allowed_hosts == ()


def test_webhook_ports_are_configurable_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_WEBHOOK__ALLOWED_PORTS", "[443, 8443]")

    assert _load().webhook.allowed_ports == (443, 8443)


@pytest.mark.parametrize(
    "changes",
    [
        {"allowed_ports": (0,)},
        {"allowed_ports": (70000,)},
        {"retry_base_s": 10.0, "retry_max_s": 5.0},
        {"max_attempts": 0},
    ],
)
def test_invalid_webhook_settings_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        WebhookSettings(**changes)  # type: ignore[arg-type]  # deliberately invalid values


def test_webhook_deny_cidrs_reach_the_egress_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_WEBHOOK__DENY_CIDRS", '["8.8.8.0/24"]')

    settings = _load().webhook

    assert settings.deny_cidrs == ("8.8.8.0/24",)
    assert settings.egress_settings().deny_cidrs == ("8.8.8.0/24",)


def test_invalid_webhook_deny_cidr_is_rejected() -> None:
    with pytest.raises(ValidationError):
        WebhookSettings(deny_cidrs=("not-a-cidr",))


def test_purge_settings_have_defaults_and_read_nested_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUMIND_PURGE__POLL_S", "2.5")

    settings = _load()

    assert settings.purge.poll_s == 2.5
    assert settings.purge.max_tries > settings.task_max_attempts
    assert settings.purge.task_timeout_s > settings.job_timeout_s


def test_rate_limit_settings_load_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_RATE_LIMIT__ENABLED", "false")
    monkeypatch.setenv("QUMIND_RATE_LIMIT__LIMIT", "5")
    monkeypatch.setenv("QUMIND_RATE_LIMIT__WINDOW_S", "10")

    limits = _load().rate_limit

    assert (limits.enabled, limits.limit, limits.window_s) == (False, 5, 10)

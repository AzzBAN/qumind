import base64
from pathlib import Path

import pytest
from pydantic import ValidationError

from qumind.core.config import Env, ModelRole, Settings, StructuredOutputMode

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

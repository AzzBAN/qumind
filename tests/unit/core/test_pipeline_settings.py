import os

import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsConfigDict

from qumind.core.config import PipelineSettings, Settings

_REQUIRED = {
    "QUMIND_DATABASE_URL": "postgresql+asyncpg://app:x@localhost:5432/qumind",
    "QUMIND_REDIS_URL": "redis://localhost:6379/0",
    "QUMIND_API_KEY_PEPPER": "fake-pepper",
    "QUMIND_SECRET_ENCRYPTION_KEY": "fake-encryption-key",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("QUMIND_"):
            monkeypatch.delenv(key)
    for key, value in _REQUIRED.items():
        monkeypatch.setenv(key, value)


class ExampleSettings(PipelineSettings):
    model_config = SettingsConfigDict(env_prefix="QUMIND_EXAMPLE_PIPELINE_")

    max_items: int = 5


@pytest.mark.parametrize("prefix", ["EXAMPLE_PIPELINE_", "OTHER_EXAMPLE_"])
def test_pipeline_settings_rejects_prefix_outside_qumind_namespace(prefix: str) -> None:
    with pytest.raises(TypeError, match="QUMIND_"):

        class Bad(PipelineSettings):
            model_config = SettingsConfigDict(env_prefix=prefix)


def test_pipeline_settings_rejects_bare_qumind_prefix() -> None:
    with pytest.raises(TypeError, match="bare"):

        class Bad(PipelineSettings):
            model_config = SettingsConfigDict(env_prefix="QUMIND_")


def test_pipeline_settings_rejects_prefix_without_trailing_underscore() -> None:
    with pytest.raises(TypeError, match="end with"):

        class Bad(PipelineSettings):
            model_config = SettingsConfigDict(env_prefix="QUMIND_EXAMPLE")


def test_pipeline_settings_rejects_subclass_without_prefix() -> None:
    with pytest.raises(TypeError, match="QUMIND_"):

        class Bad(PipelineSettings):
            max_items: int = 1


def test_subclass_reads_its_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_EXAMPLE_PIPELINE_MAX_ITEMS", "9")

    settings = ExampleSettings(_env_file=None)  # type: ignore[call-arg]  # pydantic-settings kwarg

    assert settings.max_items == 9


def test_core_settings_ignores_pipeline_prefixed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUMIND_EXAMPLE_PIPELINE_MAX_ITEMS", "9")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]  # pydantic-settings kwarg

    assert not hasattr(settings, "example_pipeline_max_items")


def test_pipeline_settings_are_frozen() -> None:
    settings = ExampleSettings(_env_file=None)  # type: ignore[call-arg]  # pydantic-settings kwarg

    with pytest.raises(ValidationError):
        settings.max_items = 2  # type: ignore[misc]  # frozen model

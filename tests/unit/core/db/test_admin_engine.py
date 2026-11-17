"""The privileged engine is opt-in: unset config fails fast, and only three modules build it."""

from pathlib import Path

import pytest
from pydantic import SecretStr

from qumind.core.config import Settings
from qumind.core.db.engine import create_admin_engine
from qumind.core.errors import ConfigurationError
from tests.unit.api.conftest import make_settings

_ALLOWED = {
    "qumind/core/runtime.py",
    "qumind/cli/admin.py",
    "qumind/core/db/engine.py",
}


def _without_admin_url() -> Settings:
    return make_settings().model_copy(update={"admin_database_url": None})


def test_settings_load_without_an_admin_database_url() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        database_url=SecretStr("postgresql+asyncpg://app:x@localhost/q"),
        redis_url=SecretStr("redis://localhost:6379/0"),
        api_key_pepper=SecretStr("p"),
        secret_encryption_key=SecretStr("k"),
    )

    assert settings.admin_database_url is None


def test_create_admin_engine_fails_fast_with_a_clear_error_when_unset() -> None:
    with pytest.raises(ConfigurationError) as raised:
        create_admin_engine(_without_admin_url())

    assert "QUMIND_ADMIN_DATABASE_URL" in raised.value.message


def test_create_admin_engine_is_only_referenced_by_the_privileged_entry_points() -> None:
    root = Path(__file__).resolve().parents[4]

    users = {
        path.relative_to(root).as_posix()
        for path in (root / "qumind").rglob("*.py")
        if "create_admin_engine" in path.read_text()
    }

    assert users == _ALLOWED

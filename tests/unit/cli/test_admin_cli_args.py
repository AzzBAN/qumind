import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from qumind.cli.main import app

runner = CliRunner()
BAD_UUID_CASES = [
    ["api-key", "create", "--client-app", "not-a-uuid"],
    ["api-key", "list", "--client-app", "123"],
    ["api-key", "revoke", "--client-app", str(uuid.uuid4()), "--key-id", "nope"],
    ["client-app", "set-webhook", "--client-app", "x", "--url", "https://x.test"],
]


@pytest.mark.parametrize("args", BAD_UUID_CASES)
def test_malformed_ids_are_usage_errors_before_any_database_access(args: list[str]) -> None:
    result = runner.invoke(app, args, env={})

    assert result.exit_code == 2
    assert "Traceback" not in result.output


def test_missing_required_options_are_usage_errors() -> None:
    result = runner.invoke(app, ["client-app", "create"], env={})

    assert result.exit_code == 2


def test_missing_configuration_fails_with_field_names_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    for var in (
        "QUMIND_DATABASE_URL",
        "QUMIND_ADMIN_DATABASE_URL",
        "QUMIND_REDIS_URL",
        "QUMIND_API_KEY_PEPPER",
        "QUMIND_SECRET_ENCRYPTION_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    result = runner.invoke(app, ["client-app", "create", "--name", "x"])

    assert result.exit_code == 1
    assert "database_url" in result.output
    assert "Traceback" not in result.output


def test_missing_admin_database_url_fails_with_a_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("QUMIND_ADMIN_DATABASE_URL", raising=False)
    for var, value in {
        "QUMIND_DATABASE_URL": "postgresql+asyncpg://app:x@localhost/q",
        "QUMIND_REDIS_URL": "redis://localhost:6379/0",
        "QUMIND_API_KEY_PEPPER": "p",
        "QUMIND_SECRET_ENCRYPTION_KEY": "k",
    }.items():
        monkeypatch.setenv(var, value)

    result = runner.invoke(app, ["client-app", "create", "--name", "x"])

    assert result.exit_code == 1
    assert "QUMIND_ADMIN_DATABASE_URL" in result.output
    assert "Traceback" not in result.output


def test_top_level_help_lists_admin_groups() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "client-app" in result.output
    assert "api-key" in result.output

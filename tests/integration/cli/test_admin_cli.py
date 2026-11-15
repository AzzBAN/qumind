import asyncio
import base64
import os
import re
import uuid
from pathlib import Path

import pytest
from pydantic import SecretStr
from sqlalchemy import text
from typer.testing import CliRunner, Result

from qumind.cli.main import app
from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.keys import hash_key
from qumind.core.auth.secrets import decrypt_secret
from qumind.core.auth.service import AuthService
from qumind.core.db.engine import create_engine
from qumind.core.db.session import Database
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine

pytestmark = pytest.mark.integration

PEPPER = "cli-test-pepper"
ENC_KEY = base64.urlsafe_b64encode(os.urandom(32)).decode()
KEY_RE = re.compile(r"qmk_[0-9A-Za-z]{43}")
UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def _env(urls: DbUrls) -> dict[str, str]:
    return {
        "QUMIND_ENV": "test",
        "QUMIND_DATABASE_URL": urls.app,
        "QUMIND_ADMIN_DATABASE_URL": urls.owner,
        "QUMIND_REDIS_URL": "redis://localhost:6379/0",
        "QUMIND_API_KEY_PEPPER": PEPPER,
        "QUMIND_SECRET_ENCRYPTION_KEY": ENC_KEY,
    }


@pytest.fixture(autouse=True)
def clean_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run every CLI call from an empty directory so Settings never reads a developer .env."""
    cwd = tmp_path / "clean_cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


async def _cli(urls: DbUrls, *args: str) -> Result:
    # The CLI runs its own event loop, so invoke it off the test's loop.
    return await asyncio.to_thread(CliRunner().invoke, app, list(args), env=_env(urls))


def _field(result: Result, name: str) -> str:
    match = re.search(rf"^{name}: (.+)$", result.stdout, re.MULTILINE)
    assert match, result.stdout
    return match.group(1)


async def _new_client_app(urls: DbUrls, name: str = "demo") -> str:
    result = await _cli(urls, "client-app", "create", "--name", name)
    assert result.exit_code == 0, result.stderr
    return _field(result, "client_app_id")


async def _new_key(urls: DbUrls, app_id: str, label: str | None = None) -> tuple[str, str]:
    args = ["api-key", "create", "--client-app", app_id]
    if label:
        args += ["--label", label]
    result = await _cli(urls, *args)
    assert result.exit_code == 0, result.stderr
    return _field(result, "api_key_id"), _field(result, "api_key")


async def _resolves(urls: DbUrls, raw: str) -> bool:
    db = Database(create_engine(SecretStr(urls.app), pool_size=1))
    try:
        await AuthService(db.control_plane_session, SecretStr(PEPPER)).resolve_api_key(raw)
    except InvalidApiKey:
        return False
    finally:
        await db.dispose()
    return True


async def test_api_key_create_prints_key_once_and_stores_hash_only(migrated_db: DbUrls) -> None:
    app_id = await _new_client_app(migrated_db)

    result = await _cli(migrated_db, "api-key", "create", "--client-app", app_id)

    assert result.exit_code == 0, result.stderr
    raw = _field(result, "api_key")
    assert len(KEY_RE.findall(result.stdout)) == 1
    async with owner_engine(migrated_db) as engine, engine.connect() as conn:
        rows = (await conn.execute(text("SELECT * FROM api_key"))).mappings().all()
    assert len(rows) == 1
    assert rows[0]["key_hash"] == hash_key(raw, SecretStr(PEPPER))
    assert raw not in [str(v) for v in rows[0].values()]
    assert await _resolves(migrated_db, raw)
    listed = await _cli(migrated_db, "api-key", "list", "--client-app", app_id)
    assert raw not in listed.stdout + listed.stderr


async def test_list_shows_metadata_but_never_secrets_or_hashes(migrated_db: DbUrls) -> None:
    app_id = await _new_client_app(migrated_db)
    key_id, raw = await _new_key(migrated_db, app_id, "ci")
    digest = hash_key(raw, SecretStr(PEPPER))

    result = await _cli(migrated_db, "api-key", "list", "--client-app", app_id)

    out = result.stdout + result.stderr
    assert result.exit_code == 0
    assert key_id in out
    assert raw[:8] in out
    assert app_id in out
    assert "active" in out
    assert raw not in out
    assert digest.hex() not in out
    assert base64.b64encode(digest).decode() not in out
    assert "\\x" not in out


async def test_revoke_key(migrated_db: DbUrls) -> None:
    app_id = await _new_client_app(migrated_db)
    key_id, raw = await _new_key(migrated_db, app_id)
    assert await _resolves(migrated_db, raw)

    result = await _cli(
        migrated_db, "api-key", "revoke", "--client-app", app_id, "--key-id", key_id
    )

    assert result.exit_code == 0, result.stderr
    assert not await _resolves(migrated_db, raw)
    listed = await _cli(migrated_db, "api-key", "list", "--client-app", app_id)
    assert "revoked" in listed.stdout


async def test_revoking_with_another_apps_id_fails_cleanly(migrated_db: DbUrls) -> None:
    app_a = await _new_client_app(migrated_db, "a")
    app_b = await _new_client_app(migrated_db, "b")
    key_id, raw = await _new_key(migrated_db, app_a)

    cross = await _cli(migrated_db, "api-key", "revoke", "--client-app", app_b, "--key-id", key_id)

    assert cross.exit_code == 1
    assert "Traceback" not in cross.stderr
    assert await _resolves(migrated_db, raw)


async def test_revoking_an_already_revoked_key_fails_cleanly(migrated_db: DbUrls) -> None:
    app_id = await _new_client_app(migrated_db)
    key_id, raw = await _new_key(migrated_db, app_id)
    args = ("api-key", "revoke", "--client-app", app_id, "--key-id", key_id)
    first = await _cli(migrated_db, *args)
    assert first.exit_code == 0, first.stderr

    second = await _cli(migrated_db, *args)

    assert second.exit_code == 1
    assert "Traceback" not in second.stderr + second.stdout
    assert key_id not in second.stderr
    assert not await _resolves(migrated_db, raw)


async def test_cli_runs_fromclean_cwd_and_ignores_dotenv_elsewhere(
    migrated_db: DbUrls, clean_cwd: Path, tmp_path: Path
) -> None:
    elsewhere = tmp_path / "repo_root"
    elsewhere.mkdir()
    (elsewhere / ".env").write_text("QUMIND_DATABASE_URL=postgresql://bogus:bogus@invalid/none\n")

    result = await _cli(migrated_db, "client-app", "create", "--name", "guard")

    assert Path.cwd() == clean_cwd
    assert not (Path.cwd() / ".env").exists()
    assert result.exit_code == 0, result.stderr


async def test_set_webhook_round_trips_encrypted_secret(migrated_db: DbUrls) -> None:
    app_id = await _new_client_app(migrated_db)

    result = await _cli(
        migrated_db,
        "client-app",
        "set-webhook",
        "--client-app",
        app_id,
        "--url",
        "https://example.test/hook",
    )

    assert result.exit_code == 0, result.stderr
    secret = _field(result, "webhook_secret")
    async with owner_engine(migrated_db) as engine, engine.connect() as conn:
        row = (
            await conn.execute(
                text("SELECT webhook_url, webhook_secret FROM client_app WHERE id = :i"),
                {"i": uuid.UUID(app_id)},
            )
        ).one()
    assert row.webhook_url == "https://example.test/hook"
    assert secret.encode() not in bytes(row.webhook_secret)
    decrypted = decrypt_secret(
        bytes(row.webhook_secret), SecretStr(ENC_KEY), uuid.UUID(app_id).bytes
    )
    assert decrypted == secret


async def test_set_webhook_rejects_non_http_url(migrated_db: DbUrls) -> None:
    app_id = await _new_client_app(migrated_db)

    result = await _cli(
        migrated_db, "client-app", "set-webhook", "--client-app", app_id, "--url", "ftp://x"
    )

    assert result.exit_code == 1
    assert "Traceback" not in result.stderr
    assert "webhook URL" in result.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["api-key", "create"],
        ["api-key", "list"],
        ["api-key", "revoke", "--key-id", str(uuid.uuid4())],
        ["client-app", "set-webhook", "--url", "https://x.test"],
    ],
    ids=["create", "list", "revoke", "set-webhook"],
)
async def test_unknown_client_app_fails_with_client_safe_message(
    migrated_db: DbUrls, args: list[str]
) -> None:
    missing = str(uuid.uuid4())

    result = await _cli(migrated_db, *args, "--client-app", missing)

    assert result.exit_code == 1
    assert "Client app not found" in result.stderr
    assert "Traceback" not in result.stderr + result.stdout
    assert missing not in result.stderr

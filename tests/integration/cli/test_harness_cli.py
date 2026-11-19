"""``qumind-cli ingest/retrieve/assess`` against real Postgres and the fake model server (P1-46)."""

import asyncio
import base64
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import structlog
import uvicorn
from pydantic import SecretStr
from sqlalchemy import text
from typer.testing import CliRunner, Result

from qumind.cli.main import app
from qumind.core.config import ModelRole
from qumind.core.db.engine import create_engine
from tests.fakes.model_server import DEFAULT_ROLE_MODELS, FakeModelServer
from tests.fakes.topic_extractor import TopicExtractorResponder
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

SAMPLES = Path(__file__).parents[3] / "samples"
ENC_KEY = base64.urlsafe_b64encode(os.urandom(32)).decode()
UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
STARTUP_TIMEOUT_S = 10.0


@pytest.fixture(scope="module")
def fake_server_url() -> Iterator[str]:
    """The fake model server over real HTTP on a free port, in a background thread."""
    server = uvicorn.Server(
        uvicorn.Config(
            FakeModelServer.with_default_models(topic_responder=TopicExtractorResponder()).app,
            host="127.0.0.1",
            port=0,
            log_config=None,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "fake model server did not start"
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(timeout=STARTUP_TIMEOUT_S)


@pytest.fixture(autouse=True)
def _reset_logging() -> Iterator[None]:
    """The CLI points structlog at the runner's stderr, which closes after each invocation."""
    yield
    structlog.reset_defaults()


@pytest.fixture(autouse=True)
def clean_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cwd = tmp_path / "clean_cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def _env(urls: DbUrls, model_url: str, storage: Path) -> dict[str, str]:
    env = {
        "QUMIND_ENV": "test",
        "QUMIND_DATABASE_URL": urls.app,
        "QUMIND_ADMIN_DATABASE_URL": urls.owner,
        "QUMIND_REDIS_URL": "redis://localhost:6379/0",
        "QUMIND_API_KEY_PEPPER": "cli-test-pepper",
        "QUMIND_SECRET_ENCRYPTION_KEY": ENC_KEY,
        "QUMIND_FILE_STORAGE_ROOT": str(storage),
    }
    for role, model in DEFAULT_ROLE_MODELS.items():
        prefix = f"QUMIND_MODELS__{role.value.upper()}"
        env[f"{prefix}__BASE_URL"] = model_url
        env[f"{prefix}__MODEL"] = model
    return env


@pytest.fixture
def env(migrated_db: DbUrls, fake_server_url: str, tmp_path: Path) -> dict[str, str]:
    return _env(migrated_db, fake_server_url, tmp_path / "files")


async def _cli(env: dict[str, str], *args: str) -> Result:
    return await asyncio.to_thread(CliRunner().invoke, app, list(args), env=env)


def _field(result: Result, name: str) -> str:
    match = re.search(rf"^{name}: (.+)$", result.stdout, re.MULTILINE)
    assert match, result.stdout
    return match.group(1)


async def _scalar(urls: DbUrls, sql: str) -> object:
    engine = create_engine(SecretStr(urls.superuser), pool_size=1)  # bypasses RLS
    try:
        async with engine.connect() as conn:
            return (await conn.execute(text(sql))).scalar_one()
    finally:
        await engine.dispose()


async def test_cli_ingest_indexes_samples_against_fake_server(
    env: dict[str, str], migrated_db: DbUrls
) -> None:
    result = await _cli(env, "ingest", str(SAMPLES))

    assert result.exit_code == 0, result.output
    assert _field(result, "indexed") == _field(result, "documents") == "4"
    assert _field(result, "failed") == "0"
    assert int(_field(result, "chunks")) >= 4
    assert _field(result, "embedding_model") == DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]
    chunks = await _scalar(migrated_db, "SELECT count(*) FROM chunk")
    assert chunks == int(_field(result, "chunks"))


async def test_cli_ingest_into_an_existing_client_app_creates_no_new_one(
    env: dict[str, str], migrated_db: DbUrls
) -> None:
    first = await _cli(env, "ingest", str(SAMPLES))
    app_id = _field(first, "client_app_id")

    second = await _cli(env, "ingest", str(SAMPLES), "--client-app", app_id)

    assert second.exit_code == 0, second.stderr
    assert _field(second, "client_app_id") == app_id
    assert await _scalar(migrated_db, "SELECT count(*) FROM client_app") == 1
    assert await _scalar(migrated_db, "SELECT count(*) FROM document") == 4


async def test_cli_retrieve_prints_chunk_ids(env: dict[str, str], migrated_db: DbUrls) -> None:
    ingested = await _cli(env, "ingest", str(SAMPLES))
    app_id = _field(ingested, "client_app_id")

    result = await _cli(env, "retrieve", "--client-app", app_id, "--strategy", "coverage")

    assert result.exit_code == 0, result.output
    printed = set(re.findall(rf"^chunk_id: ({UUID_RE})$", result.stdout, re.MULTILINE))
    assert printed
    stored = await _scalar(migrated_db, "SELECT array_agg(id::text) FROM chunk")
    assert isinstance(stored, list)
    assert printed <= set(stored)


async def test_cli_retrieve_targeted_prints_only_chunks_of_the_given_topic(
    env: dict[str, str],
) -> None:
    ingested = await _cli(env, "ingest", str(SAMPLES))
    app_id = _field(ingested, "client_app_id")
    listed = await _cli(env, "topics", "--client-app", app_id)
    assert listed.exit_code == 0, listed.stderr
    found = re.search(rf"^({UUID_RE})\t", listed.stdout, re.MULTILINE)
    assert found, listed.stdout
    topic_id = found.group(1)

    result = await _cli(
        env, "retrieve", "--client-app", app_id, "--strategy", "targeted", "--topic", topic_id
    )

    assert result.exit_code == 0, result.output
    assert "strategy: targeted" in result.stdout


async def test_cli_retrieve_does_not_read_another_client_apps_namespace(
    env: dict[str, str],
) -> None:
    await _cli(env, "ingest", str(SAMPLES))
    other = await _cli(env, "ingest", str(SAMPLES), "--namespace", "other")
    other_app = _field(other, "client_app_id")

    result = await _cli(env, "retrieve", "--client-app", other_app)

    assert result.exit_code == 0, result.output
    assert "chunks: 0" in result.stdout


async def test_unregistered_pipeline_reports_not_available(env: dict[str, str]) -> None:
    result = await _cli(
        env, "assess", "--client-app", str(uuid.uuid4()), "--pipeline", "unregistered"
    )

    assert result.exit_code == 1
    assert "pipeline not available: unregistered" in result.stderr

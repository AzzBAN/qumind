"""``qumind-cli`` local harness commands against real Postgres and the fake model server."""

import asyncio
import base64
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import structlog
import uvicorn
from pydantic import SecretStr
from sqlalchemy import text
from typer.testing import CliRunner, Result

from qumind.api.v1.retrievals import RetrievalResponse
from qumind.api.v1.similarity import SimilarityPairsResponse
from qumind.cli.main import app
from qumind.core.config import DEFAULT_EMBEDDING_DIMENSIONS, ModelRole
from qumind.core.db.engine import create_engine
from qumind.pipelines.grounded_generation.schemas import GroundedGenerationOutput
from qumind.pipelines.grounding_check.schemas import GroundingCheckOutput
from tests.fakes.embedder import FakeEmbedder
from tests.fakes.generator import GeneratorResponder
from tests.fakes.model_server import DEFAULT_ROLE_MODELS, FakeModelServer
from tests.fakes.topic_extractor import TopicExtractorResponder
from tests.fakes.verifier import VerifierResponder
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

SAMPLES = Path(__file__).parents[3] / "samples"
ENC_KEY = base64.urlsafe_b64encode(os.urandom(32)).decode()
UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
STARTUP_TIMEOUT_S = 10.0


@pytest.fixture(scope="module")
def fake_server_url() -> Iterator[str]:
    """The fake model server over real HTTP on a free port, in a background thread."""
    fake_server = FakeModelServer(
        chat_models={
            DEFAULT_ROLE_MODELS[ModelRole.GENERATOR]: GeneratorResponder(),
            DEFAULT_ROLE_MODELS[ModelRole.VERIFIER]: VerifierResponder(),
            DEFAULT_ROLE_MODELS[ModelRole.TOPIC_EXTRACTOR]: TopicExtractorResponder(),
        },
        embedding_models={
            DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]: FakeEmbedder(DEFAULT_EMBEDDING_DIMENSIONS)
        },
    )
    server = uvicorn.Server(
        uvicorn.Config(fake_server.app, host="127.0.0.1", port=0, log_config=None)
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


async def test_cli_retrieve_prints_route_shape_json(
    env: dict[str, str], migrated_db: DbUrls
) -> None:
    ingested = await _cli(env, "ingest", str(SAMPLES))
    app_id = _field(ingested, "client_app_id")

    without_text = await _cli(env, "retrieve", "--client-app", app_id)
    assert without_text.exit_code == 0, without_text.output
    payload = json.loads(without_text.stdout)
    parsed = RetrievalResponse.model_validate(payload)
    assert parsed.strategy_used == "full_scope"
    assert parsed.embedding_model == DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]
    assert parsed.chunks
    assert all("text" not in chunk for chunk in payload["chunks"])
    assert payload["metadata"]["total_tokens"] == sum(c.token_count for c in parsed.chunks)
    stored = await _scalar(migrated_db, "SELECT array_agg(id::text) FROM chunk")
    assert isinstance(stored, list)
    assert {str(c.chunk_id) for c in parsed.chunks} <= set(stored)

    with_text = await _cli(
        env, "retrieve", "--client-app", app_id, "--strategy", "coverage", "--include-text"
    )
    assert with_text.exit_code == 0, with_text.output
    payload_with_text = json.loads(with_text.stdout)
    parsed_with_text = RetrievalResponse.model_validate(payload_with_text)
    assert parsed_with_text.strategy_used == "coverage"
    assert all(chunk.get("text") for chunk in payload_with_text["chunks"])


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
    parsed = RetrievalResponse.model_validate(json.loads(result.stdout))
    assert parsed.strategy_used == "targeted"
    assert parsed.chunks
    assert all(uuid.UUID(topic_id) in chunk.topic_ids for chunk in parsed.chunks)


async def test_cli_retrieve_does_not_read_another_client_apps_namespace(
    env: dict[str, str],
) -> None:
    await _cli(env, "ingest", str(SAMPLES))
    other = await _cli(env, "ingest", str(SAMPLES), "--namespace", "other")
    other_app = _field(other, "client_app_id")

    result = await _cli(env, "retrieve", "--client-app", other_app)

    assert result.exit_code == 1
    assert not result.stdout.strip()
    assert "namespace" in result.stderr.lower()


async def test_cli_run_unknown_pipeline_reports_not_available(
    env: dict[str, str], tmp_path: Path
) -> None:
    result = await _cli(
        env,
        "run",
        "--client-app",
        str(uuid.uuid4()),
        "--pipeline",
        "unregistered",
        "--input",
        str(tmp_path / "unused.json"),
    )

    assert result.exit_code == 1
    assert "pipeline not available: unregistered" in result.stderr


async def test_cli_run_grounding_check_prints_valid_output(
    env: dict[str, str], tmp_path: Path
) -> None:
    ingested = await _cli(env, "ingest", str(SAMPLES))
    assert ingested.exit_code == 0, ingested.output
    app_id = _field(ingested, "client_app_id")

    retrieved = await _cli(env, "retrieve", "--client-app", app_id, "--include-text")
    assert retrieved.exit_code == 0, retrieved.output
    chunks = json.loads(retrieved.stdout)["chunks"]
    first = chunks[0]
    chunk_id = first["chunk_id"]
    claim_text = first["text"].strip()[:200]

    job_file = tmp_path / "grounding_check.json"
    job_file.write_text(
        json.dumps(
            {
                "collection_keys": ["samples"],
                "items": [
                    {"item_key": "supported-1", "claim": claim_text, "chunk_ids": [chunk_id]},
                    {
                        "item_key": "insufficient-1",
                        "claim": "Zebras orbit Jupiter every Tuesday.",
                        "chunk_ids": [chunk_id],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    result = await _cli(
        env,
        "run",
        "--client-app",
        app_id,
        "--pipeline",
        "grounding_check",
        "--input",
        str(job_file),
    )

    assert result.exit_code == 0, result.output
    envelope = json.loads(result.stdout)
    assert envelope["status"] == "succeeded"
    assert envelope["pipeline"] == "grounding_check"
    assert envelope["error"] is None
    output = GroundingCheckOutput.model_validate(envelope["output"])
    by_key = {item.item_key: item for item in output.items}
    assert by_key["supported-1"].verdict == "supported"
    assert uuid.UUID(chunk_id) in by_key["supported-1"].relied_on_chunk_ids
    assert by_key["insufficient-1"].verdict == "insufficient"
    assert by_key["insufficient-1"].relied_on_chunk_ids == ()


async def test_cli_run_grounded_generation_prints_valid_output(
    env: dict[str, str], tmp_path: Path
) -> None:
    ingested = await _cli(env, "ingest", str(SAMPLES))
    assert ingested.exit_code == 0, ingested.output
    app_id = _field(ingested, "client_app_id")

    retrieved = await _cli(env, "retrieve", "--client-app", app_id)
    assert retrieved.exit_code == 0, retrieved.output
    chunk_id = json.loads(retrieved.stdout)["chunks"][0]["chunk_id"]

    job_payload: dict[str, Any] = {
        "collection_keys": ["samples"],
        "schema": {
            "type": "object",
            "properties": {"statement": {"type": "string", "maxLength": 300}},
            "required": ["statement"],
        },
        "tasks": [
            {
                "task_key": "t1",
                "instruction": "Summarize one fact supported by the source.",
                "chunk_ids": [chunk_id],
                "count": 1,
            }
        ],
        "verification": "required",
    }
    job_file = tmp_path / "grounded_generation.json"
    job_file.write_text(json.dumps(job_payload), encoding="utf-8")

    result = await _cli(
        env,
        "run",
        "--client-app",
        app_id,
        "--pipeline",
        "grounded_generation",
        "--input",
        str(job_file),
    )

    assert result.exit_code == 0, result.output
    envelope = json.loads(result.stdout)
    assert envelope["status"] == "succeeded"
    output = GroundedGenerationOutput.model_validate(envelope["output"])
    assert len(output.tasks) == 1
    assert output.tasks[0].returned == 1
    assert output.tasks[0].results[0].grounding.status == "supported"
    assert output.tasks[0].results[0].source_chunk_ids == (uuid.UUID(chunk_id),)


async def test_cli_similarity_prints_pairs(
    env: dict[str, str], migrated_db: DbUrls, tmp_path: Path
) -> None:
    ingested = await _cli(env, "ingest", str(SAMPLES))
    assert ingested.exit_code == 0, ingested.output
    app_id = _field(ingested, "client_app_id")

    before_events = await _scalar(
        migrated_db, "SELECT count(*) FROM usage_event WHERE source = 'request'"
    )
    assert before_events == 0

    result = await _cli(
        env,
        "similarity",
        "--client-app",
        app_id,
        "--min-score",
        "0.0",
        "--text",
        "Photosynthesis converts light into chemical energy.",
        "--text",
        "Photosynthesis converts light into chemical energy.",
        "--text",
        "Volcanic eruptions shape basalt islands.",
    )

    assert result.exit_code == 0, result.output
    parsed = SimilarityPairsResponse.model_validate(json.loads(result.stdout))
    assert parsed.embedding_model == DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]
    assert parsed.pairs
    scores = [pair.score for pair in parsed.pairs]
    assert scores == sorted(scores, reverse=True)
    assert parsed.pairs[0].a == 0
    assert parsed.pairs[0].b == 1
    assert parsed.pairs[0].score == pytest.approx(1.0)

    after_flag_events = await _scalar(
        migrated_db, "SELECT count(*) FROM usage_event WHERE source = 'request'"
    )
    assert after_flag_events == 1

    # Also verify --input FILE with cross-set against
    sim_file = tmp_path / "similarity.json"
    sim_file.write_text(
        json.dumps(
            {
                "texts": ["Water boils at 100 degrees Celsius."],
                "against": [
                    "Water boils at 100 degrees Celsius.",
                    "Basalt forms from cooling lava.",
                ],
                "min_score": 0.0,
                "max_pairs": 1,
            }
        ),
        encoding="utf-8",
    )
    file_result = await _cli(env, "similarity", "--client-app", app_id, "--input", str(sim_file))
    assert file_result.exit_code == 0, file_result.output
    parsed_file = SimilarityPairsResponse.model_validate(json.loads(file_result.stdout))
    assert len(parsed_file.pairs) == 1
    assert parsed_file.pairs[0].a == 0
    assert parsed_file.pairs[0].b == 0
    assert parsed_file.pairs[0].score == pytest.approx(1.0)

    after_file_events = await _scalar(
        migrated_db, "SELECT count(*) FROM usage_event WHERE source = 'request'"
    )
    assert after_file_events == 2

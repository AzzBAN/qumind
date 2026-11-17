"""Eval stack configuration: local-model guard and settings (no database, no servers)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from evals.database import EvalDatabaseUrls
from evals.errors import EvalError
from evals.stack import (
    check_local_models,
    eval_settings,
    fake_role_models,
    is_self_hosted,
    open_stack,
)
from qumind.core.config import Env, ModelRole, ModelRoleSettings
from tests.fakes.model_server import DEFAULT_ROLE_MODELS

URLS = EvalDatabaseUrls(
    app="postgresql+asyncpg://app:pw@127.0.0.1:5432/qumind",
    owner="postgresql+asyncpg://owner:pw@127.0.0.1:5432/qumind",
)


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:11434/v1", True),
        ("http://127.0.0.1:8000/v1", True),
        ("http://10.0.4.7:8000/v1", True),
        ("http://192.168.1.20:8000/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://vllm:8000/v1", True),
        ("http://gpu-box.local:8000/v1", True),
        ("http://ollama.internal/v1", True),
        ("https://api.openai.com/v1", False),
        ("https://inference.example.com/v1", False),
        ("http://8.8.8.8/v1", False),
        ("not a url", False),
    ],
)
def test_is_self_hosted(base_url: str, expected: bool) -> None:
    assert is_self_hosted(base_url) is expected


def _role(base_url: str) -> ModelRoleSettings:
    return ModelRoleSettings(base_url=base_url, model="some-model")


def test_local_models_accept_self_hosted_roles() -> None:
    local = _role("http://localhost:8000/v1")

    check_local_models({ModelRole.EMBEDDER: local, ModelRole.TOPIC_EXTRACTOR: local})


def test_local_models_refuse_a_hosted_role() -> None:
    models = {
        ModelRole.EMBEDDER: _role("http://localhost:8000/v1"),
        ModelRole.TOPIC_EXTRACTOR: _role("https://api.example.com/v1"),
    }

    with pytest.raises(EvalError, match="topic_extractor"):
        check_local_models(models)


def test_local_models_need_the_indexing_roles() -> None:
    with pytest.raises(EvalError, match="embedder, topic_extractor"):
        check_local_models({})


def test_fake_role_models_point_every_role_at_the_fake_server() -> None:
    models = fake_role_models("http://127.0.0.1:9999/v1")

    assert {role: cfg.model for role, cfg in models.items()} == dict(DEFAULT_ROLE_MODELS)
    assert {cfg.base_url for cfg in models.values()} == {"http://127.0.0.1:9999/v1"}


def test_eval_settings_use_the_eval_database_and_given_models(tmp_path: Path) -> None:
    models = fake_role_models("http://127.0.0.1:9999/v1")

    settings = eval_settings(URLS, tmp_path, models)

    assert settings.env is Env.TEST
    assert settings.database_url.get_secret_value() == URLS.app
    assert settings.admin_database_url is not None
    assert settings.admin_database_url.get_secret_value() == URLS.owner
    assert settings.file_storage_root == tmp_path
    assert settings.models == models


def test_eval_settings_read_tuning_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUMIND_TOPICS__MERGE_SIMILARITY_THRESHOLD", "0.7")
    monkeypatch.setenv("QUMIND_DATABASE_URL", "postgresql+asyncpg://real:pw@prod-db/qumind")

    settings = eval_settings(URLS, tmp_path, fake_role_models("http://127.0.0.1:1/v1"))

    assert settings.topics.merge_similarity_threshold == 0.7
    assert settings.database_url.get_secret_value() == URLS.app


async def test_open_stack_refuses_hosted_local_models_before_any_engine_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for role, url in (
        ("EMBEDDER", "http://localhost:1/v1"),
        ("TOPIC_EXTRACTOR", "https://x.ai/v1"),
    ):
        monkeypatch.setenv(f"QUMIND_MODELS__{role}__BASE_URL", url)
        monkeypatch.setenv(f"QUMIND_MODELS__{role}__MODEL", "m")

    @asynccontextmanager
    async def no_database() -> AsyncIterator[EvalDatabaseUrls]:
        yield URLS

    with pytest.raises(EvalError, match="not self-hosted: topic_extractor"):
        async with open_stack("local", no_database, ()):
            pytest.fail("the stack must not open")

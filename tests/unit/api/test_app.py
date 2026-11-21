"""Production wiring in ``build_app``: startup warnings (no DB, Redis, or model calls made)."""

import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from structlog.testing import capture_logs

from qumind.api.app import build_app
from qumind.core.config import Env, ModelRole, ModelRoleSettings
from qumind.core.errors import ConfigurationError
from qumind.core.jobs.errors import PipelineRoleNotConfigured
from qumind.core.llm.startup import AUTH_MISSING_EVENT
from tests.unit.api.conftest import make_settings

SECRET_KEY = "sk-local-very-secret-token"  # noqa: S105  # fake key, checked absent from logs


def role(api_key: str | None) -> ModelRoleSettings:
    return ModelRoleSettings(
        base_url="http://models.internal/v1",
        model="some-model",
        api_key=SecretStr(api_key) if api_key is not None else None,
    )


async def build_and_close(env: Env, models: dict[ModelRole, ModelRoleSettings]) -> FastAPI:
    settings = make_settings(env).model_copy(update={"models": models})
    app = build_app(settings)
    async with app.router.lifespan_context(app):
        pass
    return app


async def test_build_app_warns_once_in_production_for_roles_without_api_key() -> None:
    models = {
        ModelRole.GENERATOR: role(None),
        ModelRole.VERIFIER: role(SECRET_KEY),
        ModelRole.EMBEDDER: role(SECRET_KEY),
    }

    with capture_logs() as logs:
        await build_and_close(Env.PRODUCTION, models)

    (entry,) = [e for e in logs if e["event"] == AUTH_MISSING_EVENT]
    assert entry["roles"] == ["generator"]
    assert SECRET_KEY not in repr(logs)


async def test_build_app_does_not_warn_in_development() -> None:
    with capture_logs() as logs:
        await build_and_close(
            Env.DEVELOPMENT,
            {
                ModelRole.GENERATOR: role(None),
                ModelRole.VERIFIER: role(None),
                ModelRole.EMBEDDER: role(None),
            },
        )

    assert [e for e in logs if e["event"] == AUTH_MISSING_EVENT] == []


@pytest.mark.parametrize(
    ("missing_role", "expected_pipelines"),
    [
        (ModelRole.GENERATOR, {"grounded_generation"}),
        (ModelRole.VERIFIER, {"grounded_generation", "grounding_check"}),
    ],
)
def test_api_refuses_start_when_pipeline_role_missing(
    missing_role: ModelRole, expected_pipelines: set[str]
) -> None:
    models = {
        r: role(SECRET_KEY)
        for r in (ModelRole.EMBEDDER, ModelRole.GENERATOR, ModelRole.VERIFIER)
        if r is not missing_role
    }
    settings = make_settings(Env.DEVELOPMENT).model_copy(update={"models": models})

    with pytest.raises(PipelineRoleNotConfigured) as raised:
        build_app(settings)

    err = raised.value
    assert isinstance(err, ConfigurationError)
    assert err.role is missing_role
    assert err.pipeline in expected_pipelines
    assert err.data == {"pipeline": err.pipeline, "role": missing_role.value}
    assert err.pipeline in err.message
    assert missing_role.value in err.message

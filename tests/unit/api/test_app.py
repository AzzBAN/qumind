"""Production wiring in ``build_app``: startup warnings (no DB, Redis, or model calls made)."""

from fastapi import FastAPI
from pydantic import SecretStr
from structlog.testing import capture_logs

from qumind.api.app import build_app
from qumind.core.config import Env, ModelRole, ModelRoleSettings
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
    models = {ModelRole.GENERATOR: role(None), ModelRole.EMBEDDER: role(SECRET_KEY)}

    with capture_logs() as logs:
        await build_and_close(Env.PRODUCTION, models)

    (entry,) = [e for e in logs if e["event"] == AUTH_MISSING_EVENT]
    assert entry["roles"] == ["generator"]
    assert SECRET_KEY not in repr(logs)


async def test_build_app_does_not_warn_in_development() -> None:
    with capture_logs() as logs:
        await build_and_close(
            Env.DEVELOPMENT, {ModelRole.GENERATOR: role(None), ModelRole.EMBEDDER: role(None)}
        )

    assert [e for e in logs if e["event"] == AUTH_MISSING_EVENT] == []

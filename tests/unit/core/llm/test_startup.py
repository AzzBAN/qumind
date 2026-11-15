"""Startup warning for model roles without server auth in production (optional but loud)."""

from pydantic import SecretStr
from structlog.testing import capture_logs

from qumind.core.config import Env, ModelRole, ModelRoleSettings, Settings
from qumind.core.llm.startup import AUTH_MISSING_EVENT, warn_unauthenticated_model_roles

SECRET_KEY = "sk-local-very-secret-token"  # noqa: S105  # fake key, checked absent from logs
CREDENTIAL_URL = "http://user:url-password@gen.internal:8000/v1"


def role(*, api_key: str | None, base_url: str = "http://models.internal/v1") -> ModelRoleSettings:
    return ModelRoleSettings(
        base_url=base_url,
        model="some-model",
        api_key=SecretStr(api_key) if api_key is not None else None,
    )


def settings(env: Env, models: dict[ModelRole, ModelRoleSettings]) -> Settings:
    return Settings.model_construct(env=env, models=models)


def auth_warnings(logs: list[dict[str, object]]) -> list[dict[str, object]]:
    return [e for e in logs if e["event"] == AUTH_MISSING_EVENT]


def test_warns_in_production_listing_roles_without_api_key() -> None:
    config = settings(
        Env.PRODUCTION,
        {
            ModelRole.VERIFIER: role(api_key=None),
            ModelRole.GENERATOR: role(api_key=None, base_url=CREDENTIAL_URL),
            ModelRole.EMBEDDER: role(api_key=SECRET_KEY),
        },
    )

    with capture_logs() as logs:
        missing = warn_unauthenticated_model_roles(config)

    (entry,) = auth_warnings(logs)
    assert entry["log_level"] == "warning"
    assert entry["roles"] == ["generator", "verifier"]
    assert missing == (ModelRole.GENERATOR, ModelRole.VERIFIER)


def test_warning_never_contains_urls_or_secrets() -> None:
    config = settings(
        Env.PRODUCTION,
        {
            ModelRole.GENERATOR: role(api_key=None, base_url=CREDENTIAL_URL),
            ModelRole.EMBEDDER: role(api_key=SECRET_KEY, base_url=CREDENTIAL_URL),
        },
    )

    with capture_logs() as logs:
        warn_unauthenticated_model_roles(config)

    rendered = repr(logs)
    assert auth_warnings(logs)
    assert SECRET_KEY not in rendered
    assert "url-password" not in rendered
    assert "gen.internal" not in rendered


def test_silent_in_production_when_every_role_has_an_api_key() -> None:
    config = settings(
        Env.PRODUCTION,
        {ModelRole.GENERATOR: role(api_key=SECRET_KEY), ModelRole.EMBEDDER: role(api_key="k2")},
    )

    with capture_logs() as logs:
        missing = warn_unauthenticated_model_roles(config)

    assert logs == []
    assert missing == ()


def test_silent_in_production_when_no_role_is_configured() -> None:
    with capture_logs() as logs:
        missing = warn_unauthenticated_model_roles(settings(Env.PRODUCTION, {}))

    assert logs == []
    assert missing == ()


def test_silent_outside_production_even_without_api_keys() -> None:
    models = {ModelRole.GENERATOR: role(api_key=None)}

    with capture_logs() as logs:
        for env in (Env.DEVELOPMENT, Env.TEST):
            assert warn_unauthenticated_model_roles(settings(env, models)) == ()

    assert logs == []

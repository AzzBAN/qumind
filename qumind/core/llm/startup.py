"""Startup checks for model-server configuration, called once per process by API/worker startup.

Model-server auth is optional (a server on a private network may not need a key), but a
production deployment with an unauthenticated role should be a deliberate choice, so it is
logged loudly instead of failing startup.
"""

from typing import Final

from qumind.core.config import Env, ModelRole, Settings
from qumind.core.observability import get_logger

AUTH_MISSING_EVENT: Final = "model_server_auth_missing"

_log = get_logger(__name__)


def warn_unauthenticated_model_roles(settings: Settings) -> tuple[ModelRole, ...]:
    """In production, log one WARNING naming every configured role without an ``api_key``.

    Returns those roles (sorted by name), or ``()`` outside production. Only role names are
    logged: never base URLs (they may embed credentials), model names, or keys.
    """
    if settings.env is not Env.PRODUCTION:
        return ()
    missing = tuple(sorted((r for r, s in settings.models.items() if s.api_key is None), key=str))
    if missing:
        _log.warning(
            AUTH_MISSING_EVENT,
            roles=[r.value for r in missing],
            detail="model roles have no api_key; their servers accept unauthenticated calls",
        )
    return missing

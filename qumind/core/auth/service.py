"""API key resolution: raw key -> owning client app."""

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager

from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.auth.errors import InvalidApiKey
from qumind.core.auth.keys import hash_key, is_well_formed
from qumind.core.auth.repo import AuthRepo
from qumind.core.auth.schemas import ClientApp

type SessionScope = Callable[[], AbstractAsyncContextManager[AsyncSession]]


class AuthService:
    """``session_scope`` opens a read session on the runtime role with no RLS context
    (wire ``Database.control_plane_session``; client_app/api_key carry no RLS)."""

    def __init__(self, session_scope: SessionScope, pepper: SecretStr) -> None:
        self._session_scope = session_scope
        self._pepper = pepper

    async def resolve_api_key(self, raw_key: str) -> ClientApp:
        """Return the owning client app or raise ``InvalidApiKey`` (identical for every miss).

        The HMAC is always computed and the lookup always runs, so a malformed key costs the
        same as an unknown one. The match itself is an indexed equality on the HMAC output,
        which is not a secret-dependent comparison (the pepper is unknown to the caller).
        """
        key_hash = hash_key(raw_key, self._pepper)
        async with self._session_scope() as session:
            repo = AuthRepo(session)
            record = await repo.find_active_key_by_hash(key_hash)
            app = await repo.get_client_app(record.client_app_id) if record else None
        if app is None or not is_well_formed(raw_key):
            raise InvalidApiKey
        return app

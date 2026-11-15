"""Control-plane writes. Requires the owner/admin connection (used by the admin CLI).

Never wire this to the runtime ``qumind_app`` session: it has no write grants here.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.auth.models import ApiKey, ClientApp
from qumind.core.auth.repo import to_api_key, to_client_app
from qumind.core.auth.schemas import ApiKeyRecord
from qumind.core.auth.schemas import ClientApp as ClientAppRead


class AdminAuthRepo:
    def __init__(self, admin_session: AsyncSession) -> None:
        self._session = admin_session

    async def create_client_app(self, name: str) -> ClientAppRead:
        row = ClientApp(name=name)
        self._session.add(row)
        await self._session.flush()
        await self._session.refresh(row)
        return to_client_app(row)

    async def create_api_key(
        self, client_app_id: uuid.UUID, key_hash: bytes, key_prefix: str, label: str | None
    ) -> ApiKeyRecord:
        row = ApiKey(
            client_app_id=client_app_id, key_hash=key_hash, key_prefix=key_prefix, label=label
        )
        self._session.add(row)
        await self._session.flush()
        await self._session.refresh(row)
        return to_api_key(row)

    async def list_api_keys(self, client_app_id: uuid.UUID) -> list[ApiKeyRecord]:
        stmt = (
            select(ApiKey).where(ApiKey.client_app_id == client_app_id).order_by(ApiKey.created_at)
        )
        return [to_api_key(r) for r in (await self._session.execute(stmt)).scalars()]

    async def revoke_api_key(self, client_app_id: uuid.UUID, api_key_id: uuid.UUID) -> bool:
        """Revoke an active key of ``client_app_id``. False if absent or already revoked."""
        stmt = (
            update(ApiKey)
            .where(
                ApiKey.id == api_key_id,
                ApiKey.client_app_id == client_app_id,
                ApiKey.revoked_at.is_(None),
            )
            .values(revoked_at=datetime.now(UTC))
            .returning(ApiKey.id)
        )
        return (await self._session.execute(stmt)).scalar_one_or_none() is not None

    async def set_webhook(self, client_app_id: uuid.UUID, url: str, secret_envelope: bytes) -> bool:
        stmt = (
            update(ClientApp)
            .where(ClientApp.id == client_app_id)
            .values(webhook_url=url, webhook_secret=secret_envelope)
            .returning(ClientApp.id)
        )
        return (await self._session.execute(stmt)).scalar_one_or_none() is not None

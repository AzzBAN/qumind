"""Runtime (read-only) access to control-plane tables.

The app role has SELECT only on ``client_app`` / ``api_key``. These tables carry no
``namespace_id`` by design (A1); the caller supplies the session.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.auth.models import ApiKey, ClientApp
from qumind.core.auth.schemas import ApiKeyRecord
from qumind.core.auth.schemas import ClientApp as ClientAppRead


def to_client_app(row: ClientApp) -> ClientAppRead:
    return ClientAppRead(
        id=row.id,
        name=row.name,
        webhook_url=row.webhook_url,
        has_webhook_secret=row.webhook_secret is not None,
        created_at=row.created_at,
    )


def to_api_key(row: ApiKey) -> ApiKeyRecord:
    return ApiKeyRecord(
        id=row.id,
        client_app_id=row.client_app_id,
        key_prefix=row.key_prefix,
        label=row.label,
        revoked_at=row.revoked_at,
        created_at=row.created_at,
    )


class AuthRepo:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def find_active_key_by_hash(self, key_hash: bytes) -> ApiKeyRecord | None:
        stmt = select(ApiKey).where(ApiKey.key_hash == key_hash, ApiKey.revoked_at.is_(None))
        row = (await self._session.execute(stmt)).scalar_one_or_none()
        return to_api_key(row) if row else None

    async def get_client_app(self, client_app_id: uuid.UUID) -> ClientAppRead | None:
        row = await self._session.get(ClientApp, client_app_id)
        return to_client_app(row) if row else None

    async def get_webhook_secret_envelope(self, client_app_id: uuid.UUID) -> bytes | None:
        stmt = select(ClientApp.webhook_secret).where(ClientApp.id == client_app_id)
        return (await self._session.execute(stmt)).scalar_one_or_none()

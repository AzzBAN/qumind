"""Operator provisioning: client apps, API keys, webhook URL and secret.

Used by the admin CLI only (D14). ``session_scope`` must open a session on the privileged
(owner) connection: the runtime role has SELECT only on these tables.
"""

import secrets
import uuid
from dataclasses import dataclass, field

from pydantic import SecretStr

from qumind.core.auth.admin_repo import AdminAuthRepo
from qumind.core.auth.errors import ApiKeyNotFound, ClientAppNotFound, InvalidWebhookUrl
from qumind.core.auth.keys import generate_key
from qumind.core.auth.repo import AuthRepo
from qumind.core.auth.schemas import ApiKeyRecord, ClientApp
from qumind.core.auth.secrets import encrypt_secret
from qumind.core.auth.service import SessionScope
from qumind.core.config import WebhookSettings
from qumind.core.errors import InvalidInputError
from qumind.core.net import AddressPolicy, InvalidEgressUrl, validate_url

WEBHOOK_SECRET_BYTES = 32
MAX_NAME_LENGTH = 200


@dataclass(frozen=True, slots=True)
class CreatedApiKey:
    """The stored record plus the raw key. ``raw`` is shown once and never persisted."""

    record: ApiKeyRecord
    raw: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class WebhookConfigured:
    """``secret`` is shown once; only its encrypted envelope is stored."""

    client_app: ClientApp
    secret: str = field(repr=False)


def _validate_webhook_url(url: str, policy: AddressPolicy) -> None:
    """Same rules delivery applies at send time (D30): HTTPS, allowed port, public literal."""
    try:
        validate_url(url, policy)
    except InvalidEgressUrl as error:
        raise InvalidWebhookUrl from error


class AdminAuthService:
    def __init__(
        self,
        session_scope: SessionScope,
        pepper: SecretStr,
        encryption_key: SecretStr,
        webhook_policy: AddressPolicy | None = None,
    ) -> None:
        self._session_scope = session_scope
        self._pepper = pepper
        self._encryption_key = encryption_key
        self._webhook_policy = webhook_policy or AddressPolicy.from_settings(
            WebhookSettings().egress_settings()
        )

    async def create_client_app(self, name: str) -> ClientApp:
        cleaned = name.strip()
        if not cleaned or len(cleaned) > MAX_NAME_LENGTH:
            raise InvalidInputError(f"The name must be 1 to {MAX_NAME_LENGTH} characters")
        async with self._session_scope() as session:
            return await AdminAuthRepo(session).create_client_app(cleaned)

    async def create_api_key(self, client_app_id: uuid.UUID, label: str | None) -> CreatedApiKey:
        key = generate_key(self._pepper)
        async with self._session_scope() as session:
            await self._require_client_app(session_repo=AuthRepo(session), app_id=client_app_id)
            record = await AdminAuthRepo(session).create_api_key(
                client_app_id, key.key_hash, key.key_prefix, label
            )
        return CreatedApiKey(record=record, raw=key.raw)

    async def list_api_keys(self, client_app_id: uuid.UUID) -> list[ApiKeyRecord]:
        async with self._session_scope() as session:
            await self._require_client_app(session_repo=AuthRepo(session), app_id=client_app_id)
            return await AdminAuthRepo(session).list_api_keys(client_app_id)

    async def revoke_api_key(self, client_app_id: uuid.UUID, api_key_id: uuid.UUID) -> None:
        async with self._session_scope() as session:
            await self._require_client_app(session_repo=AuthRepo(session), app_id=client_app_id)
            if not await AdminAuthRepo(session).revoke_api_key(client_app_id, api_key_id):
                raise ApiKeyNotFound

    async def set_webhook(self, client_app_id: uuid.UUID, url: str) -> WebhookConfigured:
        """Store ``url`` and a freshly generated secret (encrypted, bound to the client app)."""
        _validate_webhook_url(url, self._webhook_policy)
        secret = secrets.token_urlsafe(WEBHOOK_SECRET_BYTES)
        envelope = encrypt_secret(secret, self._encryption_key, client_app_id.bytes)
        async with self._session_scope() as session:
            repo = AuthRepo(session)
            await self._require_client_app(session_repo=repo, app_id=client_app_id)
            await AdminAuthRepo(session).set_webhook(client_app_id, url, envelope)
            app = await repo.get_client_app(client_app_id)
        if app is None:  # pragma: no cover  # deleted between the two statements
            raise ClientAppNotFound
        return WebhookConfigured(client_app=app, secret=secret)

    @staticmethod
    async def _require_client_app(*, session_repo: AuthRepo, app_id: uuid.UUID) -> None:
        if await session_repo.get_client_app(app_id) is None:
            raise ClientAppNotFound

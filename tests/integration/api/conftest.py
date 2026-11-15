"""Real-DB API harness: the ASGI app wired to the non-owner runtime role."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import httpx
import pytest
from pydantic import SecretStr

from qumind.api.app import create_app
from qumind.core.auth.keys import generate_key
from qumind.core.auth.service import AuthService
from qumind.core.db.session import Database
from qumind.core.tenancy.commands import NamespaceCommands
from tests.integration.conftest import DbUrls
from tests.integration.seeding import owner_engine, seed_api_key, seed_client_app
from tests.unit.api.conftest import make_settings

PEPPER = SecretStr("integration-pepper")

type SeedApp = Callable[[str], Awaitable[SeededApp]]


@dataclass(frozen=True, slots=True)
class SeededApp:
    client_app_id: uuid.UUID
    headers: dict[str, str]


@pytest.fixture
def seed_app(migrated_db: DbUrls) -> SeedApp:
    async def _seed(name: str) -> SeededApp:
        key = generate_key(PEPPER)
        async with owner_engine(migrated_db) as eng:
            app_id = await seed_client_app(eng, name)
            await seed_api_key(eng, app_id, key.key_hash)
        return SeededApp(app_id, {"Authorization": f"Bearer {key.raw}"})

    return _seed


@pytest.fixture
async def api(app_db: Database) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        make_settings(),
        auth=AuthService(app_db.control_plane_session, PEPPER),
        readiness=[],
        namespaces=NamespaceCommands(app_db),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

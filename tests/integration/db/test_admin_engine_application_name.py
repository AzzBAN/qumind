"""The purge's privileged engine is identifiable in pg_stat_activity (spec D15)."""

import pytest
from pydantic import SecretStr
from sqlalchemy import text

from qumind.core.config import Settings
from qumind.core.db.engine import create_admin_engine
from qumind.core.runtime import PURGE_APP_NAME
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration


async def test_admin_engine_sets_the_requested_application_name(migrated_db: DbUrls) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings init kwarg
        database_url=SecretStr(migrated_db.app),
        admin_database_url=SecretStr(migrated_db.owner),
        redis_url=SecretStr("redis://localhost:6379/0"),
        api_key_pepper=SecretStr("p"),
        secret_encryption_key=SecretStr("k"),
    )
    engine = create_admin_engine(settings, application_name=PURGE_APP_NAME)

    try:
        async with engine.connect() as conn:
            name = (await conn.execute(text("SHOW application_name"))).scalar_one()
    finally:
        await engine.dispose()

    assert name == "qumind-purge"

"""Operational endpoints (outside ``/v1``) and the dependency probes behind ``/readyz``."""

import asyncio
from collections.abc import Sequence
from http import HTTPStatus
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from sqlalchemy import text

from qumind.api.deps import ReadinessCheck
from qumind.api.errors import ErrorEnvelope, error_response
from qumind.core.config import ModelRoleSettings, Settings
from qumind.core.db.session import Database
from qumind.core.observability import get_logger

READINESS_TIMEOUT_S = 3.0

router = APIRouter(tags=["operations"])


class DatabaseCheck:
    name = "database"

    def __init__(self, database: Database) -> None:
        self._database = database

    async def check(self) -> None:
        async with self._database.control_plane_session() as session:
            await session.execute(text("SELECT 1"))


class RedisCheck:
    name = "redis"

    def __init__(self, client: Redis) -> None:
        self._client = client

    async def check(self) -> None:
        await self._client.ping()


class ModelServerCheck:
    """Reachability of one model server (any HTTP response means it is up)."""

    def __init__(self, label: str, role: ModelRoleSettings, client: httpx.AsyncClient) -> None:
        self.name = label
        self._url = role.base_url.rstrip("/") + "/models"
        self._client = client

    async def check(self) -> None:
        response = await self._client.get(self._url)
        if response.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR:
            msg = "model server unhealthy"
            raise ConnectionError(msg)


def model_server_checks(settings: Settings, client: httpx.AsyncClient) -> list[ReadinessCheck]:
    """One check per distinct configured server URL, named after the roles using it."""
    roles_by_url: dict[str, list[str]] = {}
    configs: dict[str, ModelRoleSettings] = {}
    for role, role_settings in settings.models.items():
        roles_by_url.setdefault(role_settings.base_url, []).append(role.value)
        configs[role_settings.base_url] = role_settings
    return [
        ModelServerCheck("model:" + "+".join(sorted(roles)), configs[url], client)
        for url, roles in roles_by_url.items()
    ]


async def _run_check(check: ReadinessCheck) -> bool:
    log = get_logger("qumind.api.health")
    try:
        async with asyncio.timeout(READINESS_TIMEOUT_S):
            await check.check()
    except Exception as exc:  # probe boundary: any failure means "down"
        log.warning("readiness_check_failed", check=check.name, error_type=type(exc).__name__)
        return False
    return True


def get_readiness(request: Request) -> Sequence[ReadinessCheck]:
    checks: Sequence[ReadinessCheck] = request.app.state.readiness
    return checks


@router.get("/healthz", summary="Liveness probe", description="Returns 200 while the process runs.")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get(
    "/readyz",
    summary="Readiness probe",
    description="Returns 200 when the database, Redis and every model server are reachable, "
    "otherwise 503 with the per-dependency status.",
    responses={
        503: {
            "model": ErrorEnvelope,
            "description": "`not_ready`: a dependency is unavailable; `data.checks` lists each",
        }
    },
)
async def readyz(
    request: Request, checks: Annotated[Sequence[ReadinessCheck], Depends(get_readiness)]
) -> JSONResponse:
    outcomes = await asyncio.gather(*(_run_check(c) for c in checks))
    statuses = {
        c.name: ("ok" if ok else "unavailable") for c, ok in zip(checks, outcomes, strict=True)
    }
    if all(outcomes):
        return JSONResponse({"status": "ok", "checks": statuses})
    settings: Settings = request.app.state.settings
    request_id = request.scope.get("state", {}).get("request_id")
    return error_response(
        settings,
        status=HTTPStatus.SERVICE_UNAVAILABLE,
        code="not_ready",
        message="The service is not ready",
        data={"checks": statuses},
        request_id=request_id if isinstance(request_id, str) else None,
    )

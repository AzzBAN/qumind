"""The engine an eval runs against: the worker's own runtime, models by ``--models`` mode.

``open_stack`` builds exactly what ``qumind-cli`` uses (``build_runtime`` with an
``InlineQueue``, plan P1-46), on a throwaway database (``evals.database``) and a temporary
file store, and creates one eval client app.

* ``fake``: the fake OpenAI-compatible server (``tests.fakes``) on a loopback port, with the
  gold-concept topic extractor (``evals.fake_topics``). Fully deterministic, no network.
* ``local``: model roles come from configuration (``QUMIND_MODELS__<ROLE>__*`` or ``.env``),
  like the worker. Every role must point at a self-hosted server (loopback, private address,
  or a single-label/``.local``/``.internal`` host such as a compose service); anything else
  is refused, so an eval never sends documents to a hosted API.

In both modes the other tuning settings (``QUMIND_CHUNKING__*``, ``QUMIND_TOPICS__*``) are
read from the environment, so a tuning change can be measured before and after.
"""

import asyncio
import base64
import ipaddress
import secrets
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import uvicorn
from pydantic import SecretStr, ValidationError

from evals.database import DatabaseProvider, EvalDatabaseUrls
from evals.errors import EvalError
from evals.fake_topics import ConceptTopicResponder
from evals.golden import Concept
from evals.schema import ModelsMode
from qumind.cli.inline_queue import InlineQueue
from qumind.core.auth.admin_service import AdminAuthService
from qumind.core.config import Env, ModelRole, ModelRoleSettings, Settings
from qumind.core.db.engine import create_admin_engine
from qumind.core.db.session import Database
from qumind.core.llm.embedder import Embedder
from qumind.core.net import AddressPolicy
from qumind.core.runtime import WorkerRuntime, build_runtime, verify_embedding_setup
from tests.fakes.model_server import DEFAULT_ROLE_MODELS, FakeModelServer
from tests.fakes.verifier import VerifierResponder

EVAL_CLIENT_APP_NAME = "qumind-evals"
REQUIRED_LOCAL_ROLES = (
    ModelRole.EMBEDDER,
    ModelRole.TOPIC_EXTRACTOR,
    ModelRole.GENERATOR,
    ModelRole.VERIFIER,
)
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal")
_STARTUP_TIMEOUT_S = 10.0
_POLL_S = 0.02
_UNUSED_REDIS_URL = "redis://unused.invalid:6379/0"  # the inline queue never connects
_PROBE_DATABASE_URLS = EvalDatabaseUrls(
    app="postgresql+asyncpg://unused:unused@unused.invalid/unused",
    owner="postgresql+asyncpg://unused:unused@unused.invalid/unused",
)
_KEY_BYTES = 32


@dataclass(frozen=True, slots=True)
class EvalStack:
    runtime: WorkerRuntime
    embedder: Embedder
    queue: InlineQueue
    settings: Settings
    client_app_id: uuid.UUID


def _wait_started(server: uvicorn.Server) -> None:
    deadline = time.monotonic() + _STARTUP_TIMEOUT_S
    while not server.started and time.monotonic() < deadline:
        time.sleep(_POLL_S)
    if not server.started:
        raise EvalError("the fake model server did not start")


@asynccontextmanager
async def fake_model_server(concepts: tuple[Concept, ...]) -> AsyncIterator[str]:
    """The fake server on a free loopback port; yields its ``/v1`` base URL."""
    app = FakeModelServer.with_default_models(
        topic_responder=ConceptTopicResponder(concepts),
        verifier_responder=VerifierResponder(),
    ).app
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None))
    thread = threading.Thread(target=server.run, name="eval-fake-model-server", daemon=True)
    thread.start()
    try:
        await asyncio.to_thread(_wait_started, server)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        await asyncio.to_thread(thread.join, _STARTUP_TIMEOUT_S)


def fake_role_models(base_url: str) -> dict[ModelRole, ModelRoleSettings]:
    return {
        role: ModelRoleSettings(base_url=base_url, model=model)
        for role, model in DEFAULT_ROLE_MODELS.items()
    }


def is_self_hosted(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower().rstrip(".")
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or "." not in host or host.endswith(_LOCAL_SUFFIXES)
    return address.is_loopback or address.is_private or address.is_link_local


def check_local_models(models: Mapping[ModelRole, ModelRoleSettings]) -> None:
    missing = [role.value for role in REQUIRED_LOCAL_ROLES if role not in models]
    if missing:
        raise EvalError(f"--models local needs these roles configured: {', '.join(missing)}")
    hosted = sorted(role.value for role, cfg in models.items() if not is_self_hosted(cfg.base_url))
    if hosted:
        raise EvalError(
            "--models local only targets self-hosted servers (loopback, private network, or a "
            f"local service name); not self-hosted: {', '.join(hosted)}"
        )


def eval_settings(
    database: EvalDatabaseUrls,
    storage: Path,
    models: Mapping[ModelRole, ModelRoleSettings] | None,
) -> Settings:
    """Connection settings are the eval's own; tuning (and, for ``local``, models) from env."""
    overrides: dict[str, object] = {
        "env": Env.TEST,
        "database_url": SecretStr(database.app),
        "admin_database_url": SecretStr(database.owner),
        "redis_url": SecretStr(_UNUSED_REDIS_URL),
        "file_storage_root": storage,
        "api_key_pepper": SecretStr(secrets.token_urlsafe(_KEY_BYTES)),
        "secret_encryption_key": SecretStr(
            base64.urlsafe_b64encode(secrets.token_bytes(_KEY_BYTES)).decode()
        ),
    }
    if models is not None:
        overrides["models"] = dict(models)
    try:
        return Settings(**overrides)  # type: ignore[arg-type]  # validated by pydantic
    except ValidationError as error:
        fields = sorted({".".join(str(p) for p in err["loc"]) for err in error.errors()})
        raise EvalError(f"invalid eval configuration; check: {', '.join(fields)}") from None


async def _create_client_app(settings: Settings) -> uuid.UUID:
    admin = Database(create_admin_engine(settings))
    service = AdminAuthService(
        admin.control_plane_session,
        settings.api_key_pepper,
        settings.secret_encryption_key,
        webhook_policy=AddressPolicy.from_settings(settings.webhook.egress_settings()),
    )
    try:
        return (await service.create_client_app(EVAL_CLIENT_APP_NAME)).id
    finally:
        await admin.dispose()


@asynccontextmanager
async def open_stack(
    models: ModelsMode, database: DatabaseProvider, concepts: tuple[Concept, ...]
) -> AsyncIterator[EvalStack]:
    if models == "local":
        # Validate configured roles before starting the ephemeral database container.
        check_local_models(eval_settings(_PROBE_DATABASE_URLS, Path("."), None).models)
    async with AsyncExitStack() as stack:
        urls = await stack.enter_async_context(database())
        role_models = None
        if models == "fake":
            role_models = fake_role_models(
                await stack.enter_async_context(fake_model_server(concepts))
            )
        storage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="qumind-evals-")))
        settings = eval_settings(urls, storage, role_models)
        queue = InlineQueue(max_attempts=settings.task_max_attempts)
        runtime, embedder = build_runtime(settings, queue)
        stack.push_async_callback(runtime.aclose)
        await verify_embedding_setup(runtime.database, embedder)
        client_app_id = await _create_client_app(settings)
        yield EvalStack(runtime, embedder, queue, settings, client_app_id)

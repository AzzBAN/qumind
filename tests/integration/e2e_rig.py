"""Shared rig for the end-to-end and privacy tests: real HTTP app, Postgres, Redis, arq worker.

The worker runs in burst mode with the fake model server; webhooks go to a scripted receiver.
"""

import base64
import dataclasses
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import text

from qumind.core.auth.secrets import encrypt_secret
from qumind.core.config import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    ChunkingSettings,
    FetchSettings,
    SweepSettings,
    TopicSettings,
    WebhookSettings,
)
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.service import DocumentService
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.service import IndexingService
from qumind.core.jobs.arq_queue import ArqTaskQueue
from qumind.core.jobs.context import DbNamespaceStatus, PipelineContextFactory
from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.pipeline import PipelineContext
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.runner import JobRunner
from qumind.core.jobs.service import JobService
from qumind.core.jobs.sweeper import Sweeper, SweepRepo
from qumind.core.jobs.tasks import RetryDelays
from qumind.core.jobs.webhooks import WebhookDeliveryService, WebhookScheduler
from qumind.core.llm.embedder import Embedder
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.topics.service import TopicService
from tests.fakes.echo_pipeline import ECHO_PIPELINE, EchoOutput, run_echo
from tests.fakes.file_store import FakeFileStore
from tests.fakes.webhook_sender import ScriptedSender
from tests.fixtures.documents.build_pdfs import build_text_pdf
from tests.integration.api.conftest import SeedApp, SeededApp, build_app, seed_app  # noqa: F401
from tests.integration.jobs.harness import MAX_ATTEMPTS, Unused, run_burst
from tests.integration.seeding import owner_engine
from tests.integration.topic_stack import (
    gateway_for,
    indexing_server,
    role_models,
    topic_extractor,
)
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

ENCRYPTION_KEY = SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode())
WEBHOOK_SECRET = "e2e-webhook-secret"  # noqa: S105  # throwaway test credential
WEBHOOK_URL = "https://hooks.example.com/qumind"
NS_URL = "/v1/namespaces/ns"
COLLECTION_URL = f"{NS_URL}/collections/handbook"
MAX_BYTES = 100_000
NO_DELAY = RetryDelays(base_s=0.0, max_s=0.0, jitter=lambda _: 0.0)
LEASE_S = 60.0
STALE_AGE_S = 301
PDF_TEXT = (("Siklus Air",), ("Air bergerak di antara lautan, udara, dan daratan.",))


async def run_metered_echo(ctx: PipelineContext, job_input: Any) -> EchoOutput:
    """The echo pipeline plus one metered embedder call, so the job has usage to report."""
    output = await run_echo(ctx, job_input)
    await ctx.gateway.embed(["usage probe"], recorder=ctx.recorder)
    return output


METERED_ECHO = dataclasses.replace(ECHO_PIPELINE, name="echo_metered", run=run_metered_echo)


@dataclass(frozen=True, slots=True)
class Rig:
    api: httpx.AsyncClient
    app: SeededApp
    handlers: TaskHandlers
    redis_url: str
    sender: ScriptedSender
    db: Database
    model_client: httpx.AsyncClient

    async def run_worker(self) -> None:
        await run_burst(self.redis_url, self.handlers)


async def _configure_webhook(urls: DbUrls, client_app_id: uuid.UUID) -> None:
    envelope = encrypt_secret(WEBHOOK_SECRET, ENCRYPTION_KEY, client_app_id.bytes)
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await conn.execute(
            text("UPDATE client_app SET webhook_url = :u, webhook_secret = :s WHERE id = :i"),
            {"u": WEBHOOK_URL, "s": envelope, "i": client_app_id},
        )


def _worker_handlers(
    db: Database,
    queue: ArqTaskQueue,
    files: FakeFileStore,
    documents: DocumentCommands,
    client: httpx.AsyncClient,
    sender: ScriptedSender,
) -> TaskHandlers:
    gateway = gateway_for(client)
    metering = MeteringService(db, role_models(), "USD")
    topics = TopicService(TopicSettings())
    registry = PipelineRegistry()
    registry.register(METERED_ECHO)
    contexts = PipelineContextFactory(
        db=db,
        gateway=gateway,
        recorders=metering,
        targeted=TargetedRetriever(topics),
        embedding_model="m",
    )
    jobs = JobService(
        db,
        registry,
        context_factory=contexts.for_prevalidate,
        webhooks=WebhookScheduler(),
        queue=queue,
    )
    runner = JobRunner(
        jobs=jobs,
        registry=registry,
        contexts=contexts.for_attempt,
        namespace_status=DbNamespaceStatus(db),
        max_attempts=MAX_ATTEMPTS,
        timeout_s=LEASE_S,
        retry_delays=NO_DELAY,
    )
    indexing = IndexingService(
        db=db,
        file_store=files,
        embedder=Embedder(gateway, dimensions=DEFAULT_EMBEDDING_DIMENSIONS),
        chunker=StructureAwareChunker(ChunkingSettings(), max_chunks=100),
        recorders=metering,
        topic_extractor=topic_extractor(gateway),
        topics=topics,
    )
    webhooks = WebhookDeliveryService(
        db=db,
        sender=sender,
        settings=WebhookSettings(),
        encryption_key=ENCRYPTION_KEY,
        usage=metering,
    )
    return TaskHandlers(
        indexing=indexing,
        fetches=Unused(),
        cleanup=documents,
        jobs=runner,
        sweeper=Sweeper(
            scan=SweepRepo(db),
            db=db,
            queue=queue,
            fetches=Unused(),
            settings=SweepSettings(),
            job_timeout_s=LEASE_S,
        ),
        max_attempts=MAX_ATTEMPTS,
        retry_delays=NO_DELAY,
        webhooks=webhooks,
    )


@pytest.fixture
async def rig(
    app_db: Database,
    queue: ArqTaskQueue,
    redis_url: str,
    migrated_db: DbUrls,
    seed_app: Any,  # noqa: F811  # fixture imported from the API rig
) -> AsyncIterator[Rig]:
    files = FakeFileStore()
    documents = DocumentCommands(
        app_db,
        DocumentService(
            max_document_bytes=MAX_BYTES,
            max_file_bytes=MAX_BYTES,
            file_store=files,
            fetch_policy=AddressPolicy.from_settings(FetchSettings()),
        ),
        queue,
        deletion=DocumentDeletion(file_store=files, topics=TopicService(TopicSettings())),
    )
    app = await seed_app("e2e")
    await _configure_webhook(migrated_db, app.client_app_id)
    sender = ScriptedSender([200])
    async with indexing_server().client(timeout=None) as model_client:
        handlers = _worker_handlers(app_db, queue, files, documents, model_client, sender)
        transport = httpx.ASGITransport(
            app=build_app(app_db, documents, queue, registrations=(METERED_ECHO,))
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
            yield Rig(api, app, handlers, redis_url, sender, app_db, model_client)


async def ingest_documents(rig: Rig) -> None:
    h = rig.app.headers
    assert (await rig.api.put(NS_URL, headers=h)).status_code == 200
    assert (await rig.api.put(COLLECTION_URL, json={}, headers=h)).status_code == 200
    docs = f"{COLLECTION_URL}/documents"
    md = await rig.api.put(
        f"{docs}/notes-md",
        json={"content": "# Fotosintesis\n\nTumbuhan mengubah cahaya menjadi energi.\n"},
        headers=h,
    )
    txt = await rig.api.put(
        f"{docs}/notes-txt",
        json={
            "content": "Tektonik lempeng bergerak di atas mantel bumi.",
            "content_type": "text/plain",
        },
        headers=h,
    )
    empty = await rig.api.put(f"{docs}/notes-pdf", json={"title": "PDF"}, headers=h)
    pdf = await rig.api.post(
        f"{docs}/notes-pdf/files",
        files={"file": ("a.pdf", build_text_pdf([PDF_TEXT]), "application/pdf")},
        headers=h,
    )
    assert [r.status_code for r in (md, txt, empty, pdf)] == [200, 200, 200, 200]


async def find_collection_id(rig: Rig) -> uuid.UUID:
    async with rig.db.unit_of_work(RlsContext(client_app_id=rig.app.client_app_id)) as s:
        namespace_id = (await s.execute(text("SELECT id FROM namespace"))).scalar_one()
    async with rig.db.unit_of_work(RlsContext(namespace_id=namespace_id)) as s:
        found: uuid.UUID = (await s.execute(text("SELECT id FROM collection"))).scalar_one()
    return found

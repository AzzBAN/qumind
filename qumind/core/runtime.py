"""Composition root for task handling: builds the services behind the handlers, once.

Wiring only. Shared by the worker and the local CLI harness, so it lives in core (adapters
must not import each other). ``WorkerRuntime`` owns the process's shared resources (database
engine, model HTTP client, the one fetch transport) and ``aclose`` releases them on shutdown.
The embedding dimension check (plan B3) runs here, at startup, with a log-only usage recorder:
there is no namespace to meter the probe call against (spec §9.8).
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

from qumind.core.config import Settings
from qumind.core.db.engine import create_admin_engine, create_app_engine
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.namespace_files import NamespaceFileRemover
from qumind.core.documents.repo import ChunkRepo, DocumentFileRepo, DocumentRepo
from qumind.core.documents.service import DocumentService
from qumind.core.documents.sources import ContentSources
from qumind.core.documents.storage import LocalDiskFileStore
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.fetcher import ConcurrencyLimitedFetcher, UrlFetcher
from qumind.core.ingestion.service import IndexingService
from qumind.core.ingestion.source_fetch import SourceFetchService
from qumind.core.ingestion.tasks import TaskEnqueuer
from qumind.core.jobs.commands import JobCommands
from qumind.core.jobs.context import DbNamespaceStatus, PipelineContextFactory
from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.operations import JobOperations
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.retrievals import RetrievalOperations
from qumind.core.jobs.runner import JobRunner
from qumind.core.jobs.service import JobService
from qumind.core.jobs.similarity import SimilarityOperations
from qumind.core.jobs.sweeper import Sweeper, SweepRepo
from qumind.core.jobs.tasks import RetryDelays
from qumind.core.jobs.webhook_sender import GuardedWebhookSender
from qumind.core.jobs.webhooks import WebhookDeliveryService, WebhookScheduler
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.startup import LogOnlyUsageRecorder
from qumind.core.llm.transport import build_http_client
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.similarity.service import SimilarityService
from qumind.core.tenancy.purge import PurgeResumeScan, PurgeService
from qumind.core.topics.extractor import TopicExtractor
from qumind.core.topics.service import TopicService

__all__ = ["WorkerRuntime", "build_runtime"]

PURGE_APP_NAME = "qumind-purge"


@dataclass(frozen=True, slots=True)
class WorkerRuntime:
    handlers: TaskHandlers
    database: Database
    close_admin: Callable[[], Awaitable[None]]  # the privileged Database stays private to purge
    http: httpx.AsyncClient
    fetcher: ConcurrencyLimitedFetcher
    webhook_sender: GuardedWebhookSender
    # Use cases the local harness (qumind-cli) drives; the worker itself only needs ``handlers``.
    documents: DocumentCommands
    jobs: JobOperations
    retrievals: RetrievalOperations
    similarity: SimilarityOperations

    async def aclose(self) -> None:
        await self.fetcher.aclose()
        await self.webhook_sender.aclose()
        await self.http.aclose()
        await self.database.dispose()
        await self.close_admin()


def build_runtime(
    settings: Settings, queue: TaskEnqueuer, registry: PipelineRegistry | None = None
) -> tuple[WorkerRuntime, Embedder]:
    """Assemble the handlers. Also returns the embedder so startup can probe it."""
    # Check installed pipelines' required roles before allocating engines or clients (spec D40).
    pipelines = registry if registry is not None else PipelineRegistry.from_entry_points()
    pipelines.check_required_roles(settings.models)
    # Only the purge task uses the privileged role (spec D15, D24). Built first so a missing
    # QUMIND_ADMIN_DATABASE_URL fails startup before anything else is allocated.
    admin_database = Database(create_admin_engine(settings, application_name=PURGE_APP_NAME))
    database = Database(create_app_engine(settings))
    http = build_http_client(settings.models)
    gateway = ModelGateway.from_settings(settings, http)
    embedder = Embedder.from_settings(gateway, settings)
    metering = MeteringService(database, settings.models, settings.cost_currency)
    topics = TopicService(settings.topics)
    file_store = LocalDiskFileStore(settings.file_storage_root)
    policy = AddressPolicy.from_settings(settings.fetch)

    indexing = IndexingService(
        db=database,
        file_store=file_store,
        embedder=embedder,
        chunker=StructureAwareChunker(
            settings.chunking, max_chunks=settings.max_chunks_per_document
        ),
        recorders=metering,
        topic_extractor=TopicExtractor(gateway, settings.topics),
        topics=topics,
    )
    fetcher = ConcurrencyLimitedFetcher(
        UrlFetcher.from_settings(settings.fetch, max_file_bytes=settings.max_file_bytes),
        max_concurrency=settings.fetch.max_concurrency,
    )
    fetches = SourceFetchService(
        db=database,
        fetcher=fetcher,
        sources=ContentSources(files=DocumentFileRepo(), file_store=file_store, url_policy=policy),
        queue=queue,
        documents=DocumentRepo(),
    )
    cleanup = DocumentCommands(
        database,
        DocumentService(
            max_document_bytes=settings.max_document_bytes,
            max_file_bytes=settings.max_file_bytes,
            file_store=file_store,
            fetch_policy=policy,
        ),
        queue,
        deletion=DocumentDeletion(file_store=file_store, topics=topics),
    )
    retry_delays = RetryDelays(base_s=settings.task_retry_base_s, max_s=settings.task_retry_max_s)
    contexts = PipelineContextFactory(
        db=database,
        gateway=gateway,
        recorders=metering,
        targeted=TargetedRetriever(topics),
        embedding_model=embedder.model,
    )
    jobs = JobService(
        database,
        pipelines,
        context_factory=contexts.for_prevalidate,
        webhooks=WebhookScheduler(),
        queue=queue,
    )
    webhook_sender = GuardedWebhookSender.from_settings(settings.webhook)  # its own egress policy
    webhooks = WebhookDeliveryService(
        db=database,
        sender=webhook_sender,
        settings=settings.webhook,
        encryption_key=settings.secret_encryption_key,
        usage=metering,
    )
    runner = JobRunner(
        jobs=jobs,
        registry=pipelines,
        contexts=contexts.for_attempt,
        namespace_status=DbNamespaceStatus(database),
        max_attempts=settings.task_max_attempts,
        timeout_s=settings.job_timeout_s,
        lease_grace_s=settings.sweep.job_lease_grace_s,
        retry_delays=retry_delays,
    )
    handlers = TaskHandlers(
        indexing=indexing,
        fetches=fetches,
        cleanup=cleanup,
        jobs=runner,
        sweeper=Sweeper(
            scan=SweepRepo(database),
            db=database,
            queue=queue,
            fetches=fetches,
            settings=settings.sweep,
            job_timeout_s=settings.job_timeout_s,
            purges=PurgeResumeScan(database, queue),
        ),
        max_attempts=settings.task_max_attempts,
        retry_delays=retry_delays,
        webhooks=webhooks,
        purges=PurgeService(
            db=admin_database,
            files=NamespaceFileRemover(file_store),
            settings=settings.purge,
            job_timeout_s=settings.job_timeout_s,
            lease_grace_s=settings.sweep.job_lease_grace_s,
        ),
    )
    runtime = WorkerRuntime(
        handlers,
        database,
        admin_database.dispose,
        http,
        fetcher,
        webhook_sender,
        documents=cleanup,
        jobs=JobOperations(database, JobCommands(jobs, queue), metering),
        retrievals=RetrievalOperations(database, contexts, settings.retrieval),
        similarity=SimilarityOperations(
            database, SimilarityService(embedder, settings.similarity), metering
        ),
    )
    return runtime, embedder


async def verify_embedding_setup(database: Database, embedder: Embedder) -> None:
    """Fail fast on a misconfigured embedder: config, database column, and model must agree.

    The probe call is metered with the log-only recorder (no namespace, spec §9.8).
    """
    async with database.control_plane_session() as session:
        column = await ChunkRepo().embedding_column_dimensions(session)
    await embedder.verify_dimensions(column_dimensions=column, recorder=LogOnlyUsageRecorder())

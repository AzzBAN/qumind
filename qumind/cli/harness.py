"""Local harness commands: ``ingest``, ``topics``, ``retrieve``, ``assess`` (plan P1-46).

Thin adapter. It builds the worker's own runtime (``build_runtime``) with an in-process queue,
so ingestion and job runs use exactly the services the worker uses, then prints the result.
It needs the same environment as the worker (database URLs, model roles), plus Postgres; it
does not need Redis or a worker process.

``assess`` runs a registered pipeline by name. The ``assessment`` pipeline is Phase 2, so in
Phase 1 it exits with "pipeline not available" unless something registered it.
"""

import asyncio
import json
import sys
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from sqlalchemy.exc import SQLAlchemyError

from qumind.cli.admin import fail, load_settings, run_admin
from qumind.cli.inline_queue import InlineQueue
from qumind.core.config import Settings
from qumind.core.db.rls import RlsContext
from qumind.core.documents.schemas import CollectionUpsert, ContentType, DocumentUpsert, PathSegment
from qumind.core.errors import QumindError
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.llm.embedder import Embedder
from qumind.core.observability import configure_logging
from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.coverage import CoverageRetriever
from qumind.core.retrieval.schemas import RetrievalScope, RetrievedContext
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.runtime import WorkerRuntime, build_runtime, verify_embedding_setup
from qumind.core.tenancy.commands import NamespaceCommands
from qumind.core.topics.service import TopicService

DEFAULT_NAMESPACE = "local-dev"
DEFAULT_COLLECTION = "samples"
DEFAULT_BUDGET_TOKENS = 4000
DEV_CLIENT_APP_NAME = "local-dev"
KEY_SEPARATOR = "--"
SUCCEEDED_STATUS = "succeeded"  # JobStatus.SUCCEEDED; adapters do not import ORM models
SUPPORTED_SUFFIXES: dict[str, ContentType] = {".md": "text/markdown", ".txt": "text/plain"}

ClientAppOpt = Annotated[
    uuid.UUID | None,
    typer.Option("--client-app", help="Client app ID (UUID). Omit to create a local dev one."),
]
NamespaceOpt = Annotated[str, typer.Option("--namespace", help="Namespace external key.")]
CollectionOpt = Annotated[str, typer.Option("--collection", help="Collection external key.")]


@dataclass(frozen=True, slots=True)
class SampleDocument:
    key: str
    upsert: DocumentUpsert


@dataclass(frozen=True, slots=True)
class Session:
    runtime: WorkerRuntime
    embedder: Embedder
    queue: InlineQueue
    settings: Settings


def load_sample_documents(root: Path) -> list[SampleDocument]:
    """Read ``.md`` and ``.txt`` files under ``root``. Sub-directories become the path.

    The document key is the relative path joined with ``--``; other file types are skipped.
    """
    documents: list[SampleDocument] = []
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        content_type = SUPPORTED_SUFFIXES.get(file.suffix.lower())
        content = file.read_text(encoding="utf-8") if content_type else ""
        if content_type is None or not content.strip():
            continue
        parts = file.relative_to(root).parts
        path = [PathSegment(key=key, sort_order=0) for key in parts[:-1]]
        documents.append(
            SampleDocument(
                key=KEY_SEPARATOR.join(parts),
                upsert=DocumentUpsert(
                    content=content, path=path, title=file.stem, content_type=content_type
                ),
            )
        )
    return documents


async def _session[T](
    action: Callable[[Session], Awaitable[T]], *, registry: PipelineRegistry | None = None
) -> T:
    settings = load_settings()
    configure_logging(stream=sys.stderr)  # stdout carries only the command's result
    queue = InlineQueue(max_attempts=settings.task_max_attempts)
    runtime, embedder = build_runtime(settings, queue, registry)
    try:
        await verify_embedding_setup(runtime.database, embedder)
        return await action(Session(runtime, embedder, queue, settings))
    finally:
        await runtime.aclose()


def _run[T](
    action: Callable[[Session], Awaitable[T]], *, registry: PipelineRegistry | None = None
) -> T:
    try:
        return asyncio.run(_session(action, registry=registry))
    except QumindError as e:
        raise fail(e.message) from None
    except (SQLAlchemyError, OSError):
        raise fail("the database or a model server is unavailable") from None


def _resolve_client_app(client_app: uuid.UUID | None) -> uuid.UUID:
    if client_app is not None:
        return client_app
    created = run_admin(lambda service: service.create_client_app(DEV_CLIENT_APP_NAME))
    typer.echo(f"created local dev client app: {created.id}", err=True)
    return created.id


def ingest(
    path: Annotated[Path, typer.Argument(help="Directory of .md/.txt files to index.")],
    client_app: ClientAppOpt = None,
    namespace: NamespaceOpt = DEFAULT_NAMESPACE,
    collection: CollectionOpt = DEFAULT_COLLECTION,
) -> None:
    """Index a directory in process and print the collection's indexing status."""
    if not path.is_dir():
        raise fail(f"not a directory: {path}")
    documents = load_sample_documents(path)
    if not documents:
        raise fail(f"no .md or .txt files with content under {path}")
    app_id = _resolve_client_app(client_app)

    async def action(session: Session) -> bool:
        commands = session.runtime.documents
        await NamespaceCommands(session.runtime.database, queue=session.queue).put(
            app_id, namespace
        )
        await commands.put_collection(app_id, namespace, collection, CollectionUpsert())
        for doc in documents:
            await commands.put_document(app_id, namespace, collection, doc.key, doc.upsert)
        report = await session.queue.drain(session.runtime.handlers)
        status = await CollectionReads(session.runtime.database).collection_status(
            app_id, namespace, collection
        )
        typer.echo(f"client_app_id: {app_id}")
        typer.echo(f"namespace: {namespace}")
        typer.echo(f"collection: {collection}")
        typer.echo(f"documents: {status.document_count}")
        typer.echo(f"indexed: {status.indexed_count}")
        typer.echo(f"failed: {status.failed_count}")
        typer.echo(f"chunks: {status.chunk_count}")
        typer.echo(f"topics: {status.topic_count}")
        typer.echo(f"embedding_model: {status.embedding_model}")
        return status.failed_count == 0 and not report.failed

    if not _run(action):
        raise fail("some documents or tasks failed; see the counts above")


def topics(
    client_app: Annotated[uuid.UUID, typer.Option("--client-app", help="Client app ID.")],
    namespace: NamespaceOpt = DEFAULT_NAMESPACE,
    collection: CollectionOpt = DEFAULT_COLLECTION,
) -> None:
    """List topic IDs of a collection (input for ``retrieve --strategy targeted``)."""

    async def action(session: Session) -> None:
        page = await CollectionReads(session.runtime.database).list_topics(
            client_app, namespace, collection
        )
        for topic in page.items:
            typer.echo(f"{topic.id}\t{topic.document_count}\t{topic.label}")

    _run(action)


def retrieve(
    client_app: Annotated[uuid.UUID, typer.Option("--client-app", help="Client app ID.")],
    strategy: Annotated[str, typer.Option("--strategy", help="coverage or targeted.")] = "coverage",
    namespace: NamespaceOpt = DEFAULT_NAMESPACE,
    collection: CollectionOpt = DEFAULT_COLLECTION,
    topic: Annotated[list[uuid.UUID] | None, typer.Option("--topic", help="Topic ID.")] = None,
    budget_tokens: Annotated[int, typer.Option("--budget-tokens", min=1)] = DEFAULT_BUDGET_TOKENS,
) -> None:
    """Print the context a strategy returns for a collection, for debugging."""
    if strategy not in ("coverage", "targeted"):
        raise fail("strategy must be coverage or targeted")
    if strategy == "targeted" and not topic:
        raise fail("targeted retrieval needs at least one --topic")

    async def action(session: Session) -> RetrievedContext:
        runtime = session.runtime
        ns = await NamespaceCommands(runtime.database, queue=session.queue).put(
            client_app, namespace
        )
        coll = await runtime.documents.put_collection(
            client_app, namespace, collection, CollectionUpsert()
        )
        scope = RetrievalScope(
            namespace_id=ns.id,
            collection_ids=(coll.id,),
            embedding_model=session.embedder.model,
        )
        budget = TokenBudget(budget_tokens)
        async with runtime.database.unit_of_work(RlsContext(namespace_id=ns.id)) as db_session:
            if strategy == "targeted":
                targeted = TargetedRetriever(TopicService(session.settings.topics))
                return await targeted.retrieve(db_session, scope, topic or [], budget)
            return await CoverageRetriever().retrieve(db_session, scope, budget)

    _print_context(_run(action))


def _print_context(context: RetrievedContext) -> None:
    meta = context.metadata
    typer.echo(f"strategy: {meta.strategy}  chunks: {meta.chunk_count}  tokens: {meta.token_count}")
    for group in meta.uncovered_group_keys:
        typer.echo(f"uncovered_group: {group}")
    for chunk in context.chunks:
        heading = " > ".join(chunk.heading_trail) or "-"
        typer.echo(f"\nchunk_id: {chunk.chunk_id}")
        typer.echo(
            f"document: {chunk.document_key}  heading: {heading}  tokens: {chunk.token_count}"
        )
        typer.echo(chunk.text)


def assess(
    client_app: Annotated[uuid.UUID, typer.Option("--client-app", help="Client app ID.")],
    pipeline: Annotated[str, typer.Option("--pipeline")] = "assessment",
    namespace: NamespaceOpt = DEFAULT_NAMESPACE,
    job_input: Annotated[str, typer.Option("--input", help="Pipeline input as JSON.")] = "{}",
    idempotency_key: Annotated[str | None, typer.Option("--idempotency-key")] = None,
) -> None:
    """Run a registered pipeline as a job in process and print its output."""
    registry = PipelineRegistry.from_entry_points()
    if pipeline not in registry.names():
        available = ", ".join(registry.names()) or "none"
        raise fail(f"pipeline not available: {pipeline} (registered: {available})")
    try:
        parsed: Any = json.loads(job_input)
    except json.JSONDecodeError:
        raise fail("--input must be valid JSON") from None
    if not isinstance(parsed, dict):
        raise fail("--input must be a JSON object")
    key = idempotency_key or f"cli-{uuid.uuid4()}"

    async def action(session: Session) -> bool:
        jobs = session.runtime.jobs
        submitted = await jobs.submit(
            client_app, namespace, pipeline=pipeline, idempotency_key=key, job_input=parsed
        )
        await session.queue.drain(session.runtime.handlers)
        detail = await jobs.get(client_app, namespace, submitted.job.id)
        job = detail.job
        typer.echo(f"job_id: {job.id}")
        typer.echo(f"status: {job.status}")
        typer.echo(f"output: {json.dumps(job.output, default=str)}")
        typer.echo(f"error: {json.dumps(job.error, default=str)}")
        return job.status == SUCCEEDED_STATUS

    if not _run(action, registry=registry):
        raise fail("the job did not succeed")

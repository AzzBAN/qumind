"""Local harness commands: ``ingest``, ``topics``, ``retrieve``, ``run``, ``similarity``.

Thin adapter. It builds the worker's own runtime (``build_runtime``) with an in-process queue,
so ingestion, retrieval, similarity, and job runs use the exact services the API and worker use,
then prints the result. It needs the same environment as the worker (database URLs, model
roles), plus Postgres; it does not need Redis or a worker process.

``run`` executes any registered pipeline by name from a JSON input file and exits with
"pipeline not available" when no pipeline of that name is registered.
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
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from qumind.cli.admin import fail, load_settings, run_admin
from qumind.cli.inline_queue import InlineQueue
from qumind.core.config import Settings
from qumind.core.documents.schemas import CollectionUpsert, ContentType, DocumentUpsert, PathSegment
from qumind.core.errors import QumindError
from qumind.core.ingestion.reads import CollectionReads
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.retrievals import RequestedStrategy, RetrievalQuery, RetrievalResult
from qumind.core.llm.embedder import Embedder
from qumind.core.observability import configure_logging
from qumind.core.runtime import WorkerRuntime, build_runtime, verify_embedding_setup
from qumind.core.similarity.schemas import SimilarityRequest, SimilarityResult
from qumind.core.tenancy.commands import NamespaceCommands

DEFAULT_NAMESPACE = "local-dev"
DEFAULT_COLLECTION = "samples"
DEV_CLIENT_APP_NAME = "local-dev"
KEY_SEPARATOR = "--"
SUCCEEDED_STATUS = "succeeded"  # JobStatus.SUCCEEDED; adapters do not import ORM models
SUPPORTED_SUFFIXES: dict[str, ContentType] = {".md": "text/markdown", ".txt": "text/plain"}

_STRATEGIES: dict[str, RequestedStrategy] = {
    "auto": "auto",
    "full_scope": "full_scope",
    "coverage": "coverage",
    "targeted": "targeted",
}

ClientAppOpt = Annotated[
    uuid.UUID | None,
    typer.Option("--client-app", help="Client app ID (UUID). Omit to create a local dev one."),
]
RequiredClientAppOpt = Annotated[uuid.UUID, typer.Option("--client-app", help="Client app ID.")]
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


def _load_json_object(path: Path, *, flag: str) -> dict[str, Any]:
    if not path.is_file():
        raise fail(f"{flag} file not found: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise fail(f"{flag} must be valid UTF-8 JSON") from None
    except OSError:
        raise fail(f"could not read {flag} file: {path}") from None
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError:
        raise fail(f"{flag} must contain valid JSON") from None
    if not isinstance(parsed, dict):
        raise fail(f"{flag} must contain a JSON object")
    return parsed


def _format_retrieval(result: RetrievalResult, *, include_text: bool) -> dict[str, Any]:
    """Match the JSON response shape of ``POST /v1/namespaces/{namespace}/retrievals``."""
    chunks: list[dict[str, Any]] = []
    for chunk in result.chunks:
        entry: dict[str, Any] = {
            "chunk_id": str(chunk.chunk_id),
            "collection_key": chunk.collection_key,
            "document_key": chunk.document_key,
            "ordinal": chunk.ordinal,
            "heading_trail": list(chunk.heading_trail),
            "path_keys": list(chunk.path_keys),
            "token_count": chunk.token_count,
            "topic_ids": [str(tid) for tid in chunk.topic_ids],
        }
        if include_text:
            entry["text"] = chunk.text
        chunks.append(entry)
    return {
        "strategy_used": result.strategy_used,
        "embedding_model": result.embedding_model,
        "chunks": chunks,
        "metadata": {
            "dropped_topic_ids": [str(tid) for tid in result.dropped_topic_ids],
            "uncovered_group_keys": list(result.uncovered_group_keys),
            "total_tokens": result.total_tokens,
            "budget_tokens": result.budget_tokens,
        },
    }


def _format_similarity(result: SimilarityResult) -> dict[str, Any]:
    """Match the JSON response shape of ``POST /v1/namespaces/{namespace}/similarity/pairs``."""
    return {
        "embedding_model": result.embedding_model,
        "pairs": [{"a": pair.a, "b": pair.b, "score": pair.score} for pair in result.pairs],
    }


def _build_similarity_request(
    *,
    input_file: Path | None,
    text: list[str] | None,
    against: list[str] | None,
    min_score: float | None,
    max_pairs: int | None,
) -> SimilarityRequest:
    has_flags = bool(text) or bool(against) or min_score is not None or max_pairs is not None
    if input_file is not None and has_flags:
        raise fail("pass either --input or --text/--min-score flags, not both")
    if input_file is not None:
        payload = _load_json_object(input_file, flag="--input")
    else:
        if not text:
            raise fail("provide --input FILE or at least one --text with --min-score")
        if min_score is None:
            raise fail("--min-score is required when using --text")
        payload = {"texts": text, "min_score": min_score}
        if against is not None:
            payload["against"] = against
        if max_pairs is not None:
            payload["max_pairs"] = max_pairs
    try:
        return SimilarityRequest.model_validate(payload)
    except ValidationError as exc:
        # Field names only: submitted texts must never be echoed or logged.
        fields = sorted({".".join(str(p) for p in err["loc"]) or "input" for err in exc.errors()})
        raise fail(f"invalid similarity input; check: {', '.join(fields)}") from None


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
    client_app: RequiredClientAppOpt,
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
    client_app: RequiredClientAppOpt,
    namespace: NamespaceOpt = DEFAULT_NAMESPACE,
    collection: Annotated[
        list[str] | None, typer.Option("--collection", help="Collection key (repeatable).")
    ] = None,
    strategy: Annotated[
        str, typer.Option("--strategy", help="auto, full_scope, coverage, or targeted.")
    ] = "auto",
    path_prefix: Annotated[
        list[str] | None, typer.Option("--path-prefix", help="Path prefix key (repeatable).")
    ] = None,
    topic: Annotated[
        list[uuid.UUID] | None, typer.Option("--topic", help="Topic ID (for targeted).")
    ] = None,
    recent_topic: Annotated[
        list[uuid.UUID] | None,
        typer.Option("--recent-topic", help="Recent topic ID (for coverage/auto)."),
    ] = None,
    budget_tokens: Annotated[
        int | None, typer.Option("--budget-tokens", min=1, help="Token budget.")
    ] = None,
    max_groups: Annotated[
        int | None, typer.Option("--max-groups", min=1, help="Max top-level path groups.")
    ] = None,
    include_text: Annotated[
        bool, typer.Option("--include-text/--no-include-text", help="Include chunk text.")
    ] = False,
) -> None:
    """Retrieve chunks and print JSON matching ``POST /v1/namespaces/{ns}/retrievals``."""
    parsed_strategy = _STRATEGIES.get(strategy)
    if parsed_strategy is None:
        raise fail(f"strategy must be one of: {', '.join(_STRATEGIES)}")
    if parsed_strategy == "targeted" and not topic:
        raise fail("targeted retrieval needs at least one --topic")
    query = RetrievalQuery(
        collection_keys=tuple(collection) if collection else (DEFAULT_COLLECTION,),
        strategy=parsed_strategy,
        token_budget=budget_tokens,
        path_prefix=tuple(path_prefix) if path_prefix else (),
        topic_ids=tuple(topic) if topic else (),
        recent_topic_ids=tuple(recent_topic) if recent_topic else (),
        max_groups=max_groups,
    )

    async def action(session: Session) -> RetrievalResult:
        return await session.runtime.retrievals.retrieve(client_app, namespace, query)

    result = _run(action)
    typer.echo(json.dumps(_format_retrieval(result, include_text=include_text), indent=2))


def run(
    client_app: RequiredClientAppOpt,
    pipeline: Annotated[str, typer.Option("--pipeline", help="Registered pipeline name.")],
    input_file: Annotated[
        Path, typer.Option("--input", help="Path to a JSON file containing the pipeline input.")
    ],
    namespace: NamespaceOpt = DEFAULT_NAMESPACE,
    idempotency_key: Annotated[str | None, typer.Option("--idempotency-key")] = None,
) -> None:
    """Run a registered pipeline as a job in process and print its JSON result."""
    registry = PipelineRegistry.from_entry_points()
    if pipeline not in registry.names():
        available = ", ".join(registry.names()) or "none"
        raise fail(f"pipeline not available: {pipeline} (registered: {available})")
    parsed = _load_json_object(input_file, flag="--input")
    key = idempotency_key or f"cli-{uuid.uuid4()}"

    async def action(session: Session) -> bool:
        jobs = session.runtime.jobs
        submitted = await jobs.submit(
            client_app, namespace, pipeline=pipeline, idempotency_key=key, job_input=parsed
        )
        await session.queue.drain(session.runtime.handlers)
        detail = await jobs.get(client_app, namespace, submitted.job.id)
        job = detail.job
        typer.echo(
            json.dumps(
                {
                    "job_id": str(job.id),
                    "pipeline": job.pipeline,
                    "status": str(job.status),
                    "output": job.output,
                    "error": job.error,
                },
                indent=2,
                default=str,
            )
        )
        return job.status == SUCCEEDED_STATUS

    if not _run(action, registry=registry):
        raise fail("the job did not succeed")


def similarity(
    client_app: RequiredClientAppOpt,
    namespace: NamespaceOpt = DEFAULT_NAMESPACE,
    input_file: Annotated[
        Path | None,
        typer.Option("--input", help="Path to a JSON file matching POST /similarity/pairs."),
    ] = None,
    text: Annotated[
        list[str] | None, typer.Option("--text", help="Text to compare (repeatable).")
    ] = None,
    against: Annotated[
        list[str] | None,
        typer.Option("--against", help="Optional second list of texts (repeatable)."),
    ] = None,
    min_score: Annotated[
        float | None, typer.Option("--min-score", help="Minimum cosine similarity in [0.0, 1.0].")
    ] = None,
    max_pairs: Annotated[
        int | None, typer.Option("--max-pairs", min=1, help="Maximum pairs to return.")
    ] = None,
) -> None:
    """Score pairwise text similarity and print JSON matching ``POST .../similarity/pairs``."""
    request = _build_similarity_request(
        input_file=input_file,
        text=text,
        against=against,
        min_score=min_score,
        max_pairs=max_pairs,
    )

    async def action(session: Session) -> SimilarityResult:
        return await session.runtime.similarity.score_pairs(client_app, namespace, request)

    result = _run(action)
    typer.echo(json.dumps(_format_similarity(result), indent=2))

"""Phase 2B end-to-end primitives suite (plan P2B-14): HTTP, Postgres, Redis, arq, fake models.

Covers:
1. Full primitives chain: HTTP ingest -> worker index -> retrieval -> verified
   ``grounded_generation`` -> ``grounding_check`` -> ``similarity/pairs``, with signed
   webhooks, ``GET job`` usage, and ``request`` usage metering.
2. Cross-client-app isolation: client app A cannot cite client app B's chunks in
   ``grounded_generation`` or ``grounding_check``, nor read B's namespace or jobs.
3. Purge cancellation of an in-flight ``grounded_generation`` job (spec D17): no webhook is
   delivered and the namespace and all its rows/files are deleted cleanly.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from sqlalchemy import text

from qumind.core.auth.secrets import encrypt_secret
from qumind.core.config import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    ChunkingSettings,
    FetchSettings,
    ModelRetrySettings,
    ModelRole,
    ModelRoleSettings,
    PurgeSettings,
    SweepSettings,
    TopicSettings,
    WebhookSettings,
)
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.namespace_files import NamespaceFileRemover
from qumind.core.documents.service import DocumentService
from qumind.core.ingestion.chunker import StructureAwareChunker
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.service import IndexingService
from qumind.core.jobs.arq_queue import ArqTaskQueue
from qumind.core.jobs.context import DbNamespaceStatus, PipelineContextFactory
from qumind.core.jobs.handlers import TaskHandlers
from qumind.core.jobs.pipeline import PipelineRegistration
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.jobs.runner import JobRunner
from qumind.core.jobs.service import JobService
from qumind.core.jobs.sweeper import Sweeper, SweepRepo
from qumind.core.jobs.webhook_schemas import WebhookPayloadV1
from qumind.core.jobs.webhook_signing import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    verify_signature,
)
from qumind.core.jobs.webhooks import WebhookDeliveryService, WebhookScheduler
from qumind.core.llm.embedder import Embedder
from qumind.core.llm.gateway import ModelGateway
from qumind.core.metering.service import MeteringService
from qumind.core.net import AddressPolicy
from qumind.core.retrieval.targeted import TargetedRetriever
from qumind.core.tenancy.purge import PurgeResumeScan, PurgeService
from qumind.core.topics.extractor import TopicExtractor
from qumind.core.topics.service import TopicService
from tests.fakes.embedder import FakeEmbedder
from tests.fakes.file_store import FakeFileStore
from tests.fakes.generator import GeneratorResponder
from tests.fakes.model_server import DEFAULT_BASE_URL, DEFAULT_ROLE_MODELS, FakeModelServer
from tests.fakes.topic_extractor import TopicExtractorResponder
from tests.fakes.verifier import VerifierResponder
from tests.fakes.webhook_sender import ScriptedSender
from tests.integration.api.conftest import (
    SeedApp,
    SeededApp,
    build_app,
    seed_app,  # noqa: F401  # pytest fixture
    similarity_wiring,
)
from tests.integration.e2e_rig import (
    COLLECTION_URL,
    ENCRYPTION_KEY,
    LEASE_S,
    MAX_BYTES,
    NO_DELAY,
    NS_URL,
    WEBHOOK_SECRET,
    WEBHOOK_URL,
    ingest_documents,
)
from tests.integration.jobs.harness import MAX_ATTEMPTS, Unused, run_burst
from tests.integration.seeding import owner_engine
from tests.integration.tenancy.purge_rig import count_all, namespace_exists
from tests.integration.topic_stack import EMBEDDER_MODEL, EXTRACTOR_MODEL
from tests.support.postgres import DbUrls

pytestmark = pytest.mark.integration

GENERATOR_MODEL = DEFAULT_ROLE_MODELS[ModelRole.GENERATOR]
VERIFIER_MODEL = DEFAULT_ROLE_MODELS[ModelRole.VERIFIER]
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"statement": {"type": "string", "maxLength": 300}},
    "required": ["statement"],
}


class _ModelGate:
    """Deterministic pause hook on the next generator chat completion request."""

    def __init__(self) -> None:
        self._armed = False
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def arm(self) -> None:
        self._armed = True
        self.entered.clear()
        self.release.clear()

    def disarm(self) -> None:
        self._armed = False
        self.release.set()

    async def maybe_pause(self, request: httpx.Request) -> None:
        if not self._armed or request.url.path != "/v1/chat/completions":
            return
        payload = json.loads(request.content)
        if payload.get("model") != GENERATOR_MODEL:
            return
        self._armed = False
        self.entered.set()
        await self.release.wait()


class _GatedTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport, gate: _ModelGate) -> None:
        self._inner = inner
        self._gate = gate

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await self._gate.maybe_pause(request)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


@dataclass(frozen=True, slots=True)
class PrimitivesRig:
    api: httpx.AsyncClient
    app: SeededApp
    handlers: TaskHandlers
    redis_url: str
    sender: ScriptedSender
    db: Database
    files: FakeFileStore
    server: FakeModelServer
    gate: _ModelGate

    async def run_worker(self) -> None:
        await run_burst(self.redis_url, self.handlers)


def _all_role_models() -> dict[ModelRole, ModelRoleSettings]:
    return {
        role: ModelRoleSettings(
            base_url=DEFAULT_BASE_URL,
            model=DEFAULT_ROLE_MODELS[role],
            input_cost_micros_per_1m_tokens=1_000_000,
            output_cost_micros_per_1m_tokens=2_000_000,
        )
        for role in (
            ModelRole.EMBEDDER,
            ModelRole.TOPIC_EXTRACTOR,
            ModelRole.GENERATOR,
            ModelRole.VERIFIER,
        )
    }


def _full_model_server() -> FakeModelServer:
    return FakeModelServer(
        chat_models={
            GENERATOR_MODEL: GeneratorResponder(),
            VERIFIER_MODEL: VerifierResponder(),
            EXTRACTOR_MODEL: TopicExtractorResponder(topic_count=3),
        },
        embedding_models={EMBEDDER_MODEL: FakeEmbedder(DEFAULT_EMBEDDING_DIMENSIONS)},
    )


async def _configure_webhook(urls: DbUrls, client_app_id: uuid.UUID) -> None:
    envelope = encrypt_secret(WEBHOOK_SECRET, ENCRYPTION_KEY, client_app_id.bytes)
    async with owner_engine(urls) as eng, eng.begin() as conn:
        await conn.execute(
            text("UPDATE client_app SET webhook_url = :u, webhook_secret = :s WHERE id = :i"),
            {"u": WEBHOOK_URL, "s": envelope, "i": client_app_id},
        )


def _builtin_registrations() -> tuple[PipelineRegistration[Any, Any], ...]:
    registry = PipelineRegistry.from_distribution("qumind-ai")
    return tuple(registry.get(name) for name in registry.names())


def _worker_handlers(
    *,
    app_db: Database,
    admin_db: Database,
    queue: ArqTaskQueue,
    files: FakeFileStore,
    documents: DocumentCommands,
    gateway: ModelGateway,
    metering: MeteringService,
    sender: ScriptedSender,
    registrations: tuple[PipelineRegistration[Any, Any], ...],
) -> TaskHandlers:
    registry = PipelineRegistry()
    for registration in registrations:
        registry.register(registration)
    topics = TopicService(TopicSettings())
    contexts = PipelineContextFactory(
        db=app_db,
        gateway=gateway,
        recorders=metering,
        targeted=TargetedRetriever(topics),
        embedding_model=EMBEDDER_MODEL,
    )
    jobs = JobService(
        app_db,
        registry,
        context_factory=contexts.for_prevalidate,
        webhooks=WebhookScheduler(),
        queue=queue,
    )
    runner = JobRunner(
        jobs=jobs,
        registry=registry,
        contexts=contexts.for_attempt,
        namespace_status=DbNamespaceStatus(app_db),
        max_attempts=MAX_ATTEMPTS,
        timeout_s=LEASE_S,
        retry_delays=NO_DELAY,
    )
    indexing = IndexingService(
        db=app_db,
        file_store=files,
        embedder=Embedder(gateway, dimensions=DEFAULT_EMBEDDING_DIMENSIONS),
        chunker=StructureAwareChunker(ChunkingSettings(), max_chunks=100),
        recorders=metering,
        topic_extractor=TopicExtractor(gateway, TopicSettings()),
        topics=topics,
    )
    webhooks = WebhookDeliveryService(
        db=app_db,
        sender=sender,
        settings=WebhookSettings(),
        encryption_key=ENCRYPTION_KEY,
        usage=metering,
    )
    purges = PurgeService(
        db=admin_db,
        files=NamespaceFileRemover(files),
        settings=PurgeSettings(poll_s=0.05),
        job_timeout_s=LEASE_S,
        lease_grace_s=60.0,
    )
    return TaskHandlers(
        indexing=indexing,
        fetches=Unused(),
        cleanup=documents,
        jobs=runner,
        sweeper=Sweeper(
            scan=SweepRepo(app_db),
            db=app_db,
            queue=queue,
            fetches=Unused(),
            settings=SweepSettings(),
            job_timeout_s=LEASE_S,
            purges=PurgeResumeScan(app_db, queue),
        ),
        max_attempts=MAX_ATTEMPTS,
        retry_delays=NO_DELAY,
        webhooks=webhooks,
        purges=purges,
    )


@pytest.fixture
async def primitives_rig(
    app_db: Database,
    admin_db: Database,
    queue: ArqTaskQueue,
    redis_url: str,
    migrated_db: DbUrls,
    seed_app: SeedApp,  # noqa: F811  # fixture imported from tests.integration.api.conftest
) -> AsyncIterator[PrimitivesRig]:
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
    app = await seed_app("e2e-primitives")
    await _configure_webhook(migrated_db, app.client_app_id)
    sender = ScriptedSender([200])
    server = _full_model_server()
    gate = _ModelGate()
    transport = _GatedTransport(server.transport(), gate)
    models = _all_role_models()
    metering = MeteringService(app_db, models, "USD")
    registrations = _builtin_registrations()

    async with httpx.AsyncClient(
        base_url=DEFAULT_BASE_URL, transport=transport, timeout=30.0
    ) as model_client:
        gateway = ModelGateway(models=models, retry=ModelRetrySettings(), client=model_client)
        handlers = _worker_handlers(
            app_db=app_db,
            admin_db=admin_db,
            queue=queue,
            files=files,
            documents=documents,
            gateway=gateway,
            metering=metering,
            sender=sender,
            registrations=registrations,
        )
        embedder = Embedder(gateway, dimensions=DEFAULT_EMBEDDING_DIMENSIONS)
        fastapi_app = build_app(
            app_db,
            documents,
            queue,
            registrations=registrations,
            embedding_model=EMBEDDER_MODEL,
            similarity=similarity_wiring(app_db, embedder, metering=metering),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fastapi_app), base_url="http://test"
        ) as api:
            try:
                yield PrimitivesRig(
                    api=api,
                    app=app,
                    handlers=handlers,
                    redis_url=redis_url,
                    sender=sender,
                    db=app_db,
                    files=files,
                    server=server,
                    gate=gate,
                )
            finally:
                gate.disarm()


async def _namespace_id(db: Database, client_app_id: uuid.UUID, key: str = "ns") -> uuid.UUID:
    async with db.unit_of_work(RlsContext(client_app_id=client_app_id)) as session:
        ns_id: uuid.UUID = (
            await session.execute(
                text("SELECT id FROM namespace WHERE external_key = :k"), {"k": key}
            )
        ).scalar_one()
    return ns_id


async def _request_usage_rows(db: Database, namespace_id: uuid.UUID) -> list[dict[str, Any]]:
    async with db.unit_of_work(RlsContext(namespace_id=namespace_id)) as session:
        rows = (
            (
                await session.execute(
                    text(
                        "SELECT source, request_id, job_id, document_id, role, model, outcome, "
                        "input_tokens, cost_micros "
                        "FROM usage_event "
                        "WHERE namespace_id = :ns AND source = 'request' "
                        "ORDER BY created_at"
                    ),
                    {"ns": namespace_id},
                )
            )
            .mappings()
            .all()
        )
    return [dict(row) for row in rows]


def _assert_signed_webhook(
    post: Any,
    *,
    job_id: str,
    pipeline: str,
    job_body: Mapping[str, Any],
) -> None:
    assert post.url == WEBHOOK_URL
    verify_signature(
        WEBHOOK_SECRET,
        post.headers[TIMESTAMP_HEADER],
        post.headers[SIGNATURE_HEADER],
        post.body,
    )
    payload = WebhookPayloadV1.model_validate_json(post.body)
    assert (str(payload.job_id), payload.pipeline, payload.status, payload.namespace) == (
        job_id,
        pipeline,
        "succeeded",
        "ns",
    )
    assert payload.output == job_body["output"]
    assert payload.usage.model_dump(mode="json") == job_body["usage"]


async def test_e2e_primitives_chain_ingest_retrieve_generate_verify_similarity_and_usage(
    primitives_rig: PrimitivesRig,
) -> None:
    rig = primitives_rig
    headers = rig.app.headers

    # 1. Arrange + Act: ingest markdown, text, and PDF documents, then index via worker.
    await ingest_documents(rig)  # type: ignore[arg-type]  # PrimitivesRig matches Rig attributes
    await rig.run_worker()

    status_resp = await rig.api.get(f"{COLLECTION_URL}/status", headers=headers)
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert (
        status_body["indexed_count"],
        status_body["failed_count"],
        status_body["is_ready"],
    ) == (3, 0, True)

    topics_resp = await rig.api.get(f"{COLLECTION_URL}/topics", headers=headers)
    assert topics_resp.status_code == 200
    canonical_topic_ids = {item["id"] for item in topics_resp.json()["items"]}
    assert canonical_topic_ids

    # 2. Act + Assert: retrieve chunks over HTTP.
    retrieval_resp = await rig.api.post(
        f"{NS_URL}/retrievals",
        json={"collection_keys": ["handbook"], "include_text": True},
        headers=headers,
    )
    assert retrieval_resp.status_code == 200, retrieval_resp.text
    retrieval = retrieval_resp.json()
    assert retrieval["strategy_used"] == "full_scope"
    assert retrieval["embedding_model"] == EMBEDDER_MODEL
    chunks_by_id = {c["chunk_id"]: c for c in retrieval["chunks"]}
    assert len(chunks_by_id) >= 3
    retrieved_chunk_ids = list(chunks_by_id)

    # 3. Act + Assert: grounded_generation (verification: required) + signed webhook + usage.
    gen_submit = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "grounded_generation",
            "idempotency_key": "e2e-prim-gen-1",
            "input": {
                "collection_keys": ["handbook"],
                "schema": SCHEMA,
                "tasks": [
                    {
                        "task_key": "t1",
                        "instruction": "Write one short statement supported by the sources.",
                        "chunk_ids": retrieved_chunk_ids,
                        "count": 2,
                    }
                ],
                "verification": "required",
            },
        },
        headers=headers,
    )
    assert gen_submit.status_code == 202, gen_submit.text
    gen_job_id = gen_submit.json()["job_id"]
    await rig.run_worker()

    gen_job_resp = await rig.api.get(f"{NS_URL}/jobs/{gen_job_id}", headers=headers)
    assert gen_job_resp.status_code == 200
    gen_job = gen_job_resp.json()
    assert gen_job["status"] == "succeeded"
    assert gen_job["output"]["prompt_version"] == "grounded_generation.v1"
    (gen_task,) = gen_job["output"]["tasks"]
    assert gen_task["task_key"] == "t1"
    assert gen_task["requested"] == 2
    assert gen_task["returned"] == 2
    assert gen_task["rejected"] == []
    for item in gen_task["results"]:
        assert isinstance(item["data"]["statement"], str)
        assert item["data"]["statement"]
        assert set(item["source_chunk_ids"]) <= set(retrieved_chunk_ids)
        assert len(item["source_chunk_ids"]) >= 1
        expected_docs = {chunks_by_id[cid]["document_key"] for cid in item["source_chunk_ids"]}
        expected_topics = {
            tid for cid in item["source_chunk_ids"] for tid in chunks_by_id[cid]["topic_ids"]
        }
        assert set(item["document_keys"]) == expected_docs
        assert set(item["topic_ids"]) == expected_topics
        assert set(item["topic_ids"]) <= canonical_topic_ids
        assert item["grounding"] == {"status": "supported"}

    assert gen_job["usage"]["model_calls"] == 3  # 1 generator + 2 verifier calls
    assert gen_job["usage"]["input_tokens"] > 0
    assert gen_job["usage"]["output_tokens"] > 0
    assert gen_job["usage"]["cost_micros_by_currency"]["USD"] > 0
    assert gen_job["usage"]["by_attempt"][0]["job_attempt"] == 1
    assert {r["role"] for r in gen_job["usage"]["by_role"]} == {"generator", "verifier"}

    assert len(rig.sender.posts) == 1
    _assert_signed_webhook(
        rig.sender.posts[0],
        job_id=gen_job_id,
        pipeline="grounded_generation",
        job_body=gen_job,
    )

    # 3b. Also exercise rejected items (unsupported verdict dropped) end-to-end.
    md_chunk_id = next(
        cid for cid, chunk in chunks_by_id.items() if chunk["document_key"] == "notes-md"
    )
    rig.server.script(
        GENERATOR_MODEL,
        json.dumps(
            {
                "items": [
                    {
                        "data": {"statement": "Tumbuhan mengubah cahaya menjadi energi."},
                        "cited_source_ids": ["S1"],
                    },
                    {
                        "data": {"statement": "Tumbuhan tidak mengubah cahaya menjadi energi."},
                        "cited_source_ids": ["S1"],
                    },
                ]
            }
        ),
    )
    rej_submit = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "grounded_generation",
            "idempotency_key": "e2e-prim-gen-rejected",
            "input": {
                "collection_keys": ["handbook"],
                "schema": SCHEMA,
                "tasks": [
                    {
                        "task_key": "t_mix",
                        "instruction": "Write supported statements from the source.",
                        "chunk_ids": [md_chunk_id],
                        "count": 2,
                    }
                ],
                "verification": "required",
            },
        },
        headers=headers,
    )
    assert rej_submit.status_code == 202, rej_submit.text
    rej_job_id = rej_submit.json()["job_id"]
    await rig.run_worker()

    rej_job = (await rig.api.get(f"{NS_URL}/jobs/{rej_job_id}", headers=headers)).json()
    assert rej_job["status"] == "succeeded"
    (rej_task,) = rej_job["output"]["tasks"]
    assert rej_task["returned"] == 1
    assert rej_task["rejected"] == [{"index": 1, "reason": "unsupported"}]
    assert len(rig.sender.posts) == 2
    _assert_signed_webhook(
        rig.sender.posts[1],
        job_id=rej_job_id,
        pipeline="grounded_generation",
        job_body=rej_job,
    )

    # 4. Act + Assert: grounding_check over retrieved chunks + signed webhook + usage.
    check_submit = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "grounding_check",
            "idempotency_key": "e2e-prim-check-1",
            "input": {
                "collection_keys": ["handbook"],
                "items": [
                    {
                        "item_key": "i_sup",
                        "claim": "Tumbuhan mengubah cahaya menjadi energi.",
                        "chunk_ids": [md_chunk_id],
                    },
                    {
                        "item_key": "i_unsup",
                        "claim": "Tumbuhan tidak mengubah cahaya menjadi energi.",
                        "chunk_ids": [md_chunk_id],
                    },
                    {
                        "item_key": "i_insuff",
                        "claim": "Jupiter is the largest planet in the solar system.",
                        "chunk_ids": [md_chunk_id],
                    },
                ],
            },
        },
        headers=headers,
    )
    assert check_submit.status_code == 202, check_submit.text
    check_job_id = check_submit.json()["job_id"]
    await rig.run_worker()

    check_job_resp = await rig.api.get(f"{NS_URL}/jobs/{check_job_id}", headers=headers)
    assert check_job_resp.status_code == 200
    check_job = check_job_resp.json()
    assert check_job["status"] == "succeeded"
    assert check_job["output"]["prompt_version"] == "grounding_check.v1"
    items = check_job["output"]["items"]
    assert [(i["item_key"], i["verdict"]) for i in items] == [
        ("i_sup", "supported"),
        ("i_unsup", "unsupported"),
        ("i_insuff", "insufficient"),
    ]
    assert items[0]["relied_on_chunk_ids"] == [md_chunk_id]
    assert items[1]["relied_on_chunk_ids"] == [md_chunk_id]
    assert items[2]["relied_on_chunk_ids"] == []
    assert check_job["usage"]["model_calls"] == 3
    assert check_job["usage"]["cost_micros_by_currency"]["USD"] > 0
    assert {r["role"] for r in check_job["usage"]["by_role"]} == {"verifier"}

    assert len(rig.sender.posts) == 3
    _assert_signed_webhook(
        rig.sender.posts[2],
        job_id=check_job_id,
        pipeline="grounding_check",
        job_body=check_job,
    )

    # 5. Act + Assert: similarity/pairs scores near-duplicate vs distinct + request usage_event.
    sim_resp = await rig.api.post(
        f"{NS_URL}/similarity/pairs",
        json={
            "texts": [
                "Tumbuhan mengubah cahaya menjadi energi.",
                "Tumbuhan mengubah cahaya menjadi energi matahari.",
                "Tektonik lempeng bergerak di atas mantel bumi.",
            ],
            "min_score": 0.7,
        },
        headers=headers,
    )
    assert sim_resp.status_code == 200, sim_resp.text
    sim_body = sim_resp.json()
    assert sim_body["embedding_model"] == EMBEDDER_MODEL
    assert [(p["a"], p["b"]) for p in sim_body["pairs"]] == [(0, 1)]
    assert 0.7 <= sim_body["pairs"][0]["score"] < 1.0

    ns_id = await _namespace_id(rig.db, rig.app.client_app_id)
    req_usage = await _request_usage_rows(rig.db, ns_id)
    assert len(req_usage) == 1
    row = req_usage[0]
    assert row["source"] == "request"
    assert row["request_id"] == uuid.UUID(sim_resp.headers["x-request-id"])
    assert row["job_id"] is None
    assert row["document_id"] is None
    assert row["role"] == "embedder"
    assert row["model"] == EMBEDDER_MODEL
    assert row["outcome"] == "succeeded"
    assert row["input_tokens"] > 0
    assert row["cost_micros"] > 0


async def test_e2e_cross_client_app_cannot_cite_foreign_chunks_or_read_foreign_jobs(
    primitives_rig: PrimitivesRig,
    seed_app: SeedApp,  # noqa: F811  # fixture imported from tests.integration.api.conftest
) -> None:
    rig = primitives_rig
    app_a = rig.app
    app_b = await seed_app("foreign-app")

    # Arrange: client app B ingests and indexes its own namespace ("ns") + submits a job.
    assert (await rig.api.put(NS_URL, headers=app_b.headers)).status_code == 200
    assert (await rig.api.put(COLLECTION_URL, json={}, headers=app_b.headers)).status_code == 200
    doc_b = await rig.api.put(
        f"{COLLECTION_URL}/documents/secret-doc",
        json={"content": "Private mineral composition in basalt rocks."},
        headers=app_b.headers,
    )
    assert doc_b.status_code == 200
    await rig.run_worker()

    ret_b = await rig.api.post(
        f"{NS_URL}/retrievals",
        json={"collection_keys": ["handbook"]},
        headers=app_b.headers,
    )
    assert ret_b.status_code == 200
    b_chunk_id = ret_b.json()["chunks"][0]["chunk_id"]

    job_b = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "grounding_check",
            "idempotency_key": "b-job-1",
            "input": {
                "collection_keys": ["handbook"],
                "items": [
                    {
                        "item_key": "i1",
                        "claim": "Private mineral composition in basalt rocks.",
                        "chunk_ids": [b_chunk_id],
                    }
                ],
            },
        },
        headers=app_b.headers,
    )
    assert job_b.status_code == 202
    b_job_id = job_b.json()["job_id"]

    # Also create A's own namespace with the exact same external key ("ns") and collection.
    assert (await rig.api.put(NS_URL, headers=app_a.headers)).status_code == 200
    assert (await rig.api.put(COLLECTION_URL, json={}, headers=app_a.headers)).status_code == 200

    # Act: A tries to cite B's chunk in grounded_generation and grounding_check, and read B's job.
    gen_cite_b = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "grounded_generation",
            "idempotency_key": "a-steal-gen",
            "input": {
                "collection_keys": ["handbook"],
                "schema": SCHEMA,
                "tasks": [
                    {
                        "task_key": "t1",
                        "instruction": "Summarize the passage.",
                        "chunk_ids": [b_chunk_id],
                        "count": 1,
                    }
                ],
            },
        },
        headers=app_a.headers,
    )
    check_cite_b = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "grounding_check",
            "idempotency_key": "a-steal-check",
            "input": {
                "collection_keys": ["handbook"],
                "items": [
                    {
                        "item_key": "i1",
                        "claim": "Private mineral composition in basalt rocks.",
                        "chunk_ids": [b_chunk_id],
                    }
                ],
            },
        },
        headers=app_a.headers,
    )
    read_b_job = await rig.api.get(f"{NS_URL}/jobs/{b_job_id}", headers=app_a.headers)

    # Also verify A cannot access a namespace key owned solely by B.
    assert (await rig.api.put("/v1/namespaces/b-only", headers=app_b.headers)).status_code == 200
    read_b_only_ns = await rig.api.get(
        f"/v1/namespaces/b-only/jobs/{b_job_id}", headers=app_a.headers
    )

    # Assert: foreign chunks are indistinguishable from unknown (422 chunk_not_found), jobs 404.
    for resp in (gen_cite_b, check_cite_b):
        assert resp.status_code == 422
        assert resp.json()["code"] == "invalid_job_input"
        assert resp.json()["data"] == {"reason": "chunk_not_found", "chunk_ids": [b_chunk_id]}

    assert read_b_job.status_code == 404
    assert read_b_job.json()["code"] == "job_not_found"
    assert read_b_only_ns.status_code == 404
    assert read_b_only_ns.json()["code"] == "namespace_not_found"


async def test_e2e_purge_cancels_inflight_grounded_generation_without_webhook(
    primitives_rig: PrimitivesRig,
    migrated_db: DbUrls,
) -> None:
    rig = primitives_rig
    headers = rig.app.headers

    # Arrange: ingest, index, and retrieve chunks so a grounded_generation job can run.
    await ingest_documents(rig)  # type: ignore[arg-type]  # PrimitivesRig matches Rig attributes
    await rig.run_worker()
    ns_id = await _namespace_id(rig.db, rig.app.client_app_id)
    assert rig.files.objects  # PDF stored in FakeFileStore before purge

    retrieval = (
        await rig.api.post(
            f"{NS_URL}/retrievals",
            json={"collection_keys": ["handbook"]},
            headers=headers,
        )
    ).json()
    chunk_ids = [c["chunk_id"] for c in retrieval["chunks"]]

    rig.gate.arm()
    submitted = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "grounded_generation",
            "idempotency_key": "e2e-purge-inflight",
            "input": {
                "collection_keys": ["handbook"],
                "schema": SCHEMA,
                "tasks": [
                    {
                        "task_key": "t1",
                        "instruction": "Write one short statement supported by the sources.",
                        "chunk_ids": chunk_ids,
                        "count": 1,
                    }
                ],
                "verification": "required",
            },
        },
        headers=headers,
    )
    assert submitted.status_code == 202
    job_id = submitted.json()["job_id"]

    # Act: start worker, pause while generator HTTP call is in-flight, then trigger DELETE.
    worker_task = asyncio.create_task(rig.run_worker())
    try:
        await asyncio.wait_for(rig.gate.entered.wait(), timeout=10.0)

        inflight = await rig.api.get(f"{NS_URL}/jobs/{job_id}", headers=headers)
        assert inflight.status_code == 200
        assert inflight.json()["status"] == "running"

        deleted = await rig.api.delete(NS_URL, headers=headers)
        assert deleted.status_code == 202

        rig.gate.release.set()
        await asyncio.wait_for(worker_task, timeout=15.0)
    finally:
        rig.gate.disarm()
        if not worker_task.done():
            worker_task.cancel()

    # Assert: no webhook delivered (spec D17), API treats namespace/job as gone, DB & files purged.
    assert rig.sender.posts == []
    after_job = await rig.api.get(f"{NS_URL}/jobs/{job_id}", headers=headers)
    assert after_job.status_code == 404
    assert after_job.json()["code"] == "namespace_not_found"

    after_status = await rig.api.get(f"{COLLECTION_URL}/status", headers=headers)
    assert after_status.status_code == 404
    assert after_status.json()["code"] == "namespace_not_found"

    assert not await namespace_exists(migrated_db, rig.app.client_app_id, ns_id)
    assert set((await count_all(migrated_db, ns_id)).values()) == {0}
    assert rig.files.objects == {}

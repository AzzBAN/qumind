"""Shared rig for the fetch-source integration tests (plan P1-30e): real Postgres, fake network."""

import uuid
from dataclasses import dataclass, field

from pydantic import SecretStr
from sqlalchemy import text

from qumind.core.db.engine import create_engine
from qumind.core.db.rls import RlsContext
from qumind.core.db.session import Database
from qumind.core.documents.deletion import DocumentDeletion
from qumind.core.documents.schemas import CollectionUpsert, DocumentUpsert, DocumentUpsertResult
from qumind.core.documents.service import DocumentService
from qumind.core.ingestion.commands import DocumentCommands
from qumind.core.ingestion.source_fetch import FetchResult, SourceFetchService
from qumind.core.jobs.queue import InMemoryTaskQueue
from tests.fakes.fetcher import FakeFetcher
from tests.fakes.file_store import FakeFileStore

COLLECTION = "handbook"
DOC = "intro"
URL = "https://files.example.com/a.md?X-Signature=sekret-token"
OTHER_URL = "https://files.example.com/b.md"
MARKDOWN = "# Respirasi\n\nSel melepaskan energi dari glukosa.\n"
MAX_BYTES = 100_000


@dataclass(frozen=True, slots=True)
class World:
    app: uuid.UUID
    ns_a: uuid.UUID
    ns_b: uuid.UUID


@dataclass
class FetchRig:
    db: Database
    world: World
    store: FakeFileStore
    fetcher: FakeFetcher
    queue: InMemoryTaskQueue
    documents: DocumentService
    deletion: DocumentDeletion
    commands: DocumentCommands
    fetch: SourceFetchService
    superuser_url: str
    ns: uuid.UUID = field(init=False)

    def __post_init__(self) -> None:
        self.ns = self.world.ns_a

    def ctx(self, ns: uuid.UUID | None = None) -> RlsContext:
        return RlsContext(namespace_id=ns or self.ns)

    async def put(self, content: str | None = None, **kw: object) -> DocumentUpsertResult:
        body = {} if content is None else {"content": content}
        async with self.db.unit_of_work(self.ctx()) as s:
            await self.documents.upsert_collection(s, self.ns, COLLECTION, CollectionUpsert())
            return await self.documents.upsert_document(
                s,
                self.world.app,
                self.ns,
                COLLECTION,
                DOC,
                DocumentUpsert.model_validate({**body, **kw}),
            )

    async def request(self, url: str = URL) -> DocumentUpsertResult:
        return await self.commands.request_fetch(self.world.app, "a", COLLECTION, DOC, url)

    async def run_fetch(self, file_id: uuid.UUID, *, final: bool = True) -> FetchResult:
        return await self.fetch.fetch_source(self.ns, file_id, is_final_attempt=final)

    async def doc_row(self) -> dict[str, object]:
        async with self.db.unit_of_work(self.ctx()) as s:
            res = await s.execute(
                text(
                    "SELECT id, status, content_hash, indexed_content_hash, index_error "
                    "FROM document WHERE external_key = :k"
                ),
                {"k": DOC},
            )
            return dict(res.mappings().one())

    async def file_rows(self) -> list[dict[str, object]]:
        """Every ``document_file`` row of the document, oldest first."""
        async with self.db.unit_of_work(self.ctx()) as s:
            res = await s.execute(
                text("SELECT * FROM document_file ORDER BY created_at, id"),
            )
            return [dict(r) for r in res.mappings()]

    async def current_file(self) -> dict[str, object]:
        current = [r for r in await self.file_rows() if r["superseded_at"] is None]
        assert len(current) == 1
        return current[0]

    async def open_app_transactions(self) -> int:
        engine = create_engine(SecretStr(self.superuser_url), pool_size=1)
        try:
            async with engine.connect() as conn:
                res = await conn.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity WHERE usename = 'qumind_app' "
                        "AND state LIKE 'idle in transaction%'"
                    )
                )
                return int(res.scalar_one())
        finally:
            await engine.dispose()

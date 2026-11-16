"""Cross-namespace isolation for the fetch-source repo methods (plan P1-30e).

Each test runs in namespace A's RLS context but passes namespace B's id as the explicit
argument, so only the repo's own ``namespace_id`` filter can hide the row (RLS would admit it).
A second check runs in B's context. ``DocumentFileRepo`` gained no delete method, so there is no
delete case; the document and file rows are deleted by the existing cascade tests.
"""

import uuid

import pytest
from sqlalchemy.exc import DBAPIError, IntegrityError

from qumind.core.documents.repo import DocumentFileRepo, DocumentRepo
from qumind.core.documents.schemas import DocumentChanges, FetchFollowUp
from qumind.core.documents.storage import storage_key
from tests.integration.documents.fetch_rig import MARKDOWN, URL, FetchRig

pytestmark = pytest.mark.integration

FILES = DocumentFileRepo()
DOCUMENTS = DocumentRepo()
HASH = "h" * 64


async def pending_fetch(rig: FetchRig) -> tuple[uuid.UUID, uuid.UUID]:
    created = await rig.put(MARKDOWN)
    result = await rig.request()
    assert isinstance(result.follow_up, FetchFollowUp)
    return created.document_id, result.follow_up.file_id


async def test_get_and_get_for_update_never_cross_namespaces(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    _, file_id = await pending_fetch(rig)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        assert await FILES.get(s, rig.world.ns_b, file_id) is None
        assert await FILES.get_for_update(s, rig.world.ns_b, file_id) is None
        assert await FILES.get(s, rig.ns, file_id) is not None
    async with rig.db.unit_of_work(rig.ctx(rig.world.ns_b)) as s:
        assert await FILES.get(s, rig.world.ns_b, file_id) is None
        assert await FILES.get_for_update(s, rig.world.ns_b, file_id) is None


async def test_mark_stored_never_updates_another_namespaces_row(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    _, file_id = await pending_fetch(rig)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        stored = await FILES.mark_stored(
            s,
            rig.world.ns_b,
            file_id,
            content_hash=HASH,
            size_bytes=1,
            mime_type="text/plain",
            source_url="https://x.example/a",
        )
    async with rig.db.unit_of_work(rig.ctx(rig.world.ns_b)) as s:
        stored_via_rls = await FILES.mark_stored(
            s,
            rig.world.ns_b,
            file_id,
            content_hash=HASH,
            size_bytes=1,
            mime_type="text/plain",
            source_url="https://x.example/a",
        )

    current = await rig.current_file()
    assert (stored, stored_via_rls) == (False, False)
    assert (current["status"], current["content_hash"], current["source_url"]) == (
        "pending",
        None,
        URL,
    )


async def test_mark_failed_and_reset_to_pending_never_update_another_namespaces_row(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    _, file_id = await pending_fetch(rig)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        failed_from_b = await FILES.mark_failed(s, rig.world.ns_b, file_id)
    assert failed_from_b is False
    assert (await rig.current_file())["status"] == "pending"

    async with rig.db.unit_of_work(rig.ctx()) as s:
        assert await FILES.mark_failed(s, rig.ns, file_id) is True
    async with rig.db.unit_of_work(rig.ctx()) as s:
        reset_from_b = await FILES.reset_to_pending(s, rig.world.ns_b, file_id)
    async with rig.db.unit_of_work(rig.ctx(rig.world.ns_b)) as s:
        reset_via_rls = await FILES.reset_to_pending(s, rig.world.ns_b, file_id)
    assert (reset_from_b, reset_via_rls) == (False, False)
    assert (await rig.current_file())["status"] == "failed"

    async with rig.db.unit_of_work(rig.ctx()) as s:
        assert await FILES.reset_to_pending(s, rig.ns, file_id) is True
    assert (await rig.current_file())["status"] == "pending"


async def test_insert_pending_fetch_cannot_attach_to_another_namespaces_document(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    document_id, _ = await pending_fetch(rig)
    key = storage_key(rig.world.app, rig.ns, uuid.uuid4(), document_id, uuid.uuid4())

    async def attempt(context_ns: uuid.UUID) -> None:
        async with rig.db.unit_of_work(rig.ctx(context_ns)) as s:
            await FILES.insert_pending_fetch(
                s,
                rig.world.ns_b,
                document_id,
                file_id=uuid.uuid4(),
                storage_key=key,
                source_url=URL,
            )

    with pytest.raises(IntegrityError):  # B's context passes RLS; the composite FK refuses
        await attempt(rig.world.ns_b)
    with pytest.raises(DBAPIError):  # A's context: RLS refuses a row stamped with B
        await attempt(rig.ns)
    assert len(await rig.file_rows()) == 2


async def test_get_current_never_returns_another_namespaces_fetch_row(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    document_id, _ = await pending_fetch(rig)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        assert await FILES.get_current(s, rig.world.ns_b, document_id) is None


async def test_mark_fetch_failed_never_updates_another_namespaces_document(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    document_id, _ = await pending_fetch(rig)

    async with rig.db.unit_of_work(rig.ctx()) as s:
        from_b = await DOCUMENTS.mark_fetch_failed(
            s, rig.world.ns_b, document_id, index_error={"code": "fetch_failed", "message": "x"}
        )
    async with rig.db.unit_of_work(rig.ctx(rig.world.ns_b)) as s:
        via_rls = await DOCUMENTS.mark_fetch_failed(
            s, rig.world.ns_b, document_id, index_error={"code": "fetch_failed", "message": "x"}
        )

    doc = await rig.doc_row()
    assert (from_b, via_rls) == (False, False)
    assert (doc["status"], doc["index_error"]) == ("pending", None)


async def test_mark_fetch_failed_requires_content_less_document(fetch_rig: FetchRig) -> None:
    rig = fetch_rig
    created = await rig.put(MARKDOWN)  # has content: no fetch is pending

    async with rig.db.unit_of_work(rig.ctx()) as s:
        matched = await DOCUMENTS.mark_fetch_failed(
            s, rig.ns, created.document_id, index_error={"code": "fetch_failed", "message": "x"}
        )

    assert matched is False
    assert (await rig.doc_row())["status"] == "pending"


async def test_clear_content_hash_never_updates_another_namespaces_document(
    fetch_rig: FetchRig,
) -> None:
    rig = fetch_rig
    created = await rig.put(MARKDOWN)
    before = (await rig.doc_row())["content_hash"]
    assert before is not None

    async with rig.db.unit_of_work(rig.ctx()) as s:
        updated = await DOCUMENTS.apply_changes(
            s, rig.world.ns_b, created.document_id, DocumentChanges(clear_content_hash=True)
        )

    assert updated is None
    assert (await rig.doc_row())["content_hash"] == before

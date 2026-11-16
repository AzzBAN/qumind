"""``plan_upsert`` with a fetch source as the document's current content (spec D29, D16)."""

import uuid
from datetime import UTC, datetime

from qumind.core.documents.hashing import hash_text
from qumind.core.documents.models import (
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
    DocumentStatus,
)
from qumind.core.documents.planning import plan_upsert
from qumind.core.documents.schemas import DocumentOutcome, DocumentUpsert

NS = uuid.uuid4()
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _document(*, status: DocumentStatus, content_hash: str | None = None) -> Document:
    return Document(
        id=uuid.uuid4(),
        namespace_id=NS,
        collection_id=uuid.uuid4(),
        external_key="doc",
        path=[],
        title=None,
        metadata_={},
        content_hash=content_hash,
        indexed_content_hash=None,
        source_updated_at=None,
        status=status.value,
        index_error=None,
        created_at=NOW,
        updated_at=NOW,
    )


def _fetch_source(status: DocumentFileStatus) -> DocumentFile:
    return DocumentFile(
        id=uuid.uuid4(),
        namespace_id=NS,
        document_id=uuid.uuid4(),
        origin=DocumentFileOrigin.FETCH.value,
        storage_key="k",
        source_url="https://example.com/a.pdf",
        status=status.value,
        superseded_at=None,
    )


def test_plan_upsert_returns_fetch_follow_up_for_failed_fetch_source() -> None:
    document = _document(status=DocumentStatus.FAILED)
    source = _fetch_source(DocumentFileStatus.FAILED)

    plan = plan_upsert(document, DocumentUpsert(title="New"), None, source)

    assert plan.outcome is DocumentOutcome.REINDEX_QUEUED
    assert plan.fetch_file_id == source.id
    assert plan.changes.reset_for_indexing is True
    assert plan.changes.title == "New"  # the metadata change is still applied


def test_plan_upsert_requeues_pending_fetch_source_on_metadata_only_put() -> None:
    document = _document(status=DocumentStatus.PENDING)
    source = _fetch_source(DocumentFileStatus.PENDING)

    plan = plan_upsert(document, DocumentUpsert(metadata={"a": 1}), None, source)

    assert (plan.outcome, plan.fetch_file_id) == (DocumentOutcome.REINDEX_QUEUED, source.id)


def test_plan_upsert_new_content_supersedes_pending_fetch_without_refetch() -> None:
    document = _document(status=DocumentStatus.PENDING)
    source = _fetch_source(DocumentFileStatus.PENDING)

    plan = plan_upsert(document, DocumentUpsert(content="# x"), hash_text("# x"), source)

    assert plan.outcome is DocumentOutcome.CONTENT_CHANGED
    assert plan.fetch_file_id is None


def test_plan_upsert_stored_fetch_source_behaves_like_any_stored_source() -> None:
    digest = hash_text("body")
    document = _document(status=DocumentStatus.INDEXED, content_hash=digest)
    document.indexed_content_hash = digest
    source = _fetch_source(DocumentFileStatus.STORED)

    plan = plan_upsert(document, DocumentUpsert(), None, source)

    assert (plan.outcome, plan.fetch_file_id) == (DocumentOutcome.UNCHANGED, None)


def test_plan_upsert_stale_put_never_requeues_a_fetch() -> None:
    document = _document(status=DocumentStatus.FAILED)
    document.source_updated_at = NOW
    source = _fetch_source(DocumentFileStatus.FAILED)
    older = DocumentUpsert(source_updated_at=datetime(2025, 1, 1, tzinfo=UTC))

    plan = plan_upsert(document, older, None, source)

    assert (plan.outcome, plan.fetch_file_id) == (DocumentOutcome.STALE_IGNORED, None)

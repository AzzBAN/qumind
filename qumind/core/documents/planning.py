"""Pure planning of a ``PUT`` on an existing document (spec §6.4 rules 3 and 6).

No I/O: ``plan_upsert`` compares the stored row with the incoming request and returns the
outcome plus the column changes to apply.
"""

from dataclasses import dataclass
from datetime import datetime

from qumind.core.documents.models import Document, DocumentStatus
from qumind.core.documents.schemas import (
    DocumentChanges,
    DocumentOutcome,
    DocumentUpsert,
)


@dataclass(frozen=True, slots=True)
class UpsertPlan:
    outcome: DocumentOutcome
    changes: DocumentChanges


def is_stale(stored: datetime | None, incoming: datetime | None) -> bool:
    """Spec §6.4 rule 3: only a strictly older ``source_updated_at`` loses."""
    return stored is not None and incoming is not None and incoming < stored


def plan_upsert(existing: Document, data: DocumentUpsert, new_hash: str | None) -> UpsertPlan:
    """Outcome and column changes for a ``PUT`` on an existing document.

    Precedence (spec §6.4 rule 6): stale_ignored, content_changed, reindex_queued,
    metadata_changed, unchanged (``created`` is decided by the caller: no existing row).
    A path/title/metadata/source_updated_at change is applied whatever the outcome, except
    ``stale_ignored``.
    """
    if is_stale(existing.source_updated_at, data.source_updated_at):
        return UpsertPlan(DocumentOutcome.STALE_IGNORED, DocumentChanges())

    path = [s.model_dump() for s in data.path] if data.path is not None else None
    changed_path = path if path is not None and path != existing.path else None
    changed_title = data.title if data.title is not None and data.title != existing.title else None
    clear_title = data.clears_title and existing.title is not None
    changed_meta = (
        data.metadata if data.metadata is not None and data.metadata != existing.metadata_ else None
    )
    new_source = (
        data.source_updated_at if data.source_updated_at != existing.source_updated_at else None
    )

    is_content_changed = new_hash is not None and new_hash != existing.content_hash
    needs_indexing = existing.content_hash is not None and (
        existing.status == DocumentStatus.FAILED
        or existing.content_hash != existing.indexed_content_hash
    )
    has_metadata_change = (
        changed_path is not None
        or changed_title is not None
        or clear_title
        or changed_meta is not None
    )

    if is_content_changed:
        outcome = DocumentOutcome.CONTENT_CHANGED
    elif needs_indexing:
        outcome = DocumentOutcome.REINDEX_QUEUED
    elif has_metadata_change:
        outcome = DocumentOutcome.METADATA_CHANGED
    else:
        outcome = DocumentOutcome.UNCHANGED

    requeue = outcome in (DocumentOutcome.CONTENT_CHANGED, DocumentOutcome.REINDEX_QUEUED)
    changes = DocumentChanges(
        path=changed_path,
        title=changed_title,
        clear_title=clear_title,
        metadata=changed_meta,
        source_updated_at=new_source,
        content_hash=new_hash if is_content_changed else None,
        reset_for_indexing=requeue,
    )
    return UpsertPlan(outcome, changes)

"""``ContentSources``: the one writer of ``document_file`` rows (spec D25, D26, D29).

Every content version, inline, uploaded, or fetched, enters through here. Callers hold the
D17 write fence and the document row lock, and commit; this class writes the immutable object
and the rows in the order the spec requires (object first, then supersede, then insert).

A fetch is a two-step source: ``request_fetch`` records a ``pending`` row that has a URL but no
content, and ``complete_fetch`` (or ``fail_fetch``) closes it. The fetched URL may carry a
signature: it is stored, never returned, logged, or put in an error, and its query string is
dropped once the row is ``stored`` (owner decision O19).
"""

import uuid
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.documents.errors import FileStoreWriteFailed, InvalidFetchUrl
from qumind.core.documents.hashing import hash_bytes
from qumind.core.documents.models import (
    Document,
    DocumentFile,
    DocumentFileOrigin,
    DocumentFileStatus,
)
from qumind.core.documents.protocols import DocumentFileStore
from qumind.core.documents.storage import FileStore, storage_key
from qumind.core.net import AddressPolicy, InvalidEgressUrl, validate_url


@dataclass(frozen=True, slots=True)
class FetchRequest:
    file_id: uuid.UUID
    coalesced: bool  # an identical URL was already pending: no new row


def strip_query(url: str) -> str:
    """``url`` without its query string and fragment (O19: kept only while pending or failed)."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


class ContentSources:
    def __init__(
        self, *, files: DocumentFileStore, file_store: FileStore, url_policy: AddressPolicy
    ) -> None:
        self._files = files
        self._file_store = file_store
        self._url_policy = url_policy

    def normalize_url(self, raw: str) -> str:
        """The URL a fetch row stores, or ``InvalidFetchUrl`` if it can never be fetched.

        Syntax and literal-address checks only (no DNS): the fetcher resolves and validates the
        host again at connect time. The error never carries the URL.
        """
        try:
            return str(validate_url(raw, self._url_policy))
        except InvalidEgressUrl as e:
            raise InvalidFetchUrl from e

    async def replace_stored(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        document: Document,
        *,
        data: bytes,
        content_hash: str,
        mime_type: str,
        origin: DocumentFileOrigin,
    ) -> DocumentFile:
        """Write a new immutable object, supersede the current source, insert the new one (D25).

        Shared by inline ``PUT`` and uploads. The object is written before the rows; if the
        commit later fails the object is unreferenced and goes with its prefix.
        """
        file_id = uuid.uuid4()
        key = storage_key(client_app_id, namespace_id, document.collection_id, document.id, file_id)
        await self._file_store.put(key, data)
        await self._files.supersede_current(session, namespace_id, document.id)
        return await self._files.insert(
            session,
            namespace_id,
            document.id,
            file_id=file_id,
            origin=origin,
            storage_key=key,
            mime_type=mime_type,
            size_bytes=len(data),
            content_hash=content_hash,
        )

    async def request_fetch(
        self,
        session: AsyncSession,
        client_app_id: uuid.UUID,
        namespace_id: uuid.UUID,
        document: Document,
        raw_url: str,
    ) -> FetchRequest:
        """Make a ``pending`` fetch of ``raw_url`` the document's current source (D29).

        An identical URL whose fetch is still pending is coalesced (O17); anything else, even
        the URL of an earlier stored or failed fetch, is a new fetch that supersedes the
        current source. The caller holds the document row lock.
        """
        url = self.normalize_url(raw_url)
        current = await self._files.get_current(session, namespace_id, document.id)
        if (
            current is not None
            and current.origin == DocumentFileOrigin.FETCH
            and current.status == DocumentFileStatus.PENDING
            and current.source_url == url
        ):
            return FetchRequest(current.id, coalesced=True)
        file_id = uuid.uuid4()
        key = storage_key(client_app_id, namespace_id, document.collection_id, document.id, file_id)
        await self._files.supersede_current(session, namespace_id, document.id)
        await self._files.insert_pending_fetch(
            session, namespace_id, document.id, file_id=file_id, storage_key=key, source_url=url
        )
        return FetchRequest(file_id, coalesced=False)

    async def requeue_failed_fetch(
        self, session: AsyncSession, namespace_id: uuid.UUID, file: DocumentFile
    ) -> None:
        """A ``PUT`` on a failed fetch sends it back to ``pending`` (D16, D29)."""
        if file.status == DocumentFileStatus.FAILED:
            await self._files.reset_to_pending(session, namespace_id, file.id)

    async def complete_fetch(
        self,
        session: AsyncSession,
        namespace_id: uuid.UUID,
        file: DocumentFile,
        *,
        data: bytes,
        mime_type: str,
    ) -> str:
        """Write the object under the row's pre-assigned key and mark the row ``stored``.

        Returns the content hash. The caller holds the document and row locks and has checked
        that the row is still current and ``pending``, so a purge or a delete cannot orphan
        the object outside a deleted prefix. The stored URL loses its query string (O19). A store
        write failure raises ``FileStoreWriteFailed`` (the only I/O error mapped here).
        """
        if file.source_url is None:
            msg = "a fetch row has no source_url"
            raise RuntimeError(msg)
        content_hash = hash_bytes(data)
        try:
            await self._file_store.put(file.storage_key, data)
        except OSError as error:
            raise FileStoreWriteFailed from error
        stored = await self._files.mark_stored(
            session,
            namespace_id,
            file.id,
            content_hash=content_hash,
            size_bytes=len(data),
            mime_type=mime_type,
            source_url=strip_query(file.source_url),
        )
        if not stored:
            msg = "mark_stored matched no row inside the locked fetch swap"
            raise RuntimeError(msg)
        return content_hash

    async def fail_fetch(
        self, session: AsyncSession, namespace_id: uuid.UUID, file_id: uuid.UUID
    ) -> bool:
        """Park a pending fetch as ``failed`` (the full URL stays for a D16 re-fetch)."""
        return await self._files.mark_failed(session, namespace_id, file_id)

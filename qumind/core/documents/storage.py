"""Original-file storage (spec B10).

Key layout: ``{client_app_id}/{namespace_id}/{collection_id}/{document_id}/{file_id}``. Internal
UUIDs in the key mean purge, collection delete, and document delete are each one prefix delete,
and a re-created external key gets a fresh prefix. Blocking disk I/O runs in ``asyncio.to_thread``.
"""

import asyncio
import contextlib
import os
import shutil
import uuid
from pathlib import Path
from typing import Protocol

from qumind.core.errors import InvalidInputError, QumindError

_SEPARATOR = "/"
_FORBIDDEN_SEGMENTS = frozenset({"", ".", ".."})


class InvalidStorageKeyError(InvalidInputError):
    code = "invalid_storage_key"
    default_message = "The storage key is invalid"


class StoredFileMissing(QumindError):  # noqa: N818  # mirrors DocumentNotFound naming
    """A ``document_file`` row points at an object the store no longer has."""

    code = "stored_file_missing"
    default_message = "The stored file is missing"


class FileStore(Protocol):
    async def put(self, key: str, data: bytes) -> None: ...

    async def get(self, key: str) -> bytes:
        """Raises ``StoredFileMissing`` when the object does not exist."""
        ...

    async def delete_prefix(self, prefix: str) -> None:
        """Delete everything under ``prefix`` (whole segments). Missing prefix is a no-op."""
        ...


def storage_prefix(*parts: uuid.UUID) -> str:
    """Prefix for a client app, namespace, collection, or document, by number of parts."""
    return _SEPARATOR.join(str(p) for p in parts)


def storage_key(
    client_app_id: uuid.UUID,
    namespace_id: uuid.UUID,
    collection_id: uuid.UUID,
    document_id: uuid.UUID,
    file_id: uuid.UUID,
) -> str:
    return storage_prefix(client_app_id, namespace_id, collection_id, document_id, file_id)


def _validate(key: str) -> list[str]:
    segments = key.split(_SEPARATOR)
    bad = (
        any(s in _FORBIDDEN_SEGMENTS for s in segments)
        or "\\" in key
        or "\x00" in key
        or key.startswith(_SEPARATOR)
    )
    if bad:
        raise InvalidStorageKeyError
    return segments


class LocalDiskFileStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def _resolve(self, key: str) -> Path:
        segments = _validate(key)
        root = self._root.resolve()
        path = (root / Path(*segments)).resolve()
        if not path.is_relative_to(root) or path == root:
            raise InvalidStorageKeyError
        return path

    async def put(self, key: str, data: bytes) -> None:
        path = self._resolve(key)
        await asyncio.to_thread(self._write, path, data)

    async def get(self, key: str) -> bytes:
        path = self._resolve(key)
        try:
            return await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError as e:
            raise StoredFileMissing from e

    async def delete_prefix(self, prefix: str) -> None:
        path = self._resolve(prefix)
        await asyncio.to_thread(self._remove, path)

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()

    @staticmethod
    def _remove(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            with contextlib.suppress(FileNotFoundError):  # a concurrent delete got there first
                shutil.rmtree(path, ignore_errors=False)
        else:
            with contextlib.suppress(FileNotFoundError):
                path.unlink()

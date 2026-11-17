"""Namespace-wide stored-file removal, for the namespace purge (spec §6.13, D15)."""

import uuid

from qumind.core.documents.storage import FileStore, storage_prefix

__all__ = ["NamespaceFileRemover"]


class NamespaceFileRemover:
    """Deletes everything under ``<client_app_id>/<namespace_id>`` (the key layout's root)."""

    def __init__(self, file_store: FileStore) -> None:
        self._file_store = file_store

    async def delete_namespace_files(
        self, client_app_id: uuid.UUID, namespace_id: uuid.UUID
    ) -> None:
        await self._file_store.delete_prefix(storage_prefix(client_app_id, namespace_id))

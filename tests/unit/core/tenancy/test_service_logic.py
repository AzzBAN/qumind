import uuid
from datetime import UTC, datetime

import pytest

from qumind.core.errors import QumindError
from qumind.core.tenancy.errors import (
    NamespaceContextMismatch,
    NamespaceFrozen,
    NamespaceNotFound,
    NamespacePurging,
)
from qumind.core.tenancy.models import Namespace, NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import NamespaceService, assert_belongs_to, require_active


def _ns(status: NamespaceStatus = NamespaceStatus.ACTIVE) -> NamespaceRead:
    return NamespaceRead(
        id=uuid.uuid4(),
        client_app_id=uuid.uuid4(),
        external_key="k",
        status=status,
        frozen_at=None,
        created_at=datetime.now(UTC),
    )


def test_require_active_passes_active_namespace() -> None:
    ns = _ns()
    assert require_active(ns) is ns


def test_require_active_rejects_frozen_with_stable_code() -> None:
    with pytest.raises(NamespaceFrozen) as exc:
        require_active(_ns(NamespaceStatus.FROZEN))
    assert exc.value.code == "namespace_frozen"


def test_require_active_treats_purging_as_not_found() -> None:
    with pytest.raises(NamespaceNotFound):
        require_active(_ns(NamespaceStatus.PURGING))


def test_rls_context_is_derived_from_resolved_namespace() -> None:
    ns = _ns()
    ctx = ns.rls_context()
    assert (ctx.client_app_id, ctx.namespace_id) == (ns.client_app_id, ns.id)


def test_assert_belongs_to_rejects_other_client_app() -> None:
    with pytest.raises(NamespaceContextMismatch):
        assert_belongs_to(_ns(), uuid.uuid4())


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (NamespaceNotFound, "namespace_not_found"),
        (NamespaceFrozen, "namespace_frozen"),
        (NamespacePurging, "namespace_purging"),
        (NamespaceContextMismatch, "namespace_context_mismatch"),
    ],
)
def test_errors_have_stable_codes(error: type[QumindError], code: str) -> None:
    assert error.code == code


class _FlakyStore:
    """Select returns None for the first ``misses`` calls (a purge finished in between)."""

    def __init__(self, misses: int) -> None:
        self.misses = misses
        self.inserts = 0
        self.selects = 0

    async def insert_if_absent(self, *_a: object) -> None:
        self.inserts += 1

    async def get_by_external_key(
        self, _s: object, client_app_id: uuid.UUID, key: str
    ) -> Namespace | None:
        self.selects += 1
        if self.selects <= self.misses:
            return None
        return Namespace(
            id=uuid.uuid4(),
            client_app_id=client_app_id,
            external_key=key,
            status=NamespaceStatus.ACTIVE.value,
            frozen_at=None,
            created_at=datetime.now(UTC),
        )


async def test_put_namespace_retries_insert_once_when_select_misses() -> None:
    store = _FlakyStore(misses=1)
    service = NamespaceService(store)  # type: ignore[arg-type]  # partial fake store

    result = await service.put_namespace(None, uuid.uuid4(), "k")  # type: ignore[arg-type]

    assert result.external_key == "k"
    assert (store.inserts, store.selects) == (2, 2)


async def test_put_namespace_second_miss_raises_not_found_without_looping() -> None:
    store = _FlakyStore(misses=10)
    service = NamespaceService(store)  # type: ignore[arg-type]  # partial fake store

    with pytest.raises(NamespaceNotFound):
        await service.put_namespace(None, uuid.uuid4(), "k")  # type: ignore[arg-type]

    assert (store.inserts, store.selects) == (2, 2)

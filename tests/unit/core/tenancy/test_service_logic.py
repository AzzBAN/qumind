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
from qumind.core.tenancy.models import NamespaceStatus
from qumind.core.tenancy.schemas import NamespaceRead
from qumind.core.tenancy.service import assert_belongs_to, require_active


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

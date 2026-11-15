import uuid

import pytest

from qumind.core.db.rls import RlsContext
from qumind.core.errors import InvalidInputError

A = uuid.UUID("11111111-1111-1111-1111-111111111111")
B = uuid.UUID("22222222-2222-2222-2222-222222222222")


@pytest.mark.parametrize("bad", ["not-a-uuid", "", "'; DROP TABLE x; --", "1234"])
def test_rls_context_rejects_non_uuid_namespace_id(bad: str) -> None:
    with pytest.raises(InvalidInputError):
        RlsContext(namespace_id=bad)  # type: ignore[arg-type]  # deliberately invalid


def test_rls_context_rejects_non_uuid_client_app_id() -> None:
    with pytest.raises(InvalidInputError):
        RlsContext(client_app_id="nope")  # type: ignore[arg-type]  # deliberately invalid


def test_rls_context_requires_at_least_one_id() -> None:
    with pytest.raises(InvalidInputError):
        RlsContext()


def test_rls_context_accepts_uuid_strings_and_normalizes() -> None:
    ctx = RlsContext(namespace_id=str(A).upper())  # type: ignore[arg-type]  # str accepted at runtime

    assert ctx.namespace_id == A


def test_rls_params_use_empty_string_for_unset_ids() -> None:
    assert RlsContext(client_app_id=A).as_params() == {
        "client_app_id": str(A),
        "namespace_id": "",
    }
    assert RlsContext(client_app_id=A, namespace_id=B).as_params()["namespace_id"] == str(B)

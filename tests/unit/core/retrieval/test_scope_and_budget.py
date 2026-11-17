"""RetrievalScope and TokenBudget input rules (plan P1-35)."""

import uuid

import pytest
from pydantic import ValidationError

from qumind.core.retrieval.budget import TokenBudget
from qumind.core.retrieval.schemas import RetrievalScope

NS = uuid.uuid4()
COL_A = uuid.uuid4()
COL_B = uuid.uuid4()
MODEL = "fake-embedder-a"


def scope(**overrides: object) -> RetrievalScope:
    fields: dict[str, object] = {
        "namespace_id": NS,
        "collection_ids": (COL_A,),
        "embedding_model": MODEL,
    }
    return RetrievalScope.model_validate({**fields, **overrides})


def test_scope_requires_at_least_one_collection() -> None:
    with pytest.raises(ValidationError):
        scope(collection_ids=())


def test_scope_deduplicates_collection_ids_keeping_first_seen_order() -> None:
    result = scope(collection_ids=(COL_B, COL_A, COL_B))

    assert result.collection_ids == (COL_B, COL_A)


@pytest.mark.parametrize("model", ["", "   "])
def test_scope_rejects_blank_embedding_model(model: str) -> None:
    with pytest.raises(ValidationError):
        scope(embedding_model=model)


def test_scope_rejects_blank_path_prefix_key() -> None:
    with pytest.raises(ValidationError):
        scope(path_prefix=("unit-1", ""))


def test_scope_has_no_path_prefix_by_default() -> None:
    assert scope().path_prefix == ()


@pytest.mark.parametrize("tokens", [0, -1])
def test_budget_rejects_non_positive_size(tokens: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        TokenBudget(max_tokens=tokens)


@pytest.mark.parametrize(("used", "fits"), [(99, True), (100, True), (101, False)])
def test_budget_fits_up_to_and_including_its_size(used: int, fits: bool) -> None:
    assert TokenBudget(max_tokens=100).fits(used) is fits

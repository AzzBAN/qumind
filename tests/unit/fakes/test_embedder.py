"""The deterministic feature-hashing embedder used in place of a real embedding model."""

import math

import pytest

from qumind.core.config import DEFAULT_EMBEDDING_DIMENSIONS
from tests.fakes.embedder import FakeEmbedder, cosine_similarity

FULLWIDTH_OFFSET = 0xFF21 - ord("A")  # 'A' -> U+FF21 FULLWIDTH LATIN CAPITAL LETTER A


def test_fake_embedder_is_deterministic() -> None:
    text = "Fotosintesis mengubah energi cahaya menjadi energi kimia."

    first = FakeEmbedder().embed(text)
    second = FakeEmbedder().embed(text)

    assert first == second
    assert len(first) == DEFAULT_EMBEDDING_DIMENSIONS
    assert math.isclose(math.fsum(x * x for x in first), 1.0, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("anchor", "similar", "unrelated"),
    [
        pytest.param(
            "Photosynthesis converts light energy into chemical energy in plants.",
            "Plants use photosynthesis to convert light into chemical energy.",
            "The stock market closed lower after the interest rate announcement.",
            id="english",
        ),
        pytest.param(
            "Fotosintesis mengubah energi cahaya menjadi energi kimia pada tumbuhan.",
            "Tumbuhan menggunakan fotosintesis untuk mengubah cahaya menjadi energi kimia.",
            "Harga saham turun setelah pengumuman suku bunga oleh bank sentral.",
            id="indonesian",
        ),
        pytest.param(
            "Hukum Newton pertama menjelaskan kelembaman benda.",
            "Kelembaman benda dijelaskan oleh hukum pertama Newton.",
            "Resep rendang membutuhkan santan dan rempah.",
            id="indonesian-reordered",
        ),
    ],
)
def test_fake_embedder_similar_texts_closer_than_unrelated(
    anchor: str, similar: str, unrelated: str
) -> None:
    embedder = FakeEmbedder()

    near = cosine_similarity(embedder.embed(anchor), embedder.embed(similar))
    far = cosine_similarity(embedder.embed(anchor), embedder.embed(unrelated))

    assert near > far
    assert near > 0.3


def test_fake_embedder_dimension_is_configurable() -> None:
    vector = FakeEmbedder(dimensions=16).embed("short text")

    assert len(vector) == 16


@pytest.mark.parametrize("dimensions", [0, -1])
def test_fake_embedder_rejects_non_positive_dimensions(dimensions: int) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        FakeEmbedder(dimensions=dimensions)


def test_fake_embedder_normalizes_case_and_unicode_width() -> None:
    embedder = FakeEmbedder()
    fullwidth_energ = "".join(chr(ord(c) + FULLWIDTH_OFFSET) for c in "ENERG")

    assert embedder.embed(f"{fullwidth_energ}I Kimia") == embedder.embed("energi kimia")


def test_fake_embedder_empty_text_is_a_unit_vector() -> None:
    vector = FakeEmbedder(dimensions=32).embed("   ")

    assert math.isclose(math.fsum(x * x for x in vector), 1.0, rel_tol=1e-9)


def test_fake_embedder_embed_many_preserves_order() -> None:
    embedder = FakeEmbedder(dimensions=64)
    texts = ["alpha beta", "gamma delta", "alpha beta"]

    vectors = embedder.embed_many(texts)

    assert vectors == [embedder.embed(t) for t in texts]


def test_cosine_similarity_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="length"):
        cosine_similarity([1.0, 0.0], [1.0])

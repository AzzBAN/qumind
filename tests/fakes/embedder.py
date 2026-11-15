"""Deterministic feature-hashing embedder (plan B4b).

Texts are normalized (Unicode NFKC, casefold), split into Unicode word tokens, and turned
into features: each word plus the character n-grams of each padded word. Every feature is
hashed (BLAKE2b, so results do not depend on ``PYTHONHASHSEED``) to a signed bucket and the
vector is L2-normalized. Texts that share words or word stems therefore land close in cosine
space, which makes similarity, dedup, and topic-merge tests meaningful in any language that
separates words with spaces (Indonesian included). It is not a semantic model: synonyms
with no shared characters do not score close.
"""

import hashlib
import math
import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from qumind.core.config import DEFAULT_EMBEDDING_DIMENSIONS

WORD_WEIGHT = 1.0
NGRAM_WEIGHT = 0.5
NGRAM_SIZES = (3, 4)
EMPTY_TEXT_FEATURE = "\x00empty"
_HASH_BYTES = 8
_WORD_RE = re.compile(r"\w+")


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _features(text: str) -> Iterator[tuple[str, float]]:
    for word in _WORD_RE.findall(normalize_text(text)):
        yield f"w:{word}", WORD_WEIGHT
        padded = f"<{word}>"
        for size in NGRAM_SIZES:
            for start in range(len(padded) - size + 1):
                yield f"c{size}:{padded[start : start + size]}", NGRAM_WEIGHT


def _bucket(feature: str, dimensions: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=_HASH_BYTES).digest()
    value = int.from_bytes(digest, "big")
    sign = 1.0 if value & 1 else -1.0
    return (value >> 1) % dimensions, sign


@dataclass(frozen=True, slots=True)
class FakeEmbedder:
    """Hash-to-vector embedder. ``dimensions`` defaults to ``QUMIND_EMBEDDING_DIMENSIONS``."""

    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS

    def __post_init__(self) -> None:
        if self.dimensions < 1:
            msg = f"dimensions must be positive, got {self.dimensions}"
            raise ValueError(msg)

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        features = list(_features(text)) or [(EMPTY_TEXT_FEATURE, WORD_WEIGHT)]
        for feature, weight in features:
            index, sign = _bucket(feature, self.dimensions)
            vector[index] += sign * weight
        norm = math.sqrt(math.fsum(x * x for x in vector))
        if norm == 0.0:  # signed features cancelled out; "" has one feature, so no recursion
            return self.embed("")
        return [x / norm for x in vector]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        msg = f"vector length mismatch: {len(a)} != {len(b)}"
        raise ValueError(msg)
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(math.fsum(x * x for x in a)) * math.sqrt(math.fsum(y * y for y in b))
    return dot / norm if norm else 0.0

import math

import pytest
from pydantic import SecretStr

from qumind.core.auth.keys import (
    KEY_BODY_LENGTH,
    generate_key,
    hash_key,
    is_well_formed,
)

PEPPER = SecretStr("unit-test-pepper")


def test_generated_key_has_256_bits_entropy_and_prefix() -> None:
    key = generate_key(PEPPER)

    assert key.raw.startswith("qmk_")
    assert len(key.raw) == 4 + KEY_BODY_LENGTH
    assert is_well_formed(key.raw)
    assert KEY_BODY_LENGTH * math.log2(62) >= 256
    assert key.key_prefix == key.raw[:8]
    assert key.raw not in repr(key)
    assert len({generate_key(PEPPER).raw for _ in range(50)}) == 50


def test_hash_is_peppered_hmac() -> None:
    key = generate_key(PEPPER)

    assert len(key.key_hash) == 32
    assert hash_key(key.raw, PEPPER) == key.key_hash
    assert hash_key(key.raw + "x", PEPPER) != key.key_hash
    assert hash_key(key.raw, PEPPER) != hash_key(key.raw, SecretStr("other-pepper"))


@pytest.mark.parametrize("bad", ["", "qmk_short", "xyz_" + "a" * 43, "qmk_" + "-" * 43])
def test_malformed_keys_are_rejected(bad: str) -> None:
    assert not is_well_formed(bad)


def test_hash_of_unencodable_key_does_not_raise() -> None:
    assert len(hash_key("qmk_\ud800", PEPPER)) == 32

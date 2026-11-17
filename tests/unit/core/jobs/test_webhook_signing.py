"""Webhook signature: HMAC-SHA256 over ``timestamp + "." + body`` (A5, security rules)."""

import hashlib
import hmac
import time

import pytest
import time_machine

from qumind.core.jobs import webhook_signing
from qumind.core.jobs.webhook_signing import (
    MAX_SIGNATURE_AGE_S,
    InvalidWebhookSignature,
    sign_payload,
    verify_signature,
)

SIGNING_KEY = "client-secret"
BODY = b'{"event":"job.completed"}'
NOW = 1_800_000_000


def test_signature_verifies_with_client_secret() -> None:
    signature = sign_payload(SIGNING_KEY, NOW, BODY)

    with time_machine.travel(NOW, tick=False):
        verify_signature(SIGNING_KEY, str(NOW), signature, BODY)


def test_signature_is_hmac_sha256_over_timestamp_dot_body() -> None:
    expected = hmac.new(SIGNING_KEY.encode(), f"{NOW}.".encode() + BODY, hashlib.sha256).hexdigest()

    assert sign_payload(SIGNING_KEY, NOW, BODY) == f"sha256={expected}"


def test_receiver_rejects_older_than_5_minutes() -> None:
    signature = sign_payload(SIGNING_KEY, NOW, BODY)

    with (
        time_machine.travel(NOW + MAX_SIGNATURE_AGE_S + 1, tick=False),
        pytest.raises(InvalidWebhookSignature),
    ):
        verify_signature(SIGNING_KEY, str(NOW), signature, BODY)


def test_receiver_accepts_exactly_five_minutes_old() -> None:
    signature = sign_payload(SIGNING_KEY, NOW, BODY)

    with time_machine.travel(NOW + MAX_SIGNATURE_AGE_S, tick=False):
        verify_signature(SIGNING_KEY, str(NOW), signature, BODY)


def test_receiver_rejects_timestamp_far_in_the_future() -> None:
    signature = sign_payload(SIGNING_KEY, NOW, BODY)

    with (
        time_machine.travel(NOW - MAX_SIGNATURE_AGE_S - 1, tick=False),
        pytest.raises(InvalidWebhookSignature),
    ):
        verify_signature(SIGNING_KEY, str(NOW), signature, BODY)


@pytest.mark.parametrize(
    ("secret", "timestamp", "body"),
    [
        ("other-secret", str(NOW), BODY),
        (SIGNING_KEY, str(NOW + 1), BODY),
        (SIGNING_KEY, str(NOW), BODY + b" "),
    ],
    ids=["wrong_secret", "wrong_timestamp", "tampered_body"],
)
def test_receiver_rejects_mismatching_input(secret: str, timestamp: str, body: bytes) -> None:
    signature = sign_payload(SIGNING_KEY, NOW, BODY)

    with time_machine.travel(NOW, tick=False), pytest.raises(InvalidWebhookSignature):
        verify_signature(secret, timestamp, signature, body)


@pytest.mark.parametrize(
    ("timestamp", "signature"),
    [("not-a-number", "sha256=ab"), (str(NOW), "ab"), (str(NOW), ""), ("", "sha256=ab")],
)
def test_receiver_rejects_malformed_headers(timestamp: str, signature: str) -> None:
    with time_machine.travel(NOW, tick=False), pytest.raises(InvalidWebhookSignature):
        verify_signature(SIGNING_KEY, timestamp, signature, BODY)


def test_verifier_compares_with_compare_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    real = hmac.compare_digest

    def spy(a: str, b: str) -> bool:
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(webhook_signing.hmac, "compare_digest", spy)
    signature = sign_payload(SIGNING_KEY, int(time.time()), BODY)

    verify_signature(SIGNING_KEY, str(int(time.time())), signature, BODY)

    assert len(calls) == 1


@pytest.mark.parametrize("signature", ["sha256=é", "sha256=‮00"])
def test_receiver_rejects_non_ascii_signature_without_a_type_error(signature: str) -> None:
    with time_machine.travel(NOW, tick=False), pytest.raises(InvalidWebhookSignature):
        verify_signature(SIGNING_KEY, str(NOW), signature, BODY)

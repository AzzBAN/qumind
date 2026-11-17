"""``RetryDelays``: exponential backoff with injected jitter (R2)."""

import pytest

from qumind.core.jobs.tasks import RetryDelays


def _no_jitter(_delay_s: float) -> float:
    return 0.0


def test_delay_doubles_per_attempt_and_is_capped() -> None:
    delays = RetryDelays(base_s=2.0, max_s=20.0, jitter=_no_jitter)

    sequence = [delays.for_attempt(attempt) for attempt in range(1, 7)]

    assert sequence == [2.0, 4.0, 8.0, 16.0, 20.0, 20.0]


def test_jitter_is_added_to_the_exponential_delay() -> None:
    delays = RetryDelays(base_s=2.0, max_s=100.0, jitter=lambda delay_s: delay_s / 2)

    assert [delays.for_attempt(a) for a in (1, 2, 3)] == [3.0, 6.0, 12.0]


def test_jitter_never_pushes_a_delay_past_the_cap() -> None:
    delays = RetryDelays(base_s=10.0, max_s=12.0, jitter=lambda delay_s: delay_s)

    assert [delays.for_attempt(a) for a in (1, 2, 5)] == [12.0, 12.0, 12.0]


def test_default_jitter_stays_within_a_quarter_of_the_delay() -> None:
    delays = RetryDelays(base_s=8.0, max_s=1000.0)

    samples = [delays.for_attempt(2) for _ in range(200)]

    assert all(16.0 <= value <= 20.0 for value in samples)
    assert len(set(samples)) > 1


def test_a_huge_attempt_number_does_not_overflow() -> None:
    delays = RetryDelays(base_s=1.0, max_s=30.0, jitter=_no_jitter)

    assert delays.for_attempt(10_000) == 30.0


@pytest.mark.parametrize("attempt", [0, -1])
def test_attempt_numbers_are_one_based(attempt: int) -> None:
    with pytest.raises(ValueError, match="attempt"):
        RetryDelays(base_s=1.0, max_s=2.0).for_attempt(attempt)

"""Retrieval domain errors. Messages and ``data`` are client-safe: never document text."""

from typing import ClassVar, Final

from qumind.core.errors import InvalidInputError, QumindError

__all__ = ["NoUsableTopics", "ScopeTooLarge"]

NO_USABLE_TOPICS_REASON: Final = "no_usable_topics"


class ScopeTooLarge(QumindError):  # noqa: N818  # name mirrors its stable code
    """The whole scope exceeds the token budget, so ``full_scope`` cannot serve it.

    The planner catches this and falls back to ``coverage``; nothing is truncated.
    """

    code: ClassVar[str] = "scope_too_large"
    default_message: ClassVar[str] = "The selected content is too large to use in full"

    def __init__(self, *, total_tokens: int, budget_tokens: int) -> None:
        super().__init__(data={"total_tokens": total_tokens, "budget_tokens": budget_tokens})


class NoUsableTopics(InvalidInputError):  # noqa: N818  # name mirrors its stable code
    """Every requested topic is unknown, outside the allow-list, or orphaned (A12)."""

    code: ClassVar[str] = "invalid_job_input"
    default_message: ClassVar[str] = "None of the requested topics can be used"

    def __init__(self) -> None:
        super().__init__(data={"reason": NO_USABLE_TOPICS_REASON})

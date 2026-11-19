"""Grounding domain errors. HTTP mapping lives in ``api/errors.py`` only."""

from enum import StrEnum
from typing import ClassVar, Final

from qumind.core.errors import InvalidInputError

CLAIM_INVALID_REASON: Final = "claim_invalid"
CLAIM_TOO_LONG_REASON: Final = "claim_too_long"


class ClaimRule(StrEnum):
    """Why a claim was refused (``data.rule``)."""

    EMPTY = "empty"
    INVALID_CHARACTER = "invalid_character"
    TOO_LONG = "too_long"


class ClaimInvalid(InvalidInputError):  # noqa: N818  # name mirrors its reason code
    """The claim is blank, too long, or holds a control character (422 ``invalid_job_input``).

    ``data.reason`` is ``claim_too_long`` for the length rule and ``claim_invalid`` otherwise;
    ``data.rule`` names the rule. The text itself is never carried.
    """

    code: ClassVar[str] = "invalid_job_input"
    default_message: ClassVar[str] = "The claim is not allowed"

    def __init__(self, rule: ClaimRule) -> None:
        reason = CLAIM_TOO_LONG_REASON if rule is ClaimRule.TOO_LONG else CLAIM_INVALID_REASON
        super().__init__(data={"reason": reason, "rule": rule.value})
        self.rule = rule

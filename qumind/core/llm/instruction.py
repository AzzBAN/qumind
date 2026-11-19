"""Client-supplied instruction text: untrusted input bound for a task block (spec §6.8, D35).

The instruction says **what to produce**; Qumind places it inside a ``<task>`` block, never in
a system prompt. Before that it is NFC-normalized, line endings become ``\\n``, control
characters other than newline and tab are rejected, the length is capped (counted before
neutralizing, so the client sees the limit it was given), and every reserved delimiter
(``<source``, ``<task``, either closing form, any case or invisible-character variant) is
neutralized rather than rejected: a legitimate instruction never fails by accident and a
hostile one cannot open or close a block.

The limit is a parameter: the deployment value lives in the calling pipeline's settings
(D23). Errors carry fixed rule codes only, never the text.
"""

import unicodedata
from enum import StrEnum
from typing import ClassVar, Final

from qumind.core.errors import InvalidInputError
from qumind.core.llm.prompts import neutralize_source_tags

DEFAULT_MAX_INSTRUCTION_CHARS: Final = 4000
INSTRUCTION_INVALID_REASON: Final = "instruction_invalid"

_ALLOWED_CONTROL: Final = frozenset({"\n", "\t"})
# Cc: C0/C1 controls and DEL. Cs: lone surrogates, which cannot be encoded for the model.
_DISALLOWED_CATEGORIES: Final = frozenset({"Cc", "Cs"})


class InstructionRule(StrEnum):
    """Why an instruction was refused (``data.rule``)."""

    EMPTY = "empty"
    INVALID_CHARACTER = "invalid_character"
    TOO_LONG = "too_long"


class InstructionInvalid(InvalidInputError):  # noqa: N818  # name mirrors its reason code
    """The instruction is blank, too long, or holds a control character (422)."""

    code: ClassVar[str] = "invalid_job_input"
    default_message: ClassVar[str] = "The instruction is not allowed"

    def __init__(self, rule: InstructionRule) -> None:
        super().__init__(data={"reason": INSTRUCTION_INVALID_REASON, "rule": rule.value})
        self.rule = rule


def sanitize_instruction(text: str, *, max_chars: int = DEFAULT_MAX_INSTRUCTION_CHARS) -> str:
    """The instruction ready for a task block, or ``InstructionInvalid``."""
    normalized = normalize_text(text)
    if not normalized.strip():
        raise InstructionInvalid(InstructionRule.EMPTY)
    if any(is_disallowed_character(char) for char in normalized):
        raise InstructionInvalid(InstructionRule.INVALID_CHARACTER)
    if len(normalized) > max_chars:
        raise InstructionInvalid(InstructionRule.TOO_LONG)
    return neutralize_source_tags(normalized)


def normalize_text(text: str) -> str:
    """NFC with ``\\r\\n`` and lone ``\\r`` turned into ``\\n``."""
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")


def is_disallowed_character(char: str) -> bool:
    """A control character (other than newline and tab) or a lone surrogate."""
    return char not in _ALLOWED_CONTROL and unicodedata.category(char) in _DISALLOWED_CATEGORIES

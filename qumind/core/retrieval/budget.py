"""Token budget for retrieved context (rules: never send unbounded context)."""

from dataclasses import dataclass

__all__ = ["TokenBudget"]


@dataclass(frozen=True, slots=True)
class TokenBudget:
    """Most tokens of source text a strategy may return, in the same unit as ``token_count``."""

    max_tokens: int

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            msg = f"max_tokens must be positive, got {self.max_tokens}"
            raise ValueError(msg)

    def fits(self, tokens: int) -> bool:
        return tokens <= self.max_tokens

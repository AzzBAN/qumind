"""``grounded_generation`` settings (spec D23, D38; plan B30).

Env prefix ``QUMIND_GROUNDED_GENERATION_``.

Limits are deployment configuration, so they are enforced in ``prevalidate`` (and again in
``run``), never in the input schema: the OpenAPI snapshot stays environment-independent.
Over a limit is ``422 invalid_job_input`` with ``data.reason``; nothing is truncated. The
client schema limits feed ``core.llm.client_schema`` and the instruction cap feeds
``core.llm.instruction``, so those modules keep no deployment values of their own.
"""

from typing import Final

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from qumind.core.config import PipelineSettings
from qumind.core.grounding.service import DEFAULT_VERIFIER_MAX_OUTPUT_TOKENS
from qumind.core.llm.client_schema import (
    DEFAULT_MAX_ARRAY_ITEMS,
    DEFAULT_MAX_DESCRIPTION_CHARS,
    DEFAULT_MAX_ENUM_VALUES,
    DEFAULT_MAX_SCHEMA_BYTES,
    DEFAULT_MAX_SCHEMA_DEPTH,
    DEFAULT_MAX_SCHEMA_NODES,
    DEFAULT_MAX_STRING_LENGTH,
    DEFAULT_MAX_TITLE_CHARS,
    ClientSchemaLimits,
)
from qumind.core.llm.instruction import DEFAULT_MAX_INSTRUCTION_CHARS

DEFAULT_MAX_TASKS: Final = 25
DEFAULT_MAX_CHUNKS_PER_TASK: Final = 40
DEFAULT_MAX_COUNT_PER_TASK: Final = 20
DEFAULT_MAX_TOTAL_COUNT: Final = 100
DEFAULT_MAX_COLLECTION_KEYS: Final = 20
# Source text of one task. Sized so sources, prompt and a full reply fit a 32k-token model;
# inline verification shows the verifier at most these chunks, the same order as
# ``grounding_check``'s 16000-token item budget.
DEFAULT_MAX_CONTEXT_TOKENS: Final = 16000
# Plan B6: stored token counts come from a heuristic counter, so budgets keep a margin.
DEFAULT_CONTEXT_SAFETY_MARGIN_PERCENT: Final = 10
# Reply budget per requested result (its data and citation). With the defaults, 20 results
# take 8000 tokens: with 14400 source tokens and the prompt this fits a 32k-token model.
DEFAULT_MAX_OUTPUT_TOKENS_PER_RESULT: Final = 400
DEFAULT_TASK_CONCURRENCY: Final = 2
DEFAULT_VERIFICATION_CONCURRENCY: Final = 4
MAX_CONTEXT_SAFETY_MARGIN_PERCENT: Final = 90
_PERCENT: Final = 100
ENV_PREFIX: Final = "QUMIND_GROUNDED_GENERATION_"


def _schema_limit(what: str, field: str, default: int) -> str:
    """A client-schema limit's description: what it bounds, its D35 default, its env var."""
    return (
        f"{what}. D35 default {default}; deployment-configurable through "
        f"`{ENV_PREFIX}{field.upper()}`"
    )


class GroundedGenerationSettings(PipelineSettings):
    model_config = SettingsConfigDict(env_prefix=ENV_PREFIX)

    max_tasks: int = Field(default=DEFAULT_MAX_TASKS, ge=1, description="Tasks per job")
    max_chunks_per_task: int = Field(
        default=DEFAULT_MAX_CHUNKS_PER_TASK, ge=1, description="Distinct chunk IDs per task"
    )
    max_count_per_task: int = Field(
        default=DEFAULT_MAX_COUNT_PER_TASK, ge=1, description="Results requested per task"
    )
    max_total_count: int = Field(
        default=DEFAULT_MAX_TOTAL_COUNT, ge=1, description="Results requested per job"
    )
    max_collection_keys: int = Field(
        default=DEFAULT_MAX_COLLECTION_KEYS, ge=1, description="Collection keys per job"
    )
    max_instruction_chars: int = Field(
        default=DEFAULT_MAX_INSTRUCTION_CHARS,
        ge=1,
        description="Characters of one task's instruction plus the schema's prompt text",
    )
    max_context_tokens: int = Field(
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        ge=1,
        description="Stored token counts of one task's chunks, before the safety margin",
    )
    context_safety_margin_percent: int = Field(
        default=DEFAULT_CONTEXT_SAFETY_MARGIN_PERCENT,
        ge=0,
        le=MAX_CONTEXT_SAFETY_MARGIN_PERCENT,
        description="Share of max_context_tokens kept free for token-count error (plan B6)",
    )
    max_output_tokens_per_result: int = Field(
        default=DEFAULT_MAX_OUTPUT_TOKENS_PER_RESULT,
        ge=1,
        description="Generator reply budget per requested result; a task's call may use this "
        "times its count plus a fixed envelope allowance",
    )
    task_concurrency: int = Field(
        default=DEFAULT_TASK_CONCURRENCY,
        ge=1,
        description="Tasks of one job generated at once (the role's concurrency cap still applies)",
    )
    verification_concurrency: int = Field(
        default=DEFAULT_VERIFICATION_CONCURRENCY,
        ge=1,
        description="Results of one task verified at once (the verifier role cap still applies)",
    )
    verifier_max_output_tokens: int = Field(
        default=DEFAULT_VERIFIER_MAX_OUTPUT_TOKENS,
        ge=1,
        description="Reply budget of one inline verifier call",
    )
    max_schema_bytes: int = Field(
        default=DEFAULT_MAX_SCHEMA_BYTES,
        ge=1,
        description=_schema_limit(
            "Serialized size of the client schema, in bytes",
            "max_schema_bytes",
            DEFAULT_MAX_SCHEMA_BYTES,
        ),
    )
    max_schema_depth: int = Field(
        default=DEFAULT_MAX_SCHEMA_DEPTH,
        ge=1,
        description=_schema_limit(
            "Nesting depth of the client schema (the root is 1)",
            "max_schema_depth",
            DEFAULT_MAX_SCHEMA_DEPTH,
        ),
    )
    max_schema_nodes: int = Field(
        default=DEFAULT_MAX_SCHEMA_NODES,
        ge=1,
        description=_schema_limit(
            "Schema nodes in the client schema", "max_schema_nodes", DEFAULT_MAX_SCHEMA_NODES
        ),
    )
    max_schema_enum_values: int = Field(
        default=DEFAULT_MAX_ENUM_VALUES,
        ge=1,
        description=_schema_limit(
            "Values of one `enum`", "max_schema_enum_values", DEFAULT_MAX_ENUM_VALUES
        ),
    )
    max_schema_string_length: int = Field(
        default=DEFAULT_MAX_STRING_LENGTH,
        ge=1,
        description=_schema_limit(
            "Largest `maxLength` a schema may set",
            "max_schema_string_length",
            DEFAULT_MAX_STRING_LENGTH,
        ),
    )
    max_schema_array_items: int = Field(
        default=DEFAULT_MAX_ARRAY_ITEMS,
        ge=1,
        description=_schema_limit(
            "Largest `maxItems` a schema may set", "max_schema_array_items", DEFAULT_MAX_ARRAY_ITEMS
        ),
    )
    max_schema_description_chars: int = Field(
        default=DEFAULT_MAX_DESCRIPTION_CHARS,
        ge=1,
        description=_schema_limit(
            "Characters of one `description`",
            "max_schema_description_chars",
            DEFAULT_MAX_DESCRIPTION_CHARS,
        ),
    )
    max_schema_title_chars: int = Field(
        default=DEFAULT_MAX_TITLE_CHARS,
        ge=1,
        description=_schema_limit(
            "Characters of one `title`", "max_schema_title_chars", DEFAULT_MAX_TITLE_CHARS
        ),
    )

    @property
    def schema_limits(self) -> ClientSchemaLimits:
        return ClientSchemaLimits(
            max_bytes=self.max_schema_bytes,
            max_depth=self.max_schema_depth,
            max_nodes=self.max_schema_nodes,
            max_enum_values=self.max_schema_enum_values,
            max_string_length=self.max_schema_string_length,
            max_array_items=self.max_schema_array_items,
            max_description_chars=self.max_schema_description_chars,
            max_title_chars=self.max_schema_title_chars,
        )

    @property
    def context_budget_tokens(self) -> int:
        """Source tokens one task may use: ``max_context_tokens`` less the safety margin."""
        kept = _PERCENT - self.context_safety_margin_percent
        return max(1, self.max_context_tokens * kept // _PERCENT)

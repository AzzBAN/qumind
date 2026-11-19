"""``grounding_check`` settings (spec D23, D38; plan B30), env prefix ``QUMIND_GROUNDING_CHECK_``.

Limits are deployment configuration, so they are enforced in ``prevalidate`` (and again in
``run``), never in the input schema: the OpenAPI snapshot stays environment-independent.
Over a limit is ``422 invalid_job_input`` with ``data.reason``; nothing is truncated.
"""

from typing import Final

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from qumind.core.config import PipelineSettings
from qumind.core.grounding.service import DEFAULT_VERIFIER_MAX_OUTPUT_TOKENS

DEFAULT_MAX_ITEMS: Final = 50
DEFAULT_MAX_CLAIM_CHARS: Final = 2000
DEFAULT_MAX_CHUNKS_PER_ITEM: Final = 20
DEFAULT_MAX_COLLECTION_KEYS: Final = 20
# Room for max_chunks_per_item chunks at the 800-token chunk ceiling.
DEFAULT_MAX_SOURCE_TOKENS_PER_ITEM: Final = 16000
DEFAULT_ITEM_CONCURRENCY: Final = 4


class GroundingCheckSettings(PipelineSettings):
    model_config = SettingsConfigDict(env_prefix="QUMIND_GROUNDING_CHECK_")

    max_items: int = Field(default=DEFAULT_MAX_ITEMS, ge=1, description="Items per job")
    max_claim_chars: int = Field(
        default=DEFAULT_MAX_CLAIM_CHARS, ge=1, description="Characters per claim"
    )
    max_chunks_per_item: int = Field(
        default=DEFAULT_MAX_CHUNKS_PER_ITEM, ge=1, description="Distinct chunk IDs per item"
    )
    max_collection_keys: int = Field(
        default=DEFAULT_MAX_COLLECTION_KEYS, ge=1, description="Collection keys per job"
    )
    max_source_tokens_per_item: int = Field(
        default=DEFAULT_MAX_SOURCE_TOKENS_PER_ITEM,
        ge=1,
        description="Sum of the stored token counts of one item's chunks",
    )
    max_output_tokens: int = Field(
        default=DEFAULT_VERIFIER_MAX_OUTPUT_TOKENS,
        ge=1,
        description="Reply budget of one verifier call",
    )
    item_concurrency: int = Field(
        default=DEFAULT_ITEM_CONCURRENCY,
        ge=1,
        description="Items of one job verified at once (the verifier role cap still applies)",
    )

"""Job domain errors. HTTP mapping lives in ``api/errors.py`` only."""

import uuid
from collections.abc import Sequence
from typing import Final

from qumind.core.config import ModelRole
from qumind.core.errors import INPUT_SCHEMA_INVALID_REASON as INPUT_SCHEMA_INVALID_REASON
from qumind.core.errors import (
    ConfigurationError,
    ConflictError,
    InvalidInputError,
    InvalidRequestError,
    NotFoundError,
)

COLLECTION_KEYS_NOT_FOUND_REASON: Final = "collection_keys_not_found"
COLLECTION_KEYS_EMPTY_REASON: Final = "collection_keys_empty"
CHUNK_NOT_FOUND_REASON: Final = "chunk_not_found"


class JobCancelled(ConflictError):  # noqa: N818  # name fixed by plan P1-39
    """The job's namespace is being purged; the run stops at the next step boundary (D17)."""

    code = "job_cancelled"
    default_message = "The job was cancelled"


class UnknownPipeline(NotFoundError):  # noqa: N818  # mirrors NamespaceNotFound naming
    code = "unknown_pipeline"
    default_message = "Unknown pipeline"


class DuplicatePipeline(ConfigurationError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """Two registrations claim one pipeline name (a deployment error, not a client error)."""

    code = "duplicate_pipeline"
    default_message = "Two pipelines share one name"


class PipelineLoadError(ConfigurationError):
    """An entry point could not be loaded or is not a pipeline registration."""

    code = "pipeline_load_error"
    default_message = "A pipeline could not be loaded"


class PipelineRoleNotConfigured(ConfigurationError):  # noqa: N818  # mirrors ModelRoleNotConfigured
    """An installed pipeline requires a model role that is not configured (spec D40)."""

    code = "pipeline_role_not_configured"
    default_message = "An installed pipeline requires an unconfigured model role"

    def __init__(self, pipeline: str, role: ModelRole) -> None:
        self.pipeline = pipeline
        self.role = role
        super().__init__(
            f"Pipeline '{pipeline}' requires model role '{role.value}', which is not configured",
            data={"pipeline": pipeline, "role": role.value},
        )


class JobNotFound(NotFoundError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """No such job in this namespace (another namespace's job looks the same)."""

    code = "job_not_found"
    default_message = "Job not found"


class IdempotencyKeyConflict(ConflictError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """The key was used with a different request body or in another namespace (A6)."""

    code = "idempotency_key_conflict"
    default_message = "This idempotency key was already used for a different request"


class InvalidJobInput(InvalidInputError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """The input breaks its pipeline's schema or a value limit (422, D19)."""

    code = "invalid_job_input"
    default_message = "The job input is invalid"


class InvalidJobTransition(ConflictError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """The requested status change is not allowed from the job's current status."""

    code = "invalid_job_transition"
    default_message = "The job cannot move to that status"


class JobLeaseLost(ConflictError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """A write came from an attempt that no longer holds the job (spec §6.13).

    The attempt number it carries is no longer the job's current one, so a newer attempt owns
    the job: the stale write is refused and changes nothing.
    """

    code = "job_lease_lost"
    default_message = "The job is now owned by a newer attempt"


class ContentNotReady(ConflictError):  # noqa: N818  # name fixed by the spec (content_not_ready)
    """The job's collections hold no indexed content at run time (spec §6.7, §7)."""

    code = "content_not_ready"
    default_message = "The selected content has not been indexed yet"


class CollectionKeysEmpty(InvalidInputError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """The input carries an empty collection key list (422): there is nothing to resolve."""

    code = "invalid_job_input"
    default_message = "The job input names no collections"

    def __init__(self) -> None:
        super().__init__(data={"reason": COLLECTION_KEYS_EMPTY_REASON, "collection_keys": []})


class CollectionKeysNotFound(InvalidInputError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """The input names collection keys this namespace does not have (422, plan B28).

    Deliberately not ``CollectionNotFound`` (a 404-class error): at submission the client sent
    a bad input, and the whole input is rejected rather than shrinking the allow-list.
    """

    code = "invalid_job_input"
    default_message = "The job input names collections that do not exist"

    def __init__(self, keys: Sequence[str]) -> None:
        self.keys: tuple[str, ...] = tuple(dict.fromkeys(keys))
        super().__init__(
            data={
                "reason": COLLECTION_KEYS_NOT_FOUND_REASON,
                "collection_keys": list(self.keys),
            }
        )


class ChunksNotFound(InvalidInputError):  # noqa: N818  # mirrors NamespaceNotFound naming
    """At submission, chunk IDs the job's scope does not serve (422, spec §6.8, D35).

    Unknown, in another namespace, outside the allow-list, stale, or embedded with another
    model: all look the same, and ``data.chunk_ids`` lists only IDs the client itself sent.
    """

    code = "invalid_job_input"
    default_message = "The job input names chunks that were not found"

    def __init__(self, chunk_ids: Sequence[uuid.UUID]) -> None:
        super().__init__(
            data={
                "reason": CHUNK_NOT_FOUND_REASON,
                "chunk_ids": [str(i) for i in dict.fromkeys(chunk_ids)],
            }
        )


class ChunksUnavailable(ConflictError):  # noqa: N818  # name fixed by the spec
    """At run time, chunks accepted at submission are no longer served (spec §6.8).

    A re-index or delete made them stale (``data.chunk_ids``), or a listed collection is gone
    (``data.collection_keys``). Only IDs and keys the client sent are carried.
    """

    code = "chunks_unavailable"
    default_message = "Some chunks are no longer available"

    def __init__(
        self,
        *,
        chunk_ids: Sequence[uuid.UUID] = (),
        collection_keys: Sequence[str] = (),
    ) -> None:
        data: dict[str, object] = {}
        if chunk_ids:
            data["chunk_ids"] = [str(i) for i in dict.fromkeys(chunk_ids)]
        if collection_keys:
            data["collection_keys"] = list(dict.fromkeys(collection_keys))
        super().__init__(data=data)


class InvalidRetrievalRequest(InvalidRequestError):  # noqa: N818  # mirrors InvalidJobInput naming
    """The sync retrieval request breaks a rule or limit (422 ``validation_error``).

    ``data["reason"]`` is one of ``scope_too_large``, ``no_usable_topics``,
    ``collection_keys_not_found``, ``token_budget_too_large``, ``field_not_allowed`` ...
    """

    default_message = "The retrieval request is invalid"

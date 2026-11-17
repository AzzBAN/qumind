"""Job domain errors. HTTP mapping lives in ``api/errors.py`` only."""

from qumind.core.errors import (
    ConfigurationError,
    ConflictError,
    InvalidInputError,
    NotFoundError,
)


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

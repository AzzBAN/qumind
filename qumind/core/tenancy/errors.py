"""Tenancy domain errors. HTTP mapping lives in ``api/errors.py`` only."""

from qumind.core.errors import ConflictError, NotFoundError, QumindError


class NamespaceNotFound(NotFoundError):  # noqa: N818  # name fixed by plan P1-10
    """Missing, owned by another client app, or being purged: all look the same (404)."""

    code = "namespace_not_found"
    default_message = "Namespace not found"


class NamespaceFrozen(ConflictError):  # noqa: N818  # name fixed by plan P1-10
    """The namespace keeps its data but accepts no new jobs (O4)."""

    code = "namespace_frozen"
    default_message = "This namespace is frozen and cannot run jobs"


class NamespacePurging(ConflictError):  # noqa: N818  # name fixed by plan P1-10
    """A write reached a namespace that is gone or being purged (D17 write fence)."""

    code = "namespace_purging"
    default_message = "This namespace is being deleted"


class NamespaceContextMismatch(QumindError):  # noqa: N818  # name fixed by plan P1-10
    """Programming error: a namespace was used under another client app's context."""

    code = "namespace_context_mismatch"
    default_message = "An internal error occurred"

"""Metering domain errors."""

from qumind.core.errors import QumindError


class InvalidUsageSource(QumindError):  # noqa: N818  # programming error, not a client error
    """A usage source was built with an invalid or mismatched field."""

    code = "invalid_usage_source"
    default_message = "An internal error occurred"

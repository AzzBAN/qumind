"""Row-level-security session context (``app.client_app_id`` / ``app.namespace_id``).

The values are bound as parameters of ``set_config(..., is_local => true)`` so they last for
the current transaction only and are never interpolated into SQL text. An unset value is
written as the empty string; policies use ``NULLIF(current_setting(..., true), '')`` so that
an empty context matches nothing (fails closed).
"""

import uuid
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from qumind.core.errors import InvalidInputError

CLIENT_APP_SETTING = "app.client_app_id"
NAMESPACE_SETTING = "app.namespace_id"

_SET_CONTEXT_SQL = text(
    "SELECT set_config(:client_app_setting, :client_app_id, true), "
    "set_config(:namespace_setting, :namespace_id, true)"
)


def _parse_uuid(value: uuid.UUID | str | None, field: str) -> uuid.UUID | None:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(value)
    except (ValueError, AttributeError, TypeError) as e:
        msg = f"{field} must be a UUID"
        raise InvalidInputError(msg) from e


@dataclass(frozen=True, slots=True)
class RlsContext:
    """Validated RLS context. Either id may be absent, but not both.

    * ``client_app_id`` only: control-plane work such as resolving a namespace.
    * ``namespace_id`` (optionally with ``client_app_id``): namespace-scoped work.
    """

    client_app_id: uuid.UUID | None = None
    namespace_id: uuid.UUID | None = None

    def __post_init__(self) -> None:
        # Coerce str input and reject anything that is not a UUID.
        object.__setattr__(self, "client_app_id", _parse_uuid(self.client_app_id, "client_app_id"))
        object.__setattr__(self, "namespace_id", _parse_uuid(self.namespace_id, "namespace_id"))
        if self.client_app_id is None and self.namespace_id is None:
            msg = "an RLS context needs a client_app_id or a namespace_id"
            raise InvalidInputError(msg)

    def as_params(self) -> dict[str, str]:
        return {
            "client_app_id": str(self.client_app_id) if self.client_app_id else "",
            "namespace_id": str(self.namespace_id) if self.namespace_id else "",
        }


async def apply_rls_context(session: AsyncSession, context: RlsContext) -> None:
    """Set the transaction-local RLS settings. Must run inside an open transaction."""
    params = {
        "client_app_setting": CLIENT_APP_SETTING,
        "namespace_setting": NAMESPACE_SETTING,
        **context.as_params(),
    }
    await session.execute(_SET_CONTEXT_SQL, params)

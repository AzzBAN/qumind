"""Namespace read model and the only sanctioned way to build its RLS context."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from qumind.core.db.rls import RlsContext
from qumind.core.tenancy.models import NamespaceStatus


class NamespaceRead(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    id: uuid.UUID = Field(description="Namespace id")
    client_app_id: uuid.UUID = Field(description="Owning client app")
    external_key: str = Field(description="Client-supplied key", examples=["org-42"])
    status: NamespaceStatus = Field(description="Lifecycle status")
    frozen_at: datetime | None = Field(default=None, description="When it was frozen")
    created_at: datetime = Field(description="Creation time (UTC)")

    def rls_context(self) -> RlsContext:
        """Context derived from the resolved row, so the two ids can never disagree (D24)."""
        return RlsContext(client_app_id=self.client_app_id, namespace_id=self.id)

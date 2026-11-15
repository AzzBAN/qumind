"""Read models for control-plane rows. Secrets and hashes never leave this layer raw."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ClientApp(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID = Field(description="Client app ID")
    name: str = Field(description="Display name", examples=["my-product"])
    webhook_url: str | None = Field(default=None, description="Job webhook target")
    has_webhook_secret: bool = Field(default=False, description="Whether a secret is stored")
    created_at: datetime


class ApiKeyRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID
    client_app_id: uuid.UUID
    key_prefix: str = Field(description="Non-secret display prefix")
    label: str | None = None
    revoked_at: datetime | None = None
    created_at: datetime

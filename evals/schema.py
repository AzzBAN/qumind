"""The eval report: a versioned, stable JSON schema shared by runs and saved baselines.

Bump ``SCHEMA_VERSION`` for any breaking change to these models. Adding a metric, label, or
suite is not a schema change.
"""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION: Literal[1] = 1

type ModelsMode = Literal["fake", "local"]
MODELS_MODES: tuple[ModelsMode, ...] = ("fake", "local")


class Direction(StrEnum):
    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"
    INFORMATIONAL = "informational"


class MetricSpec(BaseModel):
    """What a metric means and how a baseline comparison gates it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
    description: str
    unit: str
    direction: Direction
    tolerance: float = Field(ge=0, description="Allowed absolute change in the bad direction.")


class Measurement(BaseModel):
    """One metric value for one slice (e.g. ``{"chunker": ..., "language": "id"}``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    labels: dict[str, str]
    value: float

    @property
    def key(self) -> str:
        inner = ",".join(f"{name}={value}" for name, value in sorted(self.labels.items()))
        return f"{self.metric}{{{inner}}}"


class RunInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    suite: str
    models: ModelsMode
    started_at: datetime
    duration_ms: int = Field(ge=0)


class EvalReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    run: RunInfo
    metrics: tuple[MetricSpec, ...]
    measurements: tuple[Measurement, ...]

    def spec(self, metric: str) -> MetricSpec | None:
        return next((spec for spec in self.metrics if spec.name == metric), None)

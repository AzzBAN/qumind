"""Absolute quality bounds per suite, from a committed file (``evals/thresholds/<suite>.json``).

The baseline comparison (``evals.compare``) catches regressions relative to the last saved
numbers; thresholds are hard floors and ceilings that hold whatever the baseline says, so
re-saving a worse baseline cannot quietly lower the bar. A threshold applies to every
measurement of its metric whose labels include the threshold's ``labels``. A threshold that
matches no measurement is itself a breach, so a renamed metric cannot drop its bound.

``--models local`` reads ``<suite>.local.json`` instead: real models have their own bar.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evals.errors import EvalError
from evals.schema import Measurement, ModelsMode

DEFAULT_THRESHOLD_DIR = Path(__file__).resolve().parent / "thresholds"


class Threshold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str = Field(min_length=1)
    labels: dict[str, str] = Field(default_factory=dict)
    min: float | None = None
    max: float | None = None
    reason: str = ""

    @model_validator(mode="after")
    def _has_a_bound(self) -> Self:
        if self.min is None and self.max is None:
            raise ValueError("a threshold needs min or max")
        return self

    def applies_to(self, measurement: Measurement) -> bool:
        return measurement.metric == self.metric and self.labels.items() <= (
            measurement.labels.items()
        )

    def describe(self) -> str:
        bounds = []
        if self.min is not None:
            bounds.append(f"min {self.min}")
        if self.max is not None:
            bounds.append(f"max {self.max}")
        return " and ".join(bounds)


class _ThresholdFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str = ""
    thresholds: tuple[Threshold, ...]


@dataclass(frozen=True, slots=True)
class Breach:
    key: str
    value: float | None
    reason: str


def default_thresholds_path(suite: str, models: ModelsMode) -> Path:
    suffix = "" if models == "fake" else f".{models}"
    return DEFAULT_THRESHOLD_DIR / f"{suite}{suffix}.json"


def load_thresholds(path: Path) -> tuple[Threshold, ...]:
    if not path.is_file():
        return ()
    try:
        return _ThresholdFile.model_validate_json(path.read_bytes()).thresholds
    except ValidationError as error:
        raise EvalError(f"thresholds file {path} is invalid: {error}") from error


def _breach(threshold: Threshold, measurement: Measurement) -> Breach | None:
    value = measurement.value
    too_low = threshold.min is not None and value < threshold.min
    too_high = threshold.max is not None and value > threshold.max
    if not (too_low or too_high):
        return None
    return Breach(key=measurement.key, value=value, reason=f"outside {threshold.describe()}")


def check_thresholds(
    thresholds: Sequence[Threshold], measurements: Sequence[Measurement]
) -> list[Breach]:
    breaches: list[Breach] = []
    for threshold in thresholds:
        matched = [m for m in measurements if threshold.applies_to(m)]
        if not matched:
            labels = ",".join(f"{k}={v}" for k, v in sorted(threshold.labels.items()))
            key = f"{threshold.metric}{{{labels}}}"
            breaches.append(Breach(key=key, value=None, reason="no measurement matches"))
        breaches.extend(b for m in matched if (b := _breach(threshold, m)) is not None)
    return sorted(breaches, key=lambda b: b.key)

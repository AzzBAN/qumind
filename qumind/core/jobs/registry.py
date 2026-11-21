"""Pipeline discovery through Python entry points, group ``qumind.pipelines`` (plan B11).

Each entry point resolves to a ``PipelineRegistration`` whose ``name`` equals the entry point
name. ``core`` never imports a pipeline statically.
"""

from collections.abc import Collection, Iterable
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Final, Self

from qumind.core.config import ModelRole
from qumind.core.jobs.errors import (
    DuplicatePipeline,
    PipelineLoadError,
    PipelineRoleNotConfigured,
    UnknownPipeline,
)
from qumind.core.jobs.pipeline import PipelineRegistration

__all__ = ["ENTRY_POINT_GROUP", "PipelineRegistry"]

ENTRY_POINT_GROUP: Final = "qumind.pipelines"

type AnyRegistration = PipelineRegistration[Any, Any]


class PipelineRegistry:
    def __init__(self) -> None:
        self._pipelines: dict[str, AnyRegistration] = {}

    @classmethod
    def from_entry_points(cls, points: Iterable[EntryPoint] | None = None) -> Self:
        """Load ``points`` (default: the installed ``qumind.pipelines`` group)."""
        selected = entry_points(group=ENTRY_POINT_GROUP) if points is None else points
        registry = cls()
        for point in selected:
            registry.register(_load(point))
        return registry

    @classmethod
    def from_distribution(cls, distribution: str) -> Self:
        """Load only ``distribution``'s ``qumind.pipelines`` entry points (for snapshots)."""
        own = [
            point
            for point in entry_points(group=ENTRY_POINT_GROUP)
            if point.dist is not None and point.dist.name == distribution
        ]
        return cls.from_entry_points(own)

    def register(self, registration: AnyRegistration) -> None:
        if registration.name in self._pipelines:
            raise DuplicatePipeline(data={"pipeline": registration.name})
        self._pipelines[registration.name] = registration

    def get(self, name: str) -> AnyRegistration:
        try:
            return self._pipelines[name]
        except KeyError:
            raise UnknownPipeline(data={"pipeline": name}) from None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._pipelines))

    def check_required_roles(self, configured: Collection[ModelRole]) -> None:
        """Refuse startup when an installed pipeline needs an unconfigured role (spec D40)."""
        present = frozenset(configured)
        for name in self.names():
            missing = sorted(self._pipelines[name].required_roles - present, key=lambda r: r.value)
            if missing:
                raise PipelineRoleNotConfigured(name, missing[0])


def _load(point: EntryPoint) -> AnyRegistration:
    try:
        loaded: object = point.load()
    except (ImportError, AttributeError) as e:
        raise PipelineLoadError(data={"entry_point": point.name}) from e
    if not isinstance(loaded, PipelineRegistration):
        raise PipelineLoadError(data={"entry_point": point.name})
    if loaded.name != point.name:
        raise PipelineLoadError(data={"entry_point": point.name, "pipeline": loaded.name})
    return loaded

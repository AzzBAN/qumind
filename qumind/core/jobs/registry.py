"""Pipeline discovery through Python entry points, group ``qumind.pipelines`` (plan B11).

Each entry point resolves to a ``PipelineRegistration`` whose ``name`` equals the entry point
name. ``core`` never imports a pipeline statically.
"""

from collections.abc import Iterable
from importlib.metadata import EntryPoint, entry_points
from typing import Any, Final, Self

from qumind.core.jobs.errors import DuplicatePipeline, PipelineLoadError, UnknownPipeline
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

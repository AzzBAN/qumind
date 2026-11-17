"""``PipelineRegistry``: entry-point discovery and duplicate rejection (plan B11)."""

from importlib.metadata import EntryPoint

import pytest

from qumind.core.jobs.errors import DuplicatePipeline, PipelineLoadError, UnknownPipeline
from qumind.core.jobs.registry import ENTRY_POINT_GROUP, PipelineRegistry
from tests.fakes.echo_pipeline import ECHO_PIPELINE

ECHO_VALUE = "tests.fakes.echo_pipeline:ECHO_PIPELINE"


def _entry_point(name: str, value: str = ECHO_VALUE) -> EntryPoint:
    return EntryPoint(name=name, value=value, group=ENTRY_POINT_GROUP)


def test_registry_loads_entry_points() -> None:
    registry = PipelineRegistry.from_entry_points([_entry_point("echo")])

    assert registry.get("echo") is ECHO_PIPELINE
    assert registry.names() == ("echo",)


def test_duplicate_pipeline_name_rejected() -> None:
    registry = PipelineRegistry()
    registry.register(ECHO_PIPELINE)

    with pytest.raises(DuplicatePipeline):
        registry.register(ECHO_PIPELINE)


def test_duplicate_entry_point_names_rejected() -> None:
    with pytest.raises(DuplicatePipeline):
        PipelineRegistry.from_entry_points([_entry_point("echo"), _entry_point("echo")])


def test_unknown_pipeline_raises() -> None:
    with pytest.raises(UnknownPipeline):
        PipelineRegistry().get("missing")


def test_entry_point_name_must_match_registration_name() -> None:
    with pytest.raises(PipelineLoadError):
        PipelineRegistry.from_entry_points([_entry_point("other")])


def test_entry_point_that_is_not_a_registration_is_rejected() -> None:
    with pytest.raises(PipelineLoadError):
        PipelineRegistry.from_entry_points(
            [_entry_point("echo", "tests.fakes.echo_pipeline:EchoInput")]
        )


def test_unloadable_entry_point_is_rejected() -> None:
    with pytest.raises(PipelineLoadError):
        PipelineRegistry.from_entry_points([_entry_point("echo", "no.such.module:thing")])

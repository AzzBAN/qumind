"""``PipelineRegistry``: entry-point discovery and duplicate rejection (plan B11)."""

from importlib.metadata import EntryPoint

import pytest

from qumind.core.config import ModelRole
from qumind.core.jobs.errors import (
    DuplicatePipeline,
    PipelineLoadError,
    PipelineRoleNotConfigured,
    UnknownPipeline,
)
from qumind.core.jobs.pipeline import PipelineRegistration
from qumind.core.jobs.registry import ENTRY_POINT_GROUP, PipelineRegistry
from tests.fakes.echo_pipeline import ECHO_PIPELINE, EchoInput, EchoOutput, run_echo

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


def test_registry_lists_both_builtin_pipelines() -> None:
    registry = PipelineRegistry.from_entry_points()

    assert {"grounded_generation", "grounding_check"} <= set(registry.names())
    assert PipelineRegistry.from_distribution("qumind-ai").names() == (
        "grounded_generation",
        "grounding_check",
    )


def test_check_required_roles_passes_when_every_required_role_is_configured() -> None:
    registry = PipelineRegistry()
    registry.register(
        PipelineRegistration(
            name="needs_gen",
            input_schema=EchoInput,
            output_schema=EchoOutput,
            run=run_echo,
            required_roles=frozenset({ModelRole.GENERATOR, ModelRole.VERIFIER}),
        )
    )

    registry.check_required_roles({ModelRole.GENERATOR, ModelRole.VERIFIER, ModelRole.EMBEDDER})


def test_check_required_roles_raises_naming_pipeline_and_missing_role() -> None:
    registry = PipelineRegistry()
    registry.register(
        PipelineRegistration(
            name="needs_verifier",
            input_schema=EchoInput,
            output_schema=EchoOutput,
            run=run_echo,
            required_roles=frozenset({ModelRole.VERIFIER}),
        )
    )

    with pytest.raises(PipelineRoleNotConfigured) as raised:
        registry.check_required_roles({ModelRole.GENERATOR, ModelRole.EMBEDDER})

    err = raised.value
    assert err.pipeline == "needs_verifier"
    assert err.role is ModelRole.VERIFIER
    assert err.data == {"pipeline": "needs_verifier", "role": "verifier"}
    assert "needs_verifier" in err.message
    assert "verifier" in err.message

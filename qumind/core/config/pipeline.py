"""Base class for pipeline-owned settings (spec D23).

A pipeline subclasses ``PipelineSettings`` and sets its own ``env_prefix`` (for example
``QUMIND_EXAMPLE_PIPELINE_``). The prefix must live inside the ``QUMIND_`` namespace, so core
``Settings`` (which ignores unknown env vars) never collides with it."""

from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_NAMESPACE = "QUMIND_"


class PipelineSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:  # noqa: ANN401  # pydantic hook signature
        super().__pydantic_init_subclass__(**kwargs)
        prefix = str(cls.model_config.get("env_prefix") or "")
        name = cls.__name__
        if prefix == ENV_NAMESPACE:
            raise TypeError(f"{name}: env_prefix must not be the bare {ENV_NAMESPACE!r} prefix")
        if not prefix.startswith(ENV_NAMESPACE):
            raise TypeError(f"{name}: env_prefix must start with {ENV_NAMESPACE!r}, got {prefix!r}")
        if not prefix.endswith("_"):
            raise TypeError(f"{name}: env_prefix must end with '_', got {prefix!r}")

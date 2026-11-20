"""Prompt bundle manifests (plan B26): a bundle id mapped to exact prompt file versions."""

from pathlib import Path

import pytest

from qumind.core.llm.errors import PromptFileInvalid, PromptNotFound
from qumind.core.llm.prompt_manifest import MANIFEST_FILE, PromptManifest
from qumind.core.llm.prompts import PromptLibrary

PROMPT = "---\nversion: {version}\n---\n{{% block user %}}Hello.{{% endblock %}}\n"


def write_prompts(directory: Path, manifest: str, *prompts: tuple[str, int]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST_FILE).write_text(manifest, encoding="utf-8")
    for name, version in prompts:
        (directory / f"{name}.v{version}.md.j2").write_text(
            PROMPT.format(version=version), encoding="utf-8"
        )
    return directory


def test_manifest_maps_bundle_to_prompt_versions(tmp_path: Path) -> None:
    text = "# comment\nbundle: sample\nversion: 2\nprompts:\n  first: 1\n  second: 3\n"

    manifest = PromptManifest.parse(text, file=MANIFEST_FILE)

    assert manifest.ref == "sample.v2"
    assert dict(manifest.prompts) == {"first": 1, "second": 3}


def test_manifest_resolves_each_listed_prompt_from_its_library(tmp_path: Path) -> None:
    directory = write_prompts(
        tmp_path / "prompts",
        "bundle: sample\nversion: 1\nprompts:\n  greet: 2\n",
        ("greet", 1),
        ("greet", 2),
    )
    library = PromptLibrary(directory)  # type: ignore[arg-type]  # Path is a Traversable

    resolved = PromptManifest.load(directory).resolve(library)  # type: ignore[arg-type]

    assert resolved["greet"].ref == "greet.v2"


def test_manifest_naming_a_missing_prompt_fails_to_resolve(tmp_path: Path) -> None:
    directory = write_prompts(
        tmp_path / "prompts", "bundle: sample\nversion: 1\nprompts:\n  gone: 1\n", ("greet", 1)
    )
    library = PromptLibrary(directory)  # type: ignore[arg-type]  # Path is a Traversable

    with pytest.raises(PromptNotFound):
        PromptManifest.load(directory).resolve(library)  # type: ignore[arg-type]


def test_missing_manifest_file_is_reported(tmp_path: Path) -> None:
    tmp_path.joinpath("prompts").mkdir()

    with pytest.raises(PromptFileInvalid) as raised:
        PromptManifest.load(tmp_path / "prompts")  # type: ignore[arg-type]

    assert raised.value.reason == "manifest_not_found"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("version: 1\nprompts:\n  a: 1\n", "missing_bundle"),
        ("bundle: s\nprompts:\n  a: 1\n", "missing_version"),
        ("bundle: s\nversion: 1\n", "missing_prompts"),
        ("bundle: s\nversion: 1\nprompts:\n", "missing_prompts"),
        ("bundle: s\nversion: 0\nprompts:\n  a: 1\n", "invalid_version"),
        ("bundle: s\nversion: 1\nprompts:\n  a: one\n", "invalid_version"),
        ("bundle: S!\nversion: 1\nprompts:\n  a: 1\n", "invalid_name"),
        ("bundle: s\nversion: 1\nprompts:\n  A-b: 1\n", "invalid_name"),
        ("bundle: s\nversion: 1\nprompts:\n  a: 1\n  a: 2\n", "duplicate_key"),
        ("bundle: s\nbundle: t\nversion: 1\nprompts:\n  a: 1\n", "duplicate_key"),
        ("bundle: s\nversion: 1\nextra: x\nprompts:\n  a: 1\n", "unknown_key"),
        ("bundle: s\nversion: 1\n  a: 1\nprompts:\n", "invalid_line"),
        ("bundle s\nversion: 1\nprompts:\n  a: 1\n", "invalid_line"),
    ],
)
def test_malformed_manifest_is_rejected_with_a_reason(text: str, reason: str) -> None:
    with pytest.raises(PromptFileInvalid) as raised:
        PromptManifest.parse(text, file=MANIFEST_FILE)

    assert raised.value.reason == reason


def test_manifest_lists_the_bundles_it_includes() -> None:
    text = "bundle: outer\nversion: 1\nprompts:\n  gen: 1\nbundles:\n  inner_check: 2\n"

    manifest = PromptManifest.parse(text, file=MANIFEST_FILE)

    assert dict(manifest.bundles) == {"inner_check": 2}
    assert manifest.included_refs == ("inner_check.v2",)


def test_manifest_without_bundles_includes_none() -> None:
    manifest = PromptManifest.parse("bundle: s\nversion: 1\nprompts:\n  a: 1\n", file=MANIFEST_FILE)

    assert manifest.included_refs == ()


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("bundle: s\nversion: 1\nprompts:\n  a: 1\nbundles:\n", "missing_bundles"),
        ("bundle: s\nversion: 1\nprompts:\n  a: 1\nbundles:\n  B!: 1\n", "invalid_name"),
        ("bundle: s\nversion: 1\nprompts:\n  a: 1\nbundles:\n  b: 0\n", "invalid_version"),
        ("bundle: s\nversion: 1\nprompts:\n  a: 1\nbundles:\n  b: 1\n  b: 2\n", "duplicate_key"),
        ("bundle: s\nversion: 1\nprompts:\n  a: 1\nbundles: b\n", "invalid_line"),
        ("bundle: s\nversion: 1\nprompts:\n  a: 1\nbundles:\n  s: 1\n", "includes_itself"),
    ],
)
def test_malformed_bundles_section_is_rejected(text: str, reason: str) -> None:
    with pytest.raises(PromptFileInvalid) as raised:
        PromptManifest.parse(text, file=MANIFEST_FILE)

    assert raised.value.reason == reason

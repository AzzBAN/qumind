"""Loading versioned prompt files: names, front-matter versions, and layout checks."""

from pathlib import Path

import pytest

from qumind.core.errors import QumindError
from qumind.core.llm.errors import (
    PromptFileInvalid,
    PromptNotFound,
)
from qumind.core.llm.prompts import (
    PromptLibrary,
)
from tests.unit.core.llm.prompt_files import (
    USER_ONLY,
    WITH_SYSTEM,
    library_with,
    write,
)

# --- loading and versions ----------------------------------------------------------------


def test_prompt_version_parsed_from_front_matter(tmp_path: Path) -> None:
    library = library_with(tmp_path, {"summarize.v2.md.j2": WITH_SYSTEM})

    prompt = library.get("summarize", version=2)

    assert (prompt.name, prompt.version, prompt.ref) == ("summarize", 2, "summarize.v2")


def test_rendered_prompt_carries_name_and_version(tmp_path: Path) -> None:
    library = library_with(tmp_path, {"summarize.v2.md.j2": WITH_SYSTEM})

    rendered = library.get("summarize", version=2).render({"language": "id"})

    assert (rendered.name, rendered.version) == ("summarize", 2)


def test_library_lists_versions_and_selects_the_explicit_one(tmp_path: Path) -> None:
    library = library_with(
        tmp_path,
        {
            "summarize.v1.md.j2": USER_ONLY,
            "summarize.v2.md.j2": WITH_SYSTEM,
            "notes.md": "not a prompt",
        },
    )

    assert library.versions("summarize") == (1, 2)
    assert library.get("summarize", version=1).version == 1


def test_filename_and_front_matter_version_mismatch_raises(tmp_path: Path) -> None:
    write(tmp_path, "summarize.v3.md.j2", USER_ONLY)

    with pytest.raises(PromptFileInvalid) as caught:
        PromptLibrary(tmp_path)

    assert caught.value.data == {"file": "summarize.v3.md.j2", "reason": "version_mismatch"}


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        pytest.param("{% block user %}x{% endblock %}\n", "missing_front_matter", id="none"),
        pytest.param(
            "---\nversion: 1\n{% block user %}x{% endblock %}\n",
            "missing_front_matter",
            id="unclosed",
        ),
        pytest.param(
            "---\nnote: x\n---\n{% block user %}x{% endblock %}\n",
            "missing_version",
            id="no-version",
        ),
        pytest.param(
            "---\nversion: one\n---\n{% block user %}x{% endblock %}\n",
            "invalid_version",
            id="non-integer",
        ),
        pytest.param(
            "---\nversion 1\n---\n{% block user %}x{% endblock %}\n",
            "invalid_front_matter",
            id="bad-line",
        ),
        pytest.param(
            "---\nversion: 1\nversion: 1\n---\n{% block user %}x{% endblock %}\n",
            "invalid_front_matter",
            id="duplicate-key",
        ),
        pytest.param(
            "---\nversion: 1\n---\n{% block user %}{{ x {% endblock %}\n",
            "template_syntax",
            id="syntax",
        ),
        pytest.param(
            "---\nversion: 1\n---\nstray\n{% block user %}x{% endblock %}\n",
            "content_outside_blocks",
            id="stray-text",
        ),
        pytest.param(
            "---\nversion: 1\n---\n{% block system %}x{% endblock %}\n",
            "missing_user_block",
            id="no-user-block",
        ),
        pytest.param(
            "---\nversion: 1\n---\n{% block other %}x{% endblock %}\n",
            "content_outside_blocks",
            id="unknown-block",
        ),
        pytest.param(
            "---\nversion: 1\n---\n{% block user %}{% include 'x' %}{% endblock %}\n",
            "includes_not_supported",
            id="include",
        ),
    ],
)
def test_invalid_prompt_file_raises(tmp_path: Path, text: str, reason: str) -> None:
    write(tmp_path, "summarize.v1.md.j2", text)

    with pytest.raises(PromptFileInvalid) as caught:
        PromptLibrary(tmp_path)

    assert caught.value.data["reason"] == reason


@pytest.mark.parametrize(
    "filename", ["summarize.v1.j2", "Summarize.v1.md.j2", "summarize.v01.md.j2", "summarize.md.j2"]
)
def test_misnamed_template_file_raises(tmp_path: Path, filename: str) -> None:
    write(tmp_path, filename, USER_ONLY)

    with pytest.raises(PromptFileInvalid) as caught:
        PromptLibrary(tmp_path)

    assert caught.value.data["reason"] == "invalid_file_name"


@pytest.mark.parametrize(("name", "version"), [("missing", 1), ("summarize", 9)])
def test_unknown_prompt_raises(tmp_path: Path, name: str, version: int) -> None:
    library = library_with(tmp_path, {"summarize.v1.md.j2": USER_ONLY})

    with pytest.raises(PromptNotFound) as caught:
        library.get(name, version=version)

    assert caught.value.data == {"name": name, "version": version}


def test_versions_of_unknown_prompt_raises(tmp_path: Path) -> None:
    library = library_with(tmp_path, {"summarize.v1.md.j2": USER_ONLY})

    with pytest.raises(PromptNotFound):
        library.versions("missing")


def test_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(PromptFileInvalid) as caught:
        PromptLibrary(tmp_path / "absent")

    assert caught.value.data["reason"] == "directory_not_found"


def test_from_package_loads_the_prompts_subdirectory() -> None:
    library = PromptLibrary.from_package("tests.unit.core.llm")

    assert library.versions("sample") == (1,)


def test_prompt_errors_are_domain_errors_with_client_safe_messages(tmp_path: Path) -> None:
    library = library_with(tmp_path, {"summarize.v1.md.j2": USER_ONLY})

    with pytest.raises(QumindError) as caught:
        library.get("summarize", version=7)

    assert caught.value.code == "prompt_not_found"
    assert "summarize" not in caught.value.message


def test_unknown_filter_fails_at_load(tmp_path: Path) -> None:
    write(
        tmp_path, "f.v1.md.j2", "---\nversion: 1\n---\n{% block user %}{{ x | nope }}{% endblock %}"
    )

    with pytest.raises(PromptFileInvalid) as caught:
        PromptLibrary(tmp_path)

    assert caught.value.data["reason"] == "template_syntax"

"""Shared prompt-file fixtures for the prompt loader and render tests."""

from pathlib import Path

from qumind.core.llm.prompts import PromptLibrary, SourceText

USER_ONLY = """---
version: 1
---
{% block user %}
Summarize in {{ language }}.

{{ sources }}
{% endblock %}
"""

WITH_SYSTEM = """---
version: 2

description: a short note
---
{# comments are allowed anywhere #}
{% block system %}
You write concise summaries.
{% endblock %}
{% block user %}
Summarize in {{ language }}.
{% endblock %}
"""


def write(directory: Path, filename: str, text: str) -> Path:
    path = directory / filename
    path.write_text(text, encoding="utf-8")
    return path


def library_with(tmp_path: Path, files: dict[str, str]) -> PromptLibrary:
    for filename, text in files.items():
        write(tmp_path, filename, text)
    return PromptLibrary(tmp_path)


def one_source(text: str = "Plain text.") -> list[SourceText]:
    return [SourceText(id="S1", text=text)]

from pathlib import Path

import pytest
from typer.testing import CliRunner

from qumind.cli.harness import load_sample_documents
from qumind.cli.main import app

SAMPLES = Path(__file__).parents[3] / "samples"


def _write(root: Path, name: str, text: str) -> None:
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def test_sub_directories_become_the_document_path(tmp_path: Path) -> None:
    _write(tmp_path, "en/handbook/intro.md", "# Intro\n\nHello.")

    (doc,) = load_sample_documents(tmp_path)

    assert doc.key == "en--handbook--intro.md"
    assert doc.upsert.path is not None
    assert [segment.key for segment in doc.upsert.path] == ["en", "handbook"]
    assert doc.upsert.content_type == "text/markdown"


def test_txt_is_plain_text_and_other_or_empty_files_are_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "plain")
    _write(tmp_path, "b.png", "not text")
    _write(tmp_path, "c.md", "   \n")

    docs = load_sample_documents(tmp_path)

    assert [(d.key, d.upsert.content_type) for d in docs] == [("a.txt", "text/plain")]


def test_shipped_samples_cover_english_and_indonesian() -> None:
    docs = load_sample_documents(SAMPLES)

    groups = {d.upsert.path[0].key for d in docs if d.upsert.path}
    assert groups == {"en", "id"}
    assert len(docs) >= 4


def test_unregistered_pipeline_reports_not_available() -> None:
    result = CliRunner().invoke(
        app,
        [
            "assess",
            "--client-app",
            "00000000-0000-0000-0000-000000000001",
            "--pipeline",
            "unregistered",
        ],
    )

    assert result.exit_code == 1
    assert "pipeline not available: unregistered" in result.stderr


def test_ingest_rejects_a_missing_directory(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["ingest", str(tmp_path / "nope")])

    assert result.exit_code == 1
    assert "not a directory" in result.stderr


@pytest.mark.parametrize("args", [["--strategy", "targeted"], ["--strategy", "nope"]])
def test_retrieve_rejects_bad_strategy_arguments(args: list[str]) -> None:
    client = "00000000-0000-0000-0000-000000000001"

    result = CliRunner().invoke(app, ["retrieve", "--client-app", client, *args])

    assert result.exit_code == 1
    assert "strategy" in result.stderr or "--topic" in result.stderr

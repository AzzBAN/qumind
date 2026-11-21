import json
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from qumind.api.v1.retrievals import RetrievalResponse
from qumind.api.v1.similarity import SimilarityPairsResponse
from qumind.cli import harness
from qumind.cli.harness import load_sample_documents
from qumind.cli.main import app
from qumind.core.jobs.retrievals import ResultChunk, RetrievalQuery, RetrievalResult
from qumind.core.similarity.schemas import SimilarityPair, SimilarityRequest, SimilarityResult

SAMPLES = Path(__file__).parents[3] / "samples"
CLIENT_APP = "00000000-0000-0000-0000-000000000001"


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


def test_cli_run_unknown_pipeline_reports_not_available(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--client-app",
            CLIENT_APP,
            "--pipeline",
            "unregistered",
            "--input",
            str(tmp_path / "does-not-even-need-to-exist.json"),
        ],
    )

    assert result.exit_code == 1
    assert "pipeline not available: unregistered" in result.stderr


@pytest.mark.parametrize(
    ("content", "expected_error"),
    [
        (None, "not found"),
        ("{bad json", "valid JSON"),
        ("[1, 2, 3]", "JSON object"),
    ],
)
def test_cli_run_rejects_bad_input_file(
    tmp_path: Path, content: str | None, expected_error: str
) -> None:
    input_file = tmp_path / "input.json"
    if content is not None:
        input_file.write_text(content, encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--client-app",
            CLIENT_APP,
            "--pipeline",
            "grounding_check",
            "--input",
            str(input_file),
        ],
    )

    assert result.exit_code == 1
    assert expected_error in result.stderr


def test_cli_run_rejects_directory_as_input_file(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--client-app",
            CLIENT_APP,
            "--pipeline",
            "grounding_check",
            "--input",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 1
    assert "not found" in result.stderr or "not a file" in result.stderr


def test_assess_command_is_removed() -> None:
    result = CliRunner().invoke(app, ["assess", "--help"])

    assert result.exit_code != 0


def test_ingest_rejects_a_missing_directory(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["ingest", str(tmp_path / "nope")])

    assert result.exit_code == 1
    assert "not a directory" in result.stderr


@pytest.mark.parametrize("args", [["--strategy", "targeted"], ["--strategy", "nope"]])
def test_retrieve_rejects_bad_strategy_arguments(args: list[str]) -> None:
    result = CliRunner().invoke(app, ["retrieve", "--client-app", CLIENT_APP, *args])

    assert result.exit_code == 1
    assert "strategy" in result.stderr or "--topic" in result.stderr


@pytest.mark.parametrize("include_text", [False, True])
def test_cli_retrieve_prints_route_shape_json(
    monkeypatch: pytest.MonkeyPatch, include_text: bool
) -> None:
    chunk_id = uuid.uuid4()
    topic_id = uuid.uuid4()
    dropped_id = uuid.uuid4()
    captured: list[tuple[uuid.UUID, str, RetrievalQuery]] = []

    fake_result = RetrievalResult(
        strategy_used="coverage",
        embedding_model="fake-embedder",
        chunks=(
            ResultChunk(
                chunk_id=chunk_id,
                collection_key="samples",
                document_key="en--intro.md",
                ordinal=0,
                heading_trail=("Intro",),
                path_keys=("en",),
                token_count=12,
                topic_ids=(topic_id,),
                text="Chunk body text.",
            ),
        ),
        dropped_topic_ids=(dropped_id,),
        uncovered_group_keys=("id",),
        total_tokens=12,
        budget_tokens=100,
    )

    class _FakeRetrievals:
        async def retrieve(
            self, client_app_id: uuid.UUID, namespace_key: str, query: RetrievalQuery
        ) -> RetrievalResult:
            captured.append((client_app_id, namespace_key, query))
            return fake_result

    class _FakeRuntime:
        retrievals = _FakeRetrievals()

    class _FakeSession:
        runtime = _FakeRuntime()

    def _fake_run(action: Callable[[Any], Awaitable[Any]], *, registry: Any = None) -> Any:
        import asyncio

        return asyncio.run(action(_FakeSession()))

    monkeypatch.setattr(harness, "_run", _fake_run)

    args = [
        "retrieve",
        "--client-app",
        CLIENT_APP,
        "--namespace",
        "ns-1",
        "--collection",
        "samples",
        "--collection",
        "extra",
        "--strategy",
        "coverage",
        "--path-prefix",
        "en",
        "--recent-topic",
        str(topic_id),
        "--budget-tokens",
        "100",
        "--max-groups",
        "2",
    ]
    if include_text:
        args.append("--include-text")

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    parsed = json.loads(result.stdout)
    validated = RetrievalResponse.model_validate(parsed)
    assert validated.strategy_used == "coverage"
    assert validated.embedding_model == "fake-embedder"
    assert len(parsed["chunks"]) == 1
    if include_text:
        assert parsed["chunks"][0]["text"] == "Chunk body text."
    else:
        assert "text" not in parsed["chunks"][0]
    assert parsed["metadata"] == {
        "dropped_topic_ids": [str(dropped_id)],
        "uncovered_group_keys": ["id"],
        "total_tokens": 12,
        "budget_tokens": 100,
    }
    assert len(captured) == 1
    app_id, ns_key, query = captured[0]
    assert app_id == uuid.UUID(CLIENT_APP)
    assert ns_key == "ns-1"
    assert query == RetrievalQuery(
        collection_keys=("samples", "extra"),
        strategy="coverage",
        token_budget=100,
        path_prefix=("en",),
        topic_ids=(),
        recent_topic_ids=(topic_id,),
        max_groups=2,
    )


def test_cli_similarity_prints_pairs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[tuple[uuid.UUID, str, SimilarityRequest]] = []
    fake_result = SimilarityResult(
        embedding_model="fake-embedder",
        pairs=(
            SimilarityPair(a=0, b=1, score=0.95),
            SimilarityPair(a=0, b=2, score=0.72),
        ),
    )

    class _FakeSimilarity:
        async def score_pairs(
            self,
            client_app_id: uuid.UUID,
            namespace_key: str,
            request: SimilarityRequest,
            *,
            request_id: uuid.UUID | None = None,
        ) -> SimilarityResult:
            captured.append((client_app_id, namespace_key, request))
            return fake_result

    class _FakeRuntime:
        similarity = _FakeSimilarity()

    class _FakeSession:
        runtime = _FakeRuntime()

    def _fake_run(action: Callable[[Any], Awaitable[Any]], *, registry: Any = None) -> Any:
        import asyncio

        return asyncio.run(action(_FakeSession()))

    monkeypatch.setattr(harness, "_run", _fake_run)

    # 1. Flag-based invocation
    flag_result = CliRunner().invoke(
        app,
        [
            "similarity",
            "--client-app",
            CLIENT_APP,
            "--namespace",
            "ns-a",
            "--min-score",
            "0.7",
            "--text",
            "alpha",
            "--text",
            "beta",
            "--against",
            "gamma",
            "--max-pairs",
            "5",
        ],
    )
    assert flag_result.exit_code == 0, flag_result.output
    parsed_flag = json.loads(flag_result.stdout)
    validated_flag = SimilarityPairsResponse.model_validate(parsed_flag)
    assert validated_flag.embedding_model == "fake-embedder"
    assert parsed_flag == {
        "embedding_model": "fake-embedder",
        "pairs": [{"a": 0, "b": 1, "score": 0.95}, {"a": 0, "b": 2, "score": 0.72}],
    }
    assert captured[0] == (
        uuid.UUID(CLIENT_APP),
        "ns-a",
        SimilarityRequest(
            texts=("alpha", "beta"),
            against=("gamma",),
            min_score=0.7,
            max_pairs=5,
        ),
    )

    # 2. --input FILE invocation
    input_file = tmp_path / "sim.json"
    input_file.write_text(
        json.dumps({"texts": ["one", "two"], "min_score": 0.5}),
        encoding="utf-8",
    )
    file_result = CliRunner().invoke(
        app,
        ["similarity", "--client-app", CLIENT_APP, "--input", str(input_file)],
    )
    assert file_result.exit_code == 0, file_result.output
    assert json.loads(file_result.stdout) == parsed_flag
    assert captured[1] == (
        uuid.UUID(CLIENT_APP),
        "local-dev",
        SimilarityRequest(texts=("one", "two"), against=None, min_score=0.5),
    )


def test_cli_similarity_rejects_invalid_inputs_without_echoing_text(tmp_path: Path) -> None:
    valid_file = tmp_path / "sim.json"
    valid_file.write_text(json.dumps({"texts": ["a"], "min_score": 0.5}), encoding="utf-8")
    private_text = "CONFIDENTIAL_DO_NOT_ECHO"
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(
        json.dumps({"texts": [private_text], "min_score": 2.5}),
        encoding="utf-8",
    )

    # Neither --input nor --text
    r1 = CliRunner().invoke(app, ["similarity", "--client-app", CLIENT_APP])
    assert r1.exit_code == 1

    # Both --input and --text
    r2 = CliRunner().invoke(
        app,
        [
            "similarity",
            "--client-app",
            CLIENT_APP,
            "--input",
            str(valid_file),
            "--text",
            "hi",
            "--min-score",
            "0.5",
        ],
    )
    assert r2.exit_code == 1
    assert "not both" in r2.stderr

    # --text without --min-score
    r3 = CliRunner().invoke(app, ["similarity", "--client-app", CLIENT_APP, "--text", "hi"])
    assert r3.exit_code == 1
    assert "--min-score" in r3.stderr

    # Invalid score in file: must not echo submitted text
    r4 = CliRunner().invoke(
        app, ["similarity", "--client-app", CLIENT_APP, "--input", str(bad_file)]
    )
    assert r4.exit_code == 1
    assert private_text not in r4.stderr
    assert private_text not in r4.stdout

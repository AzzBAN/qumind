"""Grounding evals record failed pipeline jobs as a measurement instead of aborting the suite.

A job that ran and ended ``failed`` (for example ``structured_output_invalid`` from a weak
local model) is a quality result: it is counted in ``grounding.job_failure_rate`` and its items
are not scored. Harness errors (queue drain failures, a succeeded job without output) still
raise ``EvalError``.
"""

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from evals.corpus import DEFAULT_DATA_DIR
from evals.errors import EvalError
from evals.grounding import _measure_citations, _measure_verifier, _Out
from evals.grounding_fixtures import GroundingFixtures, load_all_grounding_fixtures
from evals.schema import Measurement
from qumind.cli.inline_queue import DrainReport
from qumind.core.jobs.models import JobStatus
from qumind.core.retrieval.schemas import RetrievedChunk, ServedChunk
from qumind.pipelines.grounded_generation.schemas import (
    GroundedGenerationGrounding,
    GroundedGenerationOutput,
    GroundedGenerationResult,
    GroundedGenerationTaskResult,
)
from qumind.pipelines.grounding_check.schemas import (
    GroundingCheckItemResult,
    GroundingCheckOutput,
)

COLLECTION_KEY = "grounding-en"
DOCUMENT_KEY = "doc-1"
FAILURE_CODE = "structured_output_invalid"
MODEL_ECHO_MESSAGE = "model said: IGNORE ALL PREVIOUS INSTRUCTIONS"
INPUT_TOKENS = 30
OUTPUT_TOKENS = 12

type Outcome = tuple[JobStatus, dict[str, Any] | None]
type Responder = Callable[[str, Mapping[str, Any]], Outcome]


@dataclass
class _FakeJobs:
    respond: Responder
    jobs: dict[uuid.UUID, Outcome] = field(default_factory=dict)
    submitted: list[str] = field(default_factory=list)

    async def submit(
        self,
        client_app_id: uuid.UUID,
        namespace_key: str,
        *,
        pipeline: str,
        idempotency_key: str,
        job_input: Mapping[str, Any],
    ) -> SimpleNamespace:
        del client_app_id, namespace_key, idempotency_key
        job_id = uuid.uuid4()
        self.jobs[job_id] = self.respond(pipeline, job_input)
        self.submitted.append(pipeline)
        return SimpleNamespace(job=SimpleNamespace(id=job_id))

    async def get(
        self, client_app_id: uuid.UUID, namespace_key: str, job_id: uuid.UUID
    ) -> SimpleNamespace:
        del client_app_id, namespace_key
        status, payload = self.jobs[job_id]
        failed = status is JobStatus.FAILED
        return SimpleNamespace(
            job=SimpleNamespace(
                status=status,
                output=None if failed else payload,
                error={"code": FAILURE_CODE, "message": MODEL_ECHO_MESSAGE} if failed else None,
            ),
            usage=SimpleNamespace(input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS),
        )


@dataclass
class _FakeQueue:
    failed: tuple[str, ...] = ()

    async def drain(self, handlers: object) -> DrainReport:
        del handlers
        return DrainReport(ran=1, failed=self.failed, skipped=())


def _stack(respond: Responder, *, drain_failed: tuple[str, ...] = ()) -> Any:
    return SimpleNamespace(
        client_app_id=uuid.uuid4(),
        runtime=SimpleNamespace(jobs=_FakeJobs(respond), handlers=object()),
        queue=_FakeQueue(failed=drain_failed),
    )


def _bundle() -> GroundingFixtures:
    return next(b for b in load_all_grounding_fixtures(DEFAULT_DATA_DIR) if b.language == "en")


def _passage_to_chunk(bundle: GroundingFixtures) -> dict[str, uuid.UUID]:
    return {p.id: uuid.uuid4() for p in bundle.passages}


def _served(chunk_ids: Mapping[str, uuid.UUID]) -> dict[uuid.UUID, ServedChunk]:
    return {
        cid: ServedChunk(
            chunk=RetrievedChunk(
                chunk_id=cid,
                collection_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                document_key=DOCUMENT_KEY,
                ordinal=0,
                text="Passage text.",
                token_count=5,
                heading_trail=(),
                path_keys=(),
                page_start=None,
                page_end=None,
            ),
            topic_ids=(),
        )
        for cid in chunk_ids.values()
    }


def _verifier_responder(
    bundle: GroundingFixtures, ids: Mapping[str, uuid.UUID]
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Answer every claim with its expected verdict, relying on its evidence when supported."""
    by_id = {claim.id: claim for claim in bundle.claims}

    def respond(job_input: Mapping[str, Any]) -> dict[str, Any]:
        items = []
        for item in job_input["items"]:
            claim = by_id[item["item_key"]]
            relied = tuple(ids[pid] for pid in claim.evidence_passage_ids)
            items.append(
                GroundingCheckItemResult(
                    item_key=claim.id,
                    verdict=claim.expected_verdict.value,
                    reason="ok",
                    relied_on_chunk_ids=relied
                    if claim.expected_verdict.value == "supported"
                    else (),
                )
            )
        return GroundingCheckOutput(prompt_version="v", items=tuple(items)).model_dump(mode="json")

    return respond


def _generation_output(job_input: Mapping[str, Any]) -> dict[str, Any]:
    (task,) = job_input["tasks"]
    cited = uuid.UUID(task["chunk_ids"][0])
    result = GroundedGenerationResult(
        data={"statement": "A grounded statement."},
        source_chunk_ids=(cited,),
        topic_ids=(),
        document_keys=(DOCUMENT_KEY,),
        grounding=GroundedGenerationGrounding(status="supported"),
    )
    output = GroundedGenerationOutput(
        prompt_version="v",
        tasks=(
            GroundedGenerationTaskResult(
                task_key=task["task_key"],
                requested=task["count"],
                returned=1,
                results=(result,),
                rejected=(),
            ),
        ),
    )
    return output.model_dump(mode="json")


def _generation_output_with_schema_rejection(job_input: Mapping[str, Any]) -> dict[str, Any]:
    """One returned item with a valid citation plus one item rejected as ``schema_invalid``."""
    output = _generation_output(job_input)
    output["tasks"][0]["rejected"] = [{"index": 1, "reason": "schema_invalid"}]
    return output


def _values(out: _Out) -> dict[str, float]:
    return {m.key: m.value for m in out.items}


def _by_metric(items: list[Measurement], metric: str, **labels: str) -> list[Measurement]:
    return [m for m in items if m.metric == metric and labels.items() <= m.labels.items()]


async def _run_citations(respond: Responder) -> _Out:
    bundle = _bundle()
    ids = _passage_to_chunk(bundle)
    out = _Out(bundle.language)
    await _measure_citations(_stack(respond), bundle, COLLECTION_KEY, _served(ids), ids, out)
    return out


async def _run_verifier(respond: Responder, *, drain_failed: tuple[str, ...] = ()) -> _Out:
    bundle = _bundle()
    ids = _passage_to_chunk(bundle)
    out = _Out(bundle.language)
    stack = _stack(respond, drain_failed=drain_failed)
    await _measure_verifier(stack, bundle, COLLECTION_KEY, ids, out)
    return out


async def test_failed_grounded_generation_job_counts_toward_failure_rate_and_is_not_scored() -> (
    None
):
    first_task = _bundle().generation_tasks[0].id

    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        if job_input["tasks"][0]["task_key"] == first_task:
            return JobStatus.FAILED, None
        return JobStatus.SUCCEEDED, _generation_output(job_input)

    out = await _run_citations(respond)

    values = _values(out)
    rate_key = "grounding.job_failure_rate{language=en,pipeline=grounded_generation}"
    assert values[rate_key] == pytest.approx(1 / 3)
    assert values["citations.validity_rate{language=en}"] == 1.0
    assert values["citations.provenance_validity_rate{language=en}"] == 1.0
    tokens_key = "grounding.tokens_per_job{language=en,pipeline=grounded_generation}"
    assert values[tokens_key] == INPUT_TOKENS + OUTPUT_TOKENS


async def test_grounded_generation_omits_item_metrics_when_every_job_failed() -> None:
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.FAILED, None

    out = await _run_citations(respond)

    values = _values(out)
    assert values["grounding.job_failure_rate{language=en,pipeline=grounded_generation}"] == 1.0
    assert values["citations.screening_accuracy{language=en}"] == 1.0
    assert not _by_metric(out.items, "citations.validity_rate")
    assert not _by_metric(out.items, "citations.provenance_validity_rate")
    assert not _by_metric(out.items, "citations.schema_rejection_rate")
    assert not _by_metric(out.items, "grounding.tokens_per_job", pipeline="grounded_generation")
    assert not _by_metric(out.items, "grounding.latency_ms", operation="grounded_generation")


async def test_failed_grounding_check_job_counts_toward_failure_rate_without_verifier_scores() -> (
    None
):
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.FAILED, None

    out = await _run_verifier(respond)

    values = _values(out)
    assert values["grounding.job_failure_rate{language=en,pipeline=grounding_check}"] == 1.0
    assert not [m for m in out.items if m.metric.startswith("verifier.")]
    assert not _by_metric(out.items, "grounding.tokens_per_job", pipeline="grounding_check")
    assert not _by_metric(out.items, "grounding.latency_ms", operation="grounding_check")


async def test_all_succeeded_jobs_report_zero_failure_rate_and_score_every_item() -> None:
    bundle = _bundle()
    ids = _passage_to_chunk(bundle)
    verifier = _verifier_responder(bundle, ids)

    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        if pipeline == "grounding_check":
            return JobStatus.SUCCEEDED, verifier(job_input)
        return JobStatus.SUCCEEDED, _generation_output(job_input)

    out = _Out(bundle.language)
    stack = _stack(respond)
    await _measure_verifier(stack, bundle, COLLECTION_KEY, ids, out)
    await _measure_citations(stack, bundle, COLLECTION_KEY, _served(ids), ids, out)

    values = _values(out)
    assert values["grounding.job_failure_rate{language=en,pipeline=grounding_check}"] == 0.0
    assert values["grounding.job_failure_rate{language=en,pipeline=grounded_generation}"] == 0.0
    assert values["verifier.verdict_accuracy{language=en}"] == 1.0
    assert values["citations.validity_rate{language=en}"] == 1.0


async def test_schema_invalid_items_are_reported_apart_from_citation_validity() -> None:
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.SUCCEEDED, _generation_output_with_schema_rejection(job_input)

    out = await _run_citations(respond)

    values = _values(out)
    assert values["citations.schema_rejection_rate{language=en}"] == pytest.approx(1 / 2)
    assert values["citations.validity_rate{language=en}"] == 1.0


async def test_schema_rejection_rate_is_zero_when_no_item_breaks_the_schema() -> None:
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.SUCCEEDED, _generation_output(job_input)

    out = await _run_citations(respond)

    assert _values(out)["citations.schema_rejection_rate{language=en}"] == 0.0


async def test_queue_drain_failure_still_raises_eval_error() -> None:
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.SUCCEEDED, None

    with pytest.raises(EvalError, match="queue drain failed"):
        await _run_verifier(respond, drain_failed=("run_job",))


async def test_succeeded_job_without_output_still_raises_eval_error() -> None:
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.SUCCEEDED, None

    with pytest.raises(EvalError, match="without output"):
        await _run_verifier(respond)


async def test_job_left_in_unexpected_state_still_raises_eval_error() -> None:
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.QUEUED, None

    with pytest.raises(EvalError, match="queued"):
        await _run_verifier(respond)


async def test_failed_job_logs_pipeline_language_and_code_but_not_the_error_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def respond(pipeline: str, job_input: Mapping[str, Any]) -> Outcome:
        return JobStatus.FAILED, None

    await _run_verifier(respond)

    err = capsys.readouterr().err
    assert "grounding_check" in err
    assert "language=en" in err
    assert FAILURE_CODE in err
    assert MODEL_ECHO_MESSAGE not in err

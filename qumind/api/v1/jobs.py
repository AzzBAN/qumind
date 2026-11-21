"""``/v1/namespaces/{namespace}/jobs``: submit a pipeline job and read its result.

The submission body is a union discriminated on ``pipeline``, built once from the registry
(``build_router``): each registered pipeline contributes one variant that carries its own input
schema, so OpenAPI documents every pipeline's input. The route only parses and maps; the
submission rules (frozen namespace, idempotency, input and ``prevalidate`` checks) live in
``core.jobs``.
"""

import re
import uuid
from datetime import datetime
from typing import Annotated, Any, Literal, Union, cast  # runtime Union of N types

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field, create_model

from qumind.api.deps import JobApiOperations, get_jobs, require_client_app
from qumind.api.v1.keys import ExternalKey
from qumind.api.v1.responses import (
    AUTH_NOTE,
    BAD_REQUEST,
    INTERNAL,
    ISOLATION_NOTE,
    TOO_LARGE,
    UNAUTHORIZED,
    error,
    invalid,
)
from qumind.core.auth.schemas import ClientApp
from qumind.core.jobs.operations import JobDetail
from qumind.core.jobs.registry import PipelineRegistry
from qumind.core.metering.report import JobUsageReport, build_job_usage_report

__all__ = ["build_router"]

MAX_IDEMPOTENCY_KEY_LENGTH = 255
_KEY_EXAMPLE = "req-2026-11-17-001"
_ACCEPTED = 202

type JobStatusName = Literal["queued", "running", "succeeded", "failed"]


class JobRequest(BaseModel):
    """Fields shared by every pipeline's submission body."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pipeline: str = Field(
        description="Name of the pipeline to run", examples=["grounded_generation"]
    )
    idempotency_key: str = Field(
        min_length=1,
        max_length=MAX_IDEMPOTENCY_KEY_LENGTH,
        description=(
            "Your own unique key for this request, unique across all your namespaces. Repeating "
            "the same request with the same key returns the original job instead of a new one"
        ),
        examples=[_KEY_EXAMPLE],
    )


class GenericJobRequest(JobRequest):
    """The body when no pipeline is installed (every submission is then `unknown_pipeline`)."""

    input: dict[str, Any] = Field(description="Pipeline input", examples=[{}])


class JobAcceptedResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: uuid.UUID = Field(
        description="ID of the job; poll `GET .../jobs/{job_id}`",
        examples=["9f0f2f0e-3f5d-4c3b-8a53-1d1f6a2f3e22"],
    )
    status: JobStatusName = Field(
        description="Status of the job when this response was produced; on a repeated "
        "submission this is the original job's current status",
        examples=["queued"],
    )


class JobErrorResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(description="Stable snake_case failure code", examples=["content_not_ready"])
    message: str = Field(
        description="Client-safe sentence", examples=["The selected content has not been indexed"]
    )
    data: dict[str, Any] | None = Field(
        default=None,
        description="Structured, client-safe detail",
        examples=[{"reason": "no_indexed_documents"}],
    )


class JobResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: uuid.UUID = Field(
        description="ID of the job", examples=["9f0f2f0e-3f5d-4c3b-8a53-1d1f6a2f3e22"]
    )
    pipeline: str = Field(
        description="Pipeline that runs the job", examples=["grounded_generation"]
    )
    status: JobStatusName = Field(
        description="`queued`, `running`, `succeeded` or `failed`",
        examples=["succeeded"],
    )
    output: dict[str, Any] | None = Field(
        description="The pipeline's result once `succeeded`; otherwise null", examples=[None]
    )
    error: JobErrorResponse | None = Field(
        description="Why the job failed once `failed`; otherwise null", examples=[None]
    )
    attempts: int = Field(description="Attempts started so far", examples=[1])
    created_at: datetime = Field(
        description="When it was submitted (UTC)", examples=["2026-11-17T09:00:00Z"]
    )
    started_at: datetime | None = Field(
        description="Start of the latest attempt (UTC)", examples=["2026-11-17T09:00:02Z"]
    )
    finished_at: datetime | None = Field(
        description="When it ended (UTC); null while active", examples=["2026-11-17T09:00:40Z"]
    )
    usage: JobUsageReport = Field(
        description="Model usage of every attempt so far, failed ones included",
        examples=[
            {
                "model_calls": 1,
                "input_tokens": 1200,
                "output_tokens": 340,
                "estimated_input_tokens": 0,
                "duration_ms": 5400,
                "cost_micros_by_currency": {"USD": 1234},
                "by_attempt": [],
                "by_role": [],
            }
        ],
    )


_NOT_FOUND_POST = error(
    "`namespace_not_found` (no such namespace for this client app, including other client apps' "
    "namespaces and namespaces being deleted) or `unknown_pipeline` (no pipeline has that name)"
)
_NOT_FOUND_GET = error(
    "`namespace_not_found` (as for submission) or `job_not_found` (no such job in this "
    "namespace; a job of another namespace looks the same)"
)
_CONFLICT_POST = error(
    "`namespace_frozen` (the namespace rejects new jobs), `idempotency_key_conflict` (the key "
    "was used with a different request or in another namespace) or `namespace_purging`"
)
_INVALID_POST = invalid(
    "`invalid_job_input` (the pipeline's `input` breaks its schema or a value limit) or "
    "`validation_error` (the envelope or the path is malformed)",
    job=True,
)
_INVALID_GET = invalid("`validation_error`: a key or the job ID in the path is malformed")


def _input_example(input_schema: type[BaseModel]) -> dict[str, Any]:
    """The pipeline's own first schema example, or an empty object when it declares none."""
    declared = input_schema.model_json_schema().get("examples")
    return dict(declared[0]) if declared else {}


def _variant_name(pipeline: str) -> str:
    return "".join(p.capitalize() for p in re.split(r"[^0-9A-Za-z]+", pipeline) if p) + "JobRequest"


def _request_type(registry: PipelineRegistry) -> Any:  # noqa: ANN401  # a dynamic typing form
    """One variant per registered pipeline, discriminated on ``pipeline``."""
    variants: list[type[BaseModel]] = []
    for name in registry.names():
        input_schema = registry.get(name).input_schema
        fields: dict[str, Any] = {
            "pipeline": (
                cast("Any", Literal.__getitem__(name)),
                Field(description=f"Run the `{name}` pipeline", examples=[name]),
            ),
            "input": (
                input_schema,
                Field(
                    description=f"Input of the `{name}` pipeline",
                    examples=[_input_example(input_schema)],
                ),
            ),
        }
        variants.append(create_model(_variant_name(name), __base__=JobRequest, **fields))
    if not variants:
        return GenericJobRequest
    if len(variants) == 1:
        return variants[0]
    return Annotated[Union[tuple(variants)], Field(discriminator="pipeline")]  # noqa: UP007


def _response_type(registry: PipelineRegistry) -> type[JobResponse]:
    """``JobResponse`` whose ``output`` documents every registered pipeline's output schema."""
    outputs = [registry.get(name).output_schema for name in registry.names()]
    if not outputs:
        return JobResponse
    output_field = JobResponse.model_fields["output"]
    output_type: Any = Union[*outputs, dict[str, Any], None]
    return create_model(
        "JobResponse",
        __base__=JobResponse,
        output=(
            output_type,
            Field(description=output_field.description, examples=output_field.examples),
        ),
    )


def _public_status(value: str) -> JobStatusName:
    """``core.jobs.operations`` never returns a ``cancelled`` job, so no mapping is needed."""
    return cast("JobStatusName", value)


def _error_response(stored: dict[str, Any] | None) -> JobErrorResponse | None:
    """Only the three keys the runner stores; anything else in the row is never exposed."""
    if stored is None:
        return None
    return JobErrorResponse(code=stored["code"], message=stored["message"], data=stored.get("data"))


def _job_response(detail: JobDetail, model: type[JobResponse] = JobResponse) -> JobResponse:
    job = detail.job
    return model(
        job_id=job.id,
        pipeline=job.pipeline,
        status=_public_status(job.status.value),
        output=job.output,
        error=_error_response(job.error),
        attempts=job.attempts,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        usage=build_job_usage_report(detail.usage),
    )


def build_router(registry: PipelineRegistry) -> APIRouter:
    router = APIRouter(prefix="/namespaces/{namespace}/jobs", tags=["jobs"])
    request_type = _request_type(registry)
    response_type = _response_type(registry)
    installed = ", ".join(f"`{n}`" for n in registry.names()) or "none installed"

    async def submit_job(
        namespace: ExternalKey,
        body: BaseModel,
        response: Response,
        client_app: Annotated[ClientApp, Depends(require_client_app)],
        jobs: Annotated[JobApiOperations, Depends(get_jobs)],
    ) -> JobAcceptedResponse:
        fields = body.model_dump(mode="json")
        result = await jobs.submit(
            client_app.id,
            namespace,
            pipeline=fields["pipeline"],
            idempotency_key=fields["idempotency_key"],
            job_input=fields["input"],
        )
        if result.is_duplicate:
            response.status_code = 200
        return JobAcceptedResponse(
            job_id=result.job.id, status=_public_status(result.job.status.value)
        )

    # FastAPI reads the annotation at registration, so the dynamic union is set here.
    submit_job.__annotations__["body"] = request_type
    router.add_api_route(
        "",
        submit_job,
        methods=["POST"],
        status_code=_ACCEPTED,
        response_model=JobAcceptedResponse,
        summary="Submit a job",
        description=(
            "Queues one run of a pipeline and returns its `job_id` at once; the work happens "
            "asynchronously. Poll `GET .../jobs/{job_id}`, or wait for the signed webhook when "
            "the client app has a webhook URL. The body is `{pipeline, idempotency_key, input}`; "
            f"`input` follows the schema of the chosen pipeline. Installed pipelines: "
            f"{installed}.\n\n"
            "**Idempotency.** `idempotency_key` is unique across all of the client app's "
            "namespaces. Repeating the identical request (same namespace, pipeline, and input) "
            "returns the original job with `200` and queues nothing. The same key with a "
            "different request, or in another namespace, is `409 idempotency_key_conflict`.\n\n"
            f"**Auth.** {AUTH_NOTE}\n\n"
            f"**Namespace rules.** {ISOLATION_NOTE} A frozen namespace rejects new jobs.\n\n"
            "**Side effects.** Stores a `queued` job and enqueues it. Readiness of the content "
            "is checked when the job runs, not here (`content_not_ready` then fails the job).\n\n"
            "**Errors.** `404 namespace_not_found` or `unknown_pipeline`, `409 namespace_frozen`, "
            "`idempotency_key_conflict` or `namespace_purging`, `422 invalid_job_input` or "
            "`validation_error`."
        ),
        responses={
            200: {
                "model": JobAcceptedResponse,
                "description": "A repeat of an identical request: the original job",
            },
            400: BAD_REQUEST,
            401: UNAUTHORIZED,
            404: _NOT_FOUND_POST,
            409: _CONFLICT_POST,
            413: TOO_LARGE,
            422: _INVALID_POST,
            500: INTERNAL,
        },
    )

    @router.get(
        "/{job_id}",
        summary="Get a job",
        description=(
            "Returns the job's status, its `output` once `succeeded` or its `error` once "
            "`failed`, and the model usage of every attempt so far (failed attempts included) "
            "with a per-role breakdown.\n\n"
            f"**Auth.** {AUTH_NOTE}\n\n"
            f"**Namespace rules.** {ISOLATION_NOTE} A job of another namespace is "
            "`404 job_not_found`. Frozen namespaces can be read.\n\n"
            "**Side effects.** None.\n\n"
            "**Errors.** `404 namespace_not_found` or `job_not_found`, `422 validation_error`."
        ),
        response_model=response_type,
        responses={
            400: BAD_REQUEST,
            401: UNAUTHORIZED,
            404: _NOT_FOUND_GET,
            413: TOO_LARGE,
            422: _INVALID_GET,
            500: INTERNAL,
        },
    )
    async def get_job(
        namespace: ExternalKey,
        job_id: uuid.UUID,
        client_app: Annotated[ClientApp, Depends(require_client_app)],
        jobs: Annotated[JobApiOperations, Depends(get_jobs)],
    ) -> JobResponse:
        return _job_response(await jobs.get(client_app.id, namespace, job_id), response_type)

    return router

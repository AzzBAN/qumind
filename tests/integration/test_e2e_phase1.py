"""Phase 1 exit criterion 6 (plan P1-50): one chain over real HTTP, Postgres, Redis, and arq.

Ingest markdown, text, and PDF documents through the API; the real arq worker (burst mode)
indexes them against the fake model server; canonical topics are listed; an echo pipeline
job runs retrieval and records usage; the signed webhook reaches a fake receiver and its
signature verifies with the client secret; ``GET job`` reports the usage.
"""

import time

import pytest

from qumind.core.jobs.webhook_schemas import WebhookPayloadV1
from qumind.core.jobs.webhook_signing import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    InvalidWebhookSignature,
    sign_payload,
    verify_signature,
)
from tests.integration.api.conftest import seed_app  # noqa: F401  # fixture used by rig
from tests.integration.e2e_rig import (
    COLLECTION_URL,
    NS_URL,
    STALE_AGE_S,
    WEBHOOK_SECRET,
    WEBHOOK_URL,
    Rig,
    find_collection_id,
    ingest_documents,
    rig,  # noqa: F401  # fixture
)
from tests.integration.topic_stack import EMBEDDER_MODEL

pytestmark = pytest.mark.integration


async def test_phase1_ingest_index_topics_job_webhook_and_usage(rig: Rig) -> None:  # noqa: F811
    # Arrange + Act: ingest three source types, let the worker index them.
    await ingest_documents(rig)
    await rig.run_worker()

    # Assert: indexed, with canonical topics listed.
    status = (await rig.api.get(f"{COLLECTION_URL}/status", headers=rig.app.headers)).json()
    assert (status["indexed_count"], status["failed_count"], status["is_ready"]) == (3, 0, True)
    topics = (await rig.api.get(f"{COLLECTION_URL}/topics", headers=rig.app.headers)).json()
    topic_ids = [item["id"] for item in topics["items"]]
    assert topic_ids
    assert len(set(topic_ids)) == len(topic_ids)

    # Act: submit the pipeline job and let the worker run it and deliver the webhook.
    collection_id = await find_collection_id(rig)
    posted = await rig.api.post(
        f"{NS_URL}/jobs",
        json={
            "pipeline": "echo_metered",
            "idempotency_key": "e2e-1",
            "input": {"collection_ids": [str(collection_id)], "embedding_model": EMBEDDER_MODEL},
        },
        headers=rig.app.headers,
    )
    assert posted.status_code == 202
    job_id = posted.json()["job_id"]
    await rig.run_worker()

    # Assert: the job succeeded, retrieval returned chunks, and usage is reported.
    job = (await rig.api.get(f"{NS_URL}/jobs/{job_id}", headers=rig.app.headers)).json()
    assert job["status"] == "succeeded"
    assert job["output"]["chunk_ids"]
    assert job["usage"]["model_calls"] >= 1
    assert job["usage"]["by_attempt"][0]["job_attempt"] == 1

    # Assert: exactly one signed delivery, verified like a client would.
    (post,) = rig.sender.posts
    assert post.url == WEBHOOK_URL
    verify_signature(
        WEBHOOK_SECRET, post.headers[TIMESTAMP_HEADER], post.headers[SIGNATURE_HEADER], post.body
    )
    payload = WebhookPayloadV1.model_validate_json(post.body)
    assert (str(payload.job_id), payload.status, payload.namespace) == (job_id, "succeeded", "ns")
    assert payload.usage.model_calls == job["usage"]["model_calls"]


async def test_webhook_signature_rejects_tampering_and_stale_timestamps() -> None:
    body = b'{"event":"job.completed"}'
    now = int(time.time())
    good = sign_payload(WEBHOOK_SECRET, now, body)
    stale = sign_payload(WEBHOOK_SECRET, now - STALE_AGE_S, body)

    verify_signature(WEBHOOK_SECRET, str(now), good, body)
    with pytest.raises(InvalidWebhookSignature):
        verify_signature(WEBHOOK_SECRET, str(now), good, body + b" ")
    with pytest.raises(InvalidWebhookSignature):
        verify_signature(WEBHOOK_SECRET, str(now - STALE_AGE_S), stale, body)

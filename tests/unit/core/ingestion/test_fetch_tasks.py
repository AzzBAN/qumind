"""Queue task names, job IDs, and arguments for the fetch task (spec D29, D28)."""

import uuid

from qumind.core.ingestion.tasks import FETCH_FILE_TASK, fetch_job_id, fetch_task_args


def test_fetch_job_id_is_deterministic_per_file() -> None:
    file_id = uuid.uuid4()

    assert fetch_job_id(file_id) == f"fetch:{file_id}"
    assert fetch_job_id(file_id) == fetch_job_id(file_id)


def test_fetch_task_args_carry_namespace_and_file_ids_as_strings() -> None:
    ns, file_id = uuid.uuid4(), uuid.uuid4()

    assert FETCH_FILE_TASK == "fetch_file"
    assert fetch_task_args(ns, file_id) == {"namespace_id": str(ns), "file_id": str(file_id)}

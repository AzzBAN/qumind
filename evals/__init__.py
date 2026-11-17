"""Quality evals (spec §6.11, plan P1-47): suites of metrics over synthetic golden data.

Run ``uv run python -m evals.run --suite smoke``. A suite (``evals.suite.Suite``) declares its
metrics (``evals.schema.MetricSpec``) and returns labelled ``Measurement`` values; the runner
builds a versioned JSON report, compares it with a saved baseline (``evals.compare``), and
checks committed thresholds (``evals.thresholds``). Suites are registered in
``evals.suites.SUITES``: ``smoke`` (CI) and ``full`` (budget sweeps, on demand). Data under
``evals/data/`` is synthetic only; no real client documents. Model-backed parts run on the
fakes in ``tests.fakes`` over loopback (``--models fake``, deterministic) or on configured
self-hosted servers (``--models local``); never on a hosted API.
"""

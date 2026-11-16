"""Quality evals (spec §6.11, plan P1-47): suites of metrics over synthetic golden data.

Run ``uv run python -m evals.run --suite smoke``. A suite (``evals.suite.Suite``) declares its
metrics (``evals.schema.MetricSpec``) and returns labelled ``Measurement`` values; the runner
builds a versioned JSON report and compares it with a saved baseline (``evals.compare``).
Suites are registered in ``evals.suites.SUITES``. Data under ``evals/data/`` is synthetic
only; no real client documents. Evals never call a network service: model-backed suites use
the fakes in ``tests.fakes`` (``--models fake``).
"""

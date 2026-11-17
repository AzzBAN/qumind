"""Single place that imports every ORM model module so ``Base.metadata`` is complete.

Alembic (``migrations/env.py``) and the schema-drift test call :func:`import_all_models`
before reading ``Base.metadata``. A task that adds a ``models.py`` appends its dotted module
path to ``MODEL_MODULES``; nothing else needs to change.
"""

import importlib

MODEL_MODULES: tuple[str, ...] = (
    "qumind.core.auth.models",
    "qumind.core.tenancy.models",
    "qumind.core.metering.models",
    "qumind.core.documents.models",
    "qumind.core.topics.models",
    "qumind.core.jobs.models",
)


def import_all_models() -> None:
    for module in MODEL_MODULES:
        importlib.import_module(module)

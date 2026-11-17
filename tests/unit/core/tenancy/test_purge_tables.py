from qumind.core.db.base import Base
from qumind.core.db.models_registry import import_all_models
from qumind.core.tenancy.purge import PURGE_TABLES


def test_every_orm_table_with_a_namespace_id_column_is_a_purge_table() -> None:
    import_all_models()

    namespaced = {t.name for t in Base.metadata.tables.values() if "namespace_id" in t.columns}

    assert namespaced == set(PURGE_TABLES)

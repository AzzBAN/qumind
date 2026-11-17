import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODULES = {
    "evals/database.py": "tests.integration.conftest",
    "tests/integration/conftest.py": "evals.database",
}


def _private_names_imported_from(path: Path, module: str) -> list[str]:
    tree = ast.parse(path.read_text())
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == module:
            found += [a.name for a in node.names if a.name.startswith("_")]
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and isinstance(node.value, ast.Name)
            and node.value.id == "harness"
        ):
            found.append(node.attr)
    return found


def test_evals_database_and_integration_conftest_share_no_private_names() -> None:
    for rel, other in MODULES.items():
        assert _private_names_imported_from(ROOT / rel, other) == [], rel


def test_evals_database_does_not_import_integration_conftest() -> None:
    source = (ROOT / "evals/database.py").read_text()
    assert "tests.integration" not in source

"""AST-based architecture and vocabulary checks, parametrized over a package root.

Each ``check_*`` function takes the directory of a package (e.g. ``<repo>/qumind``) and
returns a list of violations, so tests can prove every rule against a bad fixture tree.
Missing directories are treated as empty.
"""

import ast
import itertools
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ADAPTERS = frozenset({"api", "worker", "cli"})
CORE_FORBIDDEN_TARGETS = ADAPTERS | {"pipelines"}

# Intra-core layers (plan B24), lowest first. Same-rank peers may import each other;
# cycles are caught separately. Core areas not listed here are only cycle-checked.
CORE_LAYERS: tuple[frozenset[str], ...] = (
    frozenset({"errors", "config", "observability", "usage_types", "net"}),
    frozenset({"db"}),
    frozenset({"metering", "auth", "tenancy"}),
    frozenset({"llm"}),
    frozenset({"documents"}),
    frozenset({"topics"}),
    frozenset({"ingestion"}),
    frozenset({"retrieval"}),
    frozenset({"grounding", "similarity"}),
    frozenset({"jobs"}),
    frozenset({"runtime"}),  # composition root shared by worker and cli; may import any area
)
CORE_RANK = {area: rank for rank, areas in enumerate(CORE_LAYERS) for area in areas}
# llm defines the UsageRecorder Protocol; metering implements it; shared value types live in
# usage_types (layer 0).
FORBIDDEN_CORE_EDGES = frozenset({("llm", "metering")})

# "module" is ordinary Python vocabulary, so it is only flagged in prompt files.
CODE_VOCABULARY = frozenset(
    {
        "tenant",
        "school",
        "student",
        "teacher",
        "syllabus",
        "lesson",
        "exam",
        "quanziz",
        "chapter",
        "question",
        "assessment",
        "quiz",
        "quizzes",
        "learner",
        "difficulty",
    }
)
PROMPT_VOCABULARY = CODE_VOCABULARY | {"module"}

# Adjacent-word pairs that are forbidden together although each word is fine alone ("answer",
# "key", "api_key"). The second word may be plural.
FORBIDDEN_PAIRS = frozenset({("answer", "key")})

_WORD_RE = re.compile(r"[A-Za-z]+")
# Words only pair up inside one run of letters, whitespace, "_" and "-"; any other character
# (".", ",", "(", quotes, ...) ends the run, so "the answer. Key points" is not a pair.
_RUN_RE = re.compile(r"[A-Za-z\s_-]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


@dataclass(frozen=True, slots=True)
class Violation:
    rule: str
    path: Path
    lineno: int
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.path}:{self.lineno}: {self.detail}"


@dataclass(frozen=True, slots=True)
class ImportRef:
    importer: str
    path: Path
    lineno: int
    target: str


def _py_files(directory: Path) -> list[Path]:
    return sorted(directory.rglob("*.py")) if directory.is_dir() else []


def _module_parts(root: Path, path: Path) -> tuple[list[str], bool]:
    parts = [root.name, *path.relative_to(root).with_suffix("").parts]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return parts, is_package


def iter_imports(root: Path, files: list[Path] | None = None) -> Iterator[ImportRef]:
    """Yield every import target (absolute dotted name) in the package at ``root``.

    ``from x import y`` yields both ``x`` and ``x.y`` so submodule imports are visible.
    """
    for path in _py_files(root) if files is None else files:
        parts, is_package = _module_parts(root, path)
        importer = ".".join(parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            for target in _targets(node, parts, is_package):
                yield ImportRef(importer, path, node.lineno, target)  # type: ignore[attr-defined]  # mypy: ast.AST has no lineno; only import nodes reach here


def _targets(node: ast.AST, parts: list[str], is_package: bool) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level:
        base = parts if is_package else parts[:-1]
        up = node.level - 1
        if up > len(base):
            return []
        prefix = base[: len(base) - up]
    else:
        prefix = []
    if node.module:
        prefix = [*prefix, *node.module.split(".")]
    module = ".".join(prefix)
    targets = [module] if module else []
    targets += [f"{module}.{a.name}" if module else a.name for a in node.names if a.name != "*"]
    return targets


def _area(importer: str, root: Path) -> tuple[str, str | None]:
    """Return (top-level area, sub-area) of a dotted module name inside the package."""
    parts = importer.split(".")
    top = parts[1] if len(parts) > 1 else ""
    return top, parts[2] if len(parts) > 2 else None


def _unique(violations: list[Violation]) -> list[Violation]:
    """One violation per import statement (``from x import y`` yields several targets)."""
    seen: dict[tuple[str, Path, int], Violation] = {}
    for v in violations:
        seen.setdefault((v.rule, v.path, v.lineno), v)
    return list(seen.values())


def check_core_imports_no_adapters_or_pipelines(root: Path) -> list[Violation]:
    found = []
    for ref in iter_imports(root, _py_files(root / "core")):
        parts = ref.target.split(".")
        if parts[0] == root.name and len(parts) > 1 and parts[1] in CORE_FORBIDDEN_TARGETS:
            found.append(Violation("core-direction", ref.path, ref.lineno, f"imports {ref.target}"))
    return _unique(found)


def check_pipelines_isolated(root: Path) -> list[Violation]:
    found = []
    for ref in iter_imports(root, _py_files(root / "pipelines")):
        own = _area(ref.importer, root)[1]
        parts = ref.target.split(".")
        if parts[:2] == [root.name, "pipelines"] and len(parts) > 2 and parts[2] != own:
            found.append(
                Violation("pipeline-isolation", ref.path, ref.lineno, f"imports {ref.target}")
            )
    return _unique(found)


def check_adapters_no_orm_models(root: Path) -> list[Violation]:
    files = [f for name in sorted(ADAPTERS) for f in _py_files(root / name)]
    found = []
    for ref in iter_imports(root, files):
        parts = ref.target.split(".")
        if parts[:2] == [root.name, "core"] and len(parts) > 3 and parts[3] == "models":
            found.append(Violation("adapter-orm", ref.path, ref.lineno, f"imports {ref.target}"))
    return _unique(found)


def check_adapters_isolated(root: Path) -> list[Violation]:
    """``api``, ``worker`` and ``cli`` never import each other; shared wiring lives in core."""
    found = []
    for own in sorted(ADAPTERS):
        for ref in iter_imports(root, _py_files(root / own)):
            parts = ref.target.split(".")
            if (
                parts[:1] == [root.name]
                and len(parts) > 1
                and parts[1] in ADAPTERS
                and parts[1] != own
            ):
                found.append(
                    Violation("adapter-isolation", ref.path, ref.lineno, f"imports {ref.target}")
                )
    return _unique(found)


def _core_edges(root: Path) -> dict[tuple[str, str], ImportRef]:
    edges: dict[tuple[str, str], ImportRef] = {}
    for ref in iter_imports(root, _py_files(root / "core")):
        src_top, src = _area(ref.importer, root)
        parts = ref.target.split(".")
        if src_top != "core" or src is None:
            continue
        if parts[:2] != [root.name, "core"] or len(parts) < 3 or parts[2] == src:
            continue
        edges.setdefault((src, parts[2]), ref)
    return edges


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                return [*stack[stack.index(nxt) :], nxt]
            if nxt not in state and (cycle := visit(nxt)):
                return cycle
        stack.pop()
        state[node] = 2
        return None

    for start in sorted(graph):
        if start not in state and (cycle := visit(start)):
            return cycle
    return None


def check_core_layering(root: Path) -> list[Violation]:
    edges = _core_edges(root)
    found = []
    for (src, dst), ref in sorted(edges.items()):
        if (src, dst) in FORBIDDEN_CORE_EDGES:
            found.append(
                Violation("core-layering", ref.path, ref.lineno, f"{src} must not import {dst}")
            )
        elif src in CORE_RANK and dst in CORE_RANK and CORE_RANK[dst] > CORE_RANK[src]:
            found.append(
                Violation(
                    "core-layering",
                    ref.path,
                    ref.lineno,
                    f"{src} must not import higher layer {dst}",
                )
            )
    graph: dict[str, set[str]] = {}
    for src, dst in edges:
        graph.setdefault(src, set()).add(dst)
    if cycle := _find_cycle(graph):
        ref = edges[(cycle[0], cycle[1])]
        found.append(Violation("core-cycle", ref.path, ref.lineno, " -> ".join(cycle)))
    return found


def _words(text: str) -> list[str]:
    return [w.lower() for chunk in _WORD_RE.findall(text) for w in _CAMEL_RE.findall(chunk)]


def _pair_hits(text: str) -> set[str]:
    """Forbidden adjacent pairs such as ``answer_key``, ``AnswerKeys``, "answer key", "answer-key".

    Matches across snake_case, camelCase, spaces, newlines and hyphens (words in one run, see
    ``_RUN_RE``) but not across punctuation. Each word of a pair stays legal on its own.
    """
    found: set[str] = set()
    for run in _RUN_RE.findall(text):
        words = _words(run)
        for first, second in itertools.pairwise(words):
            if (first, second.removesuffix("s")) in FORBIDDEN_PAIRS:
                found.add(f"{first} {second}")
    return found


def _hits(text: str, vocabulary: frozenset[str]) -> list[str]:
    """Whole-word matches (optional plural 's'); 'example' and 'tenancy' do not match.

    Also reports forbidden adjacent pairs (``FORBIDDEN_PAIRS``), e.g. "answer key".
    """
    words = {w for w in _words(text) for w in (w, w.removesuffix("s")) if w in vocabulary}
    return sorted(words | _pair_hits(text))


def _identifiers(tree: ast.AST) -> Iterator[tuple[str, int]]:
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        names: list[str] = []
        if isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names = [node.name]
        elif isinstance(node, ast.arg | ast.keyword) and node.arg:
            names = [node.arg]
        elif isinstance(node, ast.alias):
            names = [(node.asname or node.name)]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value, lineno
        for name in names:
            if not (name.startswith("__") and name.endswith("__")):
                yield name, lineno


def check_vocabulary(root: Path) -> list[Violation]:
    found = []
    for path in _py_files(root):
        for word in _hits(path.stem, CODE_VOCABULARY):
            found.append(Violation("vocabulary", path, 0, f"file name uses '{word}'"))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for text, lineno in _identifiers(tree):
            for word in _hits(text, CODE_VOCABULARY):
                found.append(Violation("vocabulary", path, lineno, f"uses '{word}'"))
    prompts = [p for d in root.rglob("prompts") if d.is_dir() for p in d.rglob("*") if p.is_file()]
    for path in sorted(prompts) if root.is_dir() else []:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for word in _hits(line, PROMPT_VOCABULARY):
                found.append(Violation("vocabulary", path, lineno, f"prompt uses '{word}'"))
    return found

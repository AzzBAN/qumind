"""Shared helpers for the parser tests: fixture loading and a compact tree outline."""

from pathlib import Path

from qumind.core.ingestion.parsers import Section
from tests.fixtures.documents import build_pdfs

FIXTURE_DIR = Path(build_pdfs.__file__).parent

type Outline = tuple[str | None, int, tuple[str, ...], tuple["Outline", ...]]


def fixture_bytes(name: str) -> bytes:
    return (FIXTURE_DIR / name).read_bytes()


def outline(section: Section) -> Outline:
    """``(heading, level, block kinds, child outlines)``: the tree shape without the text."""
    return (
        section.heading,
        section.level,
        tuple(block.kind.value for block in section.blocks),
        tuple(outline(child) for child in section.children),
    )

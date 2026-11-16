"""Synthetic golden documents, parsed with the engine's own parsers.

Layout: ``<data_dir>/<language>/documents/<name>.{md,txt,pdf}``. Every suite needs every
language in ``REQUIRED_LANGUAGES`` (Indonesian is the first required language, spec §6.9).
"""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from evals.errors import EvalDataError
from qumind.core.ingestion.parsers import MediaType, ParsedDocument, parse_document

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "synthetic"
REQUIRED_LANGUAGES: tuple[str, ...] = ("en", "id")
_DOCUMENTS_DIR = "documents"
_MEDIA_TYPES = MappingProxyType(
    {".md": MediaType.MARKDOWN, ".txt": MediaType.TEXT, ".pdf": MediaType.PDF}
)


@dataclass(frozen=True, slots=True)
class GoldenDocument:
    language: str
    name: str
    parsed: ParsedDocument


@dataclass(frozen=True, slots=True)
class _RawDocument:
    language: str
    name: str
    media_type: MediaType
    content: bytes


def _read_language(data_dir: Path, language: str) -> list[_RawDocument]:
    directory = data_dir / language / _DOCUMENTS_DIR
    paths = sorted(p for p in directory.iterdir() if p.is_file()) if directory.is_dir() else []
    if not paths:
        raise EvalDataError(f"no synthetic documents for language {language!r} in {directory}")
    raw = []
    for path in paths:
        media_type = _MEDIA_TYPES.get(path.suffix.lower())
        if media_type is None:
            raise EvalDataError(f"unsupported eval document {path.name!r} in {directory}")
        raw.append(_RawDocument(language, f"{language}/{path.name}", media_type, path.read_bytes()))
    return raw


def _read_all(data_dir: Path, languages: tuple[str, ...]) -> list[_RawDocument]:
    return [doc for language in languages for doc in _read_language(data_dir, language)]


async def load_documents(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    languages: tuple[str, ...] = REQUIRED_LANGUAGES,
) -> tuple[GoldenDocument, ...]:
    raw = await asyncio.to_thread(_read_all, data_dir, languages)
    documents = []
    for doc in raw:
        parsed = await parse_document(doc.content, doc.media_type)
        documents.append(GoldenDocument(doc.language, doc.name, parsed))
    return tuple(documents)

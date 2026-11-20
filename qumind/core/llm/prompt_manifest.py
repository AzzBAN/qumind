"""Prompt bundle manifests (plan B26).

A bundle is what job output records as ``prompt_version`` (``<bundle>.v<version>``, O34); its
committed ``manifest.yaml``, next to the prompt files, maps it to exact file versions::

    # comment
    bundle: sample
    version: 1
    prompts:
      verify_claim: 1
    bundles:
      other_bundle: 1

The file is a strict YAML subset parsed here (no YAML dependency): top-level ``key: value``
lines, plus one indented ``name: version`` line per prompt under ``prompts:``. The optional
``bundles:`` section lists other bundles whose prompts this bundle's runs also send (for
example a shared verification prompt), so one ``prompt_version`` covers every prompt a job
used; the code that loads the included bundle checks that its version matches. Callers select
prompt versions through the manifest, so changing what a pipeline sends is a reviewed edit of
this file, and every bundle version names its files exactly. Errors are ``PromptFileInvalid``
with a fixed reason code.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Final, Self

from qumind.core.llm.errors import PromptFileInvalid
from qumind.core.llm.prompts import PROMPTS_DIRECTORY, PromptLibrary, PromptTemplate

MANIFEST_FILE: Final = "manifest.yaml"
BUNDLE_KEY: Final = "bundle"
VERSION_KEY: Final = "version"
PROMPTS_KEY: Final = "prompts"
BUNDLES_KEY: Final = "bundles"
_NESTED_KEYS: Final = frozenset({PROMPTS_KEY, BUNDLES_KEY})
_TOP_LEVEL_KEYS: Final = frozenset({BUNDLE_KEY, VERSION_KEY, *_NESTED_KEYS})
_INDENT: Final = "  "

_NAME = re.compile(r"[a-z][a-z0-9_]*")
_VERSION = re.compile(r"[1-9][0-9]*")
_LINE = re.compile(r"(?P<key>[^:\s]+):[ \t]*(?P<value>.*?)[ \t]*")


@dataclass(frozen=True, slots=True)
class PromptManifest:
    bundle: str
    version: int
    prompts: Mapping[str, int]
    bundles: Mapping[str, int] = field(default_factory=dict)

    @property
    def ref(self) -> str:
        """``bundle.vN``: the ``prompt_version`` recorded in job output."""
        return f"{self.bundle}.v{self.version}"

    @property
    def included_refs(self) -> tuple[str, ...]:
        """``name.vN`` of every included bundle, in file order."""
        return tuple(f"{name}.v{version}" for name, version in self.bundles.items())

    @classmethod
    def from_package(cls, package: str) -> Self:
        """Load ``<package>/prompts/manifest.yaml``."""
        return cls.load(files(package) / PROMPTS_DIRECTORY)

    @classmethod
    def load(cls, directory: Traversable) -> Self:
        entry = directory / MANIFEST_FILE
        if not entry.is_file():
            raise PromptFileInvalid(MANIFEST_FILE, reason="manifest_not_found")
        return cls.parse(entry.read_text(encoding="utf-8"), file=MANIFEST_FILE)

    @classmethod
    def parse(cls, text: str, *, file: str) -> Self:
        fields, sections = _parse_lines(text, file)
        bundle = _required(fields, BUNDLE_KEY, file)
        if not _NAME.fullmatch(bundle):
            raise PromptFileInvalid(file, reason="invalid_name")
        version = _version(_required(fields, VERSION_KEY, file), file)
        prompts = sections[PROMPTS_KEY]
        if PROMPTS_KEY not in fields or not prompts:
            raise PromptFileInvalid(file, reason="missing_prompts")
        bundles = sections[BUNDLES_KEY]
        if BUNDLES_KEY in fields and not bundles:
            raise PromptFileInvalid(file, reason="missing_bundles")
        if bundle in bundles:
            raise PromptFileInvalid(file, reason="includes_itself")
        return cls(bundle=bundle, version=version, prompts=prompts, bundles=bundles)

    def resolve(self, library: PromptLibrary) -> dict[str, PromptTemplate]:
        """Each listed prompt at its listed version; ``PromptNotFound`` if one is missing."""
        return {name: library.get(name, version) for name, version in self.prompts.items()}


def _parse_lines(text: str, file: str) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    fields: dict[str, str] = {}
    sections: dict[str, dict[str, int]] = {key: {} for key in _NESTED_KEYS}
    for raw in text.removeprefix("﻿").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        is_nested = raw.startswith(_INDENT)
        parsed = _LINE.fullmatch(raw.strip())
        section = _section(fields)
        if parsed is None or (is_nested and section not in _NESTED_KEYS):
            raise PromptFileInvalid(file, reason="invalid_line")
        key, value = parsed["key"], parsed["value"]
        if is_nested and section is not None:
            _add_entry(sections[section], key, value, file)
        else:
            _add_field(fields, key, value, file)
    return fields, sections


def _section(fields: dict[str, str]) -> str | None:
    """The last top-level key seen: nested lines belong to it (``prompts`` or ``bundles``)."""
    return next(reversed(fields), None)


def _add_field(fields: dict[str, str], key: str, value: str, file: str) -> None:
    if key not in _TOP_LEVEL_KEYS:
        raise PromptFileInvalid(file, reason="unknown_key")
    if key in fields:
        raise PromptFileInvalid(file, reason="duplicate_key")
    if (key in _NESTED_KEYS) == bool(value):
        raise PromptFileInvalid(file, reason="invalid_line")
    fields[key] = value


def _add_entry(entries: dict[str, int], name: str, value: str, file: str) -> None:
    if not _NAME.fullmatch(name):
        raise PromptFileInvalid(file, reason="invalid_name")
    if name in entries:
        raise PromptFileInvalid(file, reason="duplicate_key")
    entries[name] = _version(value, file)


def _required(fields: Mapping[str, str], key: str, file: str) -> str:
    try:
        return fields[key]
    except KeyError:
        raise PromptFileInvalid(file, reason=f"missing_{key}") from None


def _version(raw: str, file: str) -> int:
    if not _VERSION.fullmatch(raw):
        raise PromptFileInvalid(file, reason="invalid_version")
    return int(raw)

"""Deterministic, rule-based chat responders for the fake model server (plan B4a).

A responder turns a parsed chat request into the assistant message content. The default
``SchemaResponder`` reads the ``<source id="...">`` blocks in the prompt and, when the
request carries a ``json_schema`` response format, synthesizes an instance that is valid
against that schema: strings come from the first source sentence, and fields named like
``source_chunk_ids`` / ``chunk_id`` cite the source IDs. Role-specific responders (for the
generator, verifier, and topic extractor schemas) can be added here as those schemas land.

Supported JSON Schema keywords: ``$ref``/``$defs``, ``const``, ``enum``, ``anyOf``,
``oneOf``, ``allOf``, ``type`` (incl. lists), ``properties``/``required``, ``items``,
``prefixItems``, ``minItems``/``maxItems``, ``uniqueItems`` (strings), ``minLength``/
``maxLength``, ``minimum``/``maximum`` and their exclusive forms, and ``format`` (``uuid``,
``date-time``, ``date``, ``email``, ``uri``). ``pattern`` and ``multipleOf`` are ignored.
"""

import json
import math
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

type JsonSchema = Mapping[str, Any]

FIXED_DATETIME = "2026-01-01T00:00:00Z"
FIXED_DATE = "2026-01-01"
FAKE_EMAIL = "fake@example.com"
FAKE_URI = "https://example.com/fake"
FALLBACK_TEXT = "fake text"
PAD_CHAR = "x"
# Below SOFT_DEPTH every optional value is filled in; at or beyond it, optional properties,
# nullable values, and arrays without minItems are left out so recursive schemas terminate.
SOFT_DEPTH = 4
MAX_DEPTH = 32
_UUID_NAMESPACE = uuid.UUID("5f1d0c1e-7a8b-4c6d-9e0f-a1b2c3d4e5f6")
_SOURCE_RE = re.compile(r'<source\s+id="([^"]+)"[^>]*>(.*?)</source>', re.DOTALL)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
_SOURCE_ID_NAME_RE = re.compile(r"(?:source|chunk)[a-z_]*_ids?$")


class ResponseMode(StrEnum):
    TEXT = "text"
    JSON_OBJECT = "json_object"
    JSON_SCHEMA = "json_schema"


@dataclass(frozen=True, slots=True)
class SourceBlock:
    id: str
    text: str


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """A chat completion request as seen by a responder."""

    model: str
    messages: tuple[ChatMessage, ...]
    mode: ResponseMode
    schema: JsonSchema | None
    sources: tuple[SourceBlock, ...]


class Responder(Protocol):
    def __call__(self, request: ChatRequest) -> str: ...


class SchemaSynthesisError(ValueError):
    """The schema cannot be satisfied by the synthesizer (bad ``$ref`` or endless recursion)."""


def parse_source_blocks(text: str) -> tuple[SourceBlock, ...]:
    return tuple(SourceBlock(id=m[1], text=m[2]) for m in _SOURCE_RE.finditer(text))


def first_sentence(sources: Sequence[SourceBlock]) -> str | None:
    for source in sources:
        stripped = source.text.strip()
        if stripped:
            return _SENTENCE_END_RE.split(stripped, maxsplit=1)[0]
    return None


class SchemaResponder:
    """Default responder: schema-valid JSON, ``{}`` for json_object, or a short text reply."""

    def __call__(self, request: ChatRequest) -> str:
        if request.mode is ResponseMode.JSON_SCHEMA and request.schema is not None:
            return json.dumps(synthesize_instance(request.schema, request.sources))
        if request.mode is not ResponseMode.TEXT:
            return "{}"
        summary = first_sentence(request.sources) or "no sources"
        return f"Fake reply from {request.model}: {summary}"


@dataclass(frozen=True, slots=True)
class _Ctx:
    root: JsonSchema
    sources: tuple[SourceBlock, ...]


def synthesize_instance(schema: JsonSchema, sources: Iterable[SourceBlock] = ()) -> Any:
    """Build a deterministic instance that validates against ``schema``."""
    return _synth(schema, _Ctx(schema, tuple(sources)), path="$", name="", index=None, depth=0)


def _lookup_ref(ref: str, root: JsonSchema) -> JsonSchema:
    target: Any = root if ref.startswith("#/") else None
    for part in ref.removeprefix("#/").split("/"):
        target = target.get(part) if isinstance(target, Mapping) else None
    if not isinstance(target, Mapping):
        msg = f"cannot resolve $ref {ref!r}"
        raise SchemaSynthesisError(msg)
    return target


def _resolve(node: JsonSchema, ctx: _Ctx) -> JsonSchema:
    for _ in range(MAX_DEPTH):
        if "$ref" not in node:
            return node
        target = _lookup_ref(str(node["$ref"]), ctx.root)
        node = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
    msg = f"$ref chain exceeds max depth {MAX_DEPTH}"
    raise SchemaSynthesisError(msg)


def _merge_all_of(node: JsonSchema, ctx: _Ctx) -> JsonSchema:
    merged: dict[str, Any] = {k: v for k, v in node.items() if k != "allOf"}
    for part in node["allOf"]:
        merged.update(_resolve(part, ctx))
    return merged


def _pick_branch(branches: Sequence[JsonSchema], ctx: _Ctx, depth: int) -> JsonSchema:
    resolved = [_resolve(b, ctx) for b in branches]
    nulls = [b for b in resolved if b.get("type") == "null"]
    others = [b for b in resolved if b.get("type") != "null"]
    if nulls and (depth >= SOFT_DEPTH or not others):
        return nulls[0]
    return others[0]


def _type_of(node: JsonSchema) -> str:
    declared = node.get("type")
    if isinstance(declared, list):
        non_null = [t for t in declared if t != "null"]
        return str(non_null[0]) if non_null else "null"
    if declared is not None:
        return str(declared)
    if "properties" in node or "additionalProperties" in node:
        return "object"
    if "items" in node or "prefixItems" in node:
        return "array"
    return "string"


def _synth(
    node: JsonSchema, ctx: _Ctx, *, path: str, name: str, index: int | None, depth: int
) -> Any:
    if depth > MAX_DEPTH:
        msg = f"schema exceeds max depth {MAX_DEPTH} at {path}"
        raise SchemaSynthesisError(msg)
    node = _resolve(node, ctx)
    if "allOf" in node:
        node = _merge_all_of(node, ctx)
    if "const" in node:
        return node["const"]
    if "enum" in node:
        return node["enum"][0]
    for key in ("anyOf", "oneOf"):
        if key in node:
            branch = _pick_branch(node[key], ctx, depth)
            return _synth(branch, ctx, path=path, name=name, index=index, depth=depth)
    match _type_of(node):
        case "object":
            return _synth_object(node, ctx, path=path, depth=depth)
        case "array":
            return _synth_array(node, ctx, path=path, name=name, depth=depth)
        case "integer":
            return _synth_number(node, is_integer=True)
        case "number":
            return _synth_number(node, is_integer=False)
        case "boolean":
            return True
        case "null":
            return None
        case _:
            return _synth_string(node, ctx, path=path, name=name, index=index)


def _synth_object(node: JsonSchema, ctx: _Ctx, *, path: str, depth: int) -> dict[str, Any]:
    required = set(node.get("required", ()))
    result: dict[str, Any] = {}
    for prop, sub in node.get("properties", {}).items():
        if prop not in required and depth >= SOFT_DEPTH:
            continue
        child_path = f"{path}.{prop}"
        result[prop] = _synth(sub, ctx, path=child_path, name=prop, index=None, depth=depth + 1)
    return result


def _cited_ids(item: JsonSchema, ctx: _Ctx, name: str) -> list[str]:
    if not _SOURCE_ID_NAME_RE.search(name) or _type_of(item) != "string":
        return []
    ids = [s.id for s in ctx.sources]
    if item.get("format") == "uuid":
        ids = [i for i in ids if _is_uuid(i)]
    return ids


def _synth_array(node: JsonSchema, ctx: _Ctx, *, path: str, name: str, depth: int) -> list[Any]:
    prefix = node.get("prefixItems")
    if prefix is not None:
        return [
            _synth(sub, ctx, path=f"{path}[{i}]", name=name, index=i, depth=depth + 1)
            for i, sub in enumerate(prefix)
        ]
    min_items = int(node.get("minItems", 0))
    max_items = node.get("maxItems")
    item = _resolve(node.get("items", {}), ctx)
    cited = _cited_ids(item, ctx, name)
    preferred = len(cited) if cited else (0 if depth >= SOFT_DEPTH else 1)
    count = max(min_items, preferred)
    if max_items is not None:
        count = min(count, int(max_items))
    if cited:
        return [cited[i % len(cited)] for i in range(count)]
    return [
        _synth(item, ctx, path=f"{path}[{i}]", name=name, index=i, depth=depth + 1)
        for i in range(count)
    ]


def _synth_number(node: JsonSchema, *, is_integer: bool) -> int | float:
    if not is_integer:
        return _float_inside(node)
    low = node.get("minimum")
    if "exclusiveMinimum" in node:
        low = math.floor(node["exclusiveMinimum"]) + 1
    high = node.get("maximum")
    if "exclusiveMaximum" in node:
        high = math.ceil(node["exclusiveMaximum"]) - 1
    value = low if low is not None else 0
    if high is not None and value > high:
        value = high
    return int(value)


def _float_inside(node: JsonSchema) -> float:
    low = node.get("minimum", node.get("exclusiveMinimum"))
    high = node.get("maximum", node.get("exclusiveMaximum"))
    if low is not None and high is not None:
        return (float(low) + float(high)) / 2
    if low is not None:
        return float(low) + (1.0 if "exclusiveMinimum" in node else 0.0)
    if high is not None:
        return float(high) - (1.0 if "exclusiveMaximum" in node else 0.0)
    return 0.0


def _synth_string(node: JsonSchema, ctx: _Ctx, *, path: str, name: str, index: int | None) -> str:
    match node.get("format"):
        case "uuid":
            return _uuid_for(name, ctx) or str(uuid.uuid5(_UUID_NAMESPACE, path))
        case "date-time":
            return FIXED_DATETIME
        case "date":
            return FIXED_DATE
        case "email":
            return FAKE_EMAIL
        case "uri":
            return FAKE_URI
    if _SOURCE_ID_NAME_RE.search(name) and ctx.sources:
        return ctx.sources[0].id
    text = first_sentence(ctx.sources) or FALLBACK_TEXT
    if index is not None and index > 0:
        text = f"{text} {index + 1}"
    return _fit_length(text, node)


def _uuid_for(name: str, ctx: _Ctx) -> str | None:
    if not _SOURCE_ID_NAME_RE.search(name):
        return None
    return next((s.id for s in ctx.sources if _is_uuid(s.id)), None)


def _fit_length(text: str, node: JsonSchema) -> str:
    min_length = int(node.get("minLength", 0))
    max_length = node.get("maxLength")
    if len(text) < min_length:
        text += PAD_CHAR * (min_length - len(text))
    if max_length is not None and len(text) > int(max_length):
        text = text[: int(max_length)]
    return text


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


__all__ = [
    "ChatMessage",
    "ChatRequest",
    "JsonSchema",
    "Responder",
    "ResponseMode",
    "SchemaResponder",
    "SchemaSynthesisError",
    "SourceBlock",
    "first_sentence",
    "parse_source_blocks",
    "synthesize_instance",
]

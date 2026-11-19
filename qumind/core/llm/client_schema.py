"""Client-supplied output schema: a restricted JSON Schema subset (spec §6.8, D35).

The schema describes one result. It feeds constrained decoding and is rendered into the
prompt, so it is both a prompt-injection and a decoder-DoS surface, and it is untrusted.
``validate_client_schema`` accepts only this subset:

- Root ``type: object``. Every node names exactly one ``type``: ``object``, ``array``,
  ``string``, ``integer``, ``number`` or ``boolean``; an ``array`` names its ``items``.
- Per type: ``object`` takes ``properties``, ``required``, ``additionalProperties: false``;
  ``array`` takes ``items``, ``minItems``, ``maxItems``; ``string`` takes ``minLength``,
  ``maxLength``; ``integer`` and ``number`` take ``minimum``, ``maximum``. ``enum`` (strings
  and numbers) and ``const`` fit scalar types; ``title`` and ``description`` fit every node.
  Anything else (``$ref``, ``pattern``, ``format``, combinators, ``if``, unknown keys) is
  refused.
- Limits (``ClientSchemaLimits``): serialized size, depth (the root is level 1), schema node
  count, ``enum`` size, string and array length caps, and ``title``/``description`` length.
  Property names match ``^[A-Za-z][A-Za-z0-9_]{0,63}$``.

The normalized copy sets ``additionalProperties: false`` on every object and cleans
``title``/``description`` (NFC, control characters stripped, reserved tags neutralized);
their length is ``prompt_chars``, which the caller counts against its instruction budget.

A refusal names the JSON path of the first violation and a fixed rule code, never schema
text: a key outside the standard keyword vocabulary or an invalid property name is reported
at its parent's path. Limits are parameters; deployment values live in the calling
pipeline's settings (D23). ``validate_item`` checks one model-output item against the
normalized schema, so extra and missing fields are both refused.
"""

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Final

from qumind.core.errors import InvalidInputError
from qumind.core.llm.instruction import is_disallowed_character, normalize_text
from qumind.core.llm.prompts import neutralize_source_tags

type JsonObject = dict[str, Any]

DEFAULT_MAX_SCHEMA_BYTES: Final = 16 * 1024
DEFAULT_MAX_SCHEMA_DEPTH: Final = 5
DEFAULT_MAX_SCHEMA_NODES: Final = 200
DEFAULT_MAX_ENUM_VALUES: Final = 50
DEFAULT_MAX_STRING_LENGTH: Final = 4000
DEFAULT_MAX_ARRAY_ITEMS: Final = 50
DEFAULT_MAX_DESCRIPTION_CHARS: Final = 300
DEFAULT_MAX_TITLE_CHARS: Final = 80
SCHEMA_NOT_ALLOWED_REASON: Final = "schema_not_allowed"
ROOT_PATH: Final = "$"
ROOT_DEPTH: Final = 1

_PROPERTY_NAME: Final = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")


class JsonType(StrEnum):
    OBJECT = "object"
    ARRAY = "array"
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"


class SchemaRule(StrEnum):
    """Why a schema was refused (``data.rule``) or an output item does not fit it."""

    # The schema itself
    ROOT_NOT_OBJECT = "root_not_object"
    KEYWORD_NOT_ALLOWED = "keyword_not_allowed"
    TYPE_MISSING = "type_missing"
    TYPE_NOT_ALLOWED = "type_not_allowed"
    ITEMS_MISSING = "items_missing"
    INVALID_VALUE = "invalid_value"
    INVALID_PROPERTY_NAME = "invalid_property_name"
    REQUIRED_UNKNOWN_PROPERTY = "required_unknown_property"
    RANGE_INVALID = "range_invalid"
    LIMIT_EXCEEDED = "limit_exceeded"
    DEPTH_EXCEEDED = "depth_exceeded"
    NODES_EXCEEDED = "nodes_exceeded"
    SIZE_EXCEEDED = "size_exceeded"
    # An output item
    TYPE_MISMATCH = "type_mismatch"
    ADDITIONAL_PROPERTY = "additional_property"
    REQUIRED_MISSING = "required_missing"
    OUT_OF_RANGE = "out_of_range"
    NOT_IN_ENUM = "not_in_enum"


_TITLE: Final = "title"
_DESCRIPTION: Final = "description"
_ENUM: Final = "enum"
_CONST: Final = "const"
_PROPERTIES: Final = "properties"
_REQUIRED: Final = "required"
_ADDITIONAL_PROPERTIES: Final = "additionalProperties"
_ITEMS: Final = "items"
_LENGTH_KEYS: Final = ("minLength", "maxLength")
_ITEM_COUNT_KEYS: Final = ("minItems", "maxItems")
_BOUND_KEYS: Final = ("minimum", "maximum")
_COMMON_KEYWORDS: Final = frozenset({"type", _TITLE, _DESCRIPTION})
_TYPE_KEYWORDS: Final[Mapping[JsonType, frozenset[str]]] = {
    JsonType.OBJECT: frozenset({_PROPERTIES, _REQUIRED, _ADDITIONAL_PROPERTIES}),
    JsonType.ARRAY: frozenset({_ITEMS, *_ITEM_COUNT_KEYS}),
    JsonType.STRING: frozenset({*_LENGTH_KEYS, _ENUM, _CONST}),
    JsonType.INTEGER: frozenset({*_BOUND_KEYS, _ENUM, _CONST}),
    JsonType.NUMBER: frozenset({*_BOUND_KEYS, _ENUM, _CONST}),
    JsonType.BOOLEAN: frozenset({_CONST}),
}
_ALLOWED_KEYWORDS: Final = _COMMON_KEYWORDS.union(*_TYPE_KEYWORDS.values())
# Standard keywords outside the subset. A fixed vocabulary, so error paths may name them;
# any other key is client text and is never echoed.
_KNOWN_KEYWORDS: Final = _ALLOWED_KEYWORDS | frozenset(
    {
        "$ref", "$defs", "definitions", "$schema", "$id", "$anchor", "$dynamicRef",
        "$dynamicAnchor", "$comment", "$vocabulary", "pattern", "patternProperties",
        "format", "anyOf", "oneOf", "allOf", "not", "if", "then", "else", "dependentSchemas",
        "dependentRequired", "dependencies", "propertyNames", "unevaluatedProperties",
        "unevaluatedItems", "prefixItems", "additionalItems", "contains", "minContains",
        "maxContains", "uniqueItems", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "minProperties", "maxProperties", "default", "examples", "readOnly", "writeOnly",
        "deprecated", "contentEncoding", "contentMediaType", "contentSchema", "nullable",
    }
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class ClientSchemaLimits:
    max_bytes: int = DEFAULT_MAX_SCHEMA_BYTES
    max_depth: int = DEFAULT_MAX_SCHEMA_DEPTH
    max_nodes: int = DEFAULT_MAX_SCHEMA_NODES
    max_enum_values: int = DEFAULT_MAX_ENUM_VALUES
    max_string_length: int = DEFAULT_MAX_STRING_LENGTH
    max_array_items: int = DEFAULT_MAX_ARRAY_ITEMS
    max_description_chars: int = DEFAULT_MAX_DESCRIPTION_CHARS
    max_title_chars: int = DEFAULT_MAX_TITLE_CHARS


DEFAULT_SCHEMA_LIMITS: Final = ClientSchemaLimits()


@dataclass(frozen=True, slots=True)
class SchemaViolation:
    """Where an output item breaks the schema: a JSON path into the item, and the rule."""

    path: str
    rule: SchemaRule


class SchemaNotAllowed(InvalidInputError):  # noqa: N818  # name mirrors its reason code
    """The client schema is outside the allowed subset or its limits (422)."""

    code: ClassVar[str] = "invalid_job_input"
    default_message: ClassVar[str] = "The output schema is not allowed"

    def __init__(self, path: str, rule: SchemaRule) -> None:
        super().__init__(
            data={"reason": SCHEMA_NOT_ALLOWED_REASON, "path": path, "rule": rule.value}
        )
        self.path = path
        self.rule = rule


class ClientSchema:
    """A validated, normalized client schema. Built by ``validate_client_schema``."""

    __slots__ = ("_schema", "prompt_chars")

    def __init__(self, schema: JsonObject, *, prompt_chars: int) -> None:
        self._schema = schema
        self.prompt_chars = prompt_chars

    @property
    def json_schema(self) -> JsonObject:
        """A fresh copy of the normalized schema (for ``response_format`` and prompts)."""
        return copy.deepcopy(self._schema)


def validate_client_schema(
    schema: object, limits: ClientSchemaLimits = DEFAULT_SCHEMA_LIMITS
) -> ClientSchema:
    """The normalized schema, or ``SchemaNotAllowed`` naming the first violation."""
    if not isinstance(schema, dict) or schema.get("type") != JsonType.OBJECT:
        raise SchemaNotAllowed(ROOT_PATH, SchemaRule.ROOT_NOT_OBJECT)
    normalizer = _Normalizer(limits)
    normalized = normalizer.node(schema, ROOT_PATH, ROOT_DEPTH)
    # Measured after the walk, which bounds nesting, so serializing cannot recurse deeply.
    if _serialized_bytes(schema) > limits.max_bytes:
        raise SchemaNotAllowed(ROOT_PATH, SchemaRule.SIZE_EXCEEDED)
    return ClientSchema(normalized, prompt_chars=normalizer.prompt_chars)


def validate_item(schema: ClientSchema, item: object) -> SchemaViolation | None:
    """The first place ``item`` breaks ``schema``, or ``None`` when it fits."""
    return _check_value(schema._schema, item, ROOT_PATH)


# --- schema walk -------------------------------------------------------------------------


class _Normalizer:
    def __init__(self, limits: ClientSchemaLimits) -> None:
        self._limits = limits
        self._nodes = 0
        self.prompt_chars = 0

    def node(self, raw: object, path: str, depth: int) -> JsonObject:
        if depth > self._limits.max_depth:
            raise SchemaNotAllowed(path, SchemaRule.DEPTH_EXCEEDED)
        self._nodes += 1
        if self._nodes > self._limits.max_nodes:
            raise SchemaNotAllowed(path, SchemaRule.NODES_EXCEEDED)
        if not isinstance(raw, dict):
            raise SchemaNotAllowed(path, SchemaRule.INVALID_VALUE)
        schema_type = _schema_type(raw, path)
        _check_keywords(raw, path, _COMMON_KEYWORDS | _TYPE_KEYWORDS[schema_type])
        out: JsonObject = {"type": schema_type.value}
        out |= self._prompt_texts(raw, path)
        match schema_type:
            case JsonType.OBJECT:
                out |= self._object(raw, path, depth)
            case JsonType.ARRAY:
                out |= self._array(raw, path, depth)
            case JsonType.STRING:
                out |= _counts(raw, path, _LENGTH_KEYS, self._limits.max_string_length)
            case JsonType.INTEGER | JsonType.NUMBER:
                out |= _bounds(raw, path)
        return out | self._choices(raw, path, schema_type)

    def _object(self, raw: JsonObject, path: str, depth: int) -> JsonObject:
        if _ADDITIONAL_PROPERTIES in raw and raw[_ADDITIONAL_PROPERTIES] is not False:
            raise SchemaNotAllowed(
                f"{path}.{_ADDITIONAL_PROPERTIES}", SchemaRule.KEYWORD_NOT_ALLOWED
            )
        out: JsonObject = {}
        properties: JsonObject = {}
        if _PROPERTIES in raw:
            raw_properties = raw[_PROPERTIES]
            if not isinstance(raw_properties, dict):
                raise SchemaNotAllowed(f"{path}.{_PROPERTIES}", SchemaRule.INVALID_VALUE)
            for name, child in raw_properties.items():
                if not isinstance(name, str) or not _PROPERTY_NAME.fullmatch(name):
                    raise SchemaNotAllowed(
                        f"{path}.{_PROPERTIES}", SchemaRule.INVALID_PROPERTY_NAME
                    )
                properties[name] = self.node(child, f"{path}.{_PROPERTIES}.{name}", depth + 1)
            out[_PROPERTIES] = properties
        if _REQUIRED in raw:
            out[_REQUIRED] = _required(raw[_REQUIRED], properties, f"{path}.{_REQUIRED}")
        out[_ADDITIONAL_PROPERTIES] = False
        return out

    def _array(self, raw: JsonObject, path: str, depth: int) -> JsonObject:
        if _ITEMS not in raw:
            raise SchemaNotAllowed(path, SchemaRule.ITEMS_MISSING)
        items = self.node(raw[_ITEMS], f"{path}.{_ITEMS}", depth + 1)
        return {_ITEMS: items} | _counts(raw, path, _ITEM_COUNT_KEYS, self._limits.max_array_items)

    def _choices(self, raw: JsonObject, path: str, schema_type: JsonType) -> JsonObject:
        out: JsonObject = {}
        if _ENUM in raw:
            values = raw[_ENUM]
            enum_path = f"{path}.{_ENUM}"
            if not isinstance(values, list) or not values:
                raise SchemaNotAllowed(enum_path, SchemaRule.INVALID_VALUE)
            if len(values) > self._limits.max_enum_values:
                raise SchemaNotAllowed(enum_path, SchemaRule.LIMIT_EXCEEDED)
            out[_ENUM] = [self._scalar(value, enum_path, schema_type) for value in values]
        if _CONST in raw:
            out[_CONST] = self._scalar(raw[_CONST], f"{path}.{_CONST}", schema_type)
        return out

    def _scalar(self, value: object, path: str, schema_type: JsonType) -> object:
        if not _matches_type(value, schema_type):
            raise SchemaNotAllowed(path, SchemaRule.INVALID_VALUE)
        if isinstance(value, str):
            self._check_string_size(value, path)
            if any(is_disallowed_character(char) for char in value):
                raise SchemaNotAllowed(path, SchemaRule.INVALID_VALUE)
        return value

    def _prompt_texts(self, raw: JsonObject, path: str) -> JsonObject:
        caps = (
            (_TITLE, self._limits.max_title_chars),
            (_DESCRIPTION, self._limits.max_description_chars),
        )
        out: JsonObject = {}
        for key, cap in caps:
            if key in raw:
                out[key] = self._prompt_text(raw[key], f"{path}.{key}", cap)
        return out

    def _prompt_text(self, value: object, path: str, cap: int) -> str:
        if not isinstance(value, str):
            raise SchemaNotAllowed(path, SchemaRule.INVALID_VALUE)
        self._check_string_size(value, path)
        cleaned = "".join(c for c in normalize_text(value) if not is_disallowed_character(c))
        if len(cleaned) > cap:
            raise SchemaNotAllowed(path, SchemaRule.LIMIT_EXCEEDED)
        self.prompt_chars += len(cleaned)
        return neutralize_source_tags(cleaned)

    def _check_string_size(self, value: str, path: str) -> None:
        """Refuse a string that alone outgrows the size limit before scanning it."""
        if len(value) > self._limits.max_bytes:
            raise SchemaNotAllowed(path, SchemaRule.LIMIT_EXCEEDED)


def _schema_type(raw: JsonObject, path: str) -> JsonType:
    if "type" not in raw:
        raise SchemaNotAllowed(path, SchemaRule.TYPE_MISSING)
    value = raw["type"]
    if not isinstance(value, str) or value not in JsonType:
        raise SchemaNotAllowed(f"{path}.type", SchemaRule.TYPE_NOT_ALLOWED)
    return JsonType(value)


def _check_keywords(raw: JsonObject, path: str, allowed: frozenset[str]) -> None:
    """Refuse unknown keys first, then known keys that do not fit this node's type."""
    for keys in (_ALLOWED_KEYWORDS, allowed):
        for keyword in raw:
            if keyword not in keys:
                at = f"{path}.{keyword}" if keyword in _KNOWN_KEYWORDS else path
                raise SchemaNotAllowed(at, SchemaRule.KEYWORD_NOT_ALLOWED)


def _required(value: object, properties: JsonObject, path: str) -> list[str]:
    # More entries than properties means a duplicate or an unknown name either way.
    if (
        not isinstance(value, list)
        or len(value) > len(properties)
        or not all(isinstance(name, str) for name in value)
        or len(set(value)) != len(value)
    ):
        raise SchemaNotAllowed(path, SchemaRule.INVALID_VALUE)
    if any(name not in properties for name in value):
        raise SchemaNotAllowed(path, SchemaRule.REQUIRED_UNKNOWN_PROPERTY)
    return list(value)


def _counts(raw: JsonObject, path: str, keys: tuple[str, str], cap: int) -> JsonObject:
    """``minLength``/``maxLength`` or ``minItems``/``maxItems``, each at most ``cap``."""
    out: JsonObject = {}
    for key in keys:
        if key not in raw:
            continue
        value = raw[key]
        if not _is_int(value) or value < 0:
            raise SchemaNotAllowed(f"{path}.{key}", SchemaRule.INVALID_VALUE)
        if value > cap:
            raise SchemaNotAllowed(f"{path}.{key}", SchemaRule.LIMIT_EXCEEDED)
        out[key] = value
    _check_order(out, keys, path)
    return out


def _bounds(raw: JsonObject, path: str) -> JsonObject:
    out: JsonObject = {}
    for key in _BOUND_KEYS:
        if key in raw:
            if not _is_finite_number(raw[key]):
                raise SchemaNotAllowed(f"{path}.{key}", SchemaRule.INVALID_VALUE)
            out[key] = raw[key]
    _check_order(out, _BOUND_KEYS, path)
    return out


def _check_order(values: JsonObject, keys: tuple[str, str], path: str) -> None:
    low, high = keys
    if low in values and high in values and values[low] > values[high]:
        raise SchemaNotAllowed(path, SchemaRule.RANGE_INVALID)


def _serialized_bytes(schema: object) -> int:
    text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return len(text.encode("utf-8", "surrogatepass"))


# --- item check --------------------------------------------------------------------------


def _check_value(node: JsonObject, value: object, path: str) -> SchemaViolation | None:
    if not _matches_type(value, JsonType(node["type"])):
        return SchemaViolation(path, SchemaRule.TYPE_MISMATCH)
    violation = _check_shape(node, value, path)
    if violation is None and not _is_allowed_choice(node, value):
        violation = SchemaViolation(path, SchemaRule.NOT_IN_ENUM)
    return violation


def _check_shape(node: JsonObject, value: object, path: str) -> SchemaViolation | None:
    if isinstance(value, dict):
        return _check_object(node, value, path)
    if isinstance(value, list):
        return _check_array(node, value, path)
    if isinstance(value, str):
        return _check_range(len(value), *_limits_of(node, _LENGTH_KEYS), path)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return _check_range(value, *_limits_of(node, _BOUND_KEYS), path)
    return None


def _check_object(node: JsonObject, value: JsonObject, path: str) -> SchemaViolation | None:
    properties: JsonObject = node.get(_PROPERTIES, {})
    if any(key not in properties for key in value):
        return SchemaViolation(path, SchemaRule.ADDITIONAL_PROPERTY)
    if any(name not in value for name in node.get(_REQUIRED, ())):
        return SchemaViolation(path, SchemaRule.REQUIRED_MISSING)
    for name, child in properties.items():
        if name in value and (found := _check_value(child, value[name], f"{path}.{name}")):
            return found
    return None


def _check_array(node: JsonObject, value: Sequence[object], path: str) -> SchemaViolation | None:
    if found := _check_range(len(value), *_limits_of(node, _ITEM_COUNT_KEYS), path):
        return found
    for index, element in enumerate(value):
        if found := _check_value(node[_ITEMS], element, f"{path}[{index}]"):
            return found
    return None


def _check_range(
    value: float, low: float | None, high: float | None, path: str
) -> SchemaViolation | None:
    if (low is not None and value < low) or (high is not None and value > high):
        return SchemaViolation(path, SchemaRule.OUT_OF_RANGE)
    return None


def _limits_of(node: JsonObject, keys: tuple[str, str]) -> tuple[float | None, float | None]:
    low, high = keys
    return node.get(low), node.get(high)


def _is_allowed_choice(node: JsonObject, value: object) -> bool:
    if _ENUM in node and value not in node[_ENUM]:
        return False
    return _CONST not in node or value == node[_CONST]


# --- JSON value types ---------------------------------------------------------------------


def _matches_type(value: object, schema_type: JsonType) -> bool:
    match schema_type:
        case JsonType.OBJECT:
            return isinstance(value, dict)
        case JsonType.ARRAY:
            return isinstance(value, list)
        case JsonType.STRING:
            return isinstance(value, str)
        case JsonType.BOOLEAN:
            return isinstance(value, bool)
        case JsonType.INTEGER:
            return _is_int(value) or (
                isinstance(value, float) and math.isfinite(value) and value.is_integer()
            )
        case JsonType.NUMBER:
            return _is_finite_number(value)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return _is_int(value)

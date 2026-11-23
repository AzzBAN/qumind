"""Structured output over the model gateway (spec §6.9, plan P1-16).

``generate_structured`` asks a chat role for JSON matching a Pydantic model:

- ``response_format`` follows the role's configured ``StructuredOutputMode``:
  ``json_schema`` sends the model's JSON Schema for constrained decoding; ``json_object``
  requests JSON mode; ``none`` sends no ``response_format``. In the last two modes the server
  does not know the schema, so it is added as an instruction: to the system message by
  default, or to the user turn (``schema_placement="user"``) when the schema carries
  caller-supplied text that must never become part of a system prompt. The schema dump is
  followed by one sentence stating the root shape, derived from the schema's root ``type``:
  for an object, its top-level keys in schema order (plus the required ones when some are
  optional); for an array, that it is an array; nothing when the root type is not stated
  (small models otherwise tend to reply with a bare array instead of the object envelope).
- The reply is always validated with ``model_validate_json``; JSON is never extracted from
  surrounding text.
- On a validation failure the bad reply and a repair message (error location, type, and
  Pydantic message; never the offending value) are appended to the conversation and the
  call is retried, at most ``MAX_REPAIRS`` times. Then ``StructuredOutputError`` is raised.
  Location segments and messages are length-capped in the repair message. In the modes that
  carry the schema instruction, a root ``model_type`` error (valid JSON that is not an
  object) also restates the root-shape sentence in the repair message.
- Every attempt is a separate ``ModelGateway.chat`` call, so each one is metered and keeps
  the gateway's transient-error retries. Gateway errors propagate unchanged (no repair).

Logs carry error types and counts only: never prompts, source text, model output, or error
locations (a location can contain a key name the model invented).

The instruction constants below stay in code rather than in ``prompts.PromptLibrary`` files:
they are fragments appended to a caller's conversation (a schema-instruction suffix and a
repair turn), carry no source text, and must not repeat the source-safety preamble that
every library render adds. Changing them still requires an eval run.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from pydantic import BaseModel, ValidationError

from qumind.core.config import ModelRole, StructuredOutputMode
from qumind.core.llm.errors import StructuredOutputError
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.schemas import ChatMessage, JsonSchemaFormat, ResponseFormat
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import get_logger

MAX_REPAIRS: Final = 2
MAX_ATTEMPTS: Final = MAX_REPAIRS + 1
MAX_REPORTED_ERRORS: Final = 10
MAX_LOCATION_SEGMENT_CHARS: Final = 64
MAX_ERROR_MESSAGE_CHARS: Final = 160
TRUNCATION_MARKER: Final = "..."
FORMAT_NAME_MAX_LENGTH: Final = 64
ROOT_LOCATION: Final = "(root)"
ROOT_SHAPE_ERROR_TYPE: Final = "model_type"
MAX_ROOT_KEYS_LISTED: Final = 20

type SchemaPlacement = Literal["system", "user"]

SCHEMA_INSTRUCTION: Final = (
    "Reply with a single JSON value only, with no other text before or after it."
    " It must conform to this JSON Schema:\n{schema}"
)
REPAIR_INSTRUCTION: Final = (
    "Your previous reply did not match the required JSON format. Problems found:\n"
    "{errors}\n"
    "Reply again with only the corrected JSON, with no other text."
)
ROOT_OBJECT_INSTRUCTION: Final = (
    "The reply must be one JSON object (not an array) with these top-level keys: {keys}."
)
ROOT_OBJECT_REQUIRED_SUFFIX: Final = " Required: {keys}."
ROOT_EMPTY_OBJECT_INSTRUCTION: Final = "The reply must be one JSON object (not an array)."
ROOT_ARRAY_INSTRUCTION: Final = "The reply must be one JSON array (not an object)."
ROOT_KEY: Final = "`{key}`"
ROOT_KEYS_SEPARATOR: Final = ", "
ROOT_MORE_KEYS: Final = "and {count} more"
REPAIR_ERROR_LINE: Final = "- {location}: {message} [{type}]"
REPAIR_MORE_ERRORS: Final = "- ... and {count} more"

_FORMAT_NAME_DISALLOWED = re.compile(r"[^A-Za-z0-9_-]")
_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _Issue:
    """One validation error, without the offending input value."""

    location: str
    type: str
    message: str
    is_root: bool


async def generate_structured[T: BaseModel](
    gateway: ModelGateway,
    schema: type[T],
    messages: Sequence[ChatMessage],
    role: ModelRole,
    *,
    recorder: UsageRecorder,
    max_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    schema_placement: SchemaPlacement = "system",
) -> T:
    """Return ``schema`` validated from the ``role``'s reply, repairing at most twice.

    Raises ``StructuredOutputError`` when the last attempt still fails validation, and any
    gateway error (``ModelUnavailable``, ``ModelRequestRejected``, ...) unchanged.

    Validators on ``schema`` must not echo the input value in their error messages: the
    message is sent back to the model in the repair turn (length-capped, never logged).
    """
    mode = gateway.role_settings(role).structured_output
    response_format = _response_format(schema, mode)
    root_shape = None if mode is StructuredOutputMode.JSON_SCHEMA else _root_shape(schema)
    conversation = _with_schema_instruction(messages, schema, mode, schema_placement, root_shape)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        completion = await gateway.chat(
            role,
            conversation,
            recorder=recorder,
            response_format=response_format,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
        try:
            result = schema.model_validate_json(completion.content)
        except ValidationError as exc:
            issues = _issues(exc)
            _log_invalid(role, schema, attempt, issues, completion.finish_reason)
            conversation = [
                *conversation,
                ChatMessage(role="assistant", content=completion.content),
                ChatMessage(role="user", content=_repair_message(issues, root_shape)),
            ]
            continue
        if attempt > 1:
            _log.info("structured_output_repaired", **_context(role, schema), attempts=attempt)
        return result
    _log.error("structured_output_failed", **_context(role, schema), attempts=MAX_ATTEMPTS)
    raise StructuredOutputError(role, attempts=MAX_ATTEMPTS)


def schema_format_name(schema: type[BaseModel]) -> str:
    """``response_format.json_schema.name``: the class name, limited to ``[A-Za-z0-9_-]``."""
    return _FORMAT_NAME_DISALLOWED.sub("_", schema.__name__)[:FORMAT_NAME_MAX_LENGTH]


# --- request shaping --------------------------------------------------------------------


def _response_format(schema: type[BaseModel], mode: StructuredOutputMode) -> ResponseFormat | None:
    match mode:
        case StructuredOutputMode.JSON_SCHEMA:
            spec = JsonSchemaFormat(
                name=schema_format_name(schema), schema=schema.model_json_schema()
            )
            return ResponseFormat(type="json_schema", json_schema=spec)
        case StructuredOutputMode.JSON_OBJECT:
            return ResponseFormat(type="json_object")
        case StructuredOutputMode.NONE:
            return None


def _with_schema_instruction(
    messages: Sequence[ChatMessage],
    schema: type[BaseModel],
    mode: StructuredOutputMode,
    placement: SchemaPlacement,
    root_shape: str | None,
) -> list[ChatMessage]:
    """Without constrained decoding the model must be told the schema: extend the leading
    system message (or add one), so chat templates that allow one system turn still work;
    or, for ``user`` placement, extend the last user turn (or add one).
    """
    if mode is StructuredOutputMode.JSON_SCHEMA:
        return list(messages)
    instruction = SCHEMA_INSTRUCTION.format(
        schema=json.dumps(schema.model_json_schema(), sort_keys=True)
    )
    if root_shape:
        instruction = f"{instruction}\n{root_shape}"
    if placement == "user":
        return _with_user_instruction(messages, instruction)
    if messages and messages[0].role == "system":
        system = ChatMessage(role="system", content=f"{messages[0].content}\n\n{instruction}")
        return [system, *messages[1:]]
    return [ChatMessage(role="system", content=instruction), *messages]


def _root_shape(schema: type[BaseModel]) -> str | None:
    """One sentence naming the reply's root JSON type, or ``None`` when the schema's root
    ``type`` is not a single ``object`` or ``array`` (for example a root ``$ref``).
    """
    json_schema = schema.model_json_schema()
    match json_schema.get("type"):
        case "array":
            return ROOT_ARRAY_INSTRUCTION
        case "object":
            return _root_object_shape(json_schema)
        case _:
            return None


def _root_object_shape(json_schema: dict[str, Any]) -> str:
    properties = json_schema.get("properties")
    keys = [str(k) for k in properties] if isinstance(properties, dict) else []
    if not keys:
        return ROOT_EMPTY_OBJECT_INSTRUCTION
    sentence = ROOT_OBJECT_INSTRUCTION.format(keys=_key_list(keys))
    required = json_schema.get("required")
    required_keys = [k for k in keys if isinstance(required, list) and k in required]
    if required_keys and len(required_keys) < len(keys):
        sentence += ROOT_OBJECT_REQUIRED_SUFFIX.format(keys=_key_list(required_keys))
    return sentence


def _key_list(keys: Sequence[str]) -> str:
    shown = [ROOT_KEY.format(key=k) for k in keys[:MAX_ROOT_KEYS_LISTED]]
    if len(keys) > MAX_ROOT_KEYS_LISTED:
        shown.append(ROOT_MORE_KEYS.format(count=len(keys) - MAX_ROOT_KEYS_LISTED))
    return ROOT_KEYS_SEPARATOR.join(shown)


def _with_user_instruction(messages: Sequence[ChatMessage], instruction: str) -> list[ChatMessage]:
    if messages and messages[-1].role == "user":
        last = ChatMessage(role="user", content=f"{messages[-1].content}\n\n{instruction}")
        return [*messages[:-1], last]
    return [*messages, ChatMessage(role="user", content=instruction)]


# --- validation errors ------------------------------------------------------------------


def _issues(error: ValidationError) -> tuple[_Issue, ...]:
    details = error.errors(include_url=False, include_context=False, include_input=False)
    return tuple(
        _Issue(
            location=_location(d["loc"]),
            type=d["type"],
            message=_truncate(d["msg"], MAX_ERROR_MESSAGE_CHARS),
            is_root=not d["loc"],
        )
        for d in details
    )


def _location(loc: tuple[int | str, ...]) -> str:
    parts = (_truncate(str(part), MAX_LOCATION_SEGMENT_CHARS) for part in loc)
    return ".".join(parts) or ROOT_LOCATION


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}{TRUNCATION_MARKER}"


def _repair_message(issues: Sequence[_Issue], root_shape: str | None) -> str:
    """The repair turn; ``root_shape`` is restated when the reply's root had the wrong type."""
    shown = issues[:MAX_REPORTED_ERRORS]
    lines = [
        REPAIR_ERROR_LINE.format(location=i.location, message=i.message, type=i.type) for i in shown
    ]
    if hidden := len(issues) - len(shown):
        lines.append(REPAIR_MORE_ERRORS.format(count=hidden))
    message = REPAIR_INSTRUCTION.format(errors="\n".join(lines))
    if root_shape and any(_is_root_shape_error(i) for i in issues):
        return f"{message}\n{root_shape}"
    return message


def _is_root_shape_error(issue: _Issue) -> bool:
    return issue.is_root and issue.type == ROOT_SHAPE_ERROR_TYPE


# --- logging (types and counts only) ---------------------------------------------------


def _context(role: ModelRole, schema: type[BaseModel]) -> dict[str, str]:
    return {"role": role.value, "schema": schema.__name__}


def _log_invalid(
    role: ModelRole,
    schema: type[BaseModel],
    attempt: int,
    issues: Sequence[_Issue],
    finish_reason: str | None,
) -> None:
    _log.warning(
        "structured_output_invalid",
        **_context(role, schema),
        attempt=attempt,
        finish_reason=finish_reason,
        error_count=len(issues),
        error_types=[i.type for i in issues[:MAX_REPORTED_ERRORS]],
    )

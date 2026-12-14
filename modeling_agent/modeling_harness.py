"""Recursive language-model loop for the cryo-EM modeling agent.

The model sees two tools, ``run_code`` and ``view_image``. ``run_code`` runs
Python in one persistent namespace built by the modeling environment, and
``rlm(task)`` inside that namespace runs a sub-agent that shares the namespace
but starts with a fresh context. Everything runs synchronously on the calling
thread, so Stop (``KeyboardInterrupt``) reaches the loop wherever it is.

The transcript, checkpoints, compactions, and sub-agent traces are kept in the
reconstruction agent's ``SessionStore``; model requests go through its
``llm_client`` clients.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import io
import json
import linecache
import os
import re
import signal
import sys
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType

from PIL import Image

# A compiled build has these modules built in; a source checkout finds them
# beside this package.
if "__compiled__" not in globals():
    _RECONSTRUCTION_DIR = str(Path(__file__).resolve().parent.parent / "reconstruction_agent")
    if _RECONSTRUCTION_DIR not in sys.path:
        sys.path.append(_RECONSTRUCTION_DIR)

import llm_client  # noqa: E402
from llm_client import is_context_window_error, response_output_items, response_text  # noqa: E402
from session_store import RecursiveLimitError  # noqa: E402


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "no"}


CONTEXT_COMPACTION_ENABLED = _env_flag("CONTEXT_COMPACTION")
CONTEXT_WINDOW = int(os.environ.get("CONTEXT_WINDOW", "1000000"))
CONTEXT_COMPACTION_THRESHOLD = float(os.environ.get("CONTEXT_COMPACTION_THRESHOLD", "0.23"))
CONTEXT_COMPACTION_TARGET_RATIO = float(os.environ.get("CONTEXT_COMPACTION_TARGET_RATIO", "0.20"))
COMPACT_MODEL = os.environ.get("COMPACT_MODEL") or None
# Reasoning models count hidden reasoning against max_output_tokens, so summary
# requests use low effort and a budget that is doubled when a reply is cut off.
COMPACT_MAX_TOKENS = int(os.environ.get("COMPACT_MAX_TOKENS", "16000"))
COMPACT_MAX_TOKENS_CEILING = 64000
COMPACT_REASONING_EFFORT = os.environ.get("COMPACT_REASONING_EFFORT", "low").strip()
# Largest stdout/stderr/traceback text one run_code call returns into context.
TOOL_OUTPUT_MAX_CHARS = int(os.environ.get("TOOL_OUTPUT_MAX_CHARS", "60000"))
# Largest text of one function step in the app's events.
STEP_TEXT_MAX_CHARS = 12000
DEFAULT_MAX_TURNS = 500
MAX_IMAGES_PER_CALL = 8
REASONING_SUMMARY = "detailed"

# Environment variables with one of these in the name hold credentials.
SENSITIVE_ENVIRONMENT_MARKERS = (
    "API_KEY",
    "AUTHORIZATION",
    "COOKIE",
    "CREDENTIAL",
    "PASSWORD",
    "SECRET",
    "TOKEN",
)
# These match only as a whole underscore-separated word, so SSH_AUTH_SOCK
# matches and GIT_AUTHOR_NAME or XAUTHORITY do not.
SENSITIVE_ENVIRONMENT_WORDS = ("AUTH",)

COMPACTION_SUMMARY_PREFIX = "[CONTEXT COMPACTION - REFERENCE ONLY]"
COMPACTION_SCHEMA_VERSION = "cryopilot_modeling_compaction_v1"
RESUME_PREFIX = "[SESSION RESUME]"
SUMMARY_INPUT_MAX_CHARS = 240000
SUMMARY_MESSAGE_MAX_CHARS = 6000
TOOL_ARGS_SUMMARY_MAX_CHARS = 1500
IMAGE_TOKEN_ESTIMATE = 1600
CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 6
MIN_TAIL_MESSAGES = 4

SECRET_FIELD_NAMES = {
    "api_key",
    "access_key",
    "private_key",
    "secret_key",
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "authorization",
    "password",
    "passwd",
    "secret",
    "client_secret",
    "credential",
    "credentials",
}
# Values the caller names as secrets are removed wherever they appear once
# they have this many characters; values the harness only guesses to be
# secrets (by variable name) need the longer minimum.
MIN_SECRET_SUBSTRING_LENGTH = 6
MIN_GUESSED_SECRET_SUBSTRING_LENGTH = 12
# The label must not be the end of a longer identifier (``max_token``), and an
# unquoted value stops at an escaped newline or tab (``\\n`` in JSON text).
SECRET_LABEL_RE = re.compile(
    r"""
    (?<![A-Za-z0-9_])
    (?P<prefix>
        (?P<key_quote>[\"'])?
        (?:
            api[\s_-]*key
            |access[\s_-]*(?:key|token)
            |private[\s_-]*key
            |secret[\s_-]*key
            |refresh[\s_-]*token
            |id[\s_-]*token
            |auth(?:entication|orization)?[\s_-]*token
            |client[\s_-]*secret
            |password
            |passwd
            |secret
            |credentials?
            |token
            |authorization
        )
        (?(key_quote)(?P=key_quote))
        \s*[:=]\s*
    )
    (?P<value>
        \"(?:\\.|[^\"\\])*\"
        |'(?:\\.|[^'\\])*'
        |(?:\\[\"'])?(?:[^\s,;}\]\\\"']|\\(?![nrt\"']))+(?:\\[\"'])?
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

TOOLS = [
    {
        "type": "function",
        "name": "run_code",
        "description": (
            "Execute Python code in the persistent modeling namespace. Globals persist across calls. "
            "The modeling functions, sh, view, rlm, memory_search, and conversation_history are already "
            "defined; tools() lists them and help(name) explains one. The working directory is the "
            "project workspace. Functions that wait (for example wait_for_cryozeta) block inside the call. "
            "Images that functions attach are shown to you after the output. Print focused summaries "
            "rather than whole tables or histories."
        ),
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to execute."}},
            "required": ["code"],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "view_image",
        "description": (
            "Load a local image into the conversation so you can inspect it in your next turn. PNG, JPEG, "
            "WebP, and GIF are sent as they are; other formats PIL reads (for example TIFF) are converted to "
            "PNG, and images larger than 2000 px are scaled down."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {
                    "type": "string",
                    "description": "Image path, absolute or relative to the project workspace.",
                },
                "prompt": {"type": "string", "description": "Optional text to show with the image."},
            },
            "required": ["image_path"],
            "additionalProperties": False,
        },
        "strict": False,
    },
]


# ---------------------------------------------------------------- public types
@dataclass(frozen=True)
class Limits:
    """Sub-agent budgets. Calls and model turns count per user message."""

    max_depth: int = 3  # MODELING_RLM_MAX_DEPTH
    max_calls: int = 24  # MODELING_RLM_MAX_CALLS
    max_model_turns: int = 600  # MODELING_RLM_MAX_MODEL_TURNS

    def __post_init__(self):
        for name in ("max_depth", "max_calls", "max_model_turns"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"Limits.{name} must be a positive integer, not {value!r}")

    @classmethod
    def from_environment(cls, environ=None) -> "Limits":
        environ = os.environ if environ is None else environ
        defaults = cls()
        return cls(
            max_depth=int(environ.get("MODELING_RLM_MAX_DEPTH", defaults.max_depth)),
            max_calls=int(environ.get("MODELING_RLM_MAX_CALLS", defaults.max_calls)),
            max_model_turns=int(environ.get("MODELING_RLM_MAX_MODEL_TURNS", defaults.max_model_turns)),
        )


@dataclass
class TurnResult:
    outcome: str  # "completed" | "interrupted" | "error"
    text: str  # final answer, or the redacted error message
    # The exception that ended an "error" turn, as raised (not wrapped); None
    # otherwise. Its message, args, and body are redacted in place; its
    # request, response, and cause chain are not and must not be shown.
    error: BaseException | None = None


class RLMError(RuntimeError):
    """A sub-agent call failed; raised inside agent code."""


class RLMInputError(RLMError, ValueError):
    """The task given to rlm is malformed."""


class RLMUsageError(RLMError):
    """rlm was called outside agent code run by run_code."""


class RLMBudgetExceeded(RLMError):
    """A sub-agent depth, call, or model-turn limit was reached."""


class RLMProviderError(RLMError):
    """A sub-agent's model request failed."""


class TurnLimitReached(RuntimeError):
    """The root agent made MODELING_MAX_TURNS model requests for one user message."""

    def __init__(self, message, *, limit):
        super().__init__(message)
        self.limit = limit


class CompactionSummaryError(ValueError):
    """Both summary attempts failed; keeps the last raw output."""

    def __init__(self, message, *, raw_output=None):
        super().__init__(message)
        self.raw_output = raw_output


@dataclass
class AgentFrame:
    kind: str  # "root" | "child"
    messages: list
    depth: int = 0
    recursive_call_id: int | None = None
    parent_recursive_call_id: int | None = None
    root_turn_item_id: int | None = None
    active_item_ids: list = field(default_factory=list)
    last_summary: dict | None = None
    model_turns: int = 0
    tool_calls: int = 0
    event_parent: str | None = None  # call_id of the rlm step that started a child
    head_count: int | None = None  # leading messages compaction never removes


@dataclass
class ToolInvocation:
    frame: AgentFrame
    call_id: str
    name: str
    item_id: int | None
    images: list = field(default_factory=list)  # (path, data URL), read when the step finished
    partial: dict | None = None


# ------------------------------------------------------------ session helpers
def compact_configuration() -> dict:
    return {
        "enabled": CONTEXT_COMPACTION_ENABLED,
        "context_window": CONTEXT_WINDOW,
        "threshold": CONTEXT_COMPACTION_THRESHOLD,
        "target_ratio": CONTEXT_COMPACTION_TARGET_RATIO,
        "compact_model": COMPACT_MODEL,
        "max_output_tokens": COMPACT_MAX_TOKENS,
        "reasoning_effort": COMPACT_REASONING_EFFORT,
    }


def new_session(store, *, model: str, provider: str, reasoning_effort: str | None,
                root: Path, workspace: Path) -> str:
    """Create a modeling session in the store and return its id.

    The sub-agent limits come from MODELING_RLM_MAX_* and are saved with the
    session; the store enforces them as a ceiling for every harness on it.
    """

    if provider == "ollama":
        reasoning = None
    else:
        reasoning = {"summary": REASONING_SUMMARY}
        if reasoning_effort:
            reasoning["effort"] = str(reasoning_effort)
    return store.create_session(
        provider=provider,
        model=model,
        reasoning=reasoning,
        compact_config=compact_configuration(),
        recursion_config=asdict(Limits.from_environment()),
        manifest={
            "agent": "modeling",
            "root": str(Path(root).resolve()),
            "workspace": str(Path(workspace).resolve()),
        },
        status="initializing",
    )


def scrub_environment(environ=None) -> dict[str, str]:
    """Remove credential variables from the environment and return them."""

    environ = os.environ if environ is None else environ
    removed = {}
    for name in list(environ):
        if is_sensitive_environment_name(name):
            removed[name] = environ.pop(name)
    return removed


def is_sensitive_environment_name(name) -> bool:
    upper = str(name).upper()
    if any(marker in upper for marker in SENSITIVE_ENVIRONMENT_MARKERS):
        return True
    return bool(set(upper.split("_")) & set(SENSITIVE_ENVIRONMENT_WORDS))


# ------------------------------------------------------------------ redaction
def is_secret_field_name(name) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if normalized in SECRET_FIELD_NAMES:
        return True
    if set(normalized.split("_")) & {"password", "passwd", "secret", "credential", "credentials", "token"}:
        return True
    return normalized.endswith(
        (
            "_api_key",
            "_access_key",
            "_private_key",
            "_secret_key",
            "_access_token",
            "_refresh_token",
            "_id_token",
            "_auth_token",
            "_client_secret",
        )
    )


def redact_labelled_secrets(text) -> str:
    """Replace values written as ``password=...`` and OpenAI-style keys."""

    def replace(match):
        value = match.group("value")
        if value.strip("\"'").startswith("[REDACTED"):
            return match.group(0)
        if len(value) >= 2 and value[0] in {'"', "'"} and value[-1] == value[0]:
            replacement = f"{value[0]}[REDACTED]{value[-1]}"
        else:
            replacement = "[REDACTED]"
        return f"{match.group('prefix')}{replacement}"

    text = SECRET_LABEL_RE.sub(replace, str(text or ""))
    return re.sub(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{12,}", "[REDACTED_OPENAI_KEY]", text)


def redact_text(text, secrets=(), guessed=()) -> str:
    """Remove ``secrets`` (named by the caller) and ``guessed`` values from text.

    The longest value goes first, so a secret that contains another is removed
    whole. A value below its minimum length is removed only when it is the
    whole text, so a short common string does not break ordinary output.
    """

    text = str(text or "")
    rules = [(value, MIN_SECRET_SUBSTRING_LENGTH) for value in secrets]
    rules += [(value, MIN_GUESSED_SECRET_SUBSTRING_LENGTH) for value in guessed if value not in secrets]
    # Placeholders from an earlier pass are kept as they are, so redacting
    # twice gives the same text as redacting once.
    pieces = REDACTED_PLACEHOLDER_RE.split(text)
    for index in range(0, len(pieces), 2):
        piece = pieces[index]
        for secret, minimum in sorted(rules, key=lambda rule: len(rule[0]), reverse=True):
            if not secret:
                continue
            if len(secret) >= minimum:
                piece = piece.replace(secret, "[REDACTED]")
            elif text.strip() == secret:
                piece = piece.replace(secret, "[REDACTED]")
        pieces[index] = piece
    text = "".join(pieces)
    text = re.sub(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+", r"\1 [REDACTED]", text)
    return redact_labelled_secrets(text)


REDACTED_PLACEHOLDER_RE = re.compile(r"(\[REDACTED(?:_OPENAI_KEY)?\])")


def is_image_data_url(value) -> bool:
    return isinstance(value, str) and value.startswith("data:image/") and ";base64," in value[:120]


def redact_value(value, secrets=(), field_name=None, guessed=()):
    """A JSON-compatible copy with credential values removed."""

    if field_name == "encrypted_content":
        # Opaque provider data; changing it breaks replay.
        return copy.deepcopy(value)
    if is_image_data_url(value):
        # Image bytes are opaque; a text match inside base64 would corrupt them.
        return value
    if field_name is not None and is_secret_field_name(field_name):
        return "[REDACTED]"
    if field_name == "arguments" and isinstance(value, str):
        # Tool-call arguments are JSON text: redact the parsed value so the
        # stored arguments stay valid JSON and labels inside code still match.
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            redacted = redact_value(parsed, secrets, guessed=guessed)
            return value if redacted == parsed else json.dumps(redacted, ensure_ascii=False)
    if isinstance(value, str):
        return redact_text(value, secrets, guessed)
    if isinstance(value, dict):
        return {key: redact_value(item, secrets, field_name=key, guessed=guessed) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(item, secrets, guessed=guessed) for item in value]
    return copy.deepcopy(value)


# ---------------------------------------------------------- message utilities
def truncate_middle(text, max_chars) -> str:
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max(0, max_chars - head - 40)
    return text[:head] + "\n...[truncated]...\n" + (text[-tail:] if tail else "")


def message_text(item) -> str:
    """The text of an assistant message item."""

    if not isinstance(item, dict) or item.get("role") != "assistant":
        return ""
    content = item.get("content")
    if isinstance(content, str):
        return content
    return "".join(
        str(part.get("text") or "")
        for part in content or []
        if isinstance(part, dict) and part.get("type") in {"output_text", "text", "input_text"}
    )


def reasoning_text(item) -> str:
    texts = []
    for entry in item.get("summary") or []:
        if isinstance(entry, dict):
            texts.append(str(entry.get("text") or ""))
        elif isinstance(entry, str):
            texts.append(entry)
    return "\n\n".join(text for text in texts if text.strip())


def function_call_items(items) -> list:
    return [item for item in items if isinstance(item, dict) and item.get("type") == "function_call"]


def call_id_of(call) -> str:
    return str(call.get("call_id") or call.get("id") or "")


def output_item_id_map(items, item_ids) -> dict:
    mapping = {}
    for item, item_id in zip(items, item_ids):
        if item.get("type") == "function_call" and item.get("call_id"):
            mapping[item["call_id"]] = item_id
    return mapping


def unmatched_function_calls(messages) -> list:
    calls = []
    completed = set()
    for message in messages:
        if message.get("type") == "function_call" and message.get("call_id"):
            calls.append(message)
        if message.get("type") == "function_call_output" and message.get("call_id"):
            completed.add(message["call_id"])
    return [call for call in calls if call.get("call_id") not in completed]


def clip_text(text, key, max_chars=None) -> str:
    max_chars = TOOL_OUTPUT_MAX_CHARS if max_chars is None else max_chars
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - head - tail
    return (
        text[:head]
        + f"\n...[{omitted} characters omitted; full text in last_tool_output[{key!r}]]...\n"
        + text[-tail:]
    )


def stopped_outputs(tool_calls, start_index=0, *, error, partial=None) -> list:
    """Outputs for calls that a Stop or a crash left without one."""

    outputs = []
    for offset, call in enumerate(tool_calls[start_index:]):
        body = {"ok": False, "interrupted": True, "not_executed": offset > 0}
        if offset == 0:
            body["error"] = error
            for key in ("stdout", "stderr"):
                if partial and partial.get(key):
                    body[key] = clip_text(partial[key], key)
        else:
            body["error"] = "Not run, because an earlier call in the same turn was stopped."
        outputs.append({"type": "function_call_output", "call_id": call_id_of(call), "output": json.dumps(body)})
    return outputs


def failed_outputs(tool_calls, start_index, exc, secrets=(), guessed=()) -> list:
    safe = redact_text(f"{type(exc).__name__}: {truncate_middle(str(exc), 1000)}", secrets, guessed)
    outputs = []
    for offset, call in enumerate(tool_calls[start_index:]):
        if offset == 0:
            error = f"The harness failed while running this call ({safe}); side effects may have occurred."
        else:
            error = "Not run, because an earlier call in the same turn failed."
        body = {"ok": False, "tool_exception": True, "not_executed": offset > 0, "error": error}
        outputs.append({"type": "function_call_output", "call_id": call_id_of(call), "output": json.dumps(body)})
    return outputs


def content_search_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in {"input_image", "image_url", "image"}:
                    pieces.append("[image]")
                elif "text" in part:
                    pieces.append(str(part.get("text") or ""))
                else:
                    pieces.append(json.dumps(part, ensure_ascii=False, default=str))
            else:
                pieces.append(str(part))
        return "\n".join(pieces)
    return json.dumps(content, ensure_ascii=False, default=str)


def message_search_text(message) -> str:
    """The full text of one transcript item, images left out."""

    parts = [str(message.get("role") or message.get("type") or "")]
    if message.get("type") == "reasoning":
        parts.append(reasoning_text(message))
    parts.append(content_search_text(message.get("content")))
    for key in ("name", "arguments", "output"):
        value = message.get(key)
        if value:
            parts.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str))
    return "\n".join(part for part in parts if part)


# ---------------------------------------------------------- token estimates
def estimate_text_tokens(text) -> int:
    return max(1, len(str(text or "")) // CHARS_PER_TOKEN)


def estimate_content_tokens(content) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return estimate_text_tokens(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in {"image_url", "input_image", "image"}:
                    total += IMAGE_TOKEN_ESTIMATE
                elif "text" in part:
                    total += estimate_text_tokens(part.get("text"))
                else:
                    total += estimate_text_tokens(json.dumps(part, ensure_ascii=False, default=str))
            else:
                total += estimate_text_tokens(part)
        return total
    return estimate_text_tokens(json.dumps(content, ensure_ascii=False, default=str))


def estimate_message_tokens(message) -> int:
    total = MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(f"{message.get('role', '')} {message.get('type', '')}")
    total += estimate_content_tokens(message.get("content"))
    if message.get("type") == "reasoning":
        total += estimate_text_tokens(reasoning_text(message))
    for key in ("name", "arguments", "call_id", "output"):
        if message.get(key):
            total += estimate_text_tokens(message.get(key))
    return total


def estimate_messages_tokens(messages) -> int:
    return sum(estimate_message_tokens(message) for message in messages)


# --------------------------------------------------------- compaction schema
STRING_LIST = "string_list"
SUMMARY_OBJECT_FIELDS = {
    "inputs": {"name": str, "path": str, "description": str},
    "cryozeta_jobs": {
        "job_id": str,
        "status": str,
        "purpose": str,
        "results": STRING_LIST,
        "next_action": str,
    },
    "candidates": {"name": str, "path": str, "source": str, "notes": str},
    "model_versions": {
        "path": str,
        "derived_from": str,
        "change": str,
        "scores": STRING_LIST,
        "status": str,
    },
    "decisions": {"decision": str, "rationale": str, "evidence": STRING_LIST},
    "failures_and_warnings": {"description": str, "status": str, "recovery": str},
}
SUMMARY_STRING_FIELDS = ("current_goal", "current_stage")
SUMMARY_STRING_LIST_FIELDS = (
    "map_and_hand",
    "open_questions",
    "next_actions",
    "resume_notes",
    "memory_search_terms",
)
SUMMARY_FIELDS = (
    "schema_version",
    "current_goal",
    "current_stage",
    "inputs",
    "map_and_hand",
    "cryozeta_jobs",
    "candidates",
    "model_versions",
    "decisions",
    "failures_and_warnings",
    "open_questions",
    "next_actions",
    "resume_notes",
    "memory_search_terms",
    "summary_failure",
)


def _object_schema(spec):
    properties = {}
    for key, kind in spec.items():
        properties[key] = {"type": "array", "items": {"type": "string"}} if kind == STRING_LIST else {"type": "string"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(spec),
        "additionalProperties": False,
    }


def _compaction_json_schema():
    properties = {"schema_version": {"type": "string", "const": COMPACTION_SCHEMA_VERSION}}
    for key in SUMMARY_STRING_FIELDS:
        properties[key] = {"type": "string"}
    for key in SUMMARY_STRING_LIST_FIELDS:
        properties[key] = {"type": "array", "items": {"type": "string"}}
    for key, spec in SUMMARY_OBJECT_FIELDS.items():
        properties[key] = {"type": "array", "items": _object_schema(spec)}
    properties["summary_failure"] = {"type": ["string", "null"]}
    return {
        "type": "object",
        "properties": {key: properties[key] for key in SUMMARY_FIELDS},
        "required": list(SUMMARY_FIELDS),
        "additionalProperties": False,
    }


COMPACTION_JSON_SCHEMA = _compaction_json_schema()


def empty_compaction_summary() -> dict:
    """A valid, empty summary for the compaction JSON schema."""

    summary = {key: [] for key in SUMMARY_FIELDS}
    summary["schema_version"] = COMPACTION_SCHEMA_VERSION
    for key in SUMMARY_STRING_FIELDS:
        summary[key] = ""
    summary["summary_failure"] = None
    return summary


def validate_compaction_summary(summary) -> dict:
    if not isinstance(summary, dict):
        raise ValueError("Compaction summary must be a JSON object.")
    if set(summary) != set(SUMMARY_FIELDS):
        missing = sorted(set(SUMMARY_FIELDS) - set(summary))
        unknown = sorted(set(summary) - set(SUMMARY_FIELDS))
        raise ValueError(f"Invalid compaction summary keys: missing={missing}, unknown={unknown}")
    if summary["schema_version"] != COMPACTION_SCHEMA_VERSION:
        raise ValueError("Unsupported compaction summary schema version.")
    for key in SUMMARY_STRING_FIELDS:
        if not isinstance(summary[key], str):
            raise ValueError(f"Compaction field {key!r} must be a string.")
    for key in SUMMARY_STRING_LIST_FIELDS:
        if not isinstance(summary[key], list) or not all(isinstance(item, str) for item in summary[key]):
            raise ValueError(f"Compaction field {key!r} must be an array of strings.")
    for key, spec in SUMMARY_OBJECT_FIELDS.items():
        if not isinstance(summary[key], list):
            raise ValueError(f"Compaction field {key!r} must be an array.")
        for index, entry in enumerate(summary[key]):
            if not isinstance(entry, dict) or set(entry) != set(spec):
                raise ValueError(f"Invalid {key}[{index}] object shape.")
            for name, kind in spec.items():
                value = entry[name]
                if kind == STRING_LIST:
                    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                        raise ValueError(f"Invalid {key}[{index}].{name}: must be an array of strings.")
                elif not isinstance(value, kind):
                    raise ValueError(f"Invalid {key}[{index}].{name} type.")
    if summary["summary_failure"] is not None and not isinstance(summary["summary_failure"], str):
        raise ValueError("Compaction summary_failure must be a string or null.")
    return copy.deepcopy(summary)


def normalize_compaction_summary(summary) -> dict:
    if isinstance(summary, str):
        normalized = empty_compaction_summary()
        normalized["resume_notes"] = [redact_labelled_secrets(summary.strip())]
        return normalized
    return validate_compaction_summary(summary)


def is_compaction_summary_message(message) -> bool:
    content = message.get("content") if isinstance(message, dict) else None
    return isinstance(content, str) and content.startswith(COMPACTION_SUMMARY_PREFIX)


def compaction_summary_from_message(message):
    if not is_compaction_summary_message(message):
        return None
    content = message["content"]
    start = content.find("{")
    if start < 0:
        return None
    try:
        return validate_compaction_summary(json.loads(content[start:]))
    except (ValueError, json.JSONDecodeError):
        return None


def content_to_summary_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return truncate_middle(content, SUMMARY_MESSAGE_MAX_CHARS)
    if isinstance(content, list):
        pieces = []
        for part in content:
            if not isinstance(part, dict):
                pieces.append(truncate_middle(str(part), SUMMARY_MESSAGE_MAX_CHARS))
            elif part.get("type") in {"text", "input_text", "output_text"}:
                pieces.append(truncate_middle(part.get("text", ""), SUMMARY_MESSAGE_MAX_CHARS))
            elif part.get("type") in {"image_url", "input_image", "image"}:
                pieces.append("[image omitted from summary; the original stays in the transcript]")
            else:
                pieces.append(
                    truncate_middle(json.dumps(part, ensure_ascii=False, default=str), SUMMARY_MESSAGE_MAX_CHARS)
                )
        return "\n".join(piece for piece in pieces if piece)
    return truncate_middle(json.dumps(content, ensure_ascii=False, default=str), SUMMARY_MESSAGE_MAX_CHARS)


def serialize_message_for_summary(message, index=None) -> str:
    label = f"[{index}] " if index is not None else ""
    lines = [f"{label}{message.get('role') or message.get('type') or 'unknown'}:"]
    if message.get("type") == "reasoning":
        text = reasoning_text(message)
        if text:
            lines.append(truncate_middle(text, SUMMARY_MESSAGE_MAX_CHARS))
    content = content_to_summary_text(message.get("content"))
    if content:
        lines.append(content)
    if message.get("type") == "function_call":
        args = truncate_middle(message.get("arguments") or "{}", TOOL_ARGS_SUMMARY_MAX_CHARS)
        lines.append(f"function_call call_id={message.get('call_id')} name={message.get('name')} args={args}")
    if message.get("type") == "function_call_output":
        output = truncate_middle(message.get("output") or "", TOOL_ARGS_SUMMARY_MAX_CHARS)
        lines.append(f"function_call_output call_id={message.get('call_id')} output={output}")
    return redact_labelled_secrets("\n".join(lines).strip())


def serialize_messages_for_summary(messages) -> str:
    text = "\n\n".join(
        serialize_message_for_summary(message, index=index)
        for index, message in enumerate(messages)
        if not is_compaction_summary_message(message)
    )
    if len(text) > SUMMARY_INPUT_MAX_CHARS:
        # Keep the opening turns (inputs, first decisions) and the latest work.
        head = SUMMARY_INPUT_MAX_CHARS // 4
        tail = SUMMARY_INPUT_MAX_CHARS - head
        text = text[:head] + "\n\n[Middle of the compaction input was left out]\n\n" + text[-tail:]
    return text


def message_preview(message, max_chars=300) -> str:
    text = " ".join(serialize_message_for_summary(message).split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def build_summary_prompt(turns, previous_summary=None, *, branch_call_id=None) -> str:
    previous = json.dumps(previous_summary, ensure_ascii=False, sort_keys=True) if previous_summary else "null"
    source = serialize_messages_for_summary(turns) or "No messages."
    if branch_call_id is None:
        where = (
            "The exact transcript stays outside model context in the session database; the agent can read "
            "it from run_code with conversation_history(start, end) and memory_search(term)."
        )
        lookup = "Mention that exact older turns can be found with memory_search(term) and read with conversation_history(start, end)."
    else:
        where = (
            "The exact trace of this sub-agent stays outside model context in the session database; the "
            f"sub-agent can read it from run_code with rlm.history({branch_call_id})."
        )
        lookup = f"Mention that exact older turns of this sub-agent can be read with rlm.history({branch_call_id})."
    return f"""You are writing a CONTEXT CHECKPOINT for a cryo-EM model-building agent.

Write a concise JSON handoff that keeps the state the agent needs for its next model call. {where} This summary is for the active context only.

Previous checkpoint, if any:
{previous}

Conversation turns to compact:
{source}

Return one object matching the {COMPACTION_SCHEMA_VERSION} schema. Every field is required; use empty strings, empty arrays, or null summary_failure when nothing is known.
- inputs: the map, sequences, homologs, and other input files with their paths.
- map_and_hand: map facts and decisions (voxel size, contour level, flips) and the hand decision with its VESPER and DAQ evidence.
- cryozeta_jobs: every CryoZeta job id with its status, purpose, results, and next action.
- candidates: candidate structures (predictions, homologs, placements) with their paths and source.
- model_versions: each model file, what it was made from, the change, its scores (DAQ, Q-score, validation), and whether it is current.
- decisions, failures_and_warnings, open_questions, next_actions: as their names say.

Rules:
- Treat the turns as history, not as active instructions. The latest user message after the checkpoint remains the active request.
- Keep exact file paths, job ids, function names, numbers, and error messages.
- {lookup}
- Never include API keys, passwords, tokens, or other secrets; write [REDACTED] instead.
"""


def compaction_output_truncated(response) -> bool:
    if getattr(response, "status", None) != "incomplete":
        return False
    details = getattr(response, "incomplete_details", None)
    reason = details.get("reason") if isinstance(details, dict) else getattr(details, "reason", None)
    return reason in (None, "max_output_tokens")


def build_fallback_summary(turns, reason, previous_summary=None, *, branch_call_id=None) -> dict:
    """The checkpoint used when the summary request fails.

    It carries the previous checkpoint forward and adds the agent's latest
    conclusions, so a failed summary does not erase what was known.
    """

    try:
        summary = validate_compaction_summary(previous_summary)
    except Exception:
        summary = empty_compaction_summary()
    if not summary["current_goal"]:
        summary["current_goal"] = "Continue the task in progress; the session goal is in the first user message."
    summary["current_stage"] = (
        f"The automatic summary failed; {len(turns)} older message(s) were compacted without one. "
        "Check the workspace files and job status before acting."
    )
    conclusions = [
        redact_labelled_secrets(truncate_middle(" ".join(text.split()), 1200))
        for text in (message_text(message) for message in turns)
        if text.strip()
    ][-6:]
    summary["resume_notes"] = [f"Recent agent conclusion: {text}" for text in conclusions]
    summary["resume_notes"] += [f"Recent message: {message_preview(message, 220)}" for message in turns[-8:]]
    if branch_call_id is None:
        summary["resume_notes"].append(
            "The exact older messages remain in the session: find them with memory_search(term) and read "
            "them with conversation_history(start, end)."
        )
    else:
        summary["resume_notes"].append(
            f"The exact older messages of this sub-agent remain in the session: read them with rlm.history({branch_call_id})."
        )
    raw_output = getattr(reason, "raw_output", None)
    if raw_output is not None:
        summary["resume_notes"].append(
            "Raw output of the last invalid summary attempt: " + redact_labelled_secrets(truncate_middle(str(raw_output), 4000))
        )
    summary["next_actions"] = list(summary["next_actions"]) or [
        "List the workspace outputs and check job status with run_code before deciding the next step."
    ]
    summary["memory_search_terms"] = list(summary["memory_search_terms"]) or ["outputs/", "error", "job", "score"]
    summary["summary_failure"] = redact_labelled_secrets(truncate_middle(str(reason or "unknown"), 800))
    return summary


def protected_head_end(messages) -> int:
    return len(messages) if len(messages) <= 2 else 2


def tool_call_ids(message) -> list:
    if message.get("type") == "function_call" and message.get("call_id"):
        return [message["call_id"]]
    return []


def find_parent_tool_call(messages, tool_call_id, lower_bound):
    for index in range(len(messages) - 1, lower_bound - 1, -1):
        if tool_call_id in tool_call_ids(messages[index]):
            return index
    return None


def include_preceding_response_context(messages, tail_start, head_end) -> int:
    while tail_start > head_end and messages[tail_start - 1].get("type") in {"reasoning", "function_call"}:
        tail_start -= 1
    return tail_start


def align_tail_start_for_tool_groups(messages, tail_start, head_end) -> int:
    while tail_start < len(messages):
        tail_start = include_preceding_response_context(messages, tail_start, head_end)
        current = messages[tail_start]
        if current.get("type") != "function_call_output":
            break
        parent = find_parent_tool_call(messages[:tail_start], current.get("call_id"), head_end)
        if parent is None or parent == tail_start:
            break
        tail_start = parent
    return include_preceding_response_context(messages, tail_start, head_end)


def find_tail_start(messages, head_end, token_budget) -> int:
    if len(messages) <= head_end:
        return len(messages)
    accumulated = 0
    tail_start = len(messages)
    for index in range(len(messages) - 1, head_end - 1, -1):
        tokens = estimate_message_tokens(messages[index])
        if len(messages) - index >= MIN_TAIL_MESSAGES and accumulated + tokens > token_budget:
            break
        accumulated += tokens
        tail_start = index
    if tail_start <= head_end and len(messages) - head_end > MIN_TAIL_MESSAGES:
        tail_start = len(messages) - MIN_TAIL_MESSAGES
    tail_start = max(head_end + 1, min(tail_start, len(messages)))
    return align_tail_start_for_tool_groups(messages, tail_start, head_end)


# ------------------------------------------------------------------ images
# Formats every provider accepts; anything else PIL reads is sent as PNG.
PASS_THROUGH_IMAGE_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif"}
MAX_IMAGE_EDGE = 2000


def _png_ready(image):
    """``image`` in a mode PNG can store; scientific grey levels are stretched to 8 bits."""

    if image.mode in {"1", "L", "LA", "P", "RGB", "RGBA"}:
        return image
    if image.mode in {"I", "F"} or image.mode.startswith("I;"):
        image = image.convert("F")
        low, high = image.getextrema()
        scale = 255.0 / (high - low) if high > low else 0.0
        return image.point(lambda value: (value - low) * scale).convert("L")
    return image.convert("RGBA" if "A" in image.getbands() else "RGB")


def image_data_url(path):
    """The image at ``path`` as a data URL the model providers accept, or None
    if PIL cannot read it. PNG, JPEG, WebP, and GIF pass through unchanged;
    other formats become PNG; the long edge is scaled down to MAX_IMAGE_EDGE."""

    try:
        path = Path(path)
        if not path.is_file():
            return None
        with Image.open(path) as image:
            image.load()
            mime_type = PASS_THROUGH_IMAGE_TYPES.get(image.format)
            if mime_type is not None and max(image.size) <= MAX_IMAGE_EDGE:
                data = path.read_bytes()
            else:
                picture = _png_ready(image)
                if max(picture.size) > MAX_IMAGE_EDGE:
                    picture = picture.copy()
                    picture.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                picture.save(buffer, format="PNG")
                mime_type, data = "image/png", buffer.getvalue()
        return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
    except Exception:
        return None


# ------------------------------------------------------------ agent bindings
class RecursiveAgent:
    """Run a sub-agent on one bounded task and return its final report as text.

    rlm(task): task is a string, or a list of {"role": "user"|"assistant", "content": ...}
    messages. The sub-agent shares this Python namespace (variables, files, and
    functions) but starts with a fresh conversation: give it everything it
    needs in the task. It blocks until the sub-agent finishes. Depth, call, and
    model-turn limits per user message apply; a call over a limit raises.

    rlm.calls(limit=20) lists this session's sub-agent calls (id, status, depth,
    final output). rlm.history(call_id, include_descendants=False) returns the
    exact stored trace of one call.
    """

    def __init__(self, harness):
        self.__name__ = "rlm"
        self.__qualname__ = "rlm"
        self._harness = harness

    def __call__(self, task):
        return self._harness._run_child_call(task)

    def calls(self, limit=20, root_turn_id=None):
        """List this session's sub-agent calls, newest last."""

        harness = self._harness
        limit = int(limit)
        if limit <= 0:
            return []
        rows = harness.store.list_recursive_calls(harness.session_id, root_turn_item_id=root_turn_id)
        return [harness._redact(vars(row)) for row in rows[-limit:]]

    def history(self, call_id, include_descendants=False):
        """The exact stored trace of one sub-agent call."""

        harness = self._harness
        call_id = int(call_id)
        if harness.store.get_recursive_call(call_id).session_id != harness.session_id:
            raise RLMUsageError(f"Sub-agent call {call_id} belongs to another session.")
        rows = harness.store.list_recursive_items(call_id, include_descendants=bool(include_descendants))
        return [copy.deepcopy(row.payload) for row in rows]


class EnvironmentHooks:
    """What the modeling environment calls back into (contract section 2.2)."""

    def __init__(self, harness, secrets):
        self._harness = harness
        self.secrets = MappingProxyType(dict(secrets))

    def step_started(self, name, arguments):
        return self._harness._step_started(name, arguments)

    def step_finished(self, step_id, text, images=(), ok=True):
        self._harness._step_finished(step_id, text, images, ok)

    def get_state(self, key, default=None):
        return self._harness._get_state(key, default)

    def set_state(self, key, value):
        self._harness._set_state(key, value)

    def app_request(self, kind, payload, timeout=30.0):
        return self._harness._app_request(kind, payload, timeout)


# ------------------------------------------------------------------ harness
class ModelingHarness:
    """One modeling session: the namespace, the transcript, and the model loop."""

    def __init__(self, *, client, model: str, store, session_id: str, root: Path,
                 workspace: Path, emit=None, before_model_request=None, secrets=None,
                 limits: Limits | None = None, environment_factory=None,
                 instructions: str | None = None, child_overlay: str | None = None,
                 context_window: int | None = None, max_images_per_call: int = MAX_IMAGES_PER_CALL,
                 app_requests=None):
        self.client = client
        self.model = model
        self.store = store
        self.session_id = session_id
        self.root = Path(root).resolve()
        self.workspace = Path(workspace).resolve()
        self.emit_callback = emit
        self.before_model_request = before_model_request
        # (kind, payload, timeout) -> the app's reply; None outside the app.
        self.app_requests = app_requests
        self.secrets = dict(secrets or {})
        self.sensitive_values: list[str] = []
        self.guessed_sensitive_values: list[str] = []
        for value in self.secrets.values():
            self.register_sensitive_value(value)
        for name, value in os.environ.items():
            if is_secret_field_name(name) and value and value not in self.guessed_sensitive_values:
                self.guessed_sensitive_values.append(value)

        if environment_factory is None:
            import modeling_env

            environment_factory = modeling_env.build_environment
        if instructions is None or child_overlay is None:
            import prompts

            instructions = prompts.SYSTEM_PROMPT if instructions is None else instructions
            child_overlay = prompts.CHILD_OVERLAY if child_overlay is None else child_overlay

        session = store.get_session(session_id)
        self.reasoning = copy.deepcopy(session.reasoning) if isinstance(session.reasoning, dict) else None
        self.limits = limits if limits is not None else Limits(**session.recursion_config)
        compact = dict(session.compact_config or {})
        self.compaction_enabled = bool(compact.get("enabled", CONTEXT_COMPACTION_ENABLED))
        self.context_window = int(context_window or compact.get("context_window") or CONTEXT_WINDOW)
        self.compaction_threshold = float(compact.get("threshold", CONTEXT_COMPACTION_THRESHOLD))
        self.compaction_target_ratio = float(compact.get("target_ratio", CONTEXT_COMPACTION_TARGET_RATIO))
        self.compact_model = compact.get("compact_model", COMPACT_MODEL) or None
        self.compact_max_tokens = int(compact.get("max_output_tokens", COMPACT_MAX_TOKENS))
        self.compact_reasoning_effort = str(compact.get("reasoning_effort", COMPACT_REASONING_EFFORT) or "").strip()
        self.max_images_per_call = max(0, int(max_images_per_call))
        self.max_turns = int(os.environ.get("MODELING_MAX_TURNS", DEFAULT_MAX_TURNS))
        self.instructions = self._instructions_with_paths(instructions)
        self.child_instructions = f"{self.instructions}\n\n{str(child_overlay).strip()}"

        self.full_history: list = []
        self.active_messages: list = []
        self.active_item_ids: list = []
        self.last_summary_item_id: int | None = None
        self.last_summary: dict | None = None
        self.compactions: list = []
        self.env_state: dict = {}
        self.open_events: dict[str, tuple[str, str | None]] = {}
        self.steps: dict[str, tuple[str, str | None, ToolInvocation | None]] = {}
        self.tool_stack: list[ToolInvocation] = []
        self.turn_calls = 0
        self.turn_child_model_turns = 0
        self.root_turn_item_id: int | None = None
        self.code_files: list[str] = []
        self.interrupted_partial: dict | None = None
        self.stop_requested = False
        self.closed = False

        self.rlm = RecursiveAgent(self)
        self.hooks = EnvironmentHooks(self, self.secrets)
        self.bindings = {
            "rlm": self.rlm,
            "memory_search": self.memory_search,
            "conversation_history": self.conversation_history,
        }
        # The stored state is loaded first: the environment may read or write
        # it while it is built.
        snapshot = store.load_snapshot(session_id)
        self._load_snapshot(snapshot)
        self.namespace = environment_factory(
            root=self.root, workspace=self.workspace, hooks=self.hooks, extra=dict(self.bindings)
        )
        self.namespace.update(self.bindings)
        if snapshot.conversation_items:
            self._resume()

    # ------------------------------------------------------ namespace functions
    def memory_search(self, term, limit=20):
        """Search the full transcript of this session, including turns compacted out of context.

        Returns up to ``limit`` matches as {"index", "role", "excerpt"}; read one
        exactly with conversation_history(index, index + 1).
        """

        term = str(term or "").lower()
        limit = int(limit)
        rows = []
        for index, message in enumerate(self.full_history):
            text = " ".join(message_search_text(message).split())
            position = text.lower().find(term) if term else 0
            if position < 0:
                continue
            start = max(0, position - 200)
            excerpt = ("..." if start else "") + text[start: position + len(term) + 300]
            if position + len(term) + 300 < len(text):
                excerpt += "..."
            rows.append({"index": index, "role": message.get("role") or message.get("type"), "excerpt": excerpt})
            if len(rows) >= limit:
                break
        return rows

    def conversation_history(self, start=0, end=None):
        """Exact transcript items of this session from ``start`` to ``end`` (a list slice).

        The transcript includes turns compacted out of the model context. Items
        can be large (images, long outputs): read a few at a time.
        """

        return copy.deepcopy(self.full_history[start:end])

    # --------------------------------------------------------------- public
    def register_sensitive_value(self, value) -> None:
        """Redact ``value`` everywhere from now on (as a substring once it has 6 characters)."""

        value = str(value or "")
        if value and value not in self.sensitive_values:
            self.sensitive_values.append(value)

    def run_turn(self, content: str) -> TurnResult:
        """Run the agent on one user message until it answers, is stopped, or fails."""

        if self.closed:
            raise RuntimeError("This harness is closed.")
        self.turn_calls = 0
        self.turn_child_model_turns = 0
        self.stop_requested = False
        previous_handler = self._install_stop_handler()
        try:
            return self._run_turn(content)
        finally:
            self._restore_stop_handler(previous_handler)

    def _run_turn(self, content):
        try:
            self._repair_unmatched_calls()
            self.store.set_status(self.session_id, "running")
            message = {"role": "user", "content": str(content)}
            if not self.full_history:
                ids = self._append_root([{"role": "developer", "content": self.instructions}, message], "bootstrap")
            else:
                ids = self._append_root([message], "resume")
            self.root_turn_item_id = ids[-1]
            text = self._run_root()
            self.store.set_status(self.session_id, "completed")
            return TurnResult("completed", text)
        except KeyboardInterrupt:
            message = "Stopped by the user."
            self._settle("interrupted", message)
            return TurnResult("interrupted", message)
        except Exception as exc:
            if isinstance(exc, TurnLimitReached):
                message = str(exc)
            else:
                message = self._redact_text(truncate_middle(f"{type(exc).__name__}: {exc}", 2000))
                print(self._redact_text(traceback.format_exc()), file=sys.stderr, flush=True)
            self._settle("error", message)
            return TurnResult("error", message, self._redact_exception(exc))
        except BaseException as exc:
            # Last resort for other BaseExceptions (for example
            # asyncio.CancelledError raised outside agent code).
            message = self._redact_text(truncate_middle(f"{type(exc).__name__}: {exc}", 2000))
            print(self._redact_text(traceback.format_exc()), file=sys.stderr, flush=True)
            self._settle("error", message)
            return TurnResult("error", message, self._redact_exception(exc))

    def _redact_exception(self, exc):
        """``exc`` itself, with secrets removed from its message, args, and body,
        so callers can keep reading its class, status_code, and retryable."""

        try:
            exc.args = tuple(self._redact(arg) if isinstance(arg, (str, dict, list, tuple)) else arg
                             for arg in exc.args)
        except Exception:
            pass
        for name in ("message", "body"):
            value = getattr(exc, name, None)
            if isinstance(value, (str, dict, list)):
                try:
                    setattr(exc, name, self._redact(value))
                except Exception:
                    pass
        return exc

    def close(self) -> None:
        """Release the harness. The store stays open; it belongs to the caller."""

        self.closed = True
        self.tool_stack.clear()
        self.steps.clear()
        for filename in self.code_files:
            linecache.cache.pop(filename, None)
        self.code_files.clear()

    # ------------------------------------------------------------------ Stop
    def _install_stop_handler(self):
        """Handle SIGINT for one turn: remember the Stop, then raise KeyboardInterrupt.

        The flag makes the Stop stick when agent code swallows the exception
        with a bare ``except:``; it is checked after each run_code, after each
        environment step, and before each model request. If the caller has
        SIGINT ignored, it stays ignored and Stop is off for the turn. Returns
        the handler to restore, or None when nothing was installed.
        """

        if threading.current_thread() is not threading.main_thread():
            return None
        try:
            previous = signal.getsignal(signal.SIGINT)
            if previous is None or previous == signal.SIG_IGN:
                return None
            signal.signal(signal.SIGINT, self._on_stop_signal)
        except (ValueError, OSError):
            return None
        return previous

    def _restore_stop_handler(self, previous):
        if previous is None:
            return
        try:
            signal.signal(signal.SIGINT, previous)
        except (ValueError, OSError):
            pass

    def _on_stop_signal(self, signum, frame):
        self.stop_requested = True
        raise KeyboardInterrupt

    def _check_stop(self):
        if self.stop_requested:
            raise KeyboardInterrupt

    # ------------------------------------------------------------- redaction
    def _redact(self, value):
        return redact_value(value, self.sensitive_values, guessed=self.guessed_sensitive_values)

    def _redact_text(self, text):
        return redact_text(text, self.sensitive_values, self.guessed_sensitive_values)

    # ---------------------------------------------------------------- events
    def _emit(self, event, **payload):
        payload = {key: value for key, value in payload.items() if not (key == "parent" and value is None)}
        payload = self._redact(payload)
        if event == "tool_call":
            self.open_events[payload["call_id"]] = (payload.get("name"), payload.get("parent"))
        if self.emit_callback is not None:
            try:
                self.emit_callback(event, **payload)
            except Exception as exc:
                print(f"[modeling-harness] emit failed for {event}: {exc}", file=sys.stderr, flush=True)
        # A Stop inside the callback leaves the step open, so the cleanup closes it.
        if event == "tool_output":
            self.open_events.pop(payload["call_id"], None)

    def _emit_tool_call(self, name, call_id, arguments, parent):
        self._emit("tool_call", name=name, call_id=call_id, arguments=arguments, parent=parent)

    def _emit_tool_output(self, name, call_id, text, images, ok, parent):
        if call_id not in self.open_events:
            return
        self._emit(
            "tool_output", name=name, call_id=call_id, text=str(text or ""), images=list(images or []),
            ok=bool(ok), parent=parent,
        )

    def _close_events_after(self, call_id, text):
        """Close tool_call events opened after ``call_id``, innermost first."""

        keys = list(self.open_events)
        if call_id not in keys:
            return
        for later in reversed(keys[keys.index(call_id) + 1:]):
            name, parent = self.open_events[later]
            self._emit_tool_output(name, later, text, [], False, parent)

    def _close_all_events(self, text):
        for call_id in reversed(list(self.open_events)):
            name, parent = self.open_events[call_id]
            self._emit_tool_output(name, call_id, text, [], False, parent)

    def _record_response_events(self, output_items, parent):
        for item in output_items:
            if item.get("type") == "reasoning":
                text = reasoning_text(item)
                if text.strip():
                    self._emit("reasoning", text=text, parent=parent)
            elif item.get("type") == "message" and item.get("role") == "assistant":
                text = message_text(item)
                if text.strip():
                    self._emit("answer", text=text, parent=parent)

    # ----------------------------------------------------------- environment
    def _step_started(self, name, arguments):
        step_id = f"step_{uuid.uuid4().hex}"
        invocation = self.tool_stack[-1] if self.tool_stack else None
        parent = invocation.call_id if invocation is not None else None
        try:
            safe_arguments = json.loads(json.dumps(dict(arguments or {}), default=str))
        except (TypeError, ValueError):
            safe_arguments = {"arguments": str(arguments)}
        self.steps[step_id] = (str(name), parent, invocation)
        self._emit_tool_call(str(name), step_id, safe_arguments, parent)
        self._check_stop()
        return step_id

    def _step_finished(self, step_id, text, images=(), ok=True):
        record = self.steps.pop(step_id, None)
        if record is None:
            return
        name, parent, invocation = record
        paths = []
        urls = []
        for image in images or ():
            path = Path(image)
            if not path.is_absolute():
                path = self.workspace / path
            url = image_data_url(path)
            if url is None:
                continue
            paths.append(str(path))
            urls.append(url)
        if invocation is not None:
            # A function may write the same file name again with a new picture,
            # so the bytes are read now and duplicates are found by content.
            seen = {url for _path, url in invocation.images}
            for path, url in zip(paths, urls):
                if url not in seen:
                    seen.add(url)
                    invocation.images.append((path, url))
        text = str(text or "")
        try:
            # Redact the parsed value, so an escaped secret inside the JSON still matches.
            text = json.dumps(self._redact(json.loads(text)), ensure_ascii=False)
        except ValueError:
            text = self._redact_text(text)
        self._emit_tool_output(name, step_id, truncate_middle(text, STEP_TEXT_MAX_CHARS), urls, ok, parent)
        self._check_stop()

    def _app_request(self, kind, payload, timeout):
        import modeling_env

        if self.app_requests is None:
            raise modeling_env.ToolError(modeling_env.APP_MISSING)
        return self.app_requests(str(kind), self._redact(dict(payload or {})), float(timeout))

    def _get_state(self, key, default=None):
        return copy.deepcopy(self.env_state.get(str(key), default))

    def _set_state(self, key, value):
        json.dumps(value, allow_nan=False)
        self.env_state[str(key)] = copy.deepcopy(value)
        self._checkpoint()

    # ------------------------------------------------------------ persistence
    def _durable_state(self):
        return {"env": self._redact(self.env_state)}

    def _load_snapshot(self, snapshot):
        self.full_history = copy.deepcopy(snapshot.full_history)
        self.active_messages = copy.deepcopy(snapshot.active_messages)
        checkpoint = snapshot.checkpoint
        self.active_item_ids = list(checkpoint.active_item_ids) if checkpoint is not None else []
        self.last_summary_item_id = checkpoint.last_summary_item_id if checkpoint is not None else None
        state = checkpoint.durable_state if checkpoint is not None else {}
        self.env_state = copy.deepcopy((state or {}).get("env") or {})
        self.last_summary = (
            compaction_summary_from_message(snapshot.last_summary) if snapshot.last_summary is not None else None
        )
        self.compactions = []
        for record in snapshot.compactions:
            entry = copy.deepcopy(record.metrics) if isinstance(record.metrics, dict) else {}
            entry.update({"reason": record.reason, "ordinal": record.ordinal})
            self.compactions.append(entry)

    def _append_root(self, items, origin):
        items = self._redact(list(items))
        new_ids, _checkpoint = self.store.append_items_and_checkpoint(
            self.session_id,
            origin,
            items,
            active_item_ids=list(self.active_item_ids),
            last_summary_item_id=self.last_summary_item_id,
            durable_state=self._durable_state(),
        )
        self.active_item_ids = self.active_item_ids + list(new_ids)
        self.active_messages.extend(copy.deepcopy(items))
        self.full_history.extend(copy.deepcopy(items))
        return list(new_ids)

    def _checkpoint(self):
        self.store.save_checkpoint(
            self.session_id,
            list(self.active_item_ids),
            last_summary_item_id=self.last_summary_item_id,
            durable_state=self._durable_state(),
        )

    def _resume(self):
        recovered = self.store.recover_incomplete_recursive_calls(
            self.session_id,
            error={
                "type": "process_interrupted",
                "message": "The process stopped before this sub-agent finished. It was not resumed or replayed.",
            },
        )
        items = stopped_outputs(
            unmatched_function_calls(self.active_messages),
            error=(
                "The process stopped before this call finished; side effects may have occurred. "
                "Check the workspace files and running jobs before repeating it."
            ),
        )
        items.append(self._resume_note(recovered))
        self._append_root(items, "resume")

    def _resume_note(self, recovered):
        recovered_ids = [int(call.id) for call in recovered]
        text = (
            f"{RESUME_PREFIX}\n"
            "This session was restarted. The transcript and the compacted context were restored, but the "
            "Python variables from earlier run_code calls were lost: the namespace starts again with only the "
            "modeling functions. Files written in the workspace remain, so reload what you need from them. "
            "Jobs started earlier (for example CryoZeta jobs) may have continued or finished while the "
            "session was stopped; check their status before repeating them. Use memory_search(term) and "
            "conversation_history(start, end) to look up earlier details."
        )
        if recovered_ids:
            text += (
                "\nThese unfinished sub-agent calls were marked interrupted and were not replayed: "
                f"{recovered_ids}. Read their traces with rlm.history(call_id) before delegating again."
            )
        return {"role": "developer", "content": text}

    def _repair_unmatched_calls(self):
        pending = unmatched_function_calls(self.active_messages)
        if pending:
            self._append_root(
                stopped_outputs(
                    pending,
                    error="This call did not finish; side effects may have occurred. Check before repeating it.",
                ),
                "tool",
            )

    @contextlib.contextmanager
    def _shielded(self):
        """Ignore further Stop signals while cleaning up after one."""

        if threading.current_thread() is not threading.main_thread():
            yield
            return
        try:
            previous = signal.getsignal(signal.SIGINT)
            if previous is None:
                raise ValueError("SIGINT handler not set from Python")
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except (ValueError, OSError):
            yield
            return
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)

    def _settle(self, status, message):
        """Leave the store and the events consistent after a Stop or an error."""

        for _attempt in range(3):
            try:
                with self._shielded():
                    self._settle_once(status, message)
                return
            except KeyboardInterrupt:
                continue
            except Exception as exc:
                print(
                    self._redact_text(f"[modeling-harness] cleanup failed: {exc}\n{traceback.format_exc()}"),
                    file=sys.stderr,
                    flush=True,
                )
                return

    def _settle_once(self, status, message):
        connection = getattr(self.store, "connection", None)
        if connection is not None and connection.in_transaction:
            connection.rollback()
        self.tool_stack.clear()
        self.steps.clear()
        self._close_all_events(message)
        # The store is authoritative: a Stop can land after a commit and
        # before the in-memory copy was updated.
        self._load_snapshot(self.store.load_snapshot(self.session_id))
        self.store.recover_incomplete_recursive_calls(
            self.session_id, error={"type": status, "message": message}
        )
        pending = unmatched_function_calls(self.active_messages)
        if pending:
            if status == "interrupted":
                outputs = stopped_outputs(
                    pending,
                    error="Stopped by the user while this call ran; side effects may have occurred. "
                    "Check files and running jobs before repeating it.",
                )
            else:
                outputs = failed_outputs(
                    pending, 0, RuntimeError(message), self.sensitive_values, self.guessed_sensitive_values
                )
            self._append_root(outputs, "tool")
        self.store.set_status(self.session_id, status, last_error=message)

    # ------------------------------------------------------------ model calls
    def _instructions_with_paths(self, text):
        return (
            f"{str(text).rstrip()}\n\n"
            f"Agent root directory: {self.root}\n"
            f"Project workspace: {self.workspace}\n"
            "Python code runs with the project workspace as its working directory, so relative paths "
            "resolve against it. Read inputs from and write every artifact into that workspace, using "
            "paths such as 'outputs/daq' and 'outputs/render.png'."
        )

    def _agent_request(self, messages):
        request = {"model": self.model, "input": messages, "tools": TOOLS, "parallel_tool_calls": False}
        if self.reasoning:
            reasoning = copy.deepcopy(self.reasoning)
            client_effort = getattr(self.client, "reasoning_effort", None)
            if "effort" not in reasoning and client_effort:
                reasoning["effort"] = client_effort
            request["reasoning"] = reasoning
        return request

    def _create(self, request, parent):
        request = dict(request)
        if "input" in request:
            request["input"] = self._redact(request["input"])
        self._check_stop()
        if self.before_model_request is not None:
            self.before_model_request()
        self._check_stop()
        response = self.client.create(**request)
        record = llm_client.usage_record(
            getattr(response, "usage", None), getattr(response, "model", None) or request.get("model")
        )
        if record is not None:
            self._emit("usage", **record, parent=parent)
        return response

    def _summary_request(self, turns, previous_summary, *, branch_call_id=None):
        return {
            "model": self.compact_model or self.model,
            "input": [
                {"role": "developer", "content": "Summarize earlier agent turns as one schema-valid JSON checkpoint."},
                {
                    "role": "user",
                    "content": build_summary_prompt(turns, previous_summary, branch_call_id=branch_call_id),
                },
            ],
            "max_output_tokens": self.compact_max_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": COMPACTION_SCHEMA_VERSION,
                    "description": "Durable cryo-EM modeling state for continuing after context compaction.",
                    "schema": COMPACTION_JSON_SCHEMA,
                    "strict": True,
                }
            },
        }

    def _request_compaction_summary(self, send, request, label):
        """Structured output first, then prompt-only; a reply cut off at
        max_output_tokens is retried with a larger budget up to the ceiling."""

        if self.compact_reasoning_effort:
            request["reasoning"] = {"effort": self.compact_reasoning_effort}
        fallback = copy.deepcopy(request)
        fallback.pop("text", None)
        last_error = None
        last_raw = None
        for attempt in (copy.deepcopy(request), fallback):
            try:
                while True:
                    response = send(attempt)
                    content = response_text(response)
                    last_raw = content
                    if not compaction_output_truncated(response):
                        break
                    budget = int(attempt.get("max_output_tokens") or self.compact_max_tokens)
                    if budget >= COMPACT_MAX_TOKENS_CEILING:
                        raise RuntimeError(f"{label} stopped at max_output_tokens={budget} before finishing.")
                    attempt["max_output_tokens"] = min(budget * 2, COMPACT_MAX_TOKENS_CEILING)
                if not content.strip():
                    raise RuntimeError(f"{label} returned empty content.")
                return validate_compaction_summary(json.loads(content))
            except (RLMBudgetExceeded, KeyboardInterrupt):
                raise
            except Exception as exc:
                last_error = exc
        raise CompactionSummaryError(
            f"{label} failed structured and prompt-only attempts: {last_error}", raw_output=last_raw
        ) from last_error

    def _summary_message(self, summary, branch_call_id=None):
        if branch_call_id is None:
            note = (
                "Earlier turns were compacted into the checkpoint below. Use it as reference only. The latest "
                "user message after it is the active request; image messages are tool results, not new requests. "
                "The full exact transcript is still reachable from run_code: find turns with memory_search(term) "
                "and read them with conversation_history(start, end)."
            )
        else:
            note = (
                "Earlier turns of this sub-agent were compacted into the checkpoint below. Use it as reference "
                "only. The latest user message after it remains the active task. The exact trace is still "
                f"reachable from run_code with rlm.history({branch_call_id})."
            )
        body = json.dumps(validate_compaction_summary(summary), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return {"role": "developer", "content": f"{COMPACTION_SUMMARY_PREFIX}\n{note}\n\n{body}"}

    def _kept_after_compaction(self, item):
        # Claude binds each thinking block to the conversation before it; a
        # kept turn's thinking no longer matches after a summary.
        return getattr(self.client, "provider", None) != "anthropic" or item.get("type") != "reasoning"

    def _threshold_tokens(self):
        return int(self.context_window * self.compaction_threshold)

    def _tail_budget(self):
        return max(1000, int(self._threshold_tokens() * self.compaction_target_ratio))

    def _plan_compaction(self, messages, force, *, head_count=None, pinned=None):
        """(head_end, tail_start, turns, pinned) for a compaction, or None.

        ``pinned`` is the index of the current user message; when it falls in
        the compacted range it is kept verbatim right after the summary.
        """

        if not messages or (not force and not self.compaction_enabled):
            return None
        if not force and estimate_messages_tokens(messages) < self._threshold_tokens():
            return None
        head_end = protected_head_end(messages) if head_count is None else min(head_count, len(messages))
        tail_start = find_tail_start(messages, head_end, self._tail_budget())
        if tail_start <= head_end or tail_start >= len(messages):
            return None
        if pinned is not None and not head_end <= pinned < tail_start:
            pinned = None
        turns = [
            message for index, message in enumerate(messages[head_end:tail_start], head_end)
            if index != pinned and not is_compaction_summary_message(message)
        ]
        if not turns:
            return None
        return head_end, tail_start, turns, pinned

    def _summarize(self, turns, previous, send, label, branch_call_id=None):
        try:
            summary = self._request_compaction_summary(
                send, self._summary_request(turns, previous, branch_call_id=branch_call_id), label
            )
        except (RLMBudgetExceeded, KeyboardInterrupt):
            raise
        except Exception as exc:
            summary = build_fallback_summary(turns, exc, previous, branch_call_id=branch_call_id)
        try:
            summary = normalize_compaction_summary(summary)
        except Exception as exc:
            summary = build_fallback_summary(turns, exc, previous, branch_call_id=branch_call_id)
        return self._redact(summary)

    # ------------------------------------------------------------ root frame
    def _compact_root(self, force=False, reason="threshold"):
        messages = self.active_messages
        pinned = None
        if self.root_turn_item_id in self.active_item_ids:
            pinned = self.active_item_ids.index(self.root_turn_item_id)
        plan = self._plan_compaction(messages, force, pinned=pinned)
        if plan is None:
            return False
        head_end, tail_start, turns, pinned = plan
        before_tokens = estimate_messages_tokens(messages)
        summary = self._summarize(
            turns, self.last_summary, lambda attempt: self._create(attempt, None), "Compaction summary"
        )
        summary_message = self._redact(self._summary_message(summary))
        tail = [index for index in range(tail_start, len(messages)) if self._kept_after_compaction(messages[index])]
        if pinned is not None:
            tail.insert(0, pinned)
        compacted = copy.deepcopy(messages[:head_end]) + [summary_message] + [copy.deepcopy(messages[i]) for i in tail]
        record = {
            "timestamp": time.time(),
            "reason": reason,
            "before_messages": len(messages),
            "after_messages": len(compacted),
            "compacted_messages": len(turns),
            "before_tokens_estimate": before_tokens,
            "after_tokens_estimate": estimate_messages_tokens(compacted),
            "head_messages": head_end,
            "tail_messages": len(tail),
        }
        before_ids = list(self.active_item_ids)
        if len(before_ids) != len(messages):
            raise RuntimeError("Stored active item ids are not aligned with the active messages.")
        retained_ids = before_ids[:head_end] + [before_ids[index] for index in tail]
        summary_item_id, _checkpoint, _compaction, after_ids = self.store.append_compaction_and_checkpoint(
            self.session_id,
            summary_message,
            reason=reason,
            before_active_item_ids=before_ids,
            retained_active_item_ids=retained_ids,
            summary_position=head_end,
            metrics=record,
            durable_state=self._durable_state(),
        )
        self.active_item_ids = list(after_ids)
        self.last_summary_item_id = summary_item_id
        self.full_history.append(copy.deepcopy(summary_message))
        self.compactions.append(record)
        self.last_summary = summary
        self.active_messages = compacted
        return True

    def _root_request(self):
        retried = False
        while True:
            try:
                return self._create(self._agent_request(self.active_messages), None)
            except Exception as exc:
                if not self.compaction_enabled or retried or not is_context_window_error(exc):
                    raise
                before = estimate_messages_tokens(self.active_messages)
                if not self._compact_root(force=True, reason="context_window_error"):
                    raise
                if estimate_messages_tokens(self.active_messages) >= before:
                    raise
                retried = True

    def _run_root(self):
        frame = AgentFrame(kind="root", messages=self.active_messages, root_turn_item_id=self.root_turn_item_id)
        requests = 0
        while True:
            self._compact_root()
            if requests >= self.max_turns:
                raise TurnLimitReached(
                    f"The agent made {self.max_turns} model requests for this message, the limit set by "
                    "MODELING_MAX_TURNS, and stopped. Send a message to let it continue.",
                    limit=self.max_turns,
                )
            requests += 1
            response = self._root_request()
            # The code runs as the model wrote it; only the stored, sent, and
            # emitted copies are redacted.
            raw_items = response_output_items(response)
            output_items = self._redact(raw_items)
            new_ids = self._append_root(output_items, "model")
            self._record_response_events(output_items, None)
            tool_calls = function_call_items(raw_items)
            if not tool_calls:
                return self._redact_text(response_text(response))
            frame.messages = self.active_messages
            self._run_tools(
                frame,
                tool_calls,
                output_item_id_map(raw_items, new_ids),
                lambda items: self._append_root(items, "tool"),
            )

    # ------------------------------------------------------------- tool calls
    def _run_tools(self, frame, tool_calls, item_ids, persist):
        for index, call in enumerate(tool_calls):
            frame.tool_calls += 1
            try:
                items = self._execute_tool(frame, call, item_ids.get(call_id_of(call)))
            except KeyboardInterrupt:
                partial = None if self.interrupted_partial is None else self._redact(self.interrupted_partial)
                with self._shielded():
                    persist(
                        stopped_outputs(
                            tool_calls,
                            index,
                            error="Stopped by the user while this call ran; side effects may have occurred. "
                            "Check files and running jobs before repeating it.",
                            partial=partial,
                        )
                    )
                raise
            except Exception as exc:
                persist(
                    failed_outputs(tool_calls, index, exc, self.sensitive_values, self.guessed_sensitive_values)
                )
                break
            persist(items)

    def _execute_tool(self, frame, call, item_id):
        name = str(call.get("name") or "unknown")
        call_id = call_id_of(call)
        raw = call.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (TypeError, ValueError) as exc:
            args = None
            parse_error = str(exc)
        self._emit_tool_call(name, call_id, args if args is not None else {"arguments": str(raw)}, frame.event_parent)
        invocation = ToolInvocation(frame=frame, call_id=call_id, name=name, item_id=item_id)
        self.tool_stack.append(invocation)
        self.interrupted_partial = None
        text = "This call did not finish."
        ok = False
        event_images = []
        try:
            extra = []
            if args is None:
                result = {"ok": False, "error": f"Invalid tool arguments JSON: {parse_error}"}
            elif name == "run_code":
                result = self._run_python(str(args.get("code") or ""), invocation)
                extra = self._image_messages(invocation)
            elif name == "view_image":
                result, extra, event_images = self._view_image(args.get("image_path"), args.get("prompt") or "")
            else:
                result = {"ok": False, "error": f"Unknown tool: {name}"}
            result = self._redact(result)
            extra = self._redact(extra)
            text = json.dumps(result, ensure_ascii=False)
            ok = bool(result.get("ok"))
            return [{"type": "function_call_output", "call_id": call_id, "output": text}, *extra]
        except KeyboardInterrupt:
            self.interrupted_partial = invocation.partial
            text = "Stopped by the user."
            raise
        except BaseException as exc:
            text = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if self.tool_stack and self.tool_stack[-1] is invocation:
                self.tool_stack.pop()
            self._close_events_after(call_id, "This step did not finish.")
            self._emit_tool_output(name, call_id, text, event_images, ok, frame.event_parent)

    def _run_python(self, code, invocation):
        os.chdir(self.workspace)
        stdout = io.StringIO()
        stderr = io.StringIO()
        filename = f"<run_code {invocation.call_id}>"
        linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
        self.code_files.append(filename)
        while len(self.code_files) > 200:
            linecache.cache.pop(self.code_files.pop(0), None)
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(code, filename, "exec"), self.namespace)
            result = {"ok": True, "stdout": stdout.getvalue(), "stderr": stderr.getvalue()}
        except KeyboardInterrupt:
            invocation.partial = {"stdout": stdout.getvalue(), "stderr": stderr.getvalue()}
            raise
        except BaseException:
            # Any other exception from agent code, SystemExit and
            # asyncio.CancelledError included, is reported to the model.
            result = {
                "ok": False,
                "stdout": stdout.getvalue(),
                "stderr": stderr.getvalue(),
                "traceback": traceback.format_exc(),
            }
        finally:
            # Agent code may shadow or delete these names; they stay harness-owned.
            self.namespace.update(self.bindings)
        if self.stop_requested:
            # Agent code swallowed the Stop.
            invocation.partial = {"stdout": stdout.getvalue(), "stderr": stderr.getvalue()}
            raise KeyboardInterrupt
        return self._clip_output(result)

    def _clip_output(self, result):
        """Keep run_code text small enough for the model context; the full
        text of the latest call stays in ``last_tool_output``."""

        self.namespace["last_tool_output"] = {
            key: result[key] for key in ("stdout", "stderr", "traceback") if key in result
        }
        clipped = []
        for key in ("stdout", "stderr", "traceback"):
            text = result.get(key)
            if isinstance(text, str) and len(text) > TOOL_OUTPUT_MAX_CHARS:
                result[key] = clip_text(text, key)
                clipped.append(key)
        if clipped:
            result["output_clipped"] = clipped
        return result

    def _image_messages(self, invocation):
        images = invocation.images
        if not images:
            return []
        shown = images[: self.max_images_per_call]
        left_out = [path for path, _url in images[self.max_images_per_call:]]
        text = f"Images attached by run_code call {invocation.call_id}: {len(shown)} of {len(images)} shown."
        if left_out:
            text += (
                f" {len(left_out)} image(s) were left out (at most {self.max_images_per_call} per call); "
                "open them with view_image if you need them (a file written again since shows its latest "
                "content): " + ", ".join(left_out)
            )
        content = [{"type": "input_text", "text": text}]
        for _path, url in shown:
            content.append({"type": "input_image", "image_url": url, "detail": "auto"})
        return [{"role": "user", "content": content}]

    def _view_image(self, image_path, prompt=""):
        if not image_path:
            return {"ok": False, "error": "image_path is required."}, [], []
        path = Path(str(image_path)).expanduser()
        if not path.is_absolute():
            path = self.workspace / path
        if not path.is_file():
            return {"ok": False, "error": f"Image not found: {path}"}, [], []
        url = image_data_url(path)
        if url is None:
            return {"ok": False, "error": f"Not a readable image file: {path}"}, [], []
        mime_type = url[5:].split(";", 1)[0]
        text = prompt or f"Image loaded from {path}. Inspect it and use it in your next response."
        message = {
            "role": "user",
            "content": [
                {"type": "input_text", "text": text},
                {"type": "input_image", "image_url": url, "detail": "auto"},
            ],
        }
        result = {
            "ok": True,
            "path": str(path),
            "mime_type": mime_type,
            "bytes": path.stat().st_size,
            "message": "Image added to the conversation.",
        }
        return result, [message], [url]

    # ------------------------------------------------------------ sub-agents
    def _task_messages(self, task):
        if isinstance(task, str):
            if not task.strip():
                raise RLMInputError("rlm task must not be empty.")
            return [{"role": "user", "content": task}], task
        if not isinstance(task, list) or not task:
            raise RLMInputError("rlm task must be a string or a non-empty list of messages.")
        normalized = []
        has_user = False
        for index, message in enumerate(task):
            if not isinstance(message, dict):
                raise RLMInputError(f"rlm message {index} must be a dict.")
            role = message.get("role")
            if role in {"developer", "system"}:
                raise RLMInputError(
                    f"rlm message {index} may not use the {role!r} role; the sub-agent gets the session instructions."
                )
            if role not in {"user", "assistant"}:
                raise RLMInputError(f"rlm message {index} must have role 'user' or 'assistant'.")
            if message.get("type") not in {None, "message"}:
                raise RLMInputError(f"rlm message {index} has unsupported type {message.get('type')!r}.")
            if "content" not in message:
                raise RLMInputError(f"rlm message {index} has no content.")
            has_user = has_user or role == "user"
            normalized.append(copy.deepcopy(message))
        if not has_user:
            raise RLMInputError("rlm messages must include at least one user message.")
        try:
            json.dumps(normalized, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise RLMInputError(f"rlm messages must be JSON-compatible: {exc}") from exc
        text = "\n\n".join(content_search_text(message.get("content")) for message in normalized)
        return normalized, text

    def _run_child_call(self, task):
        invocation = self.tool_stack[-1] if self.tool_stack else None
        if invocation is None or invocation.name != "run_code":
            raise RLMUsageError("rlm can only be called from code run by run_code.")
        parent = invocation.frame
        messages, task_text = self._task_messages(task)
        depth = parent.depth + 1
        if depth > self.limits.max_depth:
            raise RLMBudgetExceeded(f"A sub-agent at depth {depth} would exceed the depth limit of {self.limits.max_depth}.")
        if self.turn_calls >= self.limits.max_calls:
            raise RLMBudgetExceeded(
                f"The limit of {self.limits.max_calls} sub-agent calls for this user message is reached."
            )
        if self.root_turn_item_id is None:
            raise RLMUsageError("The current user message has no stored item.")
        if parent.kind == "root" and invocation.item_id is None:
            raise RLMUsageError("The enclosing run_code call has no stored item.")

        bootstrap = self._redact([{"role": "developer", "content": self.child_instructions}, *messages])
        kwargs = {"invoking_call_id": invocation.call_id, "bootstrap_items": bootstrap,
                  "parent_call_id": parent.recursive_call_id}
        if parent.kind == "root":
            kwargs.update(
                root_turn_item_id=self.root_turn_item_id,
                root_function_call_item_id=invocation.item_id,
                root_function_call_id=invocation.call_id,
            )
        try:
            record = self.store.create_recursive_call(self.session_id, **kwargs)
        except RecursiveLimitError as exc:
            raise RLMBudgetExceeded(self._redact_text(str(exc))) from exc
        self.turn_calls += 1

        step_id = f"rlm_{uuid.uuid4().hex}"
        self._emit_tool_call("rlm", step_id, {"task": task_text}, invocation.call_id)
        frame = AgentFrame(
            kind="child",
            messages=copy.deepcopy(bootstrap),
            depth=record.depth,
            recursive_call_id=record.id,
            parent_recursive_call_id=record.parent_call_id,
            root_turn_item_id=record.root_turn_item_id,
            active_item_ids=list(record.active_item_ids),
            event_parent=step_id,
            head_count=len(bootstrap),
        )
        text = "The sub-agent did not finish."
        ok = False
        try:
            answer = self._run_child(frame)
            text = answer
            ok = True
            return answer
        except KeyboardInterrupt:
            text = "Stopped by the user."
            with self._shielded():
                self._finalize_child(frame, "interrupted", error="KeyboardInterrupt", suppress=True)
            raise
        except RLMBudgetExceeded as exc:
            text = str(exc)
            raise
        except RLMError as exc:
            text = self._redact_text(str(exc))
            self._finalize_child(frame, "failed", error=text, suppress=True)
            raise
        except BaseException as exc:
            # Other failures, asyncio.CancelledError from a provider included,
            # reach agent code as RLMProviderError.
            text = self._redact_text(truncate_middle(f"{type(exc).__name__}: {exc}", 2000))
            self._finalize_child(frame, "failed", error=text, suppress=True)
            raise RLMProviderError(text) from exc
        finally:
            self._close_events_after(step_id, "This step did not finish.")
            self._emit_tool_output("rlm", step_id, text, [], ok, invocation.call_id)

    def _finalize_child(self, frame, status, *, output=None, error=None, suppress=False):
        try:
            return self.store.finalize_recursive_call(
                frame.recursive_call_id,
                final_output=None if output is None else self._redact_text(output),
                metrics={"model_turns": frame.model_turns, "tool_calls": frame.tool_calls, "depth": frame.depth},
                error=None if error is None else self._redact_text(truncate_middle(str(error), 2000)),
                status=status,
            )
        except Exception as exc:
            print(f"[modeling-harness] could not finalize sub-agent {frame.recursive_call_id}: {exc}",
                  file=sys.stderr, flush=True)
            if not suppress:
                raise
            return None

    def _reserve_child_turn(self, frame, purpose, active_item_ids):
        if self.turn_child_model_turns >= self.limits.max_model_turns:
            message = (
                f"The limit of {self.limits.max_model_turns} sub-agent model requests for this user message "
                "is reached."
            )
            self._finalize_child(
                frame,
                "budget_exhausted",
                error={"type": "model_turn_budget_exhausted", "limit": self.limits.max_model_turns},
                suppress=True,
            )
            raise RLMBudgetExceeded(message)
        try:
            turn = self.store.reserve_recursive_model_turn(
                frame.recursive_call_id, purpose=purpose, active_item_ids=list(active_item_ids)
            )
        except RecursiveLimitError as exc:
            # The store marked the branch budget_exhausted in the same transaction.
            raise RLMBudgetExceeded(self._redact_text(str(exc))) from exc
        self.turn_child_model_turns += 1
        frame.model_turns += 1
        return turn

    def _child_request(self, frame, request, *, purpose="agent", active_item_ids=None, preserve=False):
        input_ids = list(frame.active_item_ids if active_item_ids is None else active_item_ids)
        turn = self._reserve_child_turn(frame, purpose, input_ids)
        try:
            response = self._create(request, frame.event_parent)
        except KeyboardInterrupt:
            with self._shielded():
                self.store.fail_recursive_model_turn(
                    turn.id, "KeyboardInterrupt", status="interrupted", metrics={"purpose": purpose}
                )
            raise
        except BaseException as exc:
            self.store.fail_recursive_model_turn(
                turn.id, self._redact_text(truncate_middle(str(exc), 2000)), status="failed",
                metrics={"purpose": purpose},
            )
            raise
        raw_items = response_output_items(response)
        output_items = self._redact(raw_items)
        completed, resulting_ids = self.store.complete_recursive_model_turn(
            turn.id,
            output_items,
            retained_active_item_ids=None if preserve else input_ids,
            preserve_call_active_context=preserve,
            metrics={"purpose": purpose},
        )
        return response, raw_items, output_items, list(completed.response_item_ids), list(resulting_ids), completed

    def _append_child_bundle(self, frame, turn_id, items):
        items = self._redact(list(items))
        item_ids, _checkpoint = self.store.append_recursive_tool_bundle_and_checkpoint(
            frame.recursive_call_id,
            items,
            model_turn_id=turn_id,
            retained_active_item_ids=list(frame.active_item_ids),
            root_active_item_ids=list(self.active_item_ids),
            root_last_summary_item_id=self.last_summary_item_id,
            durable_state=self._durable_state(),
        )
        frame.messages.extend(copy.deepcopy(items))
        frame.active_item_ids.extend(item_ids)
        return item_ids

    def _child_compaction_send(self, frame, request):
        prompt_ids = self.store.append_recursive_trace_items(
            frame.recursive_call_id, self._redact(request["input"]), origin="compaction_prompt"
        )
        response, _raw, _items, _ids, _resulting, _turn = self._child_request(
            frame, copy.deepcopy(request), purpose="compaction", active_item_ids=prompt_ids, preserve=True
        )
        return response

    def _compact_child(self, frame, force=False, reason="threshold"):
        messages = frame.messages
        # The task messages stay verbatim in the head.
        plan = self._plan_compaction(messages, force, head_count=frame.head_count)
        if plan is None:
            return False
        head_end, tail_start, turns, _pinned = plan
        summary = self._summarize(
            turns,
            frame.last_summary,
            lambda attempt: self._child_compaction_send(frame, attempt),
            "Sub-agent compaction",
            branch_call_id=frame.recursive_call_id,
        )
        summary_message = self._redact(self._summary_message(summary, frame.recursive_call_id))
        tail = [index for index in range(tail_start, len(messages)) if self._kept_after_compaction(messages[index])]
        retained_ids = list(frame.active_item_ids[:head_end]) + [frame.active_item_ids[index] for index in tail]
        summary_ids = self.store.append_recursive_tool_bundle(
            frame.recursive_call_id,
            [summary_message],
            retained_active_item_ids=retained_ids,
            new_item_position=head_end,
            origin="compaction",
        )
        frame.messages = (
            copy.deepcopy(messages[:head_end]) + [summary_message] + [copy.deepcopy(messages[i]) for i in tail]
        )
        frame.active_item_ids = retained_ids[:head_end] + list(summary_ids) + retained_ids[head_end:]
        frame.last_summary = summary
        return True

    def _run_child(self, frame):
        while True:
            self._compact_child(frame)
            retried = False
            while True:
                try:
                    response, raw_items, output_items, output_ids, resulting_ids, turn = self._child_request(
                        frame, self._agent_request(frame.messages)
                    )
                    break
                except (RLMBudgetExceeded, KeyboardInterrupt):
                    raise
                except Exception as exc:
                    if not self.compaction_enabled or retried or not is_context_window_error(exc):
                        raise
                    before = estimate_messages_tokens(frame.messages)
                    if not self._compact_child(frame, force=True, reason="context_window_error"):
                        raise
                    if estimate_messages_tokens(frame.messages) >= before:
                        raise
                    retried = True
            frame.messages.extend(copy.deepcopy(output_items))
            frame.active_item_ids = list(resulting_ids)
            self._record_response_events(output_items, frame.event_parent)
            tool_calls = function_call_items(raw_items)
            if not tool_calls:
                answer = self._redact_text(response_text(response))
                self._finalize_child(frame, "completed", output=answer)
                return answer
            turn_id = turn.id
            self._run_tools(
                frame,
                tool_calls,
                output_item_id_map(raw_items, output_ids),
                lambda items: self._append_child_bundle(frame, turn_id, items),
            )

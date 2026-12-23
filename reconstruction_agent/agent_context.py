"""Select messages and persistent IDs together, then validate the replacement summary."""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from llm_client import is_context_window_error, response_text
from session_store import SessionStore

COMPACTION_SUMMARY_PREFIX = "[CONTEXT COMPACTION - REFERENCE ONLY]"
COMPACT_MAX_TOKENS_CEILING = 64000
IMAGE_TOKEN_ESTIMATE = 1600
CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD_TOKENS = 6
MIN_TAIL_MESSAGES = 4

T = TypeVar("T")

CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", "1000000"))
CONTEXT_COMPACTION_THRESHOLD = float(os.getenv("CONTEXT_COMPACTION_THRESHOLD", "0.23"))
CONTEXT_COMPACTION_TARGET_RATIO = float(os.getenv("CONTEXT_COMPACTION_TARGET_RATIO", "0.20"))
COMPACT_MAX_TOKENS = int(os.getenv("COMPACT_MAX_TOKENS", "16000"))
COMPACT_REASONING_EFFORT = os.getenv("COMPACT_REASONING_EFFORT", "low").strip()
TOOL_OUTPUT_MAX_CHARS = int(os.getenv("TOOL_OUTPUT_MAX_CHARS", "60000"))
SUMMARY_INPUT_MAX_CHARS = 240000

# Ordered schema fields shared by both providers and the local validator.
DECISION = dict(decision=str, rationale=str, evidence=list)
SUMMARY_TAIL = dict(failures_and_warnings=dict(description=str, status=str, recovery=str),
                    open_questions=str, next_actions=str, resume_notes=str, memory_search_terms=str)

def as_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)

def content_parts(content, image_label):
    """Text for search or token estimates, without including encoded image data."""
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                yield part
            elif part.get("type") in ("image_url", "input_image", "image"):
                yield image_label
            else:
                yield (part["text"] or "") if "text" in part else as_text(part)
    elif content is not None:
        yield as_text(content)

def estimate_text_tokens(text) -> int:
    return max(1, len(str(text or "")) // CHARS_PER_TOKEN)

def estimate_content_tokens(content) -> int:
    image = object()
    return sum(IMAGE_TOKEN_ESTIMATE if part is image else estimate_text_tokens(part)
               for part in content_parts(content, image))

def base_message_tokens(message: dict) -> int:
    total = MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(f"{message.get('role', '')} {message.get('type', '')}")
    total += estimate_content_tokens(message.get("content"))
    for key in ("name", "arguments", "call_id", "output"):
        if message.get(key):
            total += estimate_text_tokens(message[key])
    return total

def _required_object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

def summary_schema(version: str, arrays: dict) -> dict:
    kinds = {str: {"type": "string"}, list: {"type": "array", "items": {"type": "string"}},
             (str, type(None)): {"type": ["string", "null"]}}
    properties = dict(schema_version={"type": "string", "const": version},
                      current_goal={"type": "string"}, current_stage={"type": "string"})
    for name, spec in arrays.items():
        items = kinds[str] if spec is str else _required_object({k: kinds[v] for k, v in spec.items()})
        properties[name] = {"type": "array", "items": copy.deepcopy(items)}
    properties["summary_failure"] = {"type": ["string", "null"]}
    return _required_object(properties)

class SummaryError(ValueError):
    def __init__(self, message, *, raw_output=None):
        super().__init__(message)
        self.raw_output = raw_output

class SummaryFormat:
    """Generate the provider schema, validate replies and serialize the source turns."""

    def __init__(self, version, arrays, truncate, redact, *, legacy_tools=False, reasoning=None):
        self.version, self.arrays = version, arrays
        self.schema = summary_schema(version, arrays)
        self.truncate, self.redact = truncate, redact
        self.legacy_tools, self.reasoning = legacy_tools, reasoning

    def empty(self):
        return dict(schema_version=self.version, current_goal="", current_stage="",
                    **{key: [] for key in self.arrays}, summary_failure=None)

    def validate(self, summary):
        validate_summary_header(summary, self.schema)
        for key, spec in self.arrays.items():
            rows = summary[key]
            if not isinstance(rows, list):
                kind = "an array of strings" if spec is str and not self.legacy_tools else "an array"
                raise ValueError(f"Compaction field {key!r} must be {kind}.")
            if spec is str:
                if not all(isinstance(row, str) for row in rows):
                    detail = "contain strings" if self.legacy_tools else "be an array of strings"
                    raise ValueError(f"Compaction field {key!r} must {detail}.")
                continue
            for i, row in enumerate(rows):
                if not isinstance(row, dict) or row.keys() != spec.keys():
                    raise ValueError(f"Invalid {key}[{i}] object shape.")
                for field, kind in spec.items():
                    value = row[field]
                    path = f"{key}[{i}].{field}"
                    if kind is list and not self.legacy_tools:
                        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                            raise ValueError(f"Invalid {path}: must be an array of strings.")
                    elif not isinstance(value, kind):
                        raise ValueError(f"Invalid {path} type.")
                    elif kind is list and not all(isinstance(x, str) for x in value):
                        name = "decision evidence" if field == "evidence" else f"job {field!r}"
                        raise ValueError(f"Compaction {name} must contain strings.")
        if summary["summary_failure"] is not None and not isinstance(summary["summary_failure"], str):
            raise ValueError("Compaction summary_failure must be a string or null.")
        return copy.deepcopy(summary)

    def normalize(self, summary):
        if isinstance(summary, str):
            return dict(self.empty(), resume_notes=[self.redact(summary.strip())])
        return self.validate(summary)

    def _part(self, part):
        if not isinstance(part, dict):
            return self.truncate(str(part), 6000)
        if part.get("type") in {"text", "input_text", "output_text"}:
            return self.truncate(part.get("text", ""), 6000)
        if part.get("type") in {"image_url", "input_image", "image"}:
            if not self.legacy_tools:
                return "[image omitted from summary; the original stays in the transcript]"
            url = part.get("image_url") or part.get("url") or ""
            if isinstance(url, dict):
                url = url.get("url", "")
            mime = url.split(";", 1)[0].replace("data:", "") if str(url).startswith("data:") else "image"
            return f"[image omitted from summary: {mime}, original preserved in agent_memory]"
        return self.truncate(json.dumps(part, ensure_ascii=False, default=str), 6000)

    def content(self, content):
        if isinstance(content, list):
            return "\n".join(filter(None, map(self._part, content)))
        if content is None:
            return ""
        return self.truncate(as_text(content), 6000)

    def serialize(self, message, index=None):
        label = f"[{index}] " if index is not None else ""
        kind, call_id = message.get("type"), message.get("call_id")
        lines = [f"{label}{message.get('role') or kind or 'unknown'}:"]
        if self.reasoning and kind == "reasoning":
            lines.append(self.truncate(self.reasoning(message), 6000))
        lines.append(self.content(message.get("content")))
        if kind == "function_call":
            args = self.truncate(message.get("arguments") or "{}", 1500)
            lines.append(f"function_call call_id={call_id} name={message.get('name')} args={args}")
        if kind == "function_call_output":
            lines.append(f"function_call_output call_id={call_id} output={self.truncate(message.get('output'), 1500)}")
        if self.legacy_tools:
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict):
                    fn = call.get("function") or {}
                    args = self.truncate(fn.get("arguments") or "{}", 1500)
                    lines.append(f"tool_call id={call.get('id')} name={fn.get('name') or 'unknown'} args={args}")
                else:
                    lines.append(self.truncate(str(call), 1500))
            if message.get("tool_call_id"):
                lines.append(f"tool_call_id={message.get('tool_call_id')}")
        return self.redact("\n".join(filter(None, lines)).strip())

    def history(self, messages, limit):
        text = "\n\n".join(self.serialize(m, i) for i, m in enumerate(messages) if not is_compaction_summary_message(m))
        if len(text) <= limit:
            return text
        head = limit // 4
        note = ("Middle of the serialized compaction input was truncated" if self.legacy_tools
                else "Middle of the compaction input was left out")
        return text[:head] + f"\n\n[{note}]\n\n" + text[head - limit:]

    def preview(self, message, max_chars=300):
        text = " ".join(self.serialize(message).split())
        return text if len(text) <= max_chars else text[:max_chars - 3] + "..."

    def conclusions(self, texts):
        recent = [text for text in texts if text.strip()][-6:]
        return ["Recent agent conclusion: " + self.redact(self.truncate(" ".join(text.split()), 1200))
                for text in recent]

    def fallback(self, previous, reason):
        try:
            summary = self.validate(previous)
        except ValueError:
            summary = self.empty()
        if not summary["current_goal"]:
            summary["current_goal"] = "Continue the task in progress; the session goal is in the first user message."
        summary["summary_failure"] = self.redact(self.truncate(str(reason or "unknown"), 800))
        return summary

def summary_message(summary, note):
    body = json.dumps(summary, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"role": "developer", "content": f"{COMPACTION_SUMMARY_PREFIX}\n{note}\n\n{body}"}

def validate_summary_header(summary, schema: dict) -> None:
    if not isinstance(summary, dict):
        raise ValueError("Compaction summary must be a JSON object.")
    expected = set(schema["required"])
    if set(summary) != expected:
        missing = sorted(expected - set(summary))
        unknown = sorted(set(summary) - expected)
        raise ValueError(f"Invalid compaction summary keys: missing={missing}, unknown={unknown}")
    if summary["schema_version"] != schema["properties"]["schema_version"]["const"]:
        raise ValueError("Unsupported compaction summary schema version.")
    for key in ("current_goal", "current_stage"):
        if not isinstance(summary[key], str):
            raise ValueError(f"Compaction field {key!r} must be a string.")

def is_compaction_summary_message(message) -> bool:
    content = message.get("content") if isinstance(message, dict) else None
    return isinstance(content, str) and content.startswith(COMPACTION_SUMMARY_PREFIX)

def summary_from_message(message, validate: Callable[[dict], dict]) -> dict | None:
    if not is_compaction_summary_message(message):
        return None
    content = message["content"]
    try:
        return validate(json.loads(content[content.index("{"):]))
    except ValueError:
        return None

def protected_head_end(messages, head_count=2) -> int:
    return min(head_count, len(messages))

def tool_call_ids(message: dict, *, legacy_tools=False) -> list:
    ids = []
    if message.get("type") == "function_call" and message.get("call_id"):
        ids.append(message["call_id"])
    if legacy_tools:
        ids.extend(c["id"] for c in message.get("tool_calls") or [] if isinstance(c, dict) and c.get("id"))
    return ids

def find_parent_tool_call(messages, tool_call_id, lower_bound, *, end=None, legacy_tools=False):
    """Search only the preceding items, without copying the transcript."""
    end = len(messages) if end is None else end
    for index in range(end - 1, lower_bound - 1, -1):
        if tool_call_id in tool_call_ids(messages[index], legacy_tools=legacy_tools):
            return index
    return None

def include_preceding_response_context(messages, tail_start, head_end) -> int:
    while tail_start > head_end and messages[tail_start - 1].get("type") in {"reasoning", "function_call"}:
        tail_start -= 1
    return tail_start

def align_tail_start_for_tool_groups(
    messages: list[dict], tail_start: int, head_end: int, *, legacy_tools: bool = False,
) -> int:
    """Keep a response's reasoning, function calls and results together."""
    while tail_start < len(messages):
        tail_start = include_preceding_response_context(messages, tail_start, head_end)
        current = messages[tail_start]
        legacy_result = legacy_tools and current.get("role") == "tool"
        if current.get("type") != "function_call_output" and not legacy_result:
            return tail_start
        call_id = (legacy_tools and current.get("tool_call_id")) or current.get("call_id")
        parent = find_parent_tool_call(messages, call_id, head_end, end=tail_start, legacy_tools=legacy_tools)
        if parent is None:
            return tail_start
        tail_start = parent
    return include_preceding_response_context(messages, tail_start, head_end)

def find_tail_start(
    messages: list[dict], head_end: int, token_budget: int, *,
    estimate: Callable[[dict], int], legacy_tools: bool = False,
) -> int:
    if len(messages) <= head_end:
        return len(messages)
    accumulated = 0
    start = len(messages)
    for index in range(len(messages) - 1, head_end - 1, -1):
        tokens = estimate(messages[index])
        if len(messages) - index >= MIN_TAIL_MESSAGES and accumulated + tokens > token_budget:
            break
        accumulated += tokens
        start = index
    if start <= head_end and len(messages) - head_end > MIN_TAIL_MESSAGES:
        start = len(messages) - MIN_TAIL_MESSAGES
    return align_tail_start_for_tool_groups(messages, max(head_end + 1, start), head_end, legacy_tools=legacy_tools)

@dataclass(frozen=True)
class CompactionPlan:
    """Use exactly the same retained positions for the context and the store."""

    head_end: int
    tail: tuple[int, ...]
    turns: list[dict]
    before_tokens: int

    def retained(self, items: list[T]) -> list[T]:
        return list(items[:self.head_end]) + [items[index] for index in self.tail]

    def with_summary(self, messages: list[dict], summary_message: dict) -> list[dict]:
        result = copy.deepcopy(self.retained(messages))
        result.insert(self.head_end, summary_message)
        return result

    def save_root(
        self, store: SessionStore, session_id: str, active_ids: list[int], message: dict,
        metrics: dict, durable_state: dict,
    ) -> tuple[int, list[int]]:
        summary_id, _, _, after_ids = store.append_compaction_and_checkpoint(
            session_id, message, reason=metrics["reason"], before_active_item_ids=active_ids,
            retained_active_item_ids=self.retained(active_ids), summary_position=self.head_end,
            metrics=metrics, durable_state=durable_state)
        return summary_id, after_ids

    def save_branch(self, store: SessionStore, branch_id: int, active_ids: list[int], message: dict) -> list[int]:
        retained = self.retained(active_ids)
        summary_ids = store.append_recursive_tool_bundle(
            branch_id, [message], retained_active_item_ids=retained,
            new_item_position=self.head_end, origin="compaction",
        )
        return retained[:self.head_end] + list(summary_ids) + retained[self.head_end:]

    def metrics(self, reason: str, before_messages: int, after_tokens: int) -> dict:
        return dict(timestamp=time.time(), reason=reason, before_messages=before_messages,
                    after_messages=self.head_end + 1 + len(self.tail), compacted_messages=len(self.turns),
                    before_tokens_estimate=self.before_tokens, after_tokens_estimate=after_tokens,
                    head_messages=self.head_end, tail_messages=len(self.tail))

def kept_after_compaction(item: dict, provider: str | None) -> bool:
    # Claude binds thinking blocks to the preceding conversation. Replaying
    # them after a summary would invalidate subsequent thinking as well.
    return provider != "anthropic" or item.get("type") != "reasoning"

def plan_compaction(
    messages: list[dict], *, threshold: int, tail_budget: int, estimate: Callable[[dict], int],
    provider: str | None, head_count: int = 2, pinned: int | None = None, legacy_tools: bool = False,
) -> CompactionPlan | None:
    """Protect the initial task and recent turns. A pinned user item stays verbatim."""
    before_tokens = sum(map(estimate, messages))
    if before_tokens < threshold:
        return None
    head_end = protected_head_end(messages, head_count)
    start = find_tail_start(messages, head_end, tail_budget, estimate=estimate, legacy_tools=legacy_tools)
    if not head_end < start < len(messages):
        return None

    turns = [
        messages[i] for i in range(head_end, start)
        if i != pinned and not is_compaction_summary_message(messages[i])
    ]
    if not turns:
        return None
    tail = tuple(i for i in range(start, len(messages)) if kept_after_compaction(messages[i], provider))
    if pinned is not None and head_end <= pinned < start:
        tail = (pinned, *tail)
    return CompactionPlan(head_end, tail, turns, before_tokens)

def compaction_output_truncated(response) -> bool:
    if getattr(response, "status", None) != "incomplete":
        return False
    details = getattr(response, "incomplete_details", None)
    reason = details.get("reason") if isinstance(details, dict) else getattr(details, "reason", None)
    return reason in (None, "max_output_tokens")

def build_summary_request(
    *, model: str, instructions: str, prompt: str, max_tokens: int,
    schema_name: str, description: str, schema: dict,
) -> dict:
    return {
        "model": model,
        "input": [{"role": "developer", "content": instructions}, {"role": "user", "content": prompt}],
        "max_output_tokens": max_tokens,
        "text": {"format": {"type": "json_schema", "name": schema_name, "description": description,
                            "schema": schema, "strict": True}},
    }

def request_summary(
    send: Callable[[dict], object], request: dict, label: str, *,
    reasoning_effort: str | None, max_tokens: int, validate: Callable[[dict], dict],
    budget_error: type[Exception], summary_error: type[Exception],
) -> dict:
    """Try structured output, then prompt-only with the original token budget."""
    if reasoning_effort:
        request["reasoning"] = {"effort": reasoning_effort}
    last_raw = None
    for structured in (True, False):
        attempt = copy.deepcopy(request)
        if not structured:
            attempt.pop("text", None)
        try:
            while True:
                response = send(attempt)
                last_raw = response_text(response)
                if not compaction_output_truncated(response):
                    break
                budget = int(attempt.get("max_output_tokens") or max_tokens)
                if not 0 < budget < COMPACT_MAX_TOKENS_CEILING:
                    raise RuntimeError(f"{label} stopped at max_output_tokens={budget} before finishing.")
                attempt["max_output_tokens"] = min(budget * 2, COMPACT_MAX_TOKENS_CEILING)
            if not last_raw.strip():
                raise RuntimeError(f"{label} returned empty content.")
            return validate(json.loads(last_raw))
        except budget_error:
            raise
        except Exception as exc:
            last_error = exc
    raise summary_error(
        f"{label} failed structured and prompt-only attempts: {last_error}", raw_output=last_raw
    ) from last_error

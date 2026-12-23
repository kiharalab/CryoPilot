"""Shared redaction, tool schemas and transcript item construction."""

from __future__ import annotations

import copy
import json
import re

_SECRET_WORDS = {"password", "passwd", "secret", "credential", "credentials", "token"}

def is_secret_field_name(name) -> bool:
    """Match credential fields in structured messages and environment variables."""
    key = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if key == "authorization" or not _SECRET_WORDS.isdisjoint(key.split("_")):
        return True
    # Match both the bare field and a prefixed form such as OPENAI_API_KEY.
    return ("_" + key).endswith(("_api_key", "_access_key", "_private_key"))

def unmatched_function_calls(messages: list[dict]) -> list[dict]:
    """Find pending calls in their original order so resume never replays a tool."""
    calls = []
    completed = set()
    for message in messages:
        if message.get("type") == "function_call" and message.get("call_id"):
            calls.append(message)
        if message.get("type") == "function_call_output" and message.get("call_id"):
            completed.add(message["call_id"])
    return [call for call in calls if call["call_id"] not in completed]

_LABEL = r"""(?P<prefix>(?P<q>["'])?(?:
    api[\s_-]*key | access[\s_-]*(?:key|token) | private[\s_-]*key | secret[\s_-]*key
    | (?:refresh|id|auth(?:entication|orization)?)[\s_-]*token | client[\s_-]*secret
    | password | passwd | secret | credentials? | token | authorization
    )(?(q)(?P=q))\s*[:=]\s*)(?P<value>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|"""
# Modeling labels stop at escaped newlines in JSON-encoded source.
_MODEL_VALUE = r"""(?:\\["'])?(?:[^\s,;}\]\\"']|\\(?![nrt"']))+(?:\\["'])?"""
_PLACEHOLDER = re.compile(r"(\[REDACTED(?:_OPENAI_KEY)?\])")

class Redactor:
    """Keep replayable protocol data intact while removing credentials from text."""

    def __init__(self, *, json_arguments=False, minimum=12):
        self.json_arguments, self.minimum = json_arguments, minimum
        boundary = r"(?<![A-Za-z0-9_])" if json_arguments else ""
        value = _MODEL_VALUE if json_arguments else r"[^\s,;}\]]+"
        # Consume the closing bracket on later passes through a saved transcript.
        self.labels = re.compile(boundary + _LABEL + _PLACEHOLDER.pattern + "|" + value + ")", re.I | re.X)
        key_boundary = r"(?<![A-Za-z0-9])" if json_arguments else ""
        self.keys = re.compile(key_boundary + r"sk-[A-Za-z0-9_-]{12,}")

    def _replace(self, match):
        value = match["value"]
        if _PLACEHOLDER.fullmatch(value.strip("\"'")):
            return match[0]
        quote = value[0] if len(value) > 1 and value[0] in "\"'" and value[-1] == value[0] else ""
        return f"{match['prefix']}{quote}[REDACTED]{quote}"

    def labelled(self, text):
        return self.keys.sub("[REDACTED_OPENAI_KEY]", self.labels.sub(self._replace, str(text or "")))

    def _rules(self, secrets, guessed):
        rules = [(key, self.minimum) for key in secrets]
        rules.extend((key, 12) for key in guessed if key not in secrets)
        return sorted(rules, key=lambda pair: -len(pair[0]))

    def text(self, text, secrets=(), guessed=()):
        return self._text(str(text or ""), self._rules(secrets, guessed))

    def _text(self, text, rules):
        parts = _PLACEHOLDER.split(text) if rules else [text]
        for i in range(0, len(parts), 2):
            for key, minimum in rules:
                if key and (len(key) >= minimum or text.strip() == key):
                    parts[i] = parts[i].replace(key, "[REDACTED]")
        text = re.sub(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+", r"\1 [REDACTED]", "".join(parts))
        return self.labelled(text)

    def value(self, value, secrets=(), field_name=None, guessed=()):
        rules = self._rules(secrets, guessed)

        def visit(item, field=None):
            if field == "encrypted_content":
                return copy.deepcopy(item)
            if isinstance(item, str) and item.startswith("data:image/"):
                if self.json_arguments and ";base64," in item[:120]:
                    return item
                if field in ("image_url", "url") and ";base64," in item:
                    return item
            if field is not None and is_secret_field_name(field):
                return "[REDACTED]"
            if isinstance(item, str):
                if self.json_arguments and field == "arguments":
                    try:
                        parsed = json.loads(item)
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, (dict, list)):
                        clean = visit(parsed)
                        return item if clean == parsed else json.dumps(clean, ensure_ascii=False)
                return self._text(item, rules)
            if isinstance(item, dict):
                return {k: visit(v, k) for k, v in item.items()}
            if isinstance(item, (list, tuple)):
                return [visit(v) for v in item]
            return copy.deepcopy(item)

        return visit(value, field_name)

def function_tool(name, description, properties, required):
    parameters = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return {"type": "function", "name": name, "description": description, "parameters": parameters, "strict": False}

def clip_text(text, key, max_chars):
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    note = f"\n...[{len(text) - max_chars} characters omitted; full text in last_tool_output[{key!r}]]...\n"
    return text[:head] + note + text[-tail:]

def clip_output(namespace, result, max_chars):
    """Keep full tool text available in Python even when context space is limited."""
    full = {key: result[key] for key in ("stdout", "stderr", "traceback") if key in result}
    namespace["last_tool_output"] = full
    clipped = [key for key, text in full.items() if isinstance(text, str) and len(text) > max_chars]
    if clipped:
        for key in clipped:
            result[key] = clip_text(full[key], key, max_chars)
        result["output_clipped"] = clipped
    return result

def unfinished(calls, flag, error, skipped, partial=None):
    """Balance all pending calls, distinguishing the one that actually ran."""
    outputs = []
    for i, call in enumerate(calls):
        body = {"ok": False, flag: True, "not_executed": i > 0, "error": skipped if i else error}
        if not i and partial:
            body.update(partial)
        call_id = call.get("call_id") or call.get("id")
        outputs.append({"type": "function_call_output", "call_id": call_id, "output": json.dumps(body)})
    return outputs

def image_message(text, urls):
    content = [{"type": "input_text", "text": text}]
    content.extend({"type": "input_image", "image_url": url, "detail": "auto"} for url in urls)
    return {"role": "user", "content": content}

def compaction_history(snapshot):
    return [dict(copy.deepcopy(row.metrics) if isinstance(row.metrics, dict) else {},
                 reason=row.reason, ordinal=row.ordinal) for row in snapshot.compactions]

def assistant_text(message, *, text_only=True):
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(str(part.get("text") or "") for part in content or [] if isinstance(part, dict)
                   and (not text_only or part.get("type") in {"output_text", "text", "input_text"}))

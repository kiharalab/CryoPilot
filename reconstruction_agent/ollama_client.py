"""Local Ollama transport shared by the two agents and Settings."""
import json
import os
import re
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

PREFIX = "ollama/"
DEFAULT_MODEL = "gemma4:31b"


class Options(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    managed: bool = False
    port: int = Field(11434, ge=1024, le=65535)
    context: int = Field(32768, ge=4096, le=1048576)
    output: int = Field(4096, ge=64, le=131072)
    temperature: float = Field(0.2, ge=0, le=2)
    top_p: float = Field(0.9, gt=0, le=1)
    keep_alive: int = Field(5, ge=0, le=1440)
    thinking: bool = False
    cpu: bool = False
    gpus: list[int] = Field(default_factory=list)
    models_dir: str = ""

    @model_validator(mode="after")
    def check_limits(self):
        if self.output >= self.context:
            raise ValueError("Output tokens must be smaller than the context window.")
        if self.gpus and (not self.managed or self.cpu):
            raise ValueError("GPU selection requires a managed GPU server.")
        return self


def local_name(model):
    name = model.removeprefix(PREFIX) if isinstance(model, str) else ""
    if (not re.fullmatch(r"(?:[\w.-]+/)?[\w.-]+(?::[\w.-]+)?", name, re.ASCII)
            or any(part.startswith(".") for part in name.split("/"))
            or name.lower().endswith(("-cloud", ":cloud"))):
        raise ValueError("Choose a local Ollama model tag, e.g. gemma4:31b.")
    return name


def api(port, path, body=None, timeout=10, *, on_progress=None):
    url = f"http://127.0.0.1:{port}/api/{path}"
    options = dict(json=body, timeout=httpx.Timeout(timeout, connect=3), trust_env=False)
    try:
        if on_progress:
            with httpx.stream("POST", url, **options) as response:
                return _read_chat(response, on_progress)
        response = httpx.request("GET" if body is None else "POST", url, **options)
        return _checked(response, response.json())
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Ollama on port {port} did not respond. Check Settings → Local models. {exc}") from exc
    except ValueError:
        raise RuntimeError(f"Unexpected response from port {port}. Is Ollama running?") from None


def _checked(response, data):
    if not isinstance(data, dict) or not response.is_success or data.get("error"):
        detail = data.get("error") if isinstance(data, dict) else None
        if "mmap failed" in str(detail).lower():
            raise RuntimeError("Ollama could not memory-map the model. Use a model directory on local storage.")
        raise RuntimeError(f"Ollama: {detail or response.status_code}")
    return data


def _rate(result):
    duration = result.get("eval_duration") or 0  # nanoseconds, excluding model load and prompt evaluation
    count = result.get("eval_count") or 0
    return count * 1e9 / duration if duration > 0 and count > 0 else None


def _read_chat(response, on_progress):
    """Count token records, not text chunks. Only a completed stream may supply tool calls."""
    text, calls = [], []
    started = last = None
    tokens = 0
    rate = None
    on_progress(None, True)
    try:
        for line in response.iter_lines():
            if not line:
                continue
            frame = _checked(response, json.loads(line))
            msg = frame.get("message") or {}
            text.append(msg.get("content", ""))
            calls.extend(msg.get("tool_calls") or [])
            if frame.get("done"):
                rate = _rate(frame)
                frame["message"] = dict(content="".join(text), tool_calls=calls)
                return frame
            if frame.get("logprobs"):
                now = monotonic()
                if started is None:
                    started = last = now
                    continue
                tokens += len(frame["logprobs"])
                if now - last >= 0.5:
                    on_progress(tokens / (now - started), True)
                    last = now
        raise RuntimeError("Ollama stopped before the response was complete.")
    finally:
        on_progress(rate, False)


def messages_for(items):
    """Replay native tool calls by name, keeping their result and any subsequent images in order."""
    messages, calls = [], {}
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            name = calls[item["call_id"]] = item["name"]
            args = item["arguments"]
            call = {"function": {"name": name, "arguments": json.loads(args) if isinstance(args, str) else args}}
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": ""})
            messages[-1].setdefault("tool_calls", []).append(call)
        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_name": calls.get(item["call_id"], ""), "content": item["output"]})
        elif item.get("role"):
            role = item["role"]
            content = item.get("content", "")
            row = {"role": "system" if role == "developer" else role, "content": content}
            if isinstance(content, list):
                row["content"] = "\n".join(p.get("text", "") for p in content if "text" in p)
                for part in content:
                    if part.get("type") == "input_image":
                        url = part["image_url"]
                        if not url.startswith("data:image/") or ";base64," not in url:
                            raise ValueError("Local inference requires inline images.")
                        row.setdefault("images", []).append(url.split(",", 1)[1])
            messages.append(row)
    return messages


class OllamaClient:
    provider = "ollama"
    native = False
    reasoning_effort = None
    on_progress = None

    def __init__(self, settings=None):
        if settings is None:
            settings = json.loads(os.environ.get("CRYOPILOT_OLLAMA", "{}"))
        self.settings = Options(**settings).model_dump()
        self.context = self.settings["context"]
        self.capabilities = {}

    def compaction(self):
        return dict(context_window=self.context, threshold=0.75, target_ratio=0.5, compact_model=None,
                    max_output_tokens=self.settings["output"], reasoning_effort="")

    def model_capabilities(self, name):
        if name not in self.capabilities:
            info = api(self.settings["port"], "show", {"model": name}, timeout=60)
            if info.get("remote_model") or info.get("remote_host"):
                raise ValueError("Cloud models cannot be used as local models.")
            self.capabilities[name] = info.get("capabilities", [])
        return self.capabilities[name]

    def create(self, **request):
        cfg = self.settings
        name = local_name(request["model"])
        capabilities = self.model_capabilities(name)
        options = dict(num_ctx=self.context, temperature=cfg["temperature"], top_p=cfg["top_p"],
                       num_predict=min(cfg["output"], request.get("max_output_tokens") or cfg["output"]))
        if cfg["cpu"]:
            options["num_gpu"] = 0
        body = dict(model=name, messages=messages_for(request["input"]), stream=False, truncate=False,
                    keep_alive=f"{cfg['keep_alive']}m", options=options)
        if "thinking" in capabilities:
            body["think"] = cfg["thinking"]
        if capabilities and "vision" not in capabilities and any(m.get("images") for m in body["messages"]):
            raise ValueError(f"{name} does not support images. Choose a vision model in Local models.")
        if request.get("tools"):
            if capabilities and "tools" not in capabilities:
                raise ValueError(f"{name} does not support the tool calls CryoPilot requires.")
            body["tools"] = [{"type": "function", "function": {k: tool[k] for k in ("name", "description", "parameters")}}
                             for tool in request["tools"] if tool["type"] == "function"]
        schema = (request.get("text") or {}).get("format", {}).get("schema")
        if schema:
            body["format"] = schema
        if self.on_progress:
            body.update(stream=True, logprobs=True)
        result = api(cfg["port"], "chat", body, timeout=1200, on_progress=self.on_progress)
        msg = result.get("message") or {}
        text = msg.get("content", "")
        output = []
        if text:
            output.append(dict(type="message", role="assistant", content=[dict(type="output_text", text=text)]))
        truncated = result.get("done_reason") == "length"
        if not truncated:
            for call in msg.get("tool_calls") or []:
                fn = call["function"]
                args = fn["arguments"]
                output.append(dict(type="function_call", call_id=uuid4().hex, name=fn["name"],
                                   arguments=args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)))
        if not output or (truncated and not schema):
            raise RuntimeError("Ollama reached the output limit. Increase output tokens in Local models."
                               if truncated else "Ollama returned no text or tool call.")
        return SimpleNamespace(output=output, output_text=text, model=PREFIX + name,
                               tokens_per_second=_rate(result),
                               status="incomplete" if truncated else "completed",
                               usage=dict(input_tokens=result.get("prompt_eval_count", 0), output_tokens=result.get("eval_count", 0)))

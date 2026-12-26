"""Model clients for the reconstruction agent.

The harness keeps its conversation as OpenAI Responses API items: messages,
reasoning items, function calls, and function call outputs. The session store,
context compaction, and the app's trace view all read that format. Each client
here takes a request in that shape and returns a response whose ``output`` holds
items in that shape, so the rest of the harness does not depend on the provider.

- ``OpenAIResponsesClient``: the OpenAI Responses API.
- ``OllamaClient``: a local Ollama server through its native chat API.
- ``AnthropicMessagesClient``: Claude models through the Anthropic Messages API.
- ``GeminiGenerateContentClient``: Gemini models through the Gemini API.
"""

import base64
import copy
import hashlib
import io
import json
import math
import os
import random
import time
from types import SimpleNamespace
from uuid import uuid4

import anthropic
import httpx
from openai import OpenAI
from PIL import Image

import ollama_client


PROVIDERS = ("openai", "anthropic", "gemini", "ollama")
# The environment variable that holds each provider's API key. Ollama needs none.
API_KEY_NAMES = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = ollama_client.DEFAULT_MODEL
# GPT-6 and GPT-5.6 models read an image at its full size in 32 px patches,
# and reject an image of more than 30,000 patches instead of shrinking it.
OPENAI_IMAGE_PATCH = 32
OPENAI_IMAGE_MAX_PATCHES = 30_000
DEFAULT_MODELS = {
    "openai": os.environ.get("OPENAI_MODEL", "gpt-5.5"),
    "anthropic": os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5"),
    "gemini": os.environ.get("GEMINI_MODEL", "gemini-4-neon"),
    "ollama": OLLAMA_MODEL,
}

# Claude needs max_tokens on every request, and thinking counts against it.
# Requests stream, so a long turn at high effort does not time out.
ANTHROPIC_MAX_TOKENS = int(os.environ.get("ANTHROPIC_MAX_TOKENS", "64000"))
# Runs go on for hours unattended; retry overloaded and rate-limited requests
# with backoff for longer than the SDK's default of two retries.
ANTHROPIC_MAX_RETRIES = 6
# Claude checks each replayed thinking block against the conversation that
# produced it. Compaction keeps the latest turns verbatim after a summary, and
# redaction can change earlier text, so those blocks fail the check. With
# drop_block the API drops the failing blocks instead of rejecting the request.
ANTHROPIC_BETAS = ["thinking-binding-controls-2026-08-01"]
# Claude's safety classifiers can decline a request, and cryo-EM samples include
# viral proteins and toxins. The API then runs the request on these models, in
# order, inside the same call. They are named because fallbacks="default" leaves
# a biology refusal of Claude Sonnet 5.5 unanswered. A model not listed here
# gets no fallback: the API permits none for Claude Haiku 5.5.
ANTHROPIC_FALLBACKS = {
    "claude-fable-5-1": ("claude-opus-5", "claude-opus-4-8"),
    "claude-fable-5": ("claude-opus-5", "claude-opus-4-8"),
    "claude-opus-5-6": ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8"),
    "claude-opus-5-5": ("claude-opus-5", "claude-opus-4-8"),
    "claude-opus-5": ("claude-opus-4-8",),
    "claude-sonnet-5-6": ("claude-sonnet-5-5", "claude-sonnet-5"),
    "claude-sonnet-5-5": ("claude-sonnet-5",),
}
ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# A declined attempt with no output is billed in these refusal categories only.
# One that wrote part of its answer is always billed.
ANTHROPIC_BILLED_REFUSALS = {"bio", "frontier_llm", "reasoning_extraction"}
ANTHROPIC_THINKING = {
    "type": "adaptive",
    # Summaries of the reasoning, and the notes the model writes between tool
    # calls, which come back as thinking blocks.
    "display": "summarized",
    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
}
# Agent turns resend a growing conversation that only ever has turns added at
# the end, so the cache serves almost all of it. CryoSPARC jobs often run
# longer than the default 5-minute cache lifetime.
ANTHROPIC_CACHE_CONTROL = {"type": "ephemeral", "ttl": "1h"}
# Once a request carries more than 20 images, the API rejects any image larger
# than 2000 px on a side. Claude reads at most 2576 px of an image anyway.
ANTHROPIC_IMAGE_MAX_EDGE = 2000
ANTHROPIC_IMAGE_MAX_BYTES = 7 * 1024 * 1024
ANTHROPIC_IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
# Claude's effort levels for the reasoning efforts the harness accepts. Claude
# always thinks, so "none" and "minimal" become its lowest level.
ANTHROPIC_EFFORTS = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}
# The Gemini API, through generateContent. Requests stream, because the server
# closes a request that does not stream after 10 minutes and a stream after 20.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_TIMEOUT = httpx.Timeout(1200.0, connect=30.0)
# Runs go on for hours unattended; retry rate-limited and overloaded requests
# with backoff. Google's guidance is to retry 408, 429, and 5xx only.
GEMINI_MAX_RETRIES = 6
GEMINI_RETRY_STATUS = {408, 429}
# Gemini 4 models always think. They take these levels and reject "minimal";
# Carbon and Argon stop at "high".
GEMINI_THINKING_LEVELS = ("low", "medium", "high", "xhigh")
GEMINI_HIGHEST_LEVEL = {"gemini-4-carbon": "high", "gemini-4-argon": "high"}
GEMINI_EFFORTS = {"none": "low", "minimal": "low", "max": "xhigh"}
# A response ends with one of these when the model declined the request.
GEMINI_REFUSAL_REASONS = {
    "SAFETY",
    "RECITATION",
    "LANGUAGE",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
}
# A response that ends with one of these has nothing to use; the same request
# usually succeeds when it is sent again.
GEMINI_RETRY_FINISH = {"MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "MALFORMED_RESPONSE", "OTHER"}
GEMINI_FINISH_RETRIES = 2
# A Gemini 4 request returns at most 65,536 tokens of thinking and answer. A
# longer turn ends with CONTINUATION and a token that the next request sends
# to go on from there.
GEMINI_MAX_CONTINUATIONS = 8
# The API checks the signature on the first function call of each step. The
# documented value below passes that check for a call that has no signature,
# for example one whose reasoning item an earlier version did not keep.
GEMINI_NO_SIGNATURE = "skip_thought_signature_validator"
GEMINI_SIGNATURE_REJECTED = (
    "[gemini] An earlier thought signature was rejected; resending this request without earlier thinking."
)
# Call ids that CryoPilot made up, because the response had none.
GEMINI_LOCAL_CALL_ID = "call_local_"
# Image types every list in Google's documentation agrees on.
GEMINI_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
GEMINI_IMAGE_MAX_BYTES = 4 * 1024 * 1024
# The image guide limits a request with inline images to 20 MB in all. Past
# this many characters of images, the oldest ones are left out in steps, so
# that most requests resend the same conversation and read it from the cache.
GEMINI_IMAGES_LIMIT = 12 * 1024 * 1024
GEMINI_IMAGES_STEP = 4 * 1024 * 1024
IMAGE_LEFT_OUT = (
    "[An earlier image was left out to keep the conversation within the size limit. "
    "Load it again with view_image if you need it.]"
)
CONTEXT_WINDOW_ERROR_TEXT = (
    "context window",
    "context length",
    "maximum context",
    "too many tokens",
    "token limit",
    "context_length_exceeded",
    "prompt is too long",
    "context is too long",
    "input token count",
)


class ModelRefusal(RuntimeError):
    """The model declined the request."""


def usage_record(usage, model):
    """One response's tokens, in the same terms for every provider. None without usage.

    ``input_tokens`` counts input neither read from nor written to a cache.
    Claude reports its counts apart; the OpenAI format, which the modeling
    agent's Claude model also returns, includes them in ``input_tokens``. A
    cache write is short (OpenAI's 30 minutes, Claude's 5) or long (Claude's 1
    hour), because the two have different prices.
    """

    if usage is None:
        return None

    def count(source, name):
        value = source.get(name) if isinstance(source, dict) else getattr(source, name, None)
        return value if isinstance(value, int) else 0

    if count(usage, "cache_read_input_tokens") or hasattr(usage, "cache_creation_input_tokens"):
        written = count(usage, "cache_creation_input_tokens")
        creation = getattr(usage, "cache_creation", None)
        # CryoPilot asks Claude for the 1 hour cache, so a total without its breakdown is that.
        long_writes = count(creation, "ephemeral_1h_input_tokens") if creation is not None else written
        cached = count(usage, "cache_read_input_tokens")
        uncached = count(usage, "input_tokens")
    else:
        details = getattr(usage, "input_tokens_details", None)
        cached = count(details, "cached_tokens")
        written = count(details, "cache_write_tokens")
        long_writes = count(details, "cache_write_long_tokens")
        uncached = max(0, count(usage, "input_tokens") - cached - written)
    return {
        "model": str(model or ""),
        "input_tokens": uncached,
        "cached_tokens": cached,
        "cache_write_tokens": max(0, written - long_writes),
        "cache_write_long_tokens": long_writes,
        "output_tokens": count(usage, "output_tokens"),
    }


def provider_for_model(model):
    """The provider that serves a model name: Claude models run on Anthropic, Gemini models on Google."""

    name = str(model or "")
    if name.startswith(ollama_client.PREFIX):
        return "ollama"
    if name.startswith("claude-"):
        return "anthropic"
    if name.startswith("gemini-"):
        return "gemini"
    return "openai"


def connect(provider, reasoning_effort=None, trace=None):
    """A client for a saved session's provider. API keys come from the environment."""

    if provider == "openai":
        return OpenAIResponsesClient(OpenAI(), reasoning_effort=reasoning_effort)
    if provider == "ollama":
        return ollama_client.OllamaClient()
    if provider == "anthropic":
        return AnthropicMessagesClient(
            anthropic.Anthropic(max_retries=ANTHROPIC_MAX_RETRIES),
            reasoning_effort=reasoning_effort,
            trace=trace,
        )
    if provider == "gemini":
        return GeminiGenerateContentClient(reasoning_effort=reasoning_effort, trace=trace)
    raise ValueError(f"Unsupported saved provider: {provider!r}")


def is_context_window_error(exc):
    text = str(exc).lower()
    return any(needle in text for needle in CONTEXT_WINDOW_ERROR_TEXT)


def response_output_items(response):
    items = getattr(response, "output", None) or []
    output = []
    for item in items:
        if isinstance(item, dict):
            output.append(copy.deepcopy(item))
        elif hasattr(item, "model_dump"):
            output.append(item.model_dump(mode="json", exclude_none=False))
        else:
            output.append(json.loads(json.dumps(item, default=str)))
    text = getattr(response, "output_text", None)
    has_output_text = any(
        isinstance(item, dict)
        and item.get("type") == "message"
        and any(
            isinstance(part, dict) and part.get("type") == "output_text"
            for part in (item.get("content") or [])
        )
        for item in output
    )
    if text and not has_output_text:
        # Some Responses-compatible providers expose assistant text only on
        # output_text, even when response.output contains reasoning metadata.
        # Normalize it into the provider-neutral replay envelope without
        # replacing or mutating the provider's exact output items.
        output.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": str(text),
                        "annotations": [],
                    }
                ],
            }
        )
    return output


def response_text(response):
    text = getattr(response, "output_text", None)
    if text:
        return text

    pieces = []
    for item in response_output_items(response):
        if item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if part.get("type") == "output_text":
                pieces.append(part.get("text", ""))
    return "".join(pieces)


# ------------------------------------------------------------------- OpenAI
def normalize_native_response_input(value, *, top_level=False):
    """Build an API-compatible replay copy without changing durable history."""

    if isinstance(value, dict):
        item_type = value.get("type") if top_level else None
        normalized = {}
        for key, item in value.items():
            if item is None:
                continue
            if (
                top_level
                and key == "status"
                and item_type in {"message", "reasoning", "function_call"}
            ):
                continue
            normalized[key] = normalize_native_response_input(item)
        return normalized
    if isinstance(value, list):
        return [
            normalize_native_response_input(item, top_level=isinstance(item, dict))
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            normalize_native_response_input(item, top_level=isinstance(item, dict))
            for item in value
        ]
    return copy.deepcopy(value)


def image_patches(width, height):
    """The number of patches an OpenAI model reads an image of this size in."""
    return math.ceil(width / OPENAI_IMAGE_PATCH) * math.ceil(height / OPENAI_IMAGE_PATCH)


class OpenAIResponsesClient:
    """The OpenAI Responses API.

    With ``native=False`` it talks to a Responses-compatible server
    which takes no reasoning settings, structured output, or OpenAI's
    stateless replay options. For OpenAI, images over the patch limit are
    shrunk until they fit, because the API rejects them.
    """

    provider = "openai"

    def __init__(self, sdk, *, native=True, reasoning_effort=None):
        self.sdk = sdk
        self.native = native
        self.reasoning_effort = reasoning_effort
        self._images = {}

    def create(self, **request):
        if not self.native:
            request.pop("reasoning", None)
            request.pop("text", None)
            return self.sdk.responses.create(**request)
        if "input" in request:
            request["input"] = normalize_native_response_input(request["input"])
            self.fit_images(request["input"])
        if self.reasoning_effort:
            request.setdefault("reasoning", {"effort": self.reasoning_effort})
        request.setdefault("store", False)
        include = list(request.pop("include", []) or [])
        if "reasoning.encrypted_content" not in include:
            include.append("reasoning.encrypted_content")
        request["include"] = include
        return self.sdk.responses.create(**request)

    def fit_images(self, value):
        """Fits, in place, every image in a request copy to the patch limit."""
        if isinstance(value, list):
            for item in value:
                self.fit_images(item)
        elif isinstance(value, dict):
            url = value.get("image_url")
            if value.get("type") == "input_image" and isinstance(url, str) and url.startswith("data:"):
                value["image_url"] = self.fit_image(url)
                return
            for item in value.values():
                self.fit_images(item)

    def fit_image(self, url):
        """The image as an OpenAI model accepts it: at most
        OPENAI_IMAGE_MAX_PATCHES patches, shrunk no more than that needs. The
        result is the same every time for the same image, so earlier turns are
        sent unchanged."""

        key = hashlib.sha256(url.encode("ascii")).hexdigest()
        if key in self._images:
            return self._images[key]
        header, _, data = url.partition(",")
        fitted = url
        image = None
        if header.endswith(";base64"):
            try:
                image = Image.open(io.BytesIO(base64.b64decode(data)))
            except (OSError, ValueError):
                pass  # not an image PIL reads: sent as it is, for the API to judge
        if image is not None:
            with image:
                width, height = image.size
                patches = image_patches(width, height)
                if patches > OPENAI_IMAGE_MAX_PATCHES:
                    scale = math.sqrt(OPENAI_IMAGE_MAX_PATCHES / patches)
                    size = (max(1, int(width * scale)), max(1, int(height * scale)))
                    while image_patches(*size) > OPENAI_IMAGE_MAX_PATCHES:
                        scale *= 0.99
                        size = (max(1, int(width * scale)), max(1, int(height * scale)))
                    if image.mode not in {"RGB", "RGBA", "L", "LA"}:
                        image = image.convert("RGBA")
                    buffer = io.BytesIO()
                    image.resize(size, Image.Resampling.LANCZOS).save(buffer, format="PNG")
                    fitted = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        self._images[key] = fitted
        return fitted


# ---------------------------------------------------------------- Anthropic
class AnthropicMessagesClient:
    """Claude models through the Anthropic Messages API.

    Requests and responses are translated to and from Responses items:

    - The leading developer message is the system prompt. Later developer
      messages (compaction summaries, resume notes) become user text, because
      a mid-conversation system message must be followed by an assistant turn.
    - A ``thinking`` block becomes a ``reasoning`` item: the summary text in
      ``summary`` and the signature in ``encrypted_content``, which redaction
      leaves alone. A ``redacted_thinking`` block keeps its data there too.
    - ``tool_use`` and ``tool_result`` blocks become ``function_call`` and
      ``function_call_output`` items. An image that ``view_image`` loads goes
      inside the tool result it belongs to.
    """

    provider = "anthropic"

    def __init__(self, sdk, *, reasoning_effort=None, trace=None, image_max_bytes=ANTHROPIC_IMAGE_MAX_BYTES):
        self.sdk = sdk
        self.reasoning_effort = reasoning_effort
        self.trace = trace or (lambda message: None)
        self.image_max_bytes = image_max_bytes
        self._images = {}

    def create(self, **request):
        params = self.messages_request(request)
        try:
            message = self._send(params)
        except anthropic.BadRequestError as exc:
            # drop_block covers thinking blocks from an edited conversation; a
            # block whose own text was changed (for example by redaction) is
            # still rejected. Answer this turn without the earlier thinking.
            text = str(exc)
            if "signature" not in text or "thinking" not in text:
                raise
            self.trace(
                "[anthropic] An earlier thinking block was rejected; "
                "resending this request without earlier thinking."
            )
            params["messages"] = without_thinking(params["messages"])
            message = self._send(params)
        return self.response(message)

    def _send(self, params):
        with self.sdk.beta.messages.stream(**params) as stream:
            return stream.get_final_message()

    def messages_request(self, request):
        system, messages = self.messages(request.get("input") or [])
        params = {
            "model": request["model"],
            "max_tokens": int(request.get("max_output_tokens") or ANTHROPIC_MAX_TOKENS),
            "messages": messages,
            "thinking": copy.deepcopy(ANTHROPIC_THINKING),
            "betas": list(ANTHROPIC_BETAS),
        }
        fallbacks = ANTHROPIC_FALLBACKS.get(request["model"])
        if fallbacks:
            params["fallbacks"] = [{"model": model} for model in fallbacks]
            params["betas"].append(ANTHROPIC_FALLBACK_BETA)
        if system:
            params["system"] = system
        output_config = {}
        effort = (request.get("reasoning") or {}).get("effort") or self.reasoning_effort
        if effort:
            output_config["effort"] = ANTHROPIC_EFFORTS.get(effort, effort)
        text_format = (request.get("text") or {}).get("format") or {}
        if text_format.get("type") == "json_schema":
            output_config["format"] = {
                "type": "json_schema",
                "schema": text_format["schema"],
            }
        if output_config:
            params["output_config"] = output_config
        tools = request.get("tools")
        if tools:
            params["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description") or "",
                    "input_schema": tool["parameters"],
                }
                for tool in tools
            ]
            if request.get("parallel_tool_calls") is False:
                params["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
            params["cache_control"] = dict(ANTHROPIC_CACHE_CONTROL)
        return params

    def messages(self, items):
        """Split Responses items into a system prompt and Messages API turns."""

        system_parts = []
        messages = []

        def add(role, blocks):
            if not blocks:
                return
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": list(blocks)})

        for item in items:
            item_type = item.get("type")
            role = item.get("role")
            if item_type == "reasoning":
                add("assistant", thinking_blocks(item))
            elif item_type == "function_call":
                add(
                    "assistant",
                    [
                        {
                            "type": "tool_use",
                            "id": item.get("call_id") or item.get("id"),
                            "name": item.get("name"),
                            "input": tool_input(item.get("arguments")),
                        }
                    ],
                )
            elif item_type == "function_call_output":
                add(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": item.get("call_id"),
                            "content": self.tool_result_content(item.get("output")),
                        }
                    ],
                )
            elif role in {"developer", "system"}:
                text = content_text(item.get("content"))
                if not messages:
                    system_parts.append(text)
                elif text.strip():
                    add("user", [{"type": "text", "text": text}])
            elif role == "assistant":
                add("assistant", self.content_blocks(item.get("content")))
            elif role == "user":
                blocks = self.content_blocks(item.get("content"))
                last = messages[-1]["content"][-1] if messages and messages[-1]["role"] == "user" else None
                if (
                    last is not None
                    and last.get("type") == "tool_result"
                    and any(block["type"] == "image" for block in blocks)
                ):
                    # The image view_image loaded is that tool call's result.
                    if isinstance(last["content"], str):
                        last["content"] = [{"type": "text", "text": last["content"]}]
                    last["content"].extend(blocks)
                else:
                    add("user", blocks)
        return "\n\n".join(part for part in system_parts if part), messages

    def tool_result_content(self, output):
        """A tool's output: text, or a list of text and images from the modeling agent's tools."""

        if isinstance(output, list):
            return self.content_blocks(output)
        return str(output or "")

    def content_blocks(self, content):
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content.strip() else []
        blocks = []
        for part in content or []:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in {"input_text", "output_text", "text"}:
                text = str(part.get("text") or "")
                if text.strip():
                    blocks.append({"type": "text", "text": text})
            elif part_type == "input_image":
                blocks.append(self.image_block(str(part.get("image_url") or "")))
        return blocks

    def image_block(self, url):
        if not (url.startswith("data:") and ";base64," in url):
            return {"type": "image", "source": {"type": "url", "url": url}}
        header, data = url.split(",", 1)
        media_type = header[len("data:"):].split(";", 1)[0]
        media_type, data = self.fit_image(media_type, data)
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }

    def fit_image(self, media_type, data):
        """The image as Claude accepts it: at most 2000 px on a side, in a
        format it reads. The result is the same every time for the same image,
        so earlier turns are sent unchanged."""

        key = hashlib.sha256(f"{media_type},{data}".encode("ascii")).hexdigest()
        if key in self._images:
            return self._images[key]
        raw = base64.b64decode(data)
        with Image.open(io.BytesIO(raw)) as image:
            if (
                media_type in ANTHROPIC_IMAGE_TYPES
                and len(raw) <= self.image_max_bytes
                and max(image.size) <= ANTHROPIC_IMAGE_MAX_EDGE
            ):
                fitted = (media_type, data)
            else:
                image.thumbnail((ANTHROPIC_IMAGE_MAX_EDGE, ANTHROPIC_IMAGE_MAX_EDGE))
                if image.mode not in {"RGB", "RGBA", "L", "LA"}:
                    image = image.convert("RGBA")
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                if buffer.tell() > self.image_max_bytes:
                    buffer = io.BytesIO()
                    image.convert("RGB").save(buffer, format="JPEG", quality=90)
                    fitted_type = "image/jpeg"
                else:
                    fitted_type = "image/png"
                fitted = (fitted_type, base64.b64encode(buffer.getvalue()).decode("ascii"))
        self._images[key] = fitted
        return fitted

    def response(self, message):
        for change in getattr(message, "input_transformations", None) or []:
            if getattr(change, "type", None) == "thinking_dropped":
                self.trace(
                    f"[anthropic] Dropped an earlier thinking block at {change.path} "
                    f"({change.reason})."
                )
        if message.stop_reason == "refusal":
            details = message.stop_details
            category = getattr(details, "category", None) or "unspecified"
            explanation = getattr(details, "explanation", None) or ""
            raise ModelRefusal(
                f"{message.model} declined this request (category: {category}). {explanation}".strip()
            )
        if message.stop_reason == "model_context_window_exceeded":
            raise RuntimeError(f"{message.model} ran out of context window space.")
        if message.stop_reason == "schema_enforcement_failed":
            raise RuntimeError(f"{message.model} did not produce output that matches the requested schema.")

        blocks = list(message.content)
        switches = [block for block in blocks if block.type == "fallback"]
        for switch in switches:
            self.trace(
                f"[anthropic] {switch.from_.model} declined this request "
                f"(category: {refusal_category(switch) or 'unspecified'}); {switch.to.model} took over."
            )
        # After a fallback partway through a turn, the declined attempt's thinking
        # and tool calls are not replayed; its text is.
        boundary = max((index for index, block in enumerate(blocks) if block.type == "fallback"), default=-1)
        blocks = [block for index, block in enumerate(blocks) if index > boundary or block.type == "text"]
        incomplete = message.stop_reason == "max_tokens"
        if incomplete and blocks and blocks[-1].type == "tool_use":
            # Cut off while writing the call, so its arguments are incomplete.
            blocks.pop()
        output = []
        for block in blocks:
            if block.type == "thinking":
                summary = [{"type": "summary_text", "text": block.thinking}] if block.thinking else []
                output.append(
                    {"type": "reasoning", "summary": summary, "encrypted_content": block.signature}
                )
            elif block.type == "redacted_thinking":
                output.append(
                    {"type": "reasoning", "summary": [], "encrypted_content": block.data, "redacted": True}
                )
            elif block.type == "text":
                output.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": block.text, "annotations": []}],
                    }
                )
            elif block.type == "tool_use":
                output.append(
                    {
                        "type": "function_call",
                        "call_id": block.id,
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    }
                )
        usage = message.usage
        self.trace(
            f"[usage] {message.model} input={usage.input_tokens} "
            f"cache_read={usage.cache_read_input_tokens or 0} "
            f"cache_write={usage.cache_creation_input_tokens or 0} "
            f"output={usage.output_tokens} stop={message.stop_reason}"
        )
        return SimpleNamespace(
            id=message.id,
            model=message.model,
            output=output,
            output_text="".join(block.text for block in blocks if block.type == "text"),
            status="incomplete" if incomplete else "completed",
            incomplete_details={"reason": "max_output_tokens"} if incomplete else None,
            usage=usage,
            declined_usage=declined_usage(usage, switches),
        )


def refusal_category(switch):
    return getattr(getattr(switch, "trigger", None), "category", None)


def declined_usage(usage, switches):
    """Usage records of the billed attempts that declined before a fallback model
    answered. The response's own usage covers only the attempt that answered."""

    # The last attempt answered. A fallback model can decline too, so any earlier
    # attempt can be a declined one.
    earlier = {attempt.model: attempt for attempt in (getattr(usage, "iterations", None) or [])[:-1]}
    records = []
    for switch in switches:
        attempt = earlier.get(switch.from_.model)
        if attempt and (attempt.output_tokens or refusal_category(switch) in ANTHROPIC_BILLED_REFUSALS):
            records.append(usage_record(attempt, attempt.model))
    return records


def thinking_blocks(item):
    data = item.get("encrypted_content")
    if not data:
        # A reasoning item without a signature cannot be replayed to Claude.
        return []
    if item.get("redacted"):
        return [{"type": "redacted_thinking", "data": data}]
    text = "".join(
        str(part.get("text") or "")
        for part in item.get("summary") or []
        if isinstance(part, dict)
    )
    return [{"type": "thinking", "thinking": text, "signature": data}]


def tool_input(arguments):
    if isinstance(arguments, dict):
        return arguments
    try:
        value = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def content_text(content):
    if isinstance(content, str):
        return content
    return "\n".join(
        str(part.get("text") or "")
        for part in content or []
        if isinstance(part, dict) and part.get("type") in {"input_text", "output_text", "text"}
    )


def without_thinking(messages):
    stripped = []
    for message in messages:
        content = [
            block
            for block in message["content"]
            if block.get("type") not in {"thinking", "redacted_thinking"}
        ]
        if content:
            stripped.append({**message, "content": content})
    return stripped


# ------------------------------------------------------------------- Gemini
class GeminiError(RuntimeError):
    """An error from the Gemini API, or a stream that ended before its response did."""

    def __init__(self, message, *, status_code=None, status=None, retry_after=None, retryable=None):
        super().__init__(message)
        self.status_code = status_code
        self.status = status
        self.retry_after = retry_after
        if retryable is None:
            retryable = status_code in GEMINI_RETRY_STATUS or (status_code or 0) >= 500
        # An input that is too long comes back as a server error; compaction handles it.
        self.retryable = retryable and not is_context_window_error(self)


def gemini_error(status_code, body):
    """The error in a response body, or in the parsed event of a stream."""

    error = body
    if isinstance(body, (str, bytes)):
        try:
            error = json.loads(body)
        except ValueError:
            error = {}
    if isinstance(error, list):
        error = error[0] if error else {}
    if isinstance(error, dict) and isinstance(error.get("error"), dict):
        error = error["error"]
    if not isinstance(error, dict):
        error = {}
    code = error.get("code") if isinstance(error.get("code"), int) else status_code
    status = error.get("status")
    message = str(error.get("message") or "").strip()
    if not message and isinstance(body, str):
        message = body.strip()[:500]
    retry_after = None
    for detail in error.get("details") or []:
        delay = detail.get("retryDelay") if isinstance(detail, dict) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                retry_after = float(delay[:-1])
            except ValueError:
                pass
    label = " ".join(str(value) for value in (code, status) if value)
    return GeminiError(
        f"Gemini API error {label}: {message or 'no message'}", status_code=code, status=status, retry_after=retry_after
    )


def gemini_stream_request(model, body, api_key):
    """The httpx arguments of one streaming request. The key goes in a header, never in the URL."""

    return {
        "method": "POST",
        "url": f"{GEMINI_BASE_URL}/models/{model}:streamGenerateContent",
        "params": {"alt": "sse"},
        "headers": {"x-goog-api-key": api_key},
        "json": body,
    }


def gemini_stream_chunk(line):
    """The response in one line of the event stream; None for a line without one."""

    if not line.startswith("data:"):
        return None
    data = line[len("data:"):].strip()
    if not data or data == "[DONE]":
        return None
    return json.loads(data)


def gemini_retryable(exc):
    return isinstance(exc, httpx.TransportError) or getattr(exc, "retryable", False)


def gemini_retry_delay(attempt, exc):
    """Seconds to wait before retry number ``attempt`` (from 0): the server's own delay, or backoff."""

    asked = getattr(exc, "retry_after", None)
    if asked:
        return min(float(asked), 120.0) + random.uniform(0, 1)
    return min(60.0, 2.0 ** (attempt + 1)) + random.uniform(0, 1)


def gemini_thinking_level(model, effort):
    """The thinking level for a reasoning effort; None leaves the model's default."""

    level = GEMINI_EFFORTS.get(effort, effort)
    if level not in GEMINI_THINKING_LEVELS:
        return None
    highest = GEMINI_HIGHEST_LEVEL.get(str(model), GEMINI_THINKING_LEVELS[-1])
    return min(level, highest, key=GEMINI_THINKING_LEVELS.index)


def gemini_models(api_key, *, transport=None, timeout=20.0):
    """The names of the models this key can send generateContent requests to."""

    names = []
    page = None
    with httpx.Client(timeout=timeout, transport=transport) as http:
        while True:
            params = {"pageSize": 1000}
            if page:
                params["pageToken"] = page
            response = http.get(f"{GEMINI_BASE_URL}/models", params=params, headers={"x-goog-api-key": api_key})
            if response.status_code != 200:
                raise gemini_error(response.status_code, response.text)
            data = response.json()
            for model in data.get("models") or []:
                if "generateContent" in (model.get("supportedGenerationMethods") or []):
                    names.append(str(model.get("name") or "").removeprefix("models/"))
            page = data.get("nextPageToken")
            if not page:
                return sorted(names)


def leave_out_oldest_gemini_images(contents):
    """Replaces, in place, the oldest images past GEMINI_IMAGES_LIMIT. Returns how many.

    The images left out depend only on the size of the conversation, and change
    once per GEMINI_IMAGES_STEP of new images.
    """

    images = []
    for content in contents:
        part_lists = [content["parts"]]
        part_lists += [
            part["functionResponse"]["parts"]
            for part in content["parts"]
            if "functionResponse" in part and part["functionResponse"].get("parts")
        ]
        for parts in part_lists:
            for index, part in enumerate(parts):
                if "inlineData" in part:
                    images.append((parts, index, len(part["inlineData"]["data"])))
    total = sum(size for _, _, size in images)
    if total <= GEMINI_IMAGES_LIMIT:
        return 0
    allowance = math.ceil((total - GEMINI_IMAGES_LIMIT) / GEMINI_IMAGES_STEP) * GEMINI_IMAGES_STEP
    left_out = 0
    for parts, index, size in images:
        if size > allowance:
            break
        allowance -= size
        parts[index] = None
        left_out += 1
    for content in contents:
        for part in content["parts"]:
            response = part.get("functionResponse") if part else None
            if response and response.get("parts") and None in response["parts"]:
                # A function response holds only files, so the note goes in its result.
                response["parts"] = [item for item in response["parts"] if item is not None]
                response["response"] = {**response["response"], "left_out": IMAGE_LEFT_OUT}
                if not response["parts"]:
                    del response["parts"]
        content["parts"] = [{"text": IMAGE_LEFT_OUT} if part is None else part for part in content["parts"]]
    return left_out


def gemini_signature_error(exc):
    """Whether the API rejected a request over a thought signature it could not read."""

    return getattr(exc, "status_code", None) == 400 and "signature" in str(exc).lower()


def without_signatures(contents):
    """Takes, in place, the thought signatures out of a request. Returns how many.

    A function call keeps the value that passes the API's check; the model
    then answers this turn without its earlier thinking.
    """

    removed = 0
    for content in contents:
        for part in content["parts"]:
            if part.get("thoughtSignature") in (None, GEMINI_NO_SIGNATURE):
                continue
            removed += 1
            if "functionCall" in part:
                part["thoughtSignature"] = GEMINI_NO_SIGNATURE
            else:
                del part["thoughtSignature"]
    return removed


class GeminiTurn:
    """One model response, put together from the chunks of its stream.

    Text that arrives in several chunks becomes one part. A function call
    stays the part it arrived as, with its thought signature beside it.
    """

    def __init__(self):
        self.parts = []
        self.finish_reason = None
        self.finish_message = None
        self.block_reason = None
        self.continuation_token = None
        self.id = None
        # Token counts are cumulative within a stream, so the last one stands.
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.output_tokens = 0
        self.thinking_tokens = 0

    def add(self, chunk):
        """Adds one chunk. Returns its new text as ("thinking" | "text", text) pairs."""

        if isinstance(chunk.get("error"), dict):
            raise gemini_error(None, chunk)
        self.id = chunk.get("responseId") or self.id
        block = (chunk.get("promptFeedback") or {}).get("blockReason")
        if block:
            self.block_reason = block
        usage = chunk.get("usageMetadata")
        if usage:

            def count(name):
                value = usage.get(name)
                return value if isinstance(value, int) else 0

            self.prompt_tokens = count("promptTokenCount") + count("toolUsePromptTokenCount")
            self.cached_tokens = count("cachedContentTokenCount")
            self.thinking_tokens = count("thoughtsTokenCount")
            # The candidates count leaves thinking out; both are billed as output.
            self.output_tokens = count("candidatesTokenCount") + self.thinking_tokens
        deltas = []
        for candidate in (chunk.get("candidates") or [])[:1]:
            self.finish_reason = candidate.get("finishReason") or self.finish_reason
            self.finish_message = candidate.get("finishMessage") or self.finish_message
            self.continuation_token = candidate.get("continuationToken") or self.continuation_token
            for part in (candidate.get("content") or {}).get("parts") or []:
                delta = self.add_part(part)
                if delta:
                    deltas.append(delta)
        return deltas

    def add_part(self, part):
        text = part.get("text")
        if not isinstance(text, str) or "functionCall" in part:
            self.parts.append(copy.deepcopy(part))
            return None
        thought = bool(part.get("thought"))
        last = self.parts[-1] if self.parts else None
        if last is not None and isinstance(last.get("text"), str) and "functionCall" not in last and bool(last.get("thought")) == thought:
            # A signature can come on a later chunk of the same text, even an empty one.
            last["text"] += text
            if part.get("thoughtSignature"):
                last["thoughtSignature"] = part["thoughtSignature"]
        else:
            self.parts.append(copy.deepcopy(part))
        return ("thinking" if thought else "text", text) if text else None

    def join(self, later):
        """Adds the response that continued this one after a CONTINUATION."""

        for part in later.parts:
            self.add_part(part)
        self.finish_reason = later.finish_reason
        self.finish_message = later.finish_message
        self.block_reason = later.block_reason
        self.continuation_token = later.continuation_token
        # The first request's prompt is the size of the conversation.
        self.output_tokens += later.output_tokens
        self.thinking_tokens += later.thinking_tokens

    @property
    def finished(self):
        return bool(self.finish_reason or self.block_reason)

    @property
    def continues(self):
        return self.finish_reason == "CONTINUATION" and bool(self.continuation_token)


class GeminiGenerateContentClient:
    """Gemini models through the Gemini API's generateContent.

    Requests and responses are translated to and from Responses items:

    - The leading developer message is the system instruction. Later developer
      messages (compaction summaries, resume notes) become user text.
    - A thought summary becomes a ``reasoning`` item. The thought signature of
      the part that follows it goes in ``encrypted_content``, which redaction
      leaves alone, and returns to the API on that same part.
    - ``functionCall`` and ``functionResponse`` parts become ``function_call``
      and ``function_call_output`` items. An image that ``view_image`` loads
      goes inside the function response it belongs to.

    The API has no setting for one tool call at a time; the harness runs the
    calls of a response in order.
    """

    provider = "gemini"

    def __init__(
        self,
        api_key=None,
        *,
        reasoning_effort=None,
        trace=None,
        image_max_bytes=GEMINI_IMAGE_MAX_BYTES,
        transport=None,
        sleep=time.sleep,
    ):
        self.api_key = (api_key or os.environ.get(API_KEY_NAMES["gemini"], "")).strip()
        if not self.api_key:
            raise RuntimeError(f"{API_KEY_NAMES['gemini']} is not set.")
        self.reasoning_effort = reasoning_effort
        self.trace = trace or (lambda message: None)
        self.image_max_bytes = image_max_bytes
        self.http = httpx.Client(timeout=GEMINI_TIMEOUT, transport=transport)
        self.sleep = sleep
        self._images = {}

    def create(self, **request):
        model = request["model"]
        body = self.generate_request(request)
        for attempt in range(GEMINI_FINISH_RETRIES + 1):
            try:
                turn = self.send(model, body)
            except GeminiError as exc:
                if not gemini_signature_error(exc) or not without_signatures(body["contents"]):
                    raise
                self.trace(GEMINI_SIGNATURE_REJECTED)
                turn = self.send(model, body)
            if turn.finish_reason not in GEMINI_RETRY_FINISH:
                break
            if attempt < GEMINI_FINISH_RETRIES:
                self.trace(f"[gemini] The response ended with {turn.finish_reason}; sending the request again.")
        return self.response(turn, model)

    def send(self, model, body):
        """One model turn: the request, and the requests that continue a long answer."""

        turn = self.request(model, body)
        for _ in range(GEMINI_MAX_CONTINUATIONS):
            if not turn.continues:
                break
            turn.join(self.request(model, {**body, "continuationToken": turn.continuation_token}))
        return turn

    def request(self, model, body):
        """One streamed response. Retries rate limits, server errors, and dropped connections."""

        attempt = 0
        while True:
            turn = GeminiTurn()
            try:
                with self.http.stream(**gemini_stream_request(model, body, self.api_key)) as response:
                    if response.status_code != 200:
                        raise gemini_error(response.status_code, response.read().decode("utf-8", "replace"))
                    for line in response.iter_lines():
                        chunk = gemini_stream_chunk(line)
                        if chunk is not None:
                            turn.add(chunk)
                if not turn.finished:
                    raise GeminiError("The Gemini API closed the stream before the response finished.", retryable=True)
                return turn
            except (GeminiError, httpx.TransportError) as exc:
                if attempt >= GEMINI_MAX_RETRIES or not gemini_retryable(exc):
                    raise
                delay = gemini_retry_delay(attempt, exc)
                attempt += 1
                self.trace(
                    f"[gemini] {type(exc).__name__}: {exc} Retrying in {delay:.0f} s "
                    f"(attempt {attempt} of {GEMINI_MAX_RETRIES})."
                )
                self.sleep(delay)

    def generate_request(self, request):
        """The generateContent request body for a Responses-style request."""

        model = request["model"]
        system, contents = self.contents(request.get("input") or [])
        left_out = leave_out_oldest_gemini_images(contents)
        if left_out:
            self.trace(f"[gemini] Left out the {left_out} oldest images to stay within the request size limit.")
        # A project made after October 2026 logs requests unless one says not to.
        body = {"contents": contents, "store": False}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        thinking = {"includeThoughts": True}
        effort = (request.get("reasoning") or {}).get("effort") or self.reasoning_effort
        level = gemini_thinking_level(model, effort)
        if level:
            thinking["thinkingLevel"] = level
        config = {"thinkingConfig": thinking}
        if request.get("max_output_tokens"):
            # Thinking counts against this limit.
            config["maxOutputTokens"] = int(request["max_output_tokens"])
        text_format = (request.get("text") or {}).get("format") or {}
        if text_format.get("type") == "json_schema":
            config["responseMimeType"] = "application/json"
            config["responseJsonSchema"] = text_format["schema"]
        body["generationConfig"] = config
        tools = request.get("tools")
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": tool["name"],
                            "description": tool.get("description") or tool["name"],
                            "parametersJsonSchema": tool["parameters"],
                        }
                        for tool in tools
                    ]
                }
            ]
        return body

    def contents(self, items):
        """Split Responses items into a system instruction and generateContent turns."""

        system_parts = []
        contents = []
        names = {}
        signature = None  # of the reasoning item just before the part it belongs to
        response = None  # the function response an image that follows it joins

        def add(role, parts):
            if not parts:
                return
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": list(parts)})

        def add_response(part):
            # The function responses of a turn stay together, ahead of any other part.
            if contents and contents[-1]["role"] == "user":
                parts = contents[-1]["parts"]
                index = max((i for i, other in enumerate(parts) if "functionResponse" in other), default=-1) + 1
                parts.insert(index, part)
            else:
                contents.append({"role": "user", "parts": [part]})

        for item in items:
            item_type = item.get("type")
            role = item.get("role")
            if item_type == "reasoning":
                signature = item.get("encrypted_content") or None
                continue
            if item_type == "function_call":
                call_id = item.get("call_id") or item.get("id")
                names[call_id] = item.get("name")
                call = {"name": item.get("name"), "args": tool_input(item.get("arguments"))}
                if call_id and not str(call_id).startswith(GEMINI_LOCAL_CALL_ID):
                    call["id"] = call_id
                first = not (contents and contents[-1]["role"] == "model" and any("functionCall" in part for part in contents[-1]["parts"]))
                part = {"functionCall": call}
                if signature or first:
                    part["thoughtSignature"] = signature or GEMINI_NO_SIGNATURE
                add("model", [part])
                response = None
            elif item_type == "function_call_output":
                call_id = item.get("call_id")
                text, images = self.tool_output(item.get("output"))
                response = {"name": names.get(call_id) or "tool", "response": {"output": text}}
                if call_id and not str(call_id).startswith(GEMINI_LOCAL_CALL_ID):
                    response["id"] = call_id
                if images:
                    response["parts"] = images
                add_response({"functionResponse": response})
            elif role in {"developer", "system"}:
                text = content_text(item.get("content"))
                if not contents:
                    system_parts.append(text)
                elif text.strip():
                    add("user", [{"text": text}])
                response = None
            elif role == "assistant":
                parts = self.parts(item.get("content"))
                if signature and parts:
                    parts[-1]["thoughtSignature"] = signature
                add("model", parts)
                response = None
            elif role == "user":
                parts = self.parts(item.get("content"))
                images = [part for part in parts if "inlineData" in part]
                if response is not None and images:
                    # The image view_image loaded is that tool call's result.
                    response.setdefault("parts", []).extend(images)
                    note = "\n".join(part["text"] for part in parts if "text" in part)
                    if note:
                        response["response"]["image"] = note
                else:
                    add("user", parts)
                response = None
            signature = None
        return "\n\n".join(part for part in system_parts if part), contents

    def tool_output(self, output):
        """A tool's output as text and images. The modeling agent's tools return a list of both."""

        if not isinstance(output, list):
            return str(output or ""), []
        parts = self.parts(output)
        text = "\n".join(part["text"] for part in parts if "text" in part)
        return text, [part for part in parts if "inlineData" in part]

    def parts(self, content):
        if isinstance(content, str):
            return [{"text": content}] if content.strip() else []
        parts = []
        for part in content or []:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in {"input_text", "output_text", "text"}:
                text = str(part.get("text") or "")
                if text.strip():
                    parts.append({"text": text})
            elif part_type == "input_image":
                parts.append(self.image_part(str(part.get("image_url") or "")))
        return parts

    def image_part(self, url):
        if not (url.startswith("data:") and ";base64," in url):
            return {"text": f"[Image at {url}]"}
        header, data = url.split(",", 1)
        media_type = header[len("data:"):].split(";", 1)[0]
        media_type, data = self.fit_image(media_type, data)
        return {"inlineData": {"mimeType": media_type, "data": data}}

    def fit_image(self, media_type, data):
        """The image as Gemini accepts it: PNG, JPEG, or WebP, within the size
        limit. The result is the same every time for the same image, so earlier
        turns are sent unchanged."""

        key = hashlib.sha256(f"{media_type},{data}".encode("ascii")).hexdigest()
        if key in self._images:
            return self._images[key]
        raw = base64.b64decode(data)
        fitted = (media_type, data)
        if media_type not in GEMINI_IMAGE_TYPES or len(raw) > self.image_max_bytes:
            try:
                image = Image.open(io.BytesIO(raw))
            except (OSError, ValueError):
                image = None  # not an image PIL reads: sent as it is, for the API to judge
            if image is not None:
                with image:
                    if image.mode not in {"RGB", "RGBA", "L", "LA"}:
                        image = image.convert("RGBA")
                    while True:
                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        fitted_type = "image/png"
                        if buffer.tell() > self.image_max_bytes:
                            buffer = io.BytesIO()
                            image.convert("RGB").save(buffer, format="JPEG", quality=90)
                            fitted_type = "image/jpeg"
                        if buffer.tell() <= self.image_max_bytes or max(image.size) <= 64:
                            break
                        size = (max(1, int(image.width * 0.7)), max(1, int(image.height * 0.7)))
                        image = image.resize(size, Image.Resampling.LANCZOS)
                    fitted = (fitted_type, base64.b64encode(buffer.getvalue()).decode("ascii"))
        self._images[key] = fitted
        return fitted

    def response(self, turn, model):
        """A response in Responses items from a finished turn."""

        if turn.block_reason:
            raise ModelRefusal(f"{model} declined this request (reason: {turn.block_reason}).")
        reason = turn.finish_reason
        if reason in GEMINI_REFUSAL_REASONS:
            raise ModelRefusal(f"{model} declined this request (reason: {reason}). {turn.finish_message or ''}".strip())
        if reason in GEMINI_RETRY_FINISH or reason in {"MISSING_THOUGHT_SIGNATURE", "TOO_MANY_TOOL_CALLS", "CONTINUATION"}:
            raise RuntimeError(f"{model} did not finish its response ({reason}). {turn.finish_message or ''}".strip())

        output = []
        summary = []
        texts = []
        for part in turn.parts:
            text = part.get("text")
            call = part.get("functionCall")
            if part.get("thought") and call is None:
                if text:
                    summary.append({"type": "summary_text", "text": text})
                continue
            signature = part.get("thoughtSignature")
            if signature or summary:
                output.append({"type": "reasoning", "summary": summary, "encrypted_content": signature or None})
                summary = []
            if call is not None:
                output.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id") or f"{GEMINI_LOCAL_CALL_ID}{uuid4().hex}",
                        "name": call.get("name"),
                        "arguments": json.dumps(call.get("args") or {}),
                    }
                )
            elif text:
                texts.append(text)
                output.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                )
        if summary:
            output.append({"type": "reasoning", "summary": summary, "encrypted_content": None})
        incomplete = reason == "MAX_TOKENS"
        self.trace(
            f"[usage] {model} input={turn.prompt_tokens - turn.cached_tokens} "
            f"cache_read={turn.cached_tokens} output={turn.output_tokens} "
            f"thinking={turn.thinking_tokens} stop={reason}"
        )
        return SimpleNamespace(
            id=turn.id or f"gemini_{uuid4().hex}",
            model=model,
            output=output,
            output_text="".join(texts),
            status="incomplete" if incomplete else "completed",
            incomplete_details={"reason": "max_output_tokens"} if incomplete else None,
            # In the OpenAI shape: the input count includes the tokens read from the cache.
            usage=SimpleNamespace(
                input_tokens=turn.prompt_tokens,
                input_tokens_details=SimpleNamespace(cached_tokens=turn.cached_tokens),
                output_tokens=turn.output_tokens,
                output_tokens_details=SimpleNamespace(reasoning_tokens=turn.thinking_tokens),
                total_tokens=turn.prompt_tokens + turn.output_tokens,
            ),
        )

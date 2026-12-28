"""Modeling tools, workspace, cancellation and progress events for the shared agent loop."""

from __future__ import annotations

import base64
import contextlib
import copy
import io
import json
import linecache
import os
import signal
import sys
import threading
import traceback
import uuid
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType

from PIL import Image

# A compiled build has these modules built in; a source checkout finds them
# beside this package.
if "__compiled__" not in globals():
    _RECONSTRUCTION_DIR = str(Path(__file__).resolve().parent.parent / "reconstruction_agent")
    if _RECONSTRUCTION_DIR not in sys.path:
        sys.path.append(_RECONSTRUCTION_DIR)

import agent_context  # noqa: E402
import llm_client  # noqa: E402
from agent_context import (
    CONTEXT_WINDOW, CONTEXT_COMPACTION_THRESHOLD, CONTEXT_COMPACTION_TARGET_RATIO, COMPACT_MAX_TOKENS,
    COMPACT_REASONING_EFFORT, TOOL_OUTPUT_MAX_CHARS, SUMMARY_INPUT_MAX_CHARS,
    CHARS_PER_TOKEN, COMPACT_MAX_TOKENS_CEILING, COMPACTION_SUMMARY_PREFIX, IMAGE_TOKEN_ESTIMATE,
    MESSAGE_OVERHEAD_TOKENS, MIN_TAIL_MESSAGES, compaction_output_truncated, estimate_content_tokens,
    estimate_text_tokens, include_preceding_response_context, is_compaction_summary_message,
    is_context_window_error, protected_head_end,
    align_tail_start_for_tool_groups, find_parent_tool_call, tool_call_ids,
)
import agent_transcript as transcript
from agent_transcript import Redactor, function_tool, is_secret_field_name, unmatched_function_calls
from agent_engine import (
    AgentEngine, RecursiveTrace, send_request, AgentFrame, ToolInvocation, RLMError, RLMInputError, RLMUsageError,
    RLMBudgetExceeded, RLMProviderError, TurnLimitReached, validate_recursive_messages,
)

CONTEXT_COMPACTION_ENABLED = os.getenv("CONTEXT_COMPACTION", "1").strip().lower() not in {"0", "false", "no"}
COMPACT_MODEL = os.getenv("COMPACT_MODEL") or None
STEP_TEXT_MAX_CHARS = 12000
STOP_ERROR = ("Stopped by the user while this call ran; side effects may have occurred. "
              "Check files and running jobs before repeating it.")
DEFAULT_MAX_TURNS = 500
MAX_IMAGES_PER_CALL = 8
REASONING_SUMMARY = "detailed"

# Environment variables with one of these in the name hold credentials.
SENSITIVE_ENVIRONMENT_MARKERS = ("API_KEY", "AUTHORIZATION", "COOKIE", "CREDENTIAL", "PASSWORD", "SECRET", "TOKEN")

COMPACTION_SCHEMA_VERSION = "cryopilot_modeling_compaction_v1"
RESUME_PREFIX = "[SESSION RESUME]"

_redactor = Redactor(json_arguments=True, minimum=6)
redact_labelled_secrets = _redactor.labelled
redact_text = _redactor.text
redact_value = _redactor.value

TOOLS = [
    function_tool("run_code",
        "Execute Python code in the persistent modeling namespace. Globals persist across calls. The "
        "modeling functions, sh, view, rlm, memory_search, and conversation_history are already defined; "
        "tools() lists them and help(name) explains one. The working directory is the project workspace. "
        "Functions that wait (for example wait_for_cryozeta) block inside the call. Images that functions "
        "attach are shown to you after the output. Print focused summaries rather than whole tables or "
        "histories.",
        {"code": {"type": "string", "description": "Python source to execute."}}, ["code"]),
    function_tool("view_image",
        "Load a local image into the conversation so you can inspect it in your next turn. PNG, JPEG, WebP, "
        "and GIF are sent as they are; other formats PIL reads (for example TIFF) are converted to PNG, and "
        "images larger than 2000 px are scaled down.",
        {"image_path": {"type": "string", "description": "Image path, absolute or relative to the project workspace."},
         "prompt": {"type": "string", "description": "Optional text to show with the image."}}, ["image_path"]),
]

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
        return cls(**{k: int(environ.get("MODELING_RLM_" + k.upper(), v)) for k, v in asdict(cls()).items()})

@dataclass
class TurnResult:
    outcome: str  # "completed" | "interrupted" | "error"
    text: str  # final answer, or the redacted error message
    # The exception that ended an "error" turn, as raised (not wrapped); None
    # otherwise. Its message, args, and body are redacted in place; its
    # request, response, and cause chain are not and must not be shown.
    error: BaseException | None = None

class CompactionSummaryError(agent_context.SummaryError):
    """Keep the raw output when the provider returned an invalid summary."""

def compact_configuration() -> dict:
    return dict(enabled=CONTEXT_COMPACTION_ENABLED, context_window=CONTEXT_WINDOW,
                threshold=CONTEXT_COMPACTION_THRESHOLD, target_ratio=CONTEXT_COMPACTION_TARGET_RATIO,
                compact_model=COMPACT_MODEL, max_output_tokens=COMPACT_MAX_TOKENS, reasoning_effort=COMPACT_REASONING_EFFORT)

def new_session(store, *, model: str, provider: str, reasoning_effort: str | None,
                root: Path, workspace: Path, client=None) -> str:
    """Save the configured budgets as hard ceilings for this session."""
    reasoning = None if provider == "ollama" else {"summary": REASONING_SUMMARY}
    if reasoning and reasoning_effort:
        reasoning["effort"] = str(reasoning_effort)
    manifest = dict(agent="modeling", root=str(Path(root).resolve()), workspace=str(Path(workspace).resolve()))
    compact = compact_configuration()
    if provider == "ollama" and hasattr(client, "compaction"):
        compact.update(client.compaction())
    return store.create_session(provider=provider, model=model, reasoning=reasoning, manifest=manifest,
                                compact_config=compact, recursion_config=asdict(Limits.from_environment()),
                                status="initializing")

def scrub_environment(environ=None) -> dict[str, str]:
    """Remove credential variables from the environment and return them."""

    environ = os.environ if environ is None else environ
    return {name: environ.pop(name) for name in list(environ) if is_sensitive_environment_name(name)}

def is_sensitive_environment_name(name) -> bool:
    upper = str(name).upper()
    return "AUTH" in upper.split("_") or any(tag in upper for tag in SENSITIVE_ENVIRONMENT_MARKERS)

def truncate_middle(text, max_chars) -> str:
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max(0, max_chars - head - 40)
    return text[:head] + "\n...[truncated]...\n" + (text[-tail:] if tail else "")

message_text = transcript.assistant_text

def reasoning_text(item) -> str:
    texts = []
    for entry in item.get("summary") or []:
        if isinstance(entry, dict):
            texts.append(str(entry.get("text") or ""))
        elif isinstance(entry, str):
            texts.append(entry)
    return "\n\n".join(text for text in texts if text.strip())

def call_id_of(call) -> str:
    return str(call.get("call_id") or call.get("id") or "")

def clip_text(text, key, max_chars=None) -> str:
    return transcript.clip_text(text, key, TOOL_OUTPUT_MAX_CHARS if max_chars is None else max_chars)

def stopped_outputs(tool_calls, start_index=0, *, error, partial=None) -> list:
    captured = {k: clip_text(partial[k], k) for k in ("stdout", "stderr") if partial and partial.get(k)}
    return transcript.unfinished(tool_calls[start_index:], "interrupted", error,
                                 "Not run, because an earlier call in the same turn was stopped.", captured)

def failed_outputs(tool_calls, start_index, exc, secrets=(), guessed=()) -> list:
    safe = redact_text(f"{type(exc).__name__}: {truncate_middle(str(exc), 1000)}", secrets, guessed)
    return transcript.unfinished(tool_calls[start_index:], "tool_exception",
                                 f"The harness failed while running this call ({safe}); side effects may have occurred.",
                                 "Not run, because an earlier call in the same turn failed.")

def content_search_text(content) -> str:
    return "\n".join(str(part) for part in agent_context.content_parts(content, "[image]"))

def message_search_text(message) -> str:
    parts = [message.get("role") or message.get("type")]
    if message.get("type") == "reasoning":
        parts.append(reasoning_text(message))
    parts.append(content_search_text(message.get("content")))
    parts.extend(agent_context.as_text(message[k]) for k in ("name", "arguments", "output") if message.get(k))
    return "\n".join(str(part) for part in parts if part)

def estimate_message_tokens(message) -> int:
    total = agent_context.base_message_tokens(message)
    if message.get("type") == "reasoning":
        total += estimate_text_tokens(reasoning_text(message))
    return total

def estimate_messages_tokens(messages) -> int:
    return sum(map(estimate_message_tokens, messages))

def find_tail_start(messages, head_end, token_budget) -> int:
    return agent_context.find_tail_start(messages, head_end, token_budget, estimate=estimate_message_tokens)

SUMMARY_ARRAYS = {
    "inputs": dict(name=str, path=str, description=str),
    "map_and_hand": str,
    "cryozeta_jobs": dict(job_id=str, status=str, purpose=str, results=list, next_action=str),
    "candidates": dict(name=str, path=str, source=str, notes=str),
    "model_versions": dict(path=str, derived_from=str, change=str, scores=list, status=str),
    "decisions": agent_context.DECISION,
    **agent_context.SUMMARY_TAIL,
}

_summary = agent_context.SummaryFormat(COMPACTION_SCHEMA_VERSION, SUMMARY_ARRAYS, truncate_middle,
                                       redact_labelled_secrets, reasoning=reasoning_text)
COMPACTION_JSON_SCHEMA = _summary.schema
empty_compaction_summary = _summary.empty
validate_compaction_summary = _summary.validate
normalize_compaction_summary = _summary.normalize
content_to_summary_text = _summary.content
serialize_message_for_summary = _summary.serialize
message_preview = _summary.preview

def serialize_messages_for_summary(messages):
    return _summary.history(messages, SUMMARY_INPUT_MAX_CHARS)

def compaction_summary_from_message(message):
    return agent_context.summary_from_message(message, validate_compaction_summary)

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

def build_fallback_summary(turns, reason, previous_summary=None, *, branch_call_id=None) -> dict:
    summary = _summary.fallback(previous_summary, reason)
    summary["current_stage"] = (
        f"The automatic summary failed; {len(turns)} older message(s) were compacted without one. "
        "Check the workspace files and job status before acting."
    )
    notes = _summary.conclusions(map(message_text, turns))
    notes.extend(f"Recent message: {message_preview(message, 220)}" for message in turns[-8:])
    if branch_call_id is None:
        notes.append("The exact older messages remain in the session: find them with memory_search(term) and read "
                     "them with conversation_history(start, end).")
    else:
        notes.append("The exact older messages of this sub-agent remain in the session: "
                     f"read them with rlm.history({branch_call_id}).")
    if getattr(reason, "raw_output", None) is not None:
        raw = redact_labelled_secrets(truncate_middle(str(reason.raw_output), 4000))
        notes.append(f"Raw output of the last invalid summary attempt: {raw}")
    summary["resume_notes"] = notes
    if not summary["next_actions"]:
        summary["next_actions"].append("List the workspace outputs and check job status with run_code before deciding the next step.")
    summary["memory_search_terms"] = list(summary["memory_search_terms"]) or ["outputs/", "error", "job", "score"]
    return summary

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

class RecursiveAgent(RecursiveTrace):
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
        self.__name__ = self.__qualname__ = "rlm"
        self._harness = harness

    def __call__(self, task):
        return self._harness._run_child_call(task)

    def _session(self):
        return self._harness.store, self._harness.session_id, self._harness._redact

class EnvironmentHooks:
    """Expose only the callbacks and credentials needed by the modeling tools."""

    def __init__(self, harness, secrets):
        self.secrets = MappingProxyType(dict(secrets))
        self.step_started = harness._step_started
        self.step_finished = harness._step_finished
        self.get_state = harness._get_state
        self.set_state = harness._set_state
        self.app_request = harness._app_request

class ModelingHarness(AgentEngine):
    """One modeling session: the namespace, the transcript, and the model loop."""

    def __init__(self, *, client, model: str, store, session_id: str, root: Path,
                 workspace: Path, emit=None, before_model_request=None, secrets=None,
                 limits: Limits | None = None, environment_factory=None,
                 instructions: str | None = None, child_overlay: str | None = None,
                 context_window: int | None = None, max_images_per_call: int = MAX_IMAGES_PER_CALL,
                 app_requests=None, resume_instructions: str = ""):
        self.client, self.model, self.tools = client, model, TOOLS
        self.store, self.session_id = store, session_id
        self.root, self.workspace = Path(root).resolve(), Path(workspace).resolve()
        self.emit_callback, self.before_model_request = emit, before_model_request
        self.app_requests = app_requests
        # Extra developer text for the resume note (the app adds conventions old sessions lack).
        self.resume_instructions = str(resume_instructions or "").strip()
        self.secrets = dict(secrets or {})
        self.sensitive_values: list[str] = []
        self.guessed_sensitive_values = list(dict.fromkeys(
            v for k, v in os.environ.items() if v and is_secret_field_name(k)))
        for value in self.secrets.values():
            self.register_sensitive_value(value)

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
        if session.provider == "ollama" and hasattr(client, "compaction"):
            compact.update(client.compaction())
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

        self.open_events: dict[str, tuple[str, str | None]] = {}
        self.steps: dict[str, tuple[str, str | None, ToolInvocation | None]] = {}
        self.tool_stack: list[ToolInvocation] = []
        self.turn_calls = self.turn_child_model_turns = 0
        self.root_turn_item_id: int | None = None
        self.code_files: list[str] = []
        self.interrupted_partial: dict | None = None
        self.stop_requested = False
        self.turn_pending = False  # a message saved by accept_turn waits for run_turn
        self.closed = False

        self.rlm = RecursiveAgent(self)
        self.hooks = EnvironmentHooks(self, self.secrets)
        self.bindings = dict(rlm=self.rlm, memory_search=self.memory_search,
                             conversation_history=self.conversation_history)
        # The environment can access persisted state during construction.
        snapshot = store.load_snapshot(session_id)
        self._load_snapshot(snapshot)
        self.namespace = environment_factory(
            root=self.root, workspace=self.workspace, hooks=self.hooks, extra=dict(self.bindings)
        )
        self.namespace.update(self.bindings)
        if snapshot.conversation_items:
            self._resume()

    def memory_search(self, term, limit=20):
        """Search all turns, including compacted ones. Use conversation_history(index, index + 1) for a match."""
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
        """Return a detached slice of the full transcript, including compacted items and images."""
        return copy.deepcopy(self.full_history[start:end])

    def register_sensitive_value(self, value) -> None:
        """Redact ``value`` everywhere from now on (as a substring once it has 6 characters)."""

        value = str(value or "")
        if value and value not in self.sensitive_values:
            self.sensitive_values.append(value)

    def accept_turn(self, content: str, delivery_id: str | None = None) -> None:
        """Save a user message (with the app's ``delivery_id``) as the next turn; ``run_turn()`` runs it.

        The app acknowledges a message only after this, so a saved delivery is
        never lost in a crash.
        """

        if self.closed:
            raise RuntimeError("This harness is closed.")
        self._repair_unmatched_calls()
        message = {"role": "user", "content": str(content)}
        if not self.full_history:
            items, origin = [{"role": "developer", "content": self.instructions}, message], "bootstrap"
        else:
            items, origin = [message], "resume"
        self.root_turn_item_id = self._append_root(items, origin, delivery_id=delivery_id)[-1]
        self.turn_pending = True

    def resume_unanswered_turn(self, item_id: int) -> bool:
        """Resume only an untouched submission explicitly resent by the app."""
        snapshot = self.store.load_snapshot(self.session_id)
        if snapshot.session.status in ("interrupted", "error"):
            return False
        # On restart we append a developer note. Any other later item means
        # the model already responded or the conversation has moved on.
        for item in reversed(snapshot.active_items):
            if item.payload.get("role") == "developer":
                continue
            if item.id != item_id or item.origin == "steer" or item.payload.get("role") != "user":
                return False
            self.root_turn_item_id = item_id
            self.turn_pending = True
            return True
        return False

    def discard_turn(self, message: str = "Stopped by the user.") -> TurnResult:
        """End an accepted turn without running it (a Stop that came first)."""

        self.turn_pending = False
        self._settle("interrupted", message)
        return TurnResult("interrupted", message)

    def run_turn(self, content: str | None = None) -> TurnResult:
        """Run the agent on one user message until it answers, is stopped, or fails.

        Without ``content`` it runs the message saved by ``accept_turn``.
        """

        if self.closed:
            raise RuntimeError("This harness is closed.")
        if content is None and not self.turn_pending:
            raise RuntimeError("No user message was accepted for this turn.")
        self.turn_calls = self.turn_child_model_turns = 0
        self.stop_requested = False
        with self._sigint(self._on_stop_signal):
            return self._run_turn(content)

    def _run_turn(self, content):
        try:
            if content is not None:
                self.accept_turn(content)
            self.turn_pending = False
            self.store.set_status(self.session_id, "running")
            response = self._run_frame(self._root_frame())
            text = self._redact_text(llm_client.response_text(response))
            self.store.set_status(self.session_id, "completed")
            return TurnResult("completed", text)
        except KeyboardInterrupt:
            message = "Stopped by the user."
            self._settle("interrupted", message)
            return TurnResult("interrupted", message)
        except BaseException as exc:
            if isinstance(exc, TurnLimitReached):
                message = str(exc)
            else:
                message = self._provider_error(exc)
                print(self._redact_text(traceback.format_exc()), file=sys.stderr, flush=True)
            self._settle("error", message)
            return TurnResult("error", message, self._redact_exception(exc))

    def _redact_exception(self, exc):
        """Preserve provider status and retry metadata while scrubbing display fields."""
        with contextlib.suppress(Exception):
            exc.args = tuple(self._redact(x) if isinstance(x, (str, dict, list, tuple)) else x for x in exc.args)
        for name in ("message", "body"):
            value = getattr(exc, name, None)
            if isinstance(value, (str, dict, list)):
                with contextlib.suppress(Exception):
                    setattr(exc, name, self._redact(value))
        return exc

    def close(self) -> None:
        """Release the harness. The store stays open; it belongs to the caller."""

        self.closed = True
        self.tool_stack.clear()
        self.steps.clear()
        for filename in self.code_files:
            linecache.cache.pop(filename, None)
        self.code_files.clear()

    @contextlib.contextmanager
    def _sigint(self, handler):
        """Only the main thread may trap SIGINT. Preserve a caller's explicit ignore."""
        previous = None
        if threading.current_thread() is threading.main_thread():
            with contextlib.suppress(ValueError, OSError):
                current = signal.getsignal(signal.SIGINT)
                if current is not None and current != signal.SIG_IGN:
                    previous = signal.signal(signal.SIGINT, handler)
        try:
            yield
        finally:
            if previous is not None:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(signal.SIGINT, previous)

    def _shielded(self):
        return self._sigint(signal.SIG_IGN)

    def _on_stop_signal(self, signum, frame):
        self.stop_requested = True
        raise KeyboardInterrupt

    def _check_stop(self):
        if self.stop_requested:
            raise KeyboardInterrupt

    def _redact(self, value):
        return redact_value(value, self.sensitive_values, guessed=self.guessed_sensitive_values)

    def _redact_text(self, text):
        return redact_text(text, self.sensitive_values, self.guessed_sensitive_values)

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
        """Close outstanding events innermost first, stopping at the enclosing call."""
        if call_id is not None and call_id not in self.open_events:
            return
        for later in reversed(list(self.open_events)):
            if later == call_id:
                break
            name, parent = self.open_events[later]
            self._emit_tool_output(name, later, text, [], False, parent)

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
        # Capture bytes now. Later steps can overwrite the same path.
        urls = []
        seen = {url for _, url in invocation.images} if invocation else set()
        for image in images or ():
            path = self.workspace / image
            url = image_data_url(path)
            if url is None:
                continue
            urls.append(url)
            if invocation and url not in seen:
                invocation.images.append((str(path), url))
                seen.add(url)
        text = str(text or "")
        try:
            # Redact the parsed value, so an escaped secret inside the JSON still matches.
            text = json.dumps(self._redact(json.loads(text)), ensure_ascii=False)
        except ValueError:
            text = self._redact_text(text)
        self._emit_tool_output(name, step_id, truncate_middle(text, STEP_TEXT_MAX_CHARS), urls, ok, parent)
        self._check_stop()

    def _app_request(self, kind, payload, timeout=30.0):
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
        self.last_summary = compaction_summary_from_message(snapshot.last_summary)
        self.compactions = transcript.compaction_history(snapshot)

    def _append_root(self, items, origin, frame=None, *, delivery_id=None):
        items = self._redact(list(items))
        new_ids, _ = self.store.append_items_and_checkpoint(
            self.session_id, origin, items, active_item_ids=list(self.active_item_ids),
            last_summary_item_id=self.last_summary_item_id, durable_state=self._durable_state(),
            delivery_id=delivery_id)
        self.active_item_ids.extend(new_ids)
        self.active_messages.extend(items)
        self.full_history.extend(copy.deepcopy(items))
        return list(new_ids)

    def _checkpoint(self):
        self.store.save_checkpoint(self.session_id, list(self.active_item_ids),
                                   last_summary_item_id=self.last_summary_item_id, durable_state=self._durable_state())

    def _resume(self):
        error = "The process stopped before this sub-agent finished. It was not resumed or replayed."
        recovered = self.store.recover_incomplete_recursive_calls(
            self.session_id, error={"type": "process_interrupted", "message": error})
        items = stopped_outputs(unmatched_function_calls(self.active_messages),
                                error="The process stopped before this call finished; side effects may have occurred. "
                                      "Check the workspace files and running jobs before repeating it.")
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
        if self.resume_instructions:
            text += f"\n\n{self.resume_instructions}"
        return {"role": "developer", "content": text}

    def _repair_unmatched_calls(self):
        pending = unmatched_function_calls(self.active_messages)
        if pending:
            error = "This call did not finish; side effects may have occurred. Check before repeating it."
            self._append_root(stopped_outputs(pending, error=error), "tool")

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
                error = self._redact_text(f"[modeling-harness] cleanup failed: {exc}\n{traceback.format_exc()}")
                print(error, file=sys.stderr, flush=True)
                return

    def _settle_once(self, status, message):
        connection = getattr(self.store, "connection", None)
        if connection is not None and connection.in_transaction:
            connection.rollback()
        self.tool_stack.clear()
        self.steps.clear()
        self._close_events_after(None, message)
        # The store is authoritative: a Stop can land after a commit and
        # before the in-memory copy was updated.
        self._load_snapshot(self.store.load_snapshot(self.session_id))
        self.store.recover_incomplete_recursive_calls(self.session_id, error={"type": status, "message": message})
        pending = unmatched_function_calls(self.active_messages)
        if pending:
            outputs = (stopped_outputs(pending, error=STOP_ERROR) if status == "interrupted"
                       else self._failed_outputs(pending, RuntimeError(message)))
            self._append_root(outputs, "tool")
        self.store.set_status(self.session_id, status, last_error=message)

    def _instructions_with_paths(self, text):
        return (
            f"{str(text).rstrip()}\n\n"
            f"Agent root directory: {self.root}\n"
            f"Project workspace: {self.workspace}\n"
            "Python code runs with the project workspace as its working directory, so relative paths "
            "resolve against it. Read inputs from and write every artifact into that workspace, using "
            "paths such as 'outputs/daq' and 'outputs/render.png'."
        )

    def _create(self, request, parent):
        return send_request(self.client, request, self._redact, self.before_model_request,
                            lambda record: self._emit("usage", **record, parent=parent), self._check_stop)

    def _generate_summary(self, frame, turns):
        branch = frame.recursive_call_id
        request = agent_context.build_summary_request(
            model=self.compact_model or self.model, max_tokens=self.compact_max_tokens,
            schema_name=COMPACTION_SCHEMA_VERSION, schema=COMPACTION_JSON_SCHEMA,
            instructions="Summarize earlier agent turns as one schema-valid JSON checkpoint.",
            prompt=build_summary_prompt(turns, frame.last_summary, branch_call_id=branch),
            description="Durable cryo-EM modeling state for continuing after context compaction.")
        return agent_context.request_summary(
            partial(self._request, frame), request, "Sub-agent compaction" if branch else "Compaction summary",
            reasoning_effort=self.compact_reasoning_effort, max_tokens=self.compact_max_tokens,
            validate=validate_compaction_summary, budget_error=RLMBudgetExceeded, summary_error=CompactionSummaryError)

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
        return agent_context.summary_message(summary, note)

    execute_raw = True
    pin_user_task = True
    _estimate = staticmethod(estimate_message_tokens)
    _child_state = _durable_state

    summary_format = _summary
    _fallback_summary = staticmethod(build_fallback_summary)

    def _provider_error(self, exc):
        return self._short_error(f"{type(exc).__name__}: {exc}")

    def _root_frame(self):
        return AgentFrame("root", self.active_messages, frame_id=self.session_id, root_turn_item_id=self.root_turn_item_id,
                          active_item_ids=self.active_item_ids, last_summary=self.last_summary)

    def _compact_root(self, force=False, reason="threshold"):
        return self._compact(self._root_frame(), force, reason)

    def _compacted(self, frame, message, metrics):
        if frame.kind == "root":
            self.active_item_ids = frame.active_item_ids
            self.full_history.append(copy.deepcopy(message))
            self.compactions.append(metrics)
            self.last_summary = frame.last_summary
            self.active_messages = frame.messages

    def _stopped_outputs(self, calls):
        return stopped_outputs(calls, partial=self._redact(self.interrupted_partial), error=STOP_ERROR)

    def _failed_outputs(self, calls, exc):
        return failed_outputs(calls, 0, exc, self.sensitive_values, self.guessed_sensitive_values)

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
        stdout, stderr = io.StringIO(), io.StringIO()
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
            # SystemExit and cancellation raised by agent code are tool failures.
            result = dict(ok=False, stdout=stdout.getvalue(), stderr=stderr.getvalue(), traceback=traceback.format_exc())
        finally:
            # Agent code may shadow or delete these names; they stay harness-owned.
            self.namespace.update(self.bindings)
        if self.stop_requested:
            # Agent code swallowed the Stop.
            invocation.partial = {"stdout": stdout.getvalue(), "stderr": stderr.getvalue()}
            raise KeyboardInterrupt
        return transcript.clip_output(self.namespace, result, TOOL_OUTPUT_MAX_CHARS)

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
        return [transcript.image_message(text, [url for _, url in shown])]

    def _view_image(self, image_path, prompt=""):
        if not image_path:
            return {"ok": False, "error": "image_path is required."}, [], []
        path = self.workspace / Path(str(image_path)).expanduser()
        if not path.is_file():
            return {"ok": False, "error": f"Image not found: {path}"}, [], []
        url = image_data_url(path)
        if url is None:
            return {"ok": False, "error": f"Not a readable image file: {path}"}, [], []
        mime_type = url[5:].split(";", 1)[0]
        text = prompt or f"Image loaded from {path}. Inspect it and use it in your next response."
        message = transcript.image_message(text, [url])
        result = dict(ok=True, path=str(path), mime_type=mime_type, bytes=path.stat().st_size,
                      message="Image added to the conversation.")
        return result, [message], [url]

    def _task_messages(self, task):
        if isinstance(task, str):
            if not task.strip():
                raise RLMInputError("rlm task must not be empty.")
            return [{"role": "user", "content": task}], task
        if not isinstance(task, list) or not task:
            raise RLMInputError("rlm task must be a string or a non-empty list of messages.")
        normalized = validate_recursive_messages(task)
        text = "\n\n".join(content_search_text(message.get("content")) for message in normalized)
        return normalized, text

    def _run_child_call(self, task):
        invocation = self.tool_stack[-1] if self.tool_stack else None
        if invocation is None or invocation.name != "run_code":
            raise RLMUsageError("rlm can only be called from code run by run_code.")
        messages, text = self._task_messages(task)
        return self._run_child(invocation, self.child_instructions, messages, text)

    @contextlib.contextmanager
    def _child_scope(self, frame, invocation, task_text):
        frame.event_parent = f"rlm_{frame.frame_id}"
        self._emit_tool_call("rlm", frame.event_parent, {"task": task_text}, invocation.call_id)
        yield

    def _child_finished(self, frame, invocation, text, ok):
        self._close_events_after(frame.event_parent, "This step did not finish.")
        self._emit_tool_output("rlm", frame.event_parent, text, [], ok, invocation.call_id)

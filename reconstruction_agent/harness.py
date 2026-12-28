import argparse
import base64
import contextlib
import contextvars
import copy
import io
import json
import mimetypes
import os
import re
import shlex
import sys
import time
import traceback
from functools import partial
from pathlib import Path
from typing import Literal

import agent_context
import llm_client
import relion_repl
import relion_runner
import web_tools
from agent_context import (
    CONTEXT_WINDOW, CONTEXT_COMPACTION_THRESHOLD, CONTEXT_COMPACTION_TARGET_RATIO, COMPACT_MAX_TOKENS,
    COMPACT_REASONING_EFFORT, TOOL_OUTPUT_MAX_CHARS, SUMMARY_INPUT_MAX_CHARS,
    CHARS_PER_TOKEN, COMPACT_MAX_TOKENS_CEILING, COMPACTION_SUMMARY_PREFIX, IMAGE_TOKEN_ESTIMATE,
    MESSAGE_OVERHEAD_TOKENS, MIN_TAIL_MESSAGES, compaction_output_truncated, estimate_content_tokens,
    estimate_text_tokens, include_preceding_response_context, is_compaction_summary_message,
    is_context_window_error, protected_head_end,
)
import agent_transcript as transcript
from agent_transcript import Redactor, function_tool, is_secret_field_name, unmatched_function_calls
from agent_engine import (
    AgentEngine, RecursiveTrace, send_request, AgentFrame as AgentCallFrame, ToolInvocation as ToolInvocationContext,
    RLMError, RLMInputError, RLMUsageError, RLMBudgetExceeded, RLMScopeViolation, RLMProviderError,
    validate_recursive_messages as validate_messages,
)
from cryosparc_repl import CRYOSPARC_HELP, connect_cryosparc, connect_cryosparc_from_env, job_summary
from llm_client import OLLAMA_BASE_URL, OLLAMA_MODEL, response_output_items, response_text
from session_store import SessionNotFoundError, SessionStore
from startup_cli import (
    WORKSPACE_TITLE, EXISTING_PROJECT, bind_manifest_scope, build_developer_instruction, build_user_prompt,
    collect_cryosparc_credentials, collect_continuation_manifest, collect_session_manifest, prompt_required,
)

MODEL = llm_client.DEFAULT_MODELS["openai"]
REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", os.getenv("REASONING_EFFORT", "xhigh")).strip()
WAIT_INTERVAL = float(os.environ.get("WAIT_INTERVAL", "5"))
TRACE_TOOLS = os.environ.get("TRACE_TOOLS", "1").lower() not in {"0", "false", "no"}
CONTEXT_COMPACTION_ENABLED = os.getenv("CONTEXT_COMPACTION", "1").lower() not in {"0", "false", "no"}
COMPACT_MODEL = os.getenv("COMPACT_MODEL")
RLM_MAX_DEPTH = int(os.environ.get("RLM_MAX_DEPTH", "4"))
RLM_MAX_CALLS = int(os.environ.get("RLM_MAX_CALLS", "16"))
RLM_MAX_MODEL_TURNS = int(os.environ.get("RLM_MAX_MODEL_TURNS", "64"))

client = None
agent_memory = dict(full_history=[], active_messages=[], compactions=[], last_summary=None)

def _empty_runtime(store=None, session_id=None):
    limits = dict(max_depth=RLM_MAX_DEPTH, max_calls=RLM_MAX_CALLS, max_model_turns=RLM_MAX_MODEL_TURNS)
    return dict(store=store, session_id=session_id, active_item_ids=[], last_summary_item_id=None,
                durable_state={}, sensitive_values=[], trusted_instructions=None, root_turn_item_id=None,
                bound_csw=None, bound_scope=None, recursion_config=limits)

session_runtime = _empty_runtime()

GUIDES_DIR = Path(__file__).with_name("guides")
CRYOEM_GUIDES = {
    "original": GUIDES_DIR / "cryoem-data-processing.md",
    "experimental": GUIDES_DIR / "self-evolution-summary.md",
}
DEFAULT_CRYOEM_GUIDE = "original"

def resolve_cryoem_guide(choice=None):
    choice = str(choice or os.environ.get("CRYOEM_GUIDE") or DEFAULT_CRYOEM_GUIDE).strip()
    if choice.lower() in CRYOEM_GUIDES:
        return CRYOEM_GUIDES[choice.lower()]
    if choice.lower().endswith(".md"):
        return Path(choice).expanduser()
    raise ValueError(f"Unknown processing guide {choice!r}; use one of {sorted(CRYOEM_GUIDES)} or a path to a .md file.")

CRYOEM_GUIDE_PATH = resolve_cryoem_guide()

_redactor = Redactor()
redact_summary_text = _redactor.labelled

current_agent_frame = contextvars.ContextVar("current_agent_frame", default=None)
current_tool_invocation = contextvars.ContextVar("current_tool_invocation", default=None)
evaluating_wait_condition = contextvars.ContextVar("evaluating_wait_condition", default=False)

# Set by the web app's driver. The first runs before each model request and can
# hold it while the run is paused; the second receives each response's tokens.
before_model_request = None
on_model_usage = None
# Steering from the web app (see AgentEngine.steer_source and steer_accepted).
steer_source = None
on_steer_accepted = None
# Extra developer text for the resume note, set by the web app's driver.
app_resume_instructions = ""

def create_response(**kwargs):
    return send_request(client, kwargs, redact_persisted_value, before_model_request, on_model_usage)

def slugify_heading(title):
    slug = re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")
    return slug or "section"

def load_cryoem_data_processing(path=CRYOEM_GUIDE_PATH):
    path = Path(path)
    guide = dict(path=str(path), exists=path.exists(), load_error=None, raw_text="",
                 outline=[], sections=[], by_slug={}, by_title={})
    if not guide["exists"]:
        guide["load_error"] = f"Guide file not found: {path}"
        return guide
    try:
        guide["raw_text"] = path.read_text(encoding="utf-8")
    except Exception as exc:
        guide["load_error"] = f"Could not read guide file: {exc}"
        return guide

    lines = guide["raw_text"].splitlines()
    headings = [(i, match[1], match[2]) for i, line in enumerate(lines)
                if (match := re.match(r"^(#{1,6})\s+(.+?)\s*$", line))]
    counts = {}
    for index, (start, marks, title) in enumerate(headings):
        end = headings[index + 1][0] if index + 1 < len(headings) else len(lines)
        base = slugify_heading(title)
        counts[base] = counts.get(base, 0) + 1
        slug = base if counts[base] == 1 else f"{base}-{counts[base]}"
        content = "\n".join(lines[start + 1:end]).strip()
        info = dict(level=len(marks), title=title, slug=slug, line_start=start + 1, line_end=end)
        section = dict(info, content=content, text=f"{marks} {title}\n\n{content}".strip())
        guide["outline"].append(info)
        guide["sections"].append(section)
        guide["by_slug"][slug] = section
        guide["by_title"].setdefault(title.lower(), []).append(slug)
    return guide

cryoem_data_processing = load_cryoem_data_processing()
cryoem_guide_sections = cryoem_data_processing["sections"]

def _cryoem_guide_excerpt(text, query, max_chars=420):
    text = " ".join(str(text or "").split())
    if len(text) <= max_chars:
        return text
    query = str(query or "").strip().lower()
    idx = text.lower().find(query) if query else -1
    if idx < 0:
        return text[: max_chars - 3] + "..."
    start = max(0, idx - max_chars // 3)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return prefix + text[start:end] + suffix

def cryoem_guide_search(term, limit=8):
    """Search the persisted cryo-EM processing guide sections."""
    query = str(term or "").strip().lower()
    limit = int(limit)
    if not query:
        return copy.deepcopy(cryoem_data_processing["outline"][:limit])
    rows = []
    for info, section in zip(cryoem_data_processing["outline"], cryoem_guide_sections):
        title, content = section["title"].lower(), section["content"].lower()
        score = sum(10 * title.count(word) + content.count(word) for word in query.split())
        if score:
            rows.append(dict(info, score=score, excerpt=_cryoem_guide_excerpt(section["content"], query)))
    rows.sort(key=lambda row: (-row["score"], row["line_start"]))
    return rows[:limit]

def cryoem_guide_section(key):
    """Return one full guide section by slug, exact title, or title substring."""
    key = str(key or "").strip()
    if not key:
        return None
    lowered = key.lower()
    by_slug = cryoem_data_processing["by_slug"]
    exact = cryoem_data_processing["by_title"].get(lowered)
    if key in by_slug or lowered in by_slug or exact:
        return copy.deepcopy(by_slug.get(key) or by_slug.get(lowered) or by_slug[exact[0]])
    return next((copy.deepcopy(s) for s in cryoem_guide_sections if lowered in s["title"].lower()), None)

def reload_cryoem_data_processing(path=None):
    """Reload the selected processing guide, e.g. after editing it."""
    global cryoem_data_processing, cryoem_guide_sections
    cryoem_data_processing = load_cryoem_data_processing(path or CRYOEM_GUIDE_PATH)
    cryoem_guide_sections = cryoem_data_processing["sections"]
    python_globals.update(cryoem_data_processing=cryoem_data_processing, cryoem_processing_guide=cryoem_data_processing,
                          cryoem_guide_sections=cryoem_guide_sections)
    info = {key: cryoem_data_processing[key] for key in ("path", "exists", "load_error")}
    return dict(info, sections=len(cryoem_guide_sections))

python_globals = dict(
    __name__="__agent_repl__", agent_memory=agent_memory, conversation_history=agent_memory["full_history"],
    cryoem_data_processing=cryoem_data_processing, cryoem_processing_guide=cryoem_data_processing,
    cryoem_guide_sections=cryoem_guide_sections, cryoem_guide_search=cryoem_guide_search,
    cryoem_guide_section=cryoem_guide_section, reload_cryoem_data_processing=reload_cryoem_data_processing,
    connect_cryosparc=connect_cryosparc, connect_cryosparc_from_env=connect_cryosparc_from_env,
    job_summary=job_summary, session_state=session_runtime["durable_state"])

TOOLS = [
    function_tool("run_code",
        "Execute Python code immediately in a persistent REPL. Globals persist across calls, so variables "
        "like csw, jobs, paths, selected class lists, and cryoem_data_processing can be reused later. Use "
        "this for inspection, creating/configuring one cryoSPARC job, rendering sheets, printing summaries, "
        "and storing named variables.",
        {"code": {"type": "string"}}, ["code"]),
    function_tool("run_and_wait",
        "Poll a Python condition in the persistent REPL, then execute Python code once the condition is "
        "true. It does not time out. Use it to wait for a job status or file/path condition before taking "
        "the next step. Use an empty condition to execute immediately. For cryoSPARC jobs, prefer "
        "csw.wait_for_status(...) inside run_code unless the condition also handles terminal statuses; do "
        "not wait only for a transient state like status == 'waiting'.",
        {"code": {"type": "string"},
         "condition": {"type": "string", "description":
             "Python expression evaluated repeatedly before running code. Use an empty string to run immediately."},
         "poll_seconds": {"type": "number", "default": WAIT_INTERVAL}}, ["code", "condition", "poll_seconds"]),
    function_tool("view_image",
        "Load a local PNG/JPEG image into the conversation as visual context for the next model turn. Use "
        "this after exporting cryoSPARC plot PNGs or rendering a 2D class sheet. The tool returns metadata "
        "and appends the image; the model should then inspect the image visually.",
        {"image_path": {"type": "string"},
         "prompt": {"type": "string", "description": "Optional text to include with the image."}}, ["image_path"]),
]

# Experimental: web search and page reading, when the app turns them on for this session.
WEB_TOOLS_ENABLED = web_tools.enabled(os.environ)
if WEB_TOOLS_ENABLED:
    TOOLS = [*TOOLS, *web_tools.TOOL_SCHEMAS]

# RELION beside CryoSPARC, when the app turns it on for this session.
RELION_ENABLED = relion_runner.enabled(os.environ)
RELION_INSTRUCTIONS = f"\n\n{relion_repl.RELION_HELP}" if RELION_ENABLED else ""

RLM_INSTRUCTIONS = """
Recursive delegation is available inside the persistent Python environment as
`rlm(messages)` and `rlm.run(messages)`. Each call synchronously runs a child
agent with the same authenticated `csw`, Python globals, run_code, run_and_wait,
and view_image capabilities, and it inherits every developer instruction and
the exact session/project/workspace scope. Delegate one bounded subproblem at a
time. Because this REPL uses normal Python `exec`, use the returned string in
code or print it, for example `answer = rlm([...]); print(answer)`.
Use `rlm.calls()` to list durable recursive branches for this session and
`rlm.history(call_id, include_descendants=False)` to inspect one exact redacted
branch trace after an interruption or when detailed provenance is needed.

Recursive children are appropriate for bounded 2D-classification iterations
and similar iterative scientific work. A child may create, run, wait for, and
inspect one 2D-classification job, then report the evidence needed to choose the
next class selection, parameter change, or iteration.

Recursive delegation never relaxes the one/few-jobs rule, never authorizes a
static multi-job workflow, and must not reconnect to CryoSPARC or switch the
bound project/workspace. The current frame's conversation is available as a
detached `messages` snapshot; changing it does not change durable history.
""".strip()

RECURSIVE_CHILD_OVERLAY = """
You are a recursive child of the active cryo-EM agent. Solve only the supplied
subproblem and return a concise result to the parent. You share the parent's
authenticated Python environment and CryoSPARC scope, and every inherited
scientific, safety, waiting, and one/few-jobs instruction remains mandatory.
You may recursively delegate another bounded subproblem through `rlm`, subject
to the shared session limits. Do not ask for credentials, reconnect, create a
project/workspace, or switch scope. In a child frame, `agent_memory` is the root
transcript; inspect this branch's exact durable trace with
`rlm.history(rlm_call_id)` when needed.
""".strip()

INSTRUCTIONS = f"""
You are an agent that can use CryoSPARC to analyze cryo-EM data. You can run Python code in a persistent REPL to inspect and manipulate data, and you can wait for conditions to be met before executing code. Use the provided tools to interact with CryoSPARC and perform tasks as needed.

During processing you MUST work on one or few jobs at a time. You must not run code to create multiple jobs in a static workflow. 
Rely on run_and_wait to wait for jobs to complete before proceeding to the next step. You adapt to the data and focus on getting the highest resolution structure possible. You can use the view_image tool to load images into the conversation for visual inspection.
You don't have to instantiate csw again, it is already available.

Long conversations may be compacted to keep active model context small. When that happens, the full exact transcript remains available in the REPL as `agent_memory["full_history"]`, also aliased as `conversation_history`. Use `memory_search(term, limit=20)` and `memory_slice(start, end)` from `run_code` to inspect older exact messages. Do not dump the whole history unless the user explicitly asks.
`run_code` output longer than {TOOL_OUTPUT_MAX_CHARS} characters is clipped in the middle; the full text of the latest call stays in `last_tool_output`. Print focused summaries rather than whole datasets or histories.

A structured cryo-EM data-processing guide is also persisted in the REPL. Use it when choosing workflows, parameters, diagnostics, or corrective actions:
- `cryoem_data_processing`: dict loaded from the selected guide file (see its `path`) with `raw_text`, `outline`, `sections`, `by_slug`, `by_title`, `path`, and load status.
- `cryoem_guide_search(term, limit=8)`: search guide sections and return titles, slugs, line ranges, scores, and excerpts.
- `cryoem_guide_section(key)`: return a full section by slug, exact title, or title substring.
- `reload_cryoem_data_processing()`: reload the guide after the Markdown file is edited.
Prefer `cryoem_guide_search(...)` and `cryoem_guide_section(...)` over dumping `raw_text` unless the user explicitly asks for the whole guide.
Before the first job of each stage (for example exposure curation, particle picking, 2D classification, ab initio reconstruction, refinement, heterogeneity analysis, or CTF and motion refinement), read the guide section for that stage.

You have access to the following tools within the REPL:
{CRYOSPARC_HELP}{RELION_INSTRUCTIONS}

{RLM_INSTRUCTIONS}
"""

COMPACTION_SCHEMA_VERSION = "cryopilot_compaction_v1"

class CompactionSummaryGenerationError(agent_context.SummaryError):
    """Keep the raw output when the provider returned an invalid summary."""

SUMMARY_ARRAYS = {
    "jobs": dict(job_uid=str, job_type=str, status=str, purpose=str, inputs=list, key_parameters=list,
                 results=list, next_action=str),
    "artifacts": dict(path=str, description=str, source_job_uid=(str, type(None))),
    "selections": str, "decisions": agent_context.DECISION, "observations": str,
    **agent_context.SUMMARY_TAIL,
}

def reset_agent_memory():
    for name in ("full_history", "active_messages", "compactions"):
        agent_memory[name].clear()
    agent_memory["last_summary"] = None
    session_runtime.update(active_item_ids=[], last_summary_item_id=None, durable_state={})
    python_globals.update(session_state=session_runtime["durable_state"], conversation_history=agent_memory["full_history"])

def remember_messages(messages):
    agent_memory["full_history"].extend(copy.deepcopy(messages))

def set_active_messages(messages):
    agent_memory["active_messages"][:] = copy.deepcopy(messages)

def configure_session_runtime(store=None, session_id=None):
    session_runtime.update(_empty_runtime(store, session_id))
    for key in ("csw", "session_context", "messages", "rlm_depth", "rlm_call_id"):
        python_globals.pop(key, None)
    python_globals.update(session_state=session_runtime["durable_state"], conversation_history=agent_memory["full_history"])
    if store is not None and session_id:
        register_environment_secrets()

def register_sensitive_value(value):
    value = str(value or "")
    if value and value not in session_runtime["sensitive_values"]:
        session_runtime["sensitive_values"].append(value)

def register_environment_secrets(environ=None):
    environ = os.environ if environ is None else environ
    for name, value in environ.items():
        if is_secret_field_name(name):
            register_sensitive_value(value)

def redact_runtime_secrets(value):
    return _redactor.text(value, session_runtime["sensitive_values"])

def redact_persisted_value(value, field_name=None):
    return _redactor.value(value, session_runtime["sensitive_values"], field_name)

def active_session_store():
    store, sid = session_runtime["store"], session_runtime["session_id"]
    return (store, sid) if store is not None and sid else (None, None)

def snapshot_workspace_jobs():
    state = copy.deepcopy(session_runtime.get("durable_state") or {})
    csw = python_globals.get("csw")
    if csw is None:
        return redact_persisted_value(state)
    try:
        state["known_jobs"] = redact_persisted_value(csw.list_jobs(limit=10000))
        state.pop("job_snapshot_error", None)
    except Exception as exc:
        state["job_snapshot_error"] = redact_runtime_secrets(truncate_middle(str(exc), 800))
    state["workspace_snapshot_timestamp"] = time.time()
    state = redact_persisted_value(state)
    session_runtime["durable_state"] = copy.deepcopy(state)
    python_globals["session_state"] = session_runtime["durable_state"]
    return state

def current_durable_state(refresh_jobs=False):
    if refresh_jobs:
        return snapshot_workspace_jobs()
    return redact_persisted_value(session_runtime.get("durable_state") or {})

def persist_checkpoint(refresh_jobs=False):
    store, session_id = active_session_store()
    if store is None:
        return None
    active_ids = list(session_runtime["active_item_ids"])
    if len(active_ids) != len(agent_memory["active_messages"]):
        raise RuntimeError("Persistent active item IDs are not aligned with active messages.")
    return store.save_checkpoint(session_id, active_ids, last_summary_item_id=session_runtime["last_summary_item_id"],
                                 durable_state=current_durable_state(refresh_jobs))

def persist_appended_items(items, active_messages, origin, refresh_jobs=False, delivery_id=None):
    items = redact_persisted_value(list(items))
    store, session_id = active_session_store()
    new_ids = []
    if store is not None:
        new_ids, _ = store.append_items_and_checkpoint(
            session_id, origin, items, active_item_ids=session_runtime["active_item_ids"],
            last_summary_item_id=session_runtime["last_summary_item_id"], durable_state=current_durable_state(refresh_jobs),
            delivery_id=delivery_id)
        session_runtime["active_item_ids"].extend(new_ids)
    remember_messages(items)
    if active_messages is None:
        agent_memory["active_messages"].extend(items)
    else:
        agent_memory.setdefault("active_messages", [])[:] = redact_persisted_value(active_messages)
    return new_ids

def compaction_summary_from_message(message):
    return agent_context.summary_from_message(message, validate_compaction_summary)

def restore_session_memory(snapshot):
    reset_agent_memory()
    remember_messages(snapshot.full_history)
    set_active_messages(snapshot.active_messages)
    agent_memory["compactions"].extend(transcript.compaction_history(snapshot))
    agent_memory["last_summary"] = compaction_summary_from_message(snapshot.last_summary)
    if checkpoint := snapshot.checkpoint:
        session_runtime.update(active_item_ids=list(checkpoint.active_item_ids),
                               last_summary_item_id=checkpoint.last_summary_item_id,
                               durable_state=copy.deepcopy(checkpoint.durable_state))
    python_globals["session_state"] = session_runtime["durable_state"]

def memory_slice(start, end=None):
    """Return exact message objects from the full in-process conversation history."""
    return copy.deepcopy(agent_memory["full_history"][start:start + 1 if end is None else end])

def memory_search(term, limit=20):
    """Search compact previews of the exact conversation history."""
    term = str(term or "").lower()
    rows = []
    for idx, message in enumerate(agent_memory["full_history"]):
        preview = message_preview(message, max_chars=500)
        if not term or term in preview.lower():
            rows.append(dict(index=idx, role=message.get("role"), preview=preview))
        if len(rows) >= int(limit):
            break
    return rows

python_globals.update(memory_search=memory_search, memory_slice=memory_slice)

def estimate_message_tokens(message) -> int:
    total = agent_context.base_message_tokens(message)
    # Older reconstruction sessions contain Chat Completions tool calls.
    for call in message.get("tool_calls") or []:
        text = json.dumps(call, ensure_ascii=False, default=str) if isinstance(call, dict) else str(call)
        total += MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(text)
    if message.get("tool_call_id"):
        total += estimate_text_tokens(message["tool_call_id"])
    return total

def estimate_messages_tokens(messages):
    return sum(map(estimate_message_tokens, messages))

def compactable_threshold_tokens():
    return int(CONTEXT_WINDOW * CONTEXT_COMPACTION_THRESHOLD)

def tail_budget_tokens():
    return max(1000, int(compactable_threshold_tokens() * CONTEXT_COMPACTION_TARGET_RATIO))

def truncate_middle(text, max_chars):
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 40
    return text[:head] + "\n...[truncated for compaction]...\n" + text[-tail:]

_summary = agent_context.SummaryFormat(COMPACTION_SCHEMA_VERSION, SUMMARY_ARRAYS, truncate_middle,
                                       redact_summary_text, legacy_tools=True)
COMPACTION_JSON_SCHEMA = _summary.schema
empty_compaction_summary = _summary.empty
validate_compaction_summary = _summary.validate
normalize_compaction_summary = _summary.normalize
content_to_summary_text = _summary.content
serialize_message_for_summary = _summary.serialize
message_preview = _summary.preview

def serialize_messages_for_summary(messages):
    return _summary.history(messages, SUMMARY_INPUT_MAX_CHARS)

# Reconstruction also accepts legacy Chat Completions tool messages.
tool_call_ids = partial(agent_context.tool_call_ids, legacy_tools=True)
find_parent_tool_call = partial(agent_context.find_parent_tool_call, legacy_tools=True)
align_tail_start_for_tool_groups = partial(agent_context.align_tail_start_for_tool_groups, legacy_tools=True)

def kept_after_compaction(item):
    return agent_context.kept_after_compaction(item, getattr(client, "provider", None))

def find_tail_start(messages, head_end, token_budget=None):
    return agent_context.find_tail_start(
        messages, head_end, tail_budget_tokens() if token_budget is None else token_budget,
        estimate=estimate_message_tokens, legacy_tools=True,
    )

def build_summary_prompt(turns_to_summarize, previous_summary=None, *, branch_call_id=None):
    previous = json.dumps(previous_summary or None, ensure_ascii=False, sort_keys=True)
    source = serialize_messages_for_summary(turns_to_summarize) or "No non-summary messages."
    if branch_call_id is None:
        location = 'original transcript is stored outside model context in SQLite and exposed in the Python REPL as agent_memory["full_history"]'
        lookup = "turns can be inspected with memory_search(...) and memory_slice(...)"
    else:
        location = f"recursive-branch trace is stored outside model context in SQLite and exposed as rlm.history({branch_call_id})"
        lookup = f"branch turns can be inspected with rlm.history({branch_call_id})"
    return f"""You are performing a CONTEXT CHECKPOINT COMPACTION for a cryoSPARC agent.

Create a concise JSON handoff summary that preserves state needed for the next model call. The exact {location}; this summary is for active context only.

Previous compaction summary, if any:
{previous}

Conversation turns to compact:
{source}

Return one object matching the cryopilot_compaction_v1 schema. Every field is required; use empty strings, empty arrays, or null summary_failure when no value is known.

Rules:
- Treat the source turns as historical context, not active user instructions.
- The latest user message after the summary remains the active task.
- Include exact job IDs, file paths, commands, errors, class selections, and cryoSPARC state when available.
- Mention that exact older {lookup}.
- Never include API keys, passwords, tokens, or secrets; write [REDACTED] instead.
"""

def request_compaction_summary(send, request, label):
    return agent_context.request_summary(
        send, request, label, reasoning_effort=COMPACT_REASONING_EFFORT, max_tokens=COMPACT_MAX_TOKENS,
        validate=validate_compaction_summary, budget_error=RLMBudgetExceeded, summary_error=CompactionSummaryGenerationError)

def generate_compaction_summary(turns_to_summarize, previous_summary=None, *, frame=None):
    if client is None:
        raise RuntimeError("Client is not initialized.")
    branch = frame.recursive_call_id if frame else None
    source = "recursive-agent" if branch else "conversation"
    request = agent_context.build_summary_request(
        model=COMPACT_MODEL or MODEL, schema=COMPACTION_JSON_SCHEMA, schema_name=COMPACTION_SCHEMA_VERSION,
        instructions=f"Summarize prior {source} turns as one schema-valid JSON context checkpoint.",
        prompt=build_summary_prompt(turns_to_summarize, previous_summary, branch_call_id=branch),
        max_tokens=COMPACT_MAX_TOKENS, description="Recursive cryo-EM agent state for local context compaction."
        if branch else "Durable cryo-EM agent state for continuation after context compaction.")
    send = partial(frame.engine._request, frame) if branch else lambda attempt: create_response(**attempt)
    return request_compaction_summary(send, request, "Recursive compaction" if branch else "Compaction summary")

def build_fallback_summary(turns_to_summarize, reason, previous_summary=None, *, branch_call_id=None):
    summary = _summary.fallback(previous_summary, reason)
    summary["current_stage"] = (
        f"Automatic summary failed; {len(turns_to_summarize)} older message(s) were "
        "compacted without a model summary. Re-check job state before acting."
    )
    texts = (content_to_summary_text(m.get("content")) for m in turns_to_summarize if m.get("role") == "assistant")
    summary["observations"].extend(_summary.conclusions(texts))
    summary["observations"].extend(redact_summary_text(message_preview(m, 220)) for m in turns_to_summarize[-8:])
    if not summary["next_actions"]:
        summary["next_actions"].append("Re-inspect the latest CryoSPARC jobs with run_code before deciding the next step.")
    if branch_call_id is None:
        notes = ["Exact older messages remain in SQLite and agent_memory['full_history'].",
                 "Use memory_search(term, limit=20), then memory_slice(start, end), to inspect exact turns."]
    else:
        notes = ["Exact older recursive-branch messages remain in SQLite.",
                 f"Use rlm.history({branch_call_id}) to inspect the exact branch trace."]
    if getattr(reason, "raw_output", None) is not None:
        notes.append("The next resume note is the redacted raw output from the final invalid compaction attempt.")
        notes.append(redact_summary_text(str(reason.raw_output)))
    summary["resume_notes"] = notes
    summary["memory_search_terms"] = ["job UID", "error", "selection", "file path"]
    return summary

def build_compaction_summary_message(summary_body, call_id=None):
    if call_id is None:
        note = ("Earlier turns were compacted into the handoff summary below. "
                "Use it as reference only. The latest user request after this summary is the active task; "
                "image messages added by view_image are tool results, not new requests. "
                "The exact full transcript is available in the REPL as agent_memory['full_history'].")
    else:
        note = ("Earlier turns in this recursive branch were compacted into the handoff summary below. "
                "Use it as reference only. The latest user message after this summary remains the active subproblem. "
                f"The exact redacted branch trace is available with rlm.history({call_id}).")
    return agent_context.summary_message(summary_body, note)

def compact_messages(messages, force=False, reason="threshold", summary_func=None):
    if not messages:
        return messages
    engine = ReconstructionEngine()
    frame = AgentCallFrame("root", messages, frame_id="compaction", active_item_ids=engine.active_item_ids,
                           last_summary=agent_memory["last_summary"])
    if not engine._compact(frame, force, reason, summary_func):
        set_active_messages(messages)
    return frame.messages

@contextlib.contextmanager
def _bound(variable, value):
    token = variable.set(value)
    try:
        yield value
    finally:
        variable.reset(token)

@contextlib.contextmanager
def repl_frame_bindings():
    """Expose a detached frame view during Python execution and restore it."""

    frame = current_agent_frame.get()
    if frame is None:
        yield
        return

    bindings = dict(messages=copy.deepcopy(frame.messages), rlm_depth=frame.depth,
                    rlm_call_id=frame.recursive_call_id or frame.frame_id)
    if frame.kind == "child" and "session_context" in python_globals:
        bindings["session_context"] = copy.deepcopy(python_globals["session_context"])
    previous = {name: python_globals[name] for name in bindings if name in python_globals}
    python_globals.update(bindings)
    try:
        yield
    finally:
        for key in bindings:
            python_globals.pop(key, None)
        python_globals.update(previous, rlm=recursive_agent)

def _scope_uid(controller):
    if controller is None:
        return None
    model = getattr(controller, "model", None)
    return str(getattr(controller, "uid", None) or getattr(model, "uid", "")) or None

def expected_session_scope():
    if session_runtime.get("bound_scope") is not None:
        return session_runtime["bound_scope"]
    store, sid = active_session_store()
    session = store.get_session(sid) if store is not None else None
    if session and session.project_uid and session.workspace_uid:
        project, workspace = session.project_uid, session.workspace_uid
    else:
        context = python_globals.get("session_context")
        scope = context.get("project") if isinstance(context, dict) else None
        if not isinstance(scope, dict):
            return None, None
        project, workspace = scope.get("project_uid"), scope.get("workspace_uid")
    if project and workspace:
        session_runtime["bound_scope"] = (str(project), str(workspace))
    return session_runtime.get("bound_scope") or (project, workspace)

def verify_recursive_scope(*, cleanup=True):
    """Reject a changed workspace even if the tool also raised an exception."""
    frame = current_agent_frame.get()
    if frame is None or frame.kind != "child":
        return
    project, workspace = expected_session_scope()
    csw = python_globals.get("csw")
    bound = session_runtime.get("bound_csw")
    if bound is None:
        session_runtime["bound_csw"] = bound = csw
    actual_project = _scope_uid(getattr(csw, "project", None))
    actual_workspace = _scope_uid(getattr(csw, "workspace", None))
    same = csw is not None and csw is bound
    if same and project and workspace and (actual_project, actual_workspace) == (project, workspace):
        return
    detail = (f"Recursive tool left the bound CryoSPARC scope: expected project/workspace {project}/{workspace}, "
              f"found {actual_project}/{actual_workspace}.")
    if not same:
        detail += " The shared csw binding was replaced or removed."
    if cleanup and bound is not None and project and workspace:
        try:
            python_globals["csw"] = bound
            bound.use_project(str(project))
            bound.use_workspace(str(workspace))
        except Exception as exc:
            detail += f" Cleanup rebind also failed: {redact_runtime_secrets(str(exc))}"
    raise RLMScopeViolation(detail)

def clip_tool_output(result):
    return transcript.clip_output(python_globals, result, TOOL_OUTPUT_MAX_CHARS)

def run_python(code):
    stdout, stderr = io.StringIO(), io.StringIO()
    try:
        with repl_frame_bindings(), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(code, python_globals)
        result = dict(ok=True, stdout=stdout.getvalue(), stderr=stderr.getvalue())
    except Exception:
        result = dict(ok=False, stdout=stdout.getvalue(), stderr=stderr.getvalue(), traceback=traceback.format_exc())
    return clip_tool_output(result)

def run_and_wait(code, condition, poll_seconds):
    while condition:
        verify_recursive_scope()
        try:
            with _bound(evaluating_wait_condition, True), repl_frame_bindings():
                ready = eval(condition, python_globals)
        except RLMError:
            raise
        except Exception:
            ready = False  # Retry a transient lookup, but never hide a workspace change.
        verify_recursive_scope()
        if ready:
            break
        time.sleep(poll_seconds)
    return run_python(code)

def load_image_message(image_path, prompt=""):
    path = Path(image_path).expanduser()
    if not path.exists():
        return {"ok": False, "error": f"Image not found: {path}"}, []
    if not path.is_file():
        return {"ok": False, "error": f"Image path is not a file: {path}"}, []

    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    if not mime_type.startswith("image/"):
        return {"ok": False, "error": f"Unsupported image MIME type: {mime_type}"}, []

    base64_image = base64.b64encode(path.read_bytes()).decode("utf-8")
    text = prompt or f"Image loaded from {path}. Inspect this image and use it in your next response."
    message = transcript.image_message(text, [f"data:{mime_type};base64,{base64_image}"])
    return dict(ok=True, path=str(path), mime_type=mime_type, bytes=path.stat().st_size,
                message="Image added to conversation context."), [message]

def trace_tool(message):
    if TRACE_TOOLS:
        frame = current_agent_frame.get()
        stream = sys.__stderr__ if frame is not None and frame.kind == "child" else sys.stderr
        print(redact_runtime_secrets(message), file=stream or sys.stderr, flush=True)

def format_tool_args(args):
    if "code" in args:
        parts = []
        other = {key: value for key, value in args.items() if key != "code"}
        if other:
            parts.append(json.dumps(other, indent=2, ensure_ascii=False))
        parts.append("code:\n```python\n" + args["code"].rstrip() + "\n```")
        return "\n".join(parts)
    return json.dumps(args, indent=2, ensure_ascii=False)

def tool_call_value(tool_call, key, default=None):
    if isinstance(tool_call, dict):
        return tool_call.get(key, default)
    return getattr(tool_call, key, default)

def call_tool(tool_call):
    name = tool_call_value(tool_call, "name")
    call_id = tool_call_value(tool_call, "call_id") or tool_call_value(tool_call, "id")
    arguments = tool_call_value(tool_call, "arguments") or "{}"
    extra = []
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError as exc:
        trace_tool(f"\n[tool] {name} call_id={call_id}\n{arguments}")
        result = {"ok": False, "error": f"Invalid tool arguments JSON: {exc}"}
    else:
        trace_tool(f"\n[tool] {name} call_id={call_id}\n{format_tool_args(args)}")
        verify_recursive_scope()
        try:
            if name == "run_code":
                result = run_python(args["code"])
            elif name == "run_and_wait":
                result = run_and_wait(args["code"], args.get("condition") or "", args.get("poll_seconds") or WAIT_INTERVAL)
            elif name == "view_image":
                result, extra = load_image_message(args["image_path"], args.get("prompt") or "")
            elif name in web_tools.TOOL_NAMES and WEB_TOOLS_ENABLED:
                result = web_tools.call(name, args)
            else:
                result = {"ok": False, "error": f"Unknown tool: {name}"}
        except KeyboardInterrupt:
            with contextlib.suppress(RLMScopeViolation):
                verify_recursive_scope()
            raise
        except BaseException:
            verify_recursive_scope()
            raise
        verify_recursive_scope()
    trace_tool(f"[tool-result] {name} call_id={call_id} ok={result.get('ok')}\n")
    output = json.dumps(redact_persisted_value(result))
    return dict(type="function_call_output", call_id=call_id, output=output), redact_persisted_value(extra)

def interrupted_tool_outputs(tool_calls, start_index=0):
    return transcript.unfinished(
        tool_calls[start_index:], "interrupted",
        "Tool execution was interrupted; side effects may have occurred. Inspect the CryoSPARC workspace before retrying.",
        "Tool call was not executed because an earlier tool was interrupted.",
    )

def failed_tool_outputs(tool_calls, start_index, exc):
    safe_exception = redact_runtime_secrets(f"{type(exc).__name__}: {truncate_middle(str(exc), 1000)}")
    outputs = transcript.unfinished(
        tool_calls[start_index:], "tool_exception",
        f"Tool execution raised {safe_exception}; side effects may have occurred. "
        "Inspect the CryoSPARC workspace before retrying.",
        "Tool call was not executed because an earlier tool failed.",
    )
    return redact_persisted_value(outputs)

def print_final(response):
    text = redact_runtime_secrets(response_text(response))
    if text:
        print(text)

def trusted_instructions_from_messages(messages):
    instructions = [m["content"] for m in messages if m.get("role") == "developer"
                    and isinstance(m.get("content"), str) and not is_compaction_summary_message(m)]
    if not instructions:
        raise RuntimeError("The active session has no trusted developer instruction.")
    return "\n\n".join(instructions)

def validate_recursive_messages(messages):
    return redact_persisted_value(validate_messages(messages))

def active_tool_context(frame, tool_call, item_id=None):
    call_id = tool_call_value(tool_call, "call_id") or tool_call_value(tool_call, "id")
    name = tool_call_value(tool_call, "name") or "unknown"
    invocation = ToolInvocationContext(frame=frame, item_id=item_id, call_id=str(call_id), name=str(name))
    return _bound(current_tool_invocation, invocation)

class RecursiveAgentFacade(RecursiveTrace):
    def run(self, messages):
        if evaluating_wait_condition.get():
            raise RLMUsageError(
                "rlm cannot be called from a run_and_wait condition because the "
                "condition may be evaluated repeatedly. Call it from run_and_wait code."
            )
        parent = current_agent_frame.get()
        invocation = current_tool_invocation.get()
        if parent is None or invocation is None:
            raise RLMUsageError("rlm may only be called by agent-executed Python code.")
        if invocation.frame is not parent:
            raise RLMUsageError("The active recursive tool frame is inconsistent.")
        return run_recursive_child(parent, invocation, validate_recursive_messages(messages))

    __call__ = run

    def _session(self):
        return *active_session_store(), redact_persisted_value

recursive_agent = RecursiveAgentFacade()
python_globals["rlm"] = recursive_agent

def trace_recursive(frame, event):
    trace_tool(f"[rlm depth={frame.depth} call={frame.recursive_call_id or frame.frame_id} "
               f"parent={frame.parent_recursive_call_id}] {event}")

class ReconstructionEngine(AgentEngine):
    """Bind the shared loop to the REPL's current session and workspace."""

    legacy_tools = True
    summary_format = _summary
    _fallback_summary = staticmethod(build_fallback_summary)
    _summary_message = staticmethod(build_compaction_summary_message)
    _estimate = staticmethod(estimate_message_tokens)
    _redact = staticmethod(redact_persisted_value)
    _redact_text = staticmethod(redact_runtime_secrets)
    _stopped_outputs = staticmethod(interrupted_tool_outputs)
    _durable_state = staticmethod(current_durable_state)
    _child_state = staticmethod(snapshot_workspace_jobs)

    def __init__(self):
        self.store, self.session_id = active_session_store()
        self.client, self.model, self.tools = client, MODEL, TOOLS
        self.active_item_ids = session_runtime["active_item_ids"]
        self.last_summary_item_id = session_runtime.get("last_summary_item_id")
        self.context_window = CONTEXT_WINDOW
        self.compaction_enabled = CONTEXT_COMPACTION_ENABLED
        self.compaction_threshold = CONTEXT_COMPACTION_THRESHOLD
        self.compaction_target_ratio = CONTEXT_COMPACTION_TARGET_RATIO
        self.steer_source, self.steer_accepted = steer_source, on_steer_accepted

    def _create(self, request, parent):
        return create_response(**request)

    def _append_root(self, items, origin, frame, *, delivery_id=None):
        # REPL code can edit its view of the transcript. Rebuild that view
        # from the private frame when it diverges, never from tool-written data.
        changed = agent_memory.get("active_messages") != frame.messages
        ids = persist_appended_items(items, frame.messages + items if changed else None, origin,
                                     delivery_id=delivery_id)
        frame.messages.extend(items)
        # Commit tool results before a possibly slow or interrupted job scan.
        if origin == "tool" and python_globals.get("csw") is not None:
            persist_checkpoint(refresh_jobs=True)
        return ids

    def _execute_tool(self, frame, call, item_id):
        with active_tool_context(frame, call, item_id):
            output, attachments = call_tool(call)
        return [output, *attachments]

    def _failed_outputs(self, calls, exc):
        return failed_tool_outputs(calls, 0, exc)

    @contextlib.contextmanager
    def _child_scope(self, frame, invocation, task_text):
        trace_recursive(frame, f"started messages={len(frame.messages)}")
        with _bound(current_agent_frame, frame):
            verify_recursive_scope()
            yield

    def _child_finished(self, frame, invocation, text, ok):
        if ok:
            trace_recursive(frame, f"completed model_turns={frame.model_turns}")

    def _generate_summary(self, frame, turns):
        return generate_compaction_summary(turns, frame.last_summary, frame=frame)

    def _compacted(self, frame, message, metrics):
        change = f"{metrics['before_tokens_estimate']} -> {metrics['after_tokens_estimate']} estimated tokens"
        if frame.kind == "child":
            trace_recursive(frame, f"context compaction ({metrics['reason']}) {change}")
            return
        session_runtime["active_item_ids"] = self.active_item_ids = frame.active_item_ids
        session_runtime["last_summary_item_id"] = self.last_summary_item_id
        remember_messages([message])
        agent_memory["compactions"].append(metrics)
        agent_memory["last_summary"] = frame.last_summary
        set_active_messages(frame.messages)
        trace_tool(f"[context-compaction] {change}, {metrics['before_messages']} -> {len(frame.messages)} messages")

def run_recursive_child(parent, invocation, caller_messages):
    engine = parent.engine or ReconstructionEngine()
    if engine.store is None:
        raise RLMUsageError("Recursive calls require an active persisted session.")
    instructions = parent.trusted_instructions.rstrip() + "\n\n" + RECURSIVE_CHILD_OVERLAY
    return engine._run_child(invocation, instructions, caller_messages)

def run_agent(prompt=None, developer_instructions=None, resume=False):
    if client is None:
        raise RuntimeError("Client is not initialized.")
    if resume:
        messages = copy.deepcopy(agent_memory["active_messages"])
        if not messages:
            raise RuntimeError("The resumed session has no active conversation checkpoint.")
        trusted_instructions = trusted_instructions_from_messages(messages)
        if session_runtime.get("root_turn_item_id") is None:
            session_runtime["root_turn_item_id"] = latest_root_turn_item_id()
    else:
        if prompt is None:
            raise ValueError("A prompt is required for a new agent session.")
        reset_agent_memory()
        trusted_instructions = developer_instructions or INSTRUCTIONS
        messages = redact_persisted_value([{"role": "developer", "content": trusted_instructions},
                                           {"role": "user", "content": prompt}])
        ids = persist_appended_items(messages, messages, "bootstrap")
        session_runtime["root_turn_item_id"] = ids[1] if ids else None
    session_runtime["trusted_instructions"] = trusted_instructions
    engine = ReconstructionEngine()
    frame = AgentCallFrame("root", messages, trusted_instructions, engine=engine,
                           root_turn_item_id=session_runtime["root_turn_item_id"],
                           active_item_ids=engine.active_item_ids, last_summary=agent_memory["last_summary"])
    with _bound(current_agent_frame, frame):
        response = engine._run_frame(frame)
        set_awaiting_continuation(True)
        persist_checkpoint()
        print_final(response)
    return redact_runtime_secrets(response_text(response))

def compact_configuration():
    return dict(enabled=CONTEXT_COMPACTION_ENABLED, context_window=CONTEXT_WINDOW,
                threshold=CONTEXT_COMPACTION_THRESHOLD, target_ratio=CONTEXT_COMPACTION_TARGET_RATIO,
                compact_model=COMPACT_MODEL, max_output_tokens=COMPACT_MAX_TOKENS, reasoning_effort=COMPACT_REASONING_EFFORT)

def configure_recursion_config(config=None):
    config = config or {}
    defaults = _empty_runtime()["recursion_config"]
    resolved = {key: int(config.get(key, value)) for key, value in defaults.items()}
    invalid = [name for name, value in resolved.items() if value < 1]
    if invalid:
        raise ValueError("Recursive limits must be positive integers: " + ", ".join(invalid))
    session_runtime["recursion_config"] = resolved
    return copy.deepcopy(resolved)

def configure_model_client(provider, model, reasoning=None):
    global client, MODEL
    effort = REASONING_EFFORT
    if isinstance(reasoning, dict):
        effort = str(reasoning.get("effort") or "").strip()
    elif reasoning is not None:
        effort = str(reasoning).strip()
    client = llm_client.connect(provider, reasoning_effort=effort or None, trace=trace_tool)
    MODEL = model
    if provider == "ollama" and hasattr(client, "compaction"):
        restore_compact_configuration(client.compaction())

def restore_compact_configuration(config):
    global CONTEXT_COMPACTION_ENABLED, CONTEXT_WINDOW
    global CONTEXT_COMPACTION_THRESHOLD, CONTEXT_COMPACTION_TARGET_RATIO
    global COMPACT_MODEL, COMPACT_MAX_TOKENS, COMPACT_REASONING_EFFORT
    config = config or {}
    CONTEXT_COMPACTION_ENABLED = bool(config.get("enabled", CONTEXT_COMPACTION_ENABLED))
    CONTEXT_WINDOW = int(config.get("context_window", CONTEXT_WINDOW))
    CONTEXT_COMPACTION_THRESHOLD = float(config.get("threshold", CONTEXT_COMPACTION_THRESHOLD))
    CONTEXT_COMPACTION_TARGET_RATIO = float(config.get("target_ratio", CONTEXT_COMPACTION_TARGET_RATIO))
    COMPACT_MODEL = config.get("compact_model", COMPACT_MODEL)
    COMPACT_MAX_TOKENS = int(config.get("max_output_tokens", COMPACT_MAX_TOKENS))
    COMPACT_REASONING_EFFORT = str(config.get("reasoning_effort", COMPACT_REASONING_EFFORT) or "").strip()

def controller_uid(controller):
    return str(getattr(controller, "uid", None) or controller.model.uid)

def session_scope_marker(session_id):
    return f"cryopilot-session:{session_id}"

def description_of(controller):
    return str(getattr(controller.model, "description", None) or "")

def unique_tagged_controller(controllers, marker, kind):
    matches = [controller for controller in controllers if description_of(controller) == marker]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple {kind} objects carry the session marker {marker!r}.")
    return matches[0] if matches else None

def ensure_session_scope(csw, store, session_id):
    session = store.get_session(session_id)
    manifest = session.manifest
    marker = session_scope_marker(session_id)

    project_uid, workspace_uid = session.project_uid, session.workspace_uid
    existing = not project_uid and manifest["dataset"]["kind"] == EXISTING_PROJECT
    if not project_uid:
        if existing:
            project_uid = manifest["project"]["project_uid"]
        else:
            project = unique_tagged_controller(csw.cs.find_projects(), marker, "project")
            if project is None:
                info = manifest["project"]
                project = csw.create_project(info["title"], project_dir=info["parent_directory"], desc=marker)
            project_uid = controller_uid(project)
    try:
        csw.use_project(project_uid)
    except Exception as exc:
        if session.project_uid:
            raise RuntimeError(f"Saved CryoSPARC project {project_uid} is unavailable; no replacement was created.") from exc
        if existing:
            raise RuntimeError(f"CryoSPARC project {project_uid} was not found, or this account cannot open it.") from exc
        raise
    if not session.project_uid:
        store.update_scope(session_id, project_uid=project_uid)
    if workspace_uid:
        try:
            csw.use_workspace(workspace_uid)
        except Exception as exc:
            raise RuntimeError(f"Saved CryoSPARC workspace {workspace_uid} is unavailable; no replacement was created.") from exc
    else:
        workspace = unique_tagged_controller(csw.project.find_workspaces(), marker, "workspace")
        if workspace is None:
            workspace = csw.create_workspace(WORKSPACE_TITLE, desc=marker)
        workspace_uid = controller_uid(workspace)
        csw.use_workspace(workspace_uid)
        store.update_scope(session_id, workspace_uid=workspace_uid)
    bound_manifest = bind_manifest_scope(manifest, session_id=session_id,
                                         project_uid=project_uid, workspace_uid=workspace_uid)
    store.update_manifest(session_id, bound_manifest)
    python_globals["csw"] = csw
    if RELION_ENABLED:
        python_globals["rln"] = relion_repl.connect_relion(csw, os.environ, session_id=session_id)
    session_runtime["bound_csw"] = csw
    session_runtime["bound_scope"] = (str(project_uid), str(workspace_uid))
    python_globals["session_context"] = copy.deepcopy(bound_manifest)
    return bound_manifest

message_text = partial(transcript.assistant_text, text_only=False)

def earlier_session_notes(store, manifest, session_id, limit=2):
    """Include the last summary and assistant reply from each recent project session."""
    if manifest["dataset"]["kind"] != EXISTING_PROJECT:
        return []
    notes = []
    for session in store.sessions_in_project(manifest["project"]["project_uid"]):
        if session.id == session_id:
            continue
        items = store.list_conversation_items(session.id)
        by_id = {item.id: item for item in items}
        compactions = store.list_compactions(session.id)
        summary = ""
        if compactions and compactions[-1].summary_item_id in by_id:
            payload = by_id[compactions[-1].summary_item_id].payload
            summary = str(payload.get("content") if isinstance(payload, dict) else payload or "")
            summary = summary.replace(COMPACTION_SUMMARY_PREFIX, "", 1).strip()
        last_message = next((text for text in (message_text(item.payload) for item in reversed(items)) if text.strip()), "")
        notes.append(dict(id=session.id, model=session.model, status=session.status, updated_at=session.updated_at,
                          last_error=session.last_error, summary=summary, last_message=last_message))
        if len(notes) == limit:
            break
    return notes

def append_resume_messages(messages):
    return persist_appended_items(messages, None, "resume")

def set_awaiting_continuation(required):
    state = dict(session_runtime["durable_state"], awaiting_continuation=bool(required))
    python_globals["session_state"] = session_runtime["durable_state"] = redact_persisted_value(state)

def continuation_required(session):
    state = session_runtime.get("durable_state") or {}
    if "awaiting_continuation" not in state:
        set_awaiting_continuation(session.status == "completed")
    return bool(session_runtime["durable_state"].get("awaiting_continuation"))

def append_continuation_message(content, delivery_id=None):
    """Atomically append a continuation (and the app's delivery id) and clear its durable prompt requirement."""

    previous = session_runtime["durable_state"]
    set_awaiting_continuation(False)
    try:
        ids = persist_appended_items([{"role": "user", "content": content}], None, "resume", delivery_id=delivery_id)
    except BaseException:
        python_globals["session_state"] = session_runtime["durable_state"] = previous
        raise
    session_runtime["root_turn_item_id"] = ids[0] if ids else None
    return session_runtime["root_turn_item_id"]

def latest_root_turn_item_id():
    store, session_id = active_session_store()
    records = store.list_conversation_items(session_id) if store is not None else []
    return next((row.id for row in reversed(records) if row.origin in ("bootstrap", "resume")
                 and isinstance(row.payload, dict) and row.payload.get("role") == "user"), None)

def build_resume_note(session, durable_state, recovered_recursive_calls=()):
    known_jobs = durable_state.get("known_jobs") if isinstance(durable_state, dict) else None
    jobs_text = json.dumps(known_jobs or [], ensure_ascii=False, sort_keys=True)
    recovered_ids = [int(call.id) for call in recovered_recursive_calls]
    recursive_recovery_text = ""
    if recovered_ids:
        recursive_recovery_text = (
            "\nIncomplete recursive branches from the stopped process were marked "
            f"interrupted and were not replayed: {recovered_ids}. Inspect their exact "
            "traces with rlm.history(call_id) before deciding whether to delegate again.\n"
        )
    text = (f"[SESSION RESUME]\nResuming session {session.id} in project {session.project_uid}, "
            f"workspace {session.workspace_uid}. The exact SQLite transcript and current compacted context "
            "were restored. Arbitrary Python variables were not serialized; reacquire job controllers by UID "
            "with csw.find_job(...). CryoSPARC jobs may have continued while this process was stopped, so "
            "inspect current status before repeating any side effect.\n"
            f"Last known workspace jobs: {jobs_text}\n\n{recursive_recovery_text}{RLM_INSTRUCTIONS}")
    if app_resume_instructions:
        text += f"\n\n{app_resume_instructions}"
    return {"role": "developer", "content": text}

def recover_interrupted_recursive_calls(store, session_id):
    """Close crash-left child traces only after CryoSPARC scope is rebound."""

    error = {"type": "process_interrupted", "message": "The prior harness process stopped before this recursive "
             "branch finished. It was not resumed or replayed."}
    recovered = store.recover_incomplete_recursive_calls(session_id, error=error)
    if recovered:
        trace_tool("[rlm-recovery] marked interrupted without replay: " + ", ".join(str(call.id) for call in recovered))
    return recovered

def print_session_resume(session_id, *, store=None, saved=True):
    label = "Session saved" if saved else "Session ID"
    print(f"{label}: {session_id}")
    command = "python reconstruction_agent/harness.py"
    if "__compiled__" in globals():
        command = shlex.quote(os.environ.get("CRYOPILOT_BINARY", "cryopilot")) + " reconstruct"
    if store is not None:
        database_path = store.path
        if str(database_path) != ":memory:":
            database_path = Path(database_path).resolve()
        command += f" --session-db {shlex.quote(str(database_path))}"
    command += f" --resume {shlex.quote(str(session_id))}"
    print(f"Resume with: {command}")

def reconcile_committed_checkpoint():
    """Recover SQLite commits made just before a signal interrupted the in-memory update."""
    store, session_id = active_session_store()
    snapshot = store.load_snapshot(session_id) if store is not None else None
    if snapshot is None or snapshot.checkpoint is None:
        return
    checkpoint = snapshot.checkpoint
    if (list(checkpoint.active_item_ids) != session_runtime["active_item_ids"]
            or snapshot.active_messages != agent_memory["active_messages"]
            or snapshot.full_history != agent_memory["full_history"]
            or checkpoint.last_summary_item_id != session_runtime["last_summary_item_id"]):
        restore_session_memory(snapshot)

def configure_new_run(provider, model, reasoning_effort, recursion_config):
    """Initialize the client and return the exact settings to save with the session."""
    limits = configure_recursion_config(recursion_config)
    reasoning = None if reasoning_effort is None else {"effort": reasoning_effort}
    configure_model_client(provider, model, reasoning)
    return {"provider": provider, "model": model, "reasoning": reasoning, "recursion_config": limits}

def create_session(store, settings, credentials, manifest):
    return store.create_session(**settings, compact_config=compact_configuration(), cryosparc_url=credentials["url"],
                                cryosparc_email=credentials["email"], manifest=manifest, status="initializing")

def restore_session(store, snapshot):
    """Restore the saved conversation and client before opening the workspace."""
    session = snapshot.session
    configure_session_runtime(store, session.id)
    restore_session_memory(snapshot)
    continuation_required(session)
    restore_compact_configuration(session.compact_config)
    configure_recursion_config(session.recursion_config)
    configure_model_client(session.provider, session.model, session.reasoning)

def prepare_resume(store, session_id, manifest) -> Literal["new", "resume", "wait"]:
    """After scope binding, close interrupted work without replaying it."""
    recovered = recover_interrupted_recursive_calls(store, session_id)
    snapshot = store.load_snapshot(session_id)
    python_globals["session_context"] = copy.deepcopy(manifest)
    if not snapshot.active_messages:
        return "new"

    snapshot_workspace_jobs()
    pending = unmatched_function_calls(agent_memory["active_messages"])
    if pending:
        append_resume_messages(interrupted_tool_outputs(pending))
    note = build_resume_note(snapshot.session, session_runtime["durable_state"], recovered)
    append_resume_messages([note])
    return "wait" if continuation_required(snapshot.session) else "resume"

def initial_prompts(store, session_id, manifest) -> tuple[str, str]:
    developer = f"{INSTRUCTIONS}\n\n{build_developer_instruction(manifest)}"
    prompt = build_user_prompt(manifest, earlier_session_notes(store, manifest, session_id))
    return prompt, developer

def settle_after_turn(store, session_id, status, error=None, *, shutdown=False):
    """Publish the checkpoint before marking a turn complete in SQLite."""
    safe_error = None if error is None else redact_runtime_secrets(truncate_middle(str(error), 2000))
    try:
        reconcile_committed_checkpoint()
        if status == "completed":
            set_awaiting_continuation(True)
        persist_checkpoint(refresh_jobs=True)
    except BaseException as checkpoint_error:
        context = " during shutdown" if shutdown else ""
        checkpoint_message = redact_runtime_secrets(
            f"Checkpoint failed{context}: {truncate_middle(str(checkpoint_error), 1200)}"
        )
        safe_error = (checkpoint_message if safe_error is None else f"{safe_error}; {checkpoint_message}")
        if status == "completed":
            status = "error"
    store.set_status(session_id, status, last_error=safe_error)
    return status

def finish_session(store, session_id, status, error=None):
    outcome = settle_after_turn(store, session_id, status, error, shutdown=True)
    if outcome != status:
        print(store.get_session(session_id).last_error, file=sys.stderr)
    print_session_resume(session_id, store=store, saved=outcome == status)
    return outcome

def build_parser():
    parser = argparse.ArgumentParser(description="Interactive single-project CryoSPARC reconstruction agent.")
    add = parser.add_argument
    add("--resume", metavar="SESSION_ID", help="Resume a persisted session by ID.")
    add("--from-project", metavar="PROJECT_UID",
        help="Start a new session that continues an existing CryoSPARC project (for example P12), "
             "in a new workspace of its own, instead of importing a dataset.")
    add("--session-db", default=os.environ.get("CRYOPILOT_SESSION_DB"),
        help="SQLite session database path (default: ~/.cryopilot/sessions.sqlite3).")
    add("--no-tool-trace", action="store_true", help="Do not print model tool calls to stderr.")
    add("--ollama", action="store_true", help=f"Use local Ollama at {OLLAMA_BASE_URL} with {OLLAMA_MODEL}.")
    add("--model", help="Override the model for a new session. A Claude model such as "
                        "claude-sonnet-5-5 runs on the Anthropic API (ANTHROPIC_API_KEY), and a "
                        "Gemini model such as gemini-4-neon on the Gemini API (GEMINI_API_KEY).")
    add("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        help="Reasoning effort for a new session (the effort or thinking level for Claude and Gemini models).")
    add("--cryosparc-url")
    add("--processing-guide", help="Processing guide to load: 'original', 'experimental', or a path to a .md file "
                                  f"(default: $CRYOEM_GUIDE or {DEFAULT_CRYOEM_GUIDE!r}).")
    add("--cryosparc-email")
    add("--rlm-max-depth", type=int, help=f"Maximum recursive child depth for a new session (default: {RLM_MAX_DEPTH}).")
    add("--rlm-max-calls", type=int,
        help=f"Maximum child invocations per root user turn (default: {RLM_MAX_CALLS}).")
    add("--rlm-max-model-turns", type=int, help="Maximum child model requests per root user turn, including child "
                                              f"compaction (default: {RLM_MAX_MODEL_TURNS}).")
    return parser

def _collect_manifest(csw, from_project):
    if not from_project:
        return collect_session_manifest()
    project_uid = from_project.strip().upper()
    try:
        project = csw.cs.find_project(project_uid)
    except Exception as exc:
        raise ValueError(
            f"CryoSPARC project {project_uid} was not found, or this account cannot open it."
        ) from exc
    title = str(getattr(project.model, "title", "") or project_uid)
    print(f"Continuing project {project_uid} ({title}) in a new workspace.")
    return collect_continuation_manifest(project_uid, title)

def main(argv=None):
    global TRACE_TOOLS, CRYOEM_GUIDE_PATH
    args = build_parser().parse_args(argv)
    TRACE_TOOLS = TRACE_TOOLS and not args.no_tool_trace
    if args.processing_guide:
        CRYOEM_GUIDE_PATH = resolve_cryoem_guide(args.processing_guide)
        reload_cryoem_data_processing()
    store = SessionStore(args.session_db)
    session_id = None
    try:
        overrides = {k[4:]: v for k, v in vars(args).items() if k.startswith("rlm_max_") and v is not None}
        if args.resume:
            if (args.from_project or args.ollama or args.model or args.reasoning_effort
                    or args.cryosparc_url or args.cryosparc_email or overrides):
                raise ValueError(
                    "--resume restores the project, provider, model, reasoning, recursion "
                    "limits, and CryoSPARC connection settings; do not override them."
                )
            snapshot = store.load_snapshot(args.resume)
            session_id = snapshot.session.id
            restore_session(store, snapshot)
            url, email = snapshot.session.cryosparc_url, snapshot.session.cryosparc_email
        else:
            model = args.model or (OLLAMA_MODEL if args.ollama else MODEL)
            provider = "ollama" if args.ollama else llm_client.provider_for_model(model)
            effort = None if provider == "ollama" else (args.reasoning_effort or REASONING_EFFORT)
            settings = configure_new_run(provider, model, effort, overrides)
            url = args.cryosparc_url or os.environ.get("CRYOSPARC_BASE_URL")
            email = args.cryosparc_email or os.environ.get("CRYOSPARC_EMAIL")

        credentials = collect_cryosparc_credentials(url=url, email=email, password=os.getenv("CRYOSPARC_PASSWORD"))
        register_sensitive_value(credentials["password"])
        csw = connect_cryosparc(base_url=credentials["url"], email=credentials["email"], password=credentials["password"])
        if not args.resume:
            print("Connected to CryoSPARC.")
            manifest = _collect_manifest(csw, args.from_project)
            session_id = create_session(store, settings, credentials, manifest)
            configure_session_runtime(store, session_id)
            configure_recursion_config(settings["recursion_config"])
            register_sensitive_value(credentials["password"])
            print_session_resume(session_id, store=store, saved=False)

        manifest = ensure_session_scope(csw, store, session_id)
        mode = prepare_resume(store, session_id, manifest) if args.resume else "new"
        if mode == "new":
            prompt, developer = initial_prompts(store, session_id, manifest)
            store.set_status(session_id, "running")
            run_agent(prompt, developer_instructions=developer)
        else:
            continuation = prompt_required("Continuation request: ") if mode == "wait" else None
            store.set_status(session_id, "running")
            if continuation is not None:
                append_continuation_message(continuation)
            run_agent(resume=True)

        return int(finish_session(store, session_id, "completed") == "error")
    except KeyboardInterrupt:
        if session_id is not None:
            finish_session(store, session_id, "interrupted", error="Ctrl+C")
        return 130
    except SessionNotFoundError:
        raise
    except Exception as exc:
        if session_id is not None:
            with contextlib.suppress(Exception):
                finish_session(store, session_id, "error", error=exc)
        raise
    finally:
        configure_session_runtime()
        store.close()

if __name__ == "__main__":
    raise SystemExit(main())

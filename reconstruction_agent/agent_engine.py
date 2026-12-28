"""One execution loop for persisted root conversations and recursive branches."""

from __future__ import annotations

import copy
import json
import sys
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Literal

import agent_context
from llm_client import is_context_window_error, response_output_items, response_text, usage_record
from session_store import RecursiveLimitError

class RLMError(RuntimeError):
    """Base class for recursive-agent failures exposed inside the REPL."""

class RLMInputError(RLMError, ValueError):
    """Raised when a recursive call receives unsafe or malformed messages."""

class RLMUsageError(RLMError):
    """Raised when recursion is attempted outside an active agent tool frame."""

class RLMBudgetExceeded(RLMError):
    """Raised before recursive work that would exceed a saved session limit."""

class RLMScopeViolation(RLMError):
    """Raised when recursive code leaves the bound CryoSPARC scope."""

class RLMProviderError(RLMError):
    """Raised when a recursive provider request cannot be completed safely."""

class TurnLimitReached(RuntimeError):
    """The root agent made MODELING_MAX_TURNS model requests for one user message."""

    def __init__(self, message, *, limit):
        super().__init__(message)
        self.limit = limit

@dataclass
class AgentFrame:
    kind: Literal["root", "child"]
    messages: list[dict]
    trusted_instructions: str = ""
    depth: int = 0
    frame_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    recursive_call_id: int | None = None
    parent_recursive_call_id: int | None = None
    root_turn_item_id: int | None = None
    root_function_call_item_id: int | None = None
    root_function_call_id: str | None = None
    active_item_ids: list[int] = field(default_factory=list)
    last_summary: dict | None = None
    model_turns: int = 0
    tool_calls: int = 0
    event_parent: str | None = None
    head_count: int = 2
    engine: AgentEngine | None = field(default=None, repr=False, compare=False)

@dataclass
class ToolInvocation:
    frame: AgentFrame
    call_id: str
    name: str
    item_id: int | None
    images: list = field(default_factory=list)  # (path, data URL), read when the step finished
    partial: dict | None = None

def validate_recursive_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise RLMInputError("rlm messages must be a non-empty list.")
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise RLMInputError(f"rlm message {i} must be an object.")
        role, kind = message.get("role"), message.get("type")
        if role in ("developer", "system"):
            raise RLMInputError(f"rlm message {i} may not supply the {role!r} role; "
                                "session instructions are inherited automatically.")
        if role not in ("user", "assistant"):
            raise RLMInputError(f"rlm message {i} must have role 'user' or 'assistant'.")
        if kind not in (None, "message"):
            raise RLMInputError(f"rlm message {i} has unsupported type {kind!r}.")
        if "content" not in message:
            raise RLMInputError(f"rlm message {i} is missing content.")
    if not any(message["role"] == "user" for message in messages):
        raise RLMInputError("rlm messages must include at least one user message.")
    try:
        json.dumps(messages, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RLMInputError(f"rlm messages must be JSON-compatible: {exc}") from exc
    return copy.deepcopy(messages)

class RecursiveTrace:
    """Expose only this session's branches to code running in the REPL."""

    def calls(self, limit=20, root_turn_id=None):
        store, session_id, redact = self._session()
        if store is None or int(limit) <= 0:
            return []
        rows = store.list_recursive_calls(session_id, root_turn_item_id=root_turn_id)
        return [redact(vars(row)) for row in rows[-int(limit):]]

    def history(self, call_id, include_descendants=False):
        store, session_id, _ = self._session()
        if store is None:
            return []
        call_id = int(call_id)
        if store.get_recursive_call(call_id).session_id != session_id:
            raise RLMUsageError(f"Recursive call {call_id} does not belong to the active session.")
        rows = store.list_recursive_items(call_id, include_descendants=bool(include_descendants))
        return [copy.deepcopy(row.payload) for row in rows]

def send_request(client, request, redact, before, usage, check_stop=None):
    """Apply redaction, pause and usage hooks to a single provider request."""
    if "input" in request:
        request = dict(request, input=redact(request["input"]))
    if check_stop:
        check_stop()
    if before is not None:
        before()
        if check_stop:
            check_stop()
    response = client.create(**request)
    if usage is not None:
        for declined in getattr(response, "declined_usage", None) or []:
            usage(declined)
        record = usage_record(getattr(response, "usage", None), getattr(response, "model", None) or request.get("model"))
        if record is not None:
            usage(record)
    return response

class AgentEngine:
    """Synchronous execution for both roots and children. Adapters supply prompts, tools and UI events.

    Recursive attempts include summaries and overflow retries. The root turn limit
    counts logical requests, so a single overflow retry does not spend it twice.
    """

    max_turns = None
    limits = None
    legacy_tools = False
    execute_raw = False
    pin_user_task = False
    _record_response_events = None
    _shielded = staticmethod(nullcontext)
    reasoning = None
    # Steering from the app. ``steer_source()`` returns the user messages that
    # arrived for the running turn, as [{"content", "delivery_id"}];
    # ``steer_accepted(delivery_id)`` is called once one is saved. Both stay
    # None outside the app.
    steer_source = None
    steer_accepted = None

    def _agent_request(self, messages):
        request = dict(model=self.model, input=messages, tools=self.tools, parallel_tool_calls=False)
        if self.reasoning:
            reasoning = copy.deepcopy(self.reasoning)
            effort = getattr(self.client, "reasoning_effort", None)
            if effort:
                reasoning.setdefault("effort", effort)
            request["reasoning"] = reasoning
        return request

    def _run_frame(self, frame: AgentFrame):
        while True:
            root = frame.kind == "root"
            at_limit = root and self.max_turns is not None and frame.model_turns >= self.max_turns
            if root and not at_limit:
                # The only safe point for steering: every earlier tool call has
                # its output saved and the next root request is not sent yet.
                # A turn at its limit takes none, so none is accepted unanswered.
                self._take_steers(frame)
            self._compact(frame)
            if root:
                if at_limit:
                    raise TurnLimitReached(
                        f"The agent made {self.max_turns} model requests for this message, the limit set by "
                        "MODELING_MAX_TURNS, and stopped. Send a message to let it continue.", limit=self.max_turns)
                frame.model_turns += 1
            response, calls, turn_id = self._request(frame)
            if not calls:
                return response
            self._run_tools(frame, calls, turn_id)

    def _take_steers(self, frame: AgentFrame):
        """Save each waiting steer as a user message of the root conversation."""
        if self.steer_source is None:
            return
        for steer in self.steer_source():
            delivery_id = steer["delivery_id"]
            # Saving and acknowledging belong together; a Stop between them is
            # still safe, because the app checks the store before sending again.
            with self._shielded():
                if not self._delivery_saved(delivery_id):
                    message = {"role": "user", "content": steer["content"]}
                    self._append_root([message], "steer", frame, delivery_id=delivery_id)
                if self.steer_accepted is not None:
                    self.steer_accepted(delivery_id)

    def _delivery_saved(self, delivery_id) -> bool:
        return self.store is not None and self.store.has_delivery(self.session_id, delivery_id)

    def _request(self, frame: AgentFrame, summary_request=None, *, retry=True):
        """Reserve, send and commit one attempt. Only model calls can dispatch tools."""
        child = frame.kind == "child"
        summary = summary_request is not None
        purpose = "compaction" if summary else "agent"
        request = summary_request if summary else self._agent_request(frame.messages)
        turn_id = None
        if child:
            ids = frame.active_item_ids
            if summary:
                ids = self.store.append_recursive_trace_items(
                    frame.recursive_call_id, self._redact(request["input"]), origin="compaction_prompt")
            turn_id = self._reserve(frame, purpose, ids)
        try:
            response = self._create(request, frame.event_parent)
        except BaseException as exc:
            if child:
                stopped = isinstance(exc, KeyboardInterrupt)
                with self._shielded() if stopped else nullcontext():
                    self.store.fail_recursive_model_turn(
                        turn_id, "KeyboardInterrupt" if stopped else self._short_error(exc),
                        status="interrupted" if stopped else "failed", metrics={"purpose": purpose})
            # Only a failed provider call can retry. A checkpoint failure after
            # receiving a response must never trigger a second model request.
            if (retry and not summary and self.compaction_enabled
                    and isinstance(exc, Exception) and not isinstance(exc, RLMBudgetExceeded)
                    and is_context_window_error(exc)):
                before = self._tokens(frame.messages)
                if self._compact(frame, True, "context_window_error") and self._tokens(frame.messages) < before:
                    return self._request(frame, retry=False)
            raise
        if summary and not child:
            return response
        raw = response_output_items(response)
        stored = self._redact(raw)
        if child:
            turn, ids = self.store.complete_recursive_model_turn(
                turn_id, stored, preserve_call_active_context=summary, metrics={"purpose": purpose})
            if summary:
                return response
            frame.messages.extend(stored)
            frame.active_item_ids = list(ids)
            item_ids = turn.response_item_ids
        else:
            item_ids = self._append_root(stored, "model", frame)
        if self._record_response_events:
            self._record_response_events(stored, frame.event_parent)
        # Link by position before filtering reasoning and messages. A credential
        # placeholder in a stored argument must never be run as modeling code.
        items = raw if self.execute_raw else stored
        calls = [(item, item_ids[i] if i < len(item_ids) else None)
                 for i, item in enumerate(items) if item.get("type") == "function_call"]
        return response, calls, turn_id

    def _run_tools(self, frame: AgentFrame, calls: list[tuple[dict, int | None]], turn_id: int | None):
        """Commit a call and its images before starting any subsequent call."""
        for index, (call, item_id) in enumerate(calls):
            frame.tool_calls += 1
            try:
                items = self._execute_tool(frame, call, item_id)
            except KeyboardInterrupt:
                with self._shielded():
                    outputs = self._stopped_outputs([c for c, _ in calls[index:]])
                    self._persist_tools(frame, turn_id, outputs)
                raise
            except Exception as exc:
                outputs = self._failed_outputs([c for c, _ in calls[index:]], exc)
                self._persist_tools(frame, turn_id, outputs)
                if frame.kind == "child" and isinstance(exc, RLMScopeViolation):
                    raise
                break
            self._persist_tools(frame, turn_id, items)

    def _persist_tools(self, frame, turn_id, items):
        if frame.kind == "root":
            self._append_root(items, "tool", frame)
            return
        items = self._redact(items)
        ids, _ = self.store.append_recursive_tool_bundle_and_checkpoint(
            frame.recursive_call_id, items, model_turn_id=turn_id,
            retained_active_item_ids=frame.active_item_ids, root_active_item_ids=self.active_item_ids,
            root_last_summary_item_id=self.last_summary_item_id, durable_state=self._child_state())
        frame.messages.extend(items)
        frame.active_item_ids.extend(ids)

    def _reserve(self, frame, purpose, ids):
        if self.limits and self.turn_child_model_turns >= self.limits.max_model_turns:
            limit = self.limits.max_model_turns
            self._finalize(frame, "budget_exhausted",
                           error={"type": "model_turn_budget_exhausted", "limit": limit})
            raise RLMBudgetExceeded(f"The limit of {limit} sub-agent model requests for this user message is reached.")
        try:
            turn = self.store.reserve_recursive_model_turn(
                frame.recursive_call_id, purpose=purpose, active_item_ids=list(ids))
        except RecursiveLimitError as exc:
            # The reservation transaction has already closed the branch.
            raise RLMBudgetExceeded(self._redact_text(str(exc))) from exc
        if self.limits:
            self.turn_child_model_turns += 1
        frame.model_turns += 1
        return turn.id

    def _run_child(self, invocation: ToolInvocation, instructions: str, messages: list[dict], task_text=None) -> str:
        parent = invocation.frame
        if self.limits:
            if parent.depth >= self.limits.max_depth:
                raise RLMBudgetExceeded(
                    f"A sub-agent at depth {parent.depth + 1} would exceed the depth limit of {self.limits.max_depth}.")
            if self.turn_calls >= self.limits.max_calls:
                raise RLMBudgetExceeded(
                    f"The limit of {self.limits.max_calls} sub-agent calls for this user message is reached.")
        if parent.root_turn_item_id is None:
            raise RLMUsageError("The current root user turn has no durable item ID.")
        link = {}
        if parent.kind == "root":
            if invocation.item_id is None:
                raise RLMUsageError("The enclosing root function call is not durably linked.")
            link = dict(root_turn_item_id=parent.root_turn_item_id, root_function_call_item_id=invocation.item_id,
                        root_function_call_id=invocation.call_id)
        bootstrap = self._redact([{"role": "developer", "content": instructions}, *messages])
        try:
            record = self.store.create_recursive_call(
                self.session_id, invoking_call_id=invocation.call_id, bootstrap_items=bootstrap,
                parent_call_id=parent.recursive_call_id, **link)
        except RecursiveLimitError as exc:
            raise RLMBudgetExceeded(self._redact_text(str(exc))) from exc
        if self.limits:
            self.turn_calls += 1
        frame = AgentFrame(
            "child", bootstrap, engine=self, depth=record.depth, trusted_instructions=parent.trusted_instructions,
            recursive_call_id=record.id, parent_recursive_call_id=record.parent_call_id,
            root_turn_item_id=record.root_turn_item_id, root_function_call_item_id=record.root_function_call_item_id,
            root_function_call_id=record.root_function_call_id, active_item_ids=list(record.active_item_ids),
            head_count=len(bootstrap) if self.pin_user_task else 2)
        text, ok = "The sub-agent did not finish.", False
        try:
            with self._child_scope(frame, invocation, task_text):
                answer = self._redact_text(response_text(self._run_frame(frame)))
                self._finalize(frame, "completed", output=answer)
                text, ok = answer, True
                return answer
        except KeyboardInterrupt:
            text = "Stopped by the user."
            with self._shielded():
                self._finalize(frame, "interrupted", error="KeyboardInterrupt")
            raise
        except RLMBudgetExceeded as exc:
            text = str(exc)
            raise
        except BaseException as exc:
            text = self._redact_text(str(exc)) if isinstance(exc, RLMError) else self._provider_error(exc)
            self._finalize(frame, "failed", error=text)
            if isinstance(exc, RLMError):
                raise
            raise RLMProviderError(text) from exc
        finally:
            self._child_finished(frame, invocation, text, ok)

    def _finalize(self, frame, status, *, output=None, error=None):
        try:
            self.store.finalize_recursive_call(
                frame.recursive_call_id, status=status, final_output=output,
                metrics={"model_turns": frame.model_turns, "tool_calls": frame.tool_calls, "depth": frame.depth},
                error=None if error is None else self._short_error(error))
        except Exception as exc:
            print(f"Could not finalize sub-agent {frame.recursive_call_id}: {self._short_error(exc)}", file=sys.stderr)
            if status == "completed":
                raise

    def _tokens(self, messages):
        return sum(map(self._estimate, messages))

    def _short_error(self, exc):
        return self._redact_text(self.summary_format.truncate(str(exc), 2000))

    _provider_error = _short_error

    def _plan_compaction(self, messages, force, *, head_count=2, pinned=None):
        if not messages or (not force and not self.compaction_enabled):
            return None
        threshold = int(self.context_window * self.compaction_threshold)
        return agent_context.plan_compaction(
            messages, threshold=0 if force else threshold,
            tail_budget=max(1000, int(threshold * self.compaction_target_ratio)), estimate=self._estimate,
            provider=getattr(self.client, "provider", None), legacy_tools=self.legacy_tools,
            head_count=head_count or 2, pinned=pinned)

    def _compact(self, frame: AgentFrame, force=False, reason="threshold", summary_func=None) -> bool:
        pinned = None
        if frame.kind == "root" and self.pin_user_task and frame.root_turn_item_id in frame.active_item_ids:
            pinned = frame.active_item_ids.index(frame.root_turn_item_id)
        plan = self._plan_compaction(frame.messages, force, head_count=frame.head_count, pinned=pinned)
        if plan is None:
            return False
        branch, previous = frame.recursive_call_id, frame.last_summary
        try:
            if summary_func is None:
                summary = self._generate_summary(frame, plan.turns)
            else:
                summary = self.summary_format.normalize(summary_func(plan.turns, previous))
        except RLMBudgetExceeded:
            raise
        except Exception as exc:
            summary = self._fallback_summary(plan.turns, exc, previous, branch_call_id=branch)
        summary = self._redact(summary)
        message = self._redact(self._summary_message(summary, branch))
        compacted = plan.with_summary(frame.messages, message)
        metrics = plan.metrics(reason, len(frame.messages), self._tokens(compacted))
        if frame.kind == "child":
            frame.active_item_ids = plan.save_branch(
                self.store, frame.recursive_call_id, frame.active_item_ids, message)
        elif self.store is not None:
            if len(frame.active_item_ids) != len(frame.messages):
                raise RuntimeError("Stored active item ids are not aligned with the active messages.")
            self.last_summary_item_id, frame.active_item_ids = plan.save_root(
                self.store, self.session_id, frame.active_item_ids, message, metrics, self._durable_state())
        frame.messages, frame.last_summary = compacted, summary
        self._compacted(frame, message, metrics)
        return True

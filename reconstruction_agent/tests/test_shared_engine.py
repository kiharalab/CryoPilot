"""Offline contract tests for both adapters against the real SQLite store."""

import contextlib
import copy
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import harness as reconstruction
from agent_engine import AgentEngine
from session_store import SessionStore
from agent_context import request_summary

REPO = Path(__file__).resolve().parents[2]
with mock.patch.object(sys, "path", [str(Path(__file__).parent), str(REPO / "modeling_agent"), *sys.path]):
    import modeling_harness as modeling
    from test_recursive_harness import FakeClient, FakeWorkflow, final_response, function_call, tool_response


class SharedEngineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(os.chdir, os.getcwd())
        self.store = SessionStore(self.root / "sessions.sqlite3")
        self.addCleanup(self.store.close)
        for name in ("python_globals", "session_runtime", "agent_memory"):
            self.enterContext(mock.patch.dict(getattr(reconstruction, name)))
        self.enterContext(mock.patch.object(reconstruction, "agent_memory", copy.deepcopy(reconstruction.agent_memory)))
        self.enterContext(mock.patch.object(reconstruction, "client", None))
        self.enterContext(mock.patch.object(reconstruction, "TRACE_TOOLS", False))

    def adapter(self, module, responses):
        client = FakeClient(*responses)
        if module == modeling:
            sid = modeling.new_session(self.store, model="test", provider="openai", reasoning_effort=None,
                                       root=self.root, workspace=self.root)
            agent = modeling.ModelingHarness(client=client, model="test", store=self.store, session_id=sid,
                                            root=self.root, workspace=self.root, instructions="scope",
                                            child_overlay="child", environment_factory=lambda **kw: kw["extra"])
            self.addCleanup(agent.close)
            return sid, client, lambda: agent.run_turn("start").outcome

        sid = self.store.create_session(provider="openai", model="test", reasoning=None,
                                        compact_config={}, manifest={}, status="running")
        self.store.update_scope(sid, project_uid="P1", workspace_uid="W1")
        reconstruction.configure_session_runtime(self.store, sid)
        reconstruction.python_globals["csw"] = FakeWorkflow()
        reconstruction.client = client

        def run():
            with contextlib.redirect_stdout(io.StringIO()):
                reconstruction.run_agent("start", developer_instructions="scope")
            return reconstruction.settle_after_turn(self.store, sid, "completed")

        return sid, client, run

    def test_same_loop_links_child_to_exact_item_and_commits_all_results(self):
        for module in (reconstruction, modeling):
            with self.subTest(module=module.__name__):
                frames = []
                original = AgentEngine._run_frame

                def observe(engine, frame):
                    frames.append((engine, frame.kind))
                    return original(engine, frame)

                calls = [
                    {"type": "reasoning", "summary": []},
                    function_call("one", "run_code", {"code": "saved = 41"}),
                    function_call("two", "run_code", {
                        "code": "print(rlm([{'role':'user','content':'check the value'}]))"}),
                ]
                sid, client, run = self.adapter(module, [
                    tool_response(*calls),
                    tool_response(function_call("three", "run_code", {"code": "print(saved + 1)"})),
                    final_response("child complete"), final_response("finished"),
                ])
                with mock.patch.object(AgentEngine, "_run_frame", observe):
                    self.assertEqual(run(), "completed")
                self.assertEqual([kind for _, kind in frames], ["root", "child"])
                self.assertIs(frames[0][0], frames[1][0])
                self.assertEqual(client.responses.remaining, 0)
                snapshot = self.store.load_snapshot(sid)
                branch, = self.store.list_recursive_calls(sid)
                self.assertEqual(branch.status, "completed")
                self.assertEqual(branch.metrics, {"model_turns": 2, "tool_calls": 1, "depth": 1})
                self.assertEqual(branch.root_function_call_item_id, snapshot.conversation_items[4].id)
                self.assertEqual(branch.root_turn_item_id, snapshot.conversation_items[1].id)
                self.assertEqual([item.id for item in snapshot.conversation_items],
                                 list(snapshot.checkpoint.active_item_ids))
                self.assertEqual(snapshot.full_history, snapshot.active_messages)
                self.assertEqual(module.unmatched_function_calls(snapshot.active_messages), [])
                self.assertEqual(json.loads(snapshot.active_messages[-2]["output"])["stdout"], "child complete\n")
                trace = [row.payload for row in self.store.list_recursive_items(branch.id)]
                self.assertEqual(json.loads(trace[-2]["output"])["stdout"], "42\n")
                self.assertEqual(module.unmatched_function_calls(trace), [])

    def test_checkpoint_exception_after_response_never_retries_provider(self):
        for module in (reconstruction, modeling):
            with self.subTest(module=module.__name__):
                sid, client, run = self.adapter(module, [final_response("finished")])
                append = self.store.append_items_and_checkpoint

                def fail_model(session_id, origin, *args, **kwargs):
                    if origin == "model":
                        raise RuntimeError("context_length_exceeded in storage")
                    return append(session_id, origin, *args, **kwargs)

                with (mock.patch.object(self.store, "append_items_and_checkpoint", fail_model),
                      mock.patch.object(AgentEngine, "_compact", return_value=False) as compact,
                      contextlib.redirect_stderr(io.StringIO())):
                    if module == modeling:
                        self.assertEqual(run(), "error")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "in storage"):
                            run()
                self.assertEqual(compact.call_count, 1)
                self.assertEqual(len(client.responses.calls), 1)
                self.assertEqual(self.store.load_snapshot(sid).active_messages[-1]["role"], "user")

    def test_repeated_redaction_preserves_placeholders_and_opaque_payloads(self):
        for redact in (reconstruction.redact_persisted_value, modeling.redact_value):
            original = {"text": "password=private-value, more", "encrypted_content": "password=opaque",
                        "image_url": "data:image/png;base64,sk-abcdefghijklmn"}
            expected = dict(original, text="password=[REDACTED], more")
            result = original
            for _ in range(5):
                result = redact(result)
                self.assertEqual(result, expected)

    def test_repl_edits_cannot_change_model_input_or_the_next_checkpoint(self):
        sid, client, run = self.adapter(reconstruction, [
            tool_response(function_call("edit", "run_code", {
                "code": 'agent_memory["active_messages"][0]["content"] = "changed"'})),
            tool_response(function_call("clear", "run_code", {"code": 'agent_memory["active_messages"].clear()'})),
            final_response("done"),
        ])
        self.assertEqual(run(), "completed")
        snapshot = self.store.load_snapshot(sid)
        self.assertEqual(snapshot.active_messages, reconstruction.agent_memory["active_messages"])
        self.assertEqual(snapshot.active_messages, snapshot.full_history)
        self.assertEqual(len(snapshot.active_messages), len(snapshot.checkpoint.active_item_ids))
        for request in client.responses.calls:
            self.assertEqual(request["input"][0]["content"], "scope")

    def test_reconstruction_has_no_duplicate_pre_request_checkpoints(self):
        sid, _, run = self.adapter(reconstruction, [
            tool_response(function_call("save", "run_code", {"code": "value = 42"})),
            final_response("done"),
        ])
        self.assertEqual(run(), "completed")
        checkpoints = self.store.list_checkpoints(sid)
        for first, second in zip(checkpoints, checkpoints[1:]):
            self.assertNotEqual((first.active_item_ids, first.last_summary_item_id, first.durable_state),
                                (second.active_item_ids, second.last_summary_item_id, second.durable_state))

    def test_nonpositive_summary_budget_cannot_retry_forever(self):
        response = final_response("unfinished")
        response.status = "incomplete"
        send = mock.Mock(side_effect=[response, response, AssertionError("extra attempt")])
        with self.assertRaisesRegex(modeling.CompactionSummaryError, "max_output_tokens=0"):
            request_summary(send, {"max_output_tokens": 0}, "test", reasoning_effort=None, max_tokens=0,
                            validate=modeling.validate_compaction_summary,
                            budget_error=modeling.RLMBudgetExceeded, summary_error=modeling.CompactionSummaryError)
        self.assertEqual(send.call_count, 2)

    def test_web_driver_does_not_announce_success_when_final_checkpoint_fails(self):
        sid, _, _ = self.adapter(reconstruction, [])
        protocol = mock.Mock()
        events = protocol.Emitter.return_value.emit
        path = REPO / "app/server/drivers/reconstruction_driver.py"
        with mock.patch.dict(sys.modules, protocol=protocol), mock.patch.object(sys, "path", list(sys.path)):
            driver = runpy.run_path(str(path))
        with (mock.patch.object(reconstruction, "run_agent"),
              mock.patch.object(reconstruction, "persist_checkpoint", side_effect=RuntimeError("disk full"))):
            driver["run_turn"](self.store, sid)
        self.assertEqual(self.store.get_session(sid).status, "error")
        events.assert_called_with("turn_end", outcome="error")
        self.assertNotIn(mock.call("turn_end", outcome="completed"), events.call_args_list)

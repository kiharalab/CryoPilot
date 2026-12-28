"""Steering, saved delivery ids and app questions, offline, for both agents.

Steers come from ``AgentEngine.steer_source`` and are taken only before a root
model request. Each test drives the real engine and SQLite store with a fake
model client.
"""

import contextlib
import copy
import io
import json
import os
import runpy
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import harness as reconstruction
from session_store import SessionStore

REPO = Path(__file__).resolve().parents[2]
with mock.patch.object(sys, "path", [str(Path(__file__).parent), str(REPO / "modeling_agent"), *sys.path]):
    import modeling_harness as modeling
    from test_recursive_harness import FakeClient, FakeWorkflow, final_response, function_call, tool_response

STEER = "Also report the B-factor."


def steer_when(client, after_requests, *steers):
    """A steer source that offers ``steers`` once the client has answered ``after_requests`` requests."""

    waiting = list(steers)
    seen = []

    def source():
        seen.append(len(client.responses.calls))
        if len(client.responses.calls) < after_requests or not waiting:
            return []
        taken = list(waiting)
        waiting.clear()
        return taken

    source.seen = seen
    return source


def texts(request):
    return [item.get("content") for item in request["input"] if item.get("role") == "user"]


def position(request, predicate):
    return next(i for i, item in enumerate(request["input"]) if predicate(item))


class AgentFixture(unittest.TestCase):
    """Both agents on a temporary store; holds no tests of its own."""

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
        self.enterContext(mock.patch.object(reconstruction, "steer_source", None))
        self.enterContext(mock.patch.object(reconstruction, "on_steer_accepted", None))

    def adapter(self, module, responses, source=None, max_turns=None):
        """(session id, client, run, accepted delivery ids) for one agent; ``source`` gets the client."""

        client = FakeClient(*responses)
        accepted = []
        steer_source = None if source is None else source(client)
        if module == modeling:
            sid = modeling.new_session(self.store, model="test", provider="openai", reasoning_effort=None,
                                       root=self.root, workspace=self.root)
            agent = modeling.ModelingHarness(client=client, model="test", store=self.store, session_id=sid,
                                            root=self.root, workspace=self.root, instructions="scope",
                                            child_overlay="child", environment_factory=lambda **kw: kw["extra"])
            self.addCleanup(agent.close)
            agent.steer_source, agent.steer_accepted = steer_source, accepted.append
            if max_turns:
                agent.max_turns = max_turns
            return sid, client, lambda: agent.run_turn("start").outcome, accepted

        sid = self.store.create_session(provider="openai", model="test", reasoning=None,
                                        compact_config={}, manifest={}, status="running")
        self.store.update_scope(sid, project_uid="P1", workspace_uid="W1")
        reconstruction.configure_session_runtime(self.store, sid)
        reconstruction.python_globals["csw"] = FakeWorkflow()
        reconstruction.client = client
        reconstruction.steer_source, reconstruction.on_steer_accepted = steer_source, accepted.append

        def run():
            with contextlib.redirect_stdout(io.StringIO()):
                reconstruction.run_agent("start", developer_instructions="scope")
            return reconstruction.settle_after_turn(self.store, sid, "completed")

        return sid, client, run, accepted


class SteeringTests(AgentFixture):
    def test_a_steer_during_a_tool_call_follows_its_output_in_the_next_root_request(self):
        for module in (reconstruction, modeling):
            with self.subTest(module=module.__name__):
                sid, client, run, accepted = self.adapter(
                    module,
                    [tool_response(function_call("one", "run_code", {"code": "print(1)"})), final_response("done")],
                    lambda c: steer_when(c, 1, {"content": STEER, "delivery_id": "d1"}))
                self.assertEqual(run(), "completed")
                self.assertEqual(accepted, ["d1"])
                first, second = client.responses.calls
                self.assertNotIn(STEER, texts(first))
                output = position(second, lambda item: item.get("type") == "function_call_output")
                steer = position(second, lambda item: item.get("content") == STEER)
                self.assertGreater(steer, output)
                self.assertTrue(self.store.has_delivery(sid, "d1"))
                items = self.store.list_conversation_items(sid)
                self.assertEqual([item.payload for item in items if item.origin == "steer"],
                                 [{"role": "user", "content": STEER}])
                snapshot = self.store.load_snapshot(sid)
                self.assertEqual(module.unmatched_function_calls(snapshot.active_messages), [])
                self.assertIn({"role": "user", "content": STEER}, snapshot.active_messages)

    def test_a_steer_that_arrives_during_a_sub_agent_waits_for_the_root(self):
        for module in (reconstruction, modeling):
            with self.subTest(module=module.__name__):
                rlm = "print(rlm([{'role': 'user', 'content': 'check the value'}]))"
                sid, client, run, accepted = self.adapter(module, [
                    tool_response(function_call("root", "run_code", {"code": rlm})),
                    tool_response(function_call("child", "run_code", {"code": "print(2)"})),
                    final_response("child done"),
                    final_response("root done"),
                ], lambda c: steer_when(c, 2, {"content": STEER, "delivery_id": "d2"}))
                self.assertEqual(run(), "completed")
                root_first, child_first, child_second, root_second = client.responses.calls
                for request in (child_first, child_second):
                    self.assertNotIn(STEER, json.dumps(request["input"]))
                output = position(root_second, lambda item: item.get("call_id") == "root"
                                  and item.get("type") == "function_call_output")
                self.assertGreater(position(root_second, lambda item: item.get("content") == STEER), output)
                self.assertEqual(accepted, ["d2"])
                branch, = self.store.list_recursive_calls(sid)
                trace = json.dumps([row.payload for row in self.store.list_recursive_items(branch.id)])
                self.assertNotIn(STEER, trace)

    def test_no_steer_is_taken_after_the_final_answer(self):
        for module in (reconstruction, modeling):
            with self.subTest(module=module.__name__):
                holder = {}

                def make(client):
                    holder["source"] = steer_when(client, 1, {"content": STEER, "delivery_id": "late"})
                    return holder["source"]

                sid, client, run, accepted = self.adapter(module, [final_response("done")], make)
                self.assertEqual(run(), "completed")
                self.assertEqual(holder["source"].seen, [0])  # only before the first request
                self.assertEqual(accepted, [])
                self.assertFalse(self.store.has_delivery(sid, "late"))

    def test_a_turn_at_its_limit_takes_no_steer(self):
        sid, client, run, accepted = self.adapter(
            modeling, [tool_response(function_call("one", "run_code", {"code": "print(1)"}))],
            lambda c: steer_when(c, 1, {"content": STEER, "delivery_id": "d3"}), max_turns=1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run(), "error")
        self.assertEqual(accepted, [])
        self.assertFalse(self.store.has_delivery(sid, "d3"))
        self.assertNotIn(STEER, json.dumps(self.store.load_conversation(sid)))

    def test_a_steer_saved_before_is_acknowledged_again_but_not_saved_twice(self):
        for module in (reconstruction, modeling):
            with self.subTest(module=module.__name__):
                steer = {"content": STEER, "delivery_id": "again"}
                sid, client, run, accepted = self.adapter(module, [
                    tool_response(function_call("one", "run_code", {"code": "print(1)"})),
                    tool_response(function_call("two", "run_code", {"code": "print(2)"})),
                    final_response("done"),
                ], lambda c: (lambda: [dict(steer)] if len(c.responses.calls) in (1, 2) else []))
                self.assertEqual(run(), "completed")
                self.assertEqual(accepted, ["again", "again"])
                saved = [item for item in self.store.list_conversation_items(sid) if item.origin == "steer"]
                self.assertEqual(len(saved), 1)


class DeliveryStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sessions.sqlite3"
        self.store = SessionStore(self.path)
        self.addCleanup(lambda: self.store.close())
        self.sid = self.store.create_session(provider="openai", model="test", reasoning=None,
                                             compact_config={}, manifest={}, status="running")

    def test_a_delivery_is_saved_with_its_message_and_survives_a_reopen(self):
        self.assertFalse(self.store.has_delivery(self.sid, "d1"))
        ids, _ = self.store.append_items_and_checkpoint(
            self.sid, "resume", [{"role": "user", "content": "hi"}], delivery_id="d1")
        self.assertTrue(self.store.has_delivery(self.sid, "d1"))
        self.assertFalse(self.store.has_delivery("another-session", "d1"))
        self.store.close()
        self.store = SessionStore(self.path)
        self.assertTrue(self.store.has_delivery(self.sid, "d1"))
        row = self.store.connection.execute("SELECT item_id FROM deliveries").fetchone()
        self.assertEqual(row[0], ids[-1])

    def test_a_failed_checkpoint_saves_neither_the_message_nor_the_delivery(self):
        with self.assertRaises(Exception):
            self.store.append_items_and_checkpoint(
                self.sid, "resume", [{"role": "user", "content": "hi"}],
                active_item_ids=[987654], delivery_id="d1")
        self.assertFalse(self.store.has_delivery(self.sid, "d1"))
        self.assertEqual(self.store.load_conversation(self.sid), [])

    def test_the_same_delivery_cannot_be_saved_twice(self):
        self.store.append_items_and_checkpoint(self.sid, "resume", [{"role": "user", "content": "a"}], delivery_id="d")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.append_items_and_checkpoint(self.sid, "resume", [{"role": "user", "content": "a"}],
                                                   delivery_id="d")
        self.assertEqual(len(self.store.load_conversation(self.sid)), 1)

    def test_a_version_2_database_gains_the_delivery_table_and_keeps_its_sessions(self):
        self.store.append_items_and_checkpoint(self.sid, "resume", [{"role": "user", "content": "kept"}])
        self.store.close()
        connection = sqlite3.connect(self.path)
        connection.executescript("DROP TABLE deliveries; PRAGMA user_version = 2;")
        connection.close()
        self.store = SessionStore(self.path)
        # Simulate a second opener which saw v2 before the first one committed.
        self.store._migrate_v2_to_v3()
        self.assertEqual(self.store.connection.execute("PRAGMA user_version").fetchone()[0], 3)
        self.assertEqual(self.store.load_conversation(self.sid), [{"role": "user", "content": "kept"}])
        self.assertFalse(self.store.has_delivery(self.sid, "d1"))


class ReconstructionDriverTests(AgentFixture):
    """The reconstruction driver's message and turn_end handling, with its events captured."""

    def load_driver(self):
        sys.path.insert(0, str(REPO / "app/server/drivers"))
        try:
            import protocol as real
        finally:
            sys.path.pop(0)
        fake = mock.Mock(SteerInbox=real.SteerInbox)
        with mock.patch.dict(sys.modules, protocol=fake), mock.patch.object(sys, "path", list(sys.path)):
            driver = runpy.run_path(str(REPO / "app/server/drivers/reconstruction_driver.py"))
        return driver, fake.Emitter.return_value.emit

    def test_a_message_is_saved_before_it_is_acknowledged_and_a_resend_is_not_saved(self):
        driver, emit = self.load_driver()
        sid, client, run, accepted = self.adapter(reconstruction, [final_response("first")])
        run()
        saved_when_acknowledged = []
        emit.side_effect = lambda event, **payload: saved_when_acknowledged.append(
            (event, self.store.has_delivery(sid, "m1")))
        self.assertTrue(driver["accept_message"](self.store, sid, "Next step?", "m1"))
        self.assertIn(("user_turn_accepted", True), saved_when_acknowledged)
        emit.assert_any_call("user_turn_accepted", delivery_id="m1")
        self.assertFalse(driver["accept_message"](self.store, sid, "Next step?", "m1"))
        emit.assert_any_call("user_turn_accepted", delivery_id="m1", duplicate=True)
        emit.assert_called_with("turn_end", outcome="completed", duplicate=True)
        users = [item for item in self.store.load_conversation(sid) if item.get("content") == "Next step?"]
        self.assertEqual(len(users), 1)
        # A legacy send has no delivery id and is acknowledged without one.
        self.assertTrue(driver["accept_message"](self.store, sid, "Legacy", None))
        emit.assert_called_with("user_turn_accepted")

    def test_turn_end_carries_a_valid_question_only_when_the_turn_completed(self):
        driver, emit = self.load_driver()
        sid, client, run, accepted = self.adapter(reconstruction, [final_response("first")])
        run()
        answer = 'Pick one.\n```cryopilot-question\n{"prompt": "Which mask?", "options": ["Tight", "Loose"]}\n```\n'
        with mock.patch.object(reconstruction, "run_agent", return_value=answer):
            driver["run_turn"](self.store, sid, resume=True)
        emit.assert_called_with("turn_end", outcome="completed",
                                question={"prompt": "Which mask?", "options": ["Tight", "Loose"]})
        with (mock.patch.object(reconstruction, "run_agent", return_value=answer),
              mock.patch.object(reconstruction, "persist_checkpoint", side_effect=RuntimeError("disk full"))):
            driver["run_turn"](self.store, sid, resume=True)
        emit.assert_called_with("turn_end", outcome="error")
        with mock.patch.object(reconstruction, "run_agent", return_value="No question here."):
            driver["run_turn"](self.store, sid, resume=True)
        emit.assert_called_with("turn_end", outcome="completed")

    def test_the_inbox_is_closed_after_every_turn(self):
        driver, emit = self.load_driver()
        sid, client, run, accepted = self.adapter(reconstruction, [final_response("first")])
        run()
        inbox = driver["steers"]

        def agent(*args, **kwargs):
            self.assertTrue(inbox.add({"content": STEER, "delivery_id": "left"}))
            raise KeyboardInterrupt

        with mock.patch.object(reconstruction, "run_agent", side_effect=agent):
            driver["run_turn"](self.store, sid, resume=True)
        emit.assert_called_with("turn_end", outcome="interrupted")
        self.assertFalse(inbox.add({"content": STEER, "delivery_id": "late"}))
        self.assertEqual(inbox.take(), [])
        self.assertFalse(self.store.has_delivery(sid, "left"))

    def test_a_resumed_session_without_the_question_convention_learns_it(self):
        driver, emit = self.load_driver()
        self.assertFalse(driver["knows_questions"]([{"role": "developer", "content": "scope"}]))
        self.assertTrue(driver["knows_questions"](
            [{"role": "developer", "content": "scope\n\n" + driver["agent_question"].INSTRUCTIONS}]))
        with mock.patch.object(reconstruction, "app_resume_instructions", "QUESTION RULES"):
            note = reconstruction.build_resume_note(
                mock.Mock(id="s", project_uid="P1", workspace_uid="W1"), {})
        self.assertTrue(note["content"].endswith("QUESTION RULES"))
        self.assertNotIn("QUESTION RULES", reconstruction.build_resume_note(
            mock.Mock(id="s", project_uid="P1", workspace_uid="W1"), {})["content"])


if __name__ == "__main__":
    unittest.main()

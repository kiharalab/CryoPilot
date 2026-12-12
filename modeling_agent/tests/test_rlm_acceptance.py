"""Acceptance tests for the RLM modeling harness.

These tests fix the public behaviour of ``modeling_harness`` with a fake model
client and a fake environment. They do not need the real modeling functions.
"""

from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

MODELING_ROOT = Path(__file__).resolve().parents[1]
RECONSTRUCTION_ROOT = MODELING_ROOT.parent / "reconstruction_agent"
for entry in (str(MODELING_ROOT), str(RECONSTRUCTION_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import llm_client  # noqa: E402
from session_store import SessionStore  # noqa: E402

import modeling_harness as MH  # noqa: E402

SYSTEM_MARK = "SYSTEM-MARK-7f3a"
CHILD_MARK = "CHILD-MARK-91bc"


def function_call(call_id, name, arguments):
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
    }


def run_code(call_id, code):
    return SimpleNamespace(output=[function_call(call_id, "run_code", {"code": code})], output_text="")


def view_image(call_id, path):
    return SimpleNamespace(output=[function_call(call_id, "view_image", {"image_path": str(path)})], output_text="")


def final(text, item_id=None):
    return SimpleNamespace(
        output=[
            {
                "type": "message",
                "id": item_id or f"msg_{abs(hash(text)) % 10**8}",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        output_text=text,
    )


class FakeResponses:
    """Answers agent requests from a queue and summary requests with a valid summary."""

    def __init__(self, responses):
        self.queue = list(responses)
        self.calls = []
        self.summary_calls = []

    def create(self, **kwargs):
        if not kwargs.get("tools"):
            self.summary_calls.append(copy.deepcopy(kwargs))
            return final(json.dumps(MH.empty_compaction_summary()))
        self.calls.append(copy.deepcopy(kwargs))
        if not self.queue:
            raise AssertionError("Unexpected extra model request")
        response = self.queue.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeClient(llm_client.OpenAIResponsesClient):
    def __init__(self, *responses):
        super().__init__(SimpleNamespace(responses=FakeResponses(responses)), native=True)
        self.responses = self.sdk.responses

    def add(self, *responses):
        self.responses.queue.extend(responses)


def blob(value):
    return json.dumps(value, default=str)


def fake_environment(*, root, workspace, hooks, extra=None):
    """A small stand-in for ``modeling_env.build_environment``."""

    from PIL import Image

    def measure(value):
        step = hooks.step_started("measure", {"value": value})
        result = {"value": value * 2}
        hooks.step_finished(step, json.dumps(result), [], True)
        return result

    def draw(count=1):
        step = hooks.step_started("draw", {"count": count})
        paths = []
        for index in range(count):
            path = Path(workspace) / f"draw_{index}.png"
            Image.new("RGB", (8, 8), (index * 40 % 255, 10, 10)).save(path)
            paths.append(str(path))
        hooks.step_finished(step, json.dumps({"images": paths}), paths, True)
        return paths

    def fail():
        step = hooks.step_started("fail", {})
        hooks.step_finished(step, "boom", [], False)
        raise RuntimeError("boom")

    def submit():
        count = hooks.get_state("cryozeta_submissions", 0) + 1
        hooks.set_state("cryozeta_submissions", count)
        return count

    def secret(name):
        return hooks.secrets.get(name)

    namespace = {"measure": measure, "draw": draw, "fail": fail, "submit": submit, "secret": secret}
    namespace.update(extra or {})
    return namespace


class HarnessCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspace = self.root / "workspaces" / "demo"
        self.workspace.mkdir(parents=True)
        self.store = SessionStore(self.root / "sessions.sqlite3")
        self.addCleanup(self.store.close)
        self.session_id = MH.new_session(
            self.store, model="gpt-test", provider="openai", reasoning_effort=None,
            root=self.root, workspace=self.workspace,
        )
        self.events = []
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)

    def harness(self, *responses, **options):
        client = FakeClient(*responses)
        options.setdefault("environment_factory", fake_environment)
        options.setdefault("instructions", SYSTEM_MARK)
        options.setdefault("child_overlay", CHILD_MARK)
        harness = MH.ModelingHarness(
            client=client, model="gpt-test", store=self.store, session_id=self.session_id,
            root=self.root, workspace=self.workspace,
            emit=lambda event, **payload: self.events.append({"event": event, **payload}),
            **options,
        )
        self.addCleanup(harness.close)
        return harness, client

    def of(self, kind, name=None):
        return [e for e in self.events if e["event"] == kind and (name is None or e.get("name") == name)]


class LoopTests(HarnessCase):
    def test_run_code_keeps_variables_and_returns_the_answer(self):
        harness, client = self.harness(run_code("c1", "x = 41"), run_code("c2", "print(x + 1)"), final("done"))

        result = harness.run_turn("Add one.")

        self.assertEqual((result.outcome, result.text), ("completed", "done"))
        self.assertEqual(harness.namespace["x"], 41)
        calls = client.responses.calls
        self.assertEqual(len(calls), 3)
        self.assertEqual(sorted(tool["name"] for tool in calls[0]["tools"]), ["run_code", "view_image"])
        self.assertIs(calls[0].get("parallel_tool_calls"), False)
        self.assertIn(SYSTEM_MARK, blob(calls[0]))
        self.assertIn("Add one.", blob(calls[0]["input"]))
        self.assertIn("42", blob(calls[2]["input"]))

    def test_code_runs_in_the_workspace(self):
        harness, _ = self.harness(run_code("c1", "import os\nwhere = os.getcwd()"), final("ok"))

        harness.run_turn("Where?")

        self.assertEqual(Path(harness.namespace["where"]).resolve(), self.workspace)

    def test_agent_code_error_is_reported_to_the_model(self):
        harness, client = self.harness(run_code("c1", "1 / 0"), final("it failed"))

        result = harness.run_turn("Divide.")

        self.assertEqual(result.outcome, "completed")
        self.assertIn("ZeroDivisionError", blob(client.responses.calls[1]["input"]))
        (output,) = self.of("tool_output", "run_code")
        self.assertIs(output["ok"], False)

    def test_model_error_gives_an_error_outcome_and_the_next_turn_works(self):
        harness, client = self.harness(RuntimeError("provider down"))

        first = harness.run_turn("First request.")
        client.add(final("recovered"))
        second = harness.run_turn("Second request.")

        self.assertEqual(first.outcome, "error")
        self.assertIn("provider down", first.text)
        self.assertEqual((second.outcome, second.text), ("completed", "recovered"))
        self.assertIn("Second request.", blob(client.responses.calls[-1]["input"]))

    def test_default_limits(self):
        limits = MH.Limits()

        self.assertEqual((limits.max_depth, limits.max_calls, limits.max_model_turns), (3, 24, 600))


class EventTests(HarnessCase):
    def test_function_steps_nest_under_their_run_code_step(self):
        harness, _ = self.harness(run_code("c1", "r = measure(3)"), final("six"))

        harness.run_turn("Measure.")

        kinds = [(e["event"], e.get("name")) for e in self.events if e["event"] in {"tool_call", "tool_output", "answer"}]
        self.assertEqual(
            kinds,
            [
                ("tool_call", "run_code"),
                ("tool_call", "measure"),
                ("tool_output", "measure"),
                ("tool_output", "run_code"),
                ("answer", None),
            ],
        )
        code_call, step_call = self.of("tool_call")
        step_output = self.of("tool_output", "measure")[0]
        code_output = self.of("tool_output", "run_code")[0]
        self.assertNotIn("parent", {k for k, v in code_call.items() if v is not None})
        self.assertEqual(code_call["arguments"], {"code": "r = measure(3)"})
        self.assertEqual(step_call["parent"], code_call["call_id"])
        self.assertEqual(step_call["arguments"], {"value": 3})
        self.assertNotEqual(step_call["call_id"], code_call["call_id"])
        self.assertEqual(step_output["call_id"], step_call["call_id"])
        self.assertEqual(step_output["parent"], code_call["call_id"])
        self.assertEqual(json.loads(step_output["text"]), {"value": 6})
        self.assertIs(step_output["ok"], True)
        self.assertEqual(code_output["call_id"], code_call["call_id"])
        self.assertIs(code_output["ok"], True)
        self.assertEqual(self.of("answer")[0]["text"], "six")

    def test_a_failed_function_step_still_closes_its_event(self):
        harness, _ = self.harness(run_code("c1", "fail()"), final("failed"))

        harness.run_turn("Fail.")

        (step_output,) = self.of("tool_output", "fail")
        self.assertIs(step_output["ok"], False)
        self.assertIn("boom", step_output["text"])
        self.assertIs(self.of("tool_output", "run_code")[0]["ok"], False)

    def test_call_ids_are_unique_across_turns(self):
        harness, client = self.harness(run_code("c1", "measure(1)\nmeasure(2)"), final("a"))
        harness.run_turn("One.")
        client.add(run_code("c2", "measure(3)"), final("b"))
        harness.run_turn("Two.")

        ids = [e["call_id"] for e in self.of("tool_call")]

        self.assertEqual(len(ids), 5)
        self.assertEqual(len(set(ids)), 5)


class ImageTests(HarnessCase):
    def test_step_images_reach_the_model_once_and_are_capped(self):
        harness, client = self.harness(run_code("c1", "draw(3)"), final("seen"), max_images_per_call=2)

        harness.run_turn("Draw.")
        client.add(final("again"))
        harness.run_turn("And again.")

        (step_output,) = self.of("tool_output", "draw")
        self.assertEqual(len(step_output["images"]), 3)
        self.assertTrue(all(url.startswith("data:image/png;base64,") for url in step_output["images"]))
        self.assertEqual(blob(client.responses.calls[1]["input"]).count('"input_image"'), 2)
        self.assertEqual(blob(client.responses.calls[2]["input"]).count('"input_image"'), 2)
        self.assertEqual(self.of("tool_output", "run_code")[0]["images"], [])

    def test_view_image_tool_shows_the_image(self):
        from PIL import Image

        picture = self.workspace / "picture.png"
        Image.new("RGB", (8, 8), (0, 90, 0)).save(picture)
        harness, client = self.harness(view_image("c1", picture), final("green"))

        harness.run_turn("Look.")

        self.assertEqual(blob(client.responses.calls[1]["input"]).count('"input_image"'), 1)
        (output,) = self.of("tool_output", "view_image")
        self.assertEqual(len(output["images"]), 1)
        self.assertIs(output["ok"], True)


class SubAgentTests(HarnessCase):
    def test_child_shares_the_namespace_and_has_a_fresh_context(self):
        harness, client = self.harness(
            run_code("r1", "shared = 7\nreport = rlm('Double the shared value.')"),
            run_code("k1", "child_value = shared * 2"),
            final("The value is 14."),
            final("The sub-agent says 14."),
        )

        result = harness.run_turn("ROOT-ONLY-MARKER: please double it.")

        self.assertEqual((result.outcome, result.text), ("completed", "The sub-agent says 14."))
        self.assertEqual(harness.namespace["report"], "The value is 14.")
        self.assertEqual(harness.namespace["child_value"], 14)
        root_request, child_request = client.responses.calls[0], client.responses.calls[1]
        self.assertIn("Double the shared value.", blob(child_request["input"]))
        self.assertNotIn("ROOT-ONLY-MARKER", blob(child_request["input"]))
        self.assertIn(SYSTEM_MARK, blob(child_request))
        self.assertIn(CHILD_MARK, blob(child_request))
        self.assertNotIn(CHILD_MARK, blob(root_request))
        self.assertNotIn(CHILD_MARK, blob(client.responses.calls[3]))
        self.assertEqual(sorted(tool["name"] for tool in child_request["tools"]), ["run_code", "view_image"])

    def test_child_events_nest_under_the_rlm_step(self):
        harness, _ = self.harness(
            run_code("r1", "report = rlm('Measure four.')"),
            run_code("k1", "measure(4)"),
            final("Eight."),
            final("Done."),
        )

        harness.run_turn("Delegate.")

        root_code = self.of("tool_call", "run_code")[0]
        (rlm_call,) = self.of("tool_call", "rlm")
        child_code = self.of("tool_call", "run_code")[1]
        (step_call,) = self.of("tool_call", "measure")
        (rlm_output,) = self.of("tool_output", "rlm")
        self.assertEqual(rlm_call["parent"], root_code["call_id"])
        self.assertEqual(rlm_call["arguments"], {"task": "Measure four."})
        self.assertEqual(child_code["parent"], rlm_call["call_id"])
        self.assertEqual(step_call["parent"], child_code["call_id"])
        self.assertEqual(rlm_output["text"], "Eight.")
        self.assertEqual(rlm_output["parent"], root_code["call_id"])
        answers = self.of("answer")
        self.assertEqual(answers[-1]["text"], "Done.")
        self.assertIsNone(answers[-1].get("parent"))
        order = [e.get("call_id") for e in self.events if e["event"] in {"tool_call", "tool_output"}]
        self.assertLess(order.index(rlm_call["call_id"]), order.index(child_code["call_id"]))
        self.assertEqual(order[-1], root_code["call_id"])

    def test_message_list_task_and_history_tools(self):
        harness, _ = self.harness(
            run_code("r1", "report = rlm([{'role': 'user', 'content': 'List task.'}])\ncalls = rlm.calls()"),
            final("List done."),
            final("ok"),
        )

        harness.run_turn("Delegate with a list.")

        self.assertEqual(harness.namespace["report"], "List done.")
        self.assertEqual(len(harness.namespace["calls"]), 1)

    def test_depth_limit_raises_inside_agent_code(self):
        harness, client = self.harness(
            run_code("r1", "out = rlm('level one')"),
            run_code("k1", "try:\n    rlm('level two')\nexcept Exception as exc:\n    err = type(exc).__name__ + ': ' + str(exc)"),
            final("child done"),
            final("root done"),
            limits=MH.Limits(max_depth=1),
        )

        result = harness.run_turn("Go deep.")

        self.assertEqual((result.outcome, result.text), ("completed", "root done"))
        self.assertEqual(harness.namespace["out"], "child done")
        self.assertTrue(harness.namespace["err"])
        self.assertEqual(client.responses.queue, [])

    def test_call_limit_is_per_user_message(self):
        harness, client = self.harness(
            run_code("r1", "a = rlm('one')"),
            final("one done"),
            run_code("r2", "try:\n    rlm('two')\nexcept Exception as exc:\n    err = str(exc)"),
            final("first turn done"),
            limits=MH.Limits(max_calls=1),
        )

        harness.run_turn("First.")
        client.add(run_code("r3", "b = rlm('three')"), final("three done"), final("second turn done"))
        second = harness.run_turn("Second.")

        self.assertEqual(harness.namespace["a"], "one done")
        self.assertTrue(harness.namespace["err"])
        self.assertEqual(second.outcome, "completed")
        self.assertEqual(harness.namespace["b"], "three done")

    def test_unhandled_limit_error_shows_in_the_traceback_and_the_turn_goes_on(self):
        harness, client = self.harness(
            run_code("r1", "rlm('one')"),
            final("one done"),
            run_code("r2", "rlm('two')"),
            final("gave up delegating"),
            limits=MH.Limits(max_calls=1),
        )

        result = harness.run_turn("Delegate twice.")

        self.assertEqual((result.outcome, result.text), ("completed", "gave up delegating"))
        self.assertIs(self.of("tool_output", "run_code")[-1]["ok"], False)
        self.assertIn("Traceback", blob(client.responses.calls[-1]["input"]))


class StopTests(HarnessCase):
    def setUp(self):
        super().setUp()
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)

    def test_stop_interrupts_blocking_code_and_the_next_turn_works(self):
        harness, client = self.harness(run_code("c1", "import time\ntime.sleep(60)"))
        timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(timer.cancel)
        started = time.monotonic()

        try:
            result = harness.run_turn("Sleep.")
        except KeyboardInterrupt:
            self.fail("run_turn must turn Stop into an outcome, not raise KeyboardInterrupt")

        self.assertLess(time.monotonic() - started, 15)
        self.assertEqual(result.outcome, "interrupted")
        (output,) = self.of("tool_output", "run_code")
        self.assertIs(output["ok"], False)

        client.add(final("back"))
        second = harness.run_turn("Are you there?")

        self.assertEqual((second.outcome, second.text), ("completed", "back"))
        request = blob(client.responses.calls[-1]["input"])
        self.assertEqual(request.count('"function_call_output"'), 1)
        self.assertIn("c1", request)

    def test_stop_inside_a_sub_agent_ends_the_whole_turn(self):
        harness, client = self.harness(
            run_code("r1", "rlm('sleep')"),
            run_code("k1", "import time\ntime.sleep(60)"),
        )
        timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(timer.cancel)

        try:
            result = harness.run_turn("Delegate a sleep.")
        except KeyboardInterrupt:
            self.fail("run_turn must turn Stop into an outcome, not raise KeyboardInterrupt")

        self.assertEqual(result.outcome, "interrupted")
        calls = {e["call_id"] for e in self.of("tool_call")}
        outputs = {e["call_id"] for e in self.of("tool_output")}
        self.assertEqual(calls, outputs)
        client.add(final("back"))
        self.assertEqual(harness.run_turn("Again.").outcome, "completed")


class RestartTests(HarnessCase):
    def test_restart_restores_context_and_says_variables_are_lost(self):
        first, _ = self.harness(run_code("c1", "x = 5"), final("first done"))
        first.run_turn("Set x.")
        first.close()

        second, client = self.harness(final("second done"), final("third done"))
        result = second.run_turn("Continue.")
        second.run_turn("And once more.")

        self.assertEqual((result.outcome, result.text), ("completed", "second done"))
        self.assertNotIn("x", second.namespace)
        request = blob(client.responses.calls[0]["input"])
        self.assertIn("first done", request)
        self.assertIn("Set x.", request)
        self.assertIn("Continue.", request)
        self.assertEqual(request.count("Python variables"), 1)
        self.assertEqual(blob(client.responses.calls[1]["input"]).count("Python variables"), 1)

    def test_session_state_is_shared_with_children_and_kept_on_restart(self):
        first, _ = self.harness(
            run_code("r1", "n1 = submit()\nrlm('submit one more')"),
            run_code("k1", "n2 = submit()"),
            final("submitted"),
            final("done"),
        )
        first.run_turn("Submit.")
        self.assertEqual((first.namespace["n1"], first.namespace["n2"]), (1, 2))
        first.close()

        second, _ = self.harness(run_code("c9", "n3 = submit()"), final("done"))
        second.run_turn("Submit again.")

        self.assertEqual(second.namespace["n3"], 3)

    def test_restart_after_stop_inside_a_sub_agent(self):
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        first, _ = self.harness(run_code("r1", "rlm('sleep')"), run_code("k1", "import time\ntime.sleep(60)"))
        timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(timer.cancel)
        first.run_turn("Delegate a sleep.")
        first.close()

        second, _ = self.harness(final("resumed"))
        result = second.run_turn("Continue.")

        self.assertEqual((result.outcome, result.text), ("completed", "resumed"))


class SecretTests(HarnessCase):
    SECRET = "s3cr3t-value-1234567890"

    def test_secrets_reach_functions_and_never_reach_the_model_the_store_or_the_app(self):
        harness, client = self.harness(
            run_code("c1", "got = secret('CRYOZETA_PASSWORD')\nprint('password is', got)"),
            final("printed"),
            secrets={"CRYOZETA_PASSWORD": self.SECRET},
        )

        harness.run_turn("Print it.")

        self.assertEqual(harness.namespace["got"], self.SECRET)
        self.assertIn("password is", blob(client.responses.calls[1]["input"]))
        self.assertNotIn(self.SECRET, blob(client.responses.calls))
        self.assertNotIn(self.SECRET, blob(self.events))
        self.assertNotIn(self.SECRET, blob(self.store.load_conversation(self.session_id)))

    def test_scrub_environment_removes_only_credentials(self):
        environ = {
            "OPENAI_API_KEY": "sk-a",
            "ANTHROPIC_API_KEY": "sk-b",
            "CRYOZETA_PASSWORD": "pw",
            "SSH_AUTH_SOCK": "/tmp/agent.sock",
            "PATH": "/usr/bin",
            "HOME": "/home/someone",
            "MODELING_MAX_CRYOZETA_JOBS": "3",
        }

        removed = MH.scrub_environment(environ)

        self.assertEqual(removed["OPENAI_API_KEY"], "sk-a")
        self.assertEqual(removed["CRYOZETA_PASSWORD"], "pw")
        self.assertIn("ANTHROPIC_API_KEY", removed)
        self.assertIn("SSH_AUTH_SOCK", removed)
        self.assertEqual(environ, {"PATH": "/usr/bin", "HOME": "/home/someone", "MODELING_MAX_CRYOZETA_JOBS": "3"})


class CompactionTests(HarnessCase):
    def test_long_history_is_compacted_and_stays_searchable(self):
        harness, client = self.harness(context_window=4000)
        filler = "x" * 3000
        for index in range(6):
            marker = "EARLY-TOKEN-QZ7" if index == 0 else f"turn-{index}"
            client.add(run_code(f"c{index}", f"print({marker!r}, {filler!r})"), final(f"answer {index}"))
            result = harness.run_turn(f"Request {index}.")
            self.assertEqual(result.outcome, "completed")

        self.assertGreaterEqual(len(self.store.list_compactions(self.session_id)), 1)
        self.assertGreaterEqual(len(client.responses.summary_calls), 1)
        last_request = blob(client.responses.calls[-1]["input"])
        self.assertLess(last_request.count(filler), 6)
        self.assertIn("Request 5.", last_request)
        self.assertTrue(harness.namespace["memory_search"]("EARLY-TOKEN-QZ7"))
        self.assertGreaterEqual(len(harness.namespace["conversation_history"]()), 12)


class ImportTests(unittest.TestCase):
    def test_harness_import_does_not_load_reconstruction_or_sdk_modules(self):
        code = (
            "import sys\n"
            f"sys.path[:0] = [{str(MODELING_ROOT)!r}, {str(RECONSTRUCTION_ROOT)!r}]\n"
            "import modeling_harness\n"
            "bad = sorted(name for name in ('harness', 'cryosparc_repl', 'cryosparc', 'relion_repl', 'agents') if name in sys.modules)\n"
            "print(bad)\n"
        )

        output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)

        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(output.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()

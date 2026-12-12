"""The terminal command: retries after transient model-service errors, and the trace."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

MODELING_ROOT = Path(__file__).resolve().parents[1]
for entry in (str(MODELING_ROOT), str(MODELING_ROOT.parent / "reconstruction_agent")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import anthropic  # noqa: E402
import httpx  # noqa: E402
import httpx2  # noqa: E402
import llm_client  # noqa: E402
import modeling_harness as MH  # noqa: E402
import openai  # noqa: E402
import modeller  # noqa: E402
from session_store import SessionStore  # noqa: E402


class ScriptedHarness:
    """Returns queued turn results and records what each turn was given."""

    def __init__(self, *results):
        self.results = list(results)
        self.contents = []

    def run_turn(self, content):
        self.contents.append(content)
        return self.results.pop(0)


def quiet_trace():
    return modeller.TerminalTrace(io.StringIO())


_trace_init = modeller.TerminalTrace.__init__


def quiet_init(self, stream=None):
    _trace_init(self, io.StringIO())


def openai_status(status, code=None, message="error"):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    body = {"error": {"message": message, "type": code or "server_error", "code": code}}
    response = httpx.Response(status, request=request, json=body)
    return openai.APIStatusError(message, response=response, body=body)


def anthropic_status(status, kind="api_error"):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    body = {"type": "error", "error": {"type": kind, "message": kind}}
    response = httpx2.Response(status, request=request, json=body)
    return anthropic.APIStatusError(kind, response=response, body=body)


def failed(error):
    return MH.TurnResult("error", f"{type(error).__name__}: {error}", error)


class TransientTests(unittest.TestCase):
    def test_service_and_network_errors_are_transient(self):
        openai_request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        anthropic_request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        for error in (
            openai_status(500),
            openai_status(503),
            openai_status(408),
            openai_status(409),
            openai_status(429, code="rate_limit_exceeded"),
            anthropic_status(529, "overloaded_error"),
            anthropic_status(429, "rate_limit_error"),
            openai.APIConnectionError(request=openai_request),
            openai.APITimeoutError(request=openai_request),
            anthropic.APIConnectionError(request=anthropic_request),
            anthropic.APITimeoutError(request=anthropic_request),
            httpx.ConnectError("refused"),
            llm_client.GeminiError("Gemini API error 503", status_code=503),
            llm_client.GeminiError("stream closed", retryable=True),
            anthropic_status(200, "overloaded_error"),  # reported inside a stream that began with HTTP 200
            anthropic_status(200, "api_error"),
            ConnectionResetError("reset"),
            TimeoutError("timed out"),
        ):
            self.assertTrue(modeller.is_transient(error), repr(error))

    def test_errors_the_same_request_meets_again_are_not(self):
        for error in (
            openai_status(400, code="invalid_request_error"),
            openai_status(401, code="invalid_api_key"),
            openai_status(404, code="model_not_found"),
            openai_status(429, code="insufficient_quota", message="You exceeded your current quota"),
            openai_status(400, code="context_length_exceeded",
                          message="Your input exceeds the context window of this model."),
            anthropic_status(400, "invalid_request_error"),
            anthropic_status(403, "permission_error"),
            anthropic_status(200, "invalid_request_error"),
            llm_client.GeminiError("Gemini API error 400", status_code=400),
            llm_client.ModelRefusal("The model declined."),
            MH.TurnLimitReached("The agent made 3 model requests (MODELING_MAX_TURNS).", limit=3),
            RuntimeError("The response was incomplete."),
            ValueError("bad value"),
            None,
        ):
            self.assertFalse(modeller.is_transient(error), repr(error))


class RetryTests(unittest.TestCase):
    def test_a_transient_error_continues_the_same_task(self):
        harness = ScriptedHarness(failed(openai_status(500)), MH.TurnResult("completed", "finished"))
        delays = []
        result = modeller.run_with_retry(harness, "model this map", quiet_trace(), sleep=delays.append)
        self.assertEqual(result.outcome, "completed")
        self.assertEqual(harness.contents, ["model this map", modeller.CONTINUE_MESSAGE])
        self.assertEqual(delays, [modeller.RETRY_BASE_SECONDS])

    def test_the_wait_doubles_and_has_a_ceiling(self):
        failure = failed(httpx.ConnectError("refused"))
        harness = ScriptedHarness(*[failure] * 4, MH.TurnResult("completed", "ok"))
        delays = []
        with patch.object(modeller, "RETRY_BASE_SECONDS", 200.0):
            modeller.run_with_retry(harness, "go", quiet_trace(), sleep=delays.append)
        self.assertEqual(delays, [200.0, 400.0, 600.0, 600.0])

    def test_a_permanent_error_is_not_retried(self):
        for error in (llm_client.ModelRefusal("no"), openai_status(429, code="insufficient_quota")):
            harness = ScriptedHarness(failed(error))
            result = modeller.run_with_retry(harness, "go", quiet_trace(), sleep=lambda _: self.fail("slept"))
            self.assertEqual(result.outcome, "error")
            self.assertEqual(len(harness.contents), 1)

    def test_an_error_text_alone_is_not_retried(self):
        harness = ScriptedHarness(MH.TurnResult("error", "InternalServerError: Error code: 500"))
        modeller.run_with_retry(harness, "go", quiet_trace(), sleep=lambda _: self.fail("slept"))
        self.assertEqual(len(harness.contents), 1)

    def test_stop_is_not_retried(self):
        harness = ScriptedHarness(MH.TurnResult("interrupted", "Stopped by the user."))
        result = modeller.run_with_retry(harness, "go", quiet_trace(), sleep=lambda _: self.fail("slept"))
        self.assertEqual(result.outcome, "interrupted")

    def test_gives_up_after_the_configured_retries(self):
        failure = failed(openai_status(502))
        harness = ScriptedHarness(*[failure] * 3)
        with patch.object(modeller, "API_RETRIES", 2):
            result = modeller.run_with_retry(harness, "go", quiet_trace(), sleep=lambda _: None)
        self.assertEqual(result.outcome, "error")
        self.assertEqual(len(harness.contents), 3)


class InterruptTests(unittest.TestCase):
    """Ctrl-C arrives as KeyboardInterrupt in whatever runs at that moment."""

    def test_ctrl_c_during_the_retry_wait_cancels_the_retry(self):
        harness = ScriptedHarness(failed(openai_status(503)))
        stream = io.StringIO()

        def interrupted_sleep(delay):
            raise KeyboardInterrupt

        result = modeller.run_with_retry(harness, "go", modeller.TerminalTrace(stream), sleep=interrupted_sleep)
        self.assertEqual(result.outcome, "error")
        self.assertEqual(harness.contents, ["go"])
        self.assertIn(modeller.RETRY_CANCELLED, stream.getvalue())
        with patch("sys.stderr", io.StringIO()) as errors:
            self.assertEqual(modeller.report(result), 1)
        self.assertEqual(errors.getvalue(), "")

    def test_ctrl_c_just_outside_the_harness_counts_as_a_stop(self):
        class Interrupting:
            def run_turn(self, content):
                raise KeyboardInterrupt

        result = modeller.run_with_retry(Interrupting(), "go", quiet_trace(), sleep=lambda _: self.fail("slept"))
        self.assertEqual(result.outcome, "interrupted")

    def run_main(self, harness, inputs, request=()):
        store = SimpleNamespace(close=lambda: None)
        harness.session_id = "s1"
        harness.close = lambda: None
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(modeller, "SessionStore", lambda path: store), \
                patch.object(modeller, "open_harness", lambda args, store, trace: (harness, "gpt-test", Path(folder))), \
                patch.object(modeller.TerminalTrace, "__init__", quiet_init), \
                patch("builtins.input", side_effect=inputs), \
                patch("sys.stderr", io.StringIO()), \
                patch("signal.signal"):
            return modeller.main([*request, "--session-db", str(Path(folder) / "s.sqlite3")])

    def test_ctrl_c_at_the_prompt_exits_cleanly(self):
        harness = ScriptedHarness(MH.TurnResult("completed", "done"))
        self.assertEqual(self.run_main(harness, ["model it", KeyboardInterrupt()]), 0)
        self.assertEqual(harness.contents, ["model it"])

    def test_a_stopped_turn_returns_to_the_prompt(self):
        harness = ScriptedHarness(MH.TurnResult("interrupted", "Stopped by the user."), MH.TurnResult("completed", "ok"))
        self.assertEqual(self.run_main(harness, ["one", "two", EOFError()]), 0)
        self.assertEqual(harness.contents, ["one", "two"])

    def test_a_one_shot_run_that_is_stopped_exits_130(self):
        harness = ScriptedHarness(MH.TurnResult("interrupted", "Stopped by the user."))
        self.assertEqual(self.run_main(harness, [], request=["model", "it"]), 130)

    def test_ctrl_c_while_starting_exits_cleanly(self):
        def interrupted(args, store, trace):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(modeller, "open_harness", interrupted), \
                patch("sys.stderr", io.StringIO()) as errors:
            code = modeller.main(["--session-db", str(Path(folder) / "s.sqlite3")])
        self.assertEqual(code, 130)
        self.assertIn("Stopped before the agent started", errors.getvalue())


class TurnLimitTests(unittest.TestCase):
    def test_the_terminal_names_the_variable(self):
        error = MH.TurnLimitReached("limit", limit=7)
        text = modeller.error_text(MH.TurnResult("error", "limit", error))
        self.assertIn("7", text)
        self.assertIn("MODELING_MAX_TURNS", text)


class FailingOnce:
    """Model responses from a queue; an exception in the queue is raised once."""

    def __init__(self, *responses):
        self.queue = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs, default=str)))
        response = self.queue.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def final(text):
    message = {"type": "message", "id": "msg_1", "role": "assistant",
               "content": [{"type": "output_text", "text": text, "annotations": []}]}
    return SimpleNamespace(output=[message], output_text=text)


class RealHarnessRetryTests(unittest.TestCase):
    def test_the_continuation_reaches_the_model_with_the_earlier_conversation(self):
        responses = FailingOnce(openai_status(500), final("Done."))
        client = llm_client.OpenAIResponsesClient(SimpleNamespace(responses=responses), native=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store = SessionStore(root / "sessions.sqlite3")
            session_id = MH.new_session(store, model="gpt-test", provider="openai", reasoning_effort="high",
                                        root=root, workspace=root)
            harness = MH.ModelingHarness(
                client=client, model="gpt-test", store=store, session_id=session_id, root=root, workspace=root,
                environment_factory=lambda **kwargs: dict(kwargs.get("extra") or {}),
                instructions="Help.", child_overlay="Child.",
            )
            with patch("sys.stderr", io.StringIO()):
                result = modeller.run_with_retry(harness, "Model the map.", quiet_trace(), sleep=lambda _: None)
            harness.close()
            store.close()
        self.assertEqual((result.outcome, result.text), ("completed", "Done."))
        texts = [item.get("content") for item in responses.calls[-1]["input"] if item.get("role") == "user"]
        self.assertEqual(texts, ["Model the map.", modeller.CONTINUE_MESSAGE])


class TraceTests(unittest.TestCase):
    def test_nested_steps_are_indented_under_their_step(self):
        stream = io.StringIO()
        trace = modeller.TerminalTrace(stream)
        trace("reasoning", text="Plan.")
        trace("tool_call", name="run_code", call_id="c1", arguments={"code": "r = rlm('Check the hand')"})
        trace("tool_call", name="rlm", call_id="s1", parent="c1", arguments={"task": "Check the hand"})
        trace("tool_call", name="run_code", call_id="k1", parent="s1", arguments={"code": "run_daq('m.cif', 'map.mrc')"})
        trace("tool_call", name="run_daq", call_id="s2", parent="k1", arguments={"model_path": "m.cif"})
        trace("tool_output", name="run_daq", call_id="s2", parent="k1", text='{"ok": true}', images=["data:x"], ok=True)
        trace("tool_output", name="run_code", call_id="k1", parent="s1", text=json.dumps({"ok": False, "stdout": "", "traceback": "Boom"}), ok=False)
        trace("answer", text="Left hand.", parent="s1")
        trace("tool_output", name="rlm", call_id="s1", parent="c1", text="Left hand.", ok=True)
        trace("usage", input_tokens=10, cached_tokens=5, output_tokens=2)
        trace("answer", text="The hand is correct.")
        lines = stream.getvalue().splitlines()
        self.assertEqual(lines[0], "[reasoning] Plan.")
        self.assertEqual(lines[1:3], ["[run_code]", "  | r = rlm('Check the hand')"])
        self.assertEqual(lines[3], "  [sub-agent] Check the hand")
        self.assertEqual(lines[4], "    [run_code]")
        self.assertEqual(lines[6], '      [run_daq] {"model_path": "m.cif"}')
        self.assertEqual(lines[7], '      [result run_daq] (1 image) {"ok": true}')
        self.assertEqual(lines[8], "    [failed run_code] Boom")
        self.assertEqual(lines[9], "    [answer] Left hand.")
        self.assertEqual(lines[10], "  [result rlm] Left hand.")
        self.assertEqual(lines[11], "[answer] The hand is correct.")
        self.assertEqual((trace.requests, trace.input_tokens, trace.output_tokens), (1, 15, 2))


if __name__ == "__main__":
    unittest.main()

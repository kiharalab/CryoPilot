"""Harness behaviour beyond the acceptance tests: compaction, budgets, Stop
paths, redaction, resume after a crash, and several sessions in one store."""

from __future__ import annotations

import base64
import copy
import io
import json
import os
import signal
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# Importable both through discover and as tests.test_modeling_harness.
TESTS_DIR = str(Path(__file__).resolve().parent)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import test_rlm_acceptance as fakes  # noqa: E402
from PIL import Image  # noqa: E402

llm_client = fakes.llm_client

MH = fakes.MH
blob = fakes.blob
run_code = fakes.run_code
final = fakes.final
FILLER = "x" * 3000


def with_usage(response, input_tokens=100, output_tokens=20, model="gpt-test"):
    response.usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    response.model = model
    return response


def with_reasoning(response, text):
    response.output.insert(0, {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": text}]})
    return response


class FailingSummaries(fakes.FakeResponses):
    def create(self, **kwargs):
        if not kwargs.get("tools"):
            self.summary_calls.append(kwargs)
            raise RuntimeError("summary service down")
        return super().create(**kwargs)


class Case(fakes.HarnessCase):
    def make(self, client, **options):
        options.setdefault("environment_factory", fakes.fake_environment)
        options.setdefault("instructions", fakes.SYSTEM_MARK)
        options.setdefault("child_overlay", fakes.CHILD_MARK)
        harness = MH.ModelingHarness(
            client=client, model="gpt-test", store=self.store, session_id=self.session_id,
            root=self.root, workspace=self.workspace,
            emit=lambda event, **payload: self.events.append({"event": event, **payload}),
            **options,
        )
        self.addCleanup(harness.close)
        return harness

    def last_input(self, client):
        return blob(client.responses.calls[-1]["input"])

    def assert_balanced(self, harness):
        self.assertEqual(MH.unmatched_function_calls(harness.active_messages), [])
        calls = [e["call_id"] for e in self.of("tool_call")]
        outputs = [e["call_id"] for e in self.of("tool_output")]
        self.assertEqual(sorted(calls), sorted(outputs))


class CompactionTests(Case):
    def test_root_compaction_keeps_head_and_tail_and_restores_after_restart(self):
        harness, client = self.harness(context_window=4000)
        for index in range(4):
            client.add(run_code(f"c{index}", f"print('turn-{index}', {FILLER!r})"), final(f"answer {index}"))
            self.assertEqual(harness.run_turn(f"Request {index}.").outcome, "completed")

        compactions = self.store.list_compactions(self.session_id)
        self.assertGreaterEqual(len(compactions), 1)
        summary_request = client.responses.summary_calls[0]
        self.assertNotIn("tools", summary_request)
        self.assertEqual(summary_request["reasoning"], {"effort": "low"})
        self.assertEqual(summary_request["text"]["format"]["schema"], MH.COMPACTION_JSON_SCHEMA)
        active = harness.active_messages
        self.assertEqual(active[0]["role"], "developer")
        self.assertIn(fakes.SYSTEM_MARK, active[0]["content"])
        self.assertEqual(active[1]["content"], "Request 0.")
        self.assertTrue(active[2]["content"].startswith(MH.COMPACTION_SUMMARY_PREFIX))
        self.assertIn("conversation_history(", active[2]["content"])
        self.assertIn("memory_search(", active[2]["content"])
        self.assertEqual(len(harness.active_item_ids), len(active))
        self.assertEqual(harness.last_summary_item_id, compactions[-1].summary_item_id)
        self.assertIsNotNone(harness.last_summary)

        restored = self.store.load_snapshot(self.session_id)
        self.assertEqual(restored.active_messages, active)
        second, client2 = self.harness(final("resumed"), context_window=4000)
        self.assertEqual(second.active_messages[: len(active)], active)
        self.assertEqual(second.last_summary, harness.last_summary)
        self.assertEqual(second.run_turn("Go on.").outcome, "completed")

    def test_child_frame_compacts_in_its_own_trace(self):
        child_turns = [run_code(f"k{index}", f"print({FILLER!r})") for index in range(4)]
        harness, client = self.harness(
            run_code("r1", "report = rlm('work hard')"), *child_turns, final("child done"), final("root done"),
            context_window=4000,
        )

        result = harness.run_turn("Delegate.")

        self.assertEqual((result.outcome, result.text), ("completed", "root done"))
        self.assertEqual(harness.namespace["report"], "child done")
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertEqual(call.status, "completed")
        items = self.store.list_recursive_items(call.id)
        summaries = [item for item in items if item.origin == "compaction" and isinstance(item.payload, dict)
                     and str(item.payload.get("content", "")).startswith(MH.COMPACTION_SUMMARY_PREFIX)]
        self.assertTrue(summaries)
        self.assertIn(f"rlm.history({call.id})", summaries[0].payload["content"])
        purposes = [turn.purpose for turn in self.store.list_recursive_model_turns(call.id)]
        self.assertIn("compaction", purposes)
        child_last = blob(client.responses.calls[-2]["input"])
        self.assertIn("work hard", child_last)
        self.assertLess(child_last.count(FILLER), 8)
        self.assertEqual(self.store.list_compactions(self.session_id), [])

    def test_failed_summary_request_falls_back_and_still_compacts(self):
        client = fakes.FakeClient()
        client.sdk.responses = FailingSummaries([])
        client.responses = client.sdk.responses
        harness = self.make(client, context_window=4000)
        for index in range(4):
            client.add(run_code(f"c{index}", f"print('turn-{index}', {FILLER!r})"), final(f"answer {index}"))
            self.assertEqual(harness.run_turn(f"Request {index}.").outcome, "completed")

        self.assertGreaterEqual(len(client.responses.summary_calls), 2)  # structured, then prompt-only
        self.assertGreaterEqual(len(self.store.list_compactions(self.session_id)), 1)
        self.assertIn("summary service down", harness.last_summary["summary_failure"])
        self.assertTrue(any("answer" in note for note in harness.last_summary["resume_notes"]))
        self.assertTrue(any("memory_search" in note for note in harness.last_summary["resume_notes"]))

    def test_context_window_error_compacts_and_retries(self):
        harness, client = self.harness()
        for index in range(3):
            client.add(run_code(f"c{index}", f"print('turn-{index}', {FILLER!r})"), final(f"answer {index}"))
            harness.run_turn(f"Request {index}.")
        self.assertEqual(self.store.list_compactions(self.session_id), [])

        client.add(RuntimeError("Error: context_length_exceeded for this model"), final("fits now"))
        result = harness.run_turn("Next.")

        self.assertEqual((result.outcome, result.text), ("completed", "fits now"))
        (compaction,) = self.store.list_compactions(self.session_id)
        self.assertEqual(compaction.reason, "context_window_error")
        self.assertIn(MH.COMPACTION_SUMMARY_PREFIX, self.last_input(client))

    def test_context_error_is_preserved_if_the_summary_does_not_save_tokens(self):
        overflow = RuntimeError("context_length_exceeded")
        harness, client = self.harness(
            run_code("a", "pass"), run_code("b", "pass"), run_code("c", "pass"), overflow,
        )
        result = harness.run_turn("Go.")

        self.assertIs(result.error, overflow)
        self.assertEqual(len(client.responses.calls), 4)
        (record,) = self.store.list_compactions(self.session_id)
        self.assertGreaterEqual(record.metrics["after_tokens_estimate"], record.metrics["before_tokens_estimate"])

    def test_anthropic_compaction_preserves_trace_and_matches_retained_ids(self):
        harness, client = self.harness()
        client.provider = "anthropic"
        for i in range(4):
            client.add(with_reasoning(run_code(str(i), "print(1)"), f"thought {i}"), final(f"answer {i}"))
            self.assertEqual(harness.run_turn(f"request {i}").outcome, "completed")
        prior = dict(zip(harness.active_item_ids, copy.deepcopy(harness.active_messages)))
        self.assertTrue(harness._compact_root(force=True))

        snapshot = self.store.load_snapshot(self.session_id)
        self.assertEqual(snapshot.active_messages, harness.active_messages)
        self.assertEqual(sum(item.get("type") == "reasoning" for item in snapshot.full_history), 4)
        self.assertFalse(any(item.get("type") == "reasoning" for item in snapshot.active_messages))
        self.assertEqual(MH.unmatched_function_calls(snapshot.active_messages), [])
        for item_id, message in zip(snapshot.checkpoint.active_item_ids, snapshot.active_messages, strict=True):
            if item_id != harness.last_summary_item_id:
                self.assertEqual(message, prior[item_id])

    def test_state_survives_compaction_and_child_bundles(self):
        harness, client = self.harness(
            run_code("c0", "submit()"), final("one"),
            context_window=4000,
        )
        harness.run_turn("Submit once.")
        for index in range(1, 4):
            client.add(run_code(f"c{index}", f"print({FILLER!r})"), final(f"answer {index}"))
            harness.run_turn(f"Request {index}.")
        client.add(run_code("r1", "rlm('look')"), run_code("k1", "print('child')"), final("seen"), final("done"))
        harness.run_turn("Delegate.")

        self.assertGreaterEqual(len(self.store.list_compactions(self.session_id)), 1)
        state = self.store.load_snapshot(self.session_id).checkpoint.durable_state
        self.assertEqual(state["env"]["cryozeta_submissions"], 1)

    def test_empty_summary_is_valid_and_the_schema_matches(self):
        summary = MH.empty_compaction_summary()
        self.assertEqual(MH.validate_compaction_summary(summary), summary)
        self.assertEqual(sorted(MH.COMPACTION_JSON_SCHEMA["required"]), sorted(summary))
        broken = dict(summary, model_versions=[{"path": "a.pdb"}])
        with self.assertRaises(ValueError):
            MH.validate_compaction_summary(broken)


class OutputTests(Case):
    def test_long_output_is_clipped_and_kept_in_the_namespace(self):
        harness, client = self.harness(run_code("c1", "print('A' * 200000)"), final("long"))

        harness.run_turn("Print a lot.")

        output = json.loads(harness.active_messages[3]["output"])
        self.assertEqual(output["output_clipped"], ["stdout"])
        self.assertIn("characters omitted", output["stdout"])
        self.assertLess(len(output["stdout"]), 200000)
        self.assertEqual(len(harness.namespace["last_tool_output"]["stdout"]), 200001)

    def test_left_out_images_are_counted_and_named(self):
        harness, client = self.harness(run_code("c1", "draw(3)"), final("seen"), max_images_per_call=1)

        harness.run_turn("Draw.")

        request = client.responses.calls[1]["input"]
        image_message = request[-1]
        self.assertEqual(image_message["role"], "user")
        text = image_message["content"][0]["text"]
        self.assertIn("1 of 3 shown", text)
        self.assertIn("2 image(s) were left out", text)
        self.assertIn("draw_2.png", text)
        self.assertEqual(blob(image_message).count('"input_image"'), 1)

    def test_agent_code_exit_does_not_end_the_turn(self):
        harness, client = self.harness(run_code("c1", "raise SystemExit(3)"), final("still here"))

        result = harness.run_turn("Exit.")

        self.assertEqual((result.outcome, result.text), ("completed", "still here"))
        self.assertIs(self.of("tool_output", "run_code")[0]["ok"], False)

    def test_view_image_of_a_missing_file_fails_softly(self):
        harness, client = self.harness(fakes.view_image("c1", "missing.png"), final("none"))

        harness.run_turn("Look.")

        (output,) = self.of("tool_output", "view_image")
        self.assertIs(output["ok"], False)
        self.assertIn("missing.png", output["text"])


class EventTests(Case):
    def test_usage_reasoning_and_answer_events_carry_their_parent(self):
        harness, client = self.harness(
            with_usage(with_reasoning(run_code("r1", "rlm('child task')"), "root thinks")),
            with_usage(with_reasoning(final("child answer"), "child thinks"), input_tokens=7),
            with_usage(final("root answer"), input_tokens=9),
        )

        harness.run_turn("Go.")

        (rlm_call,) = self.of("tool_call", "rlm")
        usage = self.of("usage")
        self.assertEqual([e["input_tokens"] for e in usage], [100, 7, 9])
        self.assertNotIn("parent", usage[0])
        self.assertEqual(usage[1]["parent"], rlm_call["call_id"])
        self.assertNotIn("parent", usage[2])
        self.assertEqual(usage[0]["model"], "gpt-test")
        reasoning = self.of("reasoning")
        self.assertEqual([e["text"] for e in reasoning], ["root thinks", "child thinks"])
        self.assertEqual(reasoning[1]["parent"], rlm_call["call_id"])
        answers = self.of("answer")
        self.assertEqual([(e["text"], e.get("parent")) for e in answers],
                         [("child answer", rlm_call["call_id"]), ("root answer", None)])

    def test_text_before_a_tool_call_is_an_answer_event(self):
        response = run_code("c1", "x = 1")
        response.output.insert(0, final("Let me check.").output[0])
        harness, client = self.harness(response, final("done"))

        harness.run_turn("Check.")

        self.assertEqual([e["text"] for e in self.of("answer")], ["Let me check.", "done"])

    def test_before_model_request_runs_before_every_request_including_summaries(self):
        order = []
        harness, client = self.harness(context_window=4000, before_model_request=lambda: order.append("hold"))
        original = client.responses.create

        def create(**kwargs):
            order.append("create")
            return original(**kwargs)

        client.responses.create = create
        for index in range(4):
            client.add(run_code(f"c{index}", f"print({FILLER!r})"), final(f"answer {index}"))
            harness.run_turn(f"Request {index}.")

        self.assertGreaterEqual(len(client.responses.summary_calls), 1)
        self.assertEqual(order, ["hold", "create"] * (len(order) // 2))
        self.assertEqual(len(order) // 2, len(client.responses.calls) + len(client.responses.summary_calls))

    def test_request_carries_reasoning_settings_of_the_session(self):
        session_id = MH.new_session(
            self.store, model="gpt-test", provider="openai", reasoning_effort="high",
            root=self.root, workspace=self.workspace,
        )
        self.session_id = session_id
        harness, client = self.harness(final("ok"))

        harness.run_turn("Hi.")

        self.assertEqual(client.responses.calls[0]["reasoning"], {"summary": "detailed", "effort": "high"})
        self.assertIn(str(self.workspace), client.responses.calls[0]["input"][0]["content"])


class LimitTests(Case):
    def test_root_turn_cap_ends_with_an_error_and_a_valid_conversation(self):
        harness, client = self.harness(run_code("c1", "a = 1"), run_code("c2", "b = 2"), run_code("c3", "c = 3"))
        harness.max_turns = 2

        result = harness.run_turn("Loop.")

        self.assertEqual(result.outcome, "error")
        self.assertIn("MODELING_MAX_TURNS", result.text)
        self.assertEqual(len(client.responses.calls), 2)
        self.assert_balanced(harness)
        client.responses.queue.clear()
        client.add(final("continued"))
        self.assertEqual(harness.run_turn("Go on.").outcome, "completed")

    def test_model_turn_budget_stops_a_child_and_raises_in_agent_code(self):
        harness, client = self.harness(
            run_code("r1", "try:\n    rlm('two turns')\nexcept Exception as exc:\n    err = type(exc).__name__"),
            run_code("k1", "x = 1"),
            final("root done"),
            limits=MH.Limits(max_model_turns=1),
        )

        result = harness.run_turn("Delegate.")

        self.assertEqual((result.outcome, result.text), ("completed", "root done"))
        self.assertEqual(harness.namespace["err"], "RLMBudgetExceeded")
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertEqual(call.status, "budget_exhausted")
        (rlm_output,) = self.of("tool_output", "rlm")
        self.assertIs(rlm_output["ok"], False)
        self.assert_balanced(harness)

    def test_rlm_calls_and_history(self):
        harness, client = self.harness(
            run_code("r1", "out = rlm('Say hi.')\ncalls = rlm.calls()\nhist = rlm.history(calls[0]['id'])"),
            final("hi"),
            final("done"),
        )

        harness.run_turn("Delegate.")

        (call,) = harness.namespace["calls"]
        self.assertEqual((call["status"], call["final_output"], call["depth"]), ("completed", "hi", 1))
        history = harness.namespace["hist"]
        self.assertEqual(history[0]["role"], "developer")
        self.assertIn(fakes.CHILD_MARK, history[0]["content"])
        self.assertEqual(history[1], {"role": "user", "content": "Say hi."})
        self.assertIn("hi", blob(history[-1]))

    def test_rlm_outside_run_code_is_refused(self):
        harness, _ = self.harness()
        with self.assertRaises(MH.RLMUsageError):
            harness.namespace["rlm"]("no frame")


class SecretTests(Case):
    SECRET = "zz-secret-token-0987654321"

    def test_secrets_stay_out_of_child_traces_events_and_summaries(self):
        harness, client = self.harness(
            run_code("r1", "report = rlm('leak it')"),
            run_code("k1", "print(secret('CRYOZETA_PASSWORD'))"),
            final(f"The password is {self.SECRET}"),
            final("done"),
            secrets={"CRYOZETA_PASSWORD": self.SECRET},
            context_window=4000,
        )
        harness.run_turn("Delegate.")
        for index in range(3):
            client.add(run_code(f"c{index}", f"print(secret('CRYOZETA_PASSWORD'), {FILLER!r})"), final("ok"))
            harness.run_turn(f"Request {index}.")

        self.assertIn("[REDACTED]", harness.namespace["report"])
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertNotIn(self.SECRET, blob([item.payload for item in self.store.list_recursive_items(call.id)]))
        self.assertNotIn(self.SECRET, blob(self.store.get_recursive_call(call.id).final_output))
        self.assertGreaterEqual(len(client.responses.summary_calls), 1)
        self.assertNotIn(self.SECRET, blob(client.responses.summary_calls))
        self.assertNotIn(self.SECRET, blob(client.responses.calls))
        self.assertNotIn(self.SECRET, blob(self.events))
        self.assertNotIn(self.SECRET, blob(self.store.load_conversation(self.session_id)))


    def test_secrets_with_quotes_are_redacted_in_step_text_and_partial_output(self):
        secret = 'pw"with\\quote-123456789'

        def environment(*, root, workspace, hooks, extra=None):
            namespace = fakes.fake_environment(root=root, workspace=workspace, hooks=hooks, extra=extra)

            def login():
                step = hooks.step_started("login", {})
                hooks.step_finished(step, json.dumps({"user": "me", "note": hooks.secrets["CRYOZETA_PASSWORD"]}))
                print("got", hooks.secrets["CRYOZETA_PASSWORD"])
                raise KeyboardInterrupt

            namespace["login"] = login
            return namespace

        harness, client = self.harness(
            run_code("c1", "login()"), secrets={"CRYOZETA_PASSWORD": secret}, environment_factory=environment
        )

        self.assertEqual(harness.run_turn("Log in.").outcome, "interrupted")

        (step_output,) = self.of("tool_output", "login")
        self.assertEqual(json.loads(step_output["text"]), {"user": "me", "note": "[REDACTED]"})
        stored = self.store.load_conversation(self.session_id)
        self.assertNotIn(json.dumps(secret)[1:-1], blob(stored))
        self.assertNotIn(secret, blob(self.events))
        output = json.loads(stored[-1]["output"])
        self.assertIn("got [REDACTED]", output["stdout"])


class ShortSecretTests(Case):
    PASSWORD = "Tr0ub4dr"  # 8 characters, as a person might choose

    def test_an_eight_character_password_is_removed_everywhere(self):
        harness, client = self.harness(
            run_code("r1", "report = rlm('check the login')"),
            run_code("k1", "print('child: password is', secret('CRYOZETA_PASSWORD'))"),
            final(f"I logged in with {self.PASSWORD} just now."),
            final("done"),
            secrets={"CRYOZETA_PASSWORD": self.PASSWORD},
            context_window=4000,
        )
        harness.run_turn("Delegate.")
        for index in range(3):
            client.add(
                run_code(f"c{index}", f"print('password is', secret('CRYOZETA_PASSWORD'), {FILLER!r})"),
                final("ok"),
            )
            harness.run_turn(f"Request {index}.")

        self.assertEqual(harness.namespace["report"], "I logged in with [REDACTED] just now.")
        self.assertIn("password is [REDACTED]", blob(client.responses.calls[-1]["input"]) + blob(client.responses.calls))
        self.assertNotIn(self.PASSWORD, blob(client.responses.calls))
        self.assertNotIn(self.PASSWORD, blob(self.store.load_conversation(self.session_id)))
        self.assertNotIn(self.PASSWORD, blob(self.events))
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertNotIn(self.PASSWORD, blob([item.payload for item in self.store.list_recursive_items(call.id)]))
        self.assertNotIn(self.PASSWORD, blob(self.store.get_recursive_call(call.id).final_output))
        self.assertGreaterEqual(len(self.store.list_compactions(self.session_id)), 1)
        self.assertGreaterEqual(len(client.responses.summary_calls), 1)
        self.assertNotIn(self.PASSWORD, blob(client.responses.summary_calls))
        self.assertNotIn(self.PASSWORD, blob(harness.last_summary))

    def test_a_three_character_value_inside_text_is_left_alone(self):
        def environment(*, root, workspace, hooks, extra=None):
            namespace = fakes.fake_environment(root=root, workspace=workspace, hooks=hooks, extra=extra)

            def score():
                step = hooks.step_started("score", {"chain": "abc"})
                hooks.step_finished(step, json.dumps({"chain": "abc", "label": "abc-1"}))
                return "abc"

            namespace["score"] = score
            return namespace

        harness, client = self.harness(
            run_code("c1", "print('chain abc scored', score())"), final("abc is fine"),
            secrets={"SHORT_PASSWORD": "abc"}, environment_factory=environment,
        )

        result = harness.run_turn("Score.")

        self.assertEqual(result.text, "abc is fine")
        (step_output,) = self.of("tool_output", "score")
        # The step text stays valid JSON. A string that is exactly the short
        # secret is still removed (the whole-text rule); text around it is not.
        self.assertEqual(json.loads(step_output["text"]), {"chain": "[REDACTED]", "label": "abc-1"})
        self.assertIn("chain abc scored abc", blob(client.responses.calls[1]["input"]))

    def test_short_values_are_removed_when_they_are_the_whole_text_and_longest_goes_first(self):
        self.assertEqual(MH.redact_text("abc", ["abc"]), "[REDACTED]")
        self.assertEqual(MH.redact_text("pw hunter2x and hunter2x-extra", ["hunter2x", "hunter2x-extra"]),
                         "pw [REDACTED] and [REDACTED]")
        self.assertEqual(MH.redact_text("key Tr0ub4dr", guessed=["Tr0ub4dr"]), "key Tr0ub4dr")


class StopTests(Case):
    def test_stop_during_a_model_request(self):
        harness, client = self.harness(run_code("c1", "x = 1"), KeyboardInterrupt())

        result = harness.run_turn("Work.")

        self.assertEqual(result.outcome, "interrupted")
        self.assertEqual(self.store.get_session(self.session_id).status, "interrupted")
        self.assert_balanced(harness)
        client.add(final("back"))
        self.assertEqual(harness.run_turn("Again.").outcome, "completed")

    def test_stop_while_paused_before_a_request(self):
        calls = []

        def gate():
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt

        harness, client = self.harness(run_code("c1", "x = 1"), final("unused"), before_model_request=gate)

        self.assertEqual(harness.run_turn("Work.").outcome, "interrupted")
        self.assertEqual(len(client.responses.calls), 1)
        self.assert_balanced(harness)

    def test_stop_inside_a_step_that_never_finishes_closes_it_first(self):
        def environment(*, root, workspace, hooks, extra=None):
            namespace = fakes.fake_environment(root=root, workspace=workspace, hooks=hooks, extra=extra)

            def hang():
                hooks.step_started("hang", {})
                raise KeyboardInterrupt

            namespace["hang"] = hang
            return namespace

        harness, client = self.harness(run_code("c1", "print('before')\nhang()"), environment_factory=environment)

        result = harness.run_turn("Hang.")

        self.assertEqual(result.outcome, "interrupted")
        kinds = [(e["event"], e["name"]) for e in self.events if e["event"] in {"tool_call", "tool_output"}]
        self.assertEqual(
            kinds,
            [("tool_call", "run_code"), ("tool_call", "hang"), ("tool_output", "hang"), ("tool_output", "run_code")],
        )
        self.assertIs(self.of("tool_output", "hang")[0]["ok"], False)
        stored = json.loads(harness.active_messages[-1]["output"])
        self.assertTrue(stored["interrupted"])
        self.assertIn("before", stored["stdout"])

    def test_stop_during_a_child_request_marks_the_call_and_turn_interrupted(self):
        harness, client = self.harness(run_code("r1", "rlm('think')"), KeyboardInterrupt())

        result = harness.run_turn("Delegate.")

        self.assertEqual(result.outcome, "interrupted")
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertEqual(call.status, "interrupted")
        (turn,) = self.store.list_recursive_model_turns(call.id)
        self.assertEqual(turn.status, "interrupted")
        self.assert_balanced(harness)
        client.add(final("back"))
        self.assertEqual(harness.run_turn("Again.").outcome, "completed")


class ResumeTests(Case):
    def test_resume_after_a_crash_in_the_middle_of_a_tool_call(self):
        first, _ = self.harness(final("first done"))
        first.run_turn("Start.")
        user_item = self.store.list_conversation_items(self.session_id)[1]
        call = fakes.function_call("c9", "run_code", {"code": "rlm('x')"})
        call_ids, _ = self.store.append_items_and_checkpoint(
            self.session_id, "model", [call], active_item_ids=first.active_item_ids,
            durable_state={"env": {"cryozeta_submissions": 2}},
        )
        orphan = self.store.create_recursive_call(
            self.session_id, invoking_call_id="c9", bootstrap_items=[{"role": "user", "content": "x"}],
            root_turn_item_id=user_item.id, root_function_call_item_id=call_ids[0], root_function_call_id="c9",
        )
        first.close()

        second, client = self.harness(run_code("c10", "n = submit()"), final("resumed"))
        result = second.run_turn("Continue.")

        self.assertEqual((result.outcome, result.text), ("completed", "resumed"))
        self.assertEqual(second.namespace["n"], 3)
        request = client.responses.calls[0]["input"]
        outputs = [item for item in request if item.get("type") == "function_call_output"]
        self.assertEqual([item["call_id"] for item in outputs], ["c9"])
        self.assertIn("process stopped", outputs[0]["output"])
        note = next(item for item in request if str(item.get("content", "")).startswith(MH.RESUME_PREFIX))
        self.assertIn(str(orphan.id), note["content"])
        self.assertEqual(self.store.get_recursive_call(orphan.id).status, "interrupted")
        self.assertEqual(blob(request).count("Python variables"), 1)

    def test_environment_can_use_state_while_it_is_built_on_a_resumed_session(self):
        first, _ = self.harness(run_code("c1", "submit()"), final("one"))
        first.run_turn("Submit.")
        first.close()
        seen = {}

        def environment(*, root, workspace, hooks, extra=None):
            seen["count"] = hooks.get_state("cryozeta_submissions", 0)
            hooks.set_state("built", True)
            return fakes.fake_environment(root=root, workspace=workspace, hooks=hooks, extra=extra)

        second, client = self.harness(final("two"), environment_factory=environment)
        second.run_turn("Again.")

        self.assertEqual(seen["count"], 1)
        request = blob(client.responses.calls[0]["input"])
        self.assertIn(fakes.SYSTEM_MARK, request)
        self.assertIn("Submit.", request)
        state = self.store.load_snapshot(self.session_id).checkpoint.durable_state["env"]
        self.assertEqual(state, {"cryozeta_submissions": 1, "built": True})

    def test_a_second_session_in_the_same_store_is_independent(self):
        first, client1 = self.harness(run_code("a1", "x = 'first'"), final("one"))
        first.run_turn("First session.")
        self.session_id = MH.new_session(
            self.store, model="gpt-test", provider="openai", reasoning_effort=None,
            root=self.root, workspace=self.workspace,
        )
        second, client2 = self.harness(run_code("b1", "y = 'second'"), final("two"))
        second.run_turn("Second session.")
        client1.add(final("one again"))
        self.assertEqual(first.run_turn("More.").text, "one again")

        self.assertNotIn("y", first.namespace)
        self.assertNotIn("x", second.namespace)
        self.assertNotIn("Python variables", blob(client2.responses.calls))
        self.assertNotIn("First session.", blob(client2.responses.calls))
        self.assertNotIn("Second session.", blob(client1.responses.calls))
        self.assertEqual(len(self.store.load_conversation(self.session_id)), 5)


class ImportTests(Case):
    def test_fakes_do_not_import_the_environment_or_prompts(self):
        # A fresh interpreter, so modules loaded by other tests do not hide an import.
        script = (
            "import sys, tempfile\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {TESTS_DIR!r})\n"
            "import test_rlm_acceptance as fakes\n"
            "from session_store import SessionStore\n"
            "MH = fakes.MH\n"
            "root = Path(tempfile.mkdtemp())\n"
            "store = SessionStore(root / 's.sqlite3')\n"
            "sid = MH.new_session(store, model='m', provider='openai', reasoning_effort=None, root=root, workspace=root)\n"
            "MH.ModelingHarness(client=fakes.FakeClient(), model='m', store=store, session_id=sid, root=root,\n"
            "    workspace=root, environment_factory=fakes.fake_environment, instructions='i', child_overlay='c')\n"
            "print(sorted(name for name in ('modeling_env', 'prompts', 'tools', 'harness') if name in sys.modules))\n"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "[]")

    def test_scrub_environment_defaults_to_os_environ(self):
        with mock.patch.dict(os.environ, {"MODELING_TEST_API_KEY": "value", "MODELING_TEST_PLAIN": "1"}, clear=True):
            removed = MH.scrub_environment()
            self.assertEqual(removed, {"MODELING_TEST_API_KEY": "value"})
            self.assertEqual(dict(os.environ), {"MODELING_TEST_PLAIN": "1"})

    def test_scrub_environment_matches_auth_only_as_a_word(self):
        environ = {
            "SSH_AUTH_SOCK": "/tmp/agent.sock",
            "X_AUTH_TOKEN": "t",
            "PROXY_AUTHORIZATION": "Basic abc",
            "GIT_AUTHOR_NAME": "Someone",
            "GIT_AUTHOR_EMAIL": "someone@example.org",
            "XAUTHORITY": "/home/someone/.Xauthority",
        }

        removed = MH.scrub_environment(environ)

        self.assertEqual(sorted(removed), ["PROXY_AUTHORIZATION", "SSH_AUTH_SOCK", "X_AUTH_TOKEN"])
        self.assertEqual(sorted(environ), ["GIT_AUTHOR_EMAIL", "GIT_AUTHOR_NAME", "XAUTHORITY"])



def image_urls(items):
    """Data URLs of every input_image in request input items."""

    return [
        part["image_url"]
        for item in items
        if isinstance(item, dict) and isinstance(item.get("content"), list)
        for part in item["content"]
        if isinstance(part, dict) and part.get("type") == "input_image"
    ]


def decode(url):
    header, data = url.split(",", 1)
    return header, Image.open(io.BytesIO(base64.b64decode(data)))


SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="10" height="10"/></svg>'


def write_svg_and_tiff(workspace):
    (Path(workspace) / "plot.svg").write_text(SVG)
    # A float TIFF wider than the 2000 px cap, like a cryo-EM micrograph.
    Image.new("F", (3000, 40), 1.5).save(Path(workspace) / "mic.tif")


def step_image_environment(*, root, workspace, hooks, extra=None):
    namespace = fakes.fake_environment(root=root, workspace=workspace, hooks=hooks, extra=extra)

    def odd_images():
        write_svg_and_tiff(workspace)
        step = hooks.step_started("odd_images", {})
        hooks.step_finished(step, "{}", ["plot.svg", "mic.tif"], True)

    def snap(color):
        # Writes the same file name every time, as a render function does.
        path = Path(workspace) / "render.png"
        step = hooks.step_started("snap", {"color": list(color)})
        Image.new("RGB", (8, 8), tuple(color)).save(path)
        hooks.step_finished(step, "{}", [str(path)], True)

    namespace.update({"odd_images": odd_images, "snap": snap})
    return namespace


class ImageTests(Case):
    def assert_requests_build_for_every_provider(self, request):
        llm_client.AnthropicMessagesClient(None).messages_request(copy.deepcopy(request))
        items = copy.deepcopy(request["input"])
        llm_client.OpenAIResponsesClient(None).fit_images(items)

    def test_view_image_refuses_svg_and_converts_tiff_to_a_small_png(self):
        write_svg_and_tiff(self.workspace)
        harness, client = self.harness(
            fakes.view_image("c1", "plot.svg"), fakes.view_image("c2", "mic.tif"), final("seen")
        )

        self.assertEqual(harness.run_turn("Look.").outcome, "completed")

        svg_output, tif_output = self.of("tool_output", "view_image")
        self.assertIs(svg_output["ok"], False)
        self.assertIn("Not a readable image", svg_output["text"])
        self.assertEqual(svg_output["images"], [])
        self.assertIs(tif_output["ok"], True)
        request = client.responses.calls[-1]
        (url,) = image_urls(request["input"])
        self.assertEqual(tif_output["images"], [url])
        header, picture = decode(url)
        self.assertEqual(header, "data:image/png;base64")
        self.assertEqual(max(picture.size), 2000)
        self.assert_requests_build_for_every_provider(request)
        Image.new("I;16", (16, 16), 4000).save(self.workspace / "mic16.tif")
        self.assertTrue(MH.image_data_url(self.workspace / "mic16.tif").startswith("data:image/png;base64,"))

    def test_step_images_are_checked_converted_and_scaled(self):
        harness, client = self.harness(
            run_code("c1", "odd_images()"), final("seen"), environment_factory=step_image_environment
        )

        self.assertEqual(harness.run_turn("Draw.").outcome, "completed")

        (step_output,) = self.of("tool_output", "odd_images")
        (event_url,) = step_output["images"]
        request = client.responses.calls[-1]
        self.assertEqual(image_urls(request["input"]), [event_url])
        header, picture = decode(event_url)
        self.assertEqual((header, max(picture.size)), ("data:image/png;base64", 2000))
        self.assert_requests_build_for_every_provider(request)

    def test_image_cap_and_conversion_hold_inside_a_sub_agent(self):
        harness, client = self.harness(
            run_code("r1", "rlm('draw')"),
            run_code("k1", "draw(3)\nodd_images()"),
            final("child saw"),
            final("done"),
            max_images_per_call=1,
            environment_factory=step_image_environment,
        )

        self.assertEqual(harness.run_turn("Delegate.").outcome, "completed")

        child_request = client.responses.calls[2]
        self.assertIn(fakes.CHILD_MARK, blob(child_request["input"]))
        image_message = child_request["input"][-1]
        self.assertIn("1 of 4 shown", image_message["content"][0]["text"])
        self.assertIn("3 image(s) were left out", image_message["content"][0]["text"])
        self.assertEqual(len(image_urls(child_request["input"])), 1)
        (step_output,) = self.of("tool_output", "odd_images")
        (rlm_call,) = self.of("tool_call", "rlm")
        self.assertEqual(self.of("tool_call", "run_code")[1]["parent"], rlm_call["call_id"])
        self.assertTrue(step_output["images"][0].startswith("data:image/png;base64,"))
        self.assert_requests_build_for_every_provider(child_request)

    def test_a_file_written_again_gives_one_image_per_picture(self):
        code = "for color in [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 0, 0)]:\n    snap(color)"
        harness, client = self.harness(
            run_code("c1", code), final("seen"), environment_factory=step_image_environment
        )

        harness.run_turn("Render.")

        step_urls = [event["images"][0] for event in self.of("tool_output", "snap")]
        self.assertEqual(len(step_urls), 4)
        self.assertEqual(len(set(step_urls)), 3)
        self.assertEqual(step_urls[0], step_urls[3])
        colors = [decode(url)[1].convert("RGB").getpixel((0, 0)) for url in step_urls[:3]]
        self.assertEqual(colors, [(255, 0, 0), (0, 255, 0), (0, 0, 255)])
        model_urls = image_urls(client.responses.calls[-1]["input"])
        self.assertEqual(model_urls, step_urls[:3])


class CodeRedactionTests(Case):
    def test_code_runs_as_the_model_wrote_it(self):
        harness, client = self.harness(
            run_code("c1", 'max_token = 5\nprint("password:", max_token)\nresult = "ok"'),
            run_code("c2", "protein = 3\nseen = protein"),
            run_code("r1", "report = rlm('child')"),
            run_code("k1", "protein = 4\nchild_seen = protein"),
            final("child done"),
            final("done"),
            secrets={"LAB_PASSWORD": "protein"},
        )

        self.assertEqual(harness.run_turn("Run.").outcome, "completed")

        self.assertEqual((harness.namespace["result"], harness.namespace["max_token"]), ("ok", 5))
        self.assertEqual(harness.namespace["seen"], 3)
        self.assertEqual(harness.namespace["child_seen"], 4)
        stored = blob(self.store.load_conversation(self.session_id))
        self.assertNotIn("protein", stored)
        self.assertIn("max_token = 5", stored)
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertNotIn("protein", blob([item.payload for item in self.store.list_recursive_items(call.id)]))
        self.assertNotIn("protein", blob(self.events))
        self.assertNotIn("protein", blob(client.responses.calls))

    def test_stored_arguments_stay_valid_json_with_labels_redacted(self):
        harness, client = self.harness(
            run_code("c1", "# token=abc1"),
            run_code("c2", "x = 1\nnote = \"\"\"\ntoken=abc2\n\"\"\""),
            run_code("r1", "rlm('child')"),
            run_code("k1", "print(1)\n# password: abc3"),
            final("child done"),
            final("done"),
        )

        self.assertEqual(harness.run_turn("Run.").outcome, "completed")

        (call,) = self.store.list_recursive_calls(self.session_id)
        stored = self.store.load_conversation(self.session_id)
        trace = [item.payload for item in self.store.list_recursive_items(call.id)]
        calls = [item for item in stored + trace if isinstance(item, dict) and item.get("type") == "function_call"]
        self.assertEqual(len(calls), 4)
        for item in calls:
            json.loads(item["arguments"])
        for value in ("abc1", "abc2", "abc3"):
            self.assertNotIn(value, blob(stored) + blob(trace))
        ImageTests.assert_requests_build_for_every_provider(self, client.responses.calls[-1])

    def test_redaction_is_idempotent_and_keeps_identifiers(self):
        secrets = ["hunter2-long", "EDACTE"]
        for text in [
            "password: hunter2",
            'token="abc" and secret=\'x\'',
            "Authorization: Bearer abc.def",
            "key sk-abcdefghijklmnopqrstu",
            "my hunter2-long and EDACTE",
            '{"code": "print(\\"password: abc\\\\nnext\\")"}',
        ]:
            once = MH.redact_text(text, secrets)
            self.assertEqual(MH.redact_text(once, secrets), once, text)
        self.assertEqual(MH.redact_text("max_token = 5\nmy_password=3"), "max_token = 5\nmy_password=3")
        self.assertEqual(MH.redact_text("password: abc\\nnext"), "password: [REDACTED]\\nnext")
        self.assertEqual(MH.redact_text("a task-abcdefghijklmnop"), "a task-abcdefghijklmnop")


class StopFlagTests(Case):
    def setUp(self):
        super().setUp()
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)

    def test_a_bare_except_in_agent_code_does_not_swallow_stop(self):
        code = (
            "import os, signal\n"
            "swallowed = 0\n"
            "try:\n"
            "    os.kill(os.getpid(), signal.SIGINT)\n"
            "    import time; time.sleep(5)\n"
            "except:\n"
            "    swallowed += 1\n"
            "after = True\n"
        )
        harness, client = self.harness(run_code("c1", code), final("unused"))

        result = harness.run_turn("Work.")

        self.assertEqual(result.outcome, "interrupted")
        self.assertEqual(harness.namespace["swallowed"], 1)
        self.assertEqual(len(client.responses.calls), 1)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
        self.assert_balanced(harness)
        client.responses.queue.clear()
        client.add(final("back"))
        self.assertEqual(harness.run_turn("Again.").outcome, "completed")

    def test_stop_swallowed_in_a_sub_agent_and_in_a_step_still_ends_the_turn(self):
        def environment(*, root, workspace, hooks, extra=None):
            namespace = fakes.fake_environment(root=root, workspace=workspace, hooks=hooks, extra=extra)

            def careful():
                step = hooks.step_started("careful", {})
                try:
                    os.kill(os.getpid(), signal.SIGINT)
                except BaseException:
                    pass
                hooks.step_finished(step, "{}", [], True)
                namespace["step_went_on"] = True

            namespace["careful"] = careful
            return namespace

        harness, client = self.harness(
            run_code("r1", "try:\n    rlm('be careful')\nexcept BaseException:\n    pass\nroot_after = True"),
            run_code("k1", "try:\n    careful()\nexcept:\n    pass\nchild_after = True"),
            final("unused"),
            environment_factory=environment,
        )

        self.assertEqual(harness.run_turn("Delegate.").outcome, "interrupted")

        self.assertNotIn("step_went_on", harness.namespace)
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertEqual(call.status, "interrupted")
        self.assertEqual(len(client.responses.calls), 2)
        self.assert_balanced(harness)

    def test_an_ignored_sigint_stays_ignored(self):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        harness, client = self.harness(run_code("c1", "x = 1"), final("done"))

        self.assertEqual(harness.run_turn("Work.").outcome, "completed")

        self.assertEqual(signal.getsignal(signal.SIGINT), signal.SIG_IGN)


class BaseExceptionTests(Case):
    def assert_settled(self, harness):
        self.assertNotEqual(self.store.get_session(self.session_id).status, "running")
        snapshot = self.store.load_snapshot(self.session_id)
        self.assertEqual(MH.unmatched_function_calls(snapshot.active_messages), [])
        self.assertEqual(MH.unmatched_function_calls(snapshot.full_history), [])
        self.assertNotIn("running", [call.status for call in self.store.list_recursive_calls(self.session_id)])
        self.assert_balanced(harness)

    def test_cancelled_error_and_generator_exit_in_agent_code_are_reported(self):
        for code in ("import asyncio\nraise asyncio.CancelledError()", "raise GeneratorExit()"):
            with self.subTest(code=code):
                self.events.clear()
                self.session_id = MH.new_session(
                    self.store, model="gpt-test", provider="openai", reasoning_effort=None,
                    root=self.root, workspace=self.workspace,
                )
                harness, client = self.harness(run_code("c1", code), final("went on"))

                result = harness.run_turn("Go.")

                self.assertEqual((result.outcome, result.text), ("completed", "went on"))
                output = json.loads(harness.active_messages[3]["output"])
                self.assertIs(output["ok"], False)
                self.assertIn("CancelledError" if "Cancelled" in code else "GeneratorExit", output["traceback"])
                self.assert_settled(harness)

    def test_cancelled_error_in_sub_agent_code_is_reported(self):
        harness, client = self.harness(
            run_code("r1", "out = rlm('x')"),
            run_code("k1", "import asyncio\nraise asyncio.CancelledError()"),
            final("child done"),
            final("done"),
        )

        self.assertEqual(harness.run_turn("Go.").outcome, "completed")

        self.assertEqual(harness.namespace["out"], "child done")
        self.assert_settled(harness)

    def test_cancelled_error_from_a_sub_agent_request_raises_in_agent_code(self):
        import asyncio

        harness, client = self.harness(
            run_code("r1", "try:\n    rlm('x')\nexcept Exception as exc:\n    err = type(exc).__name__"),
            asyncio.CancelledError("provider task cancelled"),
            final("done"),
        )

        self.assertEqual(harness.run_turn("Go.").outcome, "completed")

        self.assertEqual(harness.namespace["err"], "RLMProviderError")
        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertEqual(call.status, "failed")
        (turn,) = self.store.list_recursive_model_turns(call.id)
        self.assertEqual(turn.status, "failed")
        self.assert_settled(harness)

    def test_a_base_exception_outside_agent_code_ends_the_turn_as_an_error(self):
        import asyncio

        harness, client = self.harness(
            run_code("r1", "x = 1"), asyncio.CancelledError("provider task cancelled"),
        )

        result = harness.run_turn("Go.")

        self.assertEqual(result.outcome, "error")
        self.assertIn("CancelledError", result.text)
        self.assertEqual(self.store.get_session(self.session_id).status, "error")
        self.assert_settled(harness)
        client.add(final("back"))
        self.assertEqual(harness.run_turn("Again.").outcome, "completed")


class CurrentRequestTests(Case):
    def test_compaction_keeps_the_current_user_message(self):
        harness, client = self.harness(run_code("a", "x = 1"), final("first done"), context_window=4000)
        harness.run_turn("Initial task.")
        client.add(*[run_code(f"c{index}", f"print({FILLER!r})") for index in range(5)], final("done"))

        harness.run_turn("FOLLOW-UP-REQUEST: trim chain B")

        self.assertGreaterEqual(len(self.store.list_compactions(self.session_id)), 1)
        for request in client.responses.calls[2:]:
            self.assertIn("FOLLOW-UP-REQUEST", blob(request["input"]))
        self.assertIn({"role": "user", "content": "FOLLOW-UP-REQUEST: trim chain B"}, harness.active_messages)
        restored = self.store.load_snapshot(self.session_id).active_messages
        self.assertEqual(restored, harness.active_messages)

    def test_sub_agent_compaction_keeps_every_task_message(self):
        task = [
            {"role": "user", "content": "TASK-PART-ONE"},
            {"role": "assistant", "content": "TASK-PART-TWO"},
            {"role": "user", "content": "TASK-PART-THREE"},
        ]
        child_turns = [run_code(f"k{index}", f"print({FILLER!r})") for index in range(5)]
        harness, client = self.harness(
            run_code("r1", f"report = rlm({task!r})"), *child_turns, final("child done"), final("root done"),
            context_window=4000,
        )

        self.assertEqual(harness.run_turn("Delegate.").outcome, "completed")

        (call,) = self.store.list_recursive_calls(self.session_id)
        self.assertIn("compaction", [turn.purpose for turn in self.store.list_recursive_model_turns(call.id)])
        child_requests = [r for r in client.responses.calls if fakes.CHILD_MARK in blob(r["input"])]
        self.assertEqual(len(child_requests), 6)
        for request in child_requests:
            for part in ("TASK-PART-ONE", "TASK-PART-TWO", "TASK-PART-THREE"):
                self.assertIn(part, blob(request["input"]))


class EmitOrderTests(Case):
    def test_stop_inside_the_emit_callback_still_closes_the_step(self):
        raised = []

        def emit(event, **payload):
            if event == "tool_output" and payload.get("name") == "measure" and not raised:
                raised.append(payload["call_id"])
                raise KeyboardInterrupt
            self.events.append({"event": event, **payload})

        client = fakes.FakeClient(run_code("c1", "measure(2)"), final("unused"))
        harness = MH.ModelingHarness(
            client=client, model="gpt-test", store=self.store, session_id=self.session_id, root=self.root,
            workspace=self.workspace, emit=emit, environment_factory=fakes.fake_environment,
            instructions=fakes.SYSTEM_MARK, child_overlay=fakes.CHILD_MARK,
        )
        self.addCleanup(harness.close)

        result = harness.run_turn("Measure.")

        self.assertEqual(result.outcome, "interrupted")
        self.assertEqual(len(raised), 1)
        self.assertEqual([e["call_id"] for e in self.of("tool_output", "measure")], raised)
        self.assert_balanced(harness)
        self.assertEqual(harness.open_events, {})



class ProviderStatusError(Exception):
    """Shaped like a provider SDK error: a status code, a message, and a body."""

    def __init__(self, message, status_code):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.body = {"error": {"message": message}}


class TurnErrorTests(Case):
    SECRET = "zz-key-0123456789abcdef"

    def test_error_is_the_raised_provider_exception_with_secrets_removed(self):
        failure = ProviderStatusError(f"Invalid API key {self.SECRET}", 401)
        harness, client = self.harness(failure, secrets={"OPENAI_API_KEY": self.SECRET})

        result = harness.run_turn("Hi.")

        self.assertEqual(result.outcome, "error")
        self.assertIs(result.error, failure)
        self.assertEqual(result.error.status_code, 401)
        self.assertNotIn(self.SECRET, result.text)
        self.assertNotIn(self.SECRET, str(result.error) + blob(result.error.args) + result.error.message)
        self.assertNotIn(self.SECRET, blob(result.error.body))

    def test_error_is_the_turn_limit_with_its_limit(self):
        harness, client = self.harness(run_code("c1", "a = 1"), run_code("c2", "b = 2"))
        harness.max_turns = 2

        result = harness.run_turn("Loop.")

        self.assertEqual(result.outcome, "error")
        self.assertIsInstance(result.error, MH.TurnLimitReached)
        self.assertEqual(result.error.limit, 2)

    def test_error_is_none_for_completed_and_interrupted_turns(self):
        harness, client = self.harness(final("ok"), KeyboardInterrupt())

        completed = harness.run_turn("One.")
        interrupted = harness.run_turn("Two.")

        self.assertEqual((completed.outcome, completed.error), ("completed", None))
        self.assertEqual((interrupted.outcome, interrupted.error), ("interrupted", None))
        self.assertEqual(MH.TurnResult("error", "text").error, None)


if __name__ == "__main__":
    unittest.main()

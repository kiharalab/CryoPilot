from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reconstruction_agent"))

import httpx
from agents import Agent, ModelSettings, Runner, SQLiteSession, ToolOutputImage, ToolOutputText, function_tool
from agents.items import ToolCallItem, ToolCallOutputItem
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningSummaryTextDoneEvent,
    ResponseTextDeltaEvent,
)
from PIL import Image

import gemini_model
import llm_client
from gemini_model import GeminiModel
from llm_client import ModelRefusal, usage_record

KEY = "made-up-key"


def png_url(size=(4, 4)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def chunk(*parts, finish=None, usage=None, **candidate):
    reply = {"candidates": [{"content": {"role": "model", "parts": list(parts)}, **candidate}], "responseId": "resp_1"}
    if finish:
        reply["candidates"][0]["finishReason"] = finish
    if usage:
        reply["usageMetadata"] = usage
    return reply


def events(*chunks) -> httpx.Response:
    body = "".join(f"data: {json.dumps(item)}\r\n\r\n" for item in chunks)
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def failure(status, message, code="UNAVAILABLE") -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": status, "message": message, "status": code}})


USAGE = {"promptTokenCount": 130, "cachedContentTokenCount": 100, "candidatesTokenCount": 5, "thoughtsTokenCount": 7, "totalTokenCount": 142}
CALL = {"functionCall": {"name": "render", "args": {"path": "a.mrc"}, "id": "call_1"}, "thoughtSignature": "sig-call"}


def tool_turn():
    return events(
        chunk({"text": "The map needs ", "thought": True}),
        chunk({"text": "a render.", "thought": True}),
        chunk({"text": "Rendering the map."}),
        chunk(CALL, finish="STOP", usage=USAGE),
    )


def answer_turn(text="It shows one particle.", signature="sig-text"):
    return events(
        chunk({"text": text[:8]}),
        chunk({"text": text[8:]}),
        chunk({"text": "", "thoughtSignature": signature}, finish="STOP", usage=USAGE),
    )


class FakeGemini:
    """An httpx transport that records each request and returns the queued replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.headers = []
        self.urls = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        self.headers.append(request.headers)
        self.urls.append(str(request.url))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class Sleeps:
    def __init__(self):
        self.delays = []

    async def __call__(self, delay):
        self.delays.append(delay)


def model_for(fake, name="gemini-4-neon"):
    sleeps = Sleeps()
    model = GeminiModel(name, api_key=KEY, transport=fake.transport, sleep=sleeps)
    model.sleeps = sleeps
    return model


@function_tool
def render(path: str) -> list[ToolOutputText | ToolOutputImage]:
    """Render a map.

    Args:
        path: The map.
    """
    return [ToolOutputText(text=f"Rendered {path}."), ToolOutputImage(image_url=png_url(), detail="high")]


async def run_turn(agent, session, request):
    seen = {"reasoning": [], "reasoning_done": [], "answer": [], "tools": [], "outputs": [], "usage": []}
    stream = Runner.run_streamed(agent, request, session=session, max_turns=5)
    async for event in stream.stream_events():
        if event.type == "raw_response_event":
            if isinstance(event.data, ResponseReasoningSummaryTextDeltaEvent):
                seen["reasoning"].append(event.data.delta)
            elif isinstance(event.data, ResponseReasoningSummaryTextDoneEvent):
                seen["reasoning_done"].append(event.data.text)
            elif isinstance(event.data, ResponseTextDeltaEvent):
                seen["answer"].append(event.data.delta)
            elif isinstance(event.data, ResponseCompletedEvent):
                seen["usage"].append(usage_record(event.data.response.usage, event.data.response.model))
        elif event.type == "run_item_stream_event":
            if event.name == "tool_called" and isinstance(event.item, ToolCallItem):
                seen["tools"].append(event.item.tool_name)
            elif event.name == "tool_output" and isinstance(event.item, ToolCallOutputItem):
                seen["outputs"].append(event.item.output)
    return stream.final_output, seen


def agent_for(model, effort="high"):
    return Agent(
        name="test",
        instructions="Help with the map.",
        model=model,
        model_settings=ModelSettings(reasoning={"effort": effort, "summary": "detailed"}),
        tools=[render],
    )


class ConversationTests(unittest.TestCase):
    def test_a_tool_call_with_an_image_and_the_next_turn(self):
        fake = FakeGemini(tool_turn(), answer_turn(), answer_turn("It is 3 A.", signature="sig-later"))
        agent = agent_for(model_for(fake))
        session = SQLiteSession("test")

        answer, seen = asyncio.run(run_turn(agent, session, "Render a.mrc."))

        self.assertEqual(answer, "It shows one particle.")
        self.assertEqual(seen["reasoning"], ["The map needs ", "a render."])
        self.assertEqual(seen["reasoning_done"], ["The map needs a render."])
        self.assertEqual("".join(seen["answer"]), "Rendering the map.It shows one particle.")
        self.assertEqual(seen["tools"], ["render"])
        # Input counts cached tokens apart; thinking is billed as output.
        self.assertEqual(
            seen["usage"][0],
            {
                "model": "gemini-4-neon",
                "input_tokens": 30,
                "cached_tokens": 100,
                "cache_write_tokens": 0,
                "cache_write_long_tokens": 0,
                "output_tokens": 12,
            },
        )

        first, second = fake.requests
        self.assertTrue(fake.urls[0].endswith("/models/gemini-4-neon:streamGenerateContent?alt=sse"))
        self.assertEqual(fake.headers[0]["x-goog-api-key"], KEY)
        self.assertNotIn(KEY, fake.urls[0])
        self.assertEqual(first["systemInstruction"], {"parts": [{"text": "Help with the map."}]})
        self.assertEqual(first["contents"], [{"role": "user", "parts": [{"text": "Render a.mrc."}]}])
        self.assertEqual(first["generationConfig"]["thinkingConfig"], {"includeThoughts": True, "thinkingLevel": "high"})
        self.assertIs(first["store"], False)
        declaration = first["tools"][0]["functionDeclarations"][0]
        self.assertEqual(declaration["name"], "render")
        self.assertEqual(declaration["parametersJsonSchema"]["required"], ["path"])

        # The second request returns the call with its signature and the result with its image.
        self.assertEqual([content["role"] for content in second["contents"]], ["user", "model", "user"])
        self.assertEqual(second["contents"][1]["parts"], [{"text": "Rendering the map."}, CALL])
        result = second["contents"][2]["parts"][0]["functionResponse"]
        self.assertEqual((result["name"], result["id"]), ("render", "call_1"))
        self.assertEqual(result["response"], {"output": "Rendered a.mrc."})
        self.assertEqual(result["parts"][0]["inlineData"]["mimeType"], "image/png")

        answer, seen = asyncio.run(run_turn(agent, session, "What is the resolution?"))

        self.assertEqual(answer, "It is 3 A.")
        third = fake.requests[2]["contents"]
        self.assertEqual([content["role"] for content in third], ["user", "model", "user", "model", "user"])
        self.assertEqual(third[1]["parts"][1], CALL)
        self.assertEqual(third[3]["parts"], [{"text": "It shows one particle.", "thoughtSignature": "sig-text"}])
        self.assertEqual(third[4]["parts"], [{"text": "What is the resolution?"}])

    def test_an_effort_the_model_does_not_take_becomes_its_nearest_level(self):
        for name, effort, level in (
            ("gemini-4-carbon", "xhigh", "high"),
            ("gemini-4-neon", "xhigh", "xhigh"),
            ("gemini-4-hydrogen", "minimal", "low"),
        ):
            fake = FakeGemini(answer_turn())
            asyncio.run(run_turn(agent_for(model_for(fake, name), effort), SQLiteSession("test"), "Hello."))
            self.assertEqual(fake.requests[0]["generationConfig"]["thinkingConfig"]["thinkingLevel"], level, name)

    def test_get_response_returns_the_items_and_usage(self):
        fake = FakeGemini(tool_turn())
        model = model_for(fake)

        response = asyncio.run(
            model.get_response("Help.", "Render a.mrc.", ModelSettings(), [render], None, [], None)
        )

        self.assertEqual([item.type for item in response.output], ["reasoning", "message", "reasoning", "function_call"])
        self.assertEqual(response.output[0].summary[0].text, "The map needs a render.")
        self.assertEqual(response.output[2].encrypted_content, "sig-call")
        self.assertEqual(response.output[3].call_id, "call_1")
        self.assertEqual((response.usage.input_tokens, response.usage.output_tokens), (130, 12))
        self.assertEqual(response.usage.input_tokens_details.cached_tokens, 100)
        self.assertEqual(response.usage.output_tokens_details.reasoning_tokens, 7)


class FailureTests(unittest.TestCase):
    def test_an_overloaded_request_is_sent_again(self):
        fake = FakeGemini(failure(503, "The model is overloaded."), httpx.ConnectError("no route"), answer_turn())
        model = model_for(fake)

        answer, _ = asyncio.run(run_turn(agent_for(model), SQLiteSession("test"), "Hello."))

        self.assertEqual(answer, "It shows one particle.")
        self.assertEqual(len(fake.requests), 3)
        self.assertEqual(len(model.sleeps.delays), 2)

    def test_a_rejected_key_is_not_retried(self):
        fake = FakeGemini(failure(400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"))
        model = model_for(fake)

        with self.assertRaises(llm_client.GeminiError) as raised:
            asyncio.run(model.get_response("Help.", "Hello.", ModelSettings(), [], None, [], None))

        self.assertEqual(raised.exception.status_code, 400)
        self.assertNotIn(KEY, str(raised.exception))
        self.assertEqual(len(fake.requests), 1)

    def test_a_rejected_signature_is_sent_again_without_signatures(self):
        fake = FakeGemini(
            tool_turn(),
            failure(400, "Thought signature is not valid.", "INVALID_ARGUMENT"),
            answer_turn(),
        )

        answer, _ = asyncio.run(run_turn(agent_for(model_for(fake)), SQLiteSession("test"), "Render a.mrc."))

        self.assertEqual(answer, "It shows one particle.")
        resent = fake.requests[2]["contents"][1]["parts"]
        self.assertEqual(resent[1]["thoughtSignature"], llm_client.GEMINI_NO_SIGNATURE)

    def test_a_blocked_prompt_is_a_refusal(self):
        fake = FakeGemini(events({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}))
        model = model_for(fake)

        with self.assertRaises(ModelRefusal):
            asyncio.run(model.get_response("Help.", "Hello.", ModelSettings(), [], None, [], None))

    def test_a_malformed_call_is_sent_again(self):
        fake = FakeGemini(events(chunk(finish="MALFORMED_FUNCTION_CALL")), answer_turn())

        answer, _ = asyncio.run(run_turn(agent_for(model_for(fake)), SQLiteSession("test"), "Hello."))

        self.assertEqual(answer, "It shows one particle.")
        self.assertEqual(len(fake.requests), 2)

    def test_a_long_answer_continues_with_its_token(self):
        fake = FakeGemini(
            events(chunk({"text": "First half, "}, finish="CONTINUATION", usage=USAGE, continuationToken="token-1")),
            events(chunk({"text": "second half."}, finish="STOP", usage={**USAGE, "candidatesTokenCount": 3, "thoughtsTokenCount": 0})),
        )
        model = model_for(fake)

        response = asyncio.run(model.get_response("Help.", "Hello.", ModelSettings(), [], None, [], None))

        self.assertEqual(response.output[0].content[0].text, "First half, second half.")
        self.assertNotIn("continuationToken", fake.requests[0])
        self.assertEqual(fake.requests[1]["continuationToken"], "token-1")
        self.assertEqual(fake.requests[1]["contents"], fake.requests[0]["contents"])
        self.assertEqual((response.usage.input_tokens, response.usage.output_tokens), (130, 15))


class ImageSizeTests(unittest.TestCase):
    def test_a_large_render_is_sent_within_the_modeling_limit(self):
        buffer = io.BytesIO()
        Image.frombytes("RGB", (900, 900), os.urandom(900 * 900 * 3)).save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        self.assertGreater(buffer.tell(), gemini_model.IMAGE_MAX_BYTES)
        model = model_for(FakeGemini())
        items = [{"role": "user", "content": [{"type": "input_image", "image_url": url}]}]

        body = model.request(None, items, ModelSettings(), [], None, [])

        data = body["contents"][0]["parts"][0]["inlineData"]
        self.assertEqual(data["mimeType"], "image/jpeg")
        self.assertLessEqual(len(base64.b64decode(data["data"])), gemini_model.IMAGE_MAX_BYTES)


DRIVER_SCRIPT = """
import asyncio, sys
sys.path[:0] = [{tests!r}, {drivers!r}]
from agents import Agent, SQLiteSession
from test_gemini_model import FakeGemini, answer_turn, model_for, render, tool_turn
import modeling_driver

fake = FakeGemini(tool_turn(), answer_turn())
agent = Agent(name="test", instructions="Help.", model=model_for(fake), tools=[render])
asyncio.run(modeling_driver.run_turn(agent, SQLiteSession("test"), "Render it.", 5))
"""


class DriverEventTests(unittest.TestCase):
    def test_the_driver_reports_text_reasoning_and_usage(self):
        tests = Path(__file__).resolve().parent
        drivers = tests.parents[1] / "app" / "server" / "drivers"
        with tempfile.TemporaryDirectory() as sandbox:
            completed = subprocess.run(
                [sys.executable, "-c", DRIVER_SCRIPT.format(tests=str(tests), drivers=str(drivers))],
                env={**os.environ, "MODELING_AGENT_SANDBOX": sandbox, "GEMINI_API_KEY": "test"},
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        seen = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
        shown = [(event["event"], event.get("text")) for event in seen if event["event"] in ("answer", "tool_call")]
        self.assertEqual(shown, [("answer", "Rendering the map."), ("tool_call", None), ("answer", "It shows one particle.")])
        self.assertIn("The map needs a render.", [event.get("text") for event in seen if event["event"] == "reasoning"])
        usage = [event for event in seen if event["event"] == "usage"]
        self.assertEqual(len(usage), 2)
        self.assertEqual((usage[0]["model"], usage[0]["input_tokens"], usage[0]["cached_tokens"], usage[0]["output_tokens"]), ("gemini-4-neon", 30, 100, 12))


if __name__ == "__main__":
    unittest.main()

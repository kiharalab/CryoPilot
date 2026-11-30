"""Gemini models for the modeling agent.

A ``gemini-…`` model name selects ``GeminiModel``, an Agents SDK model that
sends each request through the Gemini API. ``GeminiGenerateContentClient``
translates the conversation, as it does for the reconstruction agent.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import httpx
from agents import FunctionTool, ModelSettings
from agents.exceptions import UserError
from agents.items import ModelResponse
from agents.models.fake_id import FAKE_RESPONSES_ID
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseReasoningItem,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningSummaryTextDoneEvent,
    ResponseTextDeltaEvent,
    ResponseUsage,
)
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from llm_client import (
    GEMINI_FINISH_RETRIES,
    GEMINI_MAX_CONTINUATIONS,
    GEMINI_MAX_RETRIES,
    GEMINI_RETRY_FINISH,
    GEMINI_SIGNATURE_REJECTED,
    GEMINI_TIMEOUT,
    GeminiError,
    GeminiGenerateContentClient,
    GeminiTurn,
    gemini_error,
    gemini_retry_delay,
    gemini_retryable,
    gemini_signature_error,
    gemini_stream_chunk,
    gemini_stream_request,
    without_signatures,
)

# A session replays every image the tools returned, and renders of maps and
# models average 0.65 MB. A smaller limit than the reconstruction agent's keeps
# more of them inside the API's request size limit.
IMAGE_MAX_BYTES = 400 * 1024


def response_item(item: dict[str, Any]) -> Any:
    """A Responses output item, as the SDK expects it, from the translated dict."""

    if item["type"] == "function_call":
        return ResponseFunctionToolCall.model_validate(item)
    if item["type"] == "reasoning":
        return ResponseReasoningItem.model_validate({**item, "id": f"rs_{uuid4().hex}"})
    return ResponseOutputMessage.model_validate({**item, "id": f"msg_{uuid4().hex}", "status": "completed"})


def response_usage(usage: Any) -> ResponseUsage:
    return ResponseUsage(
        input_tokens=usage.input_tokens,
        # Gemini caches on its own and does not bill a cache write.
        input_tokens_details=InputTokensDetails(cached_tokens=usage.input_tokens_details.cached_tokens, cache_write_tokens=0),
        output_tokens=usage.output_tokens,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=usage.output_tokens_details.reasoning_tokens),
        total_tokens=usage.total_tokens,
    )


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class GeminiModel(Model):
    def __init__(self, name: str, *, api_key: str | None = None, transport: Any = None, sleep: Any = asyncio.sleep) -> None:
        self.name = name
        self.client = GeminiGenerateContentClient(api_key, trace=log, image_max_bytes=IMAGE_MAX_BYTES)
        self.http = httpx.AsyncClient(timeout=GEMINI_TIMEOUT, transport=transport)
        self.sleep = sleep

    def request(
        self,
        system_instructions: str | None,
        input: Any,
        model_settings: ModelSettings,
        tools: list[Any],
        output_schema: Any,
        handoffs: list[Any],
    ) -> dict[str, Any]:
        """The generateContent request body for one model turn."""

        if output_schema is not None or handoffs:
            raise UserError("Gemini models in the modeling agent do not support output schemas or handoffs.")
        for tool in tools:
            if not isinstance(tool, FunctionTool):
                raise UserError(f"Gemini models in the modeling agent cannot use the tool {tool.name}.")
        items = [{"role": "user", "content": input}] if isinstance(input, str) else list(input)
        if system_instructions:
            items.insert(0, {"role": "developer", "content": system_instructions})
        reasoning = model_settings.reasoning
        return self.client.generate_request(
            {
                "model": self.name,
                "input": items,
                "tools": [
                    {"name": tool.name, "description": tool.description, "parameters": tool.params_json_schema}
                    for tool in tools
                ],
                "reasoning": {"effort": reasoning.effort} if reasoning and reasoning.effort else None,
                "max_output_tokens": model_settings.max_tokens,
            }
        )

    async def get_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        *,
        previous_response_id=None,
        conversation_id=None,
        prompt=None,
    ) -> ModelResponse:
        final = None
        async for event in self.stream_response(
            system_instructions, input, model_settings, tools, output_schema, handoffs, tracing,
            previous_response_id=previous_response_id, conversation_id=conversation_id, prompt=prompt,
        ):
            if isinstance(event, ResponseCompletedEvent):
                final = event.response
        usage = final.usage
        return ModelResponse(
            output=final.output,
            usage=Usage(
                requests=1,
                input_tokens=usage.input_tokens,
                input_tokens_details=usage.input_tokens_details,
                output_tokens=usage.output_tokens,
                output_tokens_details=usage.output_tokens_details,
                total_tokens=usage.total_tokens,
            ),
            response_id=final.id,
        )

    async def stream_turn(self, body: dict[str, Any]) -> AsyncIterator[Any]:
        """One streamed response: its text as ("thinking" | "text", text) pairs, then the GeminiTurn.

        Rate limits, server errors, and dropped connections are retried while
        nothing has been shown; after that the error ends the model request.
        """

        attempt = 0
        while True:
            turn = GeminiTurn()
            shown = False
            try:
                async with self.http.stream(**gemini_stream_request(self.name, body, self.client.api_key)) as response:
                    if response.status_code != 200:
                        raise gemini_error(response.status_code, (await response.aread()).decode("utf-8", "replace"))
                    async for line in response.aiter_lines():
                        chunk = gemini_stream_chunk(line)
                        if chunk is None:
                            continue
                        for delta in turn.add(chunk):
                            shown = True
                            yield delta
                if not turn.finished:
                    raise GeminiError("The Gemini API closed the stream before the response finished.", retryable=True)
                yield turn
                return
            except (GeminiError, httpx.TransportError) as exc:
                if shown or attempt >= GEMINI_MAX_RETRIES or not gemini_retryable(exc):
                    raise
                delay = gemini_retry_delay(attempt, exc)
                attempt += 1
                log(f"[gemini] {type(exc).__name__}: {exc} Retrying in {delay:.0f} s (attempt {attempt} of {GEMINI_MAX_RETRIES}).")
                await self.sleep(delay)

    async def stream_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        *,
        previous_response_id=None,
        conversation_id=None,
        prompt=None,
    ) -> AsyncIterator[Any]:
        body = self.request(system_instructions, input, model_settings, tools, output_schema, handoffs)
        sequence = 0

        def number() -> int:
            nonlocal sequence
            sequence += 1
            return sequence

        turn = None
        thinking_text = ""
        summary_index = 0
        finish_retries = 0
        continuations = 0
        can_drop_signatures = True
        payload = body
        while True:
            hop = None
            shown = False
            try:
                async for event in self.stream_turn(payload):
                    if isinstance(event, GeminiTurn):
                        hop = event
                        continue
                    shown = True
                    kind, text = event
                    if kind == "thinking":
                        thinking_text += text
                        yield ResponseReasoningSummaryTextDeltaEvent(
                            delta=text,
                            item_id=FAKE_RESPONSES_ID,
                            output_index=0,
                            summary_index=summary_index,
                            type="response.reasoning_summary_text.delta",
                            sequence_number=number(),
                        )
                        continue
                    if thinking_text:
                        yield ResponseReasoningSummaryTextDoneEvent(
                            item_id=FAKE_RESPONSES_ID,
                            output_index=0,
                            summary_index=summary_index,
                            text=thinking_text,
                            type="response.reasoning_summary_text.done",
                            sequence_number=number(),
                        )
                        thinking_text = ""
                        summary_index += 1
                    yield ResponseTextDeltaEvent(
                        content_index=0,
                        delta=text,
                        item_id=FAKE_RESPONSES_ID,
                        logprobs=[],
                        output_index=0,
                        type="response.output_text.delta",
                        sequence_number=number(),
                    )
            except GeminiError as exc:
                # A signature the API cannot read; see GeminiGenerateContentClient.create.
                if not can_drop_signatures or not gemini_signature_error(exc) or not without_signatures(body["contents"]):
                    raise
                can_drop_signatures = False
                log(GEMINI_SIGNATURE_REJECTED)
                continue
            if turn is None:
                turn = hop
            else:
                turn.join(hop)
            if turn.continues and continuations < GEMINI_MAX_CONTINUATIONS:
                continuations += 1
                payload = {**body, "continuationToken": turn.continuation_token}
                continue
            if turn.finish_reason in GEMINI_RETRY_FINISH and finish_retries < GEMINI_FINISH_RETRIES and not shown and continuations == 0:
                finish_retries += 1
                log(f"[gemini] The response ended with {turn.finish_reason}; sending the request again.")
                turn = None
                continue
            break
        if thinking_text:
            yield ResponseReasoningSummaryTextDoneEvent(
                item_id=FAKE_RESPONSES_ID,
                output_index=0,
                summary_index=summary_index,
                text=thinking_text,
                type="response.reasoning_summary_text.done",
                sequence_number=number(),
            )
        translated = self.client.response(turn, self.name)
        output = [response_item(item) for item in translated.output]
        for index, item in enumerate(output):
            yield ResponseOutputItemDoneEvent(
                item=item,
                output_index=index,
                type="response.output_item.done",
                sequence_number=number(),
            )
        yield ResponseCompletedEvent(
            response=Response(
                id=translated.id,
                created_at=time.time(),
                model=self.name,
                object="response",
                output=output,
                parallel_tool_calls=True,
                tool_choice="auto",
                tools=[],
                status="completed",
                usage=response_usage(translated.usage),
            ),
            type="response.completed",
            sequence_number=number(),
        )

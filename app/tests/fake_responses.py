"""A small stand-in for the OpenAI Responses API, for tests that run the real
modeling driver in a child process.

The server answers ``POST /v1/responses`` from a queue and records every
request body. Point the OpenAI SDK at it with ``OPENAI_BASE_URL=server.url``.
"""

from __future__ import annotations

import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_ids = itertools.count(1)


def _id(prefix: str) -> str:
    return f"{prefix}_{next(_ids)}_{time.time_ns()}"


def reasoning(text: str) -> dict[str, Any]:
    return {"type": "reasoning", "id": _id("rs"), "summary": [{"type": "summary_text", "text": text}]}


def message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": _id("msg"),
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def call(name: str, arguments: dict[str, Any], call_id: str | None = None) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": _id("fc"),
        "call_id": call_id or _id("call"),
        "name": name,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


def run_code(code: str, call_id: str | None = None) -> dict[str, Any]:
    return call("run_code", {"code": code}, call_id)


def response(*items: dict[str, Any], model: str = "gpt-test") -> dict[str, Any]:
    return {
        "id": _id("resp"),
        "object": "response",
        "created_at": int(time.time()),
        "model": model,
        "status": "completed",
        "output": list(items),
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 20},
            "output_tokens": 15,
            "output_tokens_details": {"reasoning_tokens": 5},
            "total_tokens": 135,
        },
    }


class FakeResponsesServer:
    """Answers from ``queue``: response dicts, ``(status, body)`` pairs for errors, or
    callables that take the request body and return one of those."""

    def __init__(self) -> None:
        self.queue: list[Any] = []
        self.requests: list[dict[str, Any]] = []
        self.request_times: list[float] = []
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                with server._lock:
                    server.requests.append(body)
                    server.request_times.append(time.monotonic())
                    answer = server.queue.pop(0) if server.queue else None
                if callable(answer):
                    answer = answer(body)
                if answer is None:
                    self._send(400, {"error": {"message": "No queued response.", "type": "invalid_request_error"}})
                elif isinstance(answer, tuple):
                    self._send(*answer)
                else:
                    self._send(200, answer)

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def add(self, *answers: Any) -> None:
        with self._lock:
            self.queue.extend(answers)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

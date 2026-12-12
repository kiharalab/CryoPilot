"""The modeling driver sends the Claude key to the service exactly as it got it.

The driver takes its keys out of the process environment before agent code runs and
redacts them from everything it writes. Neither step may change what the service
receives: a key that is altered on the way shows up as "invalid x-api-key", which
looks like a bad key and is not.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_modeling_driver import Driver, needs_modeling_python

KEY = "sk-ant-test-" + "kZ9_q-" * 15 + "AAAA"  # 106 characters, the length of a real key


class Recorder:
    """Stands in for the Claude service: records the request headers and refuses the key."""

    def __init__(self) -> None:
        self.headers: list[dict[str, str]] = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                recorder.headers.append({"path": self.path, **{name.lower(): value for name, value in self.headers.items()}})
                body = json.dumps(
                    {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
                ).encode()
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def recorder():
    service = Recorder()
    yield service
    service.close()


@needs_modeling_python
def test_the_claude_key_reaches_the_service_unchanged(recorder, tmp_path):
    sandbox = tmp_path / "sandbox"
    (sandbox / "workspaces" / "aldolase").mkdir(parents=True)
    (tmp_path / "home").mkdir()
    driver = Driver(
        ["--session-db", str(tmp_path / "modeling_harness.sqlite3"), "--workspace", "workspaces/aldolase",
         "--model", "claude-sonnet-5-5", "--effort", "high"],
        env={
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(tmp_path / "home"),
            "PYTHONUNBUFFERED": "1",
            "NO_PROXY": "127.0.0.1",
            "ANTHROPIC_BASE_URL": recorder.url,
            "ANTHROPIC_API_KEY": KEY,
            "MODELING_AGENT_SANDBOX": str(sandbox),
            "MODELING_API_RETRIES": "0",
        },
        cwd=sandbox,
    )
    try:
        driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
        driver.send(op="message", content="Say hello.")
        failure = driver.wait_for(lambda event: event["event"] in ("error", "turn_end"), timeout=120)
        assert recorder.headers, f"No request reached the service. Last event: {failure}"
        # The SDK sends the key as a bearer credential or as x-api-key, by version.
        for headers in recorder.headers:
            assert KEY in (headers.get("x-api-key"), headers.get("authorization", "").removeprefix("Bearer ")), (
                "The key did not arrive. Header names: " + json.dumps(sorted(headers))
            )
        # The driver's own output never carries the key.
        assert KEY not in "".join(driver.stdout) and KEY not in "".join(driver.stderr)
    finally:
        driver.kill()

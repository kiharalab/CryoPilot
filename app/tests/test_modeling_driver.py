"""The modeling driver: its pause gate, and the real driver end to end.

The end-to-end tests start ``app/server/drivers/modeling_driver.py`` with the
modeling agent's Python, as the server does, and point its OpenAI client at a
fake Responses server on 127.0.0.1 that answers from a queue.

Run from the repository root:
    .venv/bin/python -m pytest app/tests/test_modeling_driver.py -q
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from app.server.config import DRIVERS_DIR, MODELING_PYTHON
from app.server.drivers.protocol import RunGate
from app.tests import fake_responses as F

SECRET = "zeta-pass-5e1f9c27"
API_KEY = "sk-test-key-0d4b77"


# ------------------------------------------------------------------ the gate
def test_an_open_gate_lets_requests_go_at_once():
    states = []
    gate = RunGate(lambda state, detail: states.append(state))
    gate.hold()
    assert states == []


def test_a_paused_gate_holds_until_it_is_resumed():
    states = []
    gate = RunGate(lambda state, detail: states.append((state, detail)))
    gate.pause("Spending limit reached: about $5.00 of $5.00.")
    released = threading.Event()

    def request():
        gate.hold()
        released.set()

    threading.Thread(target=request, daemon=True).start()
    assert not released.wait(0.6)
    assert states == [("paused", "Spending limit reached: about $5.00 of $5.00.")]
    gate.resume()
    assert released.wait(5)
    assert [state for state, _ in states] == ["paused", "running"]


def test_stop_during_a_hold_ends_the_wait():
    gate = RunGate(lambda state, detail: None)
    gate.pause("limit")
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
    try:
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            gate.hold()
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)


# ---------------------------------------------------------------- end to end
needs_modeling_python = pytest.mark.skipif(
    MODELING_PYTHON == sys.executable or not Path(MODELING_PYTHON).exists(),
    reason="the modeling agent's environment (modeling_agent/.venv) is not installed",
)


class Driver:
    """A modeling driver process, its events, and its console log."""

    def __init__(self, arguments: list[str], *, env: dict[str, str], cwd: Path) -> None:
        self.process = subprocess.Popen(
            [MODELING_PYTHON, str(DRIVERS_DIR / "modeling_driver.py"), *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=str(cwd),
            start_new_session=True,
        )
        self.events: queue.Queue = queue.Queue()
        self.seen: list[dict] = []
        self.stdout: list[str] = []
        self.stderr: list[str] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        for line in self.process.stdout:
            self.stdout.append(line)
            try:
                self.events.put(json.loads(line))
            except ValueError:
                pass
        self.events.put(None)

    def _read_stderr(self) -> None:
        for line in self.process.stderr:
            self.stderr.append(line)

    def send(self, **command) -> None:
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()

    def wait_for(self, predicate, timeout: float = 90.0) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            try:
                event = self.events.get(timeout=max(0.05, remaining))
            except queue.Empty:
                event = None
                remaining = 0
            if event is None and remaining <= 0 or event is None and self.process.poll() is not None:
                raise AssertionError(f"Timed out or the driver exited.\nEvents: {self.seen[-20:]}\nStderr:\n{''.join(self.stderr)[-4000:]}")
            if event is None:
                continue
            self.seen.append(event)
            if predicate(event):
                return event

    def turn(self, content: str, timeout: float = 90.0) -> list[dict]:
        """Send a message and return its events up to and including turn_end."""

        start = len(self.seen)
        self.send(op="message", content=content)
        self.wait_for(lambda event: event["event"] == "turn_end", timeout)
        return self.seen[start:]

    def shutdown(self) -> int:
        self.send(op="shutdown")
        return self.process.wait(timeout=30)

    def kill(self) -> None:
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=10)


@pytest.fixture
def server():
    fake = F.FakeResponsesServer()
    yield fake
    fake.close()


@pytest.fixture
def sandbox(tmp_path):
    import mrcfile
    import numpy as np

    inputs = tmp_path / "sandbox" / "workspaces" / "aldolase" / "inputs"
    inputs.mkdir(parents=True)
    grid = np.mgrid[:16, :16, :16]
    data = np.exp(-((grid - 8) ** 2).sum(0) / 10).astype(np.float32)
    with mrcfile.new(str(inputs / "tiny.mrc")) as handle:
        handle.set_data(data)
        handle.voxel_size = 2.0
    (tmp_path / "home").mkdir()
    return tmp_path


@pytest.fixture(scope="session")
def matplotlib_cache(tmp_path_factory):
    """One matplotlib cache for every driver, so the font list is built once."""

    return tmp_path_factory.mktemp("matplotlib")


@pytest.fixture
def start(server, sandbox, matplotlib_cache):
    """Start drivers with a small environment of their own; kill any left at the end."""

    started: list[Driver] = []
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(sandbox / "home"),
        "MPLCONFIGDIR": str(matplotlib_cache),
        "PYTHONUNBUFFERED": "1",
        "NO_PROXY": "127.0.0.1",
        "OPENAI_BASE_URL": server.url,
        "OPENAI_API_KEY": API_KEY,
        "CRYOZETA_PASSWORD": SECRET,
        "MODELING_AGENT_SANDBOX": str(sandbox / "sandbox"),
    }
    db = sandbox / "modeling_harness.sqlite3"

    def launch(*arguments: str, drop: tuple[str, ...] = ()) -> Driver:
        arguments = list(arguments)
        session_db = str(db)
        if "--session-db-override" in arguments:
            at = arguments.index("--session-db-override")
            session_db = arguments[at + 1]
            del arguments[at : at + 2]
        if "--resume" not in arguments:
            arguments = ["--workspace", "workspaces/aldolase", "--model", "gpt-test", "--effort", "high", *arguments]
        driver = Driver(
            ["--session-db", session_db, *arguments],
            env={key: value for key, value in env.items() if key not in drop},
            cwd=sandbox / "sandbox",
        )
        started.append(driver)
        return driver

    yield launch
    for driver in started:
        driver.kill()


def named(events, kind, name=None):
    return [event for event in events if event["event"] == kind and (name is None or event.get("name") == name)]


@pytest.fixture
def sleep_command():
    """A sleep command no other test or program runs; whatever is left of it is ended at the end."""

    command = f"sleep {700000 + secrets.randbelow(99999)}"
    yield command
    subprocess.run(["pkill", "-KILL", "-f", f"^{command}$"], capture_output=True)


@pytest.fixture
def detached_command():
    command = f"sleep {800000 + secrets.randbelow(99999)}"
    yield command
    subprocess.run(["pkill", "-KILL", "-f", f"^{command}$"], capture_output=True)


def sleeping(command: str) -> bool:
    found = subprocess.run(["pgrep", "-f", f"^{command}$"], capture_output=True, text=True)
    return bool(found.stdout.strip())


def wait_until(condition, timeout: float, message: str) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, message
        time.sleep(0.1)


@needs_modeling_python
def test_a_session_runs_code_steps_and_resumes_in_a_new_process(start, server, sandbox):
    server.add(
        F.response(
            F.reasoning("The map comes first."),
            F.message("Measuring the map."),
            F.run_code(
                "info = map_info('inputs/tiny.mrc')\n"
                "marker = 'kept-' + str(info['grid'][0])\n"
                "listing = sh('env; echo done')\n"
                "print(marker, listing['returncode'])",
                call_id="call_measure",
            ),
        ),
        F.response(F.message("The map is 16 voxels on a side.")),
        F.response(F.run_code("print(marker)", call_id="call_again")),
        F.response(F.message("Still 16.")),
    )
    driver = start()
    session = driver.wait_for(lambda event: event["event"] == "session")
    harness_id = session["harness_session_id"]
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")

    first = driver.turn("Measure the map in inputs/tiny.mrc.")
    assert named(first, "turn_end") == [{"event": "turn_end", "outcome": "completed"}]
    assert named(first, "reasoning")[0]["text"] == "The map comes first."
    # Text before a tool call stays apart from the final answer.
    shown = [(event["event"], event.get("text")) for event in first if event["event"] in ("answer", "tool_call") and "parent" not in event]
    assert shown == [("answer", "Measuring the map."), ("tool_call", None), ("answer", "The map is 16 voxels on a side.")]
    code_call = named(first, "tool_call", "run_code")[0]
    assert code_call["call_id"] == "call_measure" and "parent" not in code_call
    for function in ("map_info", "sh"):
        call = named(first, "tool_call", function)[0]
        output = named(first, "tool_output", function)[0]
        assert call["parent"] == output["parent"] == "call_measure"
        assert output["call_id"] == call["call_id"] and output["ok"] is True
    assert named(first, "tool_call", "map_info")[0]["arguments"]["map_path"] == "inputs/tiny.mrc"
    assert json.loads(named(first, "tool_output", "map_info")[0]["text"])["grid"] == [16, 16, 16]
    code_output = json.loads(named(first, "tool_output", "run_code")[0]["text"])
    assert code_output["ok"] is True and "kept-16 0" in code_output["stdout"]
    assert len(named(first, "usage")) == 2

    second = driver.turn("And again?")
    assert named(second, "turn_end")[0]["outcome"] == "completed"
    assert "kept-16" in json.loads(named(second, "tool_output", "run_code")[0]["text"])["stdout"]

    assert driver.shutdown() == 0

    server.add(F.response(F.run_code("print('marker' in globals())", call_id="call_resumed")), F.response(F.message("Resumed.")))
    resumed = start("--resume", harness_id)
    assert resumed.wait_for(lambda event: event["event"] == "session")["harness_session_id"] == harness_id
    third = resumed.turn("Carry on.")
    assert named(third, "turn_end")[0]["outcome"] == "completed"
    assert "False" in json.loads(named(third, "tool_output", "run_code")[0]["text"])["stdout"]
    request = json.dumps(server.requests[-2]["input"])
    assert "Measure the map in inputs/tiny.mrc." in request and "Still 16." in request
    assert "Python variables" in request
    assert resumed.shutdown() == 0

    # The CryoZeta password reached no event, no console line, no request, and not the shell.
    everything = "".join(driver.stdout + driver.stderr + resumed.stdout + resumed.stderr) + json.dumps(server.requests)
    assert SECRET not in everything and API_KEY not in everything
    assert "CRYOZETA_PASSWORD" not in json.loads(named(first, "tool_output", "sh")[0]["text"])["stdout"]


@needs_modeling_python
def test_a_paused_driver_sends_no_request_until_it_is_resumed(start, server):
    server.add(F.response(F.message("Done.")))
    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    driver.send(op="pause", detail="Spending limit reached: about $5.00 of $5.00.")
    driver.send(op="message", content="Hello")
    held = driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "paused")
    assert "Spending limit" in held["detail"]
    time.sleep(1.0)
    assert server.requests == []
    driver.send(op="resume")
    driver.wait_for(lambda event: event["event"] == "turn_end")
    assert len(server.requests) == 1
    states = [event["state"] for event in driver.seen if event["event"] == "status"]
    assert states[-4:] == ["running", "paused", "running", "idle"]
    assert driver.shutdown() == 0


@needs_modeling_python
def test_stop_ends_a_running_command_and_the_driver_takes_the_next_message(start, server, sleep_command):
    server.add(
        F.response(F.run_code(f"result = sh({sleep_command!r})", call_id="call_sleep")),
        F.response(F.message("Still here.")),
    )
    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    driver.send(op="message", content="Wait a long time.")
    driver.wait_for(lambda event: event["event"] == "tool_call" and event.get("name") == "sh")
    wait_until(lambda: sleeping(sleep_command), 20, "the sleep command never started")
    os.kill(driver.process.pid, signal.SIGINT)
    end = driver.wait_for(lambda event: event["event"] == "turn_end")
    assert end["outcome"] == "interrupted"
    outputs = {event["name"]: event for event in named(driver.seen, "tool_output")}
    assert outputs["sh"]["ok"] is False and outputs["run_code"]["ok"] is False
    wait_until(lambda: not sleeping(sleep_command), 10, "the sleep command outlived the Stop")

    after = driver.turn("Are you there?")
    assert named(after, "turn_end")[0]["outcome"] == "completed"
    assert named(after, "answer")[-1]["text"] == "Still here."
    # The stopped call has an output, so the conversation stays valid.
    sent = server.requests[-1]["input"]
    assert any(item.get("type") == "function_call_output" and item.get("call_id") == "call_sleep" for item in sent)
    # Each step has one result.
    output_ids = [event["call_id"] for event in named(driver.seen, "tool_output")]
    assert len(output_ids) == len(set(output_ids))
    assert driver.shutdown() == 0


@needs_modeling_python
def test_a_stop_sent_while_the_driver_starts_stops_the_waiting_message(start, server):
    server.add(F.response(F.message("Answered.")))
    driver = start()
    driver.send(op="message", content="Model the map.")
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "initializing")
    os.kill(driver.process.pid, signal.SIGINT)
    end = driver.wait_for(lambda event: event["event"] == "turn_end")
    assert end["outcome"] == "interrupted"
    assert named(driver.seen, "user_turn_accepted")
    assert server.requests == []
    after = driver.turn("Now go ahead.")
    assert named(after, "turn_end")[0]["outcome"] == "completed"
    assert len(server.requests) == 1
    assert driver.shutdown() == 0


@needs_modeling_python
def test_a_stop_just_before_a_message_stops_it(start, server):
    server.add(F.response(F.message("Answered.")))
    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    os.kill(driver.process.pid, signal.SIGINT)
    end = driver.turn("Hello")
    assert named(end, "turn_end")[0]["outcome"] == "interrupted"
    assert server.requests == []
    assert driver.shutdown() == 0


@needs_modeling_python
def test_a_stop_while_idle_is_forgotten(start, server):
    server.add(F.response(F.message("Answered.")))
    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    os.kill(driver.process.pid, signal.SIGINT)
    time.sleep(2.0)  # longer than the driver's STOP_GRACE_SECONDS
    assert driver.process.poll() is None
    end = driver.turn("Hello")
    assert named(end, "turn_end")[0]["outcome"] == "completed"
    assert len(server.requests) == 1
    assert driver.shutdown() == 0


@needs_modeling_python
def test_sigterm_ends_the_running_commands_and_the_driver(start, server, sleep_command, detached_command):
    # The detached program stands in for a local CryoZeta job runner, which the
    # agent's code starts in its own session outside process_group.
    code = (
        "import subprocess\n"
        f"runner = subprocess.Popen({detached_command.split()!r}, start_new_session=True)\n"
        f"result = sh({sleep_command!r})"
    )
    server.add(F.response(F.run_code(code, call_id="call_sleep")))
    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    driver.send(op="message", content="Wait a long time.")
    driver.wait_for(lambda event: event["event"] == "tool_call" and event.get("name") == "sh")
    wait_until(lambda: sleeping(sleep_command), 20, "the sleep command never started")
    assert sleeping(detached_command)
    os.kill(driver.process.pid, signal.SIGTERM)
    assert driver.process.wait(timeout=20) == 143
    wait_until(lambda: not sleeping(sleep_command), 5, "the command started by sh outlived SIGTERM")
    assert sleeping(detached_command), "the detached runner was ended"
    assert named(driver.seen + drain(driver), "turn_end") == [{"event": "turn_end", "outcome": "interrupted"}]


@needs_modeling_python
def test_sigterm_while_idle_ends_the_driver(start, server):
    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    os.kill(driver.process.pid, signal.SIGTERM)
    assert driver.process.wait(timeout=10) == 143


def drain(driver: Driver) -> list[dict]:
    """The events the driver wrote that no test has read yet."""

    events = []
    while True:
        try:
            event = driver.events.get(timeout=5)
        except queue.Empty:
            return events
        if event is None:
            return events
        events.append(event)


@needs_modeling_python
def test_the_turn_limit_is_explained_with_the_setting(start, server):
    server.add(F.response(F.run_code("print(1)")), F.response(F.run_code("print(2)")))
    driver = start("--max-turns", "1")
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    events = driver.turn("Go")
    assert named(events, "turn_end")[0]["outcome"] == "error"
    message = named(events, "error")[0]["message"]
    assert "limit of 1 turn for" in message and "Maximum turns in Settings" in message
    assert "MODELING_MAX_TURNS" not in message
    assert driver.shutdown() == 0


@needs_modeling_python
def test_a_database_that_cannot_be_opened_is_reported(start, sandbox):
    folder = sandbox / "not-a-database"
    folder.mkdir()
    driver = start("--session-db-override", str(folder))
    error = driver.wait_for(lambda event: event["event"] == "error")
    assert "database" in error["message"] and str(folder) in error["message"]
    assert driver.process.wait(timeout=30) == 1


@needs_modeling_python
def test_resuming_an_unknown_session_says_it_was_not_found(start):
    driver = start("--resume", "no-such-session")
    error = driver.wait_for(lambda event: event["event"] == "error")
    assert "was not found" in error["message"]
    assert driver.process.wait(timeout=30) == 1


@needs_modeling_python
def test_resuming_from_a_damaged_database_is_not_called_not_found(start, sandbox):
    damaged = sandbox / "damaged.sqlite3"
    damaged.write_bytes(b"this is not an SQLite file" * 100)
    driver = start("--resume", "abc", "--session-db-override", str(damaged))
    error = driver.wait_for(lambda event: event["event"] == "error")
    assert "was not found" not in error["message"]
    assert "database" in error["message"]
    assert driver.process.wait(timeout=30) == 1


@needs_modeling_python
def test_the_driver_sends_one_result_per_forwarded_step(sandbox, matplotlib_cache):
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('modeling_driver', {str(DRIVERS_DIR / 'modeling_driver.py')!r})\n"
        "driver = importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)\n"
        "driver.forward('tool_call', name='sh', call_id='a', arguments={}, parent='c')\n"
        "driver.forward('tool_output', name='sh', call_id='a', text='first', ok=True, parent='c')\n"
        "driver.forward('tool_output', name='sh', call_id='a', text='Stopped by the user.', ok=False, parent='c')\n"
        "driver.forward('tool_output', name='sh', call_id='never-called', text='orphan', ok=False)\n"
        "driver.forward('tool_call', name='sh', call_id='a', arguments={}, parent='d')\n"
        "driver.forward('tool_output', name='sh', call_id='a', text='second step', ok=True, parent='d')\n"
        "driver.forward('answer', text='done')\n"
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(sandbox / "home"), "MPLCONFIGDIR": str(matplotlib_cache),
           "MODELING_AGENT_SANDBOX": str(sandbox / "sandbox")}
    done = subprocess.run([MODELING_PYTHON, "-c", script], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    events = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    assert [(event["event"], event.get("text")) for event in events] == [
        ("tool_call", None),
        ("tool_output", "first"),
        ("tool_call", None),
        ("tool_output", "second step"),
        ("answer", "done"),
    ]


def run_child(script: str, sandbox, matplotlib_cache, timeout: float = 120) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(sandbox / "home"), "MPLCONFIGDIR": str(matplotlib_cache),
           "MODELING_AGENT_SANDBOX": str(sandbox / "sandbox")}
    return subprocess.run([MODELING_PYTHON, "-c", script], capture_output=True, text=True, env=env, timeout=timeout)


# Sends SIGINT to the process when the named module is imported, that is, in
# the middle of the program's slow imports.
INTERRUPT_ON_IMPORT = (
    "import os, signal, sys\n"
    "class Interrupt:\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    "        if name == 'llm_client':\n"
    "            sys.meta_path.remove(self)\n"
    "            os.kill(os.getpid(), signal.SIGINT)\n"
    "        return None\n"
    "sys.meta_path.insert(0, Interrupt())\n"
)


@needs_modeling_python
def test_a_stop_during_the_drivers_imports_is_held(sandbox, matplotlib_cache):
    script = INTERRUPT_ON_IMPORT + (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('modeling_driver', {str(DRIVERS_DIR / 'modeling_driver.py')!r})\n"
        "driver = importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)\n"
        "print('held' if driver._held_stop['at'] is not None else 'lost', file=sys.stderr)\n"
    )
    done = run_child(script, sandbox, matplotlib_cache)
    assert done.returncode == 0, done.stderr
    assert "Traceback" not in done.stderr
    assert done.stderr.strip().endswith("held")


@needs_modeling_python
def test_ctrl_c_while_the_terminal_command_starts_exits_cleanly(sandbox, matplotlib_cache):
    modeller = Path(DRIVERS_DIR).parents[2] / "modeling_agent" / "modeller.py"
    script = INTERRUPT_ON_IMPORT + (
        "import runpy\n"
        f"sys.argv = [{str(modeller)!r}, 'hello']\n"
        f"runpy.run_path({str(modeller)!r}, run_name='__main__')\n"
    )
    done = run_child(script, sandbox, matplotlib_cache)
    assert done.returncode == 130
    assert "Traceback" not in done.stderr
    assert "Stopped before the agent started" in done.stderr



@needs_modeling_python
def test_a_missing_api_key_ends_the_start_with_a_message(start, server):
    driver = start(drop=("OPENAI_API_KEY",))
    error = driver.wait_for(lambda event: event["event"] == "error")
    assert error["message"].startswith("OPENAI_API_KEY is not set.")
    assert driver.process.wait(timeout=30) == 1
    assert not named(driver.seen, "session")
    assert server.requests == []


@needs_modeling_python
def test_panel_functions_ask_the_app_and_get_its_reply(start, server, sandbox):
    """show_sequence() in agent code becomes an app_request event; the reply on stdin is its result."""

    inputs = sandbox / "sandbox" / "workspaces" / "aldolase" / "inputs"
    (inputs / "query.fasta").write_text(">query\nMKVLLEGGSAAA\n")
    server.add(
        F.response(F.run_code(
            "shown = show_sequence('inputs/query.fasta')\nprint('records', shown['records'][0]['length'])\n"
            "try:\n    show_in_viewer(model_path='inputs/missing.cif')\nexcept Exception as exc:\n    print('refused:', exc)",
            call_id="call_panels")),
        F.response(F.message("Shown.")),
    )
    driver = start()
    driver.wait_for(lambda event: event["event"] == "status" and event["state"] == "idle")
    driver.send(op="message", content="Show the sequence.")
    request = driver.wait_for(lambda event: event["event"] == "app_request")
    assert request["kind"] == "show_sequence" and request["payload"] == {"path": "inputs/query.fasta", "chains": None}
    driver.send(op="app_reply", id=request["id"], ok=True,
                result={"path": "inputs/query.fasta", "records": [{"name": "query", "length": 12, "chains": []}], "browser_open": True})
    end = driver.wait_for(lambda event: event["event"] == "turn_end")
    assert end["outcome"] == "completed"
    output = json.loads(named(driver.seen, "tool_output", "run_code")[0]["text"])
    assert output["ok"] is True
    assert "records 12" in output["stdout"]
    # A file that does not exist is refused in the agent's process; the app is never asked.
    assert "refused:" in output["stdout"] and "missing.cif" in output["stdout"]
    assert len(named(driver.seen, "app_request")) == 1
    assert driver.shutdown() == 0

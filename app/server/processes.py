"""Supervises the agent driver subprocesses.

One driver process per active session. Commands go in through stdin as JSON
lines; events come back on stdout as JSON lines; stderr is the console log.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .config import (
    DRIVERS_DIR,
    HARNESS_SESSION_DB,
    MODELING_PYTHON,
    MODELING_SESSION_DB,
    MODELING_SANDBOX_ROOT,
    RECONSTRUCTION_PYTHON,
)
from .credentials import ENVIRONMENT_NAMES

EventCallback = Callable[[str, dict[str, Any]], None]
LogCallback = Callable[[str, str, str], None]

# Accounts and keys the app hands to agents through state.driver_env(). They
# are dropped from the inherited environment first, so a value cleared in
# Settings stays cleared and each agent gets only its own accounts.
MANAGED_ENV = (
    "CRYOPILOT_OLLAMA",
    *ENVIRONMENT_NAMES.values(),
    "CRYOSPARC_BASE_URL",
    "CRYOSPARC_EMAIL",
    "CRYOZETA_BASE_URL",
    "CRYOZETA_USERNAME",
    "CRYOZETA_MODE",
    "CRYOZETA_LOCAL_PATH",
    "CRYOZETA_LOCAL_GPUS",
    "CRYOZETA_MSA_SERVER",
    "CRYOZETA_REMOTE_HOST",
    "CRYOZETA_REMOTE_PATH",
    "CRYOZETA_REMOTE_GPUS",
    "CRYOZETA_REMOTE_WORKDIR",
    "CRYOZETA_REMOTE_PYTHON",
    "CRYOZETA_REMOTE_SETUP",
    "CRYOPILOT_RELION_SETUP",
    "CRYOPILOT_RELION_DIR",
    "CRYOPILOT_RELION_GPUS",
)


# How long a driver has after SIGTERM to end the commands it started, before SIGKILL.
TERMINATE_GRACE_SECONDS = 10.0
# How long a failed send waits for the dead driver's last events, for its own error text.
EXIT_MESSAGE_WAIT_SECONDS = 0.3

# A driver stays alive between turns. A spending-limit pause holds an unfinished
# turn, but the agent is no longer working.
WORKING_STATES = ("starting", "connecting", "initializing", "running")
TURN_STATES = (*WORKING_STATES, "paused")


class AgentProcess:
    def __init__(
        self,
        session_id: str,
        command: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        on_event: EventCallback,
        on_log: LogCallback,
        terminate_before_kill: bool = False,
    ) -> None:
        self.session_id = session_id
        self.command = command
        self.ollama = (env or {}).get("CRYOPILOT_OLLAMA")
        self.local_speed: dict[str, Any] = {}
        self.state = "starting"
        self.detail = ""
        self.started_at = time.time()
        self.returncode: int | None = None
        # A message sent but not yet taken up: the driver reporting "idle" while
        # it starts or ends a turn does not mean it is waiting for the user.
        self.message_waiting = False
        # Set when the app itself stops the process, so its exit is not a failure.
        self.stop_requested = False
        # A driver that is stuck after Stop gets SIGTERM, so it can end the
        # commands it started, before SIGKILL.
        self.terminate_before_kill = terminate_before_kill
        # The driver's last error message, for a start that fails at once.
        self.last_error = ""
        # The stored user event of a message sent but not yet taken up; it is
        # removed if the driver exits without taking the message up.
        self.waiting_event_id: int | None = None
        # Delivery ids (delivery.py) written to this driver and not yet taken
        # up: the message waiting to start a turn, and steers for the running
        # turn. They go out with the "exited" event, so only this driver's
        # messages are put back in the queue when it ends.
        self.waiting_delivery_id: str | None = None
        self.steering: set[str] = set()
        self._on_event = on_event
        self._on_log = on_log
        self._stdin_lock = threading.Lock()
        self.process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            # Its own session, so a Ctrl-C or hangup in the server's terminal
            # reaches only the server, which then stops the driver in order.
            start_new_session=True,
        )
        self._stdout_thread = threading.Thread(target=self._pump_stdout, name=f"stdout-{session_id}", daemon=True)
        self._stdout_thread.start()
        threading.Thread(target=self._pump_stderr, name=f"stderr-{session_id}", daemon=True).start()

    # ---------------------------------------------------------------- pumping
    def _pump_stdout(self) -> None:
        assert self.process.stdout is not None
        for raw in self.process.stdout:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                self._on_log(self.session_id, "stdout", raw)
                continue
            if not isinstance(event, dict):
                continue
            if event.get("event") == "local_speed":
                # Ephemeral per-request samples never enter the transcript or usage ledger.
                self.local_speed = {"tokens_per_second": event.get("tokens_per_second"),
                                    "generating": bool(event.get("generating"))}
                continue
            if event.get("event") == "user_turn_accepted":
                # The driver can take time to prepare the turn before its next status.
                self.state = "running"
                self.detail = "Agent is working"
                self.message_waiting = False
                self.waiting_event_id = None
                self.waiting_delivery_id = None
                self.last_error = ""
            if event.get("event") == "steer_accepted":
                self.steering.discard(str(event.get("delivery_id") or ""))
            if event.get("event") == "turn_end":
                # A steer the turn did not take up goes back to the queue (delivery.py).
                self.steering.clear()
            if event.get("event") == "error":
                self.last_error = str(event.get("message") or "")
            if event.get("event") == "status":
                if event.get("state") == "idle" and self.message_waiting:
                    continue
                self.state = str(event.get("state") or "")
                self.detail = str(event.get("detail") or "")
            self._on_event(self.session_id, event)
        self.returncode = self.process.wait()
        # The process is gone; release its pipes now rather than when the entry is replaced.
        with self._stdin_lock:
            for pipe in (self.process.stdin, self.process.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
        if self.message_waiting and self.waiting_event_id is not None and not self.waiting_delivery_id and not self.stop_requested:
            # Legacy sends have no delivery row. For tracked messages, the
            # exit handler below moves the transcript entry back to the queue.
            self._on_event(self.session_id, {"event": "undelivered", "event_id": self.waiting_event_id})
            self.waiting_event_id = None
        if self.state not in {"stopped", "error"}:
            # The process went away by itself (out of memory, killed, a crash).
            failed = self.returncode != 0 and not self.stop_requested
            self.state = "error" if failed else "stopped"
            self.detail = (
                f"The agent process stopped unexpectedly (exit code {self.returncode})."
                if failed
                else f"Driver exited with code {self.returncode}"
            )
            self._on_event(
                self.session_id,
                {"event": "status", "state": self.state, "detail": self.detail, "returncode": self.returncode},
            )
        # Last: the queued messages this driver never took up go back to the queue.
        unaccepted = sorted(self.steering) + ([self.waiting_delivery_id] if self.waiting_delivery_id else [])
        if unaccepted:
            self._on_event(self.session_id, {"event": "exited", "returncode": self.returncode, "deliveries": unaccepted})

    def _pump_stderr(self) -> None:
        assert self.process.stderr is not None
        for raw in self.process.stderr:
            line = raw.rstrip("\n")
            if line.strip():
                self._on_log(self.session_id, "stderr", line)
        try:
            self.process.stderr.close()
        except OSError:
            pass

    # --------------------------------------------------------------- commands
    def exit_message(self) -> str:
        """Why the process is not running: the driver's own error when it gave one."""

        self.process.poll()
        if threading.current_thread() is not self._stdout_thread:
            self._stdout_thread.join(timeout=EXIT_MESSAGE_WAIT_SECONDS)  # its last events, the error among them
        return self.last_error or "The agent process is not running"

    def send(self, command: dict[str, Any]) -> None:
        if self.process.poll() is not None or self.process.stdin is None:
            raise RuntimeError(self.exit_message())
        with self._stdin_lock:
            self.process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
            self.process.stdin.flush()

    def interrupt(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)

    def shutdown(self, timeout: float = 10.0) -> None:
        self.stop_requested = True
        if self.process.poll() is not None:
            return
        try:
            self.send({"op": "shutdown"})
        except Exception:
            pass
        try:
            self.process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass
        self.interrupt()
        try:
            self.process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass
        if self.terminate_before_kill and self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=TERMINATE_GRACE_SECONDS)
                return
            except subprocess.TimeoutExpired:
                pass
        self.process.kill()
        self.process.wait(timeout=5)

    @property
    def alive(self) -> bool:
        return self.process.poll() is None


def _driver_state(process: AgentProcess) -> str:
    if not process.alive:
        return "stopped"
    if process.message_waiting and process.state not in TURN_STATES:
        return "running"
    return process.state


class ProcessManager:
    def __init__(self, *, on_event: EventCallback, on_log: LogCallback) -> None:
        self._processes: dict[str, AgentProcess] = {}
        self._lock = threading.Lock()
        # Held across "is a driver running?", the start, and the registration of
        # a modeling driver, so two requests cannot start two drivers for one session.
        self.modeling_start_lock = threading.RLock()
        self._on_event = on_event
        self._on_log = on_log

    def get(self, session_id: str) -> AgentProcess | None:
        with self._lock:
            return self._processes.get(session_id)

    def is_alive(self, session_id: str) -> bool:
        process = self.get(session_id)
        return bool(process and process.alive)

    def in_turn(self, session_id: str) -> bool:
        process = self.get(session_id)
        return process is not None and _driver_state(process) in TURN_STATES

    def local_busy(self) -> bool:
        with self._lock:
            return any(getattr(p, "ollama", None) and _driver_state(p) in TURN_STATES for p in self._processes.values())

    def turn_counts(self) -> tuple[int, int]:
        """Count working and paused agents from the same observation of each driver."""
        working = paused = 0
        with self._lock:
            for process in self._processes.values():
                state = _driver_state(process)
                if state in WORKING_STATES:
                    working += 1
                elif state == "paused":
                    paused += 1
        return working, paused

    def _register(self, process: AgentProcess) -> AgentProcess:
        with self._lock:
            self._processes[process.session_id] = process
        return process

    def _base_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        # The web app's access token is not for the agents.
        env.pop("CRYOPILOT_TOKEN", None)
        for name in MANAGED_ENV:
            env.pop(name, None)
        env["PYTHONUNBUFFERED"] = "1"
        for key, value in (extra or {}).items():
            if value:
                env[key] = value
        return env

    def start_reconstruction(
        self,
        session_id: str,
        *,
        cwd: Path,
        manifest_path: Path | None = None,
        config_path: Path | None = None,
        resume_harness_id: str | None = None,
        env: dict[str, str] | None = None,
        session_db: Path = HARNESS_SESSION_DB,
    ) -> AgentProcess:
        if self.is_alive(session_id):
            raise RuntimeError("This session already has a running agent process")
        command = [RECONSTRUCTION_PYTHON, str(DRIVERS_DIR / "reconstruction_driver.py"), "--session-db", str(session_db)]
        if resume_harness_id:
            command += ["--resume", resume_harness_id]
        else:
            if manifest_path is None:
                raise ValueError("A manifest is required for a new reconstruction session")
            command += ["--new", str(manifest_path)]
            if config_path is not None:
                command += ["--config", str(config_path)]
        cwd.mkdir(parents=True, exist_ok=True)
        process = AgentProcess(
            session_id,
            command,
            cwd=cwd,
            env=self._base_env(env),
            on_event=self._on_event,
            on_log=self._on_log,
        )
        return self._register(process)

    def start_modeling(
        self,
        session_id: str,
        *,
        workspace_relative: str,
        model: str,
        effort: str,
        max_turns: int = 500,
        resume_harness_id: str | None = None,
        env: dict[str, str] | None = None,
        session_db: Path = MODELING_SESSION_DB,
    ) -> AgentProcess:
        """Start the modeling driver: a new harness session, or the one named by ``resume_harness_id``."""

        with self.modeling_start_lock:
            if self.is_alive(session_id):
                raise RuntimeError("This session already has a running agent process")
            command = [MODELING_PYTHON, str(DRIVERS_DIR / "modeling_driver.py"), "--session-db", str(session_db)]
            if resume_harness_id:
                command += ["--resume", resume_harness_id]
            else:
                command += ["--workspace", workspace_relative, "--model", model, "--effort", effort]
            command += ["--max-turns", str(max_turns)]
            process = AgentProcess(
                session_id,
                command,
                cwd=MODELING_SANDBOX_ROOT,
                env=self._base_env({"MODELING_AGENT_SANDBOX": str(MODELING_SANDBOX_ROOT), **(env or {})}),
                on_event=self._on_event,
                on_log=self._on_log,
                terminate_before_kill=True,
            )
            return self._register(process)

    def send_message(
        self, session_id: str, content: str, *, event_id: int | None = None, delivery_id: str | None = None
    ) -> None:
        """Send a message that starts a turn. ``event_id`` is its stored user
        event, removed if the driver exits before it takes the message up.
        ``delivery_id`` is its row in the delivery queue; the driver echoes it."""

        process = self.get(session_id)
        if process is None:
            raise RuntimeError("The agent is not running for this session")
        if not process.alive:
            raise RuntimeError(process.exit_message())
        process.message_waiting = True
        process.waiting_event_id = event_id
        process.waiting_delivery_id = delivery_id
        command = {"op": "message", "content": content}
        if delivery_id:
            command["delivery_id"] = delivery_id
        try:
            process.send(command)
        except Exception:
            process.message_waiting = False
            process.waiting_event_id = None
            process.waiting_delivery_id = None
            raise

    def send_steer(self, session_id: str, content: str, *, delivery_id: str) -> None:
        """Give the running turn a message to read at its next step. It does not
        start a turn, so the turn's own state is left alone. A driver that does
        not take it up before the turn ends leaves it for the queue."""

        process = self.get(session_id)
        if process is None or not process.alive:
            raise RuntimeError("The agent is not running for this session")
        process.steering.add(delivery_id)
        try:
            process.send({"op": "steer", "content": content, "delivery_id": delivery_id})
        except Exception:
            process.steering.discard(delivery_id)
            raise

    def pause(self, session_id: str, detail: str = "") -> None:
        """Hold the agent's next model request. Does nothing without a running agent."""

        self._send_control(session_id, {"op": "pause", "detail": detail})

    def resume(self, session_id: str) -> None:
        self._send_control(session_id, {"op": "resume"})

    def _send_control(self, session_id: str, command: dict[str, Any]) -> None:
        process = self.get(session_id)
        if process is None or not process.alive:
            return
        try:
            process.send(command)
        except (OSError, RuntimeError, ValueError):
            pass  # it has just exited; its next start checks the limit again

    def interrupt(self, session_id: str) -> None:
        process = self.get(session_id)
        if process is not None:
            process.interrupt()

    def stop(self, session_id: str) -> None:
        process = self.get(session_id)
        if process is not None:
            process.shutdown()
            with self._lock:
                # A driver started for the session while this one stopped stays.
                if self._processes.get(session_id) is process:
                    self._processes.pop(session_id, None)

    def stop_all(self) -> None:
        with self._lock:
            processes = list(self._processes.values())
            self._processes.clear()

        # In parallel, so stopping the server takes as long as the slowest
        # driver, not the sum of them.
        def stop(process: AgentProcess) -> None:
            try:
                process.shutdown(timeout=5)
            except Exception:
                pass

        threads = [threading.Thread(target=stop, args=(process,), daemon=True) for process in processes]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    def status(self, session_id: str) -> dict[str, Any]:
        process = self.get(session_id)
        if process is None:
            return {"running": False, "state": "stopped", "detail": ""}
        state = _driver_state(process)
        return {
            # Session clients use this flag to tell whether a driver is attached.
            "running": process.alive,
            "state": state,
            "detail": "Message sent" if process.message_waiting and state == "running" else process.detail,
            "pid": process.process.pid,
            "started_at": process.started_at,
        }

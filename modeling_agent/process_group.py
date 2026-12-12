"""Child processes that Stop can end, and an environment without credentials.

Every program the modeling functions start runs in its own process group. When the
user stops the session, Python raises KeyboardInterrupt in the waiting call; `run`
then ends the whole group (the program and anything it started), waits for it, and
raises the interrupt again.
"""
from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Mapping

# Environment variables whose names contain one of these hold credentials.
SENSITIVE_ENVIRONMENT_MARKERS = (
    "API_KEY",
    "AUTHORIZATION",
    "COOKIE",
    "CREDENTIAL",
    "PASSWORD",
    "SECRET",
    "TOKEN",
)
# These count only as a whole underscore-separated word: SSH_AUTH_SOCK, not GIT_AUTHOR_NAME.
SENSITIVE_ENVIRONMENT_WORDS = ("AUTH",)
TERMINATE_GRACE_SECONDS = 3.0
# Process groups that `run` has started and not yet reaped. Changed only with
# set.add and set.discard (atomic in CPython), so a signal handler may read it.
_running_groups: set[int] = set()


def is_sensitive(name: str) -> bool:
    upper = str(name).upper()
    if any(marker in upper for marker in SENSITIVE_ENVIRONMENT_MARKERS):
        return True
    return bool(set(upper.split("_")) & set(SENSITIVE_ENVIRONMENT_WORDS))


def clean_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment without credential-like variables, BASH_ENV, or ENV."""
    source = os.environ if environ is None else environ
    environment = {name: value for name, value in source.items() if not is_sensitive(name)}
    environment.pop("BASH_ENV", None)
    environment.pop("ENV", None)
    return environment


def stop_group(process: subprocess.Popen, *, close: bool = True) -> None:
    """End the process group of `process`: SIGTERM, a short wait, then SIGKILL."""

    def signal_group(number: int) -> None:
        try:
            os.killpg(process.pid, number)
        except (ProcessLookupError, PermissionError):
            pass

    signal_group(signal.SIGTERM)
    try:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    except KeyboardInterrupt:
        pass
    # Children that ignored SIGTERM or outlived the leader go too.
    signal_group(signal.SIGKILL)
    try:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        pass
    if not close:
        return
    for stream in (process.stdin, process.stdout, process.stderr):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass


def run(command, *, cwd=None, env=None, input=None, stdin=None, timeout=None, text=False,
        capture_output=True, stdout=None, stderr=None, check=False) -> subprocess.CompletedProcess:
    """Like subprocess.run, in a new process group that a timeout or Stop ends as a whole.

    stdin is DEVNULL unless `input` or `stdin` is given. With `text`, undecodable bytes
    are replaced. A timeout ends the group and raises subprocess.TimeoutExpired.
    """
    if input is not None:
        stdin = subprocess.PIPE
    elif stdin is None:
        stdin = subprocess.DEVNULL
    if capture_output:
        stdout = subprocess.PIPE if stdout is None else stdout
        stderr = subprocess.PIPE if stderr is None else stderr
    process = subprocess.Popen(
        command, cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr, text=text,
        errors="replace" if text else None, start_new_session=True,
    )
    _running_groups.add(process.pid)
    try:
        return _wait(process, command, input, timeout, check)
    finally:
        # Reaped, or ended with SIGKILL by stop_group on the way out.
        _running_groups.discard(process.pid)


def _wait(process, command, input, timeout, check) -> subprocess.CompletedProcess:
    try:
        output, errors = process.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_group(process, close=False)
        try:
            output, errors = process.communicate(timeout=TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:  # a grandchild in another group holds the pipes
            stop_group(process)
            output = errors = None
        except BaseException:
            stop_group(process)
            raise
        raise subprocess.TimeoutExpired(command, timeout, output=output, stderr=errors) from None
    except BaseException:
        stop_group(process)
        raise
    completed = subprocess.CompletedProcess(command, process.returncode, output, errors)
    if check:
        completed.check_returncode()
    return completed


def end_running_groups(grace: float = 1.0) -> None:
    """End every process group `run` has started and not yet reaped: SIGTERM, a
    short wait, then SIGKILL. Takes no lock, so a signal handler may call it
    while `run` is waiting; `run` reaps the processes afterwards."""

    import time

    groups = list(_running_groups)
    for number in (signal.SIGTERM, signal.SIGKILL):
        for group in groups:
            try:
                os.killpg(group, number)
            except (ProcessLookupError, PermissionError):
                pass
        if number == signal.SIGTERM and groups:
            time.sleep(grace)

"""Run RELION programs for the reconstruction agent.

CryoPilot runs on the CryoSPARC computer, so RELION reads the same project
files that CryoSPARC wrote. This module finds a RELION installation, starts a
RELION job as a detached process, and reads the state of that job from the
files in its folder. It needs only the standard library, so the app server can
import it to check an installation.

The session gets RELION when ``CRYOPILOT_RELION=1``. Three more variables
describe the installation:

- ``CRYOPILOT_RELION_SETUP``: a shell command that runs before each RELION
  program, for example ``module load relion/5.1.1``. Empty when the RELION
  programs are already on ``PATH``.
- ``CRYOPILOT_RELION_DIR``: the folder that holds the RELION work of every
  project. Empty puts it in a ``relion`` folder inside each CryoSPARC project.
- ``CRYOPILOT_RELION_GPUS``: the GPU numbers RELION may use, for example
  ``0,1``. Empty allows every GPU.

Every job has a folder ``<Type>/job###`` in the RELION folder, as in a RELION
project. ``run.sh`` is the exact script that ran, ``run.out`` and ``run.err``
hold its output, ``job.json`` is CryoPilot's record, and ``exit_code`` appears
when the script ends. A job keeps running when the agent stops; the next
session reads its state from the same files.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ENV_FLAG = "CRYOPILOT_RELION"
ENV_SETUP = "CRYOPILOT_RELION_SETUP"
ENV_DIR = "CRYOPILOT_RELION_DIR"
ENV_GPUS = "CRYOPILOT_RELION_GPUS"
ENV_MPIRUN = "CRYOPILOT_RELION_MPIRUN"

DEFAULT_MPIRUN = "mpirun"
MARKER = "@@cryopilot"
JOB_RECORD = "job.json"
JOB_SCRIPT = "run.sh"
JOB_STDOUT = "run.out"
JOB_STDERR = "run.err"
JOB_EXIT_CODE = "exit_code"
# The iteration number in the name of a file that RELION writes during a refinement.
DEBRIS_ITERATION = r"s/.*_it\([0-9][0-9][0-9]\)_.*/\1/p"
DEBRIS_SWEEP_SECONDS = 60
JOB_KILLED = "killed"
JOB_DIR = re.compile(r"^job(\d{3,})$")
JOB_ID = re.compile(r"^[A-Za-z][A-Za-z0-9]*/job\d{3,}$")
JOB_TYPE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
PROGRAM = re.compile(r"^relion_[A-Za-z0-9_.]+$")
VERSION = re.compile(r"RELION version:\s*(\S+)")
TERMINAL_STATUSES = ("completed", "failed", "killed")

# The programs the wrappers call. The first group must exist; the second group
# is needed only by some job types and is reported, not required.
REQUIRED_PROGRAMS = (
    "relion_refine",
    "relion_reconstruct",
    "relion_preprocess",
    "relion_stack_create",
    "relion_image_handler",
    "relion_mask_create",
    "relion_postprocess",
)
OPTIONAL_PROGRAMS = (
    "relion_refine_mpi",
    "relion_python_blush",
    "relion_ctf_refine",
    "relion_motion_refine",
    "relion_run_motioncorr",
    "relion_flex_analyse",
    "relion_particle_subtract",
    "relion_particle_symmetry_expand",
    "relion_postprocess_mpi",
    "relion_star_handler",
)


class RelionError(RuntimeError):
    """A RELION installation or job problem, with a message for the user."""


def enabled(environ: Mapping[str, str]) -> bool:
    return str(environ.get(ENV_FLAG, "")).strip().lower() in {"1", "true", "yes", "on"}


def parse_gpu_list(value: Any) -> list[int]:
    """GPU numbers from ``"0,1"`` or a list. Empty means every GPU."""

    if value is None:
        return []
    items = value.replace(";", ",").split(",") if isinstance(value, str) else list(value)
    gpus: list[int] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        if not text.isdigit():
            raise ValueError(f"GPU numbers must be whole numbers such as 0,1; got {text!r}.")
        if int(text) not in gpus:
            gpus.append(int(text))
    return gpus


def settings_from_env(environ: Mapping[str, str]) -> dict[str, Any]:
    return {
        "setup": str(environ.get(ENV_SETUP, "") or "").strip(),
        "workdir": str(environ.get(ENV_DIR, "") or "").strip(),
        "gpus": parse_gpu_list(environ.get(ENV_GPUS, "")),
        "mpirun": str(environ.get(ENV_MPIRUN, "") or "").strip() or DEFAULT_MPIRUN,
    }


def _run_script(script: str, *, timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    # A login shell, so `module load ...` works as it does in the user's terminal.
    return subprocess.run(
        ["bash", "-l", "-c", script],
        cwd=str(cwd) if cwd else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=timeout,
    )


def _marked(output: str) -> list[list[str]]:
    rows = []
    for line in output.splitlines():
        if line.startswith(MARKER + " "):
            rows.append(line[len(MARKER) + 1 :].split("\t"))
    return rows


def _gpu_query() -> str:
    return (
        "nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null"
        f" | while IFS= read -r line; do printf '{MARKER} gpu\\t%s\\n' \"$line\"; done"
    )


def _parse_gpu_rows(rows: Sequence[Sequence[str]]) -> list[dict[str, Any]]:
    gpus = []
    for row in rows:
        if len(row) < 2 or row[0] != "gpu":
            continue
        parts = [part.strip() for part in row[1].split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        try:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mb": int(float(parts[2])),
                    "memory_free_mb": int(float(parts[3])),
                }
            )
        except ValueError:
            continue
    return gpus


def list_gpus(timeout: float = 30) -> list[dict[str, Any]]:
    """The NVIDIA GPUs of this computer with their free memory. Empty without ``nvidia-smi``."""

    try:
        result = _run_script(_gpu_query(), timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return _parse_gpu_rows(_marked(result.stdout))


def check_installation(setup: str = "", timeout: float = 120) -> dict[str, Any]:
    """Find RELION the way a job does: in a login shell, after the setup command.

    Returns ``ok``, ``version``, ``programs`` (name to path, or None when
    missing), ``missing`` (required programs that were not found), ``blush``,
    ``mpi``, ``gpus``, and ``error`` (a message for the user when not ok).
    """

    setup = str(setup or "").strip()
    names = " ".join(REQUIRED_PROGRAMS + OPTIONAL_PROGRAMS)
    script = "\n".join(
        [
            setup or ":",
            f"printf '{MARKER} setup\\t%s\\n' \"$?\"",
            f"printf '{MARKER} version\\t%s\\n' \"$(relion_refine --version 2>&1 | tr '\\n' ' ')\"",
            f"for name in {names}; do printf '{MARKER} program\\t%s\\t%s\\n' \"$name\" \"$(command -v \"$name\")\"; done",
            f"printf '{MARKER} mpirun\\t%s\\n' \"$(command -v mpirun)\"",
            _gpu_query(),
        ]
    )
    result: dict[str, Any] = {
        "ok": False,
        "version": None,
        "programs": {},
        "missing": [],
        "blush": False,
        "mpi": False,
        "gpus": [],
        "error": "",
    }
    try:
        completed = _run_script(script, timeout=timeout)
    except subprocess.TimeoutExpired:
        result["error"] = f"The RELION check did not finish in {int(timeout)} seconds."
        return result
    except OSError as exc:
        result["error"] = f"Could not start a shell for the RELION check: {exc}"
        return result

    rows = _marked(completed.stdout)
    setup_code = next((row[1] for row in rows if row[0] == "setup" and len(row) > 1), None)
    version_text = next((row[1] for row in rows if row[0] == "version" and len(row) > 1), "")
    match = VERSION.search(version_text)
    result["version"] = match.group(1) if match else None
    for row in rows:
        if row[0] == "program" and len(row) >= 2:
            result["programs"][row[1]] = (row[2].strip() if len(row) > 2 else "") or None
    result["missing"] = [name for name in REQUIRED_PROGRAMS if not result["programs"].get(name)]
    result["blush"] = bool(result["programs"].get("relion_python_blush"))
    mpirun = next((row[1].strip() for row in rows if row[0] == "mpirun" and len(row) > 1), "")
    result["mpi"] = bool(mpirun and result["programs"].get("relion_refine_mpi"))
    result["gpus"] = _parse_gpu_rows(rows)

    if setup and setup_code not in (None, "0"):
        detail = (completed.stderr or "").strip().splitlines()
        result["error"] = "The setup command failed" + (f": {detail[-1]}" if detail else ".")
    elif result["missing"]:
        where = "after the setup command" if setup else "on PATH"
        result["error"] = f"RELION was not found {where}: {', '.join(result['missing'])} missing."
    elif not result["version"]:
        result["error"] = "relion_refine did not report its version."
    else:
        result["ok"] = True
    return result


def choose_gpus(
    count: int,
    *,
    allowed: Sequence[int] = (),
    busy: Sequence[int] = (),
    min_free_mb: int = 8000,
    gpus: Sequence[Mapping[str, Any]] | None = None,
) -> list[int]:
    """Pick ``count`` GPUs with the most free memory.

    ``allowed`` limits the choice (empty allows all), ``busy`` are GPUs that a
    RELION job of this project already uses. Raises RelionError when fewer than
    ``count`` GPUs have ``min_free_mb`` free, so the caller can wait.
    """

    if count < 1:
        return []
    found = list(gpus) if gpus is not None else list_gpus()
    if not found:
        raise RelionError("No NVIDIA GPU was found on this computer (nvidia-smi reported none).")
    usable = [
        gpu
        for gpu in found
        if (not allowed or gpu["index"] in allowed)
        and gpu["index"] not in busy
        and gpu["memory_free_mb"] >= min_free_mb
    ]
    if len(usable) < count:
        state = ", ".join(f"GPU {gpu['index']}: {gpu['memory_free_mb']} MB free" for gpu in found)
        raise RelionError(
            f"{count} GPU(s) with at least {min_free_mb} MB free are needed, and {len(usable)} are available now "
            f"({state}; allowed: {list(allowed) or 'all'}; used by RELION jobs of this project: {list(busy) or 'none'}). "
            "Wait for the running jobs, or pass a lower min_free_mb."
        )
    usable.sort(key=lambda gpu: gpu["memory_free_mb"], reverse=True)
    return sorted(gpu["index"] for gpu in usable[:count])


def available_memory_gb() -> float | None:
    """Memory that new programs can take on this computer, in GB. None when it cannot be read."""

    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except (OSError, ValueError, IndexError):
        pass
    return None


# ----------------------------------------------------------------- job folders
def _process_start(pid: int) -> str | None:
    """A value that tells this process from a later one with the same PID (Linux)."""

    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The command name is in brackets and may hold spaces; field 22 is the start time.
    fields = stat.rsplit(")", 1)[-1].split()
    return fields[19] if len(fields) > 19 else None


def _process_alive(pid: int | None, started: str | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    current = _process_start(pid)
    if started and current and current != started:
        return False
    try:
        # A finished child that nobody waited for still answers kill(0).
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except (ChildProcessError, OSError):
        pass
    return True


def job_dir(root: Path, job_id: str) -> Path:
    if not JOB_ID.fullmatch(str(job_id)):
        raise RelionError(f"Not a RELION job id: {job_id!r}. A job id looks like 'Refine3D/job004'.")
    path = Path(root) / job_id
    if not (path / JOB_RECORD).is_file():
        raise RelionError(f"RELION job {job_id} does not exist in {root}.")
    return path


def new_job_dir(root: Path, job_type: str) -> tuple[str, Path]:
    """Make the next ``<Type>/job###`` folder. Job numbers are unique in the whole folder."""

    if not JOB_TYPE.fullmatch(job_type):
        raise RelionError(f"Not a RELION job type name: {job_type!r}.")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(1000):
        highest = 0
        for type_dir in root.iterdir():
            if not type_dir.is_dir() or not JOB_TYPE.fullmatch(type_dir.name):
                continue
            for entry in type_dir.iterdir():
                match = JOB_DIR.fullmatch(entry.name)
                if match:
                    highest = max(highest, int(match.group(1)))
        job_id = f"{job_type}/job{highest + 1:03d}"
        path = root / job_id
        try:
            path.parent.mkdir(exist_ok=True)
            path.mkdir()
        except FileExistsError:
            continue
        return job_id, path
    raise RelionError(f"Could not make a new job folder in {root}.")


def read_record(path: Path) -> dict[str, Any]:
    try:
        record = json.loads((path / JOB_RECORD).read_text())
    except (OSError, ValueError) as exc:
        raise RelionError(f"Could not read the job record in {path}: {exc}") from exc
    if not isinstance(record, dict):
        raise RelionError(f"The job record in {path} is not valid.")
    return record


def write_record(path: Path, record: Mapping[str, Any]) -> None:
    temporary = path / (JOB_RECORD + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path / JOB_RECORD)


def render_script(
    root: Path, path: Path, commands: Sequence[Sequence[str]], setup: str = "", debris: Sequence[str] = ()
) -> str:
    """The script of one job: the setup command, then each command in order.

    It stops at the first command that fails and always writes ``exit_code``.

    ``debris`` holds name patterns of large files that a program writes in
    the job folder in each iteration and does not read again. The script
    removes those of earlier iterations while the job runs, and all of them
    when the job ends.
    """

    quoted = shlex.quote
    lines = [
        "#!/bin/bash",
        "# Written by CryoPilot. This is the exact script that ran for this RELION job.",
        f"cd {quoted(str(root))} || exit 97",
        f"job={quoted(str(path))}",
        "{",
    ]
    if setup:
        lines += [setup, "code=$?", 'if [ "$code" -ne 0 ]; then echo "The setup command failed." >&2; fi']
    else:
        lines.append("code=0")
    if debris:
        names = " -o ".join(f"-name {quoted(pattern)}" for pattern in debris)
        lines += [
            f'debris_files() {{ find "$job" -maxdepth 1 -type f \\( {names} \\); }}',
            "remove_debris() {",
            '  local newest="" file name iteration',
            '  if [ "$1" = old ]; then',
            f"    newest=$(debris_files | sed 's|.*/||' | sed -n {quoted(DEBRIS_ITERATION)} | sort | tail -n 1)",
            '    [ -n "$newest" ] || return 0',
            "  fi",
            '  debris_files | while IFS= read -r file; do',
            '    name=${file##*/}',
            f"    iteration=$(printf '%s\\n' \"$name\" | sed -n {quoted(DEBRIS_ITERATION)})",
            '    if [ "$1" = all ] || { [ -n "$iteration" ] && [ "$iteration" != "$newest" ]; }; then rm -f "$file"; fi',
            "  done",
            "}",
            "(",
            "  trap 'kill \"$nap\" 2> /dev/null; exit 0' TERM",
            f"  while :; do sleep {DEBRIS_SWEEP_SECONDS} & nap=$!; wait \"$nap\"; remove_debris old; done",
            ") &",
            "sweeper=$!",
        ]
    for command in commands:
        text = shlex.join([str(part) for part in command])
        lines += [
            'if [ "$code" -eq 0 ]; then',
            f"  echo {quoted('+ ' + text)}",
            f"  {text}",
            "  code=$?",
            "fi",
        ]
    if debris:
        lines += ['kill "$sweeper" 2> /dev/null', 'wait "$sweeper" 2> /dev/null', "remove_debris all"]
    lines += [
        f'}} >> "$job/{JOB_STDOUT}" 2>> "$job/{JOB_STDERR}"',
        f'echo "$code" > "$job/{JOB_EXIT_CODE}.tmp" && mv "$job/{JOB_EXIT_CODE}.tmp" "$job/{JOB_EXIT_CODE}"',
        'exit "$code"',
    ]
    return "\n".join(lines) + "\n"


def remove_debris(path: Path, debris: Sequence[str]) -> int:
    """Remove the intermediate files of a job that stopped before its script could. Returns the bytes freed."""

    freed = 0
    for pattern in debris:
        for file in Path(path).glob(pattern):
            try:
                size = file.stat().st_size
                file.unlink()
            except OSError:
                continue
            freed += size
    return freed


def start_job(
    root: Path, path: Path, commands: Sequence[Sequence[str]], setup: str = "", debris: Sequence[str] = ()
) -> dict[str, Any]:
    """Write ``run.sh`` and start it detached. Returns the PID and its start mark."""

    for command in commands:
        if not command:
            raise RelionError("A RELION job has an empty command.")
    script = path / JOB_SCRIPT
    script.write_text(render_script(Path(root), path, commands, setup, debris))
    script.chmod(0o755)
    for name in (JOB_STDOUT, JOB_STDERR):
        (path / name).touch()
    process = subprocess.Popen(
        ["bash", "-l", str(script)],
        cwd=str(root),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # Its own session: the job keeps running when the agent stops, and
        # kill_job can stop the script with every program it started.
        start_new_session=True,
    )
    return {"pid": process.pid, "pid_start": _process_start(process.pid), "started_at": time.time()}


def tail(path: Path, lines: int = 40, max_bytes: int = 200_000) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return ""
    # RELION draws progress bars with carriage returns; keep the last state of each line.
    rows = [row.split("\r")[-1] for row in text.splitlines()]
    return "\n".join(rows[-lines:])


def job_state(path: Path, record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The state of a job from its folder: status, exit code, and run time."""

    record = record if record is not None else read_record(path)
    exit_code: int | None = None
    try:
        exit_code = int((path / JOB_EXIT_CODE).read_text().strip())
    except (OSError, ValueError):
        exit_code = None
    started = record.get("started_at")
    ended: float | None = None
    if (path / JOB_KILLED).exists():
        status = "killed"
        ended = (path / JOB_KILLED).stat().st_mtime
    elif exit_code is not None:
        status = "completed" if exit_code == 0 else "failed"
        ended = (path / JOB_EXIT_CODE).stat().st_mtime
    elif not record.get("pid"):
        status = "building"
    elif _process_alive(record.get("pid"), record.get("pid_start")):
        status = "running"
    else:
        # The script went away without writing its exit code: the computer
        # restarted, or something killed the process group from outside.
        status = "failed"
    elapsed = None
    if isinstance(started, (int, float)):
        elapsed = max(0.0, round((ended if ended is not None else time.time()) - started, 1))
    return {"status": status, "exit_code": exit_code, "elapsed_s": elapsed}


def kill_job(path: Path, record: Mapping[str, Any] | None = None, wait_s: float = 10) -> bool:
    """Stop a running job with every program it started. True when it was running."""

    record = record if record is not None else read_record(path)
    pid = record.get("pid")
    if job_state(path, record)["status"] != "running" or not pid:
        return False
    (path / JOB_KILLED).write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            break
        deadline = time.time() + wait_s
        while time.time() < deadline and _process_alive(pid, record.get("pid_start")):
            time.sleep(0.2)
        if not _process_alive(pid, record.get("pid_start")):
            break
    return True


def list_job_dirs(root: Path) -> list[tuple[str, Path]]:
    """Every job folder with a record, in job-number order."""

    root = Path(root)
    found: list[tuple[int, str, Path]] = []
    if not root.is_dir():
        return []
    for type_dir in root.iterdir():
        if not type_dir.is_dir() or not JOB_TYPE.fullmatch(type_dir.name):
            continue
        for entry in type_dir.iterdir():
            match = JOB_DIR.fullmatch(entry.name)
            if match and (entry / JOB_RECORD).is_file():
                found.append((int(match.group(1)), f"{type_dir.name}/{entry.name}", entry))
    return [(job_id, path) for _, job_id, path in sorted(found)]

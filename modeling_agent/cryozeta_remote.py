"""Run CryoZeta on another computer over SSH, with the same interface as the EM server client.

``RemoteCryoZetaClient`` has the methods of ``CryoZetaClient`` that the agent's
functions use, like ``LocalCryoZetaClient``. It works with any computer that this one
reaches with ``ssh`` and an SSH key, and that has CryoZeta installed, an NVIDIA
GPU, and Python 3.9 or newer. Nothing else is installed there: each call sends
the runner (``cryozeta_local.py``, standard library only) over the same SSH
connection.

A submission copies the job (its settings and the map) to a work folder on that
computer and starts the runner there in the background, which does exactly what
a local job does: MSAs from a ColabFold server, a free GPU under the lock every
CryoPilot job on that computer shares, then CryoZeta. Status checks read the
job's state over SSH. When the job is done, only the candidate models and the
logs come back, and they are merged here into ``CryoZeta_model_all.cif``.

CryoPilot runs ``ssh`` with ``BatchMode=yes``: it never asks for or stores an SSH
password, and it never accepts an unknown host key for the user. The host is
anything ``ssh`` accepts: a name from ~/.ssh/config, ``user@host``, or
``ssh://user@host:port``. An optional setup command (``source ~/cryozeta-env.sh``)
runs there before each command, in the shell that ssh starts (often not a login
shell), and the runner it starts keeps that environment.

Each job has a record folder here (``cryozeta_jobs/remote-...``), so a job keeps
going to the computer it started on when the setting changes.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cryozeta_local
import process_group
from cryozeta_client import CryoZetaError
from cryozeta_local import (
    ARCHIVE_MARKER,
    DEFAULT_MIN_FREE_MB,
    DEFAULT_MSA_SERVER,
    JSON_MARKER,
    REMOTE_PREFIX,
    RESULT_NAME,
    map_file_name,
    merge_models,
    new_job_id,
    parse_gpu_list,
    prepare_submission,
)

DEFAULT_WORKDIR = "~/.cryopilot/cryozeta_remote"
DEFAULT_PYTHON = "python3"
JOB_ID_PATTERN = re.compile(r"^remote-[A-Za-z0-9._-]+$")
MIN_PYTHON = (3, 9)
RECORD = "remote.json"
# Writes the runner sent on stdin into WORKDIR/runner/ (named by its digest, so
# every CryoPilot version keeps its own) and prints where it is.
INSTALL_RUNNER = (
    "import json,os,sys,pathlib;"
    "w=pathlib.Path(os.path.expanduser(sys.argv[1])).resolve();d=w/'runner';d.mkdir(parents=True,exist_ok=True);"
    "p=d/('cryozeta_runner_'+sys.argv[2]+'.py');t=p.with_suffix('.tmp');"
    "t.write_bytes(sys.stdin.buffer.read());os.replace(str(t),str(p));"
    "print('" + JSON_MARKER + "'+json.dumps({'runner':str(p),'workdir':str(w)}))"
)
PYTHON_VERSION = "import sys;print('" + JSON_MARKER + "'+'[%d,%d,%d]'%sys.version_info[:3])"


def is_remote_job(job_id: str) -> bool:
    return str(job_id).strip().startswith(REMOTE_PREFIX)


def validate_host(host: str) -> str:
    value = str(host or "").strip()
    if not value:
        raise CryoZetaError("Choose the computer to run CryoZeta on (an SSH host).")
    if value.startswith("-") or any(character.isspace() for character in value):
        raise CryoZetaError(f"{value!r} is not an SSH host. Use a name from ~/.ssh/config, user@host, "
                            "or ssh://user@host:port.")
    return value


def runner_source() -> bytes:
    """The runner's source. The packaged program ships cryozeta_local.py beside its
    compiled modules, where the module's __file__ points."""

    path = Path(cryozeta_local.__file__).resolve()
    try:
        return path.read_bytes()
    except OSError as exc:
        raise CryoZetaError(f"The CryoZeta runner's source is missing ({path}).") from exc


class SSHUnreachable(CryoZetaError):
    """ssh itself failed: no connection, no key, or an unknown host key."""


class SSH:
    """Runs commands on one host with the system's ssh, by key only."""

    def __init__(self, host: str, *, connect_timeout: int = 15,
                 run: Callable[..., subprocess.CompletedProcess] = process_group.run,
                 env: dict[str, str] | None = None) -> None:
        self.host = validate_host(host)
        self.connect_timeout = int(connect_timeout)
        self._run = run
        # None inherits this process's environment. The modeling agent passes one
        # without credentials except SSH_AUTH_SOCK, which ssh needs to reach its agent.
        self.env = env

    def command(self, args: list[str], setup: str = "") -> list[str]:
        """The ssh command line. The remote command is quoted for a POSIX shell; the
        setup command is the user's own, in their login shell's syntax."""

        remote = " ".join(shlex.quote(str(arg)) for arg in args)
        if setup.strip():
            remote = f"{setup.strip()} && {remote}"
        return ["ssh", "-T", "-e", "none",
                "-o", "BatchMode=yes", "-o", f"ConnectTimeout={self.connect_timeout}",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                "--", self.host, remote]

    def run(self, args: list[str], *, data: bytes | None = None, stdin_path: Path | None = None,
            timeout: float = 300, setup: str = "") -> bytes:
        """The command's stdout. stdin is `data`, the file at `stdin_path`, or nothing."""

        kwargs: dict[str, Any] = {"capture_output": True, "timeout": timeout, "check": False}
        if self.env is not None:
            kwargs["env"] = self.env
        command = self.command(args, setup)
        try:
            if stdin_path is not None:
                with open(stdin_path, "rb") as handle:
                    completed = self._run(command, stdin=handle, **kwargs)
            else:
                completed = self._run(command, input=data if data is not None else b"", **kwargs)
        except FileNotFoundError as exc:
            raise CryoZetaError("ssh was not found on this computer; install OpenSSH's client.") from exc
        except subprocess.TimeoutExpired as exc:
            raise SSHUnreachable(f"{self.host} did not answer over SSH within {round(timeout)} seconds.") from exc
        stderr = (completed.stderr or b"").decode("utf-8", "replace").strip()
        if completed.returncode == 255:
            detail = stderr.splitlines()[-1] if stderr else "ssh failed"
            raise SSHUnreachable(
                f"Could not connect to {self.host} over SSH ({detail}). CryoPilot connects with an SSH key "
                f"only: check that `ssh {self.host}` works on this computer, as the user that runs CryoPilot, "
                "without a password prompt, and that its host key has been accepted.")
        if completed.returncode != 0 and JSON_MARKER.encode() not in (completed.stdout or b""):
            detail = "\n".join(stderr.splitlines()[-6:]) or f"exit status {completed.returncode}"
            raise CryoZetaError(f"The command on {self.host} failed: {detail}")
        return completed.stdout or b""


def read_json(output: bytes, host: str) -> dict[str, Any]:
    """The last CRYOPILOT-JSON line of the output (a login script may print other lines)."""

    for line in reversed(output.decode("utf-8", "replace").splitlines()):
        if line.startswith(JSON_MARKER):
            payload = json.loads(line[len(JSON_MARKER):])
            if isinstance(payload, dict) and payload.get("ok") is False and "error" in payload:
                raise CryoZetaError(f"On {host}: {payload['error']}")
            return payload
    raise CryoZetaError(f"{host} sent no answer CryoPilot could read: {output[-300:].decode('utf-8', 'replace')}")


class RemoteCryoZetaClient:
    """CryoZeta on another computer over SSH, with the methods of CryoZetaClient that the modeling functions use."""

    def __init__(self, host: str, install_dir: str, jobs_dir: str | Path, *, workdir: str = DEFAULT_WORKDIR,
                 python: str = DEFAULT_PYTHON, setup: str = "", gpus: list[int] | None = None,
                 msa_server: str = DEFAULT_MSA_SERVER, min_free_mb: int = DEFAULT_MIN_FREE_MB,
                 ssh: SSH | None = None, ssh_env: dict[str, str] | None = None) -> None:
        self.host = str(host or "").strip()
        self.install_dir = str(install_dir or "").strip()
        self.jobs_dir = Path(jobs_dir).expanduser().resolve()
        self.workdir = str(workdir or "").strip() or DEFAULT_WORKDIR
        self.python = str(python or "").strip() or DEFAULT_PYTHON
        self.setup = str(setup or "").strip()
        self.gpus = list(gpus or [])
        self.msa_server = (msa_server or DEFAULT_MSA_SERVER).strip()
        self.min_free_mb = int(min_free_mb)
        self.ssh_env = ssh_env
        self._ssh = ssh

    @classmethod
    def from_environment(cls, secrets: Mapping[str, str] | None = None) -> RemoteCryoZetaClient:
        """Settings from the environment. ssh gets an environment without credentials,
        plus SSH_AUTH_SOCK from `secrets` (removed from os.environ with the other
        credentials) so it can use the SSH agent."""
        sandbox = Path(os.environ.get("MODELING_AGENT_SANDBOX") or Path(__file__).resolve().parent)
        ssh_env = process_group.clean_environment()
        agent_socket = (secrets or {}).get("SSH_AUTH_SOCK")
        if agent_socket:
            ssh_env["SSH_AUTH_SOCK"] = agent_socket
        return cls(
            os.environ.get("CRYOZETA_REMOTE_HOST", ""),
            os.environ.get("CRYOZETA_REMOTE_PATH", ""),
            os.environ.get("CRYOZETA_LOCAL_JOBS") or sandbox / "cryozeta_jobs",
            workdir=os.environ.get("CRYOZETA_REMOTE_WORKDIR") or DEFAULT_WORKDIR,
            python=os.environ.get("CRYOZETA_REMOTE_PYTHON") or DEFAULT_PYTHON,
            setup=os.environ.get("CRYOZETA_REMOTE_SETUP", ""),
            gpus=parse_gpu_list(os.environ.get("CRYOZETA_REMOTE_GPUS", "")),
            msa_server=os.environ.get("CRYOZETA_MSA_SERVER") or DEFAULT_MSA_SERVER,
            min_free_mb=int(os.environ.get("CRYOZETA_LOCAL_MIN_FREE_MB") or DEFAULT_MIN_FREE_MB),
            ssh_env=ssh_env,
        )

    # ---------------------------------------------------------------- SSH plumbing
    def ssh(self, host: str | None = None) -> SSH:
        if host is not None and host != self.host:
            return SSH(host, env=self.ssh_env)
        if self._ssh is None:
            self._ssh = SSH(self.host, env=self.ssh_env)
        return self._ssh

    def _script(self, ssh: SSH, python: str, setup: str, *args: str, timeout: float = 300) -> bytes:
        """Run the runner, sent on stdin, with these arguments; nothing is left behind."""

        return ssh.run([python, "-", *args], data=runner_source(), timeout=timeout, setup=setup)

    def _install_runner(self, ssh: SSH) -> dict[str, Any]:
        source = runner_source()
        digest = hashlib.sha256(source).hexdigest()[:12]
        return read_json(ssh.run([self.python, "-c", INSTALL_RUNNER, self.workdir, digest], data=source,
                                 setup=self.setup), ssh.host)

    def check(self) -> dict[str, Any]:
        """What check_installation says on that computer, with its GPUs. Raises only
        when SSH or Python there do not work."""

        ssh = self.ssh()
        version = read_json(ssh.run([self.python, "-c", PYTHON_VERSION], timeout=60, setup=self.setup), ssh.host)
        if tuple(version)[:2] < MIN_PYTHON:
            raise CryoZetaError(f"`{self.python}` on {ssh.host} is Python {'.'.join(map(str, version))}; "
                                f"CryoZeta's runner needs {'.'.join(map(str, MIN_PYTHON))} or newer. "
                                "Set the Python command for that computer in Settings.")
        if not self.install_dir:
            return {"ok": False, "path": "", "problems": ["Choose the folder where CryoZeta is installed on "
                                                           f"{ssh.host}."], "gpus": [], "host": ssh.host}
        return read_json(self._script(ssh, self.python, self.setup, "check", self.install_dir, self.msa_server,
                                      timeout=120), ssh.host)

    def sign_in(self, secrets: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Stands in for the EM server sign-in: checks the connection and the installation."""

        validate_host(self.host)
        check = self.check()
        if not check["ok"]:
            raise CryoZetaError(f"CryoZeta on {self.host} is not ready: " + " ".join(check["problems"]))
        return {"authenticated": True, "username": self.host}

    # ---------------------------------------------------------------- the client interface
    def submit_job(self, *, map_path: Path, contour_level: float, resolution: float,
                   protein_fasta: Path | None = None, dna_fasta: Path | None = None,
                   rna_fasta: Path | None = None, job_note: str = "") -> dict[str, Any]:
        map_path, entities = prepare_submission(map_path, resolution, protein_fasta, dna_fasta, rna_fasta)
        validate_host(self.host)
        check = self.check()
        if not check["ok"]:
            raise CryoZetaError(f"CryoZeta on {self.host} is not ready: " + " ".join(check["problems"]))
        ssh = self.ssh()
        runner = self._install_runner(ssh)
        jobs_dir = f"{runner['workdir']}/jobs"

        job_id = new_job_id(REMOTE_PREFIX)
        record = self.jobs_dir / job_id
        record.mkdir(parents=True)
        map_file = map_file_name(map_path)
        state = {
            "job_id": job_id, "status": "Queued", "message": "Waiting for the runner to start.",
            "created_at": cryozeta_local._now(), "source_map": str(map_path), "map_file": map_file,
            "contour_level": float(contour_level), "resolution": float(resolution), "job_note": job_note.strip(),
            "entities": entities, "install_dir": check["path"], "jobs_dir": jobs_dir, "gpus": self.gpus,
            "msa_server": self.msa_server, "min_free_mb": self.min_free_mb,
            # Merged here, where gemmi is, from the candidates that come back.
            "merge": False,
        }
        details = {"job_id": job_id, "host": ssh.host, "python": self.python, "setup": self.setup,
                   "workdir": runner["workdir"],
                   "jobs_dir": jobs_dir, "runner": runner["runner"], "folder": f"{jobs_dir}/{job_id}",
                   "remote_host_name": check.get("host", ""), "created_at": state["created_at"]}
        (record / RECORD).write_text(json.dumps(details, indent=2))

        # The job travels as one tar stream: job.json and the map, nothing else.
        with tempfile.NamedTemporaryFile(dir=record, suffix=".tar", delete=False) as handle:
            bundle = Path(handle.name)
            with tarfile.open(fileobj=handle, mode="w") as archive:
                data = json.dumps(state, indent=2).encode()
                info = tarfile.TarInfo("job.json")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
                archive.add(str(map_path), arcname=map_file)
        try:
            read_json(ssh.run([self.python, runner["runner"], "receive", jobs_dir, job_id],
                              stdin_path=bundle, timeout=3600, setup=self.setup), ssh.host)
        finally:
            bundle.unlink(missing_ok=True)
        # The runner starts in the environment the setup command made, and keeps it.
        started = read_json(ssh.run([self.python, runner["runner"], "start", details["folder"]], setup=self.setup),
                            ssh.host)
        details["pid"] = started.get("pid")
        (record / RECORD).write_text(json.dumps(details, indent=2))
        return {"ok": True, "job_id": job_id, "job_url": f"{ssh.host}:{details['folder']}", "host": ssh.host,
                "message": f"CryoZeta job sent to {ssh.host} over SSH. It searches MSAs, waits for a free GPU "
                           "there, then runs; it keeps running if this session stops."}

    def _record(self, job_id: str) -> tuple[Path, dict[str, Any]]:
        normalized = str(job_id).strip()
        if not JOB_ID_PATTERN.fullmatch(normalized):
            raise CryoZetaError("CryoZeta job IDs over SSH look like remote-20261201-153000-ab12cd.")
        folder = self.jobs_dir / normalized
        try:
            return folder, json.loads((folder / RECORD).read_text())
        except OSError as exc:
            raise CryoZetaError(f"No CryoZeta job {normalized} in {self.jobs_dir}.") from exc

    def job_status(self, job_id: str) -> dict[str, Any]:
        folder, details = self._record(job_id)
        ssh = self.ssh(details["host"])
        base = {"ok": True, "job_id": details["job_id"], "host": details["host"], "job_folder": str(folder),
                "remote_folder": details["folder"]}
        if (folder / RESULT_NAME).is_file():
            return {**base, "status": "Completed", "message": "The result is here.", "result_ready": True,
                    "result_url": str(folder / RESULT_NAME)}
        try:
            status = read_json(self._script(ssh, details["python"], details.get("setup", ""), "status",
                                            details["jobs_dir"], details["job_id"], timeout=120), ssh.host)
        except SSHUnreachable as exc:
            # Not a failure: the job may well be running. The next check tries again.
            return {**base, "status": "Unreachable", "message": f"{exc} The job may still be running there.",
                    "result_ready": False, "result_url": ""}
        ready = status.get("status") == "Completed"
        return {**base, "status": status.get("status", "Unknown"), "message": status.get("message", ""),
                "result_ready": ready, "result_url": f"{ssh.host}:{details['folder']}" if ready else "",
                "gpu": status.get("gpu")}

    def result_metadata(self, job_id: str) -> dict[str, Any]:
        status = self.job_status(job_id)
        return {"ok": True, "job_id": status["job_id"], "result_url": status["result_url"],
                "message": status["message"], "host": status["host"]}

    def fetch_result(self, job_id: str) -> Path:
        """Bring the candidates and logs back and merge them; returns the merged file."""

        folder, details = self._record(job_id)
        merged = folder / RESULT_NAME
        if merged.is_file():
            return merged
        ssh = self.ssh(details["host"])
        output = self._script(ssh, details["python"], details.get("setup", ""), "pack", details["jobs_dir"],
                              details["job_id"], timeout=3600)
        start = output.find(ARCHIVE_MARKER)
        if start < 0:
            read_json(output, ssh.host)  # raises with the runner's message
            raise CryoZetaError(f"{ssh.host} sent no result archive.")
        result = folder / "result"
        if result.exists():
            shutil.rmtree(result)
        (result / "candidates").mkdir(parents=True)
        try:
            with tarfile.open(fileobj=io.BytesIO(output[start + len(ARCHIVE_MARKER):]), mode="r:gz") as archive:
                for member in archive.getmembers():
                    parts = Path(member.name).parts
                    allowed = (len(parts) == 1 and parts[0] in ("job.json", "runner.log", "cryozeta.log")) or (
                        len(parts) == 2 and parts[0] == "candidates" and not parts[1].startswith("."))
                    if not member.isfile() or not allowed:
                        raise CryoZetaError(f"Unexpected file in the result from {ssh.host}: {member.name}")
                    with archive.extractfile(member) as source, open(result.joinpath(*parts), "wb") as target:
                        shutil.copyfileobj(source, target)
        except tarfile.TarError as exc:
            raise CryoZetaError(f"The result from {ssh.host} could not be read: {exc}") from exc
        candidates = sorted((result / "candidates").iterdir())
        if not candidates:
            raise CryoZetaError(f"The job on {ssh.host} returned no model.")
        temporary = folder / (RESULT_NAME + ".tmp")
        merge_models(candidates, temporary, details["job_id"])
        temporary.replace(merged)
        return merged

    def download_result(self, job_id: str, output_path: Path) -> dict[str, Any]:
        status = self.job_status(job_id)
        if not status["result_ready"]:
            raise CryoZetaError(f"CryoZeta job {status['job_id']} is not finished ({status['status']}).")
        merged = self.fetch_result(job_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(merged, output_path)
        return {"ok": True, "job_id": status["job_id"], "host": status["host"],
                "local_path": str(output_path.resolve()), "bytes": output_path.stat().st_size}

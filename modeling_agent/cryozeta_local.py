"""Run CryoZeta on this computer, with the same interface as the EM server client.

``LocalCryoZetaClient`` has the methods of ``CryoZetaClient`` that the agent's
tools use (``submit_job``, ``job_status``, ``result_metadata``, ``download_result``),
so the tools work the same way for both. A submission writes a job folder and
starts a runner in the background, which:

1. builds the MSAs through a ColabFold MMseqs2 server (the public API by default),
   split into files the way CryoZeta's own example MSAs are,
2. writes CryoZeta's input JSON,
3. waits for a free GPU from the allowed list, under a lock that every session
   on this computer shares, and
4. runs the installation's ``inference_demo.sh`` (``large_inference_demo.sh``
   above 2,800 residues), then merges the candidates into one mmCIF with one
   model per candidate, like the EM server's ``CryoZeta_model_all.cif``.

The job folder holds ``job.json`` (the state the tools read), ``runner.log`` and
``cryozeta.log``. A job keeps running when the session that submitted it stops.

    python cryozeta_local.py run JOB_FOLDER
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from cryozeta_client import CryoZetaError

LOCAL_PREFIX = "local-"
DEFAULT_MSA_SERVER = "https://api.colabfold.com"
JOB_ID_PATTERN = re.compile(r"^local-[A-Za-z0-9._-]+$")
# CryoZeta models up to this many residues and nucleotides in one pass; larger
# assemblies go through its large-complex pipeline, which returns one model.
LARGE_COMPLEX_RESIDUES = 2800
# Free GPU memory a job waits for. CryoZeta asks for a GPU with 32 GB or more.
DEFAULT_MIN_FREE_MB = 30_000
ASSETS = (
    "cryozeta-v0.0.1.safetensors",
    "cryozeta-interpolate-v0.0.1.safetensors",
    "cryozeta-detection-v0.0.1.safetensors",
)
SCRIPTS = ("inference_demo.sh", "large_inference_demo.sh")
# CryoZeta's pixi.lock is version 7, which pixi reads from 0.84.2 on.
MIN_PIXI = (0, 84, 2)
RESULT_NAME = "CryoZeta_model_all.cif"
ENTRY_NAME = "target"
FINISHED = frozenset({"Completed", "Failed"})
PROTEIN_LETTERS = set("ACDEFGHIKLMNPQRSTVWYXBZUO")
DNA_LETTERS = set("ACGTN")
RNA_LETTERS = set("ACGUN")
SENSITIVE_MARKERS = ("API_KEY", "AUTH", "COOKIE", "CREDENTIAL", "PASSWORD", "SECRET", "TOKEN")
GPU_WAIT_SECONDS = 60
MSA_POLL_SECONDS = 20


def is_local_job(job_id: str) -> bool:
    return str(job_id).strip().startswith(LOCAL_PREFIX)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ install and GPUs
def pixi_version(path: str | None) -> tuple[int, ...] | None:
    """(0, 84, 2) from `pixi --version`, or None when it cannot be read."""

    if not path:
        return None
    try:
        output = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=15, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", output)
    return tuple(int(part) for part in match.groups()) if match else None


def find_pixi(install_dir: Path | None = None) -> str | None:
    """CRYOZETA_PIXI when set, else the newest pixi in ~/.pixi/bin, the
    installation's .pixi/bin, or on PATH. A system pixi is often older than the
    one CryoZeta's lock file needs."""

    chosen = os.environ.get("CRYOZETA_PIXI", "").strip()
    if chosen:
        return chosen if Path(chosen).is_file() and os.access(chosen, os.X_OK) else None
    candidates = [Path.home() / ".pixi" / "bin" / "pixi"]
    if install_dir is not None:
        candidates.append(Path(install_dir) / ".pixi" / "bin" / "pixi")
    on_path = shutil.which("pixi")
    if on_path:
        candidates.append(Path(on_path))
    found = list(dict.fromkeys(str(c) for c in candidates if c.is_file() and os.access(c, os.X_OK)))
    if not found:
        return None
    return max(found, key=lambda path: pixi_version(path) or (0,))


ELF_MACHINES = {0x3E: "x86_64", 0xB7: "aarch64"}


def _elf_machine(path: Path) -> str | None:
    try:
        with open(path, "rb") as handle:
            header = handle.read(20)
    except OSError:
        return None
    if len(header) < 20 or header[:4] != b"\x7fELF":
        return None
    return ELF_MACHINES.get(int.from_bytes(header[18:20], "little"), "other")


def check_installation(path: str | Path) -> dict[str, Any]:
    """What a CryoZeta folder has and lacks. Looks at files only; runs nothing on a GPU."""

    text = str(path or "").strip()
    if not text:
        return {"ok": False, "path": "", "problems": ["Choose the folder where CryoZeta is installed."]}
    root = Path(text).expanduser()
    problems: list[str] = []
    if not root.is_dir():
        return {"ok": False, "path": str(root), "problems": [f"{root} is not a folder."]}
    root = root.resolve()
    for script in SCRIPTS:
        if not (root / script).is_file():
            problems.append(f"{script} is missing. Choose the folder of a CryoZeta checkout.")
    missing = [name for name in ASSETS if not (root / "assets" / name).is_file()]
    if missing:
        problems.append("The model weights are missing from assets/ (" + ", ".join(missing)
                        + "). Run `pixi run download-assets` in the CryoZeta folder.")
    envs_dir = root / ".pixi" / "envs"
    installed = sorted(p for p in envs_dir.iterdir() if p.is_dir()) if envs_dir.is_dir() else []
    # An environment built on another kind of computer (an ARM DGX Spark, say) cannot run here.
    machine = platform.machine().lower().replace("arm64", "aarch64").replace("amd64", "x86_64")
    built_for = {env.name: _elf_machine(env / "bin" / "python") for env in installed}
    environments = [name for name, arch in built_for.items() if arch in (None, machine)]
    if not installed:
        problems.append("No pixi environment is installed. Run CryoZeta's setup (`pixi run setup`) first.")
    elif not environments:
        others = ", ".join(sorted({arch for arch in built_for.values() if arch}))
        problems.append(f"The pixi environments here were built for {others}, not this computer ({machine}). "
                        "Run CryoZeta's setup on this computer, in its own checkout.")
    pixi = find_pixi(root)
    version = pixi_version(pixi)
    if not pixi:
        problems.append("pixi was not found (CRYOZETA_PIXI, ~/.pixi/bin, or PATH).")
    elif version is not None and version < MIN_PIXI:
        problems.append(f"pixi {'.'.join(map(str, version))} ({pixi}) is older than "
                        f"{'.'.join(map(str, MIN_PIXI))}, which CryoZeta's lock file needs. Run `pixi self-update`, "
                        "or install a newer pixi in ~/.pixi/bin.")
    return {"ok": not problems, "path": str(root), "problems": problems, "environments": environments,
            "pixi": pixi or "", "pixi_version": ".".join(map(str, version)) if version else ""}


def system_memory_mb() -> tuple[int, int] | None:
    """(MemTotal, MemAvailable) from /proc/meminfo in MB, or None when it cannot be read."""

    values: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(rest.split()[0]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    if len(values) != 2:
        return None
    return values["MemTotal"], values["MemAvailable"]


def list_gpus(timeout: float = 20, system_memory: Callable[[], tuple[int, int] | None] = system_memory_mb) -> list[dict[str, Any]]:
    """The NVIDIA GPUs on this computer, from nvidia-smi. Empty without nvidia-smi.

    A GPU with unified memory (DGX Spark's GB10, Grace) has no memory of its own,
    so nvidia-smi reports [N/A]; its memory is the system's, which it shares with
    the CPU. Those GPUs get the system's total and the system's memory in use,
    and "unified": True."""

    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []

    def megabytes(text: str) -> int | None:
        try:
            return int(float(text))
        except ValueError:
            return None

    gpus = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4 or not parts[0].isdigit():
            continue
        total, used = megabytes(parts[2]), megabytes(parts[3])
        unified = total is None
        if unified:
            system = system_memory()
            if system is not None:
                total, used = system[0], system[0] - system[1]
        gpus.append({"index": int(parts[0]), "name": parts[1], "memory_mb": total, "used_mb": used, "unified": unified})
    return gpus


def parse_gpu_list(text: str | Iterable[Any] | None) -> list[int]:
    """"1,2" or [1, 2] -> [1, 2]; empty means any GPU."""

    if text is None:
        return []
    items = text.replace(" ", "").split(",") if isinstance(text, str) else list(text)
    gpus = []
    for item in items:
        if str(item).strip() == "":
            continue
        value = int(str(item).strip())
        if value < 0:
            raise ValueError("GPU numbers start at 0.")
        if value not in gpus:
            gpus.append(value)
    return gpus


def acquire_gpu(
    allowed: list[int],
    lock_dir: Path,
    *,
    min_free_mb: int = DEFAULT_MIN_FREE_MB,
    gpus: Callable[[], list[dict[str, Any]]] = list_gpus,
    on_wait: Callable[[str], None] = lambda message: None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, Any]:
    """Wait for an allowed GPU with enough free memory that no other CryoPilot
    job holds, and return its number with the open lock file (keep it open)."""

    lock_dir.mkdir(parents=True, exist_ok=True)
    last = ""
    while True:
        present = gpus()
        if not present:
            raise CryoZetaError("nvidia-smi found no NVIDIA GPU on this computer.")
        candidates = [gpu for gpu in present if not allowed or gpu["index"] in allowed]
        if allowed and not candidates:
            raise CryoZetaError(f"None of the allowed GPUs ({', '.join(map(str, allowed))}) is on this computer. "
                                "Change the allowed GPUs in Settings > Modeling.")
        if all(gpu["memory_mb"] is not None and gpu["memory_mb"] < min_free_mb for gpu in candidates):
            raise CryoZetaError(f"No allowed GPU has the {min_free_mb // 1000} GB of memory CryoZeta needs.")
        busy = []
        for gpu in sorted(candidates, key=lambda item: item["used_mb"] or 0):
            # Unknown only when a unified-memory GPU's system figures could not be read.
            free = min_free_mb if gpu["memory_mb"] is None else gpu["memory_mb"] - gpu["used_mb"]
            if free < min_free_mb:
                busy.append(f"GPU {gpu['index']} has {free // 1000} GB free")
                continue
            # Named by host too: a home folder shared by two computers must not lock the other's GPU 0.
            handle = open(lock_dir / f"{socket.gethostname()}-gpu{gpu['index']}.lock", "a+")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                busy.append(f"GPU {gpu['index']} runs another CryoZeta job")
                continue
            except OSError as exc:
                handle.close()
                raise CryoZetaError(f"Could not lock GPU {gpu['index']} in {lock_dir}: {exc}") from exc
            return gpu["index"], handle
        message = "Waiting for a free GPU: " + "; ".join(busy) + "."
        if message != last:
            on_wait(message)
            last = message
        sleep(GPU_WAIT_SECONDS)


# ------------------------------------------------------------------ sequences
def read_fasta(path: Path) -> list[str]:
    sequences, current = [], []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            if current:
                sequences.append("".join(current))
            current = []
        else:
            current.append(re.sub(r"[\s*]", "", line).upper())
    if current:
        sequences.append("".join(current))
    return [sequence for sequence in sequences if sequence]


def collect_entities(protein: Path | None, dna: Path | None, rna: Path | None) -> list[dict[str, Any]]:
    """FASTA records (one per chain copy) grouped into CryoZeta entities with copy counts."""

    entities: list[dict[str, Any]] = []
    for kind, path, letters, label in (("protein", protein, PROTEIN_LETTERS, "protein"),
                                       ("dna", dna, DNA_LETTERS, "DNA"),
                                       ("rna", rna, RNA_LETTERS, "RNA")):
        if path is None:
            continue
        records = read_fasta(path)
        if not records:
            raise CryoZetaError(f"The {label} FASTA file has no sequences: {path}")
        for sequence in records:
            unknown = set(sequence) - letters
            if unknown:
                raise CryoZetaError(f"The {label} FASTA has letters that are not {label} residues: "
                                    + "".join(sorted(unknown)))
            match = next((e for e in entities if e["type"] == kind and e["sequence"] == sequence), None)
            if match:
                match["count"] += 1
            else:
                entities.append({"type": kind, "sequence": sequence, "count": 1})
    return entities


# ------------------------------------------------------------------ MSAs
def _blocks(text: str) -> dict[int, list[tuple[str, str]]]:
    """ColabFold a3m output: one block per query (101, 102, ...), separated by NUL,
    each a list of (header, sequence) rows that starts with the query."""

    blocks: dict[int, list[tuple[str, str]]] = {}
    for chunk in text.split("\x00"):
        rows: list[tuple[str, str]] = []
        header, parts = None, []
        for line in chunk.splitlines():
            if line.startswith(">"):
                if header is not None:
                    rows.append((header, "".join(parts)))
                header, parts = line[1:].rstrip("\n"), []
            elif header is not None:
                parts.append(line.strip())
        if header is not None:
            rows.append((header, "".join(parts)))
        if rows and rows[0][0].strip().isdigit():
            blocks[int(rows[0][0].strip())] = rows
    return blocks


def _write_a3m(path: Path, query: str, rows: Iterable[tuple[str, str]]) -> int:
    count = 0
    with open(path, "w") as handle:
        handle.write(f">query\n{query}\n")
        for header, sequence in rows:
            handle.write(f">{header}\n{sequence}\n")
            count += 1
    return count


class ColabFoldClient:
    """The ColabFold MMseqs2 server API (ticket/msa, ticket/pair, result/download)."""

    def __init__(self, base_url: str = DEFAULT_MSA_SERVER, *, session: requests.Session | None = None,
                 sleep: Callable[[float], None] = time.sleep, poll_seconds: float = MSA_POLL_SECONDS,
                 log: Callable[[str], None] = lambda message: None) -> None:
        if not re.match(r"^https?://", base_url or ""):
            raise CryoZetaError("The MSA server must be an http:// or https:// address.")
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = f"CryoPilot/{os.environ.get('CRYOPILOT_VERSION', 'dev')}"
        self.sleep = sleep
        self.poll_seconds = poll_seconds
        self.log = log

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        for attempt in range(6):
            try:
                return self.session.request(method, f"{self.base_url}/{path}", timeout=(10, 300), **kwargs)
            except requests.RequestException as exc:
                if attempt == 5:
                    raise CryoZetaError(f"Could not reach the MSA server {self.base_url}: {exc}") from exc
                self.sleep(10 * (attempt + 1))
        raise AssertionError("unreachable")

    def _json(self, response: requests.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError:
            return {"status": "ERROR", "error": response.text[:200]}
        return payload if isinstance(payload, dict) else {"status": "ERROR"}

    def search(self, sequences: list[str]) -> dict[str, str]:
        """Search the sequences together (UniRef and the environmental databases) and
        return the a3m files of the result by name."""

        endpoint, mode = "ticket/msa", "env"
        query = "".join(f">{101 + index}\n{sequence}\n" for index, sequence in enumerate(sequences))
        waited = 0.0
        while True:
            ticket = self._json(self._request("POST", endpoint, data={"q": query, "mode": mode}))
            status = ticket.get("status")
            if status in {"RATELIMIT", "UNKNOWN"}:
                self.log(f"The MSA server is busy ({status}); trying again in a minute.")
                self.sleep(60)
                continue
            break
        if status == "MAINTENANCE":
            raise CryoZetaError("The MSA server is down for maintenance. Try again later.")
        if status == "ERROR" or "id" not in ticket:
            raise CryoZetaError(f"The MSA server refused the search: {ticket.get('error') or ticket}")
        ticket_id = str(ticket["id"])
        unreadable = 0
        while status in {"PENDING", "RUNNING", "UNKNOWN"}:
            self.sleep(self.poll_seconds)
            waited += self.poll_seconds
            reply = self._json(self._request("GET", f"ticket/{ticket_id}"))
            # A reply that is not JSON (a proxy page, a restart) is retried a few times.
            if reply.get("status") == "ERROR" and "error" in reply and unreadable < 5:
                unreadable += 1
                continue
            status = reply.get("status")
            if waited > 6 * 3600:
                raise CryoZetaError("The MSA search did not finish in six hours.")
        if status != "COMPLETE":
            raise CryoZetaError(f"The MSA search failed ({status}).")
        response = self._request("GET", f"result/download/{ticket_id}")
        if not response.ok:
            raise CryoZetaError(f"Downloading the MSA failed ({response.status_code}).")
        files: dict[str, str] = {}
        try:
            with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
                for member in archive.getmembers():
                    if member.isfile() and member.name.endswith(".a3m"):
                        handle = archive.extractfile(member)
                        if handle is not None:
                            files[Path(member.name).name] = handle.read().decode("utf-8", "replace")
        except tarfile.TarError as exc:
            raise CryoZetaError(f"The MSA server sent an unreadable result: {exc}") from exc
        return files


def _digest(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


UNIREF_FILE = "uniref.a3m"
ENVIRONMENT_FILE = "bfd.mgnify30.metaeuk30.smag30.a3m"


def build_msas(entities: list[dict[str, Any]], msa_root: Path, cache_root: Path,
               client: ColabFoldClient, log: Callable[[str], None]) -> list[str | None]:
    """Write CryoZeta's MSA folders and return each entity's folder (None for DNA).

    The split follows CryoZeta's own example MSAs, which are ColabFold output:
    uniref100_hits.a3m holds the UniRef hits and mmseqs_other_hits.a3m the
    environmental hits. RNA folders hold only the query in rnacentral.a3m, as
    ColabFold has no RNA search. Results are cached by sequence.
    """

    proteins = list(dict.fromkeys(e["sequence"] for e in entities if e["type"] == "protein"))
    cache = cache_root / "colabfold"
    pending = [s for s in proteins if not (cache / _digest(s) / "done").is_file()]
    if pending:
        log(f"Searching MSAs for {len(pending)} protein sequence{'s' if len(pending) > 1 else ''} on {client.base_url}.")
        files = client.search(pending)
        missing = [name for name in (UNIREF_FILE, ENVIRONMENT_FILE) if name not in files]
        if missing:
            raise CryoZetaError(f"The MSA server's result has no {', '.join(missing)}.")
        uniref, environment = _blocks(files[UNIREF_FILE]), _blocks(files[ENVIRONMENT_FILE])
        for index, sequence in enumerate(pending):
            number = 101 + index
            if number not in uniref or number not in environment:
                raise CryoZetaError("The MSA server's result has no alignment for one of the sequences.")
            folder = cache / _digest(sequence)
            folder.mkdir(parents=True, exist_ok=True)
            _write_a3m(folder / "uniref100_hits.a3m", sequence, uniref[number][1:])
            _write_a3m(folder / "mmseqs_other_hits.a3m", sequence, environment[number][1:])
            (folder / "done").write_text(_now())

    folders: list[str | None] = []
    for number, entity in enumerate(entities, 1):
        if entity["type"] == "dna":
            folders.append(None)
            continue
        folder = msa_root / f"{entity['type']}_{number}"
        folder.mkdir(parents=True, exist_ok=True)
        if entity["type"] == "protein":
            for name in ("uniref100_hits.a3m", "mmseqs_other_hits.a3m"):
                shutil.copyfile(cache / _digest(entity["sequence"]) / name, folder / name)
        else:
            _write_a3m(folder / "rnacentral.a3m", entity["sequence"], [])
        folders.append(str(folder.resolve()))
    return folders


def input_json(entities: list[dict[str, Any]], folders: list[str | None], map_path: Path,
               resolution: float, contour: float) -> list[dict[str, Any]]:
    keys = {"protein": "proteinChain", "dna": "dnaSequence", "rna": "rnaSequence"}
    sequences = []
    for entity, folder in zip(entities, folders):
        chain: dict[str, Any] = {"sequence": entity["sequence"], "count": entity["count"]}
        if folder is not None:
            chain["msa"] = {"precomputed_msa_dir": folder, "pairing_db": "uniref100"}
        sequences.append({keys[entity["type"]]: chain})
    return [{"name": ENTRY_NAME, "modelSeeds": [], "map_path": str(map_path.resolve()),
             "resolution": float(resolution), "contour_level": float(contour), "sequences": sequences}]


def merge_models(paths: list[Path], output: Path, job_id: str) -> int:
    """Write the candidates as models 1..N of one mmCIF, like the EM server's result."""

    import gemmi

    merged = gemmi.read_structure(str(paths[0]))
    del merged[1:]
    for path in paths[1:]:
        merged.add_model(gemmi.read_structure(str(path))[0])
    for number, model in enumerate(merged, 1):
        model.num = number
    document = merged.make_mmcif_document()
    document[0].name = f"CryoZeta_prediction_{job_id}"
    output.parent.mkdir(parents=True, exist_ok=True)
    document.write_file(str(output))
    return len(merged)


# ------------------------------------------------------------------ job state
class Job:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.path = folder / "job.json"

    def read(self) -> dict[str, Any]:
        return json.loads(self.path.read_text())

    def update(self, **fields: Any) -> dict[str, Any]:
        state = self.read() if self.path.exists() else {}
        state.update(fields, updated_at=_now())
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2))
        temporary.replace(self.path)
        return state

    def log(self, message: str) -> None:
        with open(self.folder / "runner.log", "a") as handle:
            handle.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")


def _child_environment(pixi: str | None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if not any(marker in key.upper() for marker in SENSITIVE_MARKERS)}
    if pixi:
        folder = str(Path(pixi).parent)
        env["PATH"] = os.pathsep.join([folder, *[p for p in env.get("PATH", "").split(os.pathsep) if p and p != folder]])
    return env


def _tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def run_job(folder: Path, *, client: ColabFoldClient | None = None,
            gpus: Callable[[], list[dict[str, Any]]] = list_gpus) -> int:
    """The background runner: MSAs, input JSON, a GPU, CryoZeta, then the merged result."""

    job = Job(folder)
    state = job.update(status="Running", message="Starting.", pid=os.getpid(),
                       host=socket.gethostname(), started_at=_now())

    def step(message: str) -> None:
        job.log(message)
        job.update(message=message)

    handle = None
    try:
        install = Path(state["install_dir"])
        problems = check_installation(install)["problems"]
        if problems:
            raise CryoZetaError(" ".join(problems))
        entities = state["entities"]
        msa_client = client or ColabFoldClient(state["msa_server"], log=step)
        folders = build_msas(entities, folder / "msa", Path(state["jobs_dir"]) / "msa_cache", msa_client, step)
        payload = input_json(entities, folders, folder / state["map_file"], state["resolution"], state["contour_level"])
        (folder / "input.json").write_text(json.dumps(payload, indent=2))
        step("MSAs ready. Waiting for a GPU.")
        gpu, handle = acquire_gpu(state["gpus"], Path(state["jobs_dir"]) / "gpu_locks",
                                  min_free_mb=int(state.get("min_free_mb") or DEFAULT_MIN_FREE_MB),
                                  gpus=gpus, on_wait=step)
        residues = sum(len(e["sequence"]) * e["count"] for e in entities)
        large = residues > LARGE_COMPLEX_RESIDUES
        script = install / ("large_inference_demo.sh" if large else "inference_demo.sh")
        output = folder / "output"
        command = ["bash", str(script), "-g", str(gpu), "-i", str(folder / "input.json"), "-o", str(output)]
        job.update(gpu=gpu, large_complex=large, command=command)
        step(f"Running CryoZeta on GPU {gpu} ({residues} residues"
             + (", large-complex mode" if large else "") + "). See cryozeta.log.")
        with open(folder / "cryozeta.log", "ab") as log_file:
            completed = subprocess.run(command, cwd=folder, stdout=log_file, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, env=_child_environment(find_pixi(install)))
        if completed.returncode != 0:
            raise CryoZetaError(f"CryoZeta exited with status {completed.returncode}. Last lines of cryozeta.log:\n"
                                + _tail(folder / "cryozeta.log"))
        if large:
            candidates = [output / "combined.cif"]
        else:
            final = output / ENTRY_NAME / "CryoZeta-Final"
            candidates = sorted(final.glob(f"{ENTRY_NAME}_sample_*.cif"),
                                key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
        candidates = [path for path in candidates if path.is_file()]
        if not candidates:
            raise CryoZetaError("CryoZeta finished but wrote no model. Last lines of cryozeta.log:\n"
                                + _tail(folder / "cryozeta.log"))
        count = merge_models(candidates, folder / RESULT_NAME, state["job_id"])
        message = (f"CryoZeta finished: {count} candidate model{'s' if count > 1 else ''}."
                   if not large else "CryoZeta finished in large-complex mode, which returns one combined model.")
        job.log(message)
        job.update(status="Completed", message=message, result=str(folder / RESULT_NAME),
                   models=count, finished_at=_now())
        return 0
    except Exception as exc:  # the job must always end with a state the tools can read
        message = str(exc) if isinstance(exc, CryoZetaError) else f"{type(exc).__name__}: {exc}"
        job.log(f"Failed: {message}")
        job.update(status="Failed", message=message, finished_at=_now())
        return 1
    finally:
        if handle is not None:
            handle.close()


# ------------------------------------------------------------------ client
class LocalCryoZetaClient:
    """CryoZeta on this computer, with the methods of CryoZetaClient that the tools use."""

    def __init__(self, install_dir: str | Path, jobs_dir: str | Path, *, gpus: list[int] | None = None,
                 msa_server: str = DEFAULT_MSA_SERVER, min_free_mb: int = DEFAULT_MIN_FREE_MB,
                 launch: Callable[[Path], None] | None = None) -> None:
        self.install_dir = str(install_dir or "").strip()
        self.jobs_dir = Path(jobs_dir).expanduser().resolve()
        self.gpus = list(gpus or [])
        self.msa_server = (msa_server or DEFAULT_MSA_SERVER).strip()
        self.min_free_mb = int(min_free_mb)
        self.launch = launch or self._launch

    @classmethod
    def from_environment(cls) -> LocalCryoZetaClient:
        sandbox = Path(os.environ.get("MODELING_AGENT_SANDBOX") or Path(__file__).resolve().parent)
        return cls(
            os.environ.get("CRYOZETA_LOCAL_PATH", ""),
            os.environ.get("CRYOZETA_LOCAL_JOBS") or sandbox / "cryozeta_jobs",
            gpus=parse_gpu_list(os.environ.get("CRYOZETA_LOCAL_GPUS", "")),
            msa_server=os.environ.get("CRYOZETA_MSA_SERVER") or DEFAULT_MSA_SERVER,
            min_free_mb=int(os.environ.get("CRYOZETA_LOCAL_MIN_FREE_MB") or DEFAULT_MIN_FREE_MB),
        )

    def login_from_environment(self) -> dict[str, Any]:
        """Stands in for the EM server sign-in: checks that the installation is usable."""

        check = check_installation(self.install_dir)
        if not check["ok"]:
            raise CryoZetaError("Local CryoZeta is not ready: " + " ".join(check["problems"]))
        return {"authenticated": True, "username": "local"}

    def submit_job(self, *, map_path: Path, contour_level: float, resolution: float,
                   protein_fasta: Path | None = None, dna_fasta: Path | None = None,
                   rna_fasta: Path | None = None, job_note: str = "") -> dict[str, Any]:
        map_path = Path(map_path).resolve()
        if not map_path.is_file():
            raise CryoZetaError(f"Cryo-EM map file does not exist: {map_path}")
        if resolution <= 0:
            raise CryoZetaError("Map resolution must be greater than zero.")
        if not any((protein_fasta, dna_fasta, rna_fasta)):
            raise CryoZetaError("Provide at least one protein, DNA, or RNA FASTA file.")
        for path in (protein_fasta, dna_fasta, rna_fasta):
            if path is not None and not Path(path).is_file():
                raise CryoZetaError(f"FASTA file does not exist: {path}")
        entities = collect_entities(protein_fasta, dna_fasta, rna_fasta)
        self.login_from_environment()

        job_id = f"{LOCAL_PREFIX}{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        folder = self.jobs_dir / job_id
        folder.mkdir(parents=True)
        map_file = "input_map" + ("".join(map_path.suffixes[-2:]) if map_path.name.endswith(".gz") else map_path.suffix or ".mrc")
        shutil.copyfile(map_path, folder / map_file)
        Job(folder).update(
            job_id=job_id, status="Queued", message="Waiting for the runner to start.",
            created_at=_now(), source_map=str(map_path), map_file=map_file,
            contour_level=float(contour_level), resolution=float(resolution), job_note=job_note.strip(),
            entities=entities, install_dir=str(Path(self.install_dir).expanduser().resolve()),
            jobs_dir=str(self.jobs_dir), gpus=self.gpus, msa_server=self.msa_server,
            min_free_mb=self.min_free_mb,
        )
        self.launch(folder)
        return {"ok": True, "job_id": job_id, "job_url": str(folder),
                "message": "Local CryoZeta job submitted. It searches MSAs, waits for a free GPU, then runs; "
                           "it keeps running if this session stops."}

    @staticmethod
    def _launch(folder: Path) -> None:
        with open(folder / "runner.log", "ab") as log:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run", str(folder)],
                             cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)

    def _job(self, job_id: str) -> Job:
        normalized = str(job_id).strip()
        if not JOB_ID_PATTERN.fullmatch(normalized):
            raise CryoZetaError("Local CryoZeta job IDs look like local-20261130-153000-ab12cd.")
        job = Job(self.jobs_dir / normalized)
        if not job.path.is_file():
            raise CryoZetaError(f"No local CryoZeta job {normalized} in {self.jobs_dir}.")
        return job

    def job_status(self, job_id: str) -> dict[str, Any]:
        job = self._job(job_id)
        state = job.read()
        if state.get("status") not in FINISHED and not self._runner_alive(state):
            # The runner may have finished between the read and the check.
            state = job.read()
            if state.get("status") not in FINISHED:
                state = job.update(status="Failed", message="The CryoZeta runner stopped before it finished. "
                                   "See runner.log and cryozeta.log in the job folder.", finished_at=_now())
        ready = state.get("status") == "Completed"
        return {"ok": True, "job_id": state["job_id"], "status": state.get("status", "Unknown"),
                "message": state.get("message", ""), "result_ready": ready,
                "result_url": state.get("result", "") if ready else "", "job_folder": str(job.folder),
                "gpu": state.get("gpu")}

    @staticmethod
    def _runner_alive(state: dict[str, Any]) -> bool:
        pid = state.get("pid")
        if not pid:
            # Not started yet: give the runner a minute to write its first state.
            created = datetime.fromisoformat(state.get("created_at", _now()))
            return (datetime.now(timezone.utc) - created).total_seconds() < 60
        if state.get("host") and state["host"] != socket.gethostname():
            return True
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def result_metadata(self, job_id: str) -> dict[str, Any]:
        status = self.job_status(job_id)
        return {"ok": True, "job_id": status["job_id"], "result_url": status["result_url"],
                "message": status["message"]}

    def download_result(self, job_id: str, output_path: Path) -> dict[str, Any]:
        status = self.job_status(job_id)
        if not status["result_ready"]:
            raise CryoZetaError(f"CryoZeta job {status['job_id']} is not finished ({status['status']}).")
        source = Path(status["result_url"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output_path)
        return {"ok": True, "job_id": status["job_id"], "local_path": str(output_path.resolve()),
                "bytes": output_path.stat().st_size}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] != "run":
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    return run_job(Path(args[1]).resolve())


if __name__ == "__main__":
    raise SystemExit(main())

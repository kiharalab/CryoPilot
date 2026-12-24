"""Settings and lifecycle for one loopback Ollama server. Never stop a pre-existing daemon."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx
from fastapi import APIRouter

from . import cryozeta_bridge
from .config import APP_HOME
from .manifests import ollama_client
from .state import api_error, local_model, processes, require_session, store

router = APIRouter(prefix="/api/ollama")
_lock = threading.RLock()
_process: subprocess.Popen | None = None
_cancel = threading.Event()
_download = {}


def settings():
    return ollama_client.Options(**store.get_setting("ollama", {}))


def executable():
    return shutil.which(os.environ.get("CRYOPILOT_OLLAMA_BIN") or "ollama")


def running():
    return _process is not None and _process.poll() is None


def _devices(indices):
    """Use GPU UUIDs so CUDA ordering cannot change the selected card."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        raise api_error(422, "GPU access is set by the host. Leave the GPU selection on automatic.")
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], timeout=5, text=True
        )
        ids = {int(i): uid.strip() for i, uid in (line.split(",") for line in output.splitlines())}
        return ",".join(ids[i] for i in dict.fromkeys(indices))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        raise api_error(422, "A selected NVIDIA GPU is unavailable. Refresh the device list.") from None


def _start(cfg):
    global _process
    if not cfg.managed:
        raise api_error(409, "Select managed Ollama to start a server.")
    if running():
        return
    binary = executable()
    if not binary:
        raise api_error(422, "Install Ollama on the CryoPilot host and put ollama on PATH.")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", cfg.port))
        except OSError:
            raise api_error(409, "This port is in use. Choose another or connect to the existing server.") from None
    env = {k: v for k, v in os.environ.items() if k in {
        "HOME", "PATH", "LD_LIBRARY_PATH", "TMPDIR", "OLLAMA_MODELS", "OLLAMA_MAX_LOADED_MODELS",
        "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    }}
    env.update(OLLAMA_HOST=f"127.0.0.1:{cfg.port}", OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1",
               OLLAMA_NUM_PARALLEL="1", OLLAMA_CONTEXT_LENGTH=str(cfg.context))
    if cfg.models_dir:
        env["OLLAMA_MODELS"] = cfg.models_dir
    if cfg.cpu or cfg.gpus:
        env["CUDA_VISIBLE_DEVICES"] = "-1" if cfg.cpu else _devices(cfg.gpus)
        env["OLLAMA_VULKAN"] = "0"
    if cfg.cpu:
        env["ROCR_VISIBLE_DEVICES"] = "-1"
    try:
        with (APP_HOME / "ollama.log").open("wb") as log:
            _process = subprocess.Popen([binary, "serve"], env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=log, start_new_session=True)
    except OSError as exc:
        raise api_error(500, f"Could not start Ollama. {exc}") from exc


def shutdown():
    global _process
    _cancel.set()
    with _lock:
        if running():
            _process.terminate()
            try:
                _process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(_process.pid, signal.SIGKILL)
                _process.wait()
        _process = None


def driver_settings(previous=None):
    """Cold starts can follow a CryoPilot restart. Give GPU discovery time to finish."""
    with _lock:
        cfg = settings()
        if previous and json.loads(previous)["port"] != cfg.port:
            raise api_error(409, "The Ollama port changed. Stop and resume this session to use the new port.")
        if cfg.managed:
            _start(cfg)
    if cfg.managed:
        deadline = time.monotonic() + 120
        while True:
            if not running() or time.monotonic() > deadline:
                raise RuntimeError("Managed Ollama did not start. Check Local models and ollama.log.")
            try:
                if ollama_client.api(cfg.port, "version", timeout=3).get("version"):
                    break
            except RuntimeError:
                pass
            time.sleep(0.5)
    return cfg.model_dump_json()


def _visible(model):
    try:
        ollama_client.local_name(model["name"])
    except (KeyError, ValueError):
        return False
    return not model.get("remote_model") and not model.get("remote_host")


@router.get("")
def status():
    cfg = settings()
    result = dict(settings=cfg.model_dump(), installed=bool(executable()), running=running(), download=_download,
                  gpus=cryozeta_bridge.list_gpus(timeout=4), restricted="CUDA_VISIBLE_DEVICES" in os.environ,
                  default_dir=os.environ.get("OLLAMA_MODELS") or str(Path.home() / ".ollama/models"),
                  models=[], loaded=[], version=None)
    if cfg.managed and not result["running"]:
        if _process is not None:
            result["error"] = "Ollama exited. Check ollama.log in the CryoPilot app directory."
        return result
    try:
        version = ollama_client.api(cfg.port, "version", timeout=3)["version"]
        models = ollama_client.api(cfg.port, "tags")["models"]
        loaded = ollama_client.api(cfg.port, "ps")["models"]
        for model in loaded:
            if _visible(model) and ":" in model["name"]:
                model.update(_runner_memory(cfg, model["name"]) or {})
        result.update(version=version, models=[m for m in models if _visible(m)], loaded=loaded)
    except (KeyError, TypeError, RuntimeError) as exc:
        result["error"] = str(exc)
    return result


def _runner_memory(cfg, name):
    """Ollama's estimate can omit weights. On Linux match the exact model blob to one NVIDIA runner."""
    if cfg.cpu or not Path("/proc").is_dir() or not shutil.which("nvidia-smi"):
        return None
    directory = Path(cfg.models_dir or os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models")
    repo, tag = name.rsplit(":", 1)
    if "/" not in repo:
        repo = "library/" + repo
    try:
        manifest = json.loads((directory / "manifests/registry.ollama.ai" / repo / tag).read_bytes())
        digest = next(layer["digest"] for layer in manifest["layers"]
                      if layer["mediaType"] == "application/vnd.ollama.image.model")
        blob = os.fsencode(directory / "blobs" / digest.replace(":", "-"))
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=1, stderr=subprocess.DEVNULL,
        )
    except (OSError, ValueError, TypeError, KeyError, StopIteration, subprocess.SubprocessError):
        return None
    allocations = {}
    for line in rows.splitlines():
        pid, _, mib = line.partition(",")
        if pid.isdigit() and mib.strip().isdigit():
            allocations[pid] = allocations.get(pid, 0) + int(mib) * 2**20
    found = None
    for pid, vram in allocations.items():
        proc = Path("/proc") / pid
        try:
            if proc.stat().st_uid != os.getuid() or (proc / "comm").read_text().strip() not in {"llama-server", "ollama", "ollama_llama_se"}:
                continue
            status = (proc / "status").read_text()
            daemon = _process
            if cfg.managed and (not daemon or not re.search(rf"^PPid:\s+{daemon.pid}$", status, re.M)):
                continue
            if blob not in (proc / "cmdline").read_bytes().split(b"\0"):
                continue
            if found:
                return None  # Multiple servers using this same blob.
            rss = re.search(r"^VmRSS:\s+(\d+)", status, re.M)
            found = dict(size_vram=vram, rss=int(rss[1]) * 1024 if rss else None, measured=True)
        except OSError:
            continue  # The runner may have been unloaded between samples.
    return found


@router.get("/metrics/{session_id}")
def metrics(session_id: str):
    """Speed belongs to the agent request. Memory belongs to the loaded model, shared across sessions."""
    model = local_model(require_session(session_id))
    if not model:
        raise api_error(404, "This session does not use Ollama.")
    name = model.removeprefix(ollama_client.PREFIX)
    if ":" not in name:
        name += ":latest"
    proc = processes.get(session_id)
    result = dict(tokens_per_second=None, generating=False, loaded=None)
    if proc and proc.alive:
        result.update(proc.local_speed)
    cfg = settings()
    if cfg.managed and not running():
        return {**result, "loaded": False}
    try:
        models = ollama_client.api(cfg.port, "ps", timeout=2)["models"]
        match = next((m for m in models if m.get("name") == name and _visible(m)), None)
        if match:
            result.update(loaded=True, context_length=match.get("context_length"))
            result.update(_runner_memory(cfg, name) or dict(size=match["size"], size_vram=match.get("size_vram"), measured=False))
        else:
            result["loaded"] = False
    except (RuntimeError, KeyError, TypeError):
        pass  # Memory is unavailable. The request's speed is still useful.
    return result


def _idle():
    if processes.local_busy():
        raise api_error(409, "Wait for the local agent to finish before changing Ollama.")
    if _download.get("active"):
        raise api_error(409, "Wait for the download to finish or cancel it first.")


@router.put("")
def configure(cfg: ollama_client.Options):
    with _lock:
        _idle()
        if cfg.gpus:
            _devices(cfg.gpus)
        if cfg.models_dir:
            folder = Path(cfg.models_dir).expanduser()
            if not cfg.managed or not folder.is_absolute() or not folder.is_dir():
                raise api_error(422, "Choose an existing absolute model directory on the CryoPilot host.")
            cfg.models_dir = str(folder)
        old = settings()
        if running() and any(getattr(cfg, k) != getattr(old, k) for k in ("managed", "port", "cpu", "gpus", "models_dir")):
            raise api_error(409, "Stop managed Ollama before changing its port, model directory or hardware.")
        store.set_setting("ollama", cfg.model_dump())
    return {"ok": True}


def _pull(port, name):
    global _download
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/api/pull", json={"model": name},
                          timeout=120, trust_env=False) as response:
            for line in response.iter_lines():
                if _cancel.is_set():
                    _download = dict(status="Cancelled", model=name)
                    return
                if not line:
                    continue
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Ollama sent an invalid download status.")
                if event.get("error"):
                    raise RuntimeError(event["error"])
                _download = dict(active=True, model=name, status=event["status"],
                                 completed=event.get("completed"), total=event.get("total"))
            if not response.is_success or _download.get("status") != "success":
                raise RuntimeError("Download interrupted. Try pulling the model again.")
            _download = dict(status="Downloaded", model=name)
    except (ValueError, KeyError, RuntimeError, httpx.HTTPError) as exc:
        _download = dict(error=str(exc), model=name)


@router.post("/{action}")
def control(action: str, model: str = ""):
    global _download
    with _lock:
        cfg = settings()
        if action == "cancel":
            _cancel.set()
            return {"ok": True}
        _idle()
        if action == "stop":
            shutdown()
            return {"ok": True}
        if action == "start":
            _start(cfg)
            return {"ok": True}
        if cfg.managed and not running():
            raise api_error(409, "Start managed Ollama first.")
        try:
            name = ollama_client.local_name(model)
        except ValueError as exc:
            raise api_error(422, str(exc)) from exc
        if action == "pull":
            _cancel.clear()
            _download = dict(active=True, model=name, status="Connecting")
            threading.Thread(target=_pull, args=(cfg.port, name), daemon=True).start()
            return {"ok": True}
    try:
        if action == "unload":
            if not any(m.get("name") == name for m in ollama_client.api(cfg.port, "ps")["models"]):
                raise api_error(409, "This model is no longer loaded. Refresh the list.")
            ollama_client.api(cfg.port, "generate", dict(model=name, keep_alive=0, stream=False), timeout=60)
            return {"ok": True}
        if action in ("check", "test"):
            client = ollama_client.OllamaClient(cfg.model_dump())
            capabilities = client.model_capabilities(name)
            if action == "check":
                if capabilities and "tools" not in capabilities:
                    raise api_error(422, "This model does not support the tool calls CryoPilot requires.")
                return {"capabilities": capabilities}
            # Verify a structured tool call without running model-generated code.
            tool = dict(type="function", name="check_number", description="Check one integer.",
                        parameters={"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]})
            reply = client.create(model=name, tools=[tool], input=[
                {"role": "user", "content": "Call check_number once with the integer 42. Do not add any text."}
            ])
            calls = [item for item in reply.output if item["type"] == "function_call"]
            verified = (len(calls) == 1 and calls[0]["name"] == "check_number"
                        and json.loads(calls[0]["arguments"]) == {"value": 42})
            return {"reply": reply.output_text[:200], "tool_verified": verified, "capabilities": capabilities,
                    "usage": reply.usage, "tokens_per_second": reply.tokens_per_second}
    except (RuntimeError, ValueError, KeyError) as exc:
        raise api_error(502, str(exc)) from exc
    raise api_error(404, "Unknown Ollama action.")

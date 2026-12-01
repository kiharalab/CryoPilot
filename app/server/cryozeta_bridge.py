"""CryoZeta for the Settings page: the EM server sign-in check, and the check of a
CryoZeta installation on this computer, or on another computer over SSH, with the
GPUs it can use.

Reuses the modeling agent's own clients, so the app checks exactly what the
agent's tools use. Credentials are passed in; nothing is persisted.
"""

from __future__ import annotations

import sys
from typing import Any

from .config import MODELING_AGENT_ROOT

if str(MODELING_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(MODELING_AGENT_ROOT))

from cryozeta_client import DEFAULT_BASE_URL, CryoZetaClient, CryoZetaError  # noqa: E402
from cryozeta_local import DEFAULT_MSA_SERVER, check_installation, list_gpus, parse_gpu_list  # noqa: E402
from cryozeta_remote import DEFAULT_PYTHON, DEFAULT_WORKDIR, RemoteCryoZetaClient, validate_host  # noqa: E402

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MSA_SERVER",
    "DEFAULT_PYTHON",
    "DEFAULT_WORKDIR",
    "CryoZetaError",
    "check_installation",
    "check_local",
    "check_remote",
    "list_gpus",
    "parse_gpu_list",
    "test_login",
    "validate_host",
]


def test_login(base_url: str, username: str, password: str) -> dict[str, Any]:
    client = CryoZetaClient(base_url or DEFAULT_BASE_URL)
    user = client.login(username, password)
    return {"ok": True, "username": user.get("username") or username}


def check_local(path: str) -> dict[str, Any]:
    """The installation check plus the GPUs nvidia-smi reports (runs nothing on them).
    GPUs are listed apart: a job waits for one, so none now is not an installation problem."""

    return {**check_installation(path), "gpus": list_gpus()}


def check_remote(host: str, path: str, workdir: str, python: str, setup: str = "") -> dict[str, Any]:
    """The same check on another computer over SSH, with its GPUs. A connection
    problem is reported as the one problem, with "connected": False."""

    try:
        validate_host(host)
        client = RemoteCryoZetaClient(host, path, ".", workdir=workdir, python=python, setup=setup)
        result = client.check()
    except CryoZetaError as exc:
        return {"ok": False, "path": path, "problems": [str(exc)], "gpus": [], "connected": False}
    return {**result, "connected": True}

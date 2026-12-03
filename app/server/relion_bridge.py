"""RELION for the Settings page: the saved setting's rules and the installation check.

Reuses the reconstruction agent's own runner, so the app checks RELION exactly
the way a job finds it: in a login shell, after the setup command.
"""

from __future__ import annotations

import sys
from typing import Any

from .config import RECONSTRUCTION_AGENT_ROOT

if str(RECONSTRUCTION_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(RECONSTRUCTION_AGENT_ROOT))

from relion_runner import ENV_DIR, ENV_FLAG, ENV_GPUS, ENV_SETUP, check_installation, parse_gpu_list  # noqa: E402

__all__ = [
    "ENV_DIR",
    "ENV_FLAG",
    "ENV_GPUS",
    "ENV_SETUP",
    "MAX_SETUP_LENGTH",
    "check_installation",
    "parse_gpu_list",
    "validate_setup",
    "validate_workdir",
]

MAX_SETUP_LENGTH = 2000


def validate_setup(value: Any) -> str:
    """The setup command as one trimmed string. Raises ValueError with a message for the user."""

    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("The RELION setup command must be text, for example module load relion/5.1.1.")
    setup = value.strip()
    if len(setup) > MAX_SETUP_LENGTH:
        raise ValueError(f"The RELION setup command must be at most {MAX_SETUP_LENGTH} characters.")
    return setup


def validate_workdir(value: Any) -> str:
    """The RELION work folder: empty, or a full path. Raises ValueError with a message for the user."""

    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("The RELION work folder must be a full path, or empty.")
    workdir = value.strip()
    if workdir and not workdir.startswith("/"):
        raise ValueError("The RELION work folder must be a full path that starts with /, or empty.")
    return workdir

"""RELION for the Settings page: the saved setting's rules and the installation check.

Reuses the reconstruction agent's own runner, so the app checks RELION exactly
the way a job finds it: in a login shell, after the setup command.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from .config import RECONSTRUCTION_AGENT_ROOT

if str(RECONSTRUCTION_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(RECONSTRUCTION_AGENT_ROOT))

from relion_runner import (  # noqa: E402
    ENV_DIR,
    ENV_FLAG,
    ENV_GPUS,
    ENV_SETUP,
    RelionError,
    check_installation,
    job_state,
    list_job_dirs,
    parse_gpu_list,
    read_record,
)

__all__ = [
    "ENV_DIR",
    "ENV_FLAG",
    "ENV_GPUS",
    "ENV_SETUP",
    "MAX_SETUP_LENGTH",
    "check_installation",
    "list_records",
    "parse_gpu_list",
    "relion_root",
    "validate_setup",
    "validate_workdir",
]

# The resolution a finished job wrote: (job type, file in its folder, STAR label).
RESOLUTION_FILES = {
    "Refine3D": ("run_model.star", "_rlnCurrentResolution"),
    "PostProcess": ("postprocess.star", "_rlnFinalResolution"),
}
STAR_HEAD_BYTES = 64 * 1024
CRYOSPARC_JOB_DIR = re.compile(r"J\d+")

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


def relion_root(project_dir: str | Path, workdir: str | None = None) -> Path:
    """The RELION folder of a CryoSPARC project, the way relion_repl.relion_root finds it.

    The server may import only relion_runner, so these four lines are repeated here.
    """

    project_dir = Path(project_dir)
    workdir = str(workdir or "").strip()
    if workdir:
        return Path(workdir).expanduser() / project_dir.name
    return project_dir / "relion"


def _resolution(path: Path, job_type: str) -> float | None:
    wanted = RESOLUTION_FILES.get(job_type)
    if wanted is None:
        return None
    try:
        with open(path / wanted[0], "rb") as handle:
            head = handle.read(STAR_HEAD_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    match = re.search(rf"^\s*{wanted[1]}\s+(\S+)", head, re.MULTILINE)
    try:
        value = float(match.group(1)) if match else None
    except ValueError:
        return None
    return round(value, 2) if value is not None and 0 < value < 1000 else None


def _map_source(root: Path, project_dir: Path, name: str) -> str | None:
    """The CryoSPARC job a ``Maps/`` link points into, or None. Reads the link only."""

    link = root / name
    try:
        target = os.readlink(link)
    except (OSError, ValueError):
        return None
    full = Path(os.path.normpath(link.parent / target))
    try:
        relative = full.relative_to(Path(os.path.normpath(project_dir)))
    except ValueError:
        return None
    first = relative.parts[0] if relative.parts else ""
    return first if CRYOSPARC_JOB_DIR.fullmatch(first) else None


def _map_sources(root: Path, project_dir: Path, record: dict[str, Any]) -> dict[str, str]:
    inputs = record.get("inputs") if isinstance(record.get("inputs"), dict) else {}
    sources = {}
    for value in inputs.values():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str) and item.startswith("Maps/") and item not in sources:
                source = _map_source(root, project_dir, item)
                if source:
                    sources[item] = source
    return sources


def list_records(
    root: str | Path, project_dir: str | Path | None = None
) -> list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]]:
    """Every RELION job in a folder as (job id, record, state), in job-number order. Read-only.

    ``state`` is ``relion_runner.job_state`` plus ``resolution_A`` for a completed
    refinement or post-processing job, and ``map_sources``: for each ``Maps/`` input
    that is a link into a ``J<n>`` folder of the CryoSPARC project, that job's uid.
    ``project_dir`` defaults to the folder that holds ``root``. A record that cannot
    be read gives None for both. A folder that does not exist gives an empty list.
    """

    root = Path(root)
    project_dir = Path(project_dir) if project_dir is not None else root.parent
    rows: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = []
    for job_id, path in list_job_dirs(root):
        try:
            record = read_record(path)
            state = dict(job_state(path, record))
        except (RelionError, OSError, ValueError):
            rows.append((job_id, None, None))
            continue
        job_type = str(record.get("type") or job_id.split("/", 1)[0])
        state["resolution_A"] = _resolution(path, job_type) if state.get("status") == "completed" else None
        state["map_sources"] = _map_sources(root, project_dir, record)
        rows.append((job_id, record, state))
    return rows

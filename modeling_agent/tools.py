"""The modeling functions that agent code calls.

Each function takes file paths, writes its outputs to files, and returns a
`modeling_env.Result` (a dict with a short `str()` summary and the images it showed),
or raises. Relative paths resolve against the workspace of the active environment
(see `modeling_env`); every path must stay inside its root. Results give paths
relative to the workspace when the file is inside it.

An empty output path means a default under `outputs/`, named after the inputs (with
their folders) and never reused: when the name is taken, `_2`, `_3`, and so on are added,
so a later call cannot replace the files an earlier result points to.

Functions never print into the agent's output. Progress lines go to `sys.__stderr__`,
the application's console log.
"""
from __future__ import annotations

import ast
import atexit
import csv
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

import map_views
import process_group
import refinement
import vesper_align
from app_panels import (  # noqa: F401  (agent functions, listed in FUNCTION_GROUPS)
    daq_panel_scores,
    panel_state,
    show_alignment,
    show_daq,
    show_in_viewer,
    show_sequence,
    viewer_snapshot,
)
from cryozeta_client import CryoZetaClient, CryoZetaError
from cryozeta_local import LocalCryoZetaClient, is_local_job
from cryozeta_remote import RemoteCryoZetaClient, is_remote_job
from handedness import compare_scores, compare_stage_scores
from map_utils import flip_map_copy, read_mrc
from modeling_env import Context, EnvHooks, Result, ToolError, active_context
from pdb_homologs import download_homolog, search_homologs
from process_group import SENSITIVE_ENVIRONMENT_MARKERS  # noqa: F401  (used by the harness)

CODE_ROOT = Path(__file__).resolve().parent
# The sandbox root when no environment is active: the agent directory itself unless
# MODELING_AGENT_SANDBOX points elsewhere (a packaged build ships read-only code).
ROOT = Path(os.environ.get("MODELING_AGENT_SANDBOX") or CODE_ROOT).expanduser().resolve()
DAQ_SCRIPT = CODE_ROOT / "daq" / "daq_compute.py"
SUPPORT_SCRIPT = CODE_ROOT / "chimerax_support.py"
SH_OUTPUT_HEAD = 4_000
SH_OUTPUT_TAIL = 8_000
CRYOZETA_POLL_INTERVAL_SECONDS = 30 * 60
# A self-hosted job (on this computer or one reached over SSH) is cheap to check.
CRYOZETA_LOCAL_POLL_INTERVAL_SECONDS = 5 * 60
CRYOZETA_SUCCESS_STATUSES = frozenset({"complete", "completed", "finished", "succeeded", "success"})
CRYOZETA_FAILURE_STATUSES = frozenset({"cancelled", "canceled", "error", "failed", "failure", "terminated"})
IMAGE_FORMATS = {"PNG", "JPEG"}

# The functions of the agent's namespace, in the order the prompt lists them.
FUNCTION_GROUPS = (
    ("Shell and images", ("sh", "view")),
    ("Maps", ("map_info", "flip_map", "render_map_views")),
    ("Building", ("submit_cryozeta", "check_cryozeta_job", "wait_for_cryozeta", "download_cryozeta_result")),
    ("Fitting and map hand", ("search_pdb_homologs", "download_pdb_homolog", "align_model_to_map", "compare_map_hands")),
    ("Scoring", ("run_daq", "run_qscore", "residue_support", "validate_model_phenix", "compare_daq_stages")),
    ("Changing a model", ("find_regions", "trim_regions", "edit_model", "refine_phenix", "refine_rosetta")),
    ("Looking", ("render_map_model", "render_pdb")),
    ("The app's panels", ("show_in_viewer", "show_daq", "show_sequence", "show_alignment", "panel_state",
                          "daq_panel_scores", "viewer_snapshot")),
)

_DEFAULT_HOOKS = EnvHooks()


# ---------------------------------------------------------------- environment, paths, results
def _context() -> Context:
    context = active_context()
    if context is None:
        root = Path(ROOT).resolve()
        context = Context(root=root, workspace=root, hooks=_DEFAULT_HOOKS)
    return context


def _secrets() -> dict[str, str]:
    return dict(getattr(_context().hooks, "secrets", None) or {})


def _path(path: str | Path, *, must_exist: bool = False) -> Path:
    """`path` resolved against the workspace; it must stay inside the root."""
    context = _context()
    text = str(path).strip()
    if not text:
        raise ToolError("A path is required.")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = context.workspace / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(context.root)
    except ValueError:
        raise ToolError(f"{path} is outside the sandbox ({context.root}); work inside the workspace.") from None
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"No such file: {_shown(resolved)}")
    return resolved


def _optional_path(path: str) -> Path | None:
    return _path(path, must_exist=True) if str(path or "").strip() else None


def _shown(path: str | Path) -> str:
    """A path relative to the workspace when it is inside it, else absolute."""
    resolved = Path(path)
    try:
        return str(resolved.relative_to(_context().workspace)) or "."
    except ValueError:
        return str(resolved)


def _present(value: Any) -> Any:
    """Absolute paths inside the workspace become workspace-relative, recursively."""
    prefix = str(_context().workspace) + os.sep
    if isinstance(value, str):
        return value[len(prefix):] if value.startswith(prefix) else value
    if isinstance(value, dict):
        return {key: _present(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_present(item) for item in value]
    return value


def _result(data: dict, summary: str, images: list[Path] = ()) -> Result:
    return Result(_present(data), summary=summary, images=[str(Path(path).resolve()) for path in images])


def _output_dir(given: str, default: str) -> Path:
    destination = _path(given or default)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _fresh_dir(given: str, default: str) -> Path:
    """`given`, or the first of default, default_2, ... that is missing or empty.

    A default location is never reused, so a later call cannot replace the files that
    an earlier result points to.
    """
    if str(given or "").strip():
        return _output_dir(given, given)
    candidate, number = _path(default), 1
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        number += 1
        candidate = _path(f"{default}_{number}")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _fresh_file(given: str, default: str) -> Path:
    """`given`, or the first of default, default_2, ... (before the suffix) that does not exist."""
    if str(given or "").strip():
        return _path(given)
    candidate, number = _path(default), 1
    stem, suffix = candidate.stem, candidate.suffix
    while candidate.exists():
        number += 1
        candidate = candidate.with_name(f"{stem}_{number}{suffix}")
    return candidate


def _same_file(first: Path, second: Path) -> bool:
    """True when both paths name one file, also on a case-insensitive file system."""
    if Path(first) == Path(second):
        return True
    try:
        return Path(first).exists() and Path(second).exists() and os.path.samefile(first, second)
    except OSError:
        return False


def _refuse_overwrite(outputs, inputs) -> None:
    """Raise when any output path names one of the input files."""
    for output in outputs:
        for source in inputs:
            if source is not None and _same_file(output, source):
                raise ToolError(f"{_shown(output)} is an input ({_shown(source)}); write the output to a new file.")


def _stem(path: Path) -> str:
    name = path.name
    for suffix in (".gz", ".cif", ".mmcif", ".pdb", ".ent", ".mrc", ".map", ".ccp4"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "file"


def _label(path: Path, parts: int = 3) -> str:
    """A file name built from the last `parts` pieces of a workspace-relative path.

    "candidates/c1/aligned_model.cif" gives "candidates_c1_aligned_model", so default
    outputs of models with the same file name in different folders stay apart.
    """
    path = Path(path)
    try:
        folders = path.relative_to(_context().workspace).parent.parts
    except ValueError:
        folders = ()
    pieces = [*folders[len(folders) - (parts - 1):], _stem(path)] if parts > 1 else [_stem(path)]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(pieces)) or "file"


def _pair(model: Path, density: Path) -> str:
    return f"{_label(model)}__{_stem(density)}"


def _progress(message: str) -> None:
    stream = sys.__stderr__
    if stream is not None:
        try:
            stream.write(f"◆ {message}\n")
            stream.flush()
        except (OSError, ValueError):
            pass


def _trim(text: str, limit: int = 12_000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... truncated {len(text) - limit} characters"


def _head_tail(text: str) -> str:
    if len(text) <= SH_OUTPUT_HEAD + SH_OUTPUT_TAIL:
        return text
    clipped = len(text) - SH_OUTPUT_HEAD - SH_OUTPUT_TAIL
    return f"{text[:SH_OUTPUT_HEAD]}\n... {clipped} characters clipped ...\n{text[-SH_OUTPUT_TAIL:]}"


def _number(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}" if abs(value) < 1e5 else f"{value:.3e}"
    return str(value)


def _single_model(path: Path, verb: str) -> None:
    import gemmi

    if len(gemmi.read_structure(str(path))) != 1:
        raise ToolError(f"{_shown(path)} has several models; {verb} one candidate at a time "
                        "(align_model_to_map writes one candidate).")


# ---------------------------------------------------------------- shell and images
def sh(command, timeout=None):
    """Run a shell command in the workspace and return its output.

    The command runs with /bin/bash (no profile) in the workspace, in a process group of
    its own that Stop ends, with an environment that has no credentials. PATH holds
    every Phenix program, `rosetta_scripts` ($ROSETTA3_DB is set), and non-interactive
    `chimerax` and `pymol` launchers. The compute node has no OpenGL: use
    `chimerax --nogui --offscreen --exit script.cxc` for computations (fitmap, measure,
    molmap), never for isosurface images. A failing command does not raise; check
    `returncode`.

    Returns: returncode (None after a timeout), stdout, stderr (each clipped to its
    first 4,000 and last 8,000 characters), timed_out, and command.

    Example: `out = sh("phenix.mtriage half_map_1.mrc half_map_2.mrc"); print(out["stdout"][-2000:])`

    Args:
        command: Bash command or short script.
        timeout: Seconds before the command and its children are ended; None waits.
    """
    command = str(command)
    if not command.strip():
        raise ToolError("The command is empty.")
    context = _context()
    seconds = None if timeout is None else max(1.0, float(timeout))
    timed_out = False
    try:
        completed = process_group.run(["/bin/bash", "--noprofile", "--norc", "-c", command],
                                      cwd=context.workspace, env=_bash_tool_environment(), timeout=seconds, text=True)
        returncode, stdout, stderr = completed.returncode, completed.stdout or "", completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = None
        stdout = exc.output if isinstance(exc.output, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
    data = {"command": command, "returncode": returncode, "timed_out": timed_out,
            "stdout": _head_tail(stdout), "stderr": _head_tail(stderr)}
    status = f"timed out after {seconds:g} s" if timed_out else f"exit code {returncode}"
    lines = [f"sh: {status}; stdout {len(stdout)} characters, stderr {len(stderr)} characters."]
    tail = (stderr if (returncode or timed_out) and stderr.strip() else stdout).strip().splitlines()[-6:]
    if tail:
        lines += ["Last lines:", *[line[:200] for line in tail]]
    return _result(data, "\n".join(lines))


def view(path, caption=""):
    """Show a PNG or JPEG image to yourself (and the user).

    Use it for plots you made, earlier renders, or images in the dataset. The modeling
    functions that draw already show their images; call view for anything else.
    Convert other formats to PNG first (PIL).

    Returns: path, width, height, caption.

    Example: `view("outputs/area_curve.png", "surface area against contour")`

    Args:
        path: Image file inside the workspace.
        caption: Optional note shown with the image.
    """
    target = _path(path, must_exist=True)
    if not target.is_file():
        raise ToolError(f"Not a file: {_shown(target)}")
    try:
        with Image.open(target) as image:
            width, height, kind = image.width, image.height, image.format
            image.verify()
    except OSError as exc:
        raise ToolError(f"{_shown(target)} is not a readable image: {exc}") from exc
    if kind not in IMAGE_FORMATS:
        raise ToolError(f"{_shown(target)} is {kind}; save it as PNG first, for example with PIL.")
    data = {"path": str(target), "width": width, "height": height, "caption": str(caption)}
    note = f" ({caption})" if caption else ""
    return _result(data, f"Showing {_shown(target)}, {width}x{height}{note}.", [target])


# ---------------------------------------------------------------- maps
def _surface_area(mask, step) -> float:
    """Isosurface area estimate: exposed voxel faces times the face area."""
    import numpy as np

    face_area = (step[1] * step[2], step[0] * step[2], step[0] * step[1])  # normal to x, y, z
    total = 0.0
    for array_axis, physical in ((2, 0), (1, 1), (0, 2)):
        transitions = int(np.count_nonzero(np.diff(mask, axis=array_axis)))
        first = np.take(mask, 0, axis=array_axis)
        last = np.take(mask, -1, axis=array_axis)
        total += (transitions + int(first.sum()) + int(last.sum())) * face_area[physical]
    return total


def _knee(levels: list[float], areas: list[float]) -> int | None:
    """Index of the first knee: after the area peak, the point farthest below the chord."""
    import numpy as np

    if len(levels) < 4:
        return None
    start = int(np.argmax(areas))
    if len(levels) - start < 4:
        return None
    x = np.asarray(levels[start:], dtype=float)
    y = np.asarray(areas[start:], dtype=float)
    span_x, span_y = x[-1] - x[0], y.max() - y.min()
    if span_x <= 0 or span_y <= 0:
        return None
    x, y = (x - x[0]) / span_x, (y - y.min()) / span_y
    chord = y[0] + (y[-1] - y[0]) * x
    gap = chord - y
    best = int(np.argmax(gap))
    if gap[best] <= 0.02:
        return None
    return start + best


def map_info(map_path, plot_path=""):
    """Read a map: header, value statistics, and the surface-area curve for choosing the contour.

    The curve gives the isosurface area (exposed voxel faces times face area) and the
    enclosed volume at 40 evenly spaced levels from the median to the 99.9th
    percentile. Background noise makes the area large at low levels and it falls
    steeply; the first knee marks where the noise has gone and the molecular envelope
    remains. `suggested_contour` is the level just above that knee, at the low end of
    the curve. Confirm it by eye with render_map_views, and compare the enclosed volume
    with the expected volume of the assembly (about 1.21 cubic angstroms per dalton,
    110 Da per residue). Large maps are sampled every few voxels for the curve.

    Returns: map_path, grid (voxels along [x, y, z]), voxel_size ([x, y, z] in Å), origin (Å),
    box_size_A, statistics (min, max, mean, std, median), contour_curve (levels,
    surface_area_A2, volume_A3, sampling_step), knee_level, suggested_contour,
    volume_at_suggested_A3, and plot_path when a plot was asked for.

    Example: `info = map_info("map.mrc", plot_path="outputs/contour/area_curve.png"); print(info)`

    Args:
        map_path: MRC/MAP file.
        plot_path: Optional PNG path for a plot of the curve, which is then shown.
    """
    import numpy as np

    density = _path(map_path, must_exist=True)
    try:
        data, origin, step = read_mrc(density)
    except ValueError as exc:
        raise ToolError(f"Cannot read {_shown(density)}: {exc}") from None
    # read_mrc returns the array as [z, y, x] whatever the file's axis order.
    grid = [int(data.shape[2]), int(data.shape[1]), int(data.shape[0])]
    statistics = {"min": float(data.min()), "max": float(data.max()), "mean": float(data.mean()),
                  "std": float(data.std()), "median": float(np.median(data))}
    stride = max(1, math.ceil((data.size / 16_000_000) ** (1 / 3)))
    sampled = data[::stride, ::stride, ::stride] if stride > 1 else data
    sampled_step = tuple(value * stride for value in step)
    voxel_volume = float(np.prod(sampled_step))
    low, high = float(np.percentile(sampled, 50)), float(np.percentile(sampled, 99.9))
    levels = [float(level) for level in np.linspace(low, high, 40)] if high > low else []
    areas, volumes = [], []
    for level in levels:
        mask = sampled > level
        areas.append(_surface_area(mask, sampled_step))
        volumes.append(float(mask.sum()) * voxel_volume)
    knee = _knee(levels, areas)
    suggested = levels[min(knee + 1, len(levels) - 1)] if knee is not None else None
    volume = volumes[levels.index(suggested)] if suggested is not None else None
    round4 = lambda values: [float(f"{value:.4g}") for value in values]  # noqa: E731
    data_out = {
        "map_path": str(density), "grid": grid, "voxel_size": [round(v, 4) for v in step],
        "origin": [round(v, 3) for v in origin],
        "box_size_A": [round(n * s, 2) for n, s in zip(grid, step)],
        "statistics": {key: float(f"{value:.6g}") for key, value in statistics.items()},
        "contour_curve": {"levels": round4(levels), "surface_area_A2": round4(areas), "volume_A3": round4(volumes),
                          "sampling_step": stride},
        "knee_level": float(f"{levels[knee]:.4g}") if knee is not None else None,
        "suggested_contour": float(f"{suggested:.4g}") if suggested is not None else None,
        "volume_at_suggested_A3": float(f"{volume:.4g}") if volume is not None else None,
    }
    images = []
    if str(plot_path or "").strip():
        output = _path(plot_path)
        if output.suffix.lower() != ".png":
            raise ToolError("plot_path must end in .png.")
        output.parent.mkdir(parents=True, exist_ok=True)
        _plot_contour_curve(output, levels, areas, knee, suggested, density.name)
        data_out["plot_path"] = str(output)
        images.append(output)
    lines = [f"{_shown(density)}: grid {grid[0]}x{grid[1]}x{grid[2]}, voxel {', '.join(_number(v, 4) for v in step)} Å, "
             f"origin ({', '.join(_number(v, 4) for v in origin)}) Å.",
             f"Values: min {_number(statistics['min'])}, max {_number(statistics['max'])}, "
             f"mean {_number(statistics['mean'])}, std {_number(statistics['std'])}."]
    if suggested is not None:
        lines.append(f"Surface-area knee at {_number(levels[knee], 4)}; suggested contour {_number(suggested, 4)}, "
                     f"enclosing {_number(volume, 4)} Å³ (protein: about 1.21 Å³ per Da).")
        lines.append(f"Next: render_map_views({_shown(density)!r}, {float(f'{suggested:.4g}')}) to confirm by eye.")
    else:
        lines.append("No clear knee in the surface-area curve; look at contour_curve and choose by eye.")
    return _result(data_out, "\n".join(lines), images)


def _plot_contour_curve(output: Path, levels, areas, knee, suggested, title) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5), dpi=120)
    axis.plot(levels, areas, "o-", color="#2b5aa8", markersize=3)
    if knee is not None:
        axis.axvline(levels[knee], color="#c0392b", linestyle="--", label=f"knee {levels[knee]:.4g}")
    if suggested is not None:
        axis.axvline(suggested, color="#1e8449", label=f"suggested {suggested:.4g}")
    axis.set_xlabel("contour level")
    axis.set_ylabel("surface area (Å²)")
    axis.set_title(f"Surface area against contour: {title}")
    if knee is not None or suggested is not None:
        axis.legend()
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


def flip_map(map_path, output_path="", axis="z"):
    """Write a mirrored copy of a map (the other hand); the original stays unchanged.

    Ab initio maps have an arbitrary hand. Never mirror a model: fit the same model or
    homolog into both maps with the same settings and compare. The reflection is about
    the map's physical centre along `axis`; a `.reflection.json` with the matrix is
    written beside the copy.

    Returns: map_path (the flipped copy), source_map, axis, reflection_matrix, note.

    Example: `flipped = flip_map("map.mrc", "maps/map_flipped.mrc")`

    Args:
        map_path: Original MRC/MAP file.
        output_path: New path for the mirrored map; empty writes a new outputs/maps/<name>_flip<axis>.mrc.
        axis: Physical reflection axis: x, y, or z.
    """
    source = _path(map_path, must_exist=True)
    target = _fresh_file(output_path, f"outputs/maps/{_label(source)}_flip{axis}.mrc")
    _refuse_overwrite([target, target.with_suffix(".reflection.json")], [source])
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = flip_map_copy(source, target, axis)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    target.with_suffix(".reflection.json").write_text(json.dumps(result, indent=2))
    return _result(result, f"Wrote the mirrored map {_shown(target)} (reflected along {axis}). "
                           "Next: fit the same model into both maps with identical settings.")


def render_map_views(map_path, contour, lower=0.0, higher=0.0, output_dir=""):
    """Draw contour-check views of a map at the chosen level and one lower and one higher.

    Each row shows three orthogonal projections of the map thresholded at that level and
    a central slice with the contour line, plus connected-component counts and the share
    of the largest component. Use it to confirm that all macromolecular density is
    enclosed and continuous and how much isolated noise remains. Rendering uses numpy and
    matplotlib, not OpenGL.

    Returns: map_path, levels, selected, image, component_stats (per level: components,
    largest_fraction, voxels_above).

    Example: `render_map_views("map.mrc", 0.012)`

    Args:
        map_path: MRC/MAP file.
        contour: Chosen contour level.
        lower: Lower comparison level; 0 uses 80% of the chosen level.
        higher: Higher comparison level; 0 uses 120% of the chosen level.
        output_dir: Directory for the PNG and statistics; empty uses a new outputs/contour_views/<map>.
    """
    density = _path(map_path, must_exist=True)
    contour = float(contour)
    if not math.isfinite(contour):
        raise ToolError("The contour must be a finite number.")
    levels = [float(lower) or contour * 0.8, contour, float(higher) or contour * 1.2]
    if not all(math.isfinite(level) for level in levels):
        raise ToolError("Contour levels must be finite.")
    destination = _fresh_dir(output_dir, f"outputs/contour_views/{_label(density)}")
    output = destination / f"contour_views_{contour:g}.png"
    _refuse_overwrite([output, output.with_suffix(".json")], [density])
    data, origin, step = read_mrc(density)
    stats = map_views.contour_views(data, origin, step, levels, output, title=density.name)
    metadata = {"map_path": str(density), "levels": levels, "selected": contour, "image": str(output),
                "component_stats": stats}
    (destination / f"contour_views_{contour:g}.json").write_text(json.dumps(metadata, indent=2))
    counts = ", ".join(f"{_number(level, 4)}: {s['components']} components, largest {s['largest_fraction']:.0%}"
                       for level, s in zip(levels, stats))
    return _result(metadata, f"Contour views of {_shown(density)} in {_shown(output)}.\n{counts}", [output])


# ---------------------------------------------------------------- ChimeraX, PyMOL, and PATH set-up
def _interactive_bash_launcher(path: Path) -> bool:
    """Interactive Bash wrappers can stop the agent's process group in tmux."""
    try:
        with path.open("rb") as handle:
            shebang = handle.readline(256)
    except OSError:
        return False
    if not shebang.startswith(b"#!") or b"bash" not in shebang:
        return False
    return any(flag.startswith(b"-") and not flag.startswith(b"--") and b"i" in flag[1:]
               for flag in shebang.split()[1:])


def _pymol_thread_arguments() -> list[str]:
    """Cap PyMOL threads; by default it starts one per CPU core.

    Several concurrent agents each rendering with every core oversubscribe the node.
    CRYOPILOT_PYMOL_THREADS overrides the default of 4.
    """
    try:
        threads = int(os.environ.get("CRYOPILOT_PYMOL_THREADS", "4"))
    except ValueError:
        threads = 4
    return ["-d", f"set max_threads, {max(1, threads)}"]


def _validated_executable(candidate: str, program: str, variable: str) -> str:
    path = Path(candidate).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError(f"{program} executable is missing or not executable: {path}")
    if _interactive_bash_launcher(path):
        raise RuntimeError(f"{program} launcher {path} starts interactive Bash; use the module-provided "
                           f"executable or set {variable} to its path.")
    return str(path)


def _module_executable(script: str) -> list[str]:
    """Paths printed by a non-interactive module lookup, or [] when it fails."""
    try:
        result = process_group.run(["/bin/bash", "-lc", script], timeout=30, text=True,
                                   env=process_group.clean_environment())
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _pymol_executable() -> str:
    configured = os.environ.get("PYMOL_EXECUTABLE") or os.environ.get("PYMOL_EXE")
    if configured:
        return _validated_executable(configured, "PyMOL", "PYMOL_EXECUTABLE")
    candidate = shutil.which("pymol")
    if candidate and not _interactive_bash_launcher(Path(candidate).resolve()):
        return _validated_executable(candidate, "PyMOL", "PYMOL_EXECUTABLE")
    # Zebra's default /usr/local/bin/pymol invokes '#!/bin/bash -i'. Resolve the
    # module's non-interactive executable without running that wrapper.
    paths = _module_executable('module load pymol >/dev/null 2>&1 && printf "%s\\n" "${PYMOL_EXE:-$(command -v pymol)}"')
    if paths:
        return _validated_executable(paths[-1], "PyMOL", "PYMOL_EXECUTABLE")
    raise RuntimeError("A noninteractive PyMOL executable is required. Load its module or set "
                       "PYMOL_EXECUTABLE to the module-provided path.")


def _chimerax_executable() -> str:
    configured = os.environ.get("CHIMERAX_EXECUTABLE")
    if configured:
        return _validated_executable(configured, "ChimeraX", "CHIMERAX_EXECUTABLE")
    for name in ("chimerax", "ChimeraX"):
        candidate = shutil.which(name)
        if candidate and not _interactive_bash_launcher(Path(candidate).resolve()):
            return _validated_executable(candidate, "ChimeraX", "CHIMERAX_EXECUTABLE")
    apps = sorted(Path("/Applications").glob("ChimeraX*.app/Contents/MacOS/ChimeraX"))
    if apps:
        return _validated_executable(str(apps[-1]), "ChimeraX", "CHIMERAX_EXECUTABLE")
    # On Zebra the default /usr/local/bin/chimerax is a '#!/bin/bash -i' wrapper.
    paths = _module_executable("module load chimerax >/dev/null 2>&1 && command -v chimerax")
    if paths:
        return _validated_executable(paths[-1], "ChimeraX", "CHIMERAX_EXECUTABLE")
    raise RuntimeError("ChimeraX is required for model-density simulation and Q-score calculation. "
                       "Load its module or set CHIMERAX_EXECUTABLE to the noninteractive binary.")


_LAUNCHER_DIRECTORY: Path | None = None
_LAUNCHER_LOCK = threading.Lock()


def _noninteractive_launcher_directory() -> Path:
    """A PATH directory whose pymol and chimerax skip interactive wrappers.

    Agent commands call bare 'pymol' or 'chimerax'. The wrapper scripts here exec the
    resolved non-interactive executables; the module bin directories are not put on PATH
    because they also contain their own 'python'.
    """
    global _LAUNCHER_DIRECTORY
    with _LAUNCHER_LOCK:
        if _LAUNCHER_DIRECTORY is None:
            _LAUNCHER_DIRECTORY = _write_launchers()
        return _LAUNCHER_DIRECTORY


def _write_launchers() -> Path:
    directory = Path(tempfile.mkdtemp(prefix="cryopilot_launchers_"))
    atexit.register(shutil.rmtree, directory, True)
    for names, resolve, arguments in ((("pymol",), _pymol_executable, _pymol_thread_arguments()),
                                      (("chimerax", "ChimeraX"), _chimerax_executable, [])):
        try:
            executable = resolve()
        except RuntimeError:
            continue
        command = shlex.join([executable, *arguments])
        for name in names:
            launcher = directory / name
            launcher.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
            launcher.chmod(0o755)
    return directory


def _program_directories() -> list[str]:
    """Phenix and Rosetta bin directories, so agent commands can run any of their programs."""
    found = []
    for variable, fallback in (("PHENIX_BIN", refinement.ZEBRA_PHENIX_BIN), ("ROSETTA_BIN", refinement.ZEBRA_ROSETTA_BIN)):
        directory = os.environ.get(variable) or fallback
        if directory and Path(directory).is_dir():
            found.append(directory)
    return found


def _bash_tool_environment() -> dict[str, str]:
    environment = process_group.clean_environment()
    launchers = _noninteractive_launcher_directory()
    extra = ([str(launchers)] if any(launchers.iterdir()) else []) + _program_directories()
    if extra:
        environment["PATH"] = os.pathsep.join([*extra, environment.get("PATH", os.defpath)])
    if Path(refinement.ZEBRA_ROSETTA_DB).is_dir():
        environment.setdefault("ROSETTA3_DB", refinement.ZEBRA_ROSETTA_DB)
    return environment


def _run_chimerax_support(config):
    config = dict(config)
    for name in ("model_path", "map_path", "output_path"):
        if name in config:
            config[name] = str(_path(config[name]))
    with tempfile.TemporaryDirectory(prefix="chimerax_", dir=Path(config["output_path"]).parent) as temporary:
        config = dict(config, result_path=str(Path(temporary) / "result.json"))
        (Path(temporary) / "config.json").write_text(json.dumps(config))
        # Some cluster launchers forward arguments with unquoted $*, splitting ChimeraX's
        # combined "script.py config.json" argument. Use a local script basename with no
        # arguments; even workspace paths with spaces stay off argv.
        script_path = Path(temporary) / "chimerax_support.py"
        shutil.copyfile(SUPPORT_SCRIPT, script_path)
        completed = process_group.run([_chimerax_executable(), "--nogui", "--exit", "--script", script_path.name],
                                      cwd=temporary, timeout=1800, text=True, env=process_group.clean_environment())
        result_path = Path(config["result_path"])
        if completed.returncode or not result_path.exists():
            reason = f"exit code {completed.returncode}" if completed.returncode else "no result file"
            raise RuntimeError(f"ChimeraX support failed ({reason}): " + _trim(completed.stdout + completed.stderr))
        result = json.loads(result_path.read_text())
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "ChimeraX support failed."))
        return result


def _simulate_model_map(model, output, resolution):
    return _run_chimerax_support({"operation": "simulate", "model_path": str(model),
                                 "output_path": str(output), "resolution": resolution})


# ---------------------------------------------------------------- fitting and the map hand
def search_pdb_homologs(protein_fasta_path, output_dir="", identity_cutoff=0.3, max_hits=5):
    """Search experimental PDB structures for each unique protein sequence of the assembly.

    Returns sequence identity, aligned query coverage, alignment evidence, and copy counts,
    and saves a report. Related structures are evidence (map hand, domain arrangement,
    plausibility); their coordinates must not be copied into the model. An API failure
    is not a no-homolog result. Only the experimental PDB is searched.

    Returns: queries (per unique sequence: headers, copies, length, status, hits with
    entity_id, pdb_id, identity, query_coverage, evalue), record_count,
    unique_sequences, total_sequence_length, report_path.

    Example: `hits = search_pdb_homologs("protein.fasta")`

    Args:
        protein_fasta_path: Protein FASTA of the complete assembly.
        output_dir: Directory for the search report; empty uses a new folder under outputs/pdb_search.
        identity_cutoff: Minimum sequence identity, a fraction from 0 to 1.
        max_hits: Hits kept per unique sequence, 1..20.
    """
    fasta = _path(protein_fasta_path, must_exist=True)
    destination = _fresh_dir(output_dir, "outputs/pdb_search")
    _progress(f"PDB: searching homologs of {fasta.name}")
    result = search_homologs(fasta, destination, identity_cutoff=float(identity_cutoff), max_hits=int(max_hits))
    lines = [f"Searched {result['unique_sequences']} unique sequence(s) ({result['record_count']} records); "
             f"report {_shown(result['report_path'])}."]
    for query in result["queries"]:
        best = query["hits"][0] if query["hits"] else None
        top = (f"best {best['entity_id']} identity {best['identity']:.2f}, coverage {best['query_coverage']:.2f}"
               if best else "no hits")
        lines.append(f"- {query['headers'][0][:40]} ({query['copies']} copies, {query['length']} aa): "
                     f"{len(query['hits'])} hits, {top}")
    lines.append("Next: download_pdb_homolog(entity_id) for a suitable hit.")
    return _result(result, "\n".join(lines[:12]))


def download_pdb_homolog(entity_id, output_dir=""):
    """Download one resolved protein copy of a PDB search hit as mmCIF.

    Returns: entity_id, label_asym_id, model_path, resolved_residues, source_url, metadata.

    Example: `homolog = download_pdb_homolog("1ABC_1"); print(homolog["model_path"])`

    Args:
        entity_id: Polymer entity identifier from search_pdb_homologs, such as 1ABC_1.
        output_dir: Directory for the model and its provenance; empty uses a new outputs/pdb_reference/<entity_id>.
    """
    entity = str(entity_id).strip()
    destination = _fresh_dir(output_dir, f"outputs/pdb_reference/{re.sub(r'[^A-Za-z0-9_]', '_', entity)}")
    _progress(f"PDB: downloading {entity}")
    try:
        result = download_homolog(entity, destination)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return _result(result, f"Downloaded {result['entity_id']} chain {result['label_asym_id']} "
                           f"({result['resolved_residues']} residues) to {_shown(result['model_path'])}.")


def align_model_to_map(model_path, map_path, resolution, contour, output_dir="", candidate_index=1,
                       grid_spacing=2.0, angular_step=30.0, top_n=10, bandwidth=4.0, cores=2):
    """Rigidly fit one candidate into a map with VESPER and a simulated model map.

    Returns fitted mmCIF coordinates in map space, a proper rotation and translation (the
    model's chirality never changes), DOT scores, and alternative placements. ChimeraX
    simulates the model map; VESPER searches the placement. When comparing the two map
    hands, fit with the same settings into both; the best placement's DOT score and
    Z-score in each hand, with the overlays, are the evidence about the hand from a
    related structure. Inspect alternative placements when the best one looks wrong, and
    reduce grid_spacing to 1 for a closer search. ChimeraX fitmap (from sh,
    `chimerax --nogui --offscreen --exit script.cxc`) refines a model that is already
    roughly placed.

    Returns: aligned_model, dot_score, placements (rank, dot_score, zscore, model_path,
    rotation_translation_matrix; rank 0 is the best placement), settings, candidate_index, source_model, map_path,
    result_path.

    Example: `fit = align_model_to_map("homolog.cif", "map.mrc", 3.2, 0.012, "fits/original")`

    Args:
        model_path: PDB/mmCIF file, possibly with several candidate models.
        map_path: Target MRC/MAP.
        resolution: Map resolution in Å for the simulated model map.
        contour: Map level enclosing the molecule.
        output_dir: Directory for the fitted model and metadata; empty uses a new outputs/alignment/<model>__<map>_c<n>.
        candidate_index: 1-based candidate to fit, never the ensemble as a whole.
        grid_spacing: VESPER translation sampling in Å, 0.5..10.
        angular_step: Global angular sampling in degrees, 5..90; top placements are refined in 2-degree steps.
        top_n: Distinct placements to keep, 1..20.
        bandwidth: VESPER Gaussian bandwidth; use the same value for both hands.
        cores: CPU threads, 1..32, used when VESPER runs without a GPU.
    """
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    destination = _fresh_dir(output_dir, f"outputs/alignment/{_pair(model, density)}_c{int(candidate_index)}")
    _progress(f"VESPER: fitting {model.name} into {density.name}")
    try:
        result = vesper_align.align(model, density, destination, resolution=float(resolution), contour=float(contour),
                                    candidate_index=int(candidate_index), grid_spacing=float(grid_spacing),
                                    angular_step=float(angular_step), top_n=int(top_n), bandwidth=float(bandwidth),
                                    cores=int(cores), simulate=_simulate_model_map)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    placements = result["placements"]
    best = placements[0]
    second = f"; next placement DOT {_number(placements[1]['dot_score'], 4)}" if len(placements) > 1 else ""
    return _result(result, f"Fitted candidate {result['candidate_index']} of {model.name} into {density.name}: "
                           f"DOT {_number(best['dot_score'], 4)}, Z-score {_number(best['zscore'], 3)}{second}.\n"
                           f"Fitted model: {_shown(result['aligned_model'])}. "
                           "Next: render_map_model on it to check the placement.")


def compare_map_hands(original_scores_path, flipped_scores_path, output_path="", window=19):
    """Compare the same model's DAQ in the two map hands on exactly matched residues.

    Both tables come from run_daq on the same candidate fitted into each map with the same
    settings. Reports the mean of the centred `window`-residue AA DAQ over the residues
    scored in both hands, and the coverage; a paired CSV is saved beside the JSON report.
    It reports the evidence; deciding the hand is yours. Weigh the size of the difference,
    the coverage, and the overlays.

    Returns: original_mean, flipped_mean, delta_flipped_minus_original, flipped_higher,
    coverage (total, original_scored, flipped_scored, matched, excluded_from_both_means),
    metric, paired_scores, report_path.

    Example: `compare_map_hands(daq_original["scoreTable"], daq_flipped["scoreTable"])`

    Args:
        original_scores_path: DAQ table (run_daq's scoreTable) of the model fitted into one map hand.
        flipped_scores_path: DAQ table of the same model fitted into the other hand.
        output_path: JSON report; empty writes a new outputs/hand_comparison/<dir1>__vs__<dir2>.json.
        window: Residue window for the AA DAQ running mean (1 gives single-residue scores).
    """
    original = _path(original_scores_path, must_exist=True)
    flipped = _path(flipped_scores_path, must_exist=True)
    output = _fresh_file(output_path, f"outputs/hand_comparison/{_label(original.parent, 2)}__vs__{_label(flipped.parent, 2)}.json")
    _refuse_overwrite([output, output.with_suffix(".csv")], [original, flipped])
    try:
        result = compare_scores(original, flipped, output, int(window))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    coverage = result["coverage"]
    return _result(result, f"{result['metric']}: original {result['original_mean']:.3f}, flipped "
                           f"{result['flipped_mean']:.3f}, delta {result['delta_flipped_minus_original']:+.3f} "
                           f"over {coverage['matched']} of {coverage['total']} matched residues.\n"
                           f"Report: {_shown(result['report_path'])}.")


# ---------------------------------------------------------------- scoring
def run_daq(model_path, map_path, output_dir="", contour=0.0, batch_size=0, backend="auto", half_window=0,
            candidate_index=0):
    """Score a model against a map with DAQ, per residue and per candidate; shows the score plots.

    DAQ resamples the map to 1 Å and scores every grid point at or above half the
    contour (no stride, no random subsampling), so repeated runs give the same scores.
    The CSV columns aa, ca, ss, and total are raw residue scores; smoothing goes to the
    *_smoothed columns only. Base decisions on the 19-residue mean AA DAQ
    (compare_map_hands, compare_daq_stages, and residue_support compute it). Unscored
    residues stay empty in the table and have zero occupancy in the annotated models;
    DAQ leaves residues far from density unscored. SS is a C-alpha heuristic, not DSSP;
    total is an arithmetic average. Candidates are scored separately, never pooled.
    Look at model-density overlays as well as scores.

    Returns: candidates (per candidate: candidate_index, summary with aa/ca/ss/total
    count, finite, min, max, mean; coverage; scoreTable; scorePlot; scoredPdbs;
    scoredCifs), model_path, map_path, output_dir, and for one candidate also
    scoreTable, scorePlot, scoredPdbs, and summary.

    Example: `daq = run_daq("fits/aligned_model.cif", "map.mrc", contour=0.012)`

    Args:
        model_path: PDB or mmCIF model.
        map_path: MRC/MAP map in the same frame.
        output_dir: Directory for the DAQ outputs; empty uses a new outputs/daq/<model>__<map>.
        contour: Map level DAQ treats as density; use the level that encloses the molecule and keep it fixed when comparing versions.
        batch_size: ONNX batch size; 0 chooses automatically.
        backend: auto, cpu, cuda, tensorrt, directml, mlx, or mlx-cpu.
        half_window: Optional smoothing half-window for the *_smoothed columns; raw scores are always kept.
        candidate_index: 1-based candidate to score; 0 scores every candidate separately.
    """
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    contour = float(contour)
    if int(candidate_index) < 0 or int(half_window) < 0 or not math.isfinite(contour):
        raise ToolError("Invalid candidate index, smoothing window, or contour.")
    destination = _fresh_dir(output_dir, f"outputs/daq/{_pair(model, density)}")
    command = [
        sys.executable,
        str(DAQ_SCRIPT),
        "--model", str(model),
        "--map", str(density),
        "--output-dir", str(destination),
        "--contour", str(contour),
        "--stride",
        "1",
        "--max-points",
        "0",
        "--batch-size", str(max(0, int(batch_size))),
        "--backend", str(backend),
        "--half-window", str(int(half_window)),
        "--candidate-index", str(int(candidate_index)),
        "--model-path", str(CODE_ROOT / "models" / "Multimodel.onnx"),
    ]
    _progress(f"DAQ: scoring {model.name} against {density.name}")
    completed = process_group.run(command, cwd=destination, timeout=3600, text=True,
                                  env=process_group.clean_environment())
    json_line = next((line for line in reversed((completed.stdout or "").splitlines()) if line.lstrip().startswith("{")), None)
    if json_line is None:
        raise ToolError(_trim(f"DAQ failed (exit code {completed.returncode}).\n{completed.stdout}\n{completed.stderr}", 4000))
    result = json.loads(json_line)
    if not result.get("ok"):
        raise ToolError(f"DAQ failed: {result.get('error', 'no reason given')}")
    result.update({"model_path": str(model), "map_path": str(density), "output_dir": str(destination)})
    candidates = result.get("candidates") or []
    lines = []
    for candidate in candidates[:8]:
        aa = candidate["summary"]["aa"]
        coverage = candidate.get("coverage") or {}
        lines.append(f"Candidate {candidate['candidate_index']}: mean raw AA DAQ {_number(aa.get('mean'))}, "
                     f"{coverage.get('scored', aa.get('finite'))} of {coverage.get('total', aa.get('count'))} residues scored; "
                     f"table {_shown(candidate['scoreTable'])}")
    if len(candidates) > 8:
        lines.append(f"... {len(candidates) - 8} more candidates")
    lines.append("Next: residue_support(..., daq_scores_path=<table>) for per-residue evidence.")
    # Show at most five plots; the rest stay on disk.
    images = [_path(candidate["scorePlot"], must_exist=True) for candidate in candidates[:5] if candidate.get("scorePlot")]
    return _result(result, "\n".join(lines), images)


def run_qscore(model_path, map_path, output_dir=""):
    """Calculate ChimeraX Q-scores for one model fitted into a map.

    Q-score measures how resolvable each atom is in the map; use it to judge local fit,
    alongside DAQ and the overlays. Saves per-atom raw scores (missing coverage stays
    empty) and the settings.

    Returns: mean_qscore, scored_atoms, score_table, settings, model_path, map_path.

    Example: `q = run_qscore("final_model.cif", "map.mrc")`

    Args:
        model_path: One fitted candidate, in map coordinates.
        map_path: The map it was fitted into.
        output_dir: Directory for this model and map; empty uses a new outputs/qscore/<model>__<map>.
    """
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    _single_model(model, "score")
    destination = _fresh_dir(output_dir, f"outputs/qscore/{_pair(model, density)}")
    output = destination / "qscores.csv"
    _refuse_overwrite([output, output.with_suffix(".metadata.json"), destination / "qscore_result.json"],
                      [model, density])
    _progress(f"ChimeraX: Q-scores of {model.name}")
    with tempfile.TemporaryDirectory(prefix="qscore_", dir=destination) as temporary:
        staged = Path(temporary) / "qscores.csv"
        result = _run_chimerax_support({"operation": "qscore", "model_path": str(model),
                                       "map_path": str(density), "output_path": str(staged)})
        shutil.copyfile(staged, output)
    result.update({"score_table": str(output), "map_path": str(density), "model_path": str(model)})
    output.with_suffix(".metadata.json").write_text(json.dumps(dict(result, metric_type="qscore"), indent=2))
    (destination / "qscore_result.json").write_text(json.dumps(result, indent=2))
    return _result(result, f"Mean Q-score {_number(result.get('mean_qscore'))} over {result.get('scored_atoms')} "
                           f"scored atoms of {model.name}; table {_shown(output)}.")


def residue_support(model_path, map_path, contour, output_path="", daq_scores_path="", candidate_index=1, window=19):
    """Per-residue evidence of density support, for deciding what to rebuild, refine, or remove.

    For every residue: the fraction of its atoms above the contour, the mean map value at
    its atoms relative to the contour, the raw AA DAQ and its centred running mean
    (daq_aa_mean_19 for the default window, when a DAQ table is given), and the Cα-Cα gap
    to the previous residue (chain breaks or implausible links). The summary lists runs
    of residues outside the density and runs with low DAQ. It changes nothing. DAQ leaves
    residues far from density unscored, so check the density columns for them. Pass the
    table to find_regions to list candidate regions.

    Returns: table (the CSV), residues, residues_mostly_outside_density, daq_unscored,
    chain_breaks, runs_outside_density, runs_with_daq_aa_mean_<window>_below_minus_0.5,
    model_path, map_path, contour.

    Example: `support = residue_support("model.cif", "map.mrc", 0.012, daq_scores_path=daq["scoreTable"])`

    Args:
        model_path: Single-candidate model in the frame of the map.
        map_path: Map the model was built into.
        contour: Level you treat as the molecular envelope.
        output_path: CSV path (a .json summary is written beside it); empty uses a new outputs/support/<model>__<map>.csv.
        daq_scores_path: Optional daq_scores.csv for this model.
        candidate_index: Candidate rows to use from the DAQ table.
        window: Residue window for the DAQ running mean.
    """
    contour = float(contour)
    if not math.isfinite(contour) or contour == 0:
        raise ToolError("Give a finite, nonzero contour.")
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    output = _fresh_file(output_path, f"outputs/support/{_pair(model, density)}.csv")
    if output.suffix.lower() != ".csv":
        raise ToolError("output_path must end in .csv (a .json summary is written beside it).")
    scores = _optional_path(daq_scores_path)
    _refuse_overwrite([output, output.with_suffix(".json")], [model, density, scores])
    try:
        result = refinement.residue_support(model, density, contour, output, scores, int(candidate_index), int(window))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    low = result.get(f"runs_with_daq_aa_mean_{int(window)}_below_minus_0.5")
    lines = [f"{result['residues']} residues; {result['residues_mostly_outside_density']} mostly outside the density "
             f"at {_number(contour, 4)}; {len(result['chain_breaks'])} chain breaks or long links.",
             f"{len(result['runs_outside_density'])} runs of 3 or more residues outside the density"
             + (f"; {len(low)} runs with low {window}-residue mean AA DAQ" if low is not None else "")
             + (f"; {result['daq_unscored']} residues unscored by DAQ." if result.get("daq_unscored") is not None else "."),
             f"Table: {_shown(output)}. Next: find_regions({_shown(output)!r}, 'fraction_above_contour < 0.5').",
             ]
    return _result(result, "\n".join(lines))


def validate_model_phenix(model_path, map_path, resolution, output_dir=""):
    """Map-model correlation (phenix.map_correlations) and geometry (phenix.molprobity) for one model.

    Reports CC_mask, CC_box, CC_volume, CC_peaks, MolProbity score, clashscore,
    Ramachandran outliers and favoured, rotamer outliers, and C-beta deviations. Other
    validation programs (phenix.validation_cryoem, phenix.mtriage for the model-map FSC,
    phenix.emringer, phenix.cablam) run from sh.

    Returns: CC_mask, CC_box, CC_volume, CC_peaks, molprobity_score, clashscore,
    ramachandran_outliers_pct, ramachandran_favored_pct, rotamer_outliers_pct,
    cbeta_deviations, model_path, map_path, resolution, and errors when a program failed.

    Example: `v = validate_model_phenix("final_model.cif", "map.mrc", 3.2, "final/validation")`

    Args:
        model_path: Single-candidate model.
        map_path: Map in the frame of the model.
        resolution: Map resolution in Å.
        output_dir: Directory for the logs and validation.json; empty uses a new outputs/validation/<model>__<map>.
    """
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    resolution = float(resolution)
    if not 0.5 <= resolution <= 20:
        raise ToolError("Resolution must be 0.5..20 Å.")
    destination = _fresh_dir(output_dir, f"outputs/validation/{_pair(model, density)}")
    _progress(f"Phenix: validating {model.name}")
    result = refinement.validate_phenix(model, density, resolution, destination)
    keys = (("CC_mask", "CC_mask"), ("CC_box", "CC_box"), ("molprobity_score", "MolProbity"),
            ("clashscore", "clashscore"), ("ramachandran_favored_pct", "Rama favoured %"),
            ("ramachandran_outliers_pct", "Rama outliers %"), ("rotamer_outliers_pct", "rotamer outliers %"),
            ("cbeta_deviations", "C-beta deviations"))
    values = ", ".join(f"{label} {_number(result[key], 4)}" for key, label in keys if key in result)
    lines = [f"{model.name}: {values or 'no metrics parsed'}.", f"Logs in {_shown(destination)}."]
    if result.get("errors"):
        lines.append("Errors: " + " | ".join(error[:200] for error in result["errors"]))
    return _result(result, "\n".join(lines))


def compare_daq_stages(before_scores_path, after_scores_path, output_path="", window=19):
    """Compare two versions of one model by AA DAQ on the residues scored in both.

    Both tables must come from run_daq against the same map with the same settings.
    Residue sets may differ (for example after trimming); only residues scored in both
    are used. Reports the windowed-mean and raw means and the coverage.

    Returns: before_mean, after_mean, delta_after_minus_before, raw_before_mean,
    raw_after_mean, coverage (before_residues, after_residues, matched), metric, report_path.

    Example: `compare_daq_stages(daq_before["scoreTable"], daq_after["scoreTable"])`

    Args:
        before_scores_path: daq_scores.csv of the earlier version.
        after_scores_path: daq_scores.csv of the later version.
        output_path: JSON report; empty writes a new outputs/stage_comparison/<dir1>__vs__<dir2>.json.
        window: Residue window for the running mean (1 gives single-residue scores).
    """
    before = _path(before_scores_path, must_exist=True)
    after = _path(after_scores_path, must_exist=True)
    output = _fresh_file(output_path, f"outputs/stage_comparison/{_label(before.parent, 2)}__vs__{_label(after.parent, 2)}.json")
    _refuse_overwrite([output, output.with_suffix(".csv")], [before, after])
    try:
        result = compare_stage_scores(before, after, output, int(window))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return _result(result, f"{result['metric']}: before {result['before_mean']:.3f}, after {result['after_mean']:.3f}, "
                           f"delta {result['delta_after_minus_before']:+.3f} over {result['coverage']['matched']} "
                           f"matched residues (raw {result['raw_before_mean']:.3f} -> {result['raw_after_mean']:.3f}).")


# ---------------------------------------------------------------- changing a model
def _parse_region(text: str) -> tuple[str, tuple[int, str], tuple[int, str]]:
    """'A:12-40' -> ('A', (12, ''), (40, '')); the grammar is map_views.parse_region's."""
    try:
        return map_views.parse_region(text)
    except ValueError as exc:
        raise ToolError(str(exc)) from None


def _residue_key(residue) -> tuple[int, str]:
    return residue.seqid.num, residue.seqid.icode.strip().upper()


def _is_polymer(residue) -> bool:
    import gemmi

    if residue.entity_type == gemmi.EntityType.Polymer:
        return True
    if residue.entity_type != gemmi.EntityType.Unknown:
        return False
    info = gemmi.find_tabulated_residue(residue.name)
    return bool(info and (info.is_amino_acid() or info.is_nucleic_acid()))


def trim_regions(model_path, output_path, regions, reason=""):
    """Remove exactly the given residues from a model and write a new file.

    `regions` is a list of "CHAIN:START-END" or "CHAIN:RESNUM" strings, with the chain
    named as in the file, for example ["A:1-12", "B:240", "C:-3--1", "A:52A",
    "H:100-100C"]. Residues are ordered by number, then insertion code, with no code
    first (52, 52A, 52B, 53); a region covers START to END in that order, both included.
    A number without an insertion code means the residue without one: "A:50-52" keeps
    52A, and "A:52-52B" removes 52, 52A, and 52B. The regions find_regions returns
    remove exactly the residues of its runs. A region that matches no residue is an
    error, and so is writing over the input. Decide what to remove from the evidence
    (residue_support, DAQ, Q-score, overlays; find_regions lists candidates) and record
    why. A `.trim.json` record is written beside the output.

    Returns: removed (per region: region, residues), removed_residues, total_residues
    (all residues, waters and ligands included), polymer_residues, polymer_removed,
    fraction_of_polymer_removed, fraction_removed, reason, output_path.

    Example: `trim_regions("model.cif", "model_trimmed.cif", ["A:1-12", "B:240-252"], reason="no density")`

    Args:
        model_path: Single-candidate input model (PDB or mmCIF).
        output_path: New .cif or .pdb path; never the input.
        regions: List of region strings as above.
        reason: Why these residues go; recorded in the result and the .trim.json.
    """
    import gemmi

    model = _path(model_path, must_exist=True)
    output = _path(output_path)
    if output == model or _same_file(output, model):
        raise ToolError("Write the trimmed model to a new file; the input stays unchanged.")
    _refuse_overwrite([output.with_suffix(".trim.json")], [model])
    if isinstance(regions, str) or not isinstance(regions, (list, tuple)) or not regions:
        raise ToolError('regions must be a non-empty list such as ["A:1-12", "B:240"].')
    parsed = [(str(region).strip(), *_parse_region(region)) for region in regions]
    structure = gemmi.read_structure(str(model))
    if len(structure) != 1:
        raise ToolError(f"{_shown(model)} has several models; trim one candidate at a time.")
    structure.setup_entities()
    first = structure[0]
    chains = [chain.name for chain in first]
    total = sum(len(chain) for chain in first)
    polymer = {(chain.name, index) for chain in first for index, residue in enumerate(chain) if _is_polymer(residue)}
    doomed: dict[str, set[int]] = {}
    removed = []
    for text, chain_name, start, end in parsed:
        matches = []
        for chain in first:
            if chain.name != chain_name:
                continue
            for index, residue in enumerate(chain):
                if start <= _residue_key(residue) <= end:
                    matches.append(index)
        if not matches:
            where = f"chain {chain_name!r}" if chain_name in chains else f"no chain {chain_name!r} (chains: {', '.join(chains)})"
            raise ToolError(f"Region {text!r} matches no residue in {where}.")
        doomed.setdefault(chain_name, set()).update(matches)
        removed.append({"region": text, "residues": len(matches)})
    for chain in first:
        for index in sorted(doomed.get(chain.name, ()), reverse=True):
            del chain[index]
    structure.remove_empty_chains()
    count = sum(len(indices) for indices in doomed.values())
    polymer_removed = sum((name, index) in polymer for name, indices in doomed.items() for index in indices)
    output.parent.mkdir(parents=True, exist_ok=True)
    structure.setup_entities()
    if output.suffix.lower() in (".pdb", ".ent"):
        structure.write_pdb(str(output))
    else:
        structure.make_mmcif_document().write_file(str(output))
    result = {"model_path": str(model), "output_path": str(output), "removed": removed, "removed_residues": count,
              "total_residues": total, "fraction_removed": round(count / total, 4) if total else 0.0,
              "polymer_residues": len(polymer), "polymer_removed": polymer_removed,
              "fraction_of_polymer_removed": round(polymer_removed / len(polymer), 4) if polymer else 0.0,
              "reason": str(reason)}
    output.with_suffix(".trim.json").write_text(json.dumps(result, indent=2))
    regions_text = ", ".join(entry["region"] for entry in removed[:8]) + (" ..." if len(removed) > 8 else "")
    other = f" and {count - polymer_removed} other residues" if count > polymer_removed else ""
    share = f" ({polymer_removed / len(polymer):.1%})" if polymer else ""
    return _result(result, f"Removed {polymer_removed} of {len(polymer)} polymer residues{share}{other} in "
                           f"{len(removed)} regions ({regions_text}); wrote {_shown(output)}."
                           + (f" Reason: {reason}" if reason else ""))


# Comparisons and boolean operators allowed in find_regions expressions.
_COMPARISONS = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
                ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def _cell(text: str):
    """A table cell as a number, a boolean, text, or None when empty."""
    value = str(text).strip() if text is not None else ""
    if value == "" or value.lower() in ("nan", "none", "null"):
        return None
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    try:
        return float(value)
    except ValueError:
        return value


def _compile_condition(where: str, columns: list[str]):
    """Turn `where` into a function row -> True, False, or None (unknown).

    Allowed: column names, numbers, quoted text, True/False, comparisons, and, or, not,
    and parentheses. An empty cell makes its comparison unknown; unknown never matches.
    """
    text = str(where).strip()
    if len(text) > 1000:
        raise ToolError("The condition is too long; keep it to a few comparisons.")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Cannot read the condition {where!r}: {exc.msg}.") from None
    except (RecursionError, MemoryError):
        raise ToolError("The condition is nested too deeply.") from None
    used: list[str] = []

    def build(node):
        if isinstance(node, ast.BoolOp):
            parts = [build(value) for value in node.values]
            if isinstance(node.op, ast.And):
                def both(row):
                    values = [part(row) for part in parts]
                    return False if False in values else (None if None in values else True)
                return both

            def either(row):
                values = [part(row) for part in parts]
                return True if True in values else (None if None in values else False)
            return either
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = build(node.operand)
            return lambda row: None if inner(row) is None else not inner(row)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
                and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
            value = -node.operand.value
            return lambda row: value
        if isinstance(node, ast.Compare):
            terms = [build(node.left)] + [build(comparator) for comparator in node.comparators]
            operators = []
            for operator in node.ops:
                if type(operator) not in _COMPARISONS:
                    raise ToolError(f"Only <, <=, >, >=, ==, and != are allowed in {where!r}.")
                operators.append(_COMPARISONS[type(operator)])

            def compare(row):
                values = [term(row) for term in terms]
                if any(value is None for value in values):
                    return None
                for operator, left, right in zip(operators, values, values[1:]):
                    if isinstance(left, str) != isinstance(right, str):
                        raise ToolError(f"Cannot compare {left!r} with {right!r} in {where!r}.")
                    if not operator(left, right):
                        return False
                return True
            return compare
        if isinstance(node, ast.Name):
            if node.id in ("True", "False"):
                value = node.id == "True"
                return lambda row: value
            if node.id not in columns:
                raise ToolError(f"Unknown column {node.id!r} in {where!r}. Columns: {', '.join(columns)}.")
            used.append(node.id)
            name = node.id
            return lambda row: row[name]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            value = node.value
            return lambda row: value
        raise ToolError(f"{type(node).__name__} is not allowed in {where!r}; use column names, numbers, "
                        "comparisons, and, or, not, and parentheses.")

    try:
        condition = build(tree.body)
    except RecursionError:
        raise ToolError("The condition is nested too deeply.") from None
    return condition, list(dict.fromkeys(used))


# Identity columns stay text, so chain "1" is not the number 1.0.
_TEXT_COLUMNS = frozenset({"chain", "insertion_code", "residue_name", "atom"})


def _region_label(chain: str, first: dict, last: dict) -> str:
    start = f"{first['number']}{first['code']}"
    end = f"{last['number']}{last['code']}"
    return f"{chain}:{start}" if first is last else f"{chain}:{start}-{end}"


def _key(residue: dict) -> tuple[int, str]:
    return residue["number"], residue["code"].upper()


def _exact_labels(run: list[dict], chain_keys: list[tuple[int, str]]) -> list[str]:
    """Region strings that cover exactly the residues of `run` and nothing else.

    A region covers every residue of the chain whose (number, insertion code) lies
    between its bounds. When the table order puts another residue inside those bounds
    (insertion codes out of order), the run is split into smaller regions.
    """
    labels, start = [], 0
    while start < len(run):
        end = start
        while end + 1 < len(run):
            members = run[start:end + 2]
            low, high = _key(members[0]), _key(members[-1])
            inside = sorted(key for key in chain_keys if low <= key <= high)
            if inside != sorted(_key(residue) for residue in members):
                break
            end += 1
        labels.append(_region_label(run[start]["chain"], run[start], run[end]))
        start = end + 1
    return labels


def find_regions(support_csv, where, min_length=1, max_gap=0):
    """List runs of consecutive residues that meet a condition in a per-residue table.

    The table is a residue_support CSV or a DAQ score table (daq_scores.csv, one
    candidate). `where` is a short expression over its column names, for example
    "fraction_above_contour < 0.5", "daq_aa_mean_19 < -0.5 and fraction_above_contour < 0.6",
    or "aa < 0 and chain == 'B'". Allowed: column names, numbers, quoted text,
    comparisons, and, or, not, and parentheses. An empty cell never matches. Runs follow
    the table order within each chain; `max_gap` joins runs separated by at most that
    many residues that do not match, and `min_length` then drops shorter runs. The
    regions are strings for trim_regions and for render_map_model's `selection`: "A:9"
    is one residue and "A:50-52A" runs from 50 to 52A. Each region covers exactly the
    residues of its run (the matching ones and the gap residues `max_gap` allows): a
    bound without an insertion code is the residue without one, so "A:50-52" does not
    include 52A. The columns chain, insertion_code, and residue_name are text, so
    compare them with quoted values (chain == '1'). It writes nothing.

    Returns: regions (["A:3-5", "A:9", ...]), runs (per run: regions, chain, start, end,
    length, matching, and the mean of each column in the condition), matched_residues,
    residues_in_regions, table_residues, columns_used.

    Example: `found = find_regions(support["table"], "fraction_above_contour < 0.5", min_length=3)`

    Args:
        support_csv: Per-residue CSV with chain and residue_number columns.
        where: Condition over the column names.
        min_length: Shortest run to report, in residues.
        max_gap: Non-matching residues allowed inside a run.
    """
    table = _path(support_csv, must_exist=True)
    min_length, max_gap = int(min_length), int(max_gap)
    if min_length < 1 or max_gap < 0:
        raise ToolError("min_length must be at least 1 and max_gap at least 0.")
    with table.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    if not {"chain", "residue_number"} <= set(columns):
        raise ToolError(f"{_shown(table)} needs chain and residue_number columns; it has {', '.join(columns)}.")
    candidates = {row.get("candidate_index") for row in rows if row.get("candidate_index")}
    if len(candidates) > 1:
        raise ToolError(f"{_shown(table)} holds {len(candidates)} candidates; score one candidate "
                        "(run_daq with candidate_index) or use its residue_support table.")
    condition, used = _compile_condition(where, columns)
    residues = []
    for row in rows:
        values = {name: (str(row.get(name) or "").strip() if name in _TEXT_COLUMNS else _cell(row.get(name)))
                  for name in columns}
        try:
            number = int(str(row["residue_number"]).strip())
        except ValueError:
            continue
        residues.append({"chain": str(row["chain"]).strip(), "number": number,
                         "code": str(row.get("insertion_code") or "").strip(), "values": values,
                         "match": condition(values) is True})
    runs: list[list[dict]] = []
    current: list[dict] = []
    gap: list[dict] = []
    for residue in residues + [None]:
        same_chain = residue is not None and current and residue["chain"] == current[0]["chain"]
        if residue is not None and residue["match"]:
            if current and same_chain:
                current += gap + [residue]
            else:
                if current:
                    runs.append(current)
                current = [residue]
            gap = []
            continue
        if residue is not None and same_chain and len(gap) < max_gap:
            gap.append(residue)
            continue
        if current:
            runs.append(current)
        current, gap = [], []
    chain_keys: dict[str, list[tuple[int, str]]] = {}
    for residue in residues:
        chain_keys.setdefault(residue["chain"], []).append(_key(residue))
    report_runs, regions = [], []
    for run in runs:
        if len(run) < min_length:
            continue
        labels = _exact_labels(run, chain_keys[run[0]["chain"]])
        entry = {"regions": labels, "chain": run[0]["chain"], "start": f"{run[0]['number']}{run[0]['code']}",
                 "end": f"{run[-1]['number']}{run[-1]['code']}", "length": len(run),
                 "matching": sum(residue["match"] for residue in run)}
        for name in used:
            numbers = [residue["values"][name] for residue in run
                       if isinstance(residue["values"][name], (int, float)) and not isinstance(residue["values"][name], bool)]
            if numbers:
                entry[f"mean_{name}"] = round(sum(numbers) / len(numbers), 4)
        report_runs.append(entry)
        regions.extend(labels)
    result = {"table": str(table), "where": str(where), "min_length": min_length, "max_gap": max_gap,
              "regions": regions, "runs": report_runs,
              "matched_residues": sum(residue["match"] for residue in residues),
              "residues_in_regions": sum(entry["length"] for entry in report_runs),
              "table_residues": len(residues), "columns_used": used}
    shown = ", ".join(regions[:12]) + (f" ... ({len(regions) - 12} more)" if len(regions) > 12 else "")
    summary = (f"{len(regions)} regions, {result['residues_in_regions']} residues, where {where!r} "
               f"({result['matched_residues']} of {len(residues)} residues match): {shown or 'none'}.")
    if regions:
        summary += ("\nNext: look at them (render_map_model(model, map, contour, selection=found['regions'][0])), "
                    "decide, then trim_regions(...).")
    return _result(result, summary)


def edit_model(model_path, output_path, operations):
    """Edit a model with explicit operations and write a new file; the input never changes.

    `operations` is a list of dicts applied in order:
      {"op": "delete", "chain": "A0", "residues": "1-44"}   (no residues: the whole chain)
      {"op": "split", "chain": "A0", "after": 494, "new_chain": "A1"}
      {"op": "move_residues", "chain": "A1", "residues": "495-647", "to_chain": "B9"}
      {"op": "rename_chain", "chain": "B9", "to": "B1"}
    For anything else (merging candidates, renumbering, occupancies) write a short gemmi
    script, or run phenix.pdbtools with sh. Record why each edit was made.

    Returns: edited_model, operations (each with removed or moved counts), chains
    (residues per chain), residues, model_path.

    Example: `edit_model("model.cif", "model_chains.cif", [{"op": "rename_chain", "chain": "A0", "to": "A"}])`

    Args:
        model_path: Single-candidate input model.
        output_path: New .cif or .pdb path.
        operations: List of operation dicts as above.
    """
    if isinstance(operations, dict):
        operations = [operations]
    if not isinstance(operations, (list, tuple)) or not all(isinstance(item, dict) for item in operations):
        raise ToolError("operations must be a list of dicts such as [{'op': 'delete', 'chain': 'A', 'residues': '1-10'}].")
    model, output = _path(model_path, must_exist=True), _path(output_path)
    if output == model or _same_file(output, model):
        raise ToolError("Write the edited model to a new file; the input stays unchanged.")
    try:
        result = refinement.edit_model(model, output, [dict(item) for item in operations])
    except (ValueError, KeyError) as exc:
        raise ToolError(f"Edit failed: {exc}") from exc
    chains = ", ".join(f"{name} {count}" for name, count in list(result["chains"].items())[:12])
    return _result(result, f"Applied {len(result['operations'])} operations; wrote {_shown(output)} with "
                           f"{result['residues']} residues (chains: {chains}).")


def refine_phenix(model_path, map_path, resolution, output_dir="", run="", macro_cycles=5, nproc=4,
                  extra_parameters=None, label="rsr"):
    """Real-space refinement with phenix.real_space_refine, configured by you.

    `run` is a '+'-joined choice of minimization_global, rigid_body, local_grid_search,
    morphing, simulated_annealing, adp, occupancy, and nqh_flips (empty: the Phenix
    defaults, minimization_global+local_grid_search+adp+occupancy+nqh_flips).
    `extra_parameters` are PHIL assignments passed through unchanged, for example
    "secondary_structure.enabled=True", "ramachandran_plot_restraints.enabled=False",
    "reference_coordinate_restraints.enabled=True", "ncs_constraints=False", "weight=50",
    "rotamers.fit=all", "simulated_annealing=every_macro_cycle", or
    "refinement.morphing=every_macro_cycle". Run `phenix.real_space_refine --show-defaults=2`
    with sh to see every option. The command and log are saved in the output directory.

    Returns: refined_model, input_model, map_path, run, macro_cycles, extra_parameters,
    command, log.

    Example: `r = refine_phenix("model_trimmed.cif", "map.mrc", 3.2, "refine/phenix_1")`

    Args:
        model_path: Single-candidate model to refine.
        map_path: Map in the frame of the model.
        resolution: Map resolution in Å.
        output_dir: New directory for this run; empty uses a fresh outputs/phenix/<model>_<label>.
        run: Refinement steps joined by '+', or empty for the Phenix defaults.
        macro_cycles: Number of macro cycles, 1..50.
        nproc: Processors, 1..16 (the computer is shared: 4 at most).
        extra_parameters: List of further PHIL key=value assignments.
        label: Short tag used in output file names.
    """
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    resolution, macro_cycles, nproc = float(resolution), int(macro_cycles), int(nproc)
    if not 0.5 <= resolution <= 20 or not 1 <= macro_cycles <= 50 or not 1 <= nproc <= 16:
        raise ToolError("Resolution 0.5..20 Å, macro_cycles 1..50, and nproc 1..16 are required.")
    if isinstance(extra_parameters, str):
        extra_parameters = [extra_parameters]
    destination = _fresh_dir(output_dir, f"outputs/phenix/{_label(model)}_{re.sub(r'[^A-Za-z0-9_.-]', '_', str(label))}")
    _progress(f"Phenix: real-space refining {model.name} ({run or 'defaults'})")
    try:
        result = refinement.refine_phenix(model, density, resolution, destination, str(run), macro_cycles, nproc,
                                          list(extra_parameters or []), str(label))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return _result(result, f"Refined {model.name} ({result['run']}, {macro_cycles} macro cycles): "
                           f"{_shown(result['refined_model'])}.\n"
                           "Next: validate_model_phenix and run_daq on it with the same map and contour.")


def refine_rosetta(model_path, map_path, resolution, output_dir="", repeats=1, nstruct=1, density_weight=35.0,
                   cartesian=True):
    """Density-guided FastRelax in Rosetta (ref2015 or ref2015_cart plus elec_dens_fast).

    Lower density weights favour ideal geometry; higher weights pull harder into the map.
    Cartesian relax also idealizes bond lengths and angles; torsion-space relax is faster.
    Chains are renamed to single letters for Rosetta and restored in the output mmCIF;
    hydrogens are removed. Large assemblies take hours per structure. For other
    protocols (local rebuilding, constraints to the starting model) write a
    RosettaScripts XML and run rosetta_scripts with sh; the database is in $ROSETTA3_DB.

    Returns: refined_model, scores (total_score and elec_dens_fast per structure),
    rosetta_output, input_model, map_path, repeats, nstruct, density_weight, cartesian, log.

    Example: `r = refine_rosetta("refine/phenix_1/model_rsr_real_space_refined_000.cif", "map.mrc", 3.2)`

    Args:
        model_path: Single-candidate model to relax.
        map_path: Map in the frame of the model.
        resolution: Map resolution in Å.
        output_dir: New directory for this run; empty uses a fresh outputs/rosetta/<model>.
        repeats: FastRelax repeats, 1..8.
        nstruct: Relaxed models, 1..10; the lowest total score is written as the result.
        density_weight: elec_dens_fast weight, 1..200.
        cartesian: Cartesian (True) or torsion-space (False) relax.
    """
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    resolution, repeats, nstruct, density_weight = float(resolution), int(repeats), int(nstruct), float(density_weight)
    if not 0.5 <= resolution <= 20 or not 1 <= repeats <= 8 or not 1 <= nstruct <= 10 or not 1 <= density_weight <= 200:
        raise ToolError("Resolution 0.5..20 Å, repeats 1..8, nstruct 1..10, and density_weight 1..200 are required.")
    destination = _fresh_dir(output_dir, f"outputs/rosetta/{_label(model)}")
    _progress(f"Rosetta: density relax of {model.name}")
    result = refinement.refine_rosetta(model, density, resolution, destination, repeats, nstruct, density_weight,
                                       bool(cartesian))
    return _result(result, f"Relaxed {model.name} (weight {density_weight:g}, "
                           f"{'cartesian' if cartesian else 'torsion'}): {_shown(result['refined_model'])}.\n"
                           "Next: validate_model_phenix and run_daq on it with the same map and contour.")


# ---------------------------------------------------------------- looking
def render_map_model(model_path, map_path, contour, output_dir="", selection="all", color_by_bfactor=False,
                     slab_thickness=12.0):
    """Draw three model-density overlays (orthogonal slabs) and show them.

    Each view is a density slab through the centre of the selection, drawn as a maximum
    projection with the contour line, with the model atoms in the slab on top (Cα
    circled). Use an already fitted single-candidate model; this function does not fit
    it. Look at the whole model and at local backbone or helix regions by narrowing the
    selection; region strings from find_regions work directly. To colour by DAQ, pass the
    AA-annotated model of one candidate, `daq["scoredPdbs"]["aa"]` (with several
    candidates, `daq["candidates"][0]["scoredPdbs"]["aa"]`), with color_by_bfactor=True:
    red is low, blue high, and unscored atoms are gray. Rendering uses numpy and
    matplotlib, not OpenGL.

    Returns: images, model_path, map_path, contour, selection, and the view geometry.

    Example: `render_map_model("model.cif", "map.mrc", 0.012, selection="A:50-80")`

    Args:
        model_path: Fitted PDB/mmCIF, preferably DAQ-annotated.
        map_path: Map in the same coordinates.
        contour: Density contour level.
        output_dir: Directory for the three PNGs; empty uses a new folder under outputs/overlays/.
        selection: 'all', 'chain A0', 'resi 50-80', terms joined with 'and', or regions such as
            "A:50-52A" (one string, comma-separated, or a list, as find_regions returns them).
        color_by_bfactor: Colour a DAQ-annotated model by score, red low and blue high.
        slab_thickness: Slab thickness in Å, 4..60.
    """
    model, density = _path(model_path, must_exist=True), _path(map_path, must_exist=True)
    contour, slab_thickness = float(contour), float(slab_thickness)
    if not math.isfinite(contour):
        raise ToolError("The contour must be a finite number.")
    if not 4 <= slab_thickness <= 60:
        raise ToolError("Slab thickness must be 4..60 Å.")
    if isinstance(selection, (list, tuple)):
        selection = ", ".join(str(item).strip() for item in selection)
    selection = str(selection).strip() or "all"
    tag = "" if selection.lower() == "all" else "_" + re.sub(r"[^A-Za-z0-9-]+", "_", selection).strip("_")[:60]
    destination = _fresh_dir(output_dir, f"outputs/overlays/{_pair(model, density)}{tag}")
    outputs = [destination / f"overlay_{name}.png" for name in ("front", "side", "top")]
    _refuse_overwrite([*outputs, destination / "overlay_metadata.json"], [model, density])
    atoms = map_views.read_atoms(model)
    data, origin, step = read_mrc(density)
    try:
        info = map_views.overlay_views(data, origin, step, atoms, contour, outputs, selection=str(selection),
                                       color_by_bfactor=bool(color_by_bfactor), slab=slab_thickness)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    metadata = {"model_path": str(model), "map_path": str(density), "contour": contour, "selection": str(selection),
                "images": [str(path) for path in outputs], **info,
                "DAQ_scale": "red -1.5 / white 0 / blue +1.5; unscored gray" if color_by_bfactor else None}
    (destination / "overlay_metadata.json").write_text(json.dumps(metadata, indent=2))
    return _result(metadata, f"Three overlays of {model.name} ({selection}) in {density.name} at "
                             f"{_number(contour, 4)}: {_shown(destination)}.", outputs)


def _pymol_quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def render_pdb(model_path, output_path="", color_by_bfactor=False, width=1200, height=900):
    """Render a model as a cartoon with headless PyMOL (no ray tracing) and show it.

    A cartoon shows the model only; it does not show the fit to density
    (use render_map_model for that).

    Returns: image, model_path, width, height.

    Example: `render_pdb("final_model.cif", "final/cartoon.png")`

    Args:
        model_path: PDB or mmCIF model.
        output_path: PNG path; empty uses a new outputs/renders/<model>.png.
        color_by_bfactor: DAQ colouring (red low, white zero, blue high; unscored atoms gray).
        width: PNG width, 320..2400.
        height: PNG height, 320..2400.
    """
    model = _path(model_path, must_exist=True)
    output = _fresh_file(output_path, f"outputs/renders/{_label(model)}.png")
    _refuse_overwrite([output], [model])
    if output.suffix.lower() != ".png":
        raise ToolError("output_path must end in .png.")
    output.parent.mkdir(parents=True, exist_ok=True)
    pymol = _pymol_executable()
    width = max(320, min(int(width), 2400))
    height = max(320, min(int(height), 2400))
    color_command = (
        "spectrum b, red_white_blue, structure and polymer.protein, minimum=-1.5, maximum=1.5\ncolor gray70, structure and q=0"
        if color_by_bfactor else "util.cbc(structure)"
    )
    script = f"""reinitialize
load "{_pymol_quote(model)}", structure
hide everything
show cartoon, structure and polymer.protein
show sticks, structure and organic
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1
set antialias, 2
set opaque_background, off
bg_color white
{color_command}
orient structure
viewport {width}, {height}
png {_pymol_quote(output)}, width={width}, height={height}, dpi=150, ray=0
quit
"""
    _progress(f"PyMOL: rendering {model.name}")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pml", prefix="render_", dir=output.parent, delete=False,
                                     encoding="utf-8") as handle:
        handle.write(script)
        script_path = Path(handle.name)
    try:
        completed = process_group.run([pymol, "-cq", *_pymol_thread_arguments(), str(script_path)],
                                      cwd=output.parent, timeout=180, text=True, env=process_group.clean_environment())
    finally:
        script_path.unlink(missing_ok=True)
    if completed.returncode != 0 or not output.exists():
        raise ToolError(_trim(f"PyMOL failed with exit code {completed.returncode}\n{completed.stdout}\n{completed.stderr}", 4000))
    with Image.open(output) as rendered:
        if rendered.mode in {"RGBA", "LA"} or "transparency" in rendered.info:
            rgba = rendered.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            white.alpha_composite(rgba)
            white.convert("RGB").save(output, format="PNG")
    result = {"image": str(output), "model_path": str(model), "width": width, "height": height}
    return _result(result, f"Rendered {model.name} to {_shown(output)}.", [output])


# ---------------------------------------------------------------- CryoZeta
CryoZetaClients = CryoZetaClient | LocalCryoZetaClient | RemoteCryoZetaClient


def _self_hosted(job_id: str) -> bool:
    """Jobs on this computer ("local-") or on one reached over SSH ("remote-")."""
    return is_local_job(job_id) or is_remote_job(job_id)


def _authenticated_cryozeta_client(job_id: str | None = None) -> CryoZetaClients:
    """The EM server client, the local one, or the SSH one, signed in where needed.

    A new job follows CRYOZETA_MODE; an existing job goes to where it was submitted,
    which its ID shows. Credentials come from the environment's hooks.secrets.
    """
    secrets = _secrets()
    mode = os.environ.get("CRYOZETA_MODE", "").strip().lower()
    if job_id:
        mode = "local" if is_local_job(job_id) else "remote" if is_remote_job(job_id) else "server"
    if mode in ("local", "remote"):
        client = LocalCryoZetaClient.from_environment() if mode == "local" else RemoteCryoZetaClient.from_environment(secrets)
        if not job_id:
            client.sign_in(secrets)
        return client
    client = CryoZetaClient.from_environment()
    client.sign_in(secrets)
    return client


def submit_cryozeta(map_path, protein_fasta_path="", dna_fasta_path="", rna_fasta_path="", contour_level=0.0,
                    resolution=3.0, job_note=""):
    """Submit a CryoZeta job that builds the assembly into the map; returns the job ID.

    CryoZeta builds into the density above `contour_level` and returns five candidate
    models. Settings decide where it runs: the Kihara Lab EM server, a CryoZeta
    installation on this computer (job IDs starting with "local-"), or one on another
    computer reached over SSH ("remote-"); the last two first search MSAs on a ColabFold
    server and then wait for a free GPU. A job takes one to several hours either way, so
    submit when you have chosen the map (hand, version) and the contour that you expect
    to give the best model, and resubmit only when you expect a better result. A session
    may submit at most MODELING_MAX_CRYOZETA_JOBS jobs (default 3), shared with its
    sub-agents. Submission is an external side effect: call it only when the user wants a
    model built. A self-hosted job keeps running if the session stops.

    Returns: job_id, job_url, message, submissions_used ("1 of 3"), and host for SSH jobs.

    Example: `job = submit_cryozeta("map.mrc", protein_fasta_path="protein.fasta", contour_level=0.012, resolution=3.2)`

    Args:
        map_path: MRC/MAP file to model into.
        protein_fasta_path: Protein FASTA of the complete assembly (one record per chain copy).
        dna_fasta_path: Optional DNA FASTA.
        rna_fasta_path: Optional RNA FASTA.
        contour_level: Map level enclosing the macromolecule, chosen by you.
        resolution: Map resolution in Å.
        job_note: Optional short description.
    """
    hooks = _context().hooks
    limit = int(os.environ.get("MODELING_MAX_CRYOZETA_JOBS", "3"))
    used = int(hooks.get_state("cryozeta_submissions", 0) or 0)
    if used >= limit:
        raise ToolError(f"This session has already submitted {used} CryoZeta jobs (limit {limit}); "
                        "continue with the results you have.")
    contour_level, resolution = float(contour_level), float(resolution)
    if not math.isfinite(contour_level) or contour_level <= 0:
        raise ToolError("Pass the positive contour level you chose for this map.")
    density = _path(map_path, must_exist=True)
    protein, dna, rna = (_optional_path(path) for path in (protein_fasta_path, dna_fasta_path, rna_fasta_path))
    _progress(f"CryoZeta: submitting {density.name}")
    client = _authenticated_cryozeta_client()
    result = client.submit_job(map_path=density, contour_level=contour_level, resolution=resolution,
                               protein_fasta=protein, dna_fasta=dna, rna_fasta=rna, job_note=str(job_note))
    hooks.set_state("cryozeta_submissions", used + 1)
    jobs = list(hooks.get_state("cryozeta_jobs", []) or [])
    jobs.append({"job_id": result["job_id"], "map_path": _shown(density), "contour_level": contour_level,
                 "resolution": resolution, "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    hooks.set_state("cryozeta_jobs", jobs)
    result["submissions_used"] = f"{used + 1} of {limit}"
    return _result(result, f"Submitted CryoZeta job {result['job_id']} for {density.name} at contour {contour_level:g} "
                           f"({used + 1} of {limit} jobs used).\nNext: wait_for_cryozeta({result['job_id']!r}).")


def check_cryozeta_job(job_id):
    """Check one CryoZeta job once, without waiting; includes result metadata when ready.

    Returns: job_id, status, message, result_ready, result_url, and result when ready.

    Example: `print(check_cryozeta_job(job["job_id"]))`

    Args:
        job_id: Job identifier from submit_cryozeta.
    """
    job_id = str(job_id).strip()
    client = _authenticated_cryozeta_client(job_id)
    status = client.job_status(job_id)
    if status["result_ready"]:
        status["result"] = client.result_metadata(job_id)
    detail = _status_detail(status)
    return _result(status, f"CryoZeta job {job_id}: {status.get('status', 'Unknown')}{detail}."
                           + (" Next: download_cryozeta_result." if status["result_ready"] else ""))


def _status_detail(status: dict) -> str:
    """" (message)" when the message says more than the status; the EM server repeats it."""
    message = str(status.get("message") or "").strip()
    if not message or message.lower() == str(status.get("status") or "").strip().lower():
        return ""
    return f" ({message})"


def _wait_for_cryozeta_success(client: CryoZetaClients, job_id: str, *, poll_interval_seconds: float | None = None,
                               sleeper=time.sleep, secrets=None) -> dict:
    if poll_interval_seconds is None:
        poll_interval_seconds = CRYOZETA_LOCAL_POLL_INTERVAL_SECONDS if _self_hosted(job_id) else CRYOZETA_POLL_INTERVAL_SECONDS
    interval = float(poll_interval_seconds)
    if interval <= 0:
        raise ValueError("CryoZeta poll interval must be greater than zero.")
    poll_count = 0
    while True:
        if poll_count and not _self_hosted(job_id):
            client.sign_in(secrets or {})
        status = client.job_status(job_id)
        poll_count += 1
        state = str(status.get("status") or "").strip().lower()
        if status.get("result_ready") or state in CRYOZETA_SUCCESS_STATUSES:
            status["poll_count"] = poll_count
            status["result"] = client.result_metadata(job_id)
            _progress(f"CryoZeta: job {job_id} succeeded")
            return status
        if state in CRYOZETA_FAILURE_STATUSES:
            message = status.get("message") or status.get("status") or "failed"
            raise CryoZetaError(f"CryoZeta job {job_id} failed: {message}")
        detail = _status_detail(status) if _self_hosted(job_id) else ""
        _progress(f"CryoZeta: job {job_id} is {status.get('status', 'Unknown')}{detail}; "
                  f"checking again in {max(1, round(interval / 60))} minutes")
        sleeper(interval)


def wait_for_cryozeta(job_id):
    """Wait until a CryoZeta job succeeds; blocks this code until then.

    The job is checked at once and then every 30 minutes (5 minutes for a job on this
    computer or one reached over SSH), with no deadline; the EM server sign-in is
    refreshed between checks. A failed job raises. Stop ends the wait but not the job.

    Returns: job_id, status, message, result_ready, result_url, result, poll_count.

    Example: `done = wait_for_cryozeta(job["job_id"])`

    Args:
        job_id: Job identifier from submit_cryozeta.
    """
    job_id = str(job_id).strip()
    _progress(f"CryoZeta: waiting for job {job_id}")
    client = _authenticated_cryozeta_client(job_id)
    status = _wait_for_cryozeta_success(client, job_id, secrets=_secrets())
    return _result(status, f"CryoZeta job {job_id} finished after {status['poll_count']} checks.\n"
                           f"Next: download_cryozeta_result({job_id!r}).")


def download_cryozeta_result(job_id, output_path=""):
    """Download a finished CryoZeta job's mmCIF (all candidates as models 1..N).

    Returns: job_id, local_path, bytes, models (candidate count), warning when the file
    cannot be read, and host for SSH jobs.

    Example: `models = download_cryozeta_result(job["job_id"], "cryozeta/job1_models.cif")`

    Args:
        job_id: Finished CryoZeta job identifier.
        output_path: .cif or .mmcif path; empty uses a new outputs/cryozeta/<job_id>_CryoZeta_model_all.cif.
    """
    job_id = str(job_id).strip()
    safe = "".join(character if character.isalnum() or character in "-_" else "_" for character in job_id)
    destination = _fresh_file(output_path, f"outputs/cryozeta/{safe}_CryoZeta_model_all.cif")
    if destination.suffix.lower() not in {".cif", ".mmcif"}:
        raise ToolError("The CryoZeta result path must end in .cif or .mmcif.")
    _progress(f"CryoZeta: downloading job {job_id}")
    client = _authenticated_cryozeta_client(job_id)
    result = client.download_result(job_id, destination)
    warning = ""
    try:
        import gemmi

        models = len(gemmi.read_structure(str(destination)))
        result["models"] = models
    except Exception as exc:  # an unreadable download is reported, not hidden
        models = None
        warning = f"gemmi cannot read the downloaded file: {str(exc) or type(exc).__name__}"
        result["warning"] = warning
    count = f" with {models} candidate models" if models else ""
    summary = f"Downloaded CryoZeta job {job_id}{count} to {_shown(destination)}.\n"
    if warning:
        summary += f"Warning: {warning}. Check the file before using it."
    else:
        summary += "Next: fit and score each candidate separately (align_model_to_map, candidate_index=1..N)."
    return _result(result, summary)

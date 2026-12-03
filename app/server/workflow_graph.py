"""The workflow graph of a reconstruction session, for the Workflow tab.

One picture with three kinds of node: the CryoSPARC jobs of the session's
workspace, the RELION jobs the agent ran through ``rln``, and the agent's own
analysis code from the transcript. Edges are data flow only where a record
says so (``data``), a code step that names a job (``reference``), or a code
step's place in time (``after``).

``build_graph`` is pure: it takes plain lists and returns the nodes and edges.
``read_tool_calls`` reads the transcript read-only and caches it per harness
session. ``session_graph`` gathers the three sources for the route; a source
that fails gives a warning and the graph still comes back with the others.
Nothing here writes, and the agent never sees any of it.

This module imports no server state at load time, so a script can call
``build_graph`` and ``read_tool_calls`` on a copy of a session database.
"""

from __future__ import annotations

import ast
import io
import json
import re
import sqlite3
import threading
import tokenize
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# The same value as cryosparc_jobs.EXTERNAL_JOB_TYPE, which this module cannot
# import at load time without the server state.
EXTERNAL_JOB_TYPE = "snowflake"

CODE_LIMIT = 6_000
OUTPUT_LIMIT = 2_000
SUMMARY_LIMIT = 90
NOTE_LIMIT = 600
MAX_IMAGES = 12
MIN_SCIENCE_LINES = 12
# Output kept per tool call in the cache: enough to find job ids, bounded in memory.
OUTPUT_KEEP_HEAD = 12_000
OUTPUT_KEEP_TAIL = 8_000
MAX_CACHED_TRANSCRIPTS = 8
# A job made during a call has a creation time inside the call, give or take this.
CREATION_SLACK = timedelta(seconds=120)

# ------------------------------------------------------------------ stages
STAGES = (
    "import",
    "motion_ctf",
    "picking",
    "particles",
    "class2d",
    "initial_model",
    "refine",
    "classify3d",
    "postprocess",
    "utility",
    "external",
    "analysis",
)

CRYOSPARC_STAGES = {
    "import_movies": "import",
    "import_micrographs": "import",
    "import_particles": "import",
    "import_volumes": "import",
    "patch_motion_correction_multi": "motion_ctf",
    "patch_ctf_estimation_multi": "motion_ctf",
    "curate_exposures_v2": "motion_ctf",
    "micrograph_denoiser": "motion_ctf",
    "micrograph_junk_detector": "motion_ctf",
    "denoise_train": "motion_ctf",
    "junk_detector_v1": "motion_ctf",
    "blob_picker_gpu": "picking",
    "template_picker_gpu": "picking",
    "filament_tracer_gpu": "picking",
    "manual_picker": "picking",
    "topaz_train": "picking",
    "topaz_extract": "picking",
    "inspect_picks_v2": "picking",
    "create_templates": "picking",
    "extract_micrographs_multi": "particles",
    "extract_micrographs_cpu_parallel": "particles",
    "downsample_particles": "particles",
    "restack_particles": "particles",
    "remove_duplicate_particles": "particles",
    "symmetry_expansion": "particles",
    "rebalance_orientations": "particles",
    "particle_sets": "particles",
    "particle_subtract": "particles",
    "reference_motion_correction": "particles",
    "class_2D_new": "class2d",
    "class_2D": "class2d",
    "select_2D": "class2d",
    "homo_abinit": "initial_model",
    "gshr_abinit": "initial_model",
    "homo_refine_new": "refine",
    "homo_refine": "refine",
    "nonuniform_refine_new": "refine",
    "nonuniform_refine": "refine",
    "new_local_refine": "refine",
    "local_refine": "refine",
    "homo_reconstruct": "refine",
    "ctf_refine_global": "refine",
    "ctf_refine_local": "refine",
    "hetero_refine": "classify3d",
    "hetero_reconstruct": "classify3d",
    "class_3D": "classify3d",
    "regroup_3D": "classify3d",
    "var_3D": "classify3d",
    "var_3D_disp": "classify3d",
    "flex_prep": "classify3d",
    "flex_meshprep": "classify3d",
    "flex_train": "classify3d",
    "flex_highres": "classify3d",
    "flex_generate": "classify3d",
    "sharpen": "postprocess",
    "validation": "postprocess",
    "local_resolution": "postprocess",
    "local_filter": "postprocess",
    "orientation_diagnostics": "postprocess",
    "volume_tools": "postprocess",
    "exposure_groups": "utility",
    "exposure_sets": "utility",
    "volume_alignment_tools": "utility",
    "align_3D_new": "utility",
    EXTERNAL_JOB_TYPE: "external",
}

# Every job type folder that relion_repl.RelionWorkflow makes; "Custom" is rln.run's default.
RELION_TYPES = {
    "Export": ("import", "Particle export"),
    "MotionCorr": ("motion_ctf", "Motion correction"),
    "Expand": ("particles", "Symmetry expansion"),
    "Select": ("particles", "Selection"),
    "Subtract": ("particles", "Signal subtraction"),
    "Polish": ("particles", "Bayesian polishing"),
    "Reconstruct": ("refine", "Reconstruction"),
    "Refine3D": ("refine", "3D refinement"),
    "CtfRefine": ("refine", "CTF refinement"),
    "MultiBody": ("refine", "Multi-body refinement"),
    "Class3D": ("classify3d", "3D classification"),
    "FlexAnalyse": ("classify3d", "Body motion analysis"),
    "MaskCreate": ("postprocess", "Mask"),
    "PostProcess": ("postprocess", "Post-processing"),
    "LocalRes": ("postprocess", "Local resolution"),
    "Custom": ("utility", "RELION program"),
}

CRYOSPARC_STATUS = {
    "building": "building",
    "queued": "queued",
    "launched": "queued",
    "started": "running",
    "running": "running",
    "waiting": "running",
    "completed": "completed",
    "failed": "failed",
    "killed": "killed",
}
RELION_STATUS = {status: status for status in ("building", "queued", "running", "completed", "failed", "killed")}
TERMINAL = ("completed", "failed", "killed")

# ------------------------------------------------------------- code steps
# Methods of the agent's csw (CryoSPARCWorkflow) and rln (RelionWorkflow) that
# create, connect, queue, clear, kill, or delete jobs. Everything else they
# offer only reads, waits, or renders. External jobs made through csw.cs are
# not in this list: that code stays a code step, so its job can show where it came from.
CSW_JOB_METHODS = frozenset(
    {
        "create_job", "connect", "queue", "queue_and_wait", "clear", "kill", "delete",
        "import_movies", "import_micrographs", "import_particle_stack", "import_volume",
        "create_templates", "patch_motion", "patch_ctf", "curate_exposures", "blob_pick",
        "inspect_picks", "remove_duplicates", "extract_particles", "class_2d", "select_2d",
        "select_2d_classes", "template_pick", "abinit", "hetero_refine", "homogeneous_refine",
        "nonuniform_refine", "global_ctf_refine", "local_ctf_refine", "orientation_diagnostics",
        "validation", "sharpen", "micrograph_denoiser", "micrograph_junk_detector",
        "exposure_groups", "reference_motion_correction", "subset_particles",
        "rebalance_orientations", "homogeneous_reconstruct", "heterogeneous_reconstruct",
        "class_3d", "regroup_3d", "volume_tools", "volume_alignment_tools", "align_3d_maps",
        "symmetry_expand", "particle_subtract", "local_refine", "local_resolution",
        "local_filter", "variability_3d", "variability_3d_display", "flex_data_prep",
        "flex_mesh_prep", "flex_train", "flex_generate", "flex_reconstruct",
    }
)  # fmt: skip
RLN_JOB_METHODS = frozenset(
    {
        "export_particles", "reconstruct", "refine3d", "class3d", "symmetry_expand",
        "select_classes", "mask_create", "postprocess", "ctf_refine", "motion_correct",
        "polish", "multibody", "flex_analyse", "select_by_motion", "local_resolution",
        "particle_subtract", "run", "kill", "to_cryosparc",
    }
)  # fmt: skip
CODE_TOOLS = ("run_code", "run_and_wait")
VIEW_TOOL = "view_image"

JOB_UID = re.compile(r"(?<![A-Za-z0-9])J(\d+)(?!\d)")
RELION_ID = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9]*/job\d{3,})(?!\d)")
RELION_ID_PREFIX = re.compile(r"^([A-Za-z][A-Za-z0-9]*/job\d{3,})(?:/|$)")
EXTERNAL_CALL = re.compile(r"\b(?:create_external_job|save_external_result)\s*\(")
SCIENCE = re.compile(r"\b(?:import|from)\s+(?:numpy|matplotlib|mrcfile|scipy)\b|\b(?:np|plt|mrcfile|scipy|ndimage)\.")
# Calls that write a file; the file is their first argument.
WRITE_CALLS = re.compile(
    r"(?:\.savefig|\bopen|\.to_(?:csv|json|parquet|excel|pickle)|\b(?:np|numpy)\.(?:save|savez|savez_compressed|savetxt)"
    r"|\bmrcfile\.(?:new|write)|\b(?:imsave|imwrite)|\.save)\s*\("
)
# Calls that write to the object they are called on.
WRITE_METHODS = re.compile(r"\.write_(?:text|bytes)\s*\(")
OPEN_FOR_WRITING = re.compile(r"^\s*(?:mode\s*=\s*)?[rbuRBU]*['\"][rbt]*[wax+][^'\"]*['\"]")
IMAGE_FILE = re.compile(r"\.(?:png|jpe?g|tiff?|gif|svg|pdf)$", re.IGNORECASE)
STRING_LITERAL = re.compile(r"[rRbBfFuU]{0,2}(['\"])((?:\\.|(?!\1).)*)\1")


def _clip(text: str, limit: int) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[:limit], True)


def _one_line(text: str, limit: int = SUMMARY_LIMIT) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _moment(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _epoch_iso(value: Any) -> str | None:
    """Seconds since 1970 as UTC ISO 8601; None for anything that is not a usable time."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
    except (OverflowError, ValueError, OSError):
        return None


def _sort_moment(moment: datetime | None) -> tuple[bool, datetime]:
    """A sort key that puts unknown times first."""

    return moment is not None, moment or datetime.min.replace(tzinfo=timezone.utc)


def _natural(text: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text))


# ---------------------------------------------------------- code analysis
def _arguments(text: str, start: int) -> list[str]:
    """The top-level arguments of a call whose opening parenthesis is just before ``start``."""

    arguments, depth, quote, current = [], 0, None, []
    index = start
    while index < len(text):
        char = text[index]
        if quote:
            current.append(char)
            if char == "\\":
                current.append(text[index + 1 : index + 2])
                index += 1
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
            current.append(char)
        elif char in "([{":
            depth += 1
            current.append(char)
        elif char in ")]}":
            if depth == 0:
                break
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            arguments.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    arguments.append("".join(current))
    return [argument.strip() for argument in arguments if argument.strip()]


def _receiver(text: str, end: int) -> str:
    """The expression a method is called on, ending just before ``end``: a name, an attribute, or a bracketed group."""

    index, depth = end, 0
    while index > 0:
        char = text[index - 1]
        if char in ")]}":
            depth += 1
        elif char in "([{":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and not (char.isalnum() or char in "_."):
            break
        index -= 1
    return text[index:end]


def _writes(code: str) -> tuple[bool, list[str]]:
    """Whether the code writes a file, and the names of the files it writes where they are literal."""

    found = False
    names: list[str] = []
    candidates = []
    for match in WRITE_CALLS.finditer(code):
        arguments = _arguments(code, match.end())
        if not arguments:
            continue
        call = match.group(0)
        if call.startswith("open") and not (len(arguments) > 1 and OPEN_FOR_WRITING.match(arguments[1])):
            continue
        name = _literal(arguments[0], code)
        # Anything can have a save method; only an image file name makes it a write.
        if call.startswith(".save") and not call.startswith(".savefig") and not (name and IMAGE_FILE.search(name)):
            continue
        candidates.append((match.start(), name))
    for match in WRITE_METHODS.finditer(code):
        candidates.append((match.start(), _literal(_receiver(code, match.start()), code)))
    for _start, name in sorted(candidates, key=lambda item: item[0]):
        found = True
        if name and name[:120] not in names:
            names.append(name[:120])
    return found, names


def _literal(arg: str, code: str) -> str | None:
    """A file name from a write call's first argument: a literal, or the last literal of its expression or assignment."""

    arg = arg.strip()
    literals = [match.group(2) for match in STRING_LITERAL.finditer(arg)]
    if literals:
        return literals[-1]
    if re.fullmatch(r"[A-Za-z_]\w*", arg):
        assignment = None
        for assignment in re.finditer(rf"^\s*{re.escape(arg)}\s*=(?!=)\s*(.+)$", code, re.MULTILINE):
            pass
        if assignment is not None:
            literals = [match.group(2) for match in STRING_LITERAL.finditer(assignment.group(1))]
            if literals:
                return literals[-1]
    return None


def _attribute_chain(node: ast.AST) -> list[str]:
    """``csw.cs.create_job`` as ["csw", "cs", "create_job"]; empty for anything that is not a dotted name."""

    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return []
    return [node.id, *reversed(parts)]


def _job_call(node: ast.AST) -> tuple[str, str] | None:
    """(object, method) when ``node`` is a call of a csw or rln method that makes or manages jobs."""

    if not isinstance(node, ast.Call):
        return None
    chain = _attribute_chain(node.func)
    if len(chain) == 2 and chain[0] == "csw" and chain[1] in CSW_JOB_METHODS:
        return "csw", chain[1]
    if len(chain) == 2 and chain[0] == "rln" and chain[1] in RLN_JOB_METHODS:
        return "rln", chain[1]
    if len(chain) == 3 and chain[0] == "csw" and chain[1] in ("cs", "project", "workspace") and chain[2] == "create_job":
        return "csw", "create_job"
    return None


def _binding(value: ast.AST) -> tuple[str, str | None]:
    """What a plain ``name = value`` binds: a literal job id, a found job, a job a call made, or something else."""

    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        if re.fullmatch(r"J\d+|[A-Za-z][A-Za-z0-9]*/job\d{3,}", value.value):
            return "literal", value.value
    if isinstance(value, ast.Call) and _attribute_chain(value.func) == ["csw", "find_job"] and value.args:
        first = value.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str) and JOB_UID.fullmatch(first.value):
            return "find", first.value
    if _job_call(value):
        return "job", None
    return "other", None


def _analyse(code: str) -> dict[str, Any]:
    """What one piece of agent code does: job calls, writes, size, comments, names, and bindings.

    ``names`` maps each name the code reads to where it first appears. ``assigned``
    holds every name it sets (targets, parameters, imports). ``bindings`` lists,
    in order, each name it sets with what it binds: ``literal`` or ``find`` (a job
    id), ``job`` (the job the call makes), or ``other``.
    """

    comments: list[str] = []
    docstring = None
    job_calls: list[tuple[str, str]] = []
    assigned: set[str] = set()
    names: dict[str, int] = {}
    bindings: list[tuple[int, str, str, str | None]] = []
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))

    def offset(row: int, column: int) -> int:
        return offsets[min(row - 1, len(offsets) - 1)] + column

    try:
        tree = ast.parse(code)
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (SyntaxError, ValueError, tokenize.TokenError):
        tree = tokens = None
    if tree is not None and tokens is not None:
        stripped = code
        for token in reversed([token for token in tokens if token.type == tokenize.COMMENT]):
            start, end = offset(*token.start), offset(*token.end)
            stripped = stripped[:start] + " " * (end - start) + stripped[end:]
        comments = [token.string for token in tokens if token.type == tokenize.COMMENT]
        docstring = ast.get_docstring(tree, clean=True)
        plain: dict[int, ast.AST] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                plain[id(node.targets[0])] = node.value
        for node in ast.walk(tree):
            call = _job_call(node)
            if call:
                job_calls.append(call)
            if isinstance(node, ast.Name):
                at = offset(node.lineno, node.col_offset)
                if isinstance(node.ctx, ast.Load):
                    names[node.id] = min(at, names.get(node.id, at))
                else:
                    assigned.add(node.id)
                    value = plain.get(id(node))
                    kind, literal = _binding(value) if value is not None else ("other", None)
                    bindings.append((at, node.id, kind, literal))
            elif isinstance(node, ast.arg):
                # A parameter is local to its function: it hides the name here but keeps the binding for later calls.
                assigned.add(node.arg)
            elif isinstance(node, ast.alias):
                name = (node.asname or node.name).split(".")[0]
                assigned.add(name)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                assigned.add(node.name)
    else:
        # Code that does not parse: the same questions, answered with patterns.
        stripped = "\n".join("" if line.lstrip().startswith("#") else line for line in code.splitlines())
        comments = [line.strip() for line in code.splitlines() if line.lstrip().startswith("#")]
        # Text inside string literals is not code; file names for _writes still come from ``stripped``.
        unquoted = STRING_LITERAL.sub('""', stripped)
        for match in re.finditer(r"\b(csw|rln)\.(?:(?:cs|project|workspace)\.)?(\w+)\s*\(", unquoted):
            allowed = CSW_JOB_METHODS if match.group(1) == "csw" else RLN_JOB_METHODS
            if match.group(2) in allowed:
                job_calls.append((match.group(1), match.group(2)))
        for match in re.finditer(r"^\s*([A-Za-z_]\w*)\s*=(?!=)", unquoted, re.MULTILINE):
            assigned.add(match.group(1))
            bindings.append((match.start(1), match.group(1), "other", None))
        for match in re.finditer(r"(?<![\w.])([A-Za-z_]\w*)\b(?!\s*=(?!=))", unquoted):
            names.setdefault(match.group(1), match.start())

    writes_file, writes = _writes(stripped)
    external = bool(EXTERNAL_CALL.search(stripped))
    lines = sum(1 for line in code.splitlines() if line.strip() and not line.lstrip().startswith("#"))
    calls = []
    for match in re.finditer(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\s*\(", stripped):
        if match.group(1) not in calls:
            calls.append(match.group(1))
    return {
        "job_calls": job_calls,
        "writes": writes[:20],
        # An External job is data written into CryoSPARC, so the code that makes one is a code step.
        "writes_file": writes_file or external,
        "lines": lines,
        "science": bool(SCIENCE.search(stripped)),
        "external": external,
        "comments": comments,
        "docstring": docstring,
        "names": names,
        "assigned": assigned,
        "bindings": [(name, kind, value) for _at, name, kind, value in sorted(bindings)],
        "calls": calls,
    }


_analyses_lock = threading.Lock()
_analyses: OrderedDict[str, dict[str, Any]] = OrderedDict()
MAX_CACHED_ANALYSES = 8192


def analyse_code(code: str) -> dict[str, Any]:
    """``_analyse`` with a memo: code never changes once it is in the transcript, and each poll sees it again.

    The memo holds tuples and frozensets; every caller gets its own lists, dicts, and sets.
    """

    with _analyses_lock:
        frozen = _analyses.get(code)
        if frozen is not None:
            _analyses.move_to_end(code)
    if frozen is None:
        analysis = _analyse(code)
        frozen = {
            **analysis,
            "job_calls": tuple(analysis["job_calls"]),
            "writes": tuple(analysis["writes"]),
            "comments": tuple(analysis["comments"]),
            "names": tuple(analysis["names"].items()),
            "assigned": frozenset(analysis["assigned"]),
            "bindings": tuple(analysis["bindings"]),
            "calls": tuple(analysis["calls"]),
        }
        with _analyses_lock:
            _analyses[code] = frozen
            while len(_analyses) > MAX_CACHED_ANALYSES:
                _analyses.popitem(last=False)
    return {
        **frozen,
        "job_calls": list(frozen["job_calls"]),
        "writes": list(frozen["writes"]),
        "comments": list(frozen["comments"]),
        "names": dict(frozen["names"]),
        "assigned": set(frozen["assigned"]),
        "bindings": list(frozen["bindings"]),
        "calls": list(frozen["calls"]),
    }


def classify_call(call: dict[str, Any], analysis: dict[str, Any] | None = None) -> str:
    """``job``, ``code``, ``look``, ``view``, or ``other`` for one tool call."""

    tool = call.get("tool")
    if tool == VIEW_TOOL:
        return "view"
    if tool not in CODE_TOOLS:
        return "other"
    analysis = analysis or analyse_code(_call_code(call))
    if analysis["job_calls"]:
        return "job"
    if analysis["writes_file"] or (analysis["lines"] >= MIN_SCIENCE_LINES and analysis["science"]):
        return "code"
    return "look"


def summarize(analysis: dict[str, Any]) -> str:
    """One line for a code step: its docstring or first comment, else what it writes or calls."""

    candidates = []
    if analysis["docstring"]:
        candidates.append(analysis["docstring"].strip().splitlines()[0] if analysis["docstring"].strip() else "")
    for comment in analysis["comments"]:
        text = comment.lstrip("#").strip()
        if text.startswith("!") or text.lower().startswith(("noqa", "type:", "-*-", "fmt:")):
            continue
        candidates.append(text)
    for text in candidates:
        if re.search(r"[A-Za-z]", text):
            return _one_line(text)
    if analysis["writes"]:
        files = [Path(name).name or name for name in analysis["writes"]]
        shown = ", ".join(files[:3]) + (f" and {len(files) - 3} more" if len(files) > 3 else "")
        return _one_line(f"Writes {shown}")
    if analysis["calls"]:
        calls = analysis["calls"][:3]
        shown = calls[0] if len(calls) == 1 else ", ".join(calls[:-1]) + (", and " if len(calls) > 2 else " and ") + calls[-1]
        return _one_line(f"Calls {shown}")
    return "Analysis code"


def _call_code(call: dict[str, Any]) -> str:
    code = str(call.get("code") or "")
    condition = str(call.get("condition") or "")
    return f"{condition}\n{code}" if condition.strip() else code


# ------------------------------------------------------------------ graph
def _node(node_id: str, system: str, label: str, **fields: Any) -> dict[str, Any]:
    node = {
        "id": node_id,
        "system": system,
        "label": label,
        "type": "",
        "type_title": "",
        "title": "",
        "stage": "utility",
        "status": "unknown",
        "created_at": None,
        "started_at": None,
        "completed_at": None,
        "resolution_A": None,
        "maps": 0,
        "is_final_result": False,
        "outside": False,
        "origin": None,
        "details": {},
    }
    node.update(fields)
    return node


def _cryosparc_node(job: dict[str, Any]) -> dict[str, Any]:
    uid = str(job.get("uid") or "")
    job_type = str(job.get("type") or "")
    resolution = job.get("resolution_A")
    return _node(
        f"cs:{uid}",
        "cryosparc",
        uid,
        type=job_type,
        type_title=str(job.get("type_title") or job_type),
        title=str(job.get("title") or ""),
        stage=CRYOSPARC_STAGES.get(job_type, "utility"),
        status=CRYOSPARC_STATUS.get(str(job.get("status") or ""), "unknown"),
        created_at=job.get("created_at"),
        started_at=job.get("started_at") or job.get("running_at"),
        completed_at=job.get("completed_at"),
        resolution_A=resolution if isinstance(resolution, (int, float)) and not isinstance(resolution, bool) else None,
        maps=len(job.get("volumes") or []),
        is_final_result=bool(job.get("is_final_result")),
        details={"queue_message": job.get("queue_message")},
    )


def _relion_node(entry: dict[str, Any]) -> dict[str, Any]:
    record = entry.get("record") or {}
    state = entry.get("state") or {}
    job_id = str(entry.get("id") or record.get("id") or "")
    job_type = str(record.get("type") or job_id.split("/", 1)[0])
    stage, type_title = RELION_TYPES.get(job_type, ("utility", job_type))
    status = RELION_STATUS.get(str(state.get("status") or ""), "unknown")
    started = record.get("started_at")
    completed = None
    elapsed = state.get("elapsed_s")
    if status in TERMINAL and isinstance(started, (int, float)) and isinstance(elapsed, (int, float)):
        completed = _epoch_iso(started + elapsed)
    resolution = entry.get("resolution_A")
    title = str(record.get("title") or "")
    return _node(
        f"relion:{job_id}",
        "relion",
        job_id,
        type=job_type,
        type_title=type_title,
        title="" if title == job_type else title,
        stage=stage,
        status=status,
        created_at=_epoch_iso(record.get("created_at")),
        started_at=_epoch_iso(started),
        completed_at=completed,
        resolution_A=resolution if isinstance(resolution, (int, float)) and not isinstance(resolution, bool) else None,
        details={
            "params": record.get("params") if isinstance(record.get("params"), dict) else {},
            "inputs": record.get("inputs") if isinstance(record.get("inputs"), dict) else {},
            "gpus": [gpu for gpu in record["gpus"] if isinstance(gpu, int)] if isinstance(record.get("gpus"), list) else [],
            "error": str(record["error"]) if record.get("error") else None,
            "returned": _returned(record),
        },
    )


def _returned(record: dict[str, Any]) -> list[str]:
    uids = []
    returned = record.get("returned")
    for item in returned if isinstance(returned, list) else []:
        uid = str(item.get("job_uid") or "") if isinstance(item, dict) else ""
        if JOB_UID.fullmatch(uid) and uid not in uids:
            uids.append(uid)
    return uids


def _stub(node_id: str) -> dict[str, Any]:
    prefix, label = node_id.split(":", 1)
    if prefix == "relion":
        details = {"params": {}, "inputs": {}, "gpus": [], "error": None, "returned": []}
        return _node(node_id, "relion", label, outside=True, details=details)
    return _node(node_id, "cryosparc", label, outside=True, details={"queue_message": None})


class _Edges:
    """Edges keyed by (source, target, kind); labels of one pair are joined."""

    def __init__(self) -> None:
        self.labels: dict[tuple[str, str, str], list[str]] = {}

    def add(self, source: str, target: str, kind: str, label: str | None = None) -> None:
        if source == target:
            return
        labels = self.labels.setdefault((source, target, kind), [])
        if label and label not in labels:
            labels.append(label)


def _within(moment: datetime | None, start: datetime | None, end: datetime | None) -> bool:
    """Whether a job made at ``moment`` was made during a call; unknown times do not rule it out."""

    if moment is None or start is None:
        return True
    if moment < start - CREATION_SLACK:
        return False
    return end is None or moment <= end + CREATION_SLACK


def build_graph(
    jobs: list[dict[str, Any]],
    relion_records: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
    *,
    session_running: bool = True,
) -> dict[str, Any]:
    """Nodes and edges of one session's workflow. Pure: reads only its arguments.

    ``jobs`` are ``cryosparc_jobs.parse_job`` dicts (``list_jobs(session)["jobs"]``).
    ``relion_records`` are ``{"id", "record", "state", "resolution_A", "map_sources"}``
    dicts; ``map_sources`` maps a ``Maps/`` input to the CryoSPARC job its link points into.
    ``tool_calls`` are transcript tool calls in order, as ``read_tool_calls`` returns them.
    With ``session_running`` false, a code step without a result is ``unknown``, not ``running``.
    """

    nodes: dict[str, dict[str, Any]] = {}
    edges = _Edges()
    job_by_uid: dict[str, dict[str, Any]] = {}
    for job in jobs:
        uid = str(job.get("uid") or "")
        if JOB_UID.fullmatch(uid) and uid not in job_by_uid:
            job_by_uid[uid] = job
            nodes[f"cs:{uid}"] = _cryosparc_node(job)
    records: dict[str, dict[str, Any]] = {}
    for entry in relion_records:
        record = entry.get("record") or {}
        job_id = str(entry.get("id") or record.get("id") or "")
        if RELION_ID.fullmatch(job_id) and job_id not in records:
            records[job_id] = entry
            nodes[f"relion:{job_id}"] = _relion_node(entry)
    stubs: dict[str, dict[str, Any]] = {}

    def upstream(node_id: str) -> str:
        if node_id not in nodes and node_id not in stubs:
            stubs[node_id] = _stub(node_id)
        return node_id

    # CryoSPARC parents. Connections give the labels; parents decide the edges.
    for uid, job in job_by_uid.items():
        labels: dict[str, list[str]] = {}
        for connection in job.get("inputs") or []:
            if isinstance(connection, dict) and connection.get("name"):
                labels.setdefault(str(connection.get("job_uid") or ""), []).append(str(connection["name"]))
        for parent in job.get("parents") or []:
            parent = str(parent)
            if not JOB_UID.fullmatch(parent) or parent == uid:
                continue
            source = upstream(f"cs:{parent}")
            names = labels.get(parent) or [None]
            for name in names:
                edges.add(source, f"cs:{uid}", "data", name)

    # RELION inputs and returns.
    returned_by_relion: set[str] = set()
    for job_id, entry in records.items():
        record = entry.get("record") or {}
        target = f"relion:{job_id}"
        inputs = record.get("inputs") if isinstance(record.get("inputs"), dict) else {}
        map_sources = entry.get("map_sources") if isinstance(entry.get("map_sources"), dict) else {}
        for key, value in inputs.items():
            values = value if isinstance(value, list) else [value]
            for item in values:
                if not isinstance(item, str) or not item:
                    continue
                if key == "cryosparc_job" and JOB_UID.fullmatch(item):
                    edges.add(upstream(f"cs:{item}"), target, "data", "export")
                    continue
                if item.startswith("Maps/"):
                    # The agent names these files, so only the link target says which job a map came from.
                    source_uid = map_sources.get(item)
                    if isinstance(source_uid, str) and JOB_UID.fullmatch(source_uid):
                        edges.add(upstream(f"cs:{source_uid}"), target, "data", "export")
                    continue
                source = RELION_ID_PREFIX.match(item)
                if source and source.group(1) != job_id:
                    edges.add(upstream(f"relion:{source.group(1)}"), target, "data", str(key))
        for uid in _returned(record):
            returned_by_relion.add(uid)
            if f"cs:{uid}" in nodes:
                edges.add(target, f"cs:{uid}", "data", "return")

    created_by_agent = _code_steps(tool_calls, job_by_uid, records, nodes, edges, session_running)

    for uid, job in job_by_uid.items():
        if str(job.get("type") or "") != EXTERNAL_JOB_TYPE:
            continue
        node = nodes[f"cs:{uid}"]
        if uid in returned_by_relion:
            node["origin"] = "relion"
        elif uid in created_by_agent:
            node["origin"] = "agent"

    nodes.update(stubs)
    order_key = {}
    for node_id, node in nodes.items():
        order_key[node_id] = (*_sort_moment(_moment(node["created_at"])), _natural(node_id))
    ordered = sorted(nodes.values(), key=lambda node: order_key[node["id"]])
    position = {node["id"]: index for index, node in enumerate(ordered)}
    edge_list = []
    for (source, target, kind), labels in edges.labels.items():
        if source not in position or target not in position:
            continue
        edge_list.append(
            {
                "id": f"{kind}:{source}->{target}",
                "source": source,
                "target": target,
                "kind": kind,
                "label": ", ".join(labels) if labels else None,
            }
        )
    kind_order = {"data": 0, "reference": 1, "after": 2}
    edge_list.sort(key=lambda edge: (position[edge["target"]], position[edge["source"]], kind_order[edge["kind"]]))
    return {"nodes": ordered, "edges": edge_list}


def _code_steps(
    tool_calls: list[dict[str, Any]],
    job_by_uid: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    edges: _Edges,
    session_running: bool,
) -> set[str]:
    """Add code step nodes and their edges. Returns the External jobs the agent's code made."""

    def job_moment(node_id: str) -> datetime | None:
        if node_id.startswith("cs:"):
            return _moment(job_by_uid[node_id[3:]].get("created_at"))
        return _moment(nodes[node_id]["created_at"])

    def is_external(node_id: str) -> bool:
        return node_id.startswith("cs:") and job_by_uid[node_id[3:]].get("type") == EXTERNAL_JOB_TYPE

    def named_in(text: str) -> list[tuple[int, str]]:
        found = []
        for match in JOB_UID.finditer(text):
            if match.group(0) in job_by_uid:
                found.append((match.start(), f"cs:{match.group(0)}"))
        for match in RELION_ID.finditer(text):
            if match.group(1) in records:
                found.append((match.start(), f"relion:{match.group(1)}"))
        return found

    bindings: dict[str, str] = {}
    last_touched: str | None = None
    created_by_agent: set[str] = set()
    groups: list[dict[str, Any]] = []
    open_group: dict[str, Any] | None = None
    viewing: dict[str, Any] | None = None
    # Each job is made by at most one call: the first one that qualifies.
    claimed: set[str] = set()
    previous_end: datetime | None = None

    for call in tool_calls:
        # The calls of one turn share one time and run one after another, so a call starts
        # no earlier than the call before it ended.
        start = _moment(call.get("created_at"))
        if start is not None and previous_end is not None:
            start = max(start, previous_end)
        previous_end = _moment(call.get("completed_at")) or previous_end
        analysis = analyse_code(_call_code(call)) if call.get("tool") in CODE_TOOLS else None
        kind = classify_call(call, analysis)
        if kind == "view":
            if viewing is not None:
                for image in call.get("images") or []:
                    if isinstance(image, dict) and isinstance(image.get("item_id"), int) and isinstance(image.get("index"), int):
                        viewing["images"].append({"item_id": image["item_id"], "index": image["index"]})
            continue
        viewing = None
        if kind == "other" or analysis is None:
            continue

        code = _call_code(call)
        output = call.get("output")
        output_text = output if isinstance(output, str) else ""
        end = _moment(call.get("completed_at"))

        # Jobs this call names: literal ids anywhere in its code, and variables an earlier call bound to one.
        named = named_in(code)
        for name, at in analysis["names"].items():
            node_id = bindings.get(name)
            if node_id and name not in analysis["assigned"] and node_id in nodes:
                named.append((at, node_id))
        named.sort()
        named_ids = []
        for _at, node_id in named:
            if node_id not in named_ids:
                named_ids.append(node_id)

        # Jobs this call made: named in its output, not in its code, and made while it ran.
        # Only a job call makes other jobs; any call can make an External job, through csw.cs or a helper.
        made = []
        for _at, node_id in named_in(output_text):
            if node_id in claimed or node_id in named_ids or node_id in made or not _within(job_moment(node_id), start, end):
                continue
            if kind == "job" or is_external(node_id):
                made.append(node_id)
        claimed.update(made)
        external = [node_id for node_id in made if is_external(node_id)]

        for name, binding_kind, value in analysis["bindings"]:
            bindings.pop(name, None)
            if binding_kind == "literal" and value:
                bindings[name] = f"cs:{value}" if JOB_UID.fullmatch(value) else f"relion:{value}"
            elif binding_kind == "find" and value:
                bindings[name] = f"cs:{value}"
            elif binding_kind == "job" and len(made) == 1:
                bindings[name] = made[0]

        anchor = last_touched
        if made:
            last_touched = max(made, key=lambda node_id: _sort_moment(job_moment(node_id)))
        elif named_ids:
            last_touched = named_ids[-1]

        if kind == "job":
            open_group = None
        if not external and kind in ("job", "look"):
            continue

        # A call that made an External job is a code step, whatever else it did: the job has no other origin.
        references = tuple(node_id for node_id in named_ids if node_id not in made)
        after = anchor if not references and anchor is not None and anchor not in made else None
        links = (references, tuple(external), after)
        step = _step(call, analysis)
        if open_group is not None and open_group["links"] == links:
            open_group["steps"].append(step)
        else:
            open_group = {"links": links, "steps": [step], "images": []}
            groups.append(open_group)
        viewing = open_group
        created_by_agent.update(node_id[3:] for node_id in external)

    for group in groups:
        steps = group["steps"]
        references, made, after = group["links"]
        node_id = f"code:{steps[0]['item_id']}"
        if any(step["_running"] for step in steps):
            status = "running" if session_running else "unknown"
        else:
            status = "completed" if steps[-1]["ok"] is True else "failed"
        completed_at = steps[-1].get("_completed_at")
        for step in steps:
            step.pop("_running", None)
            step.pop("_completed_at", None)
        nodes[node_id] = _node(
            node_id,
            "code",
            "Code",
            type="code",
            type_title="Analysis code",
            title=_title(steps[0]),
            stage="analysis",
            status=status,
            created_at=steps[0]["created_at"],
            started_at=steps[0]["created_at"],
            completed_at=completed_at if status in ("completed", "failed") else None,
            details={"steps": steps, "images": group["images"][-MAX_IMAGES:]},
        )
        # References leave out the jobs a step made, so no pair gets arrows both ways.
        for source in references:
            edges.add(source, node_id, "reference")
        for target in made:
            edges.add(node_id, target, "reference", "created")
        if after is not None:
            edges.add(after, node_id, "after")
    return created_by_agent


def _title(step: dict[str, Any]) -> str:
    """The first sentence of the step's note, cut at a word, else its summary."""

    if not step["note"]:
        return step["summary"]
    sentence = re.split(r"(?<=[.!?])\s", step["note"], maxsplit=1)[0]
    if len(sentence) <= SUMMARY_LIMIT:
        return sentence
    cut = sentence[: SUMMARY_LIMIT - 3]
    if " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip(" ,;:") + "..."


def _step(call: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    code, truncated = _clip(str(call.get("code") or ""), CODE_LIMIT)
    output = call.get("output")
    done = isinstance(output, str)
    ok = call.get("ok")
    return {
        "item_id": call.get("item_id"),
        "tool": call.get("tool"),
        "summary": summarize(analysis),
        "lines": analysis["lines"],
        "writes": list(analysis["writes"]),
        "ok": (ok is True) if done else None,
        "created_at": call.get("created_at"),
        "code": code,
        "code_truncated": truncated,
        "output": _clip(output, OUTPUT_LIMIT)[0] if done else "",
        "note": _one_line(str(call.get("note") or ""), NOTE_LIMIT) if call.get("note") else "",
        "_running": not done,
        "_completed_at": call.get("completed_at"),
    }


# ------------------------------------------------------------- transcript
class _Transcript:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.last_id = 0
        self.calls: list[dict[str, Any]] = []
        self.by_call_id: dict[str, int] = {}
        # The call whose result was read last. A picture row follows the result of its view_image call,
        # which need not be the last call: a turn writes all its calls first, then each result.
        self.last_result: int | None = None
        # What the agent wrote in the current turn, for the calls that follow it.
        self.note = ""


_transcripts_lock = threading.Lock()
_transcripts: OrderedDict[tuple[str, str], _Transcript] = OrderedDict()


def _output_text(parsed: Any) -> tuple[bool | None, str]:
    if isinstance(parsed, dict):
        parts = [str(parsed.get(key) or "") for key in ("stdout", "stderr", "error", "traceback")]
        text = "\n".join(part.rstrip("\n") for part in parts if part.strip())
        ok = parsed.get("ok")
        return (ok if isinstance(ok, bool) else None), text
    return None, "" if parsed is None else str(parsed)


def _keep(text: str) -> str:
    if len(text) <= OUTPUT_KEEP_HEAD + OUTPUT_KEEP_TAIL:
        return text
    return f"{text[:OUTPUT_KEEP_HEAD]}\n...\n{text[-OUTPUT_KEEP_TAIL:]}"


def _connect(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(f"The session database {db_path} does not exist.")
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    connection.execute("PRAGMA query_only = ON")
    return connection


# Every JSON function sees only rows that hold valid JSON: a CASE decides the order of evaluation,
# where an AND would not, so one malformed row is skipped instead of failing each poll.
_VALID = "CASE WHEN json_valid(item.payload_json) THEN item.payload_json END"
CALL_ROWS = (
    "SELECT item.sequence, item.id, item.created_at, item.payload_json, NULL, NULL FROM conversation_items AS item "
    "WHERE item.session_id = ? AND item.id > ? AND item.id <= ? "
    f"AND json_extract({_VALID}, '$.type') IN ('function_call', 'function_call_output')"
)
# Pictures are found inside SQLite so their base64 data never leaves it.
PICTURE_ROWS = (
    "SELECT item.sequence, item.id, item.created_at, NULL, part.key, NULL "
    "FROM conversation_items AS item, json_each("
    f"COALESCE(CASE WHEN json_type({_VALID}, '$.content') = 'array' THEN item.payload_json END, '[]'), '$.content') AS part "
    "WHERE item.session_id = ? AND item.id > ? AND item.id <= ? "
    f"AND json_extract({_VALID}, '$.role') = 'user' "
    "AND CASE WHEN part.type = 'object' THEN json_extract(part.value, '$.type') END = 'input_image'"
)
_TEXTS = (
    "(SELECT group_concat(CASE WHEN part.type = 'object' THEN CASE WHEN json_extract(part.value, '$.type') "
    "IN ({kinds}) THEN json_extract(part.value, '$.text') END END, ' ') "
    "FROM json_each(COALESCE(CASE WHEN json_type({valid}, '$.{field}') = 'array' "
    "THEN json_extract(item.payload_json, '$.{field}') END, '[]')) AS part)"
)
# Only the readable text of the agent's turns: summary texts and message texts, never encrypted fields.
NOTE_ROWS = (
    "SELECT item.sequence, item.id, item.created_at, NULL, NULL, CASE "
    f"WHEN json_extract({_VALID}, '$.type') = 'reasoning' THEN "
    + _TEXTS.format(kinds="'summary_text'", valid=_VALID, field="summary")
    + f" WHEN json_type({_VALID}, '$.content') = 'text' THEN json_extract(item.payload_json, '$.content') ELSE "
    + _TEXTS.format(kinds="'output_text', 'text'", valid=_VALID, field="content")
    + " END FROM conversation_items AS item "
    "WHERE item.session_id = ? AND item.id > ? AND item.id <= ? "
    f"AND (json_extract({_VALID}, '$.type') = 'reasoning' OR json_extract({_VALID}, '$.role') = 'assistant')"
)


def read_tool_calls(db_path: str | Path, harness_session_id: str) -> list[dict[str, Any]]:
    """Tool calls of one harness session in order, read-only, as ``build_graph`` takes them.

    Each call is ``{"item_id", "tool", "code", "condition", "created_at", "ok",
    "output", "completed_at", "images", "note"}``. ``output`` is None while the
    call has no result. ``images`` lists, for a ``view_image`` call, the
    ``{"item_id", "index"}`` of each picture it added: the transcript item that
    holds it and the picture's place in that item's content. ``note`` is what the
    agent wrote in its turn before the call: the nearest reasoning summary or
    assistant message with no tool result between, at most 600 characters.

    Only rows newer than the last read are fetched; the parsed calls are cached.
    """

    path = Path(db_path).expanduser()
    key = (str(path.resolve()), str(harness_session_id))
    # The shared lock only finds the transcript; reading holds that transcript's own lock,
    # so a slow read of one session does not hold up the polls of the others.
    with _transcripts_lock:
        transcript = _transcripts.pop(key, None) or _Transcript()
        _transcripts[key] = transcript
        while len(_transcripts) > MAX_CACHED_TRANSCRIPTS:
            _transcripts.popitem(last=False)
    with transcript.lock, closing(_connect(path)) as connection:
        try:
            highest = connection.execute(
                "SELECT MAX(id) FROM conversation_items WHERE session_id = ?", (harness_session_id,)
            ).fetchone()[0] or 0
            if highest < transcript.last_id:
                # Another database at the same path: start over.
                transcript.reset()
            if highest > transcript.last_id:
                bounds = (harness_session_id, transcript.last_id, highest)
                rows = []
                for query in (CALL_ROWS, PICTURE_ROWS, NOTE_ROWS):
                    rows += connection.execute(query, bounds).fetchall()
                rows.sort(key=lambda row: (row[0], -1 if row[4] is None else row[4]))
                for _sequence, item_id, created_at, payload_json, image_index, note in rows:
                    _add_row(transcript, item_id, created_at, payload_json, image_index, note)
                transcript.last_id = highest
        except BaseException:
            # A read that stops halfway would leave rows that the next read adds again.
            transcript.reset()
            raise
        return [{**call, "images": list(call["images"])} for call in transcript.calls]


def _add_row(
    transcript: _Transcript, item_id: int, created_at: str, payload_json: str | None, image_index: int | None, note: str | None
) -> None:
    if payload_json is None and image_index is None:
        text = " ".join(str(note or "").split())
        if text:
            transcript.note = _one_line(text, NOTE_LIMIT)
        return
    if image_index is not None:
        index = transcript.last_result
        if index is not None and transcript.calls[index]["tool"] == VIEW_TOOL:
            transcript.calls[index]["images"].append({"item_id": item_id, "index": int(image_index)})
        return
    try:
        payload = json.loads(payload_json or "")
    except ValueError:
        return
    if not isinstance(payload, dict):
        return
    if payload.get("type") == "function_call":
        arguments = payload.get("arguments")
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
        except ValueError:
            args = None
        args = args if isinstance(args, dict) else {}
        call_id = str(payload.get("call_id") or payload.get("id") or "")
        transcript.by_call_id[call_id] = len(transcript.calls)
        transcript.calls.append(
            {
                "item_id": item_id,
                "tool": str(payload.get("name") or ""),
                "code": args.get("code") if isinstance(args.get("code"), str) else "",
                "condition": args.get("condition") if isinstance(args.get("condition"), str) else "",
                "created_at": created_at,
                "ok": None,
                "output": None,
                "completed_at": None,
                "images": [],
                "note": transcript.note,
            }
        )
        return
    index = transcript.by_call_id.pop(str(payload.get("call_id") or ""), None)
    if index is None:
        return
    output = payload.get("output")
    try:
        parsed = json.loads(output) if isinstance(output, str) else output
    except ValueError:
        parsed = output
    ok, text = _output_text(parsed)
    transcript.calls[index].update({"ok": ok, "output": _keep(text), "completed_at": created_at})
    transcript.last_result = index
    # A result ends the turn, so its text is no longer the note of what comes next.
    transcript.note = ""


# ----------------------------------------------------------------- sources
def relion_entries(
    rows: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]], harness_session_id: str | None
) -> tuple[list[dict[str, Any]], int]:
    """RELION records of this session as ``build_graph`` takes them, and the number of unreadable ones.

    Records live per project folder, so a record that names another session is left out.
    """

    entries = []
    unreadable = 0
    for job_id, record, state in rows:
        if record is None or state is None:
            unreadable += 1
            continue
        owner = record.get("session_id")
        if owner and harness_session_id and str(owner) != str(harness_session_id):
            continue
        entry = {
            "id": job_id,
            "record": record,
            "state": state,
            "resolution_A": state.get("resolution_A"),
            "map_sources": state.get("map_sources") or {},
        }
        try:
            # A record with values of the wrong kind counts as unreadable, not as a failed graph.
            json.dumps(_relion_node(entry), allow_nan=False)
        except Exception:
            unreadable += 1
            continue
        entries.append(entry)
    return entries, unreadable


def _guarded_graph(
    jobs: list[dict[str, Any]],
    records: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
    running: bool,
    sources: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """``build_graph``, leaving out the source that makes it fail.

    Each source is first left out alone, so a working source is not dropped for another's fault.
    """

    inputs = {"relion": records, "code": tool_calls, "cryosparc": jobs}
    tries = [()] + [(name,) for name in inputs] + [("relion", "code"), ("relion", "code", "cryosparc")]
    for dropped in tries:
        kept = {name: ([] if name in dropped else value) for name, value in inputs.items()}
        try:
            graph = build_graph(kept["cryosparc"], kept["relion"], kept["code"], session_running=running)
            # The response refuses NaN and infinity, so a source that carries one is left out here.
            json.dumps(graph, allow_nan=False)
        except Exception:
            continue
        for name in dropped:
            label = {"relion": "RELION jobs", "code": "code steps", "cryosparc": "CryoSPARC jobs"}[name]
            sources[name].update({"ok": False, "warning": f"The {label} could not be drawn and are left out."})
        return graph
    return {"nodes": [], "edges": []}


def session_graph(session: dict[str, Any]) -> dict[str, Any]:
    """The route's answer for one reconstruction session."""

    # Imported here so that build_graph and read_tool_calls load without the server state.
    from . import cryosparc_jobs, relion_bridge
    from .cryosparc_jobs import CryoSPARCError
    from .state import processes, trace_reader

    sources: dict[str, dict[str, Any]] = {
        "cryosparc": {"ok": True, "from": None, "warning": None},
        "relion": {"ok": True, "root": None, "warning": None},
        "code": {"ok": True, "warning": None},
    }
    bound = cryosparc_jobs.binding(session)
    if bound is None:
        return {
            "project_uid": None,
            "workspace_uid": None,
            "cryosparc_url": None,
            "reason": "The reconstruction agent has not created its CryoSPARC project yet.",
            "sources": sources,
            "nodes": [],
            "edges": [],
        }

    jobs: list[dict[str, Any]] = []
    cryosparc_url = bound.cryosparc_url
    project_dir: Path | None = None
    try:
        listing = cryosparc_jobs.list_jobs(session)
        jobs = listing["jobs"]
        cryosparc_url = listing.get("cryosparc_url") or cryosparc_url
        sources["cryosparc"].update({"from": listing.get("source"), "warning": listing.get("warning")})
        if listing.get("project_dir_readable") and listing.get("project_dir"):
            project_dir = Path(listing["project_dir"])
    except CryoSPARCError as exc:
        sources["cryosparc"].update({"ok": False, "warning": exc.message})
    except Exception as exc:
        sources["cryosparc"].update({"ok": False, "warning": f"The CryoSPARC jobs could not be read: {exc}"})
    if project_dir is None:
        try:
            project_dir = cryosparc_jobs.project_dir_for_session(session)
        except Exception:
            project_dir = None

    harness_id = session.get("harness_session_id")
    records: list[dict[str, Any]] = []
    relion_setting = (session.get("config") or {}).get("relion")
    relion_setting = relion_setting if isinstance(relion_setting, dict) else {}
    try:
        if project_dir is None:
            if relion_setting.get("enabled"):
                sources["relion"].update(
                    {"ok": False, "warning": "The project folder is not readable from this computer, so RELION jobs are not shown."}
                )
        else:
            root = relion_bridge.relion_root(project_dir, relion_setting.get("workdir"))
            if root.is_dir():
                sources["relion"]["root"] = str(root)
                records, unreadable = relion_entries(relion_bridge.list_records(root, project_dir), harness_id)
                if unreadable:
                    sources["relion"]["warning"] = (
                        f"{unreadable} RELION job {'record' if unreadable == 1 else 'records'} could not be read and "
                        f"{'is' if unreadable == 1 else 'are'} not shown."
                    )
    except Exception as exc:
        records = []
        sources["relion"].update({"ok": False, "warning": f"The RELION folder could not be read: {exc}"})

    tool_calls: list[dict[str, Any]] = []
    if harness_id:
        try:
            tool_calls = read_tool_calls(trace_reader.path, harness_id)
        except Exception as exc:
            sources["code"].update({"ok": False, "warning": f"The transcript could not be read: {exc}"})

    running = bool(processes.status(session["id"]).get("running"))
    graph = _guarded_graph(jobs, records, tool_calls, running, sources)
    return {
        "project_uid": bound.project_uid,
        "workspace_uid": bound.workspace_uid,
        "cryosparc_url": cryosparc_url,
        "sources": sources,
        "nodes": graph["nodes"],
        "edges": graph["edges"],
    }

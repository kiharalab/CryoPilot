"""Functions that show files in the CryoPilot app's panels and read what the panels show.

The app keeps the panel state; these functions ask it through the environment's
hooks (``app_request``) and return its answer. Outside the app they raise a
ToolError. Every path must be inside the project workspace.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from modeling_env import EnvHooks, Result, ToolError, active_context

_DEFAULT_HOOKS = EnvHooks()
REQUEST_TIMEOUT = 30.0
SNAPSHOT_TIMEOUT = 40.0


def _context():
    context = active_context()
    if context is None:
        raise ToolError("The app panels are not connected: this function works only in a modeling session "
                        "of the CryoPilot app.")
    return context


def _ask(kind: str, payload: dict[str, Any], timeout: float = REQUEST_TIMEOUT) -> dict[str, Any]:
    hooks = _context().hooks
    request = getattr(hooks, "app_request", None) or _DEFAULT_HOOKS.app_request
    return request(kind, payload, timeout)


def _workspace_path(path: Any, what: str) -> str:
    """`path` relative to the workspace; it must exist and stay inside the workspace."""

    context = _context()
    text = str(path or "").strip()
    if not text:
        raise ToolError(f"A {what} path is required.")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = context.workspace / candidate
    resolved = candidate.resolve()
    try:
        relative = resolved.relative_to(context.workspace)
    except ValueError:
        raise ToolError(f"{text} is outside the project workspace; the app shows workspace files only.") from None
    if not resolved.is_file():
        raise FileNotFoundError(f"No such file: {text}")
    return relative.as_posix()


def _optional(path: Any, what: str) -> str:
    return _workspace_path(path, what) if str(path or "").strip() else ""


def _browser_note(answer: dict[str, Any]) -> str:
    return "" if answer.get("browser_open") else (
        "\nNo browser has this session open now; the panels show this when the user opens the session."
    )


def show_in_viewer(model_path="", map_path="", contour=0.0, sigma=None, focus="", color="chain", replace=True):
    """Show a model, a map, or both in the app's Viewer tab, for the user to look at with you.

    The Viewer tab comes forward. The user can turn the model, change the contour, and
    pick residues; `panel_state()` reads what they did. Use it to point the user at what
    you are talking about, for example a weak region with its density. To change only
    the level of a map that is shown, call it again with the same files and the new level.

    Give the level as `sigma` when you talk about σ: it is the scale of the Viewer's level
    control and of the sigma that `panel_state()` reports. For a large map the Viewer shows
    a binned copy, so σ computed from the full map differs from the Viewer's σ.

    Returns: shown (kind, path, level or sigma), replaced, focus, browser_open.

    Example: `show_in_viewer("final_model.cif", "map.mrc", sigma=3.5, focus="A:40-60")`

    Args:
        model_path: PDB or mmCIF model in the workspace.
        map_path: MRC/MAP map in the workspace, in the same frame as the model.
        contour: Absolute map level; 0 lets the viewer choose (the level enclosing ~1% of voxels).
        sigma: Map level in σ above the mean, as the Viewer shows it; use this or contour.
        focus: Chain "A", residue "A:45", or range "A:40-60" to centre on; needs a model.
        color: Model colouring: chain, daq (B-factors hold DAQ scores, as in run_daq's aa.cif),
            bfactor, plddt, secondary, rainbow, entity, residue, hydrophobicity, or element.
        replace: True clears the viewer first; False adds to what is shown.
    """
    payload = {"model_path": _optional(model_path, "model"), "map_path": _optional(map_path, "map"),
               "contour": float(contour or 0.0), "focus": str(focus or ""), "color": str(color or "chain"),
               "replace": bool(replace)}
    if not payload["model_path"] and not payload["map_path"]:
        raise ToolError("Give a model_path, a map_path, or both.")
    if sigma is not None:
        if payload["contour"]:
            raise ToolError("Give the level as contour (absolute) or as sigma, not both.")
        payload["sigma"] = float(sigma)

    def level(item):
        if "sigma" in item:
            return f" at {item['sigma']:g} sigma"
        return f" at {item['level']:g}" if "level" in item else ""

    answer = _ask("show_viewer", payload)
    shown = ", ".join(f"{item['kind']} {item['path']}{level(item)}" for item in answer.get("shown") or [])
    summary = f"Viewer shows {shown}" + (f", focused on {focus}" if focus else "") + "." + _browser_note(answer)
    return Result(answer, summary=summary)


def show_daq(scores_path="", model_path="", map_path="", metric="aa_mean", focus=""):
    """Show DAQ scores in the app's DAQ tab and colour the scored model by them in the Viewer.

    `scores_path` is a DAQ score table: run_daq's daq_scores.csv, or any CSV with the
    columns chain, residue_number, and aa (residue_name, ca, ss, total are optional). A
    table you wrote yourself needs `model_path` (and `map_path`) to colour the model.
    With only `model_path` and `map_path`, the newest run_daq result for that pair is
    shown; if there is none, run run_daq first. The DAQ tab comes forward, and the user
    can click a residue on the profile to fly to it.

    Returns: scores_path, model_path, map_path, coloured_model, summary (per-chain means
    and the weakest regions of the 19-residue mean AA DAQ), browser_open.

    Example: `show_daq("outputs/daq/final/candidate_001/daq_scores.csv", focus="H:95-102")`

    Args:
        scores_path: DAQ score table (CSV) in the workspace.
        model_path: The scored model, when the table does not name it, or to find a run_daq result.
        map_path: The map the model was scored against.
        metric: aa_mean (the 19-residue mean, the default) or aa (raw scores) for the colours.
        focus: Chain "A", residue "A:45", or range "A:40-60" to centre the Viewer on.
    """
    payload = {"scores_path": _optional(scores_path, "DAQ score table"), "model_path": _optional(model_path, "model"),
               "map_path": _optional(map_path, "map"), "metric": str(metric or "aa_mean"), "focus": str(focus or "")}
    if not payload["scores_path"] and not payload["model_path"]:
        raise ToolError("Give scores_path, or the model_path (and map_path) that run_daq scored.")
    answer = _ask("show_daq", payload)
    summary = answer.get("summary") or {}
    lines = [f"DAQ tab shows {answer.get('scores_path')}: {summary.get('scored')} of {summary.get('residues')} residues scored, "
             f"mean 19-residue AA DAQ {summary.get('mean_19_residue_aa')}."]
    weakest = summary.get("weakest_regions") or []
    if weakest:
        lines.append("Weakest regions: " + ", ".join(f"{item['region']} ({item['lowest_mean']})" for item in weakest[:5]))
    if answer.get("note"):
        lines.append(answer["note"])
    return Result(answer, summary="\n".join(lines) + _browser_note(answer))


def show_sequence(path, chains=None):
    """Show a FASTA file in the app's Sequence tab.

    The user can click a residue to select it in the Viewer when a model with a matching
    chain is shown; the app matches residues by sequence, so numbering may differ.

    Returns: path, records (name, length, chains), truncated, browser_open.

    Example: `show_sequence("inputs/fab.fasta", chains={"heavy": "H", "light": "L"})`

    Args:
        path: FASTA file in the workspace.
        chains: Optional {record name: chain id} for records whose header names no chain.
    """
    if chains is not None and not isinstance(chains, dict):
        raise ToolError("chains maps record names to chain ids, for example {'heavy': 'H'}.")
    answer = _ask("show_sequence", {"path": _workspace_path(path, "sequence file"), "chains": chains or None})
    records = answer.get("records") or []
    summary = (f"Sequence tab shows {answer.get('path')}: " + ", ".join(
        f"{record['name'][:40]} ({record['length']} aa)" for record in records[:6])
        + (f" and {len(records) - 6} more" if len(records) > 6 else "") + "." + _browser_note(answer))
    return Result(answer, summary=summary)


def show_alignment(path):
    """Show a multiple sequence alignment in the app's MSA tab.

    Reads A3M (lowercase insertions are dropped, so columns follow the query), Stockholm,
    Clustal, and aligned FASTA. The first sequence is the query.

    Returns: path, format, sequences, columns, query (name, length),
    median_identity_to_query, truncated, browser_open.

    Example: `show_alignment("msa/heavy_chain.a3m")`

    Args:
        path: Alignment file in the workspace.
    """
    answer = _ask("show_alignment", {"path": _workspace_path(path, "alignment")})
    summary = (f"MSA tab shows {answer.get('path')}: {answer.get('sequences')} sequences x {answer.get('columns')} columns, "
               f"median identity to the query {answer.get('median_identity_to_query')}."
               + (" (first sequences only)" if answer.get("truncated") else "") + _browser_note(answer))
    return Result(answer, summary=summary)


def panel_state():
    """Read what the app's panels show now, including what the user changed or picked.

    Returns: tab; viewer (layers with path, contour or sigma, visibility, colour; the
    focused_residue the user last clicked; selection); daq (scores_path, model_path,
    map_path, per-chain means, weakest_regions) or None; sequence and msa (path, cursor)
    or None; browser_open.

    Example: `state = panel_state(); print(state["viewer"]["focused_residue"])`
    """
    answer = _ask("read", {})
    viewer = answer.get("viewer") or {}
    lines = [f"Tab: {answer.get('tab') or 'not set'}; browser open: {answer.get('browser_open')}."]
    for layer in viewer.get("layers") or []:
        where = layer.get("path") or layer.get("daq_scores") or layer.get("url")
        level = f", contour {layer['contour']:g}" if layer.get("contour") is not None else (
            f", {layer['sigma']:g} sigma" if layer.get("sigma") is not None else "")
        lines.append(f"Viewer {layer['kind']}: {where}{level}" + ("" if layer.get("visible", True) else " (hidden)"))
    focused = viewer.get("focused_residue")
    if focused:
        lines.append(f"User focused {focused.get('chain')}:{focused.get('resnum')} {focused.get('resname') or ''}".rstrip())
    selection = viewer.get("selection") or {}
    if selection.get("count"):
        lines.append(f"Selection: {selection['count']} residues")
    if answer.get("daq"):
        daq = answer["daq"]
        lines.append(f"DAQ: {daq.get('scores_path')}, mean 19-residue AA {daq.get('mean_19_residue_aa')}")
    for name in ("sequence", "msa"):
        if answer.get(name):
            lines.append(f"{name.upper() if name == 'msa' else 'Sequence'}: {answer[name]['path']}")
    return Result(answer, summary="\n".join(lines))


def daq_panel_scores(chain="", residues="", limit=200):
    """Per-residue DAQ scores of the result the DAQ tab shows, for one chain or range.

    Each row has chain, resnum, icode, resname, scored, aa (raw), aa_mean (19-residue
    mean), ca, ss, and total. Unscored residues have None.

    Example: `rows = daq_panel_scores("H", "95-102")["rows"]`

    Args:
        chain: Chain id; empty for every chain.
        residues: Residue number "45" or range "40-60"; empty for all.
        limit: Most rows to return (at most 400).
    """
    answer = _ask("daq_scores", {"chain": str(chain or ""), "residues": str(residues or ""), "limit": int(limit)})
    summary = (f"{answer.get('returned')} of {answer.get('matched')} residues from {answer.get('scores_path')}; "
               "rows are in result['rows'].")
    return Result(answer, summary=summary)


def viewer_snapshot(output_path=""):
    """Capture the app's Viewer as the user sees it and show you the picture.

    Needs a browser with the session open. Without one, use render_map_model or
    render_pdb, which draw without the app.

    Returns: image_path (workspace-relative PNG), layers.

    Example: `viewer_snapshot()`

    Args:
        output_path: PNG path in the workspace; empty writes outputs/viewer/snapshot_<time>.png.
    """
    output = str(output_path or "").strip()
    if output:
        context = _context()
        target = (Path(output) if Path(output).is_absolute() else context.workspace / output).resolve()
        try:
            output = target.relative_to(context.workspace).as_posix()
        except ValueError:
            raise ToolError(f"{output_path} is outside the project workspace.") from None
    answer = _ask("snapshot", {"output_path": output}, SNAPSHOT_TIMEOUT)
    image = _context().workspace / answer["image_path"]
    return Result(answer, summary=f"Viewer picture: {answer['image_path']}", images=[str(image)])

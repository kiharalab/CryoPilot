"""What the workbench panels show, kept by the server for each session.

The Viewer, DAQ, Sequence, and MSA panels of a session have one stored state
(table ``workbench_state``). Browsers send what the user changes (``PUT
/api/sessions/{id}/workbench``); the modeling agent's panel functions send
``app_request`` events through its driver and get an ``app_reply`` back. Every
change is published on the session's event stream as ``{"type": "workbench"}``,
so each open browser shows the same panels, and a reload shows them again.

State (every key optional):
    tab        the tab the last agent request brought forward
    reveal     counter; goes up when an agent request should bring ``tab`` forward
    viewer     {layers: [layer], focus_request: {id, key, chain, start, end} | null,
                focus: {key, chain, resnum, icode, resname} | null,
                selection: {count, residues: [...]}}
               layer = the viewer request that loads it ({key, kind, url, label, format, color,
               colorMode, daqDomain, sigma, level, style, opacity}) plus visible, status, source
    daq        {path, metric, shown, model, map}: the result the DAQ tab shows (paths
               workspace-relative); ``model`` and ``map`` name the scored files when the
               table has no metadata of its own
    sequence   {root, path, chains: {record name: chain}, cursor: {record, index} | null}
    msa        {root, path, cursor: {row, column} | null}

Agent paths are relative to the project's modeling workspace and must stay in it.
"""

from __future__ import annotations

import base64
import csv
import math
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from . import daq, sequences
from . import files as file_roots
from .state import bus, processes, store
from .store import NotFound

TABS = ("viewer", "maps", "workflow", "daq", "sequence", "msa", "files")
LAYER_KINDS = ("structure", "volume")
COLOR_MODES = ("chain", "daq", "bfactor", "plddt", "entity", "secondary", "rainbow", "residue", "hydrophobicity", "element")
MAP_STYLES = ("surface", "mesh")
MODEL_STYLES = ("cartoon", "sticks", "both", "putty", "spheres", "surface")
FORMATS = ("pdb", "mmcif", "bcif", "ccp4", "dscif")
STATUSES = ("loading", "ready", "error")
MAX_LAYERS = 24
MAX_TEXT = 300
MAX_SELECTION = 200
DAQ_MODEL_KEY = "daq-model"
DAQ_MAP_KEY = "daq-map"
DAQ_DOMAIN = [-1.5, 1.5]
SNAPSHOT_TIMEOUT = 25.0
MAX_SNAPSHOT_BYTES = 20 * 1024 * 1024
MAX_SCORE_ROWS = 400
REGION_LIMIT = 8


class WorkbenchError(ValueError):
    """A request the panels cannot carry out; the message says why."""


# ------------------------------------------------------------------ helpers
def _text(value: Any, limit: int = MAX_TEXT) -> str:
    return str(value if value is not None else "")[:limit]


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_url(url: Any) -> str | None:
    """Only this server's own API, or an https download (PDB and EMDB entries)."""

    text = _text(url, 2000)
    if text.startswith("/api/") or text.startswith("https://"):
        return text
    return None


def _residue(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    resnum = _int(raw.get("resnum"))
    if resnum is None:
        return None
    return {
        "key": _text(raw.get("key"), 200),
        "chain": _text(raw.get("chain"), 8),
        "resnum": resnum,
        "icode": _text(raw.get("icode"), 4),
        "resname": _text(raw.get("resname"), 8),
    }


def _layer(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or raw.get("kind") not in LAYER_KINDS:
        return None
    url = _safe_url(raw.get("url"))
    key = _text(raw.get("key"), 200)
    if not url or not key:
        return None  # files dropped on the canvas (blob: URLs) stay in that browser
    layer: dict[str, Any] = {"key": key, "kind": raw["kind"], "url": url, "label": _text(raw.get("label"), 200)}
    if raw.get("format") in FORMATS:
        layer["format"] = raw["format"]
    color = raw.get("color")
    if isinstance(color, (int, float)) and not isinstance(color, bool) and 0 <= color <= 0xFFFFFF:
        layer["color"] = int(color)
    elif isinstance(color, str) and (color in COLOR_MODES or re.fullmatch(r"#[0-9a-fA-F]{6}", color)):
        layer["color"] = color
    if raw.get("colorMode") in COLOR_MODES:
        layer["colorMode"] = raw["colorMode"]
    domain = raw.get("daqDomain")
    if isinstance(domain, list) and len(domain) == 2 and all(_number(value) is not None for value in domain):
        layer["daqDomain"] = [float(domain[0]), float(domain[1])]
    for name in ("sigma", "level"):
        value = _number(raw.get(name))
        if value is not None:
            layer[name] = round(value, 4)
    opacity = _number(raw.get("opacity"))
    if opacity is not None:
        layer["opacity"] = round(min(1.0, max(0.05, opacity)), 3)
    styles = MAP_STYLES if raw["kind"] == "volume" else MODEL_STYLES
    if raw.get("style") in styles:
        layer["style"] = raw["style"]
    layer["visible"] = raw.get("visible") is not False
    if raw.get("status") in STATUSES:
        layer["status"] = raw["status"]
    layer["source"] = "agent" if raw.get("source") == "agent" else "user"
    return layer


def _viewer(raw: Any, previous: dict[str, Any]) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    layers = []
    seen = set()
    for entry in raw.get("layers") or []:
        layer = _layer(entry)
        if layer and layer["key"] not in seen:
            seen.add(layer["key"])
            layers.append(layer)
        if len(layers) >= MAX_LAYERS:
            break
    selection = raw.get("selection") if isinstance(raw.get("selection"), dict) else {}
    residues = [residue for residue in map(_residue, selection.get("residues") or []) if residue][:MAX_SELECTION]
    return {
        "layers": layers,
        # Browsers do not set focus requests: those come from the agent and stay until it sends another.
        "focus_request": previous.get("focus_request"),
        "focus": _residue(raw.get("focus")),
        "selection": {"count": max(len(residues), _int(selection.get("count")) or 0), "residues": residues},
    }


def _relative_path(value: Any) -> str | None:
    """A workspace-relative path as a browser may store it: no absolute paths, no '..'."""

    text = _text(value, 1000).strip()
    if not text or text.startswith(("/", "~")) or "\\" in text or ".." in text.split("/"):
        return None
    return text


def _daq_panel(raw: Any, previous: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not _relative_path(raw.get("path")):
        return None
    panel = {
        "path": _relative_path(raw["path"]),
        "metric": raw.get("metric") if raw.get("metric") in ("aa_mean", "aa") else "aa_mean",
        "shown": bool(raw.get("shown")),
    }
    if raw.get("follow_latest"):
        panel["follow_latest"] = True
    # The scored model and map an agent named stay with the table.
    if previous and previous.get("path") == panel["path"]:
        for name in ("model", "map"):
            if previous.get(name):
                panel[name] = previous[name]
    return panel


def _file_panel(raw: Any, previous: dict[str, Any] | None, cursor_keys: tuple[str, str]) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not raw.get("path") or not raw.get("root"):
        return None
    panel: dict[str, Any] = {"root": _text(raw["root"], 200), "path": _text(raw["path"], 1000)}
    cursor = raw.get("cursor")
    if isinstance(cursor, dict) and all(_int(cursor.get(key)) is not None for key in cursor_keys):
        panel["cursor"] = {key: _int(cursor[key]) for key in cursor_keys}
    else:
        panel["cursor"] = None
    chains = raw.get("chains")
    if isinstance(chains, dict):
        panel["chains"] = {_text(name, 200): _text(chain, 8) for name, chain in list(chains.items())[:100] if chain}
    elif previous and previous.get("path") == panel["path"] and previous.get("chains"):
        panel["chains"] = previous["chains"]
    return panel


def _session_workspace(session: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    project = store.get_project(session["project_id"])
    file_roots.ensure_project_dirs(project["slug"])
    return project, file_roots.modeling_workspace(project["slug"]).resolve()


def _belongs_to_project(url: str, project_id: str) -> bool:
    if url.startswith("https://"):
        return True
    path = urlsplit(url).path
    if path in (f"/api/projects/{project_id}/files/raw", f"/api/projects/{project_id}/daq/structure"):
        return True
    match = re.fullmatch(r"/api/sessions/([^/]+)/cryosparc/volume", path)
    if match:
        try:
            return store.get_session(match[1])["project_id"] == project_id
        except NotFound:
            pass
    return False


def _scoped(state: dict[str, Any], project_id: str) -> dict[str, Any]:
    """Discard foreign layers and their picks from pre-0.6.7 workbench saves."""
    layers = (state.get("viewer") or {}).get("layers") or []
    local = [layer for layer in layers if _belongs_to_project(layer["url"], project_id)]
    if len(local) != len(layers):
        return {**state, "viewer": {"layers": local}}
    return state


def state_view(session_id: str) -> dict[str, Any]:
    revision, state = store.get_workbench(session_id)
    return {**_scoped(state, store.get_session(session_id)["project_id"]), "revision": revision}


def _publish(session_id: str, revision: int, state: dict[str, Any], origin: str) -> None:
    state = _scoped(state, store.get_session(session_id)["project_id"])
    bus.publish(session_id, {"type": "workbench", "state": {**state, "revision": revision}, "origin": origin})


# ------------------------------------------------------------- from browsers
def client_update(session: dict[str, Any], client_id: str, panels: dict[str, Any], revision: int | None = None) -> dict[str, Any]:
    """Merge what a browser reports. Panels it leaves out keep their stored state."""

    if not isinstance(panels, dict):
        raise WorkbenchError("Send the panels as an object")

    def change(state: dict[str, Any]) -> dict[str, Any]:
        if "viewer" in panels:
            state["viewer"] = _viewer(panels["viewer"], state.get("viewer") or {})
            if any(not _belongs_to_project(layer["url"], session["project_id"]) for layer in state["viewer"]["layers"]):
                raise WorkbenchError("A viewer layer does not belong to this project.")
        if "daq" in panels:
            state["daq"] = _daq_panel(panels["daq"], state.get("daq"))
        if "sequence" in panels:
            state["sequence"] = _file_panel(panels["sequence"], state.get("sequence"), ("record", "index"))
        if "msa" in panels:
            state["msa"] = _file_panel(panels["msa"], state.get("msa"), ("row", "column"))
        if panels.get("tab") in TABS:
            state["tab"] = panels["tab"]
        return state

    expected = revision
    revision, state, changed = store.update_workbench(session["id"], change, expected_revision=expected)
    state = _scoped(state, session["project_id"])
    if not changed and expected is not None and revision != expected:
        return {**state, "revision": revision, "conflict": True}
    if changed:
        _publish(session["id"], revision, state, _text(client_id, 100) or "user")
    return {**state, "revision": revision}


# --------------------------------------------------------------- from agents
def _workspace_file(workspace: Path, relative: Any, what: str, suffixes: tuple[str, ...]) -> str:
    text = str(relative or "").strip()
    if not text:
        raise WorkbenchError(f"A {what} path is required")
    try:
        path = file_roots.confine(workspace, text)
    except ValueError:
        raise WorkbenchError(f"{text} is outside this project's modeling workspace") from None
    if not path.is_file():
        raise WorkbenchError(f"No such file: {text}")
    if suffixes and not path.name.lower().removesuffix(".gz").endswith(suffixes):
        raise WorkbenchError(f"{text} is not a {what} ({', '.join(suffixes)})")
    return path.relative_to(workspace).as_posix()


def _file_url(project: dict[str, Any], relative: str, *, preview: bool = False) -> str:
    query = {"root": "modeling", "path": relative}
    if preview:
        query["preview"] = "1"
    return f"/api/projects/{project['id']}/files/raw?{urlencode(query)}"


def _daq_url(project: dict[str, Any], table: str, metric: str) -> str:
    query = {"path": table, "metric": metric, "window": str(daq.DEFAULT_WINDOW)}
    return f"/api/projects/{project['id']}/daq/structure?{urlencode(query)}"


def parse_focus(text: Any) -> dict[str, Any] | None:
    """'A' (a chain), 'A:45' (a residue), or 'A:40-60' (a range); None for ''."""

    value = str(text or "").strip()
    if not value:
        return None
    match = re.fullmatch(r"([A-Za-z0-9]{1,4})(?::(-?\d+)(?:\s*-\s*(-?\d+))?)?", value)
    if not match:
        raise WorkbenchError(f"Focus {value!r} is not 'A', 'A:45', or 'A:40-60'")
    chain, start, end = match.group(1), match.group(2), match.group(3)
    first = int(start) if start else None
    focus = {"chain": chain, "start": first, "end": int(end) if end else first}
    if focus["start"] is not None and focus["end"] is not None and focus["end"] < focus["start"]:
        raise WorkbenchError(f"Focus {value!r} ends before it starts")
    return focus


def _focus_request(key: str, focus: dict[str, Any] | None) -> dict[str, Any] | None:
    return {"id": uuid.uuid4().hex[:12], "key": key, **focus} if focus else None


def _reveal(state: dict[str, Any], tab: str) -> None:
    state["tab"] = tab
    state["reveal"] = int(state.get("reveal") or 0) + 1


def _show_viewer(session, project, workspace, payload) -> dict[str, Any]:
    model = payload.get("model_path")
    density = payload.get("map_path")
    if not model and not density:
        raise WorkbenchError("Give a model_path, a map_path, or both")
    model_rel = _workspace_file(workspace, model, "model", daq.MODEL_SUFFIXES) if model else None
    map_rel = _workspace_file(workspace, density, "map", (".mrc", ".map", ".ccp4")) if density else None
    color = payload.get("color") or "chain"
    if color not in COLOR_MODES:
        raise WorkbenchError(f"Unknown colour {color!r}; use one of {', '.join(COLOR_MODES)}")
    focus = parse_focus(payload.get("focus"))
    if focus and not model_rel:
        raise WorkbenchError("Focus needs a model")
    contour = _number(payload.get("contour"))
    sigma = _number(payload.get("sigma"))
    if contour and sigma is not None:
        raise WorkbenchError("Give the level as contour (absolute) or as sigma, not both")
    if sigma is not None and not map_rel:
        raise WorkbenchError("A sigma level needs a map")
    layers = []
    if model_rel:
        layer = {"key": f"file:modeling:{model_rel}", "kind": "structure", "url": _file_url(project, model_rel),
                 "label": Path(model_rel).name, "colorMode": color, "visible": True, "source": "agent"}
        if color == "daq":
            layer.update({"color": "daq", "daqDomain": list(DAQ_DOMAIN)})
        layers.append(layer)
    if map_rel:
        layer = {"key": f"file:modeling:{map_rel}", "kind": "volume", "url": _file_url(project, map_rel, preview=True),
                 "label": Path(map_rel).name, "visible": True, "source": "agent"}
        if sigma is not None:
            layer["sigma"] = round(sigma, 3)
        elif contour is not None and contour != 0:
            layer["level"] = contour
        layers.append(layer)
    replace = payload.get("replace", True) is not False

    def change(state):
        viewer = state.get("viewer") or {}
        kept = [] if replace else [layer for layer in viewer.get("layers") or [] if layer["key"] not in {entry["key"] for entry in layers}]
        state["viewer"] = {
            **viewer,
            "layers": (kept + layers)[-MAX_LAYERS:],
            "focus_request": _focus_request(layers[0]["key"], focus) if focus else None if replace else viewer.get("focus_request"),
        }
        _reveal(state, "viewer")
        return state

    revision, state, _ = store.update_workbench(session["id"], change)
    _publish(session["id"], revision, state, "agent")
    return {"shown": [{"kind": layer["kind"], "path": model_rel if layer["kind"] == "structure" else map_rel,
                       **{name: layer[name] for name in ("level", "sigma") if name in layer}} for layer in layers],
            "replaced": replace, "focus": focus, "browser_open": bus.has_subscribers(session["id"])}


def daq_links(project_id: str) -> dict[str, dict[str, str]]:
    """DAQ tables shown in the DAQ tab of any session of the project, with the model and map an agent named."""

    links: dict[str, dict[str, str]] = {}
    for state in store.project_workbenches(project_id):
        panel = state.get("daq") if isinstance(state, dict) else None
        if isinstance(panel, dict) and panel.get("path"):
            links[panel["path"]] = {name: panel[name] for name in ("model", "map") if panel.get(name)}
    return links


def _matching_table(workspace: Path, model_rel: str, map_rel: str | None) -> str:
    for result in daq.list_results(workspace):
        if result.get("model_relative") == model_rel and (map_rel is None or result.get("map_relative") == map_rel):
            return result["path"]
    raise WorkbenchError(
        f"No DAQ result scores {model_rel}" + (f" against {map_rel}" if map_rel else "")
        + ". Run run_daq(model_path, map_path, contour=...) first, then show its scoreTable."
    )


def _show_daq(session, project, workspace, payload) -> dict[str, Any]:
    scores = payload.get("scores_path")
    model_rel = _workspace_file(workspace, payload["model_path"], "model", daq.MODEL_SUFFIXES) if payload.get("model_path") else None
    map_rel = _workspace_file(workspace, payload["map_path"], "map", (".mrc", ".map", ".ccp4")) if payload.get("map_path") else None
    if scores:
        table_rel = _workspace_file(workspace, scores, "DAQ score table", (".csv",))
    elif model_rel:
        table_rel = _matching_table(workspace, model_rel, map_rel)
    else:
        raise WorkbenchError("Give scores_path, or the model_path (and map_path) that run_daq scored")
    table = workspace / table_rel
    link = {name: value for name, value in (("model", model_rel), ("map", map_rel)) if value}
    try:
        summary = daq.describe(workspace, table, link=link)
    except (OSError, ValueError, csv.Error) as exc:
        raise WorkbenchError(f"{table_rel} cannot be read as DAQ scores: {exc}") from None
    if not summary["scored_count"]:
        raise WorkbenchError(f"{table_rel} has no scored residues")
    metric = payload.get("metric") if payload.get("metric") in ("aa_mean", "aa") else "aa_mean"
    focus = parse_focus(payload.get("focus"))
    model_ok = summary["structure_available"]
    map_relative = summary.get("map_relative")
    layers = []
    if model_ok:
        layers.append({"key": DAQ_MODEL_KEY, "kind": "structure", "url": _daq_url(project, table_rel, metric),
                       "label": f"{Path(summary['model_path'] or table_rel).name} DAQ", "color": "daq",
                       "colorMode": "daq", "daqDomain": list(DAQ_DOMAIN), "visible": True, "source": "agent"})
    if map_relative:
        layer = {"key": DAQ_MAP_KEY, "kind": "volume", "url": _file_url(project, map_relative, preview=True),
                 "label": Path(map_relative).name, "color": 0x9AA1A9, "visible": True, "source": "agent"}
        contour = _number(summary.get("contour"))
        if contour:
            layer["level"] = contour
        layers.append(layer)

    def change(state):
        state["daq"] = {"path": table_rel, "metric": metric, "shown": bool(model_ok), **link}
        viewer = state.get("viewer") or {}
        # The DAQ layers take the place of plain copies of the same model and map.
        keys = {layer["key"] for layer in layers}
        if model_ok and summary.get("model_relative"):
            keys.add(f"file:modeling:{summary['model_relative']}")
        if map_relative:
            keys.add(f"file:modeling:{map_relative}")
        kept = [layer for layer in viewer.get("layers") or [] if layer["key"] not in keys]
        state["viewer"] = {**viewer, "layers": (kept + layers)[-MAX_LAYERS:],
                           "focus_request": _focus_request(DAQ_MODEL_KEY, focus) if focus and model_ok else viewer.get("focus_request")}
        _reveal(state, "daq")
        return state

    revision, state, _ = store.update_workbench(session["id"], change)
    _publish(session["id"], revision, state, "agent")
    data = daq.scores(workspace, table_rel, link=link)
    result = {"scores_path": table_rel, "model_path": summary.get("model_relative"), "map_path": map_relative,
              "coloured_model": bool(model_ok), "summary": _score_summary(data),
              "browser_open": bus.has_subscribers(session["id"])}
    if not model_ok:
        result["note"] = ("The table names no model inside the workspace, so the Viewer cannot colour one; "
                          "pass model_path (and map_path) to show it.")
    return result


def _score_summary(data: dict[str, Any]) -> dict[str, Any]:
    summary = data["summary"]
    regions = []
    for chain in data["chains"]:
        run: list[dict[str, Any]] = []
        members = [residue for residue in data["residues"] if residue["chain"] == chain]
        for residue in members + [None]:
            value = residue["aa_mean"] if residue and residue["scored"] else None
            if value is not None and value < 0:
                run.append(residue)
                continue
            if run:
                regions.append({"region": f"{chain}:{run[0]['resnum']}-{run[-1]['resnum']}", "length": len(run),
                                "lowest_mean": round(min(item["aa_mean"] for item in run), 3)})
            run = []
    regions.sort(key=lambda region: region["lowest_mean"])
    return {
        "residues": summary["residues"],
        "scored": summary["scored"],
        "mean_19_residue_aa": _round(summary["mean"]),
        "fraction_below_zero": _round(summary["fraction_negative"]),
        "chains": [{"chain": entry["chain"], "residues": f"{entry['first']}-{entry['last']}", "scored": entry["scored"],
                    "mean": _round(entry["mean"])} for entry in data["chain_summary"]],
        "weakest_regions": regions[:REGION_LIMIT],
        "regions_below_zero": len(regions),
    }


def _round(value: Any, digits: int = 3) -> Any:
    return round(value, digits) if isinstance(value, float) else value


def _show_file_panel(session, project, workspace, payload, panel: str) -> dict[str, Any]:
    suffixes = sequences.SEQUENCE_SUFFIXES if panel == "sequence" else sequences.ALIGNMENT_SUFFIXES + sequences.SEQUENCE_SUFFIXES
    what = "sequence file" if panel == "sequence" else "alignment"
    relative = _workspace_file(workspace, payload.get("path"), what, suffixes)
    path = workspace / relative
    try:
        data = sequences.read_sequences(path) if panel == "sequence" else sequences.read_alignment(path)
    except sequences.SequenceError as exc:
        raise WorkbenchError(f"{relative}: {exc}") from None
    chains = payload.get("chains") if panel == "sequence" else None
    if chains is not None and not isinstance(chains, dict):
        raise WorkbenchError("chains maps record names to chain ids, for example {'heavy chain': 'H'}")

    def change(state):
        entry: dict[str, Any] = {"root": "modeling", "path": relative, "cursor": None}
        if chains:
            entry["chains"] = {_text(name, 200): _text(chain, 8) for name, chain in chains.items()}
        state[panel] = entry
        _reveal(state, panel)
        return state

    revision, state, _ = store.update_workbench(session["id"], change)
    _publish(session["id"], revision, state, "agent")
    if panel == "sequence":
        return {"path": relative, "records": [{"name": record["name"], "length": record["length"],
                                               "chains": (chains or {}).get(record["name"]) or record["chains"]}
                                              for record in data["records"][:50]],
                "truncated": data["truncated"], "browser_open": bus.has_subscribers(session["id"])}
    return {"path": relative, **sequences.summarize_alignment(data), "browser_open": bus.has_subscribers(session["id"])}


def _layer_source(project: dict[str, Any], layer: dict[str, Any]) -> dict[str, Any]:
    """Where a layer comes from, in the agent's terms: a workspace path, a DAQ table, or a URL."""

    parts = urlsplit(layer.get("url") or "")
    query = {key: values[0] for key, values in parse_qs(parts.query).items()}
    if not parts.netloc and parts.path == f"/api/projects/{project['id']}/files/raw" and query.get("path"):
        root = query.get("root") or "modeling"
        return {"path": query["path"]} if root == "modeling" else {"root": root, "path": query["path"]}
    if not parts.netloc and parts.path == f"/api/projects/{project['id']}/daq/structure" and query.get("path"):
        return {"daq_scores": query["path"], "metric": query.get("metric") or "aa_mean"}
    return {"url": layer.get("url")}


def agent_view(session: dict[str, Any]) -> dict[str, Any]:
    """The panels as the agent reads them: paths, levels, what is focused and selected, and DAQ summaries."""

    project, workspace = _session_workspace(session)
    revision, state = store.get_workbench(session["id"])
    viewer = _scoped(state, session["project_id"]).get("viewer") or {}
    layers = []
    for layer in viewer.get("layers") or []:
        entry = {"kind": "model" if layer["kind"] == "structure" else "map", "label": layer.get("label"),
                 **_layer_source(project, layer), "visible": layer.get("visible", True),
                 "status": layer.get("status", "loading")}
        for name in ("level", "sigma", "colorMode", "style"):
            if layer.get(name) is not None:
                entry[{"level": "contour", "colorMode": "color"}.get(name, name)] = layer[name]
        layers.append(entry)
    view: dict[str, Any] = {
        "revision": revision,
        "browser_open": bus.has_subscribers(session["id"]),
        "tab": state.get("tab"),
        "viewer": {"layers": layers, "focused_residue": viewer.get("focus"),
                   "selection": viewer.get("selection") or {"count": 0, "residues": []}},
        "daq": None,
        "sequence": None,
        "msa": None,
    }
    panel = state.get("daq")
    if panel and panel.get("path"):
        link = {name: panel[name] for name in ("model", "map") if panel.get(name)}
        try:
            described = daq.describe(workspace, daq.table_path(workspace, panel["path"]), link=link)
            data = daq.scores(workspace, panel["path"], link=link)
            view["daq"] = {"scores_path": panel["path"], "model_path": described.get("model_relative"),
                           "map_path": described.get("map_relative"), "metric": panel.get("metric"),
                           "coloured_in_viewer": bool(panel.get("shown")), **_score_summary(data)}
        except (OSError, ValueError, csv.Error) as exc:
            view["daq"] = {"scores_path": panel["path"], "error": str(exc)}
    for name in ("sequence", "msa"):
        panel = state.get(name)
        if not panel or not panel.get("path"):
            continue
        entry = {"root": panel.get("root"), "path": panel["path"], "cursor": panel.get("cursor")}
        if panel.get("chains"):
            entry["chains"] = panel["chains"]
        view[name] = entry
    return view


def _range(text: Any) -> tuple[int | None, int | None]:
    value = str(text or "").strip()
    if not value:
        return None, None
    match = re.fullmatch(r"(-?\d+)(?:\s*-\s*(-?\d+))?", value)
    if not match:
        raise WorkbenchError(f"Residues {value!r} is not '45' or '40-60'")
    start = int(match.group(1))
    return start, int(match.group(2)) if match.group(2) else start


def _daq_scores(session, project, workspace, payload) -> dict[str, Any]:
    _, state = store.get_workbench(session["id"])
    panel = state.get("daq")
    if not panel or not panel.get("path"):
        raise WorkbenchError("The DAQ tab shows no result; show one with show_daq first")
    link = {name: panel[name] for name in ("model", "map") if panel.get(name)}
    data = daq.scores(workspace, panel["path"], link=link)
    chain = str(payload.get("chain") or "").strip()
    start, end = _range(payload.get("residues"))
    limit = max(1, min(MAX_SCORE_ROWS, _int(payload.get("limit")) or MAX_SCORE_ROWS))
    rows = [residue for residue in data["residues"]
            if (not chain or residue["chain"] == chain)
            and (start is None or start <= residue["resnum"] <= end)]
    kept = [{"chain": residue["chain"], "resnum": residue["resnum"], "icode": residue["icode"],
             "resname": residue["resname"], "scored": residue["scored"],
             **{metric: _round(residue[metric]) for metric in ("aa", "aa_mean", "ca", "ss", "total")}}
            for residue in rows[:limit]]
    return {"scores_path": panel["path"], "rows": kept, "matched": len(rows), "returned": len(kept),
            "window": daq.DEFAULT_WINDOW}


# ----------------------------------------------------------------- snapshots
_snapshots: dict[str, dict[str, Any]] = {}
_snapshot_lock = threading.Lock()


def _snapshot(session, project, workspace, payload) -> dict[str, Any]:
    if not bus.has_subscribers(session["id"]):
        raise WorkbenchError(
            "No browser has this session open, so there is no viewer to capture. Use render_map_model "
            "or render_pdb for a picture made without the app."
        )
    revision, state = store.get_workbench(session["id"])
    if not (_scoped(state, session["project_id"]).get("viewer") or {}).get("layers"):
        raise WorkbenchError("The viewer is empty; show a model or a map first")
    output = str(payload.get("output_path") or "").strip()
    if output:
        try:
            target = file_roots.confine(workspace, output)
        except ValueError:
            raise WorkbenchError(f"{output} is outside this project's modeling workspace") from None
        if target.suffix.lower() != ".png":
            raise WorkbenchError("The snapshot is a PNG; give an output_path ending in .png")
        if target.exists():
            raise WorkbenchError(f"{output} exists; give a new name")
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        target = workspace / "outputs" / "viewer" / f"snapshot_{stamp}.png"
        counter = 2
        while target.exists():
            target = workspace / "outputs" / "viewer" / f"snapshot_{stamp}_{counter}.png"
            counter += 1
    request_id = uuid.uuid4().hex
    slot = {"event": threading.Event(), "data": None, "session_id": session["id"]}
    with _snapshot_lock:
        _snapshots[request_id] = slot
    try:
        bus.publish(session["id"], {"type": "snapshot_request", "id": request_id})
        if not slot["event"].wait(SNAPSHOT_TIMEOUT):
            raise WorkbenchError(
                f"No browser sent a picture within {SNAPSHOT_TIMEOUT:g} s; the viewer may not have started "
                "(the Viewer tab starts it). Use render_map_model for a picture made without the app."
            )
    finally:
        with _snapshot_lock:
            _snapshots.pop(request_id, None)
    if slot.get("error"):
        raise WorkbenchError(f"The browser could not capture the viewer: {slot['error']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(slot["data"])
    return {"image_path": target.relative_to(workspace).as_posix(), "revision": revision,
            "layers": len((state.get("viewer") or {}).get("layers") or [])}


def deliver_snapshot(session_id: str, request_id: str, data_url: str | None, error: str | None = None) -> bool:
    """A browser's picture for a snapshot request; False when no request waits for it."""

    with _snapshot_lock:
        slot = _snapshots.get(request_id)
        if slot is None or slot["session_id"] != session_id or slot["event"].is_set():
            return False
        if error:
            slot["error"] = _text(error, 500)
        else:
            match = re.fullmatch(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)", data_url or "")
            if not match:
                raise WorkbenchError("Send the picture as a PNG data URL")
            data = base64.b64decode(match.group(1))
            if len(data) > MAX_SNAPSHOT_BYTES or not data.startswith(b"\x89PNG"):
                raise WorkbenchError("The picture is not a PNG of a usable size")
            slot["data"] = data
        slot["event"].set()
    return True


# ------------------------------------------------------------------ dispatch
HANDLERS = {
    "show_viewer": _show_viewer,
    "show_daq": _show_daq,
    "show_sequence": lambda s, p, w, payload: _show_file_panel(s, p, w, payload, "sequence"),
    "show_alignment": lambda s, p, w, payload: _show_file_panel(s, p, w, payload, "msa"),
    "daq_scores": _daq_scores,
    "snapshot": _snapshot,
}


def handle_agent_request(session: dict[str, Any], kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    if kind == "read":
        return agent_view(session)
    handler = HANDLERS.get(kind)
    if handler is None:
        raise WorkbenchError(f"Unknown panel request: {kind}")
    project, workspace = _session_workspace(session)
    return handler(session, project, workspace, payload if isinstance(payload, dict) else {})


def answer_agent_request(session_id: str, event: dict[str, Any]) -> None:
    """Carry out one app_request and send the driver its app_reply. Runs on its own thread."""

    request_id = str(event.get("id") or "")
    try:
        session = store.get_session(session_id)
        result = handle_agent_request(session, str(event.get("kind") or ""), event.get("payload") or {})
        reply = {"op": "app_reply", "id": request_id, "ok": True, "result": result}
    except (WorkbenchError, FileNotFoundError, csv.Error) as exc:
        reply = {"op": "app_reply", "id": request_id, "ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - the agent must get an answer, never a hang
        reply = {"op": "app_reply", "id": request_id, "ok": False, "error": f"The app could not do this: {exc}"}
    process = processes.get(session_id)
    if process is not None:
        try:
            process.send(reply)
        except RuntimeError:
            pass  # the driver ended; nobody waits for the reply

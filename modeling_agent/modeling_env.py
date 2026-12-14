"""The Python environment that the modeling agent's code runs in.

`build_environment` returns the namespace for agent code: the modeling functions of
`tools.py`, each wrapped so that every call is reported through the hooks, plus
`tools()`, `help()`, the modeling guide (`guide_search`, `guide_section`), `Path`, and
`json`.

A wrapped call makes its environment the active one (a context variable) for the
duration of the call. The functions in `tools.py` read the active environment to
resolve paths against the workspace, keep them inside the root, reach the session
state, and read credentials. Several environments can exist in one process, and every
sub-agent of a session shares its parent's environment.
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import json
import math
import re
import uuid
import warnings
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GUIDE_PATH = Path(__file__).resolve().parent / "guides" / "modeling-guide.md"
MAX_STEP_TEXT = 7_900


class ToolError(RuntimeError):
    """A modeling function could not do what was asked; the message says why."""


class Result(dict):
    """What a modeling function returns: a dict of its results with a short summary.

    `str(result)` gives the summary (what was written, the key numbers, what to look at
    next). `result.images` lists the image files the function showed.
    """

    def __init__(self, data: Mapping[str, Any] | None = None, *, summary: str = "",
                 images: list[str] | tuple[str, ...] = ()) -> None:
        super().__init__(data or {})
        self.summary = summary.strip()
        self.images = [str(path) for path in images]

    def __str__(self) -> str:
        return self.summary or default_summary(self)

    __repr__ = __str__


def default_summary(data: Mapping[str, Any], limit: int = 12) -> str:
    lines = []
    for key, value in data.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            text = str(value)
            lines.append(f"{key}: {text[:160] + '...' if len(text) > 160 else text}")
        elif isinstance(value, (list, dict)):
            lines.append(f"{key}: {type(value).__name__} of {len(value)}")
        if len(lines) >= limit:
            lines.append(f"... {len(data) - limit} more keys")
            break
    return "\n".join(lines) or "{}"


@dataclass
class EnvHooks:
    """Hooks with no-op defaults; the harness passes its own."""

    secrets: Mapping[str, str] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)

    def step_started(self, name: str, arguments: dict) -> str:
        return uuid.uuid4().hex

    def step_finished(self, step_id: str, text: str, images=(), ok: bool = True) -> None:
        return None

    def get_state(self, key: str, default=None):
        return self.state.get(key, default)

    def set_state(self, key: str, value) -> None:
        self.state[key] = value

    def app_request(self, kind: str, payload: dict, timeout: float = 30.0) -> dict:
        """Ask the CryoPilot app about its panels; there is no app outside one."""
        raise ToolError(APP_MISSING)


APP_MISSING = ("The app panels are not connected: this function works only in a modeling session "
               "of the CryoPilot app.")


@dataclass(frozen=True)
class Context:
    root: Path
    workspace: Path
    hooks: Any


_ACTIVE: ContextVar[Context | None] = ContextVar("modeling_environment", default=None)


def active_context() -> Context | None:
    """The environment of the modeling call that is running, or None outside one."""
    return _ACTIVE.get()


@contextlib.contextmanager
def use_context(context: Context):
    """Make `context` the active environment, for calling tools.py functions directly."""
    token = _ACTIVE.set(context)
    try:
        yield context
    finally:
        _ACTIVE.reset(token)


# ---------------------------------------------------------------- step reporting
def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalars
        try:
            return json_safe(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist") and callable(value.tolist):  # numpy arrays
        try:
            return json_safe(value.tolist())
        except (TypeError, ValueError):
            pass
    return repr(value)


# Values the application reads back from a step record: never shortened.
_REFERENCE_KEY = re.compile(r"(path|paths|dir|table|plot|image|images|model|map|file|url|id|host)$", re.I)
# Bulky values that the application does not need; the first to go when a record is too long.
_BULKY_KEYS = ("scoredPdbs", "scoredCifs", "notes", "note", "settings", "paired_scores", "reflection_matrix",
               "matrix", "rotation", "translation", "contour_curve", "chain_breaks", "runs", "placements")
_OMITTED_NOTE = "Shortened for this record; the full result is in the Result returned to the code."


def _is_reference(key: str, value: Any) -> bool:
    if not isinstance(value, str) or len(value) > 1024:
        return False
    return bool(_REFERENCE_KEY.search(key or "")) or ("/" in value and not any(c.isspace() for c in value))


def _drop(value: Any, keys: tuple[str, ...], omitted: list[str]) -> Any:
    if isinstance(value, dict):
        kept = {}
        for key, item in value.items():
            if key in keys:
                omitted.append(key)
            else:
                kept[key] = _drop(item, keys, omitted)
        return kept
    if isinstance(value, list):
        return [_drop(item, keys, omitted) for item in value]
    return value


def _clip(value: Any, items: int, characters: int, key: str = "", omitted: list[str] | None = None) -> Any:
    """Shorten long strings and long lists of plain values; paths, ids, and records stay whole."""
    if isinstance(value, dict):
        return {name: _clip(item, items, characters, name, omitted) for name, item in value.items()}
    if isinstance(value, list):
        if all(isinstance(item, dict) for item in value):
            return [_clip(item, items, characters, key, omitted) for item in value]
        kept = [_clip(item, items, characters, key, omitted) for item in value[:items]]
        if len(value) > items:
            kept.append(f"... {len(value) - items} more items")
            if omitted is not None:
                omitted.append(f"{key or 'list'} (items)")
        return kept
    if isinstance(value, str) and len(value) > characters and not _is_reference(key, value):
        if omitted is not None:
            omitted.append(f"{key or 'text'} (text)")
        return value[:characters] + f"... ({len(value) - characters} characters clipped)"
    return value


def _essentials(value: Any, key: str = "") -> Any:
    """Paths, ids, numbers, flags, short text, and the records that hold them."""
    if isinstance(value, dict):
        kept = {name: _essentials(item, name) for name, item in value.items()}
        return {name: item for name, item in kept.items() if item is not _GONE}
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value):
            return [_essentials(item, key) for item in value]
        return [item for item in value if _is_reference(key, item)] or _GONE
    if value is None or isinstance(value, (bool, int, float)) or _is_reference(key, value):
        return value
    if isinstance(value, str) and len(value) <= 80:
        return value
    return _GONE


_GONE = object()


def compact_json(value: Any, limit: int = MAX_STEP_TEXT) -> str:
    """JSON of `value` in at most `limit` characters, for the step record.

    Paths and ids are never shortened, because the application opens them. A long
    record first loses bulky keys (per-candidate file lists, notes, matrices), then has
    long text and long lists of plain values clipped, then keeps only paths, ids,
    numbers, and short text. The record then names what was left out.
    """
    data = json_safe(value)
    text = json.dumps(data)
    if len(text) <= limit:
        return text

    def marked(candidate: Any, omitted: list[str]) -> str | None:
        if isinstance(candidate, dict):
            candidate = {**candidate, "omitted": sorted(set(omitted))[:24], "full_result": _OMITTED_NOTE}
        encoded = json.dumps(candidate)
        return encoded if len(encoded) <= limit else None

    omitted: list[str] = []
    data = _drop(data, _BULKY_KEYS, omitted)
    attempts = [lambda: data]
    for items, characters in ((40, 2000), (15, 600), (6, 200), (3, 80)):
        attempts.append(lambda items=items, characters=characters: _clip(data, items, characters, "", omitted))
    attempts.append(lambda: _essentials(data))
    attempts.append(lambda: {key: item for key, item in data.items()
                             if _is_reference(key, item) or isinstance(item, (bool, int, float)) or item is None}
                    if isinstance(data, dict) else {})
    for attempt in attempts:
        candidate = attempt()
        if candidate is _GONE:
            continue
        encoded = marked(candidate, omitted + (["most keys"] if attempt is attempts[-1] else []))
        if encoded is not None:
            return encoded
    return json.dumps({"clipped": True, "full_result": _OMITTED_NOTE})


# Warnings about library versions, not about the user's data.
_QUIET_WARNINGS = (DeprecationWarning, PendingDeprecationWarning, FutureWarning, ImportWarning, ResourceWarning)


def _warning_messages(caught) -> list[str]:
    """Distinct messages of the warnings that concern the data, at most five."""
    messages = [str(item.message).strip() for item in caught or ()
                if not issubclass(item.category, _QUIET_WARNINGS) and str(item.message).strip()]
    return list(dict.fromkeys(messages))[:5]


def wrap(function: Callable, context: Context) -> Callable:
    """`function` reported as a step through `context.hooks`, with `context` active."""
    signature = inspect.signature(function)
    name = function.__name__

    @functools.wraps(function)
    def step(*args, **kwargs):
        arguments = {key: json_safe(value) for key, value in signature.bind(*args, **kwargs).arguments.items()}
        token = _ACTIVE.set(context)
        try:
            step_id = context.hooks.step_started(name, arguments)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = function(*args, **kwargs)
            except KeyboardInterrupt:
                context.hooks.step_finished(step_id, "Stopped by the user.", (), False)
                raise
            except BaseException as exc:
                message = str(exc) or type(exc).__name__
                if not isinstance(exc, (ToolError, FileNotFoundError)):
                    message = f"{type(exc).__name__}: {message}"
                context.hooks.step_finished(step_id, message[:MAX_STEP_TEXT], (), False)
                raise
            if not isinstance(result, Result):
                result = Result(result if isinstance(result, Mapping) else {"value": result})
            notes = _warning_messages(caught)
            if notes:
                result["warnings"] = list(dict.fromkeys([*result.get("warnings", []), *notes]))
                result.summary = (str(result) + "\nWarnings: " + "; ".join(notes)).strip()
            images = [str(Path(path).resolve()) for path in result.images]
            context.hooks.step_finished(step_id, compact_json(result), images, True)
            return result
        finally:
            _ACTIVE.reset(token)

    return step


# ---------------------------------------------------------------- descriptions
def signature_text(function: Callable) -> str:
    """'(model_path, map_path, contour=0.0)': names and defaults, no annotations."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return "(...)"
    parts = []
    for parameter in parameters:
        prefix = {inspect.Parameter.VAR_POSITIONAL: "*", inspect.Parameter.VAR_KEYWORD: "**"}.get(parameter.kind, "")
        text = prefix + parameter.name
        if parameter.default is not inspect.Parameter.empty:
            text += "=" + repr(parameter.default)
        parts.append(text)
    return "(" + ", ".join(parts) + ")"


def summary_line(function: Callable) -> str:
    doc = inspect.getdoc(function) or ""
    return doc.strip().split("\n\n")[0].replace("\n", " ").strip()


def describe(name: str, function: Callable) -> str:
    return f"- `{name}{signature_text(function)}`: {summary_line(function)}"


def functions_prompt() -> str:
    """The modeling functions, one line each, in groups separated by blank lines."""
    import tools

    return "\n\n".join("\n".join(describe(name, getattr(tools, name)) for name in names)
                       for _, names in tools.FUNCTION_GROUPS)


# ---------------------------------------------------------------- the guide
def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "section"


def load_guide(path: Path = GUIDE_PATH) -> list[dict[str, Any]]:
    """The guide's sections in order: title, slug, level, and text (with subsections)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    headings = []
    for index, line in enumerate(lines):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            headings.append((index, len(match.group(1)), match.group(2).strip()))
    sections, seen = [], {}
    for position, (index, level, title) in enumerate(headings):
        own_end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        end = next((other for other, other_level, _ in headings[position + 1:] if other_level <= level), len(lines))
        slug = _slug(title)
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        sections.append({"title": title, "slug": slug, "level": level, "line": index + 1,
                         "own": "\n".join(lines[index + 1:own_end]).strip(),
                         "text": "\n".join(lines[index:end]).strip()})
    return sections


def _excerpt(text: str, term: str, size: int = 360) -> str:
    flat = " ".join(text.split())
    if len(flat) <= size:
        return flat
    found = flat.lower().find(term.lower()) if term else -1
    start = 0 if found < 0 else max(0, found - size // 3)
    end = min(len(flat), start + size)
    start = max(0, end - size)
    return ("..." if start else "") + flat[start:end] + ("..." if end < len(flat) else "")


def guide_functions(path: Path = GUIDE_PATH) -> tuple[Callable, Callable]:
    sections = load_guide(path)
    titles = [section["title"] for section in sections]

    def guide_search(term, limit=8):
        """Search the modeling guide; returns hits with `section` and `excerpt`.

        Each hit names a section that `guide_section(hit["section"])` opens. The score
        counts the words of `term` in each section's title (ten times) and text.

        Example: `for hit in guide_search("contour"): print(hit["section"])`
        """
        words = [word for word in str(term or "").lower().split() if word]
        hits = []
        for section in sections:
            title, body = section["title"].lower(), section["own"].lower()
            score = sum(title.count(word) * 10 + body.count(word) for word in words)
            if score:
                hits.append({"section": section["title"], "score": score,
                             "excerpt": _excerpt(section["own"] or section["title"], words[0] if words else "")})
        hits.sort(key=lambda hit: -hit["score"])
        return hits[:max(1, int(limit))]

    def guide_section(name):
        """Return the full text of one guide section, with its subsections.

        `name` is a `section` from `guide_search`, a heading, a slug, or the start of a
        heading such as "Stage 8". An unknown name raises and lists the sections.

        Example: `print(guide_section("Stage 3"))`
        """
        key = str(name or "").strip().lstrip("#").strip()
        lowered = key.lower()
        if lowered:
            for test in (
                lambda s: s["title"].lower() == lowered or s["slug"] == lowered,
                lambda s: s["title"].lower().startswith(lowered)
                and (len(s["title"]) == len(lowered) or not s["title"][len(lowered)].isalnum()),
                lambda s: lowered in s["title"].lower(),
            ):
                for section in sections:
                    if test(section):
                        return section["text"]
        raise ToolError(f"No guide section {name!r}. Sections: " + "; ".join(titles))

    return guide_search, guide_section


# ---------------------------------------------------------------- the namespace
def build_environment(*, root: Path, workspace: Path, hooks, extra: dict | None = None) -> dict:
    """Return the namespace for agent code. Does not change os.environ or the cwd."""
    import tools as modeling_tools

    root = Path(root).expanduser().resolve()
    workspace = Path(workspace).expanduser()
    workspace = (workspace if workspace.is_absolute() else root / workspace).resolve()
    try:
        workspace.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"The workspace {workspace} is not inside the root {root}.") from exc
    context = Context(root=root, workspace=workspace, hooks=hooks)
    extra = dict(extra or {})

    modeling = {name: wrap(getattr(modeling_tools, name), context)
                for _, names in modeling_tools.FUNCTION_GROUPS for name in names}
    guide_search, guide_section = guide_functions()

    def tools():
        """List every function in this environment, one line each."""
        lines = [functions_prompt(), "",
                 describe("tools", tools), describe("help", help),
                 describe("guide_search", guide_search), describe("guide_section", guide_section)]
        if extra:
            lines += [""] + [describe(name, function) for name, function in extra.items() if callable(function)]
        return "\n".join(lines)

    def help(name):
        """Return the full documentation of one function: its signature and docstring.

        Example: `print(help("trim_regions"))`
        """
        key = getattr(name, "__name__", name)
        known = {**modeling, "tools": tools, "help": help, "guide_search": guide_search,
                 "guide_section": guide_section, **{k: v for k, v in extra.items() if callable(v)}}
        if key not in known:
            raise ToolError(f"No function {key!r}. Functions: " + ", ".join(known))
        function = known[key]
        return f"{key}{signature_text(function)}\n\n{inspect.getdoc(function) or '(no documentation)'}"

    namespace: dict[str, Any] = {"Path": Path, "json": json, **modeling, "tools": tools, "help": help,
                                 "guide_search": guide_search, "guide_section": guide_section}
    namespace.update(extra)
    return namespace

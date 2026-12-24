"""The workbench panels of a session, and the Sequence and MSA files they open."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from . import files as file_roots, sequences, workbench
from .state import api_error, require_project, require_session

router = APIRouter()


@router.get("/api/sessions/{session_id}/workbench")
def get_workbench(session_id: str) -> dict[str, Any]:
    session = require_session(session_id)
    return workbench.state_view(session["id"])


@router.put("/api/sessions/{session_id}/workbench")
async def put_workbench(session_id: str, request: Request) -> dict[str, Any]:
    session = require_session(session_id)
    body = await request.json()
    if not isinstance(body, dict):
        raise api_error(400, "Send {client_id, panels}")
    try:
        return await run_in_threadpool(workbench.client_update, session, str(body.get("client_id") or ""), body.get("panels"), body.get("revision"))
    except workbench.WorkbenchError as exc:
        raise api_error(400, str(exc))


@router.post("/api/sessions/{session_id}/workbench/snapshots/{request_id}")
async def post_snapshot(session_id: str, request_id: str, request: Request) -> dict[str, Any]:
    session = require_session(session_id)
    body = await request.json()
    if not isinstance(body, dict):
        raise api_error(400, "Send {image} or {error}")
    try:
        taken = workbench.deliver_snapshot(session["id"], request_id, body.get("image"), body.get("error"))
    except workbench.WorkbenchError as exc:
        raise api_error(400, str(exc))
    return {"taken": taken}


@router.get("/api/projects/{project_id}/sequences")
def read_sequence_file(project_id: str, root: str, path: str, kind: str = "") -> dict[str, Any]:
    """A FASTA file (kind=sequence) or an alignment (kind=alignment); the kind follows the name when absent."""

    project = require_project(project_id)
    file_roots.ensure_project_dirs(project["slug"])
    try:
        target = file_roots.resolve(project["slug"], root, path)
    except ValueError as exc:
        raise api_error(400, str(exc))
    if not target.is_file():
        raise api_error(404, "File not found")
    kind = kind or sequences.kind_of(target.name) or "sequence"
    if kind not in ("sequence", "alignment"):
        raise api_error(400, "kind is sequence or alignment")
    try:
        data = sequences.read_sequences(target) if kind == "sequence" else sequences.read_alignment(target)
    except sequences.SequenceError as exc:
        raise api_error(422, str(exc))
    except PermissionError:
        raise api_error(403, "You do not have permission to read this file")
    return {"root": root, "path": path, "name": target.name, "kind": kind, **data}

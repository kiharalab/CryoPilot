"""Side chat routes: read-only questions about a session (see ``side_chats.py``).

    GET    /api/sessions/{id}/side-chats            {chats: [{id, title, messages: [{role, content}]}]}
    POST   /api/sessions/{id}/side-chats            {content, client_id, chat_id?} -> the chat, once answered
    DELETE /api/sessions/{id}/side-chats/{chat_id}  204

A change publishes {"type": "side_chats"} on the session's event stream.
These routes never take the session's dispatch reservation, so the main chat
stays free while a side chat is answered.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool

from . import routes_setup, side_chats
from .state import api_error, require_session, store

router = APIRouter()


@router.get("/api/sessions/{session_id}/side-chats")
def list_side_chats(session_id: str) -> dict[str, Any]:
    session = require_session(session_id)
    return {"chats": store.list_side_chats(session["id"])}


# agent_request holds an update restart off until the answer is in, as for agent messages.
@router.post("/api/sessions/{session_id}/side-chats", dependencies=[Depends(routes_setup.agent_request)])
async def ask_side_chat(session_id: str, request: Request) -> dict[str, Any]:
    session = require_session(session_id)
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise api_error(400, "Send {content, client_id, chat_id?}")
    content = str(body.get("content") or "").strip()
    client_id = str(body.get("client_id") or "").strip()
    chat_id = str(body.get("chat_id") or "").strip() or None
    if not content:
        raise api_error(400, "Message is empty")
    if len(content) > side_chats.MAX_QUESTION_CHARS:
        raise api_error(422, f"Keep a side chat question under {side_chats.MAX_QUESTION_CHARS:,} characters.")
    if not client_id or len(client_id) > side_chats.MAX_CLIENT_ID_CHARS:
        raise api_error(400, "client_id is required")
    # The model call takes seconds to minutes; keep it off the event loop.
    return await run_in_threadpool(side_chats.ask, session, content, client_id, chat_id)


@router.delete("/api/sessions/{session_id}/side-chats/{chat_id}", status_code=204)
def delete_side_chat(session_id: str, chat_id: str) -> Response:
    session = require_session(session_id)
    # Deleting a chat that is already gone succeeds too.
    side_chats.delete_chat(session["id"], chat_id)
    return Response(status_code=204)

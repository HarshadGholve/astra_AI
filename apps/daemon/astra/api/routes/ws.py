"""WebSocket route — the desktop app's live channel into the daemon.

Protocol (Phase 0):
  • Server -> client : JSON events from the broker, plus a `welcome` event on connect.
  • Client -> server : JSON commands. Phase 0 understands only `{"type": "ping"}`,
    which echoes back `{"type": "pong"}`. Real commands land in Phase 2.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from astra import __version__
from astra.api.events import get_broker
from astra.observability.logging import get_logger

router = APIRouter()
_log = get_logger(__name__)


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    broker = get_broker()

    await ws.send_json(
        {"type": "welcome", "version": __version__, "phase": 0},
    )

    async with broker.subscribe() as inbox:
        sender = asyncio.create_task(_sender_loop(ws, inbox), name="ws-sender")
        receiver = asyncio.create_task(_receiver_loop(ws), name="ws-receiver")
        done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, WebSocketDisconnect):
                _log.exception("ws.task_failed", task=task.get_name(), exc_info=exc)


async def _sender_loop(ws: WebSocket, inbox: asyncio.Queue[dict[str, Any]]) -> None:
    while True:
        event = await inbox.get()
        await ws.send_json(event)


async def _receiver_loop(ws: WebSocket) -> None:
    while True:
        msg = await ws.receive_json()
        await _handle_client_message(ws, msg)


async def _handle_client_message(ws: WebSocket, msg: dict[str, Any]) -> None:
    msg_type = msg.get("type")
    if msg_type == "ping":
        await ws.send_json({"type": "pong"})
        return
    _log.info("ws.unknown_message", type=msg_type)
    await ws.send_json(
        {"type": "error", "code": "unknown_message_type", "received": msg_type},
    )

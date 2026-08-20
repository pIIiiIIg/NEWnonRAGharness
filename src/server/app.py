"""WebSocket entry point for the non-RAG realtime demo."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from typing import Any

from nonrag_streaming.clients import QwenEngineClient, StreamingTTSClient
from nonrag_streaming.soulx import SoulXClient

from .adapters import load_agenda, load_classifier
from .realtime import RealtimeSession

logger = logging.getLogger(__name__)


def build_session(send: Any, strategy: str | None = None) -> RealtimeSession:
    text_model = QwenEngineClient(
        os.getenv("QWEN_ENGINE_URL", "ws://127.0.0.1:8853")
    )
    custom_factory = os.getenv("NONRAG_INTENT_FACTORY", "").strip()
    if custom_factory:
        classifier = load_classifier()
    else:
        from .defaults import build_classifier

        classifier = build_classifier(text_model, strategy=strategy)
    return RealtimeSession(
        detector=SoulXClient(os.getenv("SOULX_URL", "ws://127.0.0.1:18850/turn")),
        text_model=text_model,
        synthesizer=StreamingTTSClient(
            os.getenv("TTS_STREAM_URL", "http://127.0.0.1:8852/tts_stream")
        ),
        classifier=classifier,
        agenda=load_agenda(classifier),
        send=send,
    )


async def handle_connection(websocket: Any) -> None:
    send_lock = asyncio.Lock()

    async def send(event: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send(json.dumps(event, ensure_ascii=False))

    session: RealtimeSession | None = None
    started = False

    async def ensure_session(strategy: str | None = None) -> RealtimeSession:
        nonlocal session
        if session is None:
            session = build_session(send, strategy)
        return session

    try:
        async for raw in websocket:
            if isinstance(raw, bytes):
                active = await ensure_session()
                if not started:
                    await active.start("你是车载语音助手，请简洁回答。")
                    started = True
                await active.feed_pcm(raw)
                continue

            message = json.loads(raw)
            kind = str(message.get("type") or "")
            if kind == "session.start":
                active = await ensure_session(str(message.get("strategy") or "parallel"))
                if not started:
                    await active.start(
                        str(message.get("instructions") or "你是车载语音助手，请简洁回答。")
                    )
                    started = True
            elif kind == "audio.append":
                active = await ensure_session()
                if not started:
                    await active.start("你是车载语音助手，请简洁回答。")
                    started = True
                pcm = base64.b64decode(message.get("audio") or "")
                await active.feed_pcm(pcm)
            elif kind == "turn.commit":
                active = await ensure_session()
                await active.commit(str(message.get("text") or ""), "client")
            elif kind == "agenda.confirmation":
                active = await ensure_session()
                task_id = str(message.get("task_id") or "")
                resolver = getattr(active.agenda, "resolve_confirmation", None)
                resolved = bool(
                    resolver(task_id, bool(message.get("approved"))) if resolver else False
                )
                if not resolved:
                    await active.emit(
                        "error",
                        {
                            "stage": "confirmation",
                            "message": f"no pending confirmation for task {task_id}",
                            "recoverable": True,
                        },
                    )
            elif kind in {"turn.cancel", "response.cancel"}:
                if session is not None:
                    await session.interrupt("client")
            elif kind == "ping":
                active = await ensure_session()
                await active.emit("pong")
            else:
                active = await ensure_session()
                await active.emit(
                    "error",
                    {
                        "stage": "protocol",
                        "message": f"unsupported message type: {kind}",
                        "recoverable": True,
                    },
                )
    except json.JSONDecodeError as exc:
        if session is not None:
            await session.emit(
                "error",
                {"stage": "protocol", "message": str(exc), "recoverable": False},
            )
    finally:
        if session is not None:
            await session.close()


async def serve() -> None:
    from websockets.asyncio.server import serve as websocket_serve

    host = os.getenv("REALTIME_HOST", "127.0.0.1")
    port = int(os.getenv("REALTIME_PORT", "8860"))
    async with websocket_serve(
        handle_connection, host, port, max_size=16 * 1024 * 1024
    ):
        logger.info("Realtime server listening at ws://%s:%d", host, port)
        await asyncio.Future()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    asyncio.run(serve())


if __name__ == "__main__":
    main()

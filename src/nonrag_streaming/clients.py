"""Transport clients for the Qwen token engine and streaming TTS service."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any


class QwenEngineClient:
    def __init__(self, url: str = "ws://127.0.0.1:8853") -> None:
        self.url = url
        self._ws: Any = None
        self._request_lock = asyncio.Lock()
        self._intent_revisions: dict[str, int] = {}

    async def connect(self) -> None:
        if self._ws is None:
            from websockets.asyncio.client import connect

            self._ws = await connect(self.url, max_size=16 * 1024 * 1024)

    async def start(self, instructions: str) -> None:
        await self.connect()
        await self._ws.send(
            json.dumps(
                {"type": "session.start", "instructions": instructions},
                ensure_ascii=False,
            )
        )
        response = json.loads(await self._ws.recv())
        if response.get("type") != "ready":
            raise RuntimeError(f"unexpected Qwen engine response: {response}")

    async def push_pcm(self, pcm: bytes) -> None:
        if self._ws is None:
            raise RuntimeError("start() must be called before push_pcm()")
        await self._ws.send(
            json.dumps(
                {
                    "type": "audio",
                    "pcm": base64.b64encode(pcm).decode("ascii"),
                }
            )
        )

    async def classify_intent(
        self, query: str, *, partial: bool = False, turn_id: str | None = None
    ) -> dict[str, Any]:
        """Request head matmuls from this connection's shared Omni session."""
        if self._ws is None:
            raise RuntimeError("start() must be called before classify_intent()")
        request_id = uuid.uuid4().hex
        revision_key = turn_id or "__final__"
        revision = self._intent_revisions.get(revision_key, 0) + 1
        self._intent_revisions[revision_key] = revision
        async with self._request_lock:
            await self._ws.send(
                json.dumps(
                    {
                        "type": "intent.partial" if partial else "intent.commit",
                        "request_id": request_id,
                        "turn_id": turn_id,
                        "transcript": query,
                        "revision": revision,
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                event = json.loads(await self._ws.recv())
                if event.get("request_id") != request_id:
                    # A cancelled, superseded partial may finish its GPU
                    # forward later. Drain it; revision fencing prevents reuse.
                    continue
                if event.get("type") == "intent.result":
                    return event
                if event.get("type") == "intent.error":
                    raise RuntimeError(str(event.get("message") or event))

    async def complete(self, prompt: str, *, max_new_tokens: int = 512) -> str:
        """Use the same active Qwen3-Omni engine for prompt classification."""
        if self._ws is None:
            raise RuntimeError("start() must be called before complete()")
        request_id = uuid.uuid4().hex
        async with self._request_lock:
            await self._ws.send(
                json.dumps(
                    {
                        "type": "prompt.complete",
                        "request_id": request_id,
                        "prompt": prompt,
                        "max_new_tokens": max_new_tokens,
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                event = json.loads(await self._ws.recv())
                if event.get("request_id") != request_id:
                    continue
                if event.get("type") == "prompt.result":
                    return str(event.get("text") or "")
                if event.get("type") == "prompt.error":
                    raise RuntimeError(str(event.get("message") or event))

    async def commit(self, static_context: str = "") -> AsyncIterator[str]:
        if self._ws is None:
            raise RuntimeError("start() must be called before commit()")
        async with self._request_lock:
            await self._ws.send(
                json.dumps(
                    {"type": "commit", "context": static_context},
                    ensure_ascii=False,
                )
            )
            while True:
                event = json.loads(await self._ws.recv())
                if event.get("type") == "delta":
                    yield str(event.get("text") or "")
                elif event.get("type") == "done":
                    return
                elif event.get("type") == "error":
                    raise RuntimeError(str(event.get("message") or event))

    async def cancel(self) -> None:
        if self._ws is not None:
            await self._ws.send(json.dumps({"type": "cancel"}))

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None


class StreamingTTSClient:
    def __init__(
        self, url: str = "http://127.0.0.1:8852/tts_stream"
    ) -> None:
        self.url = url

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        import httpx

        timeout = httpx.Timeout(30.0, connect=3.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "GET", self.url, params={"text": text}
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size=4800):
                    if chunk:
                        yield chunk


class SentenceChunker:
    """Incrementally split LLM deltas into TTS-ready phrases."""

    def __init__(self, boundaries: str = "。！？!?；;\n") -> None:
        self.boundaries = set(boundaries)
        self.buffer = ""

    def feed(self, delta: str) -> list[str]:
        self.buffer += delta
        ready: list[str] = []
        start = 0
        for index, char in enumerate(self.buffer):
            if char in self.boundaries:
                phrase = self.buffer[start : index + 1].strip()
                if phrase:
                    ready.append(phrase)
                start = index + 1
        self.buffer = self.buffer[start:]
        return ready

    def flush(self) -> str:
        tail, self.buffer = self.buffer.strip(), ""
        return tail

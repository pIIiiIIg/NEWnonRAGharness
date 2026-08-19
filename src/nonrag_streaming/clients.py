"""Transport clients for the Qwen token engine and streaming TTS service."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Any


class QwenEngineClient:
    def __init__(self, url: str = "ws://127.0.0.1:8853") -> None:
        self.url = url
        self._ws: Any = None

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

    async def commit(self, static_context: str = "") -> AsyncIterator[str]:
        if self._ws is None:
            raise RuntimeError("start() must be called before commit()")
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

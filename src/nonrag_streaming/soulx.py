"""SoulX-Duplug semantic turn-end sidecar client.

The wire format follows the verified StreamingModelHarness integration and the
Apache-2.0 SoulX example client. This module does not bundle SoulX code or
weights.
"""

from __future__ import annotations

import base64
import json
import sys
import uuid
from array import array
from dataclasses import dataclass
from typing import Any

SOULX_SAMPLES = 2560  # 160 ms at 16 kHz
SOULX_PCM_BYTES = SOULX_SAMPLES * 2


@dataclass(frozen=True, slots=True)
class SoulXState:
    state: str
    text: str = ""
    asr_segment: str = ""
    asr_buffer: str = ""

    @property
    def is_turn_end(self) -> bool:
        return self.state == "speak"


def pcm16le_to_float32_bytes(pcm: bytes) -> bytes:
    """Convert little-endian signed PCM16 to native float32 bytes."""
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    values = array("f", (sample / 32768.0 for sample in samples))
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def make_audio_message(session_id: str, pcm: bytes) -> str:
    return json.dumps(
        {
            "type": "audio",
            "session_id": session_id,
            "audio": base64.b64encode(pcm16le_to_float32_bytes(pcm)).decode("ascii"),
        },
        separators=(",", ":"),
    )


def parse_state(message: str | bytes | dict[str, Any]) -> SoulXState:
    data = json.loads(message) if isinstance(message, (str, bytes)) else message
    if data.get("type") not in {None, "turn_state"}:
        raise ValueError(f"unexpected SoulX message type: {data.get('type')!r}")
    state = data.get("state") or {}
    return SoulXState(
        state=str(state.get("state") or ""),
        text=str(state.get("text") or ""),
        asr_segment=str(state.get("asr_segment") or ""),
        asr_buffer=str(state.get("asr_buffer") or ""),
    )


class SoulXClient:
    """Buffered asynchronous client; send only complete 160 ms chunks."""

    def __init__(self, url: str, session_id: str | None = None) -> None:
        self.url = url
        self.session_id = session_id or uuid.uuid4().hex
        self._buffer = bytearray()
        self._ws: Any = None

    async def connect(self) -> None:
        if self._ws is None:
            from websockets.asyncio.client import connect

            self._ws = await connect(self.url, max_size=16 * 1024 * 1024)

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def feed_pcm(self, pcm: bytes) -> list[SoulXState]:
        self._buffer.extend(pcm)
        states: list[SoulXState] = []
        while len(self._buffer) >= SOULX_PCM_BYTES:
            chunk = bytes(self._buffer[:SOULX_PCM_BYTES])
            del self._buffer[:SOULX_PCM_BYTES]
            await self.connect()
            await self._ws.send(make_audio_message(self.session_id, chunk))
            states.append(parse_state(await self._ws.recv()))
        return states

    async def __aenter__(self) -> "SoulXClient":
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

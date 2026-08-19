"""Component boundaries for later intent and agenda layers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from .soulx import SoulXState


class TurnDetector(Protocol):
    async def feed_pcm(self, pcm: bytes) -> list[SoulXState]: ...


class StreamingTextModel(Protocol):
    async def start(self, instructions: str) -> None: ...

    async def push_pcm(self, pcm: bytes) -> None: ...

    def commit(self, static_context: str = "") -> AsyncIterator[str]: ...

    async def cancel(self) -> None: ...


class StreamingSpeechSynthesizer(Protocol):
    def stream(self, text: str) -> AsyncIterator[bytes]: ...

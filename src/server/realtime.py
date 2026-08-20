"""Realtime audio -> SoulX -> intent/Agenda -> LLM -> TTS orchestration."""

from __future__ import annotations

import asyncio
import base64
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from nonrag_streaming.clients import SentenceChunker
from nonrag_streaming.interfaces import (
    StreamingSpeechSynthesizer,
    StreamingTextModel,
    TurnDetector,
)
from nonrag_streaming.soulx import SoulXState

from .adapters import agenda_events, classify, payload

SendEvent = Callable[[dict[str, Any]], Awaitable[None]]


class RealtimeSession:
    """Owns one browser session and serializes complete speech turns."""

    def __init__(
        self,
        detector: TurnDetector,
        text_model: StreamingTextModel,
        synthesizer: StreamingSpeechSynthesizer,
        classifier: Any,
        agenda: Any,
        send: SendEvent,
    ) -> None:
        self.detector = detector
        self.text_model = text_model
        self.synthesizer = synthesizer
        self.classifier = classifier
        self.agenda = agenda
        self.send = send
        self.session_id = uuid.uuid4().hex
        self.turn_id: str | None = None
        self._sequence = 0
        self._last_text = ""
        self._turn_ended_at = 0.0
        self._processing: asyncio.Task[None] | None = None
        self._closed = False

    async def start(self, instructions: str) -> None:
        await self.text_model.start(instructions)
        await self.emit(
            "session.ready",
            {
                "session_id": self.session_id,
                "audio": {
                    "input_format": "pcm_s16le",
                    "input_sample_rate": 16000,
                    "output_format": "pcm_s16le",
                    "output_sample_rate": 24000,
                },
            },
        )

    async def emit(
        self, event_type: str, data: dict[str, Any] | None = None
    ) -> None:
        self._sequence += 1
        await self.send(
            {
                "type": event_type,
                "payload": data or {},
                "sequence": self._sequence,
                "timestamp_ms": int(time.time() * 1000),
                "turn_id": self.turn_id,
            }
        )

    async def feed_pcm(self, pcm: bytes) -> None:
        if self._closed or not pcm:
            return
        if self._processing and not self._processing.done():
            await self.interrupt("barge_in")
        if self.turn_id is None:
            self.turn_id = uuid.uuid4().hex
            self._last_text = ""
            await self.emit("turn.started")

        await self.text_model.push_pcm(pcm)
        states = await self.detector.feed_pcm(pcm)
        for state in states:
            await self._handle_soulx(state)

    async def _handle_soulx(self, state: SoulXState) -> None:
        text = (state.text or state.asr_buffer).strip()
        await self.emit(
            "soulx.state",
            {
                "state": state.state,
                "text": state.text,
                "asr_segment": state.asr_segment,
                "asr_buffer": state.asr_buffer,
            },
        )
        if text and text != self._last_text:
            self._last_text = text
            await self.emit("transcript.partial", {"text": text})
            speculate = getattr(self.classifier, "submit_partial", None)
            if speculate and self.turn_id:
                outcome = speculate(self.turn_id, text)
                if inspect.isawaitable(outcome):
                    await outcome
        if state.is_turn_end:
            await self.commit(text or self._last_text, reason="soulx")

    async def commit(self, transcript: str = "", reason: str = "manual") -> None:
        if self._processing and not self._processing.done():
            return
        if self.turn_id is None:
            self.turn_id = uuid.uuid4().hex
        transcript = transcript.strip() or self._last_text
        self._turn_ended_at = time.perf_counter()
        await self.emit("transcript.final", {"text": transcript})
        await self.emit("turn.end", {"reason": reason, "text": transcript})
        self._processing = asyncio.create_task(self._process_turn(transcript))

    async def wait_until_idle(self) -> None:
        if self._processing:
            await self._processing

    async def _process_turn(self, transcript: str) -> None:
        context_parts: list[str] = []
        try:
            started = time.perf_counter()
            finalize = getattr(self.classifier, "finalize", None)
            if finalize and self.turn_id:
                result = finalize(self.turn_id, transcript, self._turn_ended_at)
                if inspect.isawaitable(result):
                    result = await result
            else:
                result = await classify(self.classifier, transcript)
            result_payload = payload(result)
            result_payload.setdefault(
                "latency_ms", round((time.perf_counter() - started) * 1000, 1)
            )
            for index, level in enumerate(result_payload.get("path") or []):
                level_payload = (
                    dict(level) if isinstance(level, dict) else {"id": level}
                )
                level_payload.setdefault("index", index)
                await self.emit("classification.level", level_payload)
            await self.emit("classification.path", result_payload)

            async for raw_event in agenda_events(
                self.agenda, transcript, result
            ):
                event = payload(raw_event)
                event_type = str(
                    event.pop("type", event.pop("event", "agenda.state"))
                )
                if event_type in {"tool.receipt", "tool.result"}:
                    event_type = "tool.receipt"
                if event_type == "context":
                    value = str(event.get("text") or event.get("value") or "")
                    if value:
                        context_parts.append(value)
                    continue
                await self.emit(event_type, event)

            await self._stream_response("\n".join(context_parts))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.emit(
                "error",
                {"stage": "turn", "message": str(exc), "recoverable": True},
            )
        finally:
            self.turn_id = None
            self._last_text = ""

    async def _stream_response(self, static_context: str) -> None:
        chunker = SentenceChunker()
        phrases: asyncio.Queue[str | None] = asyncio.Queue()
        first_token = True

        async def synthesize() -> None:
            first_audio = True
            while True:
                phrase = await phrases.get()
                if phrase is None:
                    return
                async for audio in self.synthesizer.stream(phrase):
                    if first_audio:
                        first_audio = False
                        await self._latency("first_audio")
                    await self.emit(
                        "tts.audio.delta",
                        {
                            "audio": base64.b64encode(audio).decode("ascii"),
                            "encoding": "pcm_s16le",
                            "sample_rate": 24000,
                        },
                    )

        tts_task = asyncio.create_task(synthesize())
        try:
            async for delta in self.text_model.commit(static_context):
                if first_token:
                    first_token = False
                    await self._latency("first_token")
                await self.emit("llm.delta", {"text": delta})
                for phrase in chunker.feed(delta):
                    await phrases.put(phrase)
            tail = chunker.flush()
            if tail:
                await phrases.put(tail)
            await phrases.put(None)
            await tts_task
            await self.emit("llm.done")
            await self.emit("tts.done")
        finally:
            if not tts_task.done():
                tts_task.cancel()
                await asyncio.gather(tts_task, return_exceptions=True)

    async def _latency(self, milestone: str) -> None:
        await self.emit(
            "latency",
            {
                "milestone": milestone,
                "from": "turn.end",
                "milliseconds": round(
                    (time.perf_counter() - self._turn_ended_at) * 1000, 1
                ),
            },
        )

    async def interrupt(self, reason: str = "client") -> None:
        await self.text_model.cancel()
        cancel_speculation = getattr(self.classifier, "cancel", None)
        if cancel_speculation:
            outcome = cancel_speculation()
            if inspect.isawaitable(outcome):
                await outcome
        if self._processing and not self._processing.done():
            self._processing.cancel()
            await asyncio.gather(self._processing, return_exceptions=True)
            await self.emit("turn.interrupted", {"reason": reason})
        self._processing = None
        self.turn_id = None
        self._last_text = ""

    async def close(self) -> None:
        self._closed = True
        await self.interrupt("disconnect")
        for component in (self.detector, self.text_model, self.synthesizer):
            close = getattr(component, "close", None)
            if close:
                result = close()
                if inspect.isawaitable(result):
                    await result

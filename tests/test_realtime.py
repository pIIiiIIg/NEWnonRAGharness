from __future__ import annotations

import asyncio
import base64
import sys
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from nonrag_streaming.soulx import SoulXState
from server.adapters import UnavailableAgenda, UnavailableClassifier
from server.realtime import RealtimeSession


class FakeDetector:
    def __init__(self, states: list[SoulXState] | None = None) -> None:
        self.states = states or []

    async def feed_pcm(self, pcm: bytes) -> list[SoulXState]:
        states, self.states = self.states, []
        return states


class FakeModel:
    def __init__(self, deltas: list[str]) -> None:
        self.deltas = deltas
        self.pcm = bytearray()
        self.context = ""
        self.cancelled = False

    async def start(self, instructions: str) -> None:
        self.instructions = instructions

    async def push_pcm(self, pcm: bytes) -> None:
        self.pcm.extend(pcm)

    async def commit(self, static_context: str = "") -> AsyncIterator[str]:
        self.context = static_context
        for delta in self.deltas:
            await asyncio.sleep(0)
            yield delta

    async def cancel(self) -> None:
        self.cancelled = True


class FakeTTS:
    def __init__(self) -> None:
        self.phrases: list[str] = []

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        self.phrases.append(text)
        yield b"\x01\x00"


class FakeClassifier:
    async def classify(self, text: str) -> dict[str, Any]:
        return {"path": ["tool", "climate", "ac", "open_ac"], "query": text}


class FakeAgenda:
    async def run(
        self, text: str, classification: Any
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "agenda.state", "task_id": "1", "status": "doing", "text": text}
        yield {"type": "tool.result", "tool": "open_ac", "status": "ok"}
        yield {"type": "context", "text": "空调已打开"}
        yield {"type": "agenda.state", "task_id": "1", "status": "done", "text": text}


class RealtimeSessionTests(unittest.IsolatedAsyncioTestCase):
    async def make_session(
        self,
        detector: Any | None = None,
        classifier: Any | None = None,
        agenda: Any | None = None,
    ) -> tuple[RealtimeSession, FakeModel, FakeTTS, list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []

        async def send(event: dict[str, Any]) -> None:
            events.append(event)

        model = FakeModel(["好的，", "已为您打开。"])
        tts = FakeTTS()
        session = RealtimeSession(
            detector or FakeDetector(),
            model,
            tts,
            classifier or FakeClassifier(),
            agenda or FakeAgenda(),
            send,
        )
        await session.start("test")
        return session, model, tts, events

    async def test_full_turn_emits_observable_stream(self) -> None:
        detector = FakeDetector(
            [
                SoulXState("listen", text="打开空"),
                SoulXState("speak", text="打开空调"),
            ]
        )
        session, model, tts, events = await self.make_session(detector)
        await session.feed_pcm(b"\x00\x00" * 320)
        await session.wait_until_idle()

        types = [event["type"] for event in events]
        self.assertIn("transcript.partial", types)
        self.assertIn("transcript.final", types)
        self.assertIn("classification.path", types)
        self.assertEqual(types.count("classification.level"), 4)
        self.assertIn("agenda.state", types)
        self.assertIn("tool.receipt", types)
        self.assertEqual(types.count("llm.delta"), 2)
        self.assertIn("tts.audio.delta", types)
        self.assertEqual(
            {e["payload"]["milestone"] for e in events if e["type"] == "latency"},
            {"first_token", "first_audio"},
        )
        self.assertEqual(model.context, "空调已打开")
        self.assertEqual(tts.phrases, ["好的，已为您打开。"])
        audio = next(e for e in events if e["type"] == "tts.audio.delta")
        self.assertEqual(base64.b64decode(audio["payload"]["audio"]), b"\x01\x00")
        self.assertEqual([e["sequence"] for e in events], list(range(1, len(events) + 1)))

    async def test_missing_parallel_modules_emit_explicit_placeholder(self) -> None:
        session, _, _, events = await self.make_session(
            classifier=UnavailableClassifier(), agenda=UnavailableAgenda()
        )
        await session.commit("你好")
        await session.wait_until_idle()

        classification = next(
            event for event in events if event["type"] == "classification.path"
        )
        self.assertEqual(classification["payload"]["status"], "unavailable")
        agenda = next(event for event in events if event["type"] == "agenda.state")
        self.assertEqual(agenda["payload"]["status"], "unavailable")
        self.assertEqual(agenda["payload"]["tasks"], [])

    async def test_manual_commit_uses_client_transcript(self) -> None:
        session, _, _, events = await self.make_session()
        await session.commit("关闭车窗")
        await session.wait_until_idle()
        final = next(event for event in events if event["type"] == "transcript.final")
        self.assertEqual(final["payload"]["text"], "关闭车窗")


if __name__ == "__main__":
    unittest.main()

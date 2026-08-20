from __future__ import annotations

import base64
import json
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from nonrag_streaming.clients import SentenceChunker
from nonrag_streaming.events import Event, EventType
from nonrag_streaming.soulx import (
    SOULX_PCM_BYTES,
    make_audio_message,
    parse_state,
)


class StreamingPrimitiveTests(unittest.TestCase):
    def test_event_serialization_uses_wire_value(self) -> None:
        event = Event(EventType.LLM_DELTA, {"text": "你"})
        self.assertEqual(
            event.to_dict(), {"type": "llm.delta", "payload": {"text": "你"}}
        )

    def test_soulx_message_uses_float32_audio(self) -> None:
        pcm = struct.pack("<h", 16384) * (SOULX_PCM_BYTES // 2)
        message = json.loads(make_audio_message("session-1", pcm))
        floats = base64.b64decode(message["audio"])
        self.assertEqual(message["session_id"], "session-1")
        self.assertEqual(message["type"], "audio")
        self.assertEqual(len(pcm), 2560 * 2)
        self.assertEqual(len(floats), SOULX_PCM_BYTES * 2)
        self.assertAlmostEqual(struct.unpack_from("<f", floats)[0], 0.5)

    def test_soulx_speak_marks_turn_end(self) -> None:
        state = parse_state(
            {
                "type": "turn_state",
                "session_id": "session-1",
                "state": {
                    "state": "speak",
                    "text": "打开空调",
                    "asr_segment": "空调",
                    "asr_buffer": "打开空调",
                },
            }
        )
        self.assertTrue(state.is_turn_end)
        self.assertEqual(state.text, "打开空调")
        self.assertEqual(state.asr_segment, "空调")
        self.assertEqual(state.asr_buffer, "打开空调")

    def test_soulx_rejects_unexpected_message_type(self) -> None:
        with self.assertRaises(ValueError):
            parse_state({"type": "error", "state": {}})

    def test_sentence_chunker_preserves_partial_tail(self) -> None:
        chunker = SentenceChunker()
        self.assertEqual(chunker.feed("好的。正在"), ["好的。"])
        self.assertEqual(chunker.feed("处理！还"), ["正在处理！"])
        self.assertEqual(chunker.flush(), "还")


if __name__ == "__main__":
    unittest.main()

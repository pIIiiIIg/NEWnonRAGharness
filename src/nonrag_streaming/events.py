"""Stable event contract shared by streaming components.

Intent taxonomy, task agenda, and UI events intentionally live outside this
bootstrap module. Later layers can add payload fields without changing the
transport envelope.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    SESSION_READY = "session.ready"
    SOULX_STATE = "soulx.state"
    TURN_END = "turn.end"
    LLM_DELTA = "llm.delta"
    LLM_DONE = "llm.done"
    TTS_AUDIO_DELTA = "tts.audio.delta"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class Event:
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["type"] = self.type.value
        return data

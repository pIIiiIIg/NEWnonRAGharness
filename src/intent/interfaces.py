"""Shared contracts for deterministic hierarchical intent classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, Sequence


class IntentLevel(str, Enum):
    L0 = "l0"
    SUPERCLASS = "superclass"
    TOOLSET = "toolset"
    TOOL = "tool"


@dataclass(frozen=True)
class Candidate:
    id: str
    label: str
    description: str = ""


@dataclass(frozen=True)
class LevelDecision:
    level: IntentLevel
    candidate_id: str
    confidence: float
    candidate_count: int
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClassificationPath:
    query: str
    decisions: tuple[LevelDecision, ...]
    needs_clarification: bool = False
    reason: str | None = None

    @property
    def tool_id(self) -> str | None:
        for decision in reversed(self.decisions):
            if decision.level is IntentLevel.TOOL:
                return decision.candidate_id
        return None


class IntentClassifier(Protocol):
    async def classify(self, query: str) -> ClassificationPath: ...


class CandidateProvider(Protocol):
    def candidates(
        self, level: IntentLevel, parent_ids: Sequence[str]
    ) -> Sequence[Candidate]: ...

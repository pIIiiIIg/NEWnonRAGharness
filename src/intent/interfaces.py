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
    posteriors: tuple[tuple[str, float], ...] = ()
    logits: tuple[tuple[str, float], ...] = ()

    def posterior(self) -> dict[str, float]:
        """Return the complete calibrated distribution emitted by the Head."""
        return dict(self.posteriors)


@dataclass(frozen=True)
class ClassificationPath:
    query: str
    decisions: tuple[LevelDecision, ...]
    needs_clarification: bool = False
    reason: str | None = None
    source: str = "unknown"
    fallback_reason: str | None = None
    wall_latency_ms: float | None = None
    eos_visible_latency_ms: float | None = None
    speculative_reused: bool = False

    @property
    def tool_id(self) -> str | None:
        for decision in reversed(self.decisions):
            if decision.level is IntentLevel.TOOL:
                return decision.candidate_id
        return None


@dataclass(frozen=True)
class PlannedTask:
    """One model-planned task derived from the untouched user query."""

    id: str
    query: str
    category: str | None
    toolset: str | None
    tool_id: str | None
    arguments: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    resources: tuple[str, ...] = ()
    confidence: float = 1.0
    evidence: str = ""
    support_span: tuple[int, int] | None = None
    candidate_tool_ids: tuple[str, ...] = ()
    class_path: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParallelPlan:
    """Structured result of exactly one planning/classification call."""

    query: str
    tasks: tuple[PlannedTask, ...]
    needs_clarification: bool = False
    reason: str | None = None
    source: str = "unknown"
    fallback_reason: str | None = None
    wall_latency_ms: float | None = None
    eos_visible_latency_ms: float | None = None
    speculative_reused: bool = False

    @property
    def decisions(self) -> tuple[LevelDecision, ...]:
        # Keeps the realtime payload adapter backward compatible. Per-task
        # classifications are carried in ``tasks`` rather than a shared path.
        return ()


class IntentClassifier(Protocol):
    async def classify(self, query: str) -> ClassificationPath: ...


class CandidateProvider(Protocol):
    def candidates(
        self, level: IntentLevel, parent_ids: Sequence[str]
    ) -> Sequence[Candidate]: ...

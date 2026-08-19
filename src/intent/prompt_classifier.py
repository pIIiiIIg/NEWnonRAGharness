"""Constrained, layer-by-layer prompt classifier."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from .interfaces import (
    Candidate,
    ClassificationPath,
    IntentLevel,
    LevelDecision,
)
from .taxonomy import StaticTaxonomy

Completion = Callable[[str], str | Awaitable[str]]


class PromptClassificationError(ValueError):
    pass


class PromptClassifier:
    def __init__(
        self,
        taxonomy: StaticTaxonomy,
        complete: Completion,
        *,
        min_confidence: float = 0.55,
    ) -> None:
        self.taxonomy = taxonomy
        self.complete = complete
        self.min_confidence = min_confidence

    async def _choose(
        self, query: str, level: IntentLevel, candidates: Sequence[Candidate]
    ) -> LevelDecision:
        if not candidates:
            raise PromptClassificationError(f"no candidates at {level.value}")
        candidate_json = [
            {"id": row.id, "label": row.label, "description": row.description}
            for row in candidates
        ]
        prompt = (
            "你是受约束意图分类器，不解释。只能从 candidates 中选一个 id。"
            '返回严格 JSON：{"id":"...","confidence":0到1}。\n'
            f"level={level.value}\nquery={json.dumps(query, ensure_ascii=False)}\n"
            f"candidates={json.dumps(candidate_json, ensure_ascii=False)}"
        )
        started = time.perf_counter()
        result = self.complete(prompt)
        raw_text = await result if inspect.isawaitable(result) else result
        elapsed = (time.perf_counter() - started) * 1000
        try:
            payload: dict[str, Any] = json.loads(raw_text)
            selected = str(payload["id"])
            confidence = float(payload["confidence"])
        except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise PromptClassificationError("classifier returned invalid JSON") from exc
        allowed = {row.id for row in candidates}
        if selected not in allowed:
            raise PromptClassificationError(
                f"classifier escaped candidate set: {selected}"
            )
        if not 0 <= confidence <= 1:
            raise PromptClassificationError("confidence must be between zero and one")
        return LevelDecision(
            level, selected, confidence, len(candidates), elapsed, payload
        )

    async def classify(self, query: str) -> ClassificationPath:
        decisions: list[LevelDecision] = []
        l0 = await self._choose(query, IntentLevel.L0, self.taxonomy.candidates(IntentLevel.L0))
        decisions.append(l0)
        if l0.confidence < self.min_confidence:
            return ClassificationPath(
                query,
                tuple(decisions),
                needs_clarification=True,
                reason="low_confidence:l0",
            )
        if l0.candidate_id != "tool":
            return ClassificationPath(query, tuple(decisions))
        parent: list[str] = []
        for level in (
            IntentLevel.SUPERCLASS,
            IntentLevel.TOOLSET,
            IntentLevel.TOOL,
        ):
            decision = await self._choose(
                query, level, self.taxonomy.candidates(level, parent)
            )
            decisions.append(decision)
            if decision.confidence < self.min_confidence:
                return ClassificationPath(
                    query,
                    tuple(decisions),
                    needs_clarification=True,
                    reason=f"low_confidence:{level.value}",
                )
            parent = [decision.candidate_id]
        return ClassificationPath(query, tuple(decisions))

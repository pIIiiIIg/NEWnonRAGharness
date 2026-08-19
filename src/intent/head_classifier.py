"""Deploy the trainable Intent Head behind an isolated HTTP sidecar."""

from __future__ import annotations

import asyncio
import json
import urllib.request
from typing import Any

from .interfaces import ClassificationPath, IntentLevel, LevelDecision
from .taxonomy import StaticTaxonomy


class IntentHeadSidecarError(RuntimeError):
    pass


class QwenIntentHeadClassifier:
    def __init__(
        self,
        taxonomy: StaticTaxonomy,
        endpoint: str = "http://127.0.0.1:22610/v1/classify",
        *,
        timeout_seconds: float = 2.0,
        min_confidence: float = 0.55,
    ) -> None:
        self.taxonomy = taxonomy
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.min_confidence = min_confidence

    def _request(self, query: str) -> dict[str, Any]:
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps({"query": query}, ensure_ascii=False).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read())
        except Exception as exc:
            raise IntentHeadSidecarError(str(exc)) from exc

    async def classify(self, query: str) -> ClassificationPath:
        payload = await asyncio.to_thread(self._request, query)
        rows = payload.get("decisions")
        if not isinstance(rows, list) or not rows:
            raise IntentHeadSidecarError("missing decisions")
        decisions: list[LevelDecision] = []
        parent: list[str] = []
        for row in rows:
            try:
                level = IntentLevel(row["level"])
                selected = str(row["id"])
                confidence = float(row["confidence"])
                latency_ms = float(row.get("latency_ms", 0))
            except (KeyError, TypeError, ValueError) as exc:
                raise IntentHeadSidecarError("malformed decision") from exc
            allowed = {item.id for item in self.taxonomy.candidates(level, parent)}
            if selected not in allowed:
                raise IntentHeadSidecarError(
                    f"sidecar escaped {level.value} candidates: {selected}"
                )
            decisions.append(
                LevelDecision(level, selected, confidence, len(allowed), latency_ms, row)
            )
            if level is IntentLevel.L0 and selected != "tool":
                break
            parent = [] if level is IntentLevel.L0 else [selected]
        low = next(
            (item for item in decisions if item.confidence < self.min_confidence), None
        )
        return ClassificationPath(
            query,
            tuple(decisions),
            needs_clarification=low is not None,
            reason=f"low_confidence:{low.level.value}" if low else None,
        )

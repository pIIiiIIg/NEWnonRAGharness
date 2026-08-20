"""Deploy the trainable Intent Head behind an isolated HTTP sidecar."""

from __future__ import annotations

import asyncio
import json
import math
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
        require_distributions: bool = True,
    ) -> None:
        self.taxonomy = taxonomy
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.min_confidence = min_confidence
        self.require_distributions = require_distributions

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
        return self.parse_payload(query, payload)

    def parse_payload(
        self, query: str, payload: dict[str, Any]
    ) -> ClassificationPath:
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
            posteriors = self._numeric_distribution(row.get("posteriors"))
            logits = self._numeric_distribution(row.get("logits"), probability=False)
            if logits and not posteriors:
                peak = max(logits.values())
                normalizer = sum(math.exp(value - peak) for value in logits.values())
                posteriors = {
                    key: math.exp(value - peak) / normalizer
                    for key, value in logits.items()
                }
            if self.require_distributions and not posteriors:
                raise IntentHeadSidecarError(
                    f"missing complete {level.value} posterior/logits"
                )
            if posteriors:
                if not allowed.issubset(posteriors):
                    raise IntentHeadSidecarError(
                        f"incomplete {level.value} posterior: expected {len(allowed)}, "
                        f"received {len(allowed & set(posteriors))}"
                    )
                posteriors = {
                    candidate: posteriors[candidate] for candidate in allowed
                }
                total = sum(posteriors.values())
                if not total > 0:
                    raise IntentHeadSidecarError(
                        f"{level.value} posterior has no allowed probability"
                    )
                posteriors = {
                    candidate: probability / total
                    for candidate, probability in posteriors.items()
                }
                selected = max(
                    posteriors,
                    key=lambda candidate: (posteriors[candidate], candidate),
                )
                confidence = posteriors[selected]
            elif selected not in allowed:
                raise IntentHeadSidecarError(
                    f"sidecar escaped {level.value} candidates: {selected}"
                )
            if logits:
                logits = {
                    candidate: logits[candidate]
                    for candidate in allowed
                    if candidate in logits
                }
            decisions.append(
                LevelDecision(
                    level,
                    selected,
                    confidence,
                    len(allowed),
                    latency_ms,
                    row,
                    tuple(sorted(posteriors.items())),
                    tuple(sorted(logits.items())),
                )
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
            source=(
                "omni_shared_head"
                if self.endpoint.startswith("shared://")
                else "text_head_sidecar_prototype"
            ),
        )

    @staticmethod
    def _numeric_distribution(
        value: Any, *, probability: bool = True
    ) -> dict[str, float]:
        if value is None:
            return {}
        if isinstance(value, list):
            try:
                value = {str(row["id"]): row["value"] for row in value}
            except (KeyError, TypeError) as exc:
                raise IntentHeadSidecarError("malformed distribution") from exc
        if not isinstance(value, dict):
            raise IntentHeadSidecarError("distribution must be an object")
        try:
            result = {str(key): float(item) for key, item in value.items()}
        except (TypeError, ValueError) as exc:
            raise IntentHeadSidecarError("distribution must be numeric") from exc
        if probability and any(not 0 <= item <= 1 for item in result.values()):
            raise IntentHeadSidecarError("posterior probability outside [0,1]")
        return result


class SharedOmniIntentHeadClassifier(QwenIntentHeadClassifier):
    """Classifier adapter for the head attached to the active Omni connection."""

    def __init__(
        self,
        taxonomy: StaticTaxonomy,
        engine_client: Any,
        *,
        min_confidence: float = 0.0,
    ) -> None:
        super().__init__(
            taxonomy,
            endpoint="shared://qwen3-omni",
            min_confidence=min_confidence,
        )
        self.engine_client = engine_client

    async def classify(self, query: str) -> ClassificationPath:
        payload = await self.engine_client.classify_intent(query)
        return self.parse_payload(query, payload)

    async def classify_partial(
        self, turn_id: str, query: str
    ) -> ClassificationPath:
        payload = await self.engine_client.classify_intent(
            query, partial=True, turn_id=turn_id
        )
        return self.parse_payload(query, payload)

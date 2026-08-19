"""Shared classifier construction for serial and parallel realtime adapters."""
from __future__ import annotations

import json
import os
from typing import Any

from intent.decision_frontier import FrontierPolicy, NonRAGDecisionFrontier
from intent.head_classifier import QwenIntentHeadClassifier
from intent.interfaces import IntentLevel, ParallelPlan, PlannedTask
from intent.latency_classifier import (
    FastTwoCallPromptClassifier,
    HybridIntentClassifier,
    ParallelHybridClassifier,
    SpeculativeClassificationManager,
)
from intent.parallel_planner import ParallelIntentPlanner
from intent.prompt_classifier import PromptClassifier
from intent.taxonomy import StaticTaxonomy
from agenda.splitter import split_query


def _head(taxonomy: StaticTaxonomy) -> QwenIntentHeadClassifier:
    return QwenIntentHeadClassifier(
        taxonomy,
        os.getenv("INTENT_HEAD_URL", "http://127.0.0.1:19405/v1/classify"),
        timeout_seconds=float(os.getenv("INTENT_HEAD_TIMEOUT_SECONDS", "2")),
        min_confidence=0.0,
    )


def _calibration() -> dict[str, dict[str, float]]:
    try:
        value = json.loads(os.getenv("INTENT_HEAD_CALIBRATION_JSON", "{}"))
    except json.JSONDecodeError as exc:
        raise ValueError("INTENT_HEAD_CALIBRATION_JSON is invalid") from exc
    if not isinstance(value, dict):
        raise ValueError("INTENT_HEAD_CALIBRATION_JSON must be an object")
    return value


def _speculative(classifier: Any) -> Any:
    if os.getenv("INTENT_SPECULATIVE_ENABLED", "1").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return classifier
    return SpeculativeClassificationManager(
        classifier,
        debounce_ms=int(os.getenv("INTENT_PARTIAL_DEBOUNCE_MS", "120")),
        min_chars=int(os.getenv("INTENT_PARTIAL_MIN_CHARS", "4")),
        ttl_ms=int(os.getenv("INTENT_PARTIAL_TTL_MS", "2500")),
        similarity_threshold=float(os.getenv("INTENT_PARTIAL_SIMILARITY", "0.92")),
    )


def _frontier(taxonomy: StaticTaxonomy) -> NonRAGDecisionFrontier:
    fitted_on = tuple(
        item.strip()
        for item in os.getenv(
            "NONRAG_FRONTIER_FITTED_ON", "train,calibration"
        ).split(",")
        if item.strip()
    )
    policy = FrontierPolicy(
        margin=float(os.getenv("NONRAG_FRONTIER_MARGIN", "0.12")),
        max_classes=int(os.getenv("NONRAG_FRONTIER_MAX_CLASSES", "3")),
        max_tools=int(os.getenv("NONRAG_FRONTIER_MAX_TOOLS", "12")),
        min_score=float(os.getenv("NONRAG_FRONTIER_MIN_SCORE", "-3.0")),
        dangerous_min_score=float(
            os.getenv("NONRAG_FRONTIER_DANGEROUS_MIN_SCORE", "-1.2")
        ),
        alpha=float(os.getenv("NONRAG_FRONTIER_ALPHA", "0.7")),
        beta=float(os.getenv("NONRAG_FRONTIER_BETA", "0.4")),
        gamma=float(os.getenv("NONRAG_FRONTIER_GAMMA", "1.0")),
        calibration_split_id=os.getenv(
            "NONRAG_FRONTIER_CALIBRATION_ID", "unfitted"
        ),
        fitted_on=fitted_on,
    )
    return NonRAGDecisionFrontier(taxonomy, policy)


def build_serial_classifier(taxonomy: StaticTaxonomy, completion: Any) -> Any:
    """Path classifier for splitter-produced task-local serial queries."""
    mode = os.getenv("INTENT_CLASSIFIER", "hybrid").strip().lower()
    prompt_mode = os.getenv("INTENT_PROMPT_MODE", "fast").strip().lower()
    if prompt_mode == "legacy":
        prompt: Any = PromptClassifier(
            taxonomy,
            completion,
            min_confidence=float(os.getenv("INTENT_MIN_CONFIDENCE", "0.55")),
        )
    elif prompt_mode == "fast":
        prompt = FastTwoCallPromptClassifier(
            taxonomy,
            completion,
            min_confidence=float(os.getenv("INTENT_MIN_CONFIDENCE", "0.55")),
        )
    else:
        raise ValueError("INTENT_PROMPT_MODE must be fast or legacy")
    if mode in {"prompt", "legacy"}:
        classifier = prompt
    elif mode == "head":
        classifier = _head(taxonomy)
    elif mode == "hybrid":
        classifier = HybridIntentClassifier(
            _head(taxonomy),
            prompt,
            calibration=_calibration(),
            frontier=_frontier(taxonomy),
        )
    else:
        raise ValueError("INTENT_CLASSIFIER must be hybrid, head, prompt, or legacy")
    return _speculative(classifier)


def build_parallel_classifier(taxonomy: StaticTaxonomy, completion: Any) -> Any:
    """Whole-query classifier preserving the no-split parallel planner."""
    mode = os.getenv("INTENT_CLASSIFIER", "hybrid").strip().lower()
    planner = ParallelIntentPlanner(taxonomy, completion)
    if mode in {"prompt", "legacy"}:
        classifier: Any = planner
    elif mode in {"hybrid", "head"}:
        classifier = ParallelHybridClassifier(
            _head(taxonomy),
            planner,
            calibration=_calibration(),
            frontier=_frontier(taxonomy),
        )
    else:
        raise ValueError("INTENT_CLASSIFIER must be hybrid, head, prompt, or legacy")
    return _speculative(classifier)


class SerialStrategyClassifier:
    """Adapt task-local serial classification to the shared plan contract."""

    def __init__(self, classifier: Any, taxonomy: StaticTaxonomy) -> None:
        self.classifier = classifier
        self.taxonomy = taxonomy

    async def classify(self, query: str) -> ParallelPlan:
        tasks: list[PlannedTask] = []
        previous: str | None = None
        for index, task_query in enumerate(split_query(query), start=1):
            path = await self.classifier.classify(task_query)
            selected = {row.level: row.candidate_id for row in path.decisions}
            tool_id = path.tool_id
            toolset = selected.get(IntentLevel.TOOLSET)
            category = selected.get(IntentLevel.SUPERCLASS)
            arguments = {}
            if path.decisions:
                arguments = dict(path.decisions[-1].raw.get("arguments") or {})
            candidates = ()
            if toolset is not None:
                candidates = tuple(
                    row.id
                    for row in self.taxonomy.candidates(
                        IntentLevel.TOOL, (str(toolset),)
                    )
                )
            task_id = f"t{index}"
            tasks.append(
                PlannedTask(
                    id=task_id,
                    query=task_query,
                    category=str(category) if category else None,
                    toolset=str(toolset) if toolset else None,
                    tool_id=tool_id,
                    arguments=arguments,
                    depends_on=(previous,) if previous else (),
                    resources=(f"toolset:{toolset}",) if toolset else (),
                    confidence=min(
                        (row.confidence for row in path.decisions), default=0.0
                    ),
                    evidence=task_query,
                    candidate_tool_ids=candidates,
                    class_path=tuple(
                        value
                        for value in (
                            str(category) if category else None,
                            str(toolset) if toolset else None,
                            tool_id,
                        )
                        if value is not None
                    ),
                )
            )
            previous = task_id
        clarification = any(
            task.confidence < float(os.getenv("INTENT_MIN_CONFIDENCE", "0.55"))
            for task in tasks
        )
        return ParallelPlan(
            query,
            tuple(tasks),
            needs_clarification=clarification,
            reason="serial_task_low_confidence" if clarification else None,
            source="serial_task_local",
        )


def build_strategy_classifier(taxonomy: StaticTaxonomy, completion: Any) -> Any:
    strategy = os.getenv("NONRAG_AGENDA_STRATEGY", "parallel").strip().lower()
    if strategy == "parallel":
        return build_parallel_classifier(taxonomy, completion)
    if strategy == "serial":
        return _speculative(
            SerialStrategyClassifier(
                build_serial_classifier(taxonomy, completion), taxonomy
            )
        )
    raise ValueError("NONRAG_AGENDA_STRATEGY must be serial or parallel")

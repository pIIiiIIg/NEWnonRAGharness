"""Shared classifier construction for serial and parallel realtime adapters."""
from __future__ import annotations

import json
import os
from typing import Any

from intent.head_classifier import QwenIntentHeadClassifier
from intent.latency_classifier import (
    FastTwoCallPromptClassifier,
    HybridIntentClassifier,
    ParallelHybridClassifier,
    SpeculativeClassificationManager,
)
from intent.parallel_planner import ParallelIntentPlanner
from intent.prompt_classifier import PromptClassifier
from intent.taxonomy import StaticTaxonomy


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
            _head(taxonomy), prompt, calibration=_calibration()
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
            _head(taxonomy), planner, calibration=_calibration()
        )
    else:
        raise ValueError("INTENT_CLASSIFIER must be hybrid, head, prompt, or legacy")
    return _speculative(classifier)

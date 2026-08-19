"""Integration boundaries for the classifier and serial Agenda runtime."""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Protocol


class IntentClassifierAdapter(Protocol):
    async def classify(self, text: str) -> Any: ...


class AgendaAdapter(Protocol):
    def run(self, text: str, classification: Any) -> AsyncIterator[Any]: ...


def payload(value: Any) -> dict[str, Any]:
    """Normalize dataclasses, mappings, and lightweight domain objects."""
    if value is None:
        return {}
    if is_dataclass(value) and not isinstance(value, type):
        data = _json_value(asdict(value))
        decisions = data.get("decisions")
        if decisions and "path" not in data:
            data["path"] = [
                {
                    "level": decision.get("level"),
                    "id": decision.get("candidate_id"),
                    "confidence": decision.get("confidence"),
                    "candidate_count": decision.get("candidate_count"),
                    "latency_ms": decision.get("latency_ms"),
                }
                for decision in decisions
            ]
        return data
    if isinstance(value, Mapping):
        return _json_value(dict(value))
    if hasattr(value, "to_dict"):
        return _json_value(dict(value.to_dict()))
    if hasattr(value, "model_dump"):
        return _json_value(dict(value.model_dump()))
    if hasattr(value, "__dict__"):
        return _json_value(
            {
                key: item
                for key, item in vars(value).items()
                if not key.startswith("_")
            }
        )
    return {"value": value}


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


async def maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class UnavailableClassifier:
    """Explicit placeholder used until the parallel classifier is installed."""

    async def classify(self, text: str) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "query": text,
            "path": [],
            "reason": "intent adapter is not configured",
        }


class UnavailableAgenda:
    """Reports adapter availability without inventing synthetic tasks."""

    async def run(
        self, text: str, classification: Any
    ) -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "agenda.state",
            "status": "unavailable",
            "tasks": [],
            "reason": "agenda adapter is not configured",
        }


def _load_factory(spec: str, *args: Any) -> Any:
    module_name, separator, attribute = spec.partition(":")
    if not separator:
        raise ValueError(f"factory must use module:callable syntax: {spec!r}")
    factory = getattr(importlib.import_module(module_name), attribute)
    return factory(*args)


def load_classifier() -> IntentClassifierAdapter:
    spec = os.getenv("NONRAG_INTENT_FACTORY", "").strip()
    if spec:
        return _load_factory(spec)
    from .defaults import build_classifier

    return build_classifier()


def load_agenda(classifier: Any | None = None) -> AgendaAdapter:
    spec = os.getenv("NONRAG_AGENDA_FACTORY", "").strip()
    if spec:
        return _load_factory(spec)
    if classifier is None:
        classifier = load_classifier()
    from .defaults import build_agenda

    return build_agenda(classifier)


async def classify(adapter: Any, text: str) -> Any:
    method: Callable[[str], Any] | None = getattr(adapter, "classify", None)
    if method is None:
        method = getattr(adapter, "route", None)
    if method is None:
        raise TypeError("intent adapter must expose classify(text) or route(text)")
    return await maybe_await(method(text))


async def agenda_events(
    adapter: Any, text: str, classification: Any
) -> AsyncIterator[Any]:
    method = getattr(adapter, "run", None) or getattr(adapter, "execute", None)
    if method is None:
        raise TypeError("agenda adapter must expose run(text, result) or execute(...)")
    result = method(text, classification)
    result = await maybe_await(result)
    if hasattr(result, "__aiter__"):
        async for event in result:
            yield event
    elif isinstance(result, Mapping) or (
        is_dataclass(result) and not isinstance(result, type)
    ):
        yield result
    elif result is not None:
        for event in result:
            yield event

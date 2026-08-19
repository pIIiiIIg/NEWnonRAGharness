"""Deterministic typed parameter normalization and strict validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

ACTION_ALIASES = {
    "打开": "on",
    "开启": "on",
    "关闭": "off",
    "调高": "inc",
    "增加": "inc",
    "调低": "dec",
    "降低": "dec",
    "设置": "set",
}
POSITION_ALIASES = {
    "主驾": "front_left",
    "副驾": "front_right",
    "左后": "rear_left",
    "右后": "rear_right",
    "前排": "front",
    "后排": "rear",
    "全车": "all",
}
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class CompileResult:
    arguments: dict[str, Any] = field(default_factory=dict)
    needs_clarification: bool = False
    reason: str | None = None


class ParameterCompiler:
    def compile(
        self,
        query: str,
        extracted: Mapping[str, Any],
        schema: Mapping[str, Any],
        *,
        classification_confidence: float = 1.0,
    ) -> CompileResult:
        if classification_confidence < float(schema.get("x-min-confidence", 0.55)):
            return CompileResult(needs_clarification=True, reason="low_confidence")
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            return CompileResult(needs_clarification=True, reason="invalid_schema")
        unknown = set(extracted) - set(properties)
        if unknown and not schema.get("additionalProperties", False):
            return CompileResult(
                needs_clarification=True,
                reason=f"unknown_parameters:{','.join(sorted(unknown))}",
            )
        result: dict[str, Any] = {}
        for name, spec in properties.items():
            value = extracted.get(name)
            if value is None:
                value = self._infer(query, name, spec)
            if value is not None:
                try:
                    result[name] = self._coerce(value, spec)
                except (TypeError, ValueError):
                    return CompileResult(
                        needs_clarification=True, reason=f"invalid_parameter:{name}"
                    )
        missing = [name for name in schema.get("required", []) if name not in result]
        if missing:
            return CompileResult(
                needs_clarification=True,
                reason=f"missing_required:{','.join(missing)}",
            )
        if schema.get("x-dangerous") and not self._confirmed(query):
            return CompileResult(
                arguments=result,
                needs_clarification=True,
                reason="dangerous_action_requires_confirmation",
            )
        return CompileResult(arguments=result)

    def _infer(self, query: str, name: str, spec: Mapping[str, Any]) -> Any:
        lowered = name.casefold()
        if lowered in {"action", "operation", "switch"}:
            return next((value for key, value in ACTION_ALIASES.items() if key in query), None)
        if lowered in {"position", "pos", "seat"}:
            return next((value for key, value in POSITION_ALIASES.items() if key in query), None)
        if spec.get("type") in {"number", "integer"}:
            match = NUMBER.search(query)
            return match.group() if match else None
        enum = spec.get("enum")
        if isinstance(enum, list):
            return next((value for value in enum if str(value) in query), None)
        return None

    def _coerce(self, value: Any, spec: Mapping[str, Any]) -> Any:
        aliases = spec.get("x-aliases", {})
        if isinstance(value, str) and value in aliases:
            value = aliases[value]
        kind = spec.get("type", "string")
        if kind == "integer":
            value = int(float(value))
        elif kind == "number":
            value = float(value)
        elif kind == "boolean":
            if isinstance(value, str):
                mapping = {"true": True, "false": False, "on": True, "off": False}
                value = mapping[value.casefold()]
            value = bool(value)
        elif kind == "string":
            value = str(value)
        enum = spec.get("enum")
        if enum is not None and value not in enum:
            raise ValueError("not in enum")
        if isinstance(value, (int, float)):
            if "minimum" in spec and value < spec["minimum"]:
                raise ValueError("below minimum")
            if "maximum" in spec and value > spec["maximum"]:
                raise ValueError("above maximum")
        return value

    @staticmethod
    def _confirmed(query: str) -> bool:
        return any(token in query for token in ("确认", "确定执行", "我确认"))

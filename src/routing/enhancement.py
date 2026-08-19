"""Task-local deterministic correction stack for the serial split Agenda."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from intent.interfaces import IntentLevel
from intent.taxonomy import StaticTaxonomy

from .family_router import FamilyCandidate, FamilyRouter


def _enabled(name: str, default: bool = False) -> bool:
    fallback = "1" if default else "0"
    return os.getenv(name, fallback).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class EnhancementFlags:
    cmtf: bool = False
    router: bool = False
    param_compiler: bool = False

    @classmethod
    def from_env(cls) -> "EnhancementFlags":
        all_enabled = _enabled("NONRAG_ENHANCED", False)
        return cls(
            cmtf=_enabled("NONRAG_CMTF_ENABLED", all_enabled),
            router=_enabled("NONRAG_FAMILY_ROUTER_ENABLED", all_enabled),
            param_compiler=_enabled("NONRAG_PARAM_COMPILER_ENABLED", all_enabled),
        )


class SerialTaskEnhancer:
    """Correct within the classified Toolset using only the split task query."""

    def __init__(self, taxonomy: StaticTaxonomy, flags: EnhancementFlags) -> None:
        self.taxonomy = taxonomy
        self.flags = flags
        self.router = FamilyRouter()

    def correct_tool(
        self, task_query: str, tool_id: str, toolset_id: str
    ) -> tuple[str, list[dict[str, Any]]]:
        allowed = tuple(
            candidate.id
            for candidate in self.taxonomy.candidates(
                IntentLevel.TOOL, (toolset_id,)
            )
        )
        if tool_id not in allowed:
            raise ValueError("classified tool is outside classified Toolset")
        current = tool_id
        trace: list[dict[str, Any]] = []

        before = current
        reason = "disabled"
        if self.flags.cmtf:
            anchored = [
                candidate
                for candidate in allowed
                if self._anchored(task_query, self.taxonomy.tool(candidate))
            ]
            if len(anchored) == 1:
                current = anchored[0]
                reason = (
                    "unique_task_query_anchor"
                    if current != before
                    else "classifier_confirmed"
                )
            else:
                reason = "abstain_ambiguous_or_missing_anchor"
        trace.append(self._event("cmtf", before, current, reason, task_query, allowed))

        before = current
        reason = "disabled"
        if self.flags.router:
            family = [
                FamilyCandidate(
                    candidate,
                    toolset_id,
                    self._aliases(self.taxonomy.tool(candidate)),
                )
                for candidate in allowed
            ]
            routed = self.router.route(task_query, current, toolset_id, family)
            current = routed.tool_id
            reason = routed.reason
        trace.append(
            self._event("family_router", before, current, reason, task_query, allowed)
        )
        return current, trace

    @staticmethod
    def _aliases(tool: dict[str, Any]) -> tuple[str, ...]:
        return tuple(
            value
            for value in (
                str(tool.get("label") or "").strip(),
                str(tool.get("executor_id") or "").strip(),
            )
            if value
        )

    @classmethod
    def _anchored(cls, query: str, tool: dict[str, Any]) -> bool:
        folded = query.casefold()
        return any(alias.casefold() in folded for alias in cls._aliases(tool))

    @staticmethod
    def _event(
        stage: str,
        before: str,
        after: str,
        reason: str,
        task_query: str,
        candidates: tuple[str, ...],
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "before": before,
            "after": after,
            "changed": before != after,
            "reason": reason,
            "query_source": "split_task_query",
            "task_query": task_query,
            "candidates": candidates,
        }

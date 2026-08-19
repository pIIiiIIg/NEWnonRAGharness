"""Task-scoped correction stack for the non-split parallel planner.

This is an independent, conservative adaptation of the CMTF/family-router
pattern used by the private full-duplex runtime.  It never retrieves or adds a
tool: every correction must remain inside both the planner candidate set and
the task's static Toolset.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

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


class TaskEnhancer:
    """Apply auditable candidate-only corrections to one planned task."""

    def __init__(self, taxonomy: StaticTaxonomy, flags: EnhancementFlags) -> None:
        self.taxonomy = taxonomy
        self.flags = flags
        self.router = FamilyRouter()

    def correct_tool(
        self,
        *,
        whole_query: str,
        evidence: str,
        tool_id: str,
        toolset_id: str,
        planner_candidates: tuple[str, ...],
    ) -> tuple[str, list[dict[str, Any]]]:
        allowed = tuple(
            candidate
            for candidate in dict.fromkeys(planner_candidates)
            if self.taxonomy.tool(candidate)["toolset_id"] == toolset_id
        )
        if tool_id not in allowed:
            raise ValueError("classified tool is outside planner candidates")
        current = tool_id
        trace: list[dict[str, Any]] = []

        before = current
        reason = "disabled"
        if self.flags.cmtf:
            anchored = [
                candidate
                for candidate in allowed
                if self._anchored(evidence, self.taxonomy.tool(candidate))
            ]
            if len(anchored) == 1:
                current = anchored[0]
                reason = (
                    "unique_task_evidence_anchor"
                    if current != before
                    else "planner_candidate_confirmed"
                )
            else:
                reason = "ambiguous_or_missing_task_anchor"
        trace.append(
            self._event(
                "cmtf",
                before,
                current,
                reason,
                whole_query=whole_query,
                evidence=evidence,
                candidates=allowed,
            )
        )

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
            routed = self.router.route(evidence, current, toolset_id, family)
            current = routed.tool_id
            reason = routed.reason
        trace.append(
            self._event(
                "family_router",
                before,
                current,
                reason,
                evidence=evidence,
                candidates=allowed,
            )
        )
        return current, trace

    def recover_missing_call(
        self,
        *,
        whole_query: str,
        evidence: str,
        toolset_id: str,
        planner_candidates: tuple[str, ...],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        allowed = tuple(
            candidate
            for candidate in dict.fromkeys(planner_candidates)
            if self.taxonomy.tool(candidate)["toolset_id"] == toolset_id
        )
        selected = None
        reason = "disabled"
        if self.flags.cmtf:
            anchored = [
                candidate
                for candidate in allowed
                if self._anchored(evidence, self.taxonomy.tool(candidate))
            ]
            if len(anchored) == 1:
                selected = anchored[0]
                reason = "unique_task_evidence_no_call_recovery"
            else:
                reason = "abstain_ambiguous_or_missing_task_anchor"
        return selected, [
            self._event(
                "cmtf_no_call",
                "",
                selected or "",
                reason,
                whole_query=whole_query,
                evidence=evidence,
                candidates=allowed,
            )
        ]

    @staticmethod
    def _aliases(tool: dict[str, Any]) -> tuple[str, ...]:
        label = str(tool.get("label") or "").strip()
        executor = str(tool.get("executor_id") or "").strip()
        return tuple(value for value in (label, executor) if value)

    @classmethod
    def _anchored(cls, evidence: str, tool: dict[str, Any]) -> bool:
        folded = evidence.casefold()
        return any(alias.casefold() in folded for alias in cls._aliases(tool))

    @staticmethod
    def _event(
        stage: str,
        before: str,
        after: str,
        reason: str,
        **context: Any,
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "before": before,
            "after": after,
            "changed": before != after,
            "reason": reason,
            **context,
        }

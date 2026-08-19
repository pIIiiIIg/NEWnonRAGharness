"""Same-toolset deterministic corrections for common family confusions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FamilyCandidate:
    tool_id: str
    toolset_id: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class RouteResult:
    tool_id: str
    corrected: bool
    reason: str


class FamilyRouter:
    def route(
        self,
        query: str,
        classified_tool_id: str,
        classified_toolset_id: str,
        candidates: Iterable[FamilyCandidate],
    ) -> RouteResult:
        family = [
            row for row in candidates if row.toolset_id == classified_toolset_id
        ]
        if not any(row.tool_id == classified_tool_id for row in family):
            raise ValueError("classified tool is outside supplied toolset")
        query_folded = query.casefold()
        scored = [
            (
                max(
                    (len(alias) for alias in row.aliases if alias.casefold() in query_folded),
                    default=0,
                ),
                row,
            )
            for row in family
        ]
        best_score, best = max(scored, key=lambda pair: pair[0])
        if best_score and best.tool_id != classified_tool_id:
            return RouteResult(best.tool_id, True, "same_toolset_alias")
        return RouteResult(classified_tool_id, False, "classifier_kept")

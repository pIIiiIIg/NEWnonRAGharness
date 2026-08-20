"""Calibrated, retrieval-free authorization frontier for static tool classes."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .interfaces import ClassificationPath, IntentLevel
from .taxonomy import StaticTaxonomy

ALIAS_SEPARATOR = re.compile(r"[,，;；。:：、（）()]")
GENERIC_PREFIXES = ("控制", "设置", "调节", "调整")


def static_tool_aliases(tool: Mapping[str, Any]) -> tuple[str, ...]:
    """Derive deterministic taxonomy aliases without retrieval or learned text."""
    label = str(tool.get("label") or "").strip()
    executor = str(tool.get("executor_id") or "").strip()
    values: list[str] = [label, executor]
    for fragment in ALIAS_SEPARATOR.split(label):
        fragment = fragment.strip()
        if len(fragment) >= 2:
            values.append(fragment)
        for prefix in GENERIC_PREFIXES:
            if fragment.startswith(prefix) and len(fragment) - len(prefix) >= 2:
                values.append(fragment[len(prefix) :])
    return tuple(dict.fromkeys(value for value in values if value))


class FrontierContractError(ValueError):
    """The classifier output cannot safely authorize an execution candidate."""


@dataclass(frozen=True)
class FrontierPolicy:
    """Parameters fitted on train+calibration and frozen before holdout."""

    margin: float = 0.12
    max_classes: int = 3
    max_tools: int = 12
    min_score: float = -3.0
    dangerous_min_score: float = -1.2
    alpha: float = 0.7
    beta: float = 0.4
    gamma: float = 1.0
    calibration_split_id: str = "unfitted"
    fitted_on: tuple[str, ...] = ("train", "calibration")

    def assert_holdout_safe(self) -> None:
        if "holdout" in {item.casefold() for item in self.fitted_on}:
            raise FrontierContractError("strict holdout may not fit frontier parameters")
        if not 0 <= self.margin <= 1:
            raise FrontierContractError("margin must be between zero and one")
        if self.max_classes < 1 or self.max_tools < 1:
            raise FrontierContractError("candidate limits must be positive")


@dataclass(frozen=True)
class ToolScore:
    tool_id: str
    head_log_probability: float
    cmtf: float
    router_cue: float
    risk: float
    score: float
    authorized: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrontierDecision:
    authorized_tool_ids: tuple[str, ...]
    selected_tool_id: str | None
    needs_clarification: bool
    reason: str | None
    scores: tuple[ToolScore, ...] = ()
    trace: tuple[dict[str, Any], ...] = ()


class NonRAGDecisionFrontier:
    """Authorize and score only static classifier candidates.

    No corpus, search engine, embedding, BM25, vector index, or top-k retrieval
    is used. ``tool_posteriors`` must be emitted by the classifier Head over a
    bounded static class frontier.
    """

    def __init__(
        self,
        taxonomy: StaticTaxonomy,
        policy: FrontierPolicy | None = None,
        *,
        class_mapping: Mapping[str, str] | None = None,
    ) -> None:
        self.taxonomy = taxonomy
        self.policy = policy or FrontierPolicy()
        self.class_mapping = dict(class_mapping or {})
        self.policy.assert_holdout_safe()

    @staticmethod
    def _distribution(path: ClassificationPath, level: IntentLevel) -> dict[str, float]:
        row = next((item for item in path.decisions if item.level is level), None)
        if row is None:
            return {}
        values = row.posterior()
        if not values and row.candidate_id:
            # Legacy paths can still be inspected, but never expand beyond the
            # selected static branch.
            values = {row.candidate_id: row.confidence}
        return values

    def _frontier_classes(self, path: ClassificationPath) -> tuple[str, ...]:
        if self.class_mapping:
            posterior: dict[str, float] = {}
            for tool_id, probability in self._tool_posteriors(path).items():
                try:
                    toolset = str(self.taxonomy.tool(tool_id)["toolset_id"])
                except KeyError:
                    continue
                class_id = self.class_mapping.get(toolset)
                if class_id is not None:
                    posterior[class_id] = posterior.get(class_id, 0.0) + probability
            allowed_static = set(self.class_mapping.values())
        else:
            posterior = self._distribution(path, IntentLevel.SUPERCLASS)
            allowed_static = {
                row.id for row in self.taxonomy.candidates(IntentLevel.SUPERCLASS)
            }
        if not posterior:
            return ()
        best = max(posterior.values())
        rows = [
            (candidate, probability)
            for candidate, probability in posterior.items()
            if candidate in allowed_static and best - probability <= self.policy.margin
        ]
        rows.sort(key=lambda item: (-item[1], item[0]))
        return tuple(item[0] for item in rows[: self.policy.max_classes])

    def _tool_posteriors(self, path: ClassificationPath) -> dict[str, float]:
        tool_row = next(
            (item for item in path.decisions if item.level is IntentLevel.TOOL), None
        )
        if tool_row is None:
            return {}
        flattened = tool_row.raw.get("tool_posteriors")
        if isinstance(flattened, Mapping):
            return {
                str(key): float(value)
                for key, value in flattened.items()
                if isinstance(value, (int, float)) and 0 <= float(value) <= 1
            }
        return tool_row.posterior()

    def _static_tools(self, classes: Sequence[str]) -> set[str]:
        if self.class_mapping:
            toolsets = {
                toolset
                for toolset, class_id in self.class_mapping.items()
                if class_id in classes
            }
            return {
                row.id
                for toolset in toolsets
                for row in self.taxonomy.candidates(IntentLevel.TOOL, (toolset,))
            }
        toolsets = {
            row.id
            for class_id in classes
            for row in self.taxonomy.candidates(IntentLevel.TOOLSET, (class_id,))
        }
        return {
            row.id
            for toolset in toolsets
            for row in self.taxonomy.candidates(IntentLevel.TOOL, (toolset,))
        }

    def decide(
        self,
        path: ClassificationPath,
        *,
        query: str = "",
        cmtf_scores: Mapping[str, float] | None = None,
        router_cues: Mapping[str, float] | None = None,
        risks: Mapping[str, float] | None = None,
        deterministic_evidence: float = 0.0,
    ) -> FrontierDecision:
        classes = self._frontier_classes(path)
        posteriors = self._tool_posteriors(path)
        static_tools = self._static_tools(classes)
        ranked = sorted(
            (
                (tool_id, probability)
                for tool_id, probability in posteriors.items()
                if tool_id in static_tools and probability > 0
            ),
            key=lambda item: (-item[1], item[0]),
        )[: self.policy.max_tools]
        if cmtf_scores is None:
            cmtf_scores = {
                tool_id: self._query_features(query, self.taxonomy.tool(tool_id))[0]
                for tool_id, _ in ranked
            }
        if router_cues is None:
            router_cues = {
                tool_id: self._query_features(query, self.taxonomy.tool(tool_id))[1]
                for tool_id, _ in ranked
            }
        if risks is None:
            risks = {
                tool_id: self._risk_value(self.taxonomy.tool(tool_id))
                for tool_id, _ in ranked
            }
        scores: list[ToolScore] = []
        for tool_id, probability in ranked:
            cmtf = float(cmtf_scores.get(tool_id, 0.0))
            cue = float(router_cues.get(tool_id, 0.0)) + deterministic_evidence
            risk = max(0.0, float(risks.get(tool_id, 0.0)))
            total = (
                math.log(max(probability, 1e-12))
                + self.policy.alpha * cmtf
                + self.policy.beta * cue
                - self.policy.gamma * risk
            )
            threshold = (
                self.policy.dangerous_min_score if risk > 0 else self.policy.min_score
            )
            authorized = total >= threshold
            scores.append(
                ToolScore(
                    tool_id,
                    math.log(max(probability, 1e-12)),
                    cmtf,
                    cue,
                    risk,
                    total,
                    authorized,
                    (
                        "inside_calibrated_class_margin",
                        "static_taxonomy_child",
                        "risk_threshold_passed" if authorized else "score_below_threshold",
                    ),
                )
            )
        authorized = tuple(row.tool_id for row in scores if row.authorized)
        selected = max(
            (row for row in scores if row.authorized),
            key=lambda row: (row.score, row.tool_id),
            default=None,
        )
        reason = None if selected else "insufficient_calibrated_margin"
        trace = (
            {
                "stage": "authorization",
                "classes": classes,
                "candidate_limit": self.policy.max_tools,
                "authorized_ids": authorized,
                "source": "static_classifier_posterior",
                "calibration_split_id": self.policy.calibration_split_id,
            },
            {
                "stage": "selection",
                "formula": "log(P_head)+alpha*CMTF+beta*RouterCue-gamma*Risk",
                "selected": selected.tool_id if selected else None,
                "reason": reason or "highest_authorized_score",
            },
        )
        return FrontierDecision(
            authorized,
            selected.tool_id if selected else None,
            selected is None,
            reason,
            tuple(scores),
            trace,
        )

    def _risk_value(self, tool: Mapping[str, Any]) -> float:
        value = tool.get("risk_score")
        if isinstance(value, (int, float)):
            return max(0.0, float(value))
        level = str(tool.get("risk_level") or "").casefold()
        explicit = {
            "low": 0.0,
            "normal": 0.0,
            "medium": 0.5,
            "high": 1.0,
            "dangerous": 1.0,
            "critical": 2.0,
        }.get(level)
        if explicit is not None:
            return explicit
        toolset = self.taxonomy.toolset(str(tool["toolset_id"]))
        return {
            "driving": 1.0,
            "safety": 1.0,
            "body": 0.5,
            "energy": 0.5,
        }.get(str(toolset["superclass_id"]), 0.0)

    @staticmethod
    def _query_features(query: str, tool: Mapping[str, Any]) -> tuple[float, float]:
        folded = query.casefold()
        aliases = static_tool_aliases(tool)
        matched = [alias for alias in aliases if alias.casefold() in folded]
        return (
            1.0 if matched else 0.0,
            max((len(alias) / max(1, len(query)) for alias in matched), default=0.0),
        )

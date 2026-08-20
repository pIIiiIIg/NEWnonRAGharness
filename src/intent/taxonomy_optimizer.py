"""Reproducible confusion-graph partitioning using train+calibration only."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

from .taxonomy import StaticTaxonomy


class SplitLeakageError(ValueError):
    pass


@dataclass(frozen=True)
class PartitionMetrics:
    class_count: int
    objective: float
    cross_class_confusion: float
    imbalance: float
    mean_candidate_tools: float
    dangerous_crossings: int


@dataclass(frozen=True)
class PartitionResult:
    mapping: dict[str, str]
    members: dict[str, tuple[str, ...]]
    metrics: PartitionMetrics


class ConfusionPartitionOptimizer:
    """Agglomerate Toolsets with deterministic tie-breaking.

    Edges are bidirectional expected/predicted confusion counts. Semantic,
    hardware and risk boundaries are penalties in the merge objective, not
    retrieval features.
    """

    def __init__(
        self,
        taxonomy: StaticTaxonomy,
        *,
        confusion_weight: float = 1.0,
        imbalance_weight: float = 0.15,
        candidate_weight: float = 0.02,
        hardware_crossing_weight: float = 2.0,
        dangerous_crossing_weight: float = 8.0,
    ) -> None:
        self.taxonomy = taxonomy
        self.weights = (
            confusion_weight,
            imbalance_weight,
            candidate_weight,
            hardware_crossing_weight,
            dangerous_crossing_weight,
        )

    def optimize(
        self,
        rows: Iterable[Mapping[str, Any]],
        target_classes: int,
        *,
        allowed_splits: Sequence[str] = ("train", "calibration"),
    ) -> PartitionResult:
        allowed = {item.casefold() for item in allowed_splits}
        if "holdout" in allowed:
            raise SplitLeakageError("strict holdout cannot select taxonomy partitions")
        rows = list(rows)
        for row in rows:
            split = str(row.get("split", "calibration")).casefold()
            if split not in allowed:
                raise SplitLeakageError(f"row from forbidden split: {split}")
        toolsets = sorted(
            {item["toolset"] for item in self.taxonomy.planning_catalog()}
        )
        if not 1 <= target_classes <= len(toolsets):
            raise ValueError("target class count outside Toolset range")
        clusters = {item: (item,) for item in toolsets}
        edges = self._edges(rows)
        while len(clusters) > target_classes:
            keys = sorted(clusters)
            candidates = [
                (
                    self._merge_cost(clusters[left], clusters[right], edges),
                    left,
                    right,
                )
                for index, left in enumerate(keys)
                for right in keys[index + 1 :]
            ]
            _, left, right = min(candidates)
            members = tuple(sorted((*clusters.pop(left), *clusters.pop(right))))
            merged_id = self._stable_id(members)
            clusters[merged_id] = members
        mapping = {
            toolset: cluster_id
            for cluster_id, members in clusters.items()
            for toolset in members
        }
        return PartitionResult(
            mapping,
            {key: tuple(value) for key, value in sorted(clusters.items())},
            self._metrics(mapping, clusters, edges),
        )

    def compare(
        self,
        rows: Iterable[Mapping[str, Any]],
        class_counts: Sequence[int] = (10, *range(25, 36), 96),
    ) -> tuple[PartitionResult, ...]:
        materialized = list(rows)
        return tuple(
            self.optimize(materialized, count)
            for count in sorted(set(class_counts))
            if count <= len({x["toolset"] for x in self.taxonomy.planning_catalog()})
        )

    def _edges(
        self, rows: Iterable[Mapping[str, Any]]
    ) -> dict[tuple[str, str], float]:
        edges: dict[tuple[str, str], float] = {}
        for row in rows:
            expected = row.get("expected_tool") or row.get("expected", {}).get("tool")
            predicted = row.get("predicted_tool") or row.get("predicted", {}).get("tool")
            if not expected or not predicted or expected == predicted:
                continue
            try:
                left = self.taxonomy.tool(str(expected))["toolset_id"]
                right = self.taxonomy.tool(str(predicted))["toolset_id"]
            except Exception:
                continue
            edge = tuple(sorted((left, right)))
            edges[edge] = edges.get(edge, 0.0) + float(row.get("weight", 1.0))
        return edges

    @lru_cache(maxsize=None)
    def _cluster_profile(
        self, members: tuple[str, ...]
    ) -> tuple[frozenset[str], frozenset[str], int]:
        resources: set[str] = set()
        risks: set[str] = set()
        tool_count = 0
        for toolset in members:
            for candidate in self.taxonomy.candidates(
                level=self._tool_level(), parent_ids=(toolset,)
            ):
                tool = self.taxonomy.tool(candidate.id)
                resources.add(str(tool.get("resource_id") or tool.get("component") or toolset))
                risks.add(str(tool.get("risk_level") or "normal"))
                tool_count += 1
        return frozenset(resources), frozenset(risks), tool_count

    @staticmethod
    def _tool_level():
        from .interfaces import IntentLevel

        return IntentLevel.TOOL

    def _merge_cost(
        self,
        left: Sequence[str],
        right: Sequence[str],
        edges: Mapping[tuple[str, str], float],
    ) -> float:
        confusion = sum(
            edges.get(tuple(sorted((a, b))), 0.0) for a in left for b in right
        )
        left_resources, left_risks, left_size = self._cluster_profile(left)
        right_resources, right_risks, right_size = self._cluster_profile(right)
        hardware_cross = int(left_resources.isdisjoint(right_resources))
        danger_cross = int(
            left_risks != right_risks
            and ("dangerous" in left_risks or "dangerous" in right_risks)
        )
        confusion_w, imbalance_w, candidate_w, hardware_w, dangerous_w = self.weights
        # Lower is better: confusion rewards co-location; all other terms
        # discourage giant, heterogeneous or cross-risk classes.
        return (
            -confusion_w * confusion
            + imbalance_w * abs(left_size - right_size)
            + candidate_w * (left_size + right_size) ** 2
            + hardware_w * hardware_cross
            + dangerous_w * danger_cross
        )

    def _metrics(
        self,
        mapping: Mapping[str, str],
        clusters: Mapping[str, Sequence[str]],
        edges: Mapping[tuple[str, str], float],
    ) -> PartitionMetrics:
        cross = sum(
            weight
            for (left, right), weight in edges.items()
            if mapping[left] != mapping[right]
        )
        sizes = [self._cluster_profile(members)[2] for members in clusters.values()]
        mean = sum(sizes) / len(sizes)
        imbalance = math.sqrt(sum((size - mean) ** 2 for size in sizes) / len(sizes))
        dangerous_crossings = sum(
            1
            for members in clusters.values()
            if len(self._cluster_profile(members)[1]) > 1
            and "dangerous" in self._cluster_profile(members)[1]
        )
        objective = (
            self.weights[0] * cross
            + self.weights[1] * imbalance
            + self.weights[2] * mean
            + self.weights[4] * dangerous_crossings
        )
        return PartitionMetrics(
            len(clusters), objective, cross, imbalance, mean, dangerous_crossings
        )

    @staticmethod
    def _stable_id(members: Sequence[str]) -> str:
        digest = hashlib.sha256("\0".join(sorted(members)).encode()).hexdigest()[:12]
        return f"mid_{digest}"

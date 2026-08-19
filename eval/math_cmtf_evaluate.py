"""Stage-wise non-RAG evaluation with oracle, fix/break and latency funnels."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Iterable

STAGES = ("raw", "frontier_cmtf", "router", "typed_param")
LEVELS = ("l1", "l2", "tool")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[round((len(values) - 1) * quantile)]


def _correct(row: dict[str, Any], stage: str, field: str = "tool") -> bool:
    expected = row.get("expected", {}).get(field)
    actual = row.get("stages", {}).get(stage, {}).get(field)
    return expected is not None and expected == actual


def evaluate(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    materialized = list(rows)
    output: dict[str, Any] = {"rows": len(materialized), "oracle": {}, "stages": {}}
    for level in LEVELS:
        eligible = [row for row in materialized if row.get("expected", {}).get(level)]
        oracle = [
            row for row in eligible if row.get("oracle", {}).get(level) is not False
        ]
        output["oracle"][level] = {
            "correct": len(oracle),
            "total": len(eligible),
            "accuracy": _ratio(len(oracle), len(eligible)),
        }
    previous = None
    for stage in STAGES:
        eligible = [row for row in materialized if row.get("expected", {}).get("tool")]
        correct = sum(_correct(row, stage) for row in eligible)
        parameter_rows = [
            row
            for row in materialized
            if row.get("stages", {}).get(stage, {}).get("parameter_semantic_correct")
            is not None
        ]
        parameter_correct = sum(
            bool(row["stages"][stage]["parameter_semantic_correct"])
            for row in parameter_rows
        )
        fixed = broken = 0
        conditional_fix_rate = conditional_keep_rate = None
        if previous is not None:
            fixed = sum(
                not _correct(row, previous) and _correct(row, stage) for row in eligible
            )
            broken = sum(
                _correct(row, previous) and not _correct(row, stage) for row in eligible
            )
            previous_correct = sum(_correct(row, previous) for row in eligible)
            conditional_fix_rate = _ratio(fixed, len(eligible) - previous_correct)
            conditional_keep_rate = _ratio(
                previous_correct - broken, previous_correct
            )
        latencies = [
            float(row["stages"][stage]["latency_ms"])
            for row in materialized
            if isinstance(row.get("stages", {}).get(stage, {}).get("latency_ms"), (int, float))
        ]
        fallbacks = sum(
            bool(row.get("stages", {}).get(stage, {}).get("fallback"))
            for row in materialized
        )
        dangerous = [row for row in materialized if row.get("dangerous")]
        dangerous_false_calls = sum(
            bool(row.get("stages", {}).get(stage, {}).get("unsafe_call"))
            for row in dangerous
        )
        output["stages"][stage] = {
            "tool": {
                "correct": correct,
                "total": len(eligible),
                "cumulative_accuracy": _ratio(correct, len(eligible)),
                "fix": fixed,
                "break": broken,
                "conditional_fix_rate": conditional_fix_rate,
                "conditional_keep_rate": conditional_keep_rate,
            },
            "parameter_semantic": {
                "correct": parameter_correct,
                "total": len(parameter_rows),
                "accuracy": _ratio(parameter_correct, len(parameter_rows)),
            },
            "dangerous_false_call_rate": _ratio(
                dangerous_false_calls, len(dangerous)
            ),
            "fallback_ratio": _ratio(fallbacks, len(materialized)),
            "latency_ms": {
                "p50": _percentile(latencies, 0.50),
                "p90": _percentile(latencies, 0.90),
                "p95": _percentile(latencies, 0.95),
                "mean": statistics.fmean(latencies) if latencies else None,
            },
        }
        previous = stage
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.rows.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = evaluate(rows)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with args.csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "stage",
                "tool_accuracy",
                "parameter_semantic_accuracy",
                "fix",
                "break",
                "fallback_ratio",
                "dangerous_false_call_rate",
                "p50_ms",
                "p90_ms",
                "p95_ms",
            ),
        )
        writer.writeheader()
        for stage, metrics in result["stages"].items():
            writer.writerow(
                {
                    "stage": stage,
                    "tool_accuracy": metrics["tool"]["cumulative_accuracy"],
                    "parameter_semantic_accuracy": metrics["parameter_semantic"]["accuracy"],
                    "fix": metrics["tool"]["fix"],
                    "break": metrics["tool"]["break"],
                    "fallback_ratio": metrics["fallback_ratio"],
                    "dangerous_false_call_rate": metrics["dangerous_false_call_rate"],
                    "p50_ms": metrics["latency_ms"]["p50"],
                    "p90_ms": metrics["latency_ms"]["p90"],
                    "p95_ms": metrics["latency_ms"]["p95"],
                }
            )


if __name__ == "__main__":
    main()

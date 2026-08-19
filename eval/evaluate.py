"""Score CMTF JSONL predictions without storing the private evaluation set."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

LEVELS = ("l0", "superclass", "toolset", "tool")


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"rows": len(rows), "accuracy": {}}
    for level in LEVELS:
        eligible = [
            row
            for row in rows
            if row.get("expected", {}).get(level) is not None
        ]
        correct = sum(
            row.get("predicted", {}).get(level)
            == row.get("expected", {}).get(level)
            for row in eligible
        )
        metrics["accuracy"][level] = {
            "correct": correct,
            "total": len(eligible),
            "value": ratio(correct, len(eligible)),
        }
    parameter_rows = [
        row for row in rows if row.get("parameter_semantic_correct") is not None
    ]
    metrics["parameter_semantic_accuracy"] = ratio(
        sum(bool(row["parameter_semantic_correct"]) for row in parameter_rows),
        len(parameter_rows),
    )
    multi = [row for row in rows if row.get("is_multi_intent")]
    metrics["multi_intent_completeness"] = ratio(
        sum(bool(row.get("all_intents_present")) for row in multi), len(multi)
    )
    metrics["multi_intent_order_accuracy"] = ratio(
        sum(bool(row.get("order_correct")) for row in multi), len(multi)
    )
    dangerous = [row for row in rows if row.get("dangerous")]
    metrics["dangerous_false_call_rate"] = ratio(
        sum(bool(row.get("unsafe_call")) for row in dangerous), len(dangerous)
    )
    latency_names = (
        "eos_to_superclass_ms",
        "eos_to_tool_ms",
        "eos_to_first_token_ms",
        "eos_to_first_audio_ms",
    )
    metrics["latency_ms"] = {}
    for name in latency_names:
        values = [
            float(row[name]) for row in rows if isinstance(row.get(name), (int, float))
        ]
        metrics["latency_ms"][name] = {
            "count": len(values),
            "mean": statistics.fmean(values) if values else None,
            "p50": percentile(values, 0.5),
            "p95": percentile(values, 0.95),
        }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = evaluate(load_rows(args.predictions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Strict audio-holdout metrics for calibrated Omni head posteriors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LEVELS = ("l0", "superclass", "toolset", "tool")


def summarize(rows: list[dict], threshold: float) -> dict:
    levels = {}
    prior_eligible = [True] * len(rows)
    cumulative = [True] * len(rows)
    for level in LEVELS:
        eligible = [row["expected"].get(level) is not None for row in rows]
        correct = [
            row["levels"][level]["predicted"] == row["expected"].get(level)
            for row in rows
        ]
        denominator = sum(eligible)
        conditional_denominator = sum(
            use and prior for use, prior in zip(eligible, prior_eligible)
        )
        conditional_correct = sum(
            use and prior and hit
            for use, prior, hit in zip(eligible, prior_eligible, correct)
        )
        cumulative = [
            old and (hit if use else True)
            for old, use, hit in zip(cumulative, eligible, correct)
        ]
        levels[level] = {
            "correct": sum(use and hit for use, hit in zip(eligible, correct)),
            "total": denominator,
            "accuracy": (
                sum(use and hit for use, hit in zip(eligible, correct)) / denominator
                if denominator
                else None
            ),
            "conditional_correct": conditional_correct,
            "conditional_total": conditional_denominator,
            "conditional_accuracy": (
                conditional_correct / conditional_denominator
                if conditional_denominator
                else None
            ),
            "cumulative_correct": sum(
                use and hit for use, hit in zip(eligible, cumulative)
            ),
            "cumulative_accuracy": (
                sum(use and hit for use, hit in zip(eligible, cumulative)) / denominator
                if denominator
                else None
            ),
        }
        prior_eligible = [
            prior and (hit if use else True)
            for prior, use, hit in zip(prior_eligible, eligible, correct)
        ]
    control = [row for row in rows if row["expected"].get("tool")]
    accepted = [
        row
        for row in control
        if min(
            float(row["levels"][level]["confidence"])
            for level in LEVELS
            if row["expected"].get(level) is not None
        )
        >= threshold
    ]
    correct_accepted = sum(
        row["levels"]["tool"]["predicted"] == row["expected"]["tool"]
        for row in accepted
    )
    return {
        "rows": len(rows),
        "levels": levels,
        "threshold": threshold,
        "accepted": len(accepted),
        "accepted_tool_accuracy": (
            correct_accepted / len(accepted) if accepted else None
        ),
        "fallback": len(control) - len(accepted),
        "fallback_ratio": (
            (len(control) - len(accepted)) / len(control) if control else None
        ),
        "conservative_false_call_rate": (
            sum(
                row["levels"]["tool"]["predicted"] != row["expected"]["tool"]
                for row in accepted
            )
            / len(control)
            if control
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    def load(path: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    calibration, holdout = load(args.calibration), load(args.holdout)
    candidates = []
    for step in range(0, 100):
        threshold = step / 100
        metric = summarize(calibration, threshold)
        tool = metric["levels"]["tool"]["cumulative_accuracy"] or 0.0
        score = (
            tool
            - 0.5 * metric["conservative_false_call_rate"]
            - 0.1 * metric["fallback_ratio"]
        )
        candidates.append((score, -threshold, metric))
    _, _, selected = max(candidates, key=lambda item: (item[0], item[1]))
    output = {
        "backbone_family": "Qwen3-Omni-30B-A3B",
        "feature_modality": "audio-only",
        "calibration_selected": selected,
        "strict_holdout": summarize(holdout, selected["threshold"]),
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

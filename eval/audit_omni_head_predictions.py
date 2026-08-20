"""Audit hierarchical Omni-head predictions without touching strict holdout tuning."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


LEVELS = ("l0", "superclass", "toolset", "tool")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def argmax(scores: dict[str, Any], allowed: set[str] | None = None) -> str | None:
    candidates = (
        ((label, float(value)) for label, value in scores.items())
        if allowed is None
        else (
            (label, float(value))
            for label, value in scores.items()
            if label in allowed
        )
    )
    return max(candidates, key=lambda item: item[1], default=(None, 0.0))[0]


def audit(
    predictions: dict[str, list[dict[str, Any]]],
    manifests: dict[str, list[dict[str, Any]]],
    taxonomy: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    toolset_parent = {
        str(row["id"]): str(row["superclass_id"]) for row in taxonomy["toolsets"]
    }
    tool_parent = {
        str(row["id"]): str(row["toolset_id"]) for row in taxonomy["tools"]
    }
    canonical = {
        "l0": ["conversation", "subagent", "tool"],
        "superclass": sorted(str(row["id"]) for row in taxonomy["superclasses"]),
        "toolset": sorted(toolset_parent),
        "tool": sorted(tool_parent),
    }
    mapping_errors: list[dict[str, Any]] = []
    coverage: dict[str, Counter[str]] = defaultdict(Counter)
    split_labels: dict[str, dict[str, list[str]]] = {}
    for split, rows in manifests.items():
        observed = {level: set() for level in LEVELS}
        for row in rows:
            for level in LEVELS:
                value = row.get(level)
                if value is not None:
                    observed[level].add(str(value))
            tool = row.get("tool")
            toolset = row.get("toolset")
            superclass = row.get("superclass")
            if tool is not None and split == "train":
                coverage[str(tool)][str(row.get("modality") or "unknown")] += 1
            if tool is not None:
                if str(tool) not in tool_parent:
                    mapping_errors.append(
                        {"split": split, "id": row.get("id"), "error": "unknown_tool"}
                    )
                elif tool_parent[str(tool)] != str(toolset):
                    mapping_errors.append(
                        {
                            "split": split,
                            "id": row.get("id"),
                            "error": "tool_toolset_mismatch",
                        }
                    )
            if toolset is not None and (
                str(toolset) not in toolset_parent
                or toolset_parent[str(toolset)] != str(superclass)
            ):
                mapping_errors.append(
                    {
                        "split": split,
                        "id": row.get("id"),
                        "error": "toolset_superclass_mismatch",
                    }
                )
        split_labels[split] = {
            level: sorted(values) for level, values in observed.items()
        }

    metrics: dict[str, Any] = {}
    for split, rows in predictions.items():
        tool_rows = [row for row in rows if row["expected"].get("tool") is not None]
        counts: Counter[str] = Counter()
        for row in tool_rows:
            expected = row["expected"]
            scores = {
                level: row["levels"][level]["logits"] for level in LEVELS
            }
            predicted_superclass = argmax(scores["superclass"])
            predicted_toolset_global = argmax(scores["toolset"])
            predicted_tool_global = argmax(scores["tool"])
            predicted_toolset = argmax(
                scores["toolset"],
                {
                    label
                    for label, parent in toolset_parent.items()
                    if parent == predicted_superclass
                },
            )
            predicted_tool = argmax(
                scores["tool"],
                {
                    label
                    for label, parent in tool_parent.items()
                    if parent == predicted_toolset
                },
            )
            oracle_tool = argmax(
                scores["tool"],
                {
                    label
                    for label, parent in tool_parent.items()
                    if parent == str(expected["toolset"])
                },
            )
            if predicted_toolset == expected["toolset"]:
                counts["predicted_correct_toolset_total"] += 1
                counts["tool_given_predicted_correct_toolset"] += (
                    predicted_tool == expected["tool"]
                )
            counts["global_tool"] += predicted_tool_global == expected["tool"]
            counts["masked_tool"] += predicted_tool == expected["tool"]
            counts["oracle_tool_given_gold_toolset"] += oracle_tool == expected["tool"]
            counts["masked_toolset"] += predicted_toolset == expected["toolset"]
            counts["global_toolset"] += predicted_toolset_global == expected["toolset"]
            counts["predicted_tool_in_predicted_toolset"] += (
                predicted_tool is not None
                and tool_parent.get(predicted_tool) == predicted_toolset
            )
            counts["global_tool_in_global_toolset"] += (
                predicted_tool_global is not None
                and tool_parent.get(predicted_tool_global) == predicted_toolset_global
            )
        total = len(tool_rows)
        denominator = counts["predicted_correct_toolset_total"]
        metrics[split] = {
            "tool_rows": total,
            "global_tool_accuracy": counts["global_tool"] / total if total else None,
            "masked_tool_accuracy": counts["masked_tool"] / total if total else None,
            "oracle_tool_given_gold_toolset": (
                counts["oracle_tool_given_gold_toolset"] / total if total else None
            ),
            "tool_given_predicted_correct_toolset": (
                counts["tool_given_predicted_correct_toolset"] / denominator
                if denominator
                else None
            ),
            "masked_toolset_accuracy": (
                counts["masked_toolset"] / total if total else None
            ),
            "global_toolset_accuracy": (
                counts["global_toolset"] / total if total else None
            ),
            "predicted_tool_in_predicted_toolset": (
                counts["predicted_tool_in_predicted_toolset"] / total
                if total
                else None
            ),
            "global_tool_in_global_toolset": (
                counts["global_tool_in_global_toolset"] / total if total else None
            ),
        }

    train_coverage = {
        tool: {
            "audio": coverage[tool]["audio"],
            "text": coverage[tool]["text"],
            "total": sum(coverage[tool].values()),
        }
        for tool in canonical["tool"]
    }
    return {
        "metrics": metrics,
        "labels": {
            "metadata_matches_taxonomy": {
                level: metadata["labels"][level] == canonical[level]
                for level in LEVELS
            },
            "metadata": metadata["labels"],
            "observed_by_split": split_labels,
        },
        "mapping": {
            "error_count": len(mapping_errors),
            "errors": mapping_errors[:100],
        },
        "train_tool_coverage": train_coverage,
        "coverage_summary": {
            "tools": len(train_coverage),
            "zero_total": sum(row["total"] == 0 for row in train_coverage.values()),
            "zero_audio": sum(row["audio"] == 0 for row in train_coverage.values()),
            "zero_text": sum(row["text"] == 0 for row in train_coverage.values()),
            "min_total": min((row["total"] for row in train_coverage.values()), default=0),
            "max_total": max((row["total"] for row in train_coverage.values()), default=0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "calibration", "holdout"])
    args = parser.parse_args()
    predictions = {
        split: load_jsonl(args.predictions_dir / f"{split}.jsonl")
        for split in args.splits
    }
    manifests = {
        split: load_jsonl(args.manifests_dir / f"{split}.jsonl")
        for split in args.splits
    }
    result = audit(
        predictions,
        manifests,
        json.loads(args.taxonomy.read_text(encoding="utf-8")),
        json.loads(args.metadata.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""Join extracted audio features to taxonomy labels and make group-safe splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--text-features", type=Path)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    toolsets = {str(row["id"]): row for row in taxonomy["toolsets"]}
    by_executor: dict[str, list[dict]] = {}
    for tool in taxonomy["tools"]:
        for key in {str(tool["id"]), str(tool.get("executor_id") or "")} - {""}:
            by_executor.setdefault(key, []).append(tool)
    rows = [
        json.loads(line)
        for line in args.features.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    splits: dict[str, list[dict]] = {"train": [], "calibration": [], "holdout": []}
    skipped: dict[str, int] = {}
    for row in rows:
        group_id = str(row["id"])
        if row.get("kind") == "chat":
            labels = {
                "l0": "conversation",
                "superclass": None,
                "toolset": None,
                "tool": None,
            }
        else:
            executor = str((row.get("expected") or {}).get("api_name") or "")
            matches = by_executor.get(executor, [])
            if len(matches) != 1:
                reason = f"executor_mapping_count:{len(matches)}"
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            tool = matches[0]
            toolset = toolsets[str(tool["toolset_id"])]
            labels = {
                "l0": "tool",
                "superclass": str(toolset["superclass_id"]),
                "toolset": str(toolset["id"]),
                "tool": str(tool["id"]),
            }
        bucket = int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 70 else "calibration" if bucket < 85 else "holdout"
        variant = Path(str(row["feature_path"])).stem
        splits[split].append(
            {
                **row,
                **labels,
                "id": f"{group_id}:{variant}",
                "group_id": group_id,
                "modality": "audio",
            }
        )
    if args.text_features is not None:
        forbidden_queries = {
            str(row.get("text") or row.get("query") or "").strip()
            for name in ("calibration", "holdout")
            for row in splits[name]
        }
        text_rows = [
            json.loads(line)
            for line in args.text_features.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in text_rows:
            query = str(row.get("query") or row.get("text") or "").strip()
            if not query or query in forbidden_queries:
                continue
            executor = str(
                row.get("expected_tool")
                or (row.get("expected") or {}).get("tool")
                or row.get("tool_id")
                or ""
            )
            matches = by_executor.get(executor, [])
            if len(matches) != 1:
                reason = f"text_executor_mapping_count:{len(matches)}"
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            tool = matches[0]
            toolset = toolsets[str(tool["toolset_id"])]
            splits["train"].append(
                {
                    **row,
                    "id": f"text:{row['id']}",
                    "group_id": f"text:{row['id']}",
                    "l0": "tool",
                    "superclass": str(toolset["superclass_id"]),
                    "toolset": str(toolset["id"]),
                    "tool": str(tool["id"]),
                    "modality": "text",
                }
            )
    group_sets = [
        {row["group_id"] for row in splits[name]}
        for name in ("train", "calibration", "holdout")
    ]
    if (
        group_sets[0] & group_sets[1]
        or group_sets[0] & group_sets[2]
        or group_sets[1] & group_sets[2]
    ):
        raise RuntimeError("audio augmentation group leakage")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in splits.items():
        (args.output_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values),
            encoding="utf-8",
        )
    (args.output_dir / "split_metadata.json").write_text(
        json.dumps(
            {
                "rows": {name: len(values) for name, values in splits.items()},
                "groups": {
                    name: len({row["group_id"] for row in values})
                    for name, values in splits.items()
                },
                "skipped": skipped,
                "group_leakage": False,
                "strict_holdout_modality": "audio-only",
                "text_auxiliary_ratio": (
                    sum(row["modality"] == "text" for row in splits["train"])
                    / max(len(splits["train"]), 1)
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

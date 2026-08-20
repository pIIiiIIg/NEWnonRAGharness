"""Create deterministic, tool-stratified, leakage-safe Head data splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _digest(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode("utf-8")).hexdigest()


def _normalise_query(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", "", value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tool_lookup(taxonomy: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    tools = {str(row["id"]): row for row in taxonomy["tools"]}
    executors: dict[str, list[str]] = defaultdict(list)
    for row in taxonomy["tools"]:
        executors[str(row.get("executor_id") or row["id"])].append(str(row["id"]))
    return tools, executors


def _derive_rows(
    source_rows: list[dict[str, Any]], taxonomy: dict[str, Any]
) -> tuple[list[dict[str, Any]], Counter[str]]:
    tools, executors = _tool_lookup(taxonomy)
    toolsets = {str(row["id"]): row for row in taxonomy["toolsets"]}
    skipped: Counter[str] = Counter()
    output: list[dict[str, Any]] = []
    seen_samples: set[str] = set()
    for source in source_rows:
        query = str(source.get("query") or source.get("text") or "").strip()
        executor = str(
            source.get("tool")
            or source.get("expected_tool")
            or source.get("tool_id")
            or ""
        )
        candidates = [executor] if executor in tools else executors.get(executor, [])
        if not query:
            skipped["missing_query"] += 1
            continue
        if len(candidates) != 1:
            skipped[f"executor_mapping_count:{len(candidates)}"] += 1
            continue
        sample_id = str(source.get("sample_id") or _digest(query, 0)[:20])
        if sample_id in seen_samples:
            skipped["duplicate_sample_id"] += 1
            continue
        seen_samples.add(sample_id)
        tool_id = candidates[0]
        tool = tools[tool_id]
        toolset = toolsets[str(tool["toolset_id"])]
        output.append(
            {
                **source,
                "sample_id": sample_id,
                "query": query,
                "l0": "tool",
                "superclass": str(toolset["superclass_id"]),
                "toolset": str(toolset["id"]),
                "tool": tool_id,
                "expected_tool": tool_id,
                "_query_group": _normalise_query(query),
            }
        )
    return output, skipped


def split_rows(
    rows: list[dict[str, Any]], *, seed: int, calibration_fraction: float
) -> tuple[dict[str, list[dict[str, Any]]], Counter[str]]:
    """Split whole normalized-query groups; strict holdout is never tuned."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["_query_group"])].append(row)

    skipped: Counter[str] = Counter()
    per_tool: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for query_group, members in groups.items():
        labels = {str(row["tool"]) for row in members}
        if len(labels) != 1:
            skipped["conflicting_normalized_query"] += len(members)
            continue
        per_tool[next(iter(labels))].append((query_group, members))

    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "calibration": [],
        "strict_holdout": [],
    }
    for tool_id, tool_groups in sorted(per_tool.items()):
        ordered = sorted(tool_groups, key=lambda item: (_digest(item[0], seed), item[0]))
        if len(ordered) < 2:
            skipped["singleton_tool_train_only"] += sum(
                len(members) for _, members in ordered
            )
            for _, members in ordered:
                for row in members:
                    clean = {
                        key: value
                        for key, value in row.items()
                        if key != "_query_group"
                    }
                    clean["split"] = "train"
                    splits["train"].append(clean)
            continue
        # Preserve one independently selected group per tool as strict holdout.
        holdout = ordered[0]
        remaining = ordered[1:]
        calibration_count = (
            max(1, round(len(remaining) * calibration_fraction))
            if len(remaining) >= 2
            else 0
        )
        assignments = {
            "strict_holdout": [holdout],
            "calibration": remaining[:calibration_count],
            "train": remaining[calibration_count:],
        }
        for split, selected in assignments.items():
            for _, members in selected:
                for row in members:
                    clean = {key: value for key, value in row.items() if key != "_query_group"}
                    clean["split"] = split
                    splits[split].append(clean)

    for split in splits:
        splits[split].sort(key=lambda row: (_digest(str(row["sample_id"]), seed), row["sample_id"]))
    return splits, skipped


def _assert_no_leakage(splits: dict[str, list[dict[str, Any]]]) -> None:
    sample_sets = {
        split: {str(row["sample_id"]) for row in rows}
        for split, rows in splits.items()
    }
    query_sets = {
        split: {_normalise_query(str(row["query"])) for row in rows}
        for split, rows in splits.items()
    }
    names = sorted(splits)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if sample_sets[left] & sample_sets[right]:
                raise RuntimeError(f"sample leakage between {left} and {right}")
            if query_sets[left] & query_sets[right]:
                raise RuntimeError(f"normalized-query leakage between {left} and {right}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True, nargs="+")
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--calibration-fraction", type=float, default=0.10)
    args = parser.parse_args()
    if not 0 < args.calibration_fraction < 0.5:
        raise ValueError("calibration fraction must be between zero and 0.5")

    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    source_rows = [
        row for manifest in args.manifest for row in _load_jsonl(manifest)
    ]
    derived, derive_skips = _derive_rows(source_rows, taxonomy)
    splits, split_skips = split_rows(
        derived, seed=args.seed, calibration_fraction=args.calibration_fraction
    )
    _assert_no_leakage(splits)
    args.output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, rows in splits.items():
        path = args.output / f"{split}.jsonl"
        path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
            ),
            encoding="utf-8",
        )
        paths[split] = path

    metadata = {
        "format_version": 2,
        "source_rows": len(source_rows),
        "mapped_rows": len(derived),
        "seed": args.seed,
        "calibration_fraction": args.calibration_fraction,
        "strategy": (
            "per-tool SHA256 ordering; one normalized-query group to strict holdout, "
            "10% of remaining groups to calibration, rest to train"
        ),
        "rows": {split: len(rows) for split, rows in splits.items()},
        "tools": {
            split: len({str(row["tool"]) for row in rows})
            for split, rows in splits.items()
        },
        "skipped": dict(sorted((derive_skips + split_skips).items())),
        "leakage_checks": {
            "sample_id_overlap": 0,
            "normalized_query_overlap": 0,
            "strict_holdout_used_for_fitting": False,
        },
        "sha256": {
            "source_manifests": {
                str(path): _sha256(path) for path in args.manifest
            },
            "taxonomy": _sha256(args.taxonomy),
            **{split: _sha256(path) for split, path in paths.items()},
        },
    }
    (args.output / "split_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()

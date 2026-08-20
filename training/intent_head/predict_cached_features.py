"""Emit complete Omni-head logits for calibration/frontier fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LEVELS = ("l0", "superclass", "toolset", "tool")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    import torch
    from torch import nn

    metadata = json.loads(
        (args.artifact / "metadata.json").read_text(encoding="utf-8")
    )
    labels: dict[str, list[str]] = metadata["labels"]
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    toolset_parent = {
        str(row["id"]): str(row["superclass_id"])
        for row in taxonomy["toolsets"]
    }
    tool_parent = {
        str(row["id"]): str(row["toolset_id"]) for row in taxonomy["tools"]
    }
    heads = nn.ModuleDict(
        {
            level: nn.Linear(int(metadata["hidden_size"]), len(labels[level]))
            for level in LEVELS
        }
    )
    heads.load_state_dict(
        torch.load(args.artifact / "heads.pt", map_location="cpu", weights_only=True)
    )
    heads.eval()
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as sink, torch.inference_mode():
        for row in rows:
            feature = torch.load(
                row["feature_path"], map_location="cpu", weights_only=True
            ).float()
            raw_logits = {level: heads[level](feature).float() for level in LEVELS}
            super_logp = torch.log_softmax(raw_logits["superclass"], dim=0)
            super_scores = {
                label: super_logp[index]
                for index, label in enumerate(labels["superclass"])
            }
            toolset_scores = {}
            for superclass in labels["superclass"]:
                indices = [
                    index
                    for index, label in enumerate(labels["toolset"])
                    if toolset_parent.get(label) == superclass
                ]
                if not indices:
                    continue
                conditional = torch.log_softmax(raw_logits["toolset"][indices], dim=0)
                for index, value in zip(indices, conditional):
                    toolset_scores[labels["toolset"][index]] = (
                        super_scores[superclass] + value
                    )
            tool_scores = {}
            for toolset in labels["toolset"]:
                indices = [
                    index
                    for index, label in enumerate(labels["tool"])
                    if tool_parent.get(label) == toolset
                ]
                if not indices or toolset not in toolset_scores:
                    continue
                conditional = torch.log_softmax(raw_logits["tool"][indices], dim=0)
                for index, value in zip(indices, conditional):
                    tool_scores[labels["tool"][index]] = (
                        toolset_scores[toolset] + value
                    )
            effective = {
                "l0": {
                    label: raw_logits["l0"][index]
                    for index, label in enumerate(labels["l0"])
                },
                "superclass": super_scores,
                "toolset": toolset_scores,
                "tool": tool_scores,
            }
            output = {
                "id": row["id"],
                "sample_id": row["id"],
                "group_id": row.get("group_id"),
                "split": args.split,
                "query": row.get("text") or row.get("query") or "",
                "expected": {
                    level: row.get(level) for level in LEVELS
                },
                "expected_params": (row.get("expected") or {}).get("parameters", {}),
                "levels": {
                    level: {
                        "logits": {
                            label: float(value)
                            for label, value in effective[level].items()
                        }
                    }
                    for level in LEVELS
                },
                "modality": "audio",
                "feature_boundary": row.get("feature_boundary"),
            }
            sink.write(json.dumps(output, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

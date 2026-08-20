"""Train hierarchical heads from frozen, production-matched Omni features."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

try:
    from training.intent_head.data_boundary import guard_training_inputs
except ModuleNotFoundError:
    from data_boundary import guard_training_inputs


LEVELS = ("l0", "superclass", "toolset", "tool")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--source-approval", type=Path, required=True)
    parser.add_argument(
        "--eval-denylist", type=Path, action="append", required=True
    )
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--contrastive-weight", type=float, default=0.0)
    parser.add_argument("--consistency-weight", type=float, default=0.0)
    parser.add_argument(
        "--audio-repeat",
        type=int,
        default=1,
        help="Repeat audio training rows to counter text-auxiliary modality imbalance.",
    )
    parser.add_argument("--seed", type=int, default=20260819)
    args = parser.parse_args()

    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset

    def load(path: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    approved_sources = guard_training_inputs(
        [args.train_manifest, args.calibration_manifest],
        args.source_approval,
        args.eval_denylist,
    )
    train, calibration = map(load, (args.train_manifest, args.calibration_manifest))
    if args.audio_repeat < 1:
        raise ValueError("--audio-repeat must be at least one")
    ids = [{str(row["id"]) for row in split} for split in (train, calibration)]
    groups = [
        {str(row.get("semantic_group_id") or row.get("group_id")) for row in split}
        for split in (train, calibration)
    ]
    if ids[0] & ids[1] or groups[0] & groups[1]:
        raise RuntimeError("train/calibration leakage")
    original_train = train
    train = [
        row
        for row in original_train
        for _ in range(args.audio_repeat if row.get("modality") == "audio" else 1)
    ]
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    labels = {
        "l0": ["conversation", "subagent", "tool"],
        "superclass": sorted(str(row["id"]) for row in taxonomy["superclasses"]),
        "toolset": sorted(str(row["id"]) for row in taxonomy["toolsets"]),
        "tool": sorted(str(row["id"]) for row in taxonomy["tools"]),
    }
    label_ids = {
        level: {value: index for index, value in enumerate(values)}
        for level, values in labels.items()
    }
    toolsets_by_superclass: dict[str, set[str]] = {}
    for row in taxonomy["toolsets"]:
        toolsets_by_superclass.setdefault(str(row["superclass_id"]), set()).add(
            str(row["id"])
        )
    tools_by_toolset: dict[str, set[str]] = {}
    for row in taxonomy["tools"]:
        tools_by_toolset.setdefault(str(row["toolset_id"]), set()).add(str(row["id"]))
    sample = torch.load(train[0]["feature_path"], map_location="cpu", weights_only=True)
    hidden_size = int(sample.numel())

    class Features(Dataset):
        def __len__(self):
            return len(train)

        def __getitem__(self, index):
            row = train[index]
            return {
                "feature": torch.load(
                    row["feature_path"], map_location="cpu", weights_only=True
                ).float(),
                **{
                    level: torch.tensor(label_ids[level].get(str(row.get(level)), -100))
                    for level in LEVELS
                },
            }

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    heads = nn.ModuleDict(
        {level: nn.Linear(hidden_size, len(labels[level])) for level in LEVELS}
    ).to(device)
    counts = {
        level: torch.bincount(
            torch.tensor(
                [
                    label_ids[level][str(row[level])]
                    for row in train
                    if row.get(level) in label_ids[level]
                ]
            ),
            minlength=len(labels[level]),
        ).clamp(min=1)
        for level in LEVELS
    }
    weights = {
        level: (counts[level].sum() / counts[level]).sqrt().to(device)
        for level in LEVELS
    }
    loader = DataLoader(
        Features(),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(heads.parameters(), lr=args.learning_rate)
    for _ in range(args.epochs):
        for batch in loader:
            features = batch["feature"].to(device)
            raw_logits = {level: heads[level](features) for level in LEVELS}
            logits = dict(raw_logits)

            def mask_children(
                level: str,
                parent_level: str,
                children: dict[str, set[str]],
            ):
                masked = logits[level].clone()
                parent_targets = batch[parent_level].tolist()
                for index, parent_target in enumerate(parent_targets):
                    if parent_target < 0:
                        continue
                    parent = labels[parent_level][parent_target]
                    allowed = children.get(parent, set())
                    blocked = torch.tensor(
                        [label not in allowed for label in labels[level]],
                        device=device,
                    )
                    masked[index].masked_fill_(blocked, torch.finfo(masked.dtype).min)
                return masked

            logits["toolset"] = mask_children(
                "toolset", "superclass", toolsets_by_superclass
            )
            logits["tool"] = mask_children("tool", "toolset", tools_by_toolset)
            losses = []
            for level in LEVELS:
                targets = batch[level].to(device)
                if (targets != -100).any():
                    losses.append(
                        F.cross_entropy(
                            logits[level],
                            targets,
                            weight=weights[level],
                            ignore_index=-100,
                        )
                    )
            # Same-family labels are naturally hard negatives because each
            # hierarchy stage is trained over its complete sibling label set.
            loss = sum(losses)
            if args.contrastive_weight:
                normalized = F.normalize(logits["toolset"], dim=-1)
                labels_toolset = batch["toolset"].to(device)
                similarities = normalized @ normalized.T
                positive = labels_toolset[:, None] == labels_toolset[None, :]
                positive.fill_diagonal_(False)
                if positive.any():
                    loss = loss + args.contrastive_weight * (
                        1 - similarities[positive].mean()
                    )
            if args.consistency_weight:

                def aggregate_children(
                    child_logits,
                    parent_labels: list[str],
                    child_labels: list[str],
                    child_parent: dict[str, set[str]],
                ):
                    columns = []
                    for parent in parent_labels:
                        indices = [
                            index
                            for index, child in enumerate(child_labels)
                            if child in child_parent.get(parent, set())
                        ]
                        columns.append(
                            torch.logsumexp(child_logits[:, indices], dim=-1)
                        )
                    return torch.stack(columns, dim=-1)

                super_from_toolset = aggregate_children(
                    raw_logits["toolset"],
                    labels["superclass"],
                    labels["toolset"],
                    toolsets_by_superclass,
                )
                toolset_from_tool = aggregate_children(
                    raw_logits["tool"],
                    labels["toolset"],
                    labels["tool"],
                    tools_by_toolset,
                )
                consistency_losses = []
                for derived, level in (
                    (super_from_toolset, "superclass"),
                    (toolset_from_tool, "toolset"),
                ):
                    targets = batch[level].to(device)
                    valid = targets != -100
                    if valid.any():
                        consistency_losses.append(
                            F.cross_entropy(derived[valid], targets[valid])
                        )
                if consistency_losses:
                    loss = loss + args.consistency_weight * sum(consistency_losses)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    args.output.mkdir(parents=True, exist_ok=True)
    weights_path = args.output / "heads.pt"
    torch.save(heads.state_dict(), weights_path)
    metadata = {
        "format_version": 3,
        "backbone_family": "Qwen3-Omni-30B-A3B",
        "feature_boundary": "thinker_last_hidden_audio_stream",
        "hidden_size": hidden_size,
        "dtype": "bfloat16",
        "labels": labels,
        "heads_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "splits": {
            "train": len(original_train),
            "calibration": len(calibration),
        },
        "approved_source_sha256": approved_sources,
        "text_auxiliary_ratio": (
            sum(row.get("modality") == "text" for row in original_train)
            / max(len(original_train), 1)
        ),
        "effective_audio_repeat": args.audio_repeat,
        "effective_train_rows": len(train),
        "loss": {
            "hierarchical_masked": True,
            "class_balanced": True,
            "same_family_hard_negatives": True,
            "contrastive_weight": args.contrastive_weight,
            "consistency_weight": args.consistency_weight,
        },
        "seed": args.seed,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

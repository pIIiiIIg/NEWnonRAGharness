"""Train and export hierarchical heads while keeping Qwen frozen."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

try:
    from training.intent_head.data_boundary import guard_training_inputs
except ModuleNotFoundError:
    from data_boundary import guard_training_inputs
from model import HierarchicalIntentHead

LEVELS = ("l0", "superclass", "toolset", "tool")


class IntentDataset(Dataset):
    def __init__(self, path: Path, tokenizer: object, labels: dict[str, list[str]]):
        self.rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.tokenizer = tokenizer
        self.label_ids = {
            level: {label: index for index, label in enumerate(values)}
            for level, values in labels.items()
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        encoded = self.tokenizer(
            row["query"],
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        for level in LEVELS:
            item[f"label_{level}"] = torch.tensor(self.label_ids[level][row[level]])
        return item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--source-approval", type=Path, required=True)
    parser.add_argument(
        "--eval-denylist", type=Path, action="append", required=True
    )
    parser.add_argument("--taxonomy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16"
    )
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    guard_training_inputs(
        [args.train_jsonl], args.source_approval, args.eval_denylist
    )
    rows = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.taxonomy is None:
        labels = {
            level: sorted({row[level] for row in rows})
            for level in LEVELS
        }
    else:
        taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
        labels = {
            "l0": ["conversation", "subagent", "tool"],
            "superclass": sorted(
                str(row["id"]) for row in taxonomy["superclasses"]
            ),
            "toolset": sorted(str(row["id"]) for row in taxonomy["toolsets"]),
            "tool": sorted(str(row["id"]) for row in taxonomy["tools"]),
        }
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dtype = getattr(torch, args.dtype)
    backbone = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, dtype=dtype
    )
    hidden_size = int(backbone.config.hidden_size)
    model = HierarchicalIntentHead(
        backbone, hidden_size, {key: len(value) for key, value in labels.items()}
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device, dtype=dtype)
    loader = DataLoader(
        IntentDataset(args.train_jsonl, tokenizer, labels),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(model.heads.parameters(), lr=args.learning_rate)
    for _ in range(args.epochs):
        model.train()
        for batch in loader:
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            loss = sum(
                F.cross_entropy(logits[level], batch[f"label_{level}"].to(device))
                for level in LEVELS
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    args.output.mkdir(parents=True, exist_ok=True)
    heads_path = args.output / "heads.pt"
    torch.save(model.heads.state_dict(), heads_path)
    source_sha256 = hashlib.sha256(args.train_jsonl.read_bytes()).hexdigest()
    heads_sha256 = hashlib.sha256(heads_path.read_bytes()).hexdigest()
    (args.output / "metadata.json").write_text(
        json.dumps(
            {
                "base_model": args.model,
                "hidden_size": hidden_size,
                "labels": labels,
                "format_version": 2,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "training": {
                    "rows": len(rows),
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "seed": args.seed,
                    "dtype": args.dtype,
                    "frozen_backbone": True,
                    "optimizer": "AdamW",
                    "source_sha256": source_sha256,
                    "taxonomy_sha256": (
                        hashlib.sha256(args.taxonomy.read_bytes()).hexdigest()
                        if args.taxonomy is not None
                        else None
                    ),
                    "heads_sha256": heads_sha256,
                    "torch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "device": str(device),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    tokenizer.save_pretrained(args.output / "tokenizer")


if __name__ == "__main__":
    main()

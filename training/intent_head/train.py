"""Train and export hierarchical heads while keeping Qwen frozen."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = {
        level: sorted({row[level] for row in rows})
        for level in LEVELS
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    backbone = AutoModel.from_pretrained(args.model, trust_remote_code=True)
    hidden_size = int(backbone.config.hidden_size)
    model = HierarchicalIntentHead(
        backbone, hidden_size, {key: len(value) for key, value in labels.items()}
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(
        IntentDataset(args.train_jsonl, tokenizer, labels),
        batch_size=args.batch_size,
        shuffle=True,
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
    torch.save(model.heads.state_dict(), args.output / "heads.pt")
    (args.output / "metadata.json").write_text(
        json.dumps(
            {
                "base_model": args.model,
                "hidden_size": hidden_size,
                "labels": labels,
                "format_version": 1,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    tokenizer.save_pretrained(args.output / "tokenizer")


if __name__ == "__main__":
    main()

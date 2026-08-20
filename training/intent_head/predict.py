"""Emit complete hierarchical logits and posteriors for offline calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from model import HierarchicalIntentHead

LEVELS = ("l0", "superclass", "toolset", "tool")


class QueryDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any) -> None:
        self.rows = rows
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            str(self.rows[index]["query"]),
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )
        return {key: value.squeeze(0) for key, value in encoded.items()}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    metadata = json.loads((args.artifact / "metadata.json").read_text(encoding="utf-8"))
    labels: dict[str, list[str]] = metadata["labels"]
    dtype = getattr(torch, metadata.get("training", {}).get("dtype", "bfloat16"))
    tokenizer = AutoTokenizer.from_pretrained(args.artifact / "tokenizer")
    backbone = AutoModel.from_pretrained(
        metadata["base_model"], trust_remote_code=True, dtype=dtype
    )
    model = HierarchicalIntentHead(
        backbone,
        int(metadata["hidden_size"]),
        {level: len(values) for level, values in labels.items()},
    )
    model.heads.load_state_dict(
        torch.load(args.artifact / "heads.pt", map_location="cpu", weights_only=True)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device, dtype=dtype).eval()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    loader = DataLoader(
        QueryDataset(rows, tokenizer), batch_size=args.batch_size, shuffle=False
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    offset = 0
    with args.output.open("w", encoding="utf-8") as handle, torch.inference_mode():
        for batch in loader:
            batch_started = time.perf_counter()
            logits = model(
                batch["input_ids"].to(device), batch["attention_mask"].to(device)
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - batch_started) * 1000
            size = int(batch["input_ids"].shape[0])
            for local_index in range(size):
                source = rows[offset + local_index]
                levels: dict[str, Any] = {}
                for level in LEVELS:
                    values = logits[level][local_index].float().cpu()
                    probabilities = torch.softmax(values, dim=0)
                    predicted_index = int(probabilities.argmax())
                    levels[level] = {
                        "predicted": labels[level][predicted_index],
                        "confidence": float(probabilities[predicted_index]),
                        "logits": {
                            label: float(value)
                            for label, value in zip(labels[level], values.tolist())
                        },
                        "posteriors": {
                            label: float(value)
                            for label, value in zip(
                                labels[level], probabilities.tolist()
                            )
                        },
                    }
                record = {
                    "sample_id": source["sample_id"],
                    "split": source.get("split"),
                    "query": source["query"],
                    "expected": {
                        level: source.get(level) for level in LEVELS
                    },
                    "expected_params": source.get("expected_params", {}),
                    "scorable": source.get("scorable", {}),
                    "semantic_cluster": source.get("semantic_cluster"),
                    "levels": levels,
                    "batch_inference_ms_per_row": elapsed_ms / size,
                }
                handle.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                )
            offset += size
    elapsed = time.perf_counter() - started
    run_metadata = {
        "rows": len(rows),
        "batch_size": args.batch_size,
        "device": str(device),
        "elapsed_seconds": elapsed,
        "rows_per_second": len(rows) / elapsed if elapsed else None,
        "input_sha256": _sha256(args.input),
        "artifact_heads_sha256": _sha256(args.artifact / "heads.pt"),
        "output_sha256": _sha256(args.output),
        "complete_levels": list(LEVELS),
        "complete_logits_and_posteriors": True,
        "calibrated": False,
    }
    (args.output.parent / f"{args.output.stem}.metadata.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_metadata))


if __name__ == "__main__":
    main()

"""Extract auxiliary text features from the Omni Thinker (never an 8B backbone)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from nonrag_streaming.qwen_engine import QwenRuntime
try:
    from training.intent_head.data_boundary import guard_training_inputs
except ModuleNotFoundError:
    from data_boundary import guard_training_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-approval", type=Path, required=True)
    parser.add_argument(
        "--eval-denylist", type=Path, action="append", required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import torch

    guard_training_inputs(
        [args.manifest], args.source_approval, args.eval_denylist
    )
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    os.environ["OMNI_INTENT_HEAD_REQUIRED"] = "0"
    runtime = QwenRuntime(args.model)
    runtime.load()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "text-features.jsonl"
    with manifest.open("w", encoding="utf-8") as sink, torch.inference_mode():
        for index, row in enumerate(rows):
            text = str(row.get("query") or row.get("text") or row.get("utterance") or "")
            if not text:
                continue
            prompt = (
                "<|im_start|>system\n你是车载语音助手。<|im_end|>\n"
                f"<|im_start|>user\n{text}<|im_end|>"
            )
            ids = runtime.tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
            embeddings = runtime.embed_ids(ids)
            captured = []

            def hook(_module, values):
                captured.append(values[0])

            handle = runtime.model.lm_head.register_forward_pre_hook(hook)
            positions = (
                torch.arange(len(ids), device=runtime.device)
                .view(1, 1, -1)
                .expand(3, 1, -1)
            )
            try:
                runtime.model(
                    inputs_embeds=embeddings,
                    position_ids=positions,
                    use_cache=False,
                )
            finally:
                handle.remove()
            pooled = captured[0][0].float().mean(dim=0).cpu()
            source_id = str(row.get("sample_id") or row.get("id") or index)
            feature_path = args.output_dir / f"{source_id}.pt"
            torch.save(pooled, feature_path)
            sink.write(
                json.dumps(
                    {
                        **row,
                        "id": source_id,
                        "feature_path": str(feature_path),
                        "modality": "text",
                        "feature_boundary": "omni_thinker_text_auxiliary",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()

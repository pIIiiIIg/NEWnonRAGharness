"""Extract production-matched Qwen3-Omni audio/Thinker hidden features.

Launch one process per GPU with RANK/WORLD_SIZE (or torchrun). Each process
reads only its deterministic manifest shard and writes a distinct output file.
No server ports are opened and no process cleanup is performed by this script.
"""

from __future__ import annotations

import argparse
import json
import os
import wave
from pathlib import Path

from nonrag_streaming.qwen_engine import QwenRuntime, QwenStreamSession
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
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    import torch

    rank = int(os.getenv("RANK", os.getenv("LOCAL_RANK", "0")))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("Omni feature extraction requires CUDA")
    guard_training_inputs(
        [args.manifest], args.source_approval, args.eval_denylist
    )
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    shard = [row for index, row in enumerate(rows) if index % world == rank]
    if args.limit is not None:
        shard = shard[: args.limit]
    os.environ["OMNI_INTENT_HEAD_REQUIRED"] = "0"
    runtime = QwenRuntime(args.model)
    runtime.load()
    runtime.intent_head = object()  # type: ignore[assignment]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"features-rank-{rank:02d}-of-{world:02d}.jsonl"
    with output.open("w", encoding="utf-8") as sink:
        for row in shard:
            audio_path = row.get("audio_path") or row.get("wav")
            if not audio_path:
                # Missing-audio rows belong only in an explicitly measured
                # text-auxiliary split; never silently synthesize audio here.
                continue
            with wave.open(str(audio_path), "rb") as source:
                if (
                    source.getnchannels() != 1
                    or source.getsampwidth() != 2
                    or source.getframerate() != args.sample_rate
                ):
                    raise RuntimeError(
                        f"expected mono PCM16 {args.sample_rate}Hz: {audio_path}"
                    )
                pcm = source.readframes(source.getnframes())
            session = QwenStreamSession(runtime, "你是车载语音助手。")
            full_chunks = session.push_pcm16(pcm)
            session._flush_tail()
            pooled = session.intent_states.snapshot().cpu()
            sample_id = str(row["id"])
            variant = Path(str(audio_path)).stem
            feature_path = args.output_dir / f"{sample_id}__{variant}.pt"
            torch.save(pooled, feature_path)
            sink.write(
                json.dumps(
                    {
                        **row,
                        "feature_path": str(feature_path),
                        "modality": "audio",
                        "feature_boundary": "thinker_last_hidden_audio_stream",
                        "rank": rank,
                        "full_audio_chunks": full_chunks,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()

"""Real-model smoke for the shared Thinker hidden-state boundary."""

from __future__ import annotations

import argparse
import json
import os
import wave
from pathlib import Path

from nonrag_streaming.qwen_engine import QwenRuntime, QwenStreamSession


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()
    os.environ["OMNI_INTENT_HEAD_REQUIRED"] = "0"
    runtime = QwenRuntime(args.model)
    runtime.load()
    # Capture is gated by head availability in production. A non-callable
    # sentinel enables capture without requiring trained weights for this smoke.
    runtime.intent_head = object()  # type: ignore[assignment]
    session = QwenStreamSession(runtime, "你是车载语音助手。")
    with wave.open(str(args.audio), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise RuntimeError("smoke audio must be mono PCM16 WAV")
        if source.getframerate() != 16000:
            raise RuntimeError("smoke audio must be 16 kHz")
        pcm = source.readframes(source.getnframes())
    chunks = session.push_pcm16(pcm)
    session._flush_tail()
    pooled = session.intent_states.snapshot()
    print(
        json.dumps(
            {
                "status": "ok",
                "boundary": "thinker_lm_head_input_same_forward",
                "chunks": chunks,
                "hidden_shape": list(pooled.shape),
                "hidden_dtype": str(pooled.dtype),
                "hidden_device": str(pooled.device),
                "finite": bool(pooled.isfinite().all()),
                "generation": session.intent_states.generation,
            }
        )
    )


if __name__ == "__main__":
    main()

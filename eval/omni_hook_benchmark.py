"""Measure real same-forward hook overhead and post-EOS head latency."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import wave
from pathlib import Path

from nonrag_streaming.qwen_engine import QwenRuntime, QwenStreamSession


def percentile(values: list[float], q: float) -> float:
    return sorted(values)[round((len(values) - 1) * q)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=8)
    args = parser.parse_args()
    import torch

    os.environ["OMNI_INTENT_HEAD_ARTIFACT"] = str(args.artifact)
    os.environ["NONRAG_TAXONOMY_PATH"] = str(args.taxonomy)
    os.environ["OMNI_INTENT_HEAD_REQUIRED"] = "1"
    runtime = QwenRuntime(args.model)
    runtime.load()
    trained_head = runtime.intent_head
    with wave.open(str(args.audio), "rb") as source:
        pcm = source.readframes(source.getnframes())

    def run(capture: bool) -> tuple[float, float | None]:
        runtime.intent_head = trained_head if capture else None
        session = QwenStreamSession(runtime, "你是车载语音助手。")
        torch.cuda.synchronize()
        started = time.perf_counter()
        session.push_pcm16(pcm)
        session._flush_tail()
        torch.cuda.synchronize()
        feed_ms = (time.perf_counter() - started) * 1000
        if not capture:
            return feed_ms, None
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = session.classify_intent(
            commit=True, generation=session.intent_states.generation
        )
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000
        return feed_ms, max(elapsed_ms, float(result["eos_head_latency_ms"]))

    run(False)
    run(True)
    baseline, hooked, eos, paired = [], [], [], []
    for index in range(args.iterations):
        order = (False, True) if index % 2 == 0 else (True, False)
        pair = {}
        post = None
        for capture in order:
            value, candidate = run(capture)
            pair[capture] = value
            if candidate is not None:
                post = candidate
        baseline.append(pair[False])
        hooked.append(pair[True])
        paired.append(pair[True] - pair[False])
        eos.append(float(post))
    output = {
        "iterations": args.iterations,
        "baseline_audio_forward_ms_mean": statistics.fmean(baseline),
        "hooked_audio_forward_ms_mean": statistics.fmean(hooked),
        "hook_overhead_ms_mean": statistics.fmean(paired),
        "hook_overhead_ms_p50": percentile(paired, 0.5),
        "post_eos_head_ms": {
            "p50": percentile(eos, 0.5),
            "p90": percentile(eos, 0.9),
            "p95": percentile(eos, 0.95),
            "mean": statistics.fmean(eos),
        },
        "tts_independent": True,
        "boundary": "thinker_lm_head_input_same_forward",
    }
    print(json.dumps(output))


if __name__ == "__main__":
    main()

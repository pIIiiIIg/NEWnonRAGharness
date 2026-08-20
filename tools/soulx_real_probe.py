"""Probe a real SoulX-Duplug server with PCM WAV files."""

from __future__ import annotations

import argparse
import audioop
import base64
import json
import struct
import time
import uuid
import wave
from pathlib import Path

SAMPLES_PER_CHUNK = 2560
PCM_BYTES_PER_CHUNK = SAMPLES_PER_CHUNK * 2


def pcm16_mono_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as source:
        width = source.getsampwidth()
        channels = source.getnchannels()
        rate = source.getframerate()
        pcm = source.readframes(source.getnframes())
    if width != 2:
        pcm = audioop.lin2lin(pcm, width, 2)
    if channels != 1:
        pcm = audioop.tomono(pcm, 2, 0.5, 0.5)
    if rate != 16000:
        pcm, _ = audioop.ratecv(pcm, 2, 1, rate, 16000, None)
    return pcm


def float32_payload(pcm: bytes) -> str:
    count = len(pcm) // 2
    samples = struct.unpack(f"<{count}h", pcm)
    floats = struct.pack(f"<{count}f", *(sample / 32768.0 for sample in samples))
    return base64.b64encode(floats).decode("ascii")


def probe(url: str, path: Path, silence_seconds: float) -> dict:
    import websocket

    pcm = pcm16_mono_16k(path)
    padding = b"\0" * int(silence_seconds * 16000) * 2
    stream = pcm + padding
    session_id = uuid.uuid4().hex
    events: list[dict] = []
    started = time.perf_counter()
    ws = websocket.create_connection(url, timeout=120)
    try:
        for offset in range(0, len(stream), PCM_BYTES_PER_CHUNK):
            chunk = stream[offset : offset + PCM_BYTES_PER_CHUNK]
            if len(chunk) < PCM_BYTES_PER_CHUNK:
                chunk += b"\0" * (PCM_BYTES_PER_CHUNK - len(chunk))
            ws.send(
                json.dumps(
                    {
                        "type": "audio",
                        "session_id": session_id,
                        "audio": float32_payload(chunk),
                    }
                )
            )
            request_started = time.perf_counter()
            response = json.loads(ws.recv())
            state = response["state"]
            event = {
                "index": len(events),
                "state": state.get("state"),
                "text": state.get("text", ""),
                "asr_segment": state.get("asr_segment", ""),
                "asr_buffer": state.get("asr_buffer", ""),
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                "request_latency_ms": round(
                    (time.perf_counter() - request_started) * 1000, 1
                ),
            }
            events.append(event)
            if event["state"] == "speak":
                break
    finally:
        ws.close()
    speak = next((event for event in events if event["state"] == "speak"), None)
    return {
        "audio": str(path),
        "session_id": session_id,
        "event_count": len(events),
        "states": [event["state"] for event in events],
        "events": events,
        "final_text": speak["text"] if speak else "",
        "eos_to_speak_ms": (
            speak["request_latency_ms"] if speak else None
        ),
        "real_endpoint": url,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:18850/turn")
    parser.add_argument("--silence-seconds", type=float, default=4.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {
        "generated_at": time.time(),
        "protocol": "SoulX-Duplug real WebSocket",
        "probes": [probe(args.url, path, args.silence_seconds) for path in args.audio],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

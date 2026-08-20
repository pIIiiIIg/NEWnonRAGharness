"""Exercise the browser binary-audio protocol through the complete real stack."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from soulx_real_probe import PCM_BYTES_PER_CHUNK, pcm16_mono_16k


async def run(url: str, audio: Path, strategy: str) -> dict:
    from websockets.asyncio.client import connect

    pcm = pcm16_mono_16k(audio) + b"\0" * 4 * 16000 * 2
    events: list[dict] = []
    started = time.perf_counter()
    async with connect(url, max_size=16 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "session.start", "strategy": strategy}))
        events.append(json.loads(await ws.recv()))
        for offset in range(0, len(pcm), PCM_BYTES_PER_CHUNK):
            chunk = pcm[offset : offset + PCM_BYTES_PER_CHUNK]
            chunk += b"\0" * (PCM_BYTES_PER_CHUNK - len(chunk))
            await ws.send(chunk)
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), 180))
                events.append(event)
                if event["type"] == "agenda.confirmation_required":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "agenda.confirmation",
                                "task_id": event["payload"]["task_id"],
                                "approved": True,
                            }
                        )
                    )
                if event["type"] == "soulx.state":
                    break
                if event["type"] in {"tts.done", "error"}:
                    break
            if events[-1]["type"] in {"tts.done", "error"}:
                break
            if (
                events[-1]["type"] == "soulx.state"
                and events[-1]["payload"].get("state") == "speak"
            ):
                while True:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 180))
                    events.append(event)
                    if event["type"] == "agenda.confirmation_required":
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "agenda.confirmation",
                                    "task_id": event["payload"]["task_id"],
                                    "approved": True,
                                }
                            )
                        )
                    if event["type"] in {"tts.done", "error"}:
                        break
                break
    kinds = [event["type"] for event in events]
    return {
        "audio": str(audio),
        "strategy": strategy,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "event_counts": {kind: kinds.count(kind) for kind in sorted(set(kinds))},
        "soulx_states": [
            event["payload"]["state"]
            for event in events
            if event["type"] == "soulx.state"
        ],
        "final_transcript": next(
            (
                event["payload"]["text"]
                for event in events
                if event["type"] == "transcript.final"
            ),
            "",
        ),
        "receipts": [
            event["payload"] for event in events if event["type"] == "tool.receipt"
        ],
        "errors": [event["payload"] for event in events if event["type"] == "error"],
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8860")
    parser.add_argument("--strategy", choices=("serial", "parallel"), default="serial")
    args = parser.parse_args()
    print(
        json.dumps(
            await run(args.url, args.audio, args.strategy),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())

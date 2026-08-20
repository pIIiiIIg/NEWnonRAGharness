"""Probe the internal audio/intent protocol of a shared Omni engine."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import wave
from pathlib import Path


async def probe(url: str, audio: Path) -> None:
    from websockets.asyncio.client import connect

    with wave.open(str(audio), "rb") as source:
        pcm = source.readframes(source.getnframes())
    async with connect(url, max_size=16 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "session.start", "instructions": "车载助手"}))
        ready = json.loads(await ws.recv())
        await ws.send(
            json.dumps({"type": "audio", "pcm": base64.b64encode(pcm).decode()})
        )
        await ws.send(
            json.dumps(
                {
                    "type": "intent.commit",
                    "generation": 1,
                    "request_id": "probe-1",
                }
            )
        )
        result = json.loads(await ws.recv())
        print(json.dumps({"ready": ready, "result": result}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--audio", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(probe(args.url, args.audio))


if __name__ == "__main__":
    main()

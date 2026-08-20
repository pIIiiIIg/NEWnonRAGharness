"""Real protocol smoke for an isolated Qwen engine and optional TTS stream."""

from __future__ import annotations

import argparse
import asyncio
import json
from urllib.parse import quote


async def qwen_smoke(url: str) -> dict[str, object]:
    from websockets.asyncio.client import connect

    async with connect(url, max_size=16 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"type": "session.start", "instructions": "简洁回答。"}))
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(f"Qwen engine did not become ready: {ready}")
        await ws.send(
            json.dumps(
                {
                    "type": "prompt.complete",
                    "request_id": "smoke-classifier",
                    "prompt": '只输出JSON：{"ok":true}',
                    "max_new_tokens": 24,
                },
                ensure_ascii=False,
            )
        )
        classified = json.loads(await ws.recv())
        if classified.get("type") != "prompt.result":
            raise RuntimeError(f"prompt completion failed: {classified}")
        await ws.send(
            json.dumps(
                {
                    "type": "commit",
                    "context": "用户说你好。工具回执：无需调用工具。请回复一句问候。",
                },
                ensure_ascii=False,
            )
        )
        deltas: list[str] = []
        while True:
            event = json.loads(await ws.recv())
            if event.get("type") == "delta":
                deltas.append(str(event.get("text") or ""))
            elif event.get("type") == "done":
                break
        return {
            "prompt_result": classified.get("text"),
            "token_delta_count": len(deltas),
            "response": "".join(deltas),
        }


async def tts_smoke(url: str) -> dict[str, object]:
    import httpx

    chunks: list[int] = []
    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream(
            "GET", f"{url}?text={quote('你好，这是流式语音测试。')}"
        ) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                if chunk:
                    chunks.append(len(chunk))
    return {
        "audio_delta_count": len(chunks),
        "audio_bytes": sum(chunks),
        "chunk_sizes": chunks[:10],
    }


async def realtime_smoke(
    url: str, query: str, strategy: str, confirmation: str
) -> dict[str, object]:
    from websockets.asyncio.client import connect

    events: list[dict[str, object]] = []
    async with connect(url, max_size=16 * 1024 * 1024) as ws:
        await ws.send(
            json.dumps({"type": "session.start", "strategy": strategy})
        )
        await ws.send(json.dumps({"type": "turn.commit", "text": query}))
        while True:
            event = json.loads(await asyncio.wait_for(ws.recv(), timeout=180))
            events.append(event)
            if event.get("type") == "agenda.confirmation_required":
                await ws.send(
                    json.dumps(
                        {
                            "type": "agenda.confirmation",
                            "task_id": event.get("payload", {}).get("task_id"),
                            "approved": confirmation == "approve",
                        }
                    )
                )
            if event.get("type") in {"tts.done", "error"}:
                break
    kinds = [str(event.get("type")) for event in events]
    receipt_index = kinds.index("tool.receipt") if "tool.receipt" in kinds else -1
    delta_index = kinds.index("llm.delta") if "llm.delta" in kinds else -1
    return {
        "strategy": strategy,
        "event_types": kinds,
        "classification": next(
            (event.get("payload") for event in events if event.get("type") == "classification.path"),
            None,
        ),
        "parallel_batches": [
            event.get("payload") for event in events if event.get("type") == "parallel.batch"
        ],
        "receipts": [
            event.get("payload") for event in events if event.get("type") == "tool.receipt"
        ],
        "confirmations": [
            event.get("payload")
            for event in events
            if event.get("type") == "agenda.confirmation_required"
        ],
        "llm_delta_count": kinds.count("llm.delta"),
        "tts_audio_delta_count": kinds.count("tts.audio.delta"),
        "receipt_before_response": receipt_index >= 0 and delta_index > receipt_index,
        "errors": [
            event.get("payload") for event in events if event.get("type") == "error"
        ],
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-url")
    parser.add_argument("--tts-url")
    parser.add_argument("--realtime-url")
    parser.add_argument("--query", default="打开空调")
    parser.add_argument("--strategy", choices=("serial", "parallel"), default="parallel")
    parser.add_argument(
        "--confirmation", choices=("approve", "reject"), default="approve"
    )
    args = parser.parse_args()
    report: dict[str, object] = {}
    if args.qwen_url:
        report["qwen"] = await qwen_smoke(args.qwen_url)
    if args.tts_url:
        report["tts"] = await tts_smoke(args.tts_url)
    if args.realtime_url:
        report["realtime"] = await realtime_smoke(
            args.realtime_url, args.query, args.strategy, args.confirmation
        )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())

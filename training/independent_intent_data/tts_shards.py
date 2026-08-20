"""Resumable, offline TTS shard materializer for independent data."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import wave
from pathlib import Path
from typing import Any

from .generator import assert_safe_path, canonical_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_wav(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as audio:
            return audio.getnframes() > 0 and audio.getframerate() >= 8000
    except (wave.Error, OSError):
        return False


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def materialize(
    text_path: Path,
    manifest_path: Path,
    output: Path,
    command: list[str],
    shard_index: int,
    shard_count: int,
) -> dict[str, int]:
    for path in (text_path, manifest_path, output):
        assert_safe_path(path)
    output.mkdir(parents=True, exist_ok=True)
    text = {row["id"]: row["query"] for row in load_jsonl(text_path)}
    rows = load_jsonl(manifest_path)
    selected = [
        row for row in rows
        if int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) % shard_count == shard_index
    ]
    completed = skipped = 0
    shard_manifest = output / f"materialized-{shard_index:03d}-of-{shard_count:03d}.jsonl"
    with shard_manifest.open("a", encoding="utf-8", newline="\n") as handle:
        for row in selected:
            wav_path = output / f"{row['id']}.wav"
            if valid_wav(wav_path):
                skipped += 1
                continue
            request = {
                "text": text[row["text_id"]],
                "output": str(wav_path),
                "speaker_id": row["speaker_id"],
                "speed": row["speed"],
                "augmentation": row["augmentation"],
            }
            subprocess.run(
                command,
                input=canonical_json(request),
                text=True,
                check=True,
                encoding="utf-8",
            )
            if not valid_wav(wav_path):
                raise RuntimeError(f"TTS command did not create valid wav: {wav_path}")
            materialized = {
                **row, "status": "materialized", "audio_path": wav_path.name,
                "audio_sha256": sha256(wav_path),
            }
            handle.write(canonical_json(materialized) + "\n")
            completed += 1
    return {"selected": len(selected), "completed": completed, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not (0 <= args.shard_index < args.shard_count):
        raise SystemExit("invalid shard coordinates")
    if not args.command:
        raise SystemExit("offline TTS command is required")
    print(canonical_json(materialize(
        args.text, args.manifest, args.output, args.command,
        args.shard_index, args.shard_count,
    )))


if __name__ == "__main__":
    main()

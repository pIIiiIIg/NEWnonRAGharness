"""Structured Qwen3-Omni teacher adapter.

The teacher receives one canonical tool schema and one generated seed only.
It never receives a corpus, retrieval interface, prior query, or eval artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from .generator import assert_safe_path, canonical_json, stable_hash, validate_args

PROMPT_VERSION = "qwen3-omni-paraphrase-v1"
SYSTEM_PROMPT = """你是车载意图训练数据改写器。只依据输入的单个tool schema和seed改写。
返回严格JSON：{"paraphrases":[{"text":"...","args":{...}}]}。
生成自然、简洁、可直接说出口的中文，避免复述schema或“参数/执行/功能”等模板腔。
不得增加、删除或修改参数语义；不得引用任何评测集或历史语句；不得自评分。"""
SPACE = re.compile(r"\s+")
FORBIDDEN_TEMPLATE_MARKERS = ("参数=", "参数为", "请执行“", "合法边界值", "同组其他功能")


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def build_request(schema: dict[str, Any], seed_row: dict[str, Any], seed: int) -> dict[str, Any]:
    return {
        "model": "Qwen3-Omni-30B-A3B",
        "prompt_version": PROMPT_VERSION,
        "system": SYSTEM_PROMPT,
        "seed": seed,
        "tool": {
            "tool_id": schema["tool_id"],
            "schema": {
                "type": schema.get("type"),
                "properties": schema.get("properties", {}),
                "additionalProperties": schema.get("additionalProperties", False),
                "tool_detail": schema.get("x-tool-detail"),
            },
        },
        "template_parent": {
            "parent_id": seed_row["semantic_parent_id"],
            "text": seed_row["query"],
            "args": seed_row["label"]["args"],
            "style": seed_row.get("style"),
        },
    }


def normalize_text(value: str) -> str:
    return SPACE.sub(" ", value).strip().casefold()


def validate_paraphrase(
    schema: dict[str, Any],
    text: str,
    args: dict[str, Any],
    expected_args: dict[str, Any],
    seen: set[str],
) -> str | None:
    if args != expected_args:
        return "args_changed"
    try:
        validate_args(schema, args)
    except ValueError:
        return "schema_round_trip_failed"
    normalized = normalize_text(text)
    if not (4 <= len(normalized) <= 96):
        return "length"
    if any(marker in text for marker in FORBIDDEN_TEMPLATE_MARKERS):
        return "template_artifact"
    if sum("\u4e00" <= char <= "\u9fff" for char in text) < 3:
        return "language_quality"
    digest = stable_hash(normalized)
    if digest in seen:
        return "duplicate"
    seen.add(digest)
    return None


def accept_response(
    schema: dict[str, Any],
    parent: dict[str, Any],
    response: dict[str, Any],
    teacher_metadata: dict[str, Any],
    seen: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    accepted = []
    rejected: dict[str, int] = {}
    expected_args = parent["label"]["args"]
    for index, candidate in enumerate(response.get("paraphrases", [])):
        text, args = candidate.get("text"), candidate.get("args")
        reason = (
            "malformed"
            if not isinstance(text, str) or not isinstance(args, dict)
            else validate_paraphrase(schema, text, args, expected_args, seen)
        )
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        accepted.append({
            **parent,
            "id": "txt_" + stable_hash(
                f"{parent['semantic_parent_id']}|teacher|{teacher_metadata['seed']}|{index}|{text}"
            )[:20],
            "query": text,
            "split": parent["split"],
            "source": "qwen3_omni_schema_parent_paraphrase",
            "provenance": {
                **parent.get("provenance", {}),
                "teacher": teacher_metadata,
                "template_parent_id": parent["id"],
            },
        })
    return accepted, rejected


def invoke(command: list[str], request: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        input=canonical_json(request),
        text=True,
        capture_output=True,
        check=True,
        timeout=timeout,
        encoding="utf-8",
    )
    result = json.loads(completed.stdout)
    if not isinstance(result.get("paraphrases"), list):
        raise ValueError("teacher output must contain a paraphrases list")
    expected_args = request["template_parent"]["args"]
    for row in result["paraphrases"]:
        if not isinstance(row.get("text"), str) or row.get("args") != expected_args:
            raise ValueError("teacher changed label or returned malformed text")
    result["teacher_metadata"] = {
        "model": request["model"],
        "model_version": result.pop("model_version", "runtime-unreported"),
        "model_commit": result.pop("model_commit", "runtime-unreported"),
        "prompt_hash": prompt_hash(),
        "seed": request["seed"],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    assert_safe_path(args.request)
    if not args.command:
        raise SystemExit("teacher runtime command is required")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    print(canonical_json(invoke(args.command, request)))


if __name__ == "__main__":
    main()

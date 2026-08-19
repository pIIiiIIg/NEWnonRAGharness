"""Run the configured prompt classifier or Intent Head over CMTF text rows."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Iterable

from intent.interfaces import IntentLevel
from intent.taxonomy import StaticTaxonomy
from server.defaults import build_classifier, data_directory


def rows(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
        return
    document = json.loads(path.read_text(encoding="utf-8"))
    yield from document if isinstance(document, list) else document.get("rows", [])


def expected_path(row: dict[str, Any], taxonomy: StaticTaxonomy) -> dict[str, str]:
    tool_id = str(
        row.get("expected_tool")
        or row.get("tool_id")
        or row.get("tool")
        or row.get("name")
        or ""
    )
    if not tool_id:
        return {"l0": str(row.get("l0") or "conversation")}
    tool = taxonomy.tool(tool_id)
    toolset = taxonomy.toolset(tool["toolset_id"])
    return {
        "l0": "tool",
        "superclass": toolset["superclass_id"],
        "toolset": toolset["id"],
        "tool": tool_id,
    }


async def run(source: Path, output: Path, limit: int | None) -> int:
    classifier = build_classifier()
    taxonomy = StaticTaxonomy.from_path(data_directory() / "tool_taxonomy.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for row in rows(source):
            if limit is not None and count >= limit:
                break
            query = row.get("query") or row.get("text") or row.get("utterance")
            if not query:
                continue
            started = time.perf_counter()
            result = await classifier.classify(str(query))
            elapsed = (time.perf_counter() - started) * 1000
            predicted = {
                decision.level.value: decision.candidate_id
                for decision in result.decisions
            }
            tool_latency = sum(
                decision.latency_ms
                for decision in result.decisions
                if decision.level is not IntentLevel.L0
            )
            record = {
                "query": query,
                "expected": expected_path(row, taxonomy),
                "predicted": predicted,
                "needs_clarification": result.needs_clarification,
                "eos_to_tool_ms": elapsed,
                "eos_to_superclass_ms": (
                    elapsed - tool_latency
                    if "superclass" in predicted
                    else None
                ),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    count = asyncio.run(run(args.dataset, args.output, args.limit))
    print(f"evaluated_rows={count}")


if __name__ == "__main__":
    main()

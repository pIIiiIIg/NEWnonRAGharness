"""Derive hierarchical labels from CMTF query-to-tool annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def iter_annotations(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
        return
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = document if isinstance(document, list) else document.get("rows", [])
    yield from rows


def derive_rows(annotation_path: Path, taxonomy_path: Path) -> list[dict[str, str]]:
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    tools = {row["id"]: row for row in taxonomy["tools"]}
    toolsets = {row["id"]: row for row in taxonomy["toolsets"]}
    output: list[dict[str, str]] = []
    for row in iter_annotations(annotation_path):
        query = row.get("query") or row.get("text") or row.get("utterance")
        tool_id = row.get("tool_id") or row.get("tool") or row.get("name")
        if not query or tool_id not in tools:
            continue
        tool = tools[tool_id]
        toolset = toolsets[tool["toolset_id"]]
        output.append(
            {
                "query": str(query),
                "l0": "tool",
                "superclass": toolset["superclass_id"],
                "toolset": toolset["id"],
                "tool": tool_id,
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = derive_rows(args.annotations, args.taxonomy)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"derived_rows={len(rows)}")


if __name__ == "__main__":
    main()

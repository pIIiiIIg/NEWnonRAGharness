"""Build a static taxonomy and per-tool schema files.

Canonical mode consumes the server's car_control_tools.json. Fallback mode
parses the compact local DSL without claiming that inferred argument hints are
canonical schemas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

SUPERCLASSES = (
    ("climate", "温控与空气"),
    ("seat", "座椅与乘员"),
    ("body", "车身与门窗"),
    ("lighting", "灯光与显示"),
    ("media", "媒体与声音"),
    ("navigation", "导航与出行"),
    ("driving", "驾驶与底盘"),
    ("energy", "能源与充电"),
    ("safety", "安全与辅助"),
    ("system", "车辆系统与其他"),
)

KEYWORDS = {
    "climate": "空调 温度 风量 香氛 冰箱 冷暖",
    "seat": "座椅 头枕 安全带 儿童",
    "body": "车门 车窗 天窗 后视镜 尾门 前备箱 手套箱",
    "lighting": "灯 HUD 显示 氛围 星带",
    "media": "音乐 音量 音效 媒体 收音",
    "navigation": "导航 地图 路线 目的地",
    "driving": "驾驶 底盘 悬架 转向 制动 泊车",
    "energy": "充电 能量 电池 油口",
    "safety": "安全 辅助 预警 锁 哨兵",
}

DSL_TOOL = re.compile(r"^§(?P<body>[^§]+)§\s*(?P<description>.*)$")


def _slug(label: str) -> str:
    digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:10]
    return f"toolset_{digest}"


def _superclass(label: str) -> str:
    scores = {
        key: sum(token in label for token in words.split())
        for key, words in KEYWORDS.items()
    }
    winner = max(scores, key=scores.get)
    return winner if scores[winner] else "system"


def parse_dsl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tools: list[dict[str, Any]] = []
    schemas: list[dict[str, Any]] = []
    heading = "未分组"
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("## "):
            heading = line[3:].strip()
            continue
        match = DSL_TOOL.match(line)
        if not match:
            continue
        tokens = match.group("body").split()
        tool_id = tokens[0]
        hints = tokens[1:]
        tools.append(
            {
                "id": tool_id,
                "label": match.group("description") or tool_id,
                "description": match.group("description"),
                "toolset_id": _slug(heading),
                "_toolset_label": heading,
            }
        )
        schemas.append(
            {
                "tool_id": tool_id,
                "schema_status": "inferred_compact_dsl_not_canonical",
                "argument_hints": hints,
                "additionalProperties": False,
                "properties": {},
            }
        )
    return tools, schemas


def parse_canonical(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    if isinstance(document, list) and all(
        isinstance(item, dict) and "Toolset" in item for item in document
    ):
        for category in document:
            category_name = str(category.get("ToolsetName") or "未分组")
            members = category.get("Toolset")
            if not isinstance(members, list):
                raise ValueError(f"canonical Toolset must be a list: {category_name}")
            for member in members:
                if not isinstance(member, dict):
                    raise ValueError(f"invalid tool row in {category_name}")
                rows.append({**member, "_toolset_name": category_name})
    else:
        flat = document if isinstance(document, list) else document.get("tools")
        if not isinstance(flat, list):
            raise ValueError(
                "canonical JSON must be category Toolsets or contain a tools list"
            )
        rows = flat
    tools: list[dict[str, Any]] = []
    schemas: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    for row in rows:
        executor_id = str(row.get("name") or row.get("id") or "")
        if not executor_id:
            raise ValueError("canonical tool missing name/id")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", executor_id):
            raise ValueError(f"unsafe canonical tool ID: {executor_id!r}")
        label = str(
            row.get("_toolset_name")
            or row.get("ToolsetName")
            or row.get("toolset_name")
            or row.get("category")
            or "未分组"
        )
        occurrence = seen_ids.get(executor_id, 0)
        seen_ids[executor_id] = occurrence + 1
        tool_id = (
            executor_id
            if occurrence == 0
            else f"{executor_id}__{_slug(label).removeprefix('toolset_')}"
        )
        schema = row.get("parameters") or row.get("schema")
        if not isinstance(schema, dict):
            enums = row.get("param_enum", {})
            if not isinstance(enums, dict):
                raise ValueError(f"canonical tool {tool_id} has invalid param_enum")
            properties = {}
            for name, values in enums.items():
                spec: dict[str, Any] = {"type": "string"}
                if isinstance(values, list) and values:
                    spec["enum"] = values
                properties[str(name)] = spec
            schema = {
                "type": "object",
                "properties": properties,
                "additionalProperties": False,
                "x-tool-detail": str(row.get("toolDetail") or ""),
            }
        tools.append(
            {
                "id": tool_id,
                "label": str(row.get("description") or tool_id),
                "description": str(row.get("description") or ""),
                "toolset_id": _slug(label),
                "executor_id": executor_id,
                "_toolset_label": label,
            }
        )
        schemas.append(
            {
                "tool_id": tool_id,
                "x-executor-tool-id": executor_id,
                "schema_status": "canonical",
                **schema,
            }
        )
    return tools, schemas


def build(source: Path, output: Path, *, source_kind: str) -> dict[str, Any]:
    if source_kind == "canonical":
        tools, schemas = parse_canonical(source)
        expected = 546
        if len(tools) != expected:
            raise ValueError(f"canonical source must contain 546 tools, got {len(tools)}")
        complete = True
    else:
        tools, schemas = parse_dsl(source)
        expected = 546
        complete = False
    if len({row["id"] for row in tools}) != len(tools):
        raise ValueError("duplicate tool IDs")
    heading_by_id: dict[str, str] = {}
    for row in tools:
        heading_by_id.setdefault(row["toolset_id"], row.pop("_toolset_label"))
    toolsets = [
        {
            "id": toolset_id,
            "label": label,
            "superclass_id": _superclass(label),
        }
        for toolset_id, label in heading_by_id.items()
    ]
    taxonomy = {
        "format_version": 1,
        "integrity": {
            "source_kind": source_kind,
            "source_file": source.name,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "declared_tool_count": len(tools),
            "declared_toolset_count": len(toolsets),
            "expected_canonical_tool_count": expected,
            "canonical_complete": complete,
            "schemas_canonical": complete,
        },
        "superclasses": [{"id": key, "label": label} for key, label in SUPERCLASSES],
        "toolsets": toolsets,
        "tools": tools,
    }
    output.mkdir(parents=True, exist_ok=True)
    schema_dir = output / "schemas"
    schema_dir.mkdir(exist_ok=True)
    (output / "tool_taxonomy.json").write_text(
        json.dumps(taxonomy, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    index: dict[str, str] = {}
    for schema in schemas:
        filename = f"{schema['tool_id']}.json"
        (schema_dir / filename).write_text(
            json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        index[schema["tool_id"]] = filename
    (output / "schema_index.json").write_text(
        json.dumps(
            {"integrity": taxonomy["integrity"], "schemas": index},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return taxonomy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument(
        "--source-kind", choices=("canonical", "fallback-dsl"), required=True
    )
    args = parser.parse_args()
    result = build(args.source, args.output, source_kind=args.source_kind)
    print(json.dumps(result["integrity"], ensure_ascii=False))


if __name__ == "__main__":
    main()

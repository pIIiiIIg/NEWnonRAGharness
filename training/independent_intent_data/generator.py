"""Generate evaluation-blind intent training data from the canonical catalog.

This module deliberately accepts only the released 546-tool taxonomy and schema
directory. It has no CMTF reader and rejects paths or provenance containing
evaluation identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

VERSION = "independent-intent-v0.1"
TAXONOMY_VERSION = "independent-taxonomy-v0.2"
CATALOG_SHA256 = "bf7e9d9d1218c266392ca85ad07ff9708eab78af8bdaaad47d28b07c33c08214"
DENIED_MARKERS = ("cmtf", "6478", "8007", "eval/results", "eval\\results")
SPLIT_THRESHOLDS = (82, 91)  # train/calibration/dev

# This is an explicit, reviewable assignment. There is intentionally no
# keyword/default fallback. Unknown or duplicated labels make generation fail.
CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "sem_001_cabin_climate": {"label": "座舱温控", "domain": "cabin_hvac", "risk": "low", "toolsets": ["空调"]},
    "sem_002_cabin_air_quality": {"label": "空气与香氛", "domain": "cabin_air", "risk": "low", "toolsets": ["香氛"]},
    "sem_003_cold_storage": {"label": "冷暖储物", "domain": "cabin_storage_power", "risk": "medium", "toolsets": ["冷暖箱"]},
    "sem_004_seat_occupant": {"label": "座椅与乘员舒适", "domain": "seat_actuators", "risk": "medium", "toolsets": ["座椅", "头枕"]},
    "sem_005_child_occupant_safety": {"label": "儿童与乘员安全", "domain": "occupant_safety", "risk": "high", "toolsets": ["儿童锁"]},
    "sem_006_doors_access": {"label": "车门与进入", "domain": "body_access", "risk": "high", "toolsets": ["车门", "迎宾踏板"]},
    "sem_007_windows_roof": {"label": "车窗天窗遮阳", "domain": "body_glass", "risk": "medium", "toolsets": ["车窗", "天窗", "遮阳帘", "光感天幕"]},
    "sem_008_storage_access": {"label": "储物空间开合", "domain": "body_storage", "risk": "medium", "toolsets": ["手套箱", "前备箱", "后备箱（尾门）", "钥匙感应开启后备箱"]},
    "sem_009_mirrors_rear_view": {"label": "后视镜与后视", "domain": "visibility_rear", "risk": "medium", "toolsets": ["后视镜", "内后视镜", "流媒体后视镜", "电子后视镜", "后视辅助"]},
    "sem_010_wipers_visibility": {"label": "雨刮与视野", "domain": "visibility_front", "risk": "high", "toolsets": ["雨刮"]},
    "sem_011_exterior_lighting": {"label": "车外照明", "domain": "exterior_lighting", "risk": "high", "toolsets": ["车外灯", "大灯投影", "示宽辅助投影"]},
    "sem_012_interior_lighting": {"label": "车内照明", "domain": "interior_lighting", "risk": "low", "toolsets": ["按键背光灯", "车内脚部照明灯", "阅读灯", "车内灯"]},
    "sem_013_decorative_lighting": {"label": "装饰与场景灯效", "domain": "decorative_lighting", "risk": "low", "toolsets": ["氛围灯", "星带灯", "驻车灯效", "场景灯效", "星环散射体", "星空顶", "曲率光束"]},
    "sem_014_signal_light_language": {"label": "灯语信号", "domain": "external_signaling", "risk": "medium", "toolsets": ["充电灯效", "礼让行人灯语", "眩光提示灯语", "感谢灯语"]},
    "sem_015_driver_displays": {"label": "驾驶员显示", "domain": "driver_display", "risk": "medium", "toolsets": ["HUD", "仪表屏"]},
    "sem_016_passenger_displays": {"label": "乘员与投影屏幕", "domain": "passenger_display", "risk": "low", "toolsets": ["幕布/光机", "光场屏", "中控屏", "副驾屏", "吸顶屏", "通用屏幕设置", "扶手屏", "远端屏"]},
    "sem_017_display_content": {"label": "屏幕内容与个性化", "domain": "display_content", "risk": "low", "toolsets": ["相册", "屏幕清洁模式", "屏保", "壁纸", "页面", "地平线沉浸度"]},
    "sem_018_media_audio": {"label": "媒体音效与提示", "domain": "cabin_audio", "risk": "low", "toolsets": ["音效", "提示音"]},
    "sem_019_connectivity_assistant": {"label": "连接与语音助手", "domain": "infotainment_connectivity", "risk": "medium", "toolsets": ["无线连接", "语音助手"]},
    "sem_020_energy_charging": {"label": "充电与补能", "domain": "high_voltage_charging", "risk": "high", "toolsets": ["充电", "预约充电时间", "充电口", "加油口", "燃油补电"]},
    "sem_021_energy_power_export": {"label": "供电与电器", "domain": "vehicle_power", "risk": "high", "toolsets": ["插座", "反向供电|对外供电"]},
    "sem_022_energy_range": {"label": "能量管理与续航", "domain": "energy_management", "risk": "medium", "toolsets": ["能量回收", "续航里程"]},
    "sem_023_drive_modes": {"label": "车辆与驱动模式", "domain": "powertrain_control", "risk": "high", "toolsets": ["车辆模式(DriveSetting)", "驱动模式", "驾驶模式", "加速模式", "防风模式"]},
    "sem_024_chassis_controls": {"label": "底盘操控", "domain": "chassis_control", "risk": "high", "toolsets": ["方向盘", "转向模式", "悬架", "制动踏板", "制动盘", "油门"]},
    "sem_025_driver_assistance": {"label": "驾驶辅助与寻车", "domain": "driver_assistance", "risk": "high", "toolsets": ["辅助驾驶模式", "自动寻车", "记忆驾驶偏好"]},
    "sem_026_vehicle_body_actuators": {"label": "车身可动机构", "domain": "body_actuator", "risk": "high", "toolsets": ["电动尾翼", "移动中岛", "杯托"]},
    "sem_027_vehicle_power_service": {"label": "整车电源与维修", "domain": "vehicle_system", "risk": "critical", "toolsets": ["车辆下电熄火", "维修模式", "整车", "保养"]},
    "sem_028_camera_identity": {"label": "摄像与身份识别", "domain": "camera_identity", "risk": "critical", "toolsets": ["摄像头", "识人"]},
    "sem_029_general_automation": {"label": "场景编排、系统设置与通用交互", "domain": "system_workflow_and_interaction", "risk": "critical", "toolsets": ["情景模式", "小技能", "通用工具"]},
    "sem_030_user_experience": {"label": "用户体验反馈", "domain": "user_experience", "risk": "low", "toolsets": ["用户感受类"]},
}

STYLES = (
    "direct", "colloquial", "ellipsis", "relative", "status_query",
    "boundary", "negation_cancel", "clarification",
)


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def assert_safe_path(path: Path) -> None:
    normalized = str(path.resolve()).lower().replace("\\", "/")
    if any(marker.replace("\\", "/") in normalized for marker in DENIED_MARKERS):
        raise ValueError(f"evaluation-derived path is forbidden: {path}")


def load_inputs(taxonomy_path: Path, schema_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    assert_safe_path(taxonomy_path)
    assert_safe_path(schema_dir)
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    integrity = taxonomy.get("integrity", {})
    if integrity.get("source_sha256") != CATALOG_SHA256:
        raise ValueError("taxonomy is not the approved canonical catalog")
    if len(taxonomy.get("tools", [])) != 546 or not integrity.get("schemas_canonical"):
        raise ValueError("exactly 546 canonical tools with canonical schemas are required")
    schemas: dict[str, dict[str, Any]] = {}
    for tool in taxonomy["tools"]:
        path = schema_dir / f"{tool['id']}.json"
        schema = json.loads(path.read_text(encoding="utf-8"))
        if schema.get("tool_id") != tool["id"] or schema.get("schema_status") != "canonical":
            raise ValueError(f"invalid canonical schema for {tool['id']}")
        schemas[tool["id"]] = schema
    return taxonomy, schemas


def split_for(parent_id: str, tool_id: str) -> str:
    bucket = int(stable_hash(f"{VERSION}|{tool_id}|{parent_id}")[:8], 16) % 100
    if bucket < SPLIT_THRESHOLDS[0]:
        return "train"
    if bucket < SPLIT_THRESHOLDS[1]:
        return "calibration"
    return "dev"


def taxonomy_artifacts(taxonomy: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    assignments: dict[str, str] = {}
    categories = []
    for category_id, spec in CATEGORY_SPECS.items():
        categories.append({
            "id": category_id,
            "label": spec["label"],
            "hardware_resource_domain": spec["domain"],
            "risk_level": spec["risk"],
            "assignment_basis": "人工显式语义归属；不使用关键词回退",
            "toolset_labels": spec["toolsets"],
        })
        for label in spec["toolsets"]:
            if label in assignments:
                raise ValueError(f"duplicate taxonomy assignment: {label}")
            assignments[label] = category_id
    observed = {row["label"] for row in taxonomy["toolsets"]}
    if set(assignments) != observed:
        raise ValueError(
            f"taxonomy assignment mismatch missing={sorted(observed-set(assignments))} "
            f"unknown={sorted(set(assignments)-observed)}"
        )
    rows = []
    for toolset in taxonomy["toolsets"]:
        category_id = assignments[toolset["label"]]
        spec = CATEGORY_SPECS[category_id]
        rows.append({
            "toolset_id": toolset["id"],
            "toolset_label": toolset["label"],
            "semantic_category_id": category_id,
            "reason": f"{toolset['label']} 的主要控制对象与“{spec['label']}”硬件资源一致",
            "hardware_resource_domain": spec["domain"],
            "risk_level": spec["risk"],
        })
    draft = {
        "format_version": 1,
        "taxonomy_version": TAXONOMY_VERSION,
        "status": "frozen_human_reviewed",
        "stable_id_policy": "IDs are append-only and never renumbered",
        "source_catalog_sha256": CATALOG_SHA256,
        "declared_source_toolsets": 97,
        "represented_nonempty_toolsets": len(rows),
        "empty_toolset": {
            "source_ordinal": 97,
            "tool_count": 0,
            "name_preserved_in_released_catalog": False,
            "classification_policy": "无工具，不纳入语义分类；不虚构名称或标签",
        },
        "review_decisions": {
            "vehicle_scene_boundary": (
                "车辆/驱动/驾驶/加速及专用防风模式保留在动力与车辆控制域；"
                "跨资源的情景模式归入场景编排，不作为动力模式"
            ),
            "camera_risk": (
                "摄像头含DMS/CMS、车内外拍摄、录像和紧急录制，涉及隐私与安全监控，定为critical"
            ),
            "general_tools": (
                "小技能承载系统设置且含恢复出厂设置；通用工具承载确认、否认、拒绝和追问，"
                "与情景编排共同归入系统工作流/交互域，定为critical"
            ),
        },
        "categories": categories,
        "assignments": rows,
    }
    tools_by_set = Counter(row["toolset_id"] for row in taxonomy["tools"])
    review = {
        "review_type": "catalog_schema_only_human_style_review",
        "passed": len(rows) == 96 and len(assignments) == 96 and len(tools_by_set) == 96,
        "checks": {
            "nonempty_toolsets_unique": len({row["toolset_id"] for row in rows}) == len(rows),
            "nonempty_toolsets_covered": len(rows),
            "tools_covered": sum(tools_by_set.values()),
            "tools_overlap": 0,
            "semantic_category_count": len(categories),
        },
        "review_scope": "仅546 canonical catalog/schema；未读取任何eval query/text/audio/features",
        "resolved_items": [
            "第97空Toolset无工具且名称未保留：记录但不纳入分类",
            "情景模式移出车辆动力模式；防风模式因其唯一schema明确为车辆专用模式而保留",
            "摄像头/识人提升为critical隐私与安全风险",
            "小技能、通用工具和情景模式合并为系统工作流与通用交互域",
        ],
        "human_review_required": [],
    }
    return draft, review


def sample_value(
    name: str, spec: dict[str, Any], variant: int, schema: dict[str, Any]
) -> Any:
    enum = spec.get("enum")
    if isinstance(enum, list) and enum:
        tool_id = schema["tool_id"].lower()
        if name == "switch":
            preferred = (
                ("lock", "unlock")
                if "child_lock" in tool_id or "childlock" in tool_id
                else ("open", "close")
            )
            usable = [value for value in preferred if value in enum]
            if usable:
                return usable[variant % len(usable)]
        if name == "unit":
            if any(token in tool_id for token in ("temp", "conditioner", "fridge")):
                preferred_unit = "celsius"
            elif any(token in tool_id for token in ("current", "ampere")):
                preferred_unit = "ampere"
            elif "voltage" in tool_id:
                preferred_unit = "volt"
            elif any(token in tool_id for token in ("angle", "mirror")):
                preferred_unit = "angle"
            else:
                preferred_unit = "percent"
            if preferred_unit in enum:
                return preferred_unit
        return enum[variant % len(enum)]
    kind = spec.get("type", "string")
    if kind == "integer":
        lo, hi = int(spec.get("minimum", 0)), int(spec.get("maximum", 100))
        return (lo, hi, (lo + hi) // 2)[variant % 3]
    if kind == "number":
        lo, hi = float(spec.get("minimum", 0)), float(spec.get("maximum", 100))
        return (lo, hi, round((lo + hi) / 2, 2))[variant % 3]
    if kind == "boolean":
        return bool(variant % 2)
    defaults = {
        "value": ("最小", "最大", "50", "20"),
        "color": ("暖白", "深蓝", "橙色", "青色"),
        "time": ("08:30", "18:45", "22:00", "06:15"),
    }
    values = defaults.get(name, ("标准", "自动", "默认", "适中"))
    return values[variant % len(values)]


def make_args(schema: dict[str, Any], variant: int) -> dict[str, Any]:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError(f"invalid properties for {schema['tool_id']}")
    names = sorted(properties)
    if not names:
        return {}
    # Include all known properties so every generated call is reversible and
    # executable under schemas that omitted JSON Schema's `required` list.
    return {
        name: sample_value(name, properties[name], variant + index, schema)
        for index, name in enumerate(names)
    }


def validate_args(schema: dict[str, Any], args: dict[str, Any]) -> None:
    properties = schema.get("properties", {})
    if not set(args).issubset(properties):
        raise ValueError(f"unknown arguments for {schema['tool_id']}")
    for name, value in args.items():
        spec = properties[name]
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"enum violation {schema['tool_id']}.{name}")
        expected = spec.get("type")
        accepted = {
            "string": str, "integer": int, "number": (int, float), "boolean": bool,
        }.get(expected)
        if accepted and not isinstance(value, accepted):
            raise ValueError(f"type violation {schema['tool_id']}.{name}")
    if json.loads(canonical_json(args)) != args:
        raise ValueError("argument round trip failed")


def query_for(style: str, tool: dict[str, Any], toolset_label: str, args: dict[str, Any], variant: int) -> str:
    arg_text = "，".join(f"{key}={value}" for key, value in args.items())
    subject = toolset_label
    action = re.sub(r"\s+", " ", tool["description"]).strip()
    templates = {
        "direct": f"关于{subject}，请执行“{action}”，参数{arg_text or '默认'}",
        "colloquial": f"帮我把{subject}按这个来：{action}；{arg_text or '用默认设置'}",
        "ellipsis": f"{subject}的{action}，{arg_text or '默认'}，现在",
        "relative": f"把{subject}再调整一下，具体是{action}，目标为{arg_text or '下一档'}",
        "status_query": f"先确认{subject}当前状态，再执行{action}，参数{arg_text or '默认'}",
        "boundary": f"对{subject}执行{action}，使用本次合法边界值{arg_text or '默认'}",
        "negation_cancel": f"不要保持{subject}原设置，改为执行{action}，参数{arg_text or '默认状态'}",
        "clarification": f"我说的是{subject}的“{action}”，参数为{arg_text or '默认'}，不是同组其他功能",
    }
    contexts = ("", "，出发前处理", "，到家后处理", "，按当前乘员需求", "，这次临时调整")
    return templates[style] + contexts[variant % len(contexts)] + "。"


def generate_tool_rows(
    taxonomy: dict[str, Any], schemas: dict[str, dict[str, Any]], parents_per_tool: int
) -> list[dict[str, Any]]:
    if parents_per_tool < 40:
        raise ValueError("pilot requires at least 40 semantic parents per tool")
    toolsets = {row["id"]: row for row in taxonomy["toolsets"]}
    category_by_label = {
        label: category_id
        for category_id, spec in CATEGORY_SPECS.items()
        for label in spec["toolsets"]
    }
    peers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tool in taxonomy["tools"]:
        peers[tool["toolset_id"]].append(tool)
    rows = []
    for tool in taxonomy["tools"]:
        schema = schemas[tool["id"]]
        peer_list = peers[tool["toolset_id"]]
        for index in range(parents_per_tool):
            style = STYLES[index % len(STYLES)]
            variant = index // len(STYLES)
            args = make_args(schema, variant)
            validate_args(schema, args)
            parent_id = "par_" + stable_hash(f"{VERSION}|{tool['id']}|{style}|{variant}")[:20]
            negative = next((peer for peer in peer_list if peer["id"] != tool["id"]), None)
            row = {
                "id": "txt_" + stable_hash(parent_id)[:20],
                "semantic_parent_id": parent_id,
                "parent_group_id": parent_id,
                "split": split_for(parent_id, tool["id"]),
                "query": query_for(style, tool, toolsets[tool["toolset_id"]]["label"], args, variant),
                "label": {
                    "l0": "tool",
                    "semantic_category_id": category_by_label[toolsets[tool["toolset_id"]]["label"]],
                    "toolset_id": tool["toolset_id"],
                    "tool_id": tool["id"],
                    "args": args,
                },
                "style": style,
                "source": "canonical_schema_deterministic_rule",
                "hard_negative": (
                    {"tool_id": negative["id"], "reason": "same Toolset but different executor semantics"}
                    if negative else None
                ),
                "minimal_pair_group": f"mp_{tool['toolset_id']}_{index}",
                "provenance": {
                    "dataset_version": VERSION,
                    "catalog_sha256": CATALOG_SHA256,
                    "generator": "generator.py",
                    "seed": int(stable_hash(parent_id)[:8], 16),
                    "teacher": None,
                },
            }
            rows.append(row)
    return rows


def generate_l0(rows: list[dict[str, Any]], count: int = 3000) -> list[dict[str, Any]]:
    conversation = ("今天天气怎么样", "讲个短故事", "你能介绍一下自己吗", "谢谢你的帮助", "帮我解释这个概念")
    subagent = (
        ("research", "请查阅公开资料并比较两种实现方案"),
        ("coding", "请让代码子任务检查这个模块的接口设计"),
        ("analysis", "把这份独立材料交给分析子任务做归纳"),
        ("planning", "请规划一个分阶段实施方案并列出风险"),
        ("review", "请让审查子任务独立检查一致性"),
    )
    result = []
    for index in range(count):
        kind = ("conversation", "tool", "subagent")[index % 3]
        parent_id = f"l0p_{stable_hash(f'{VERSION}|l0|{kind}|{index}')[:20]}"
        if kind == "conversation":
            query, detail = conversation[index % len(conversation)] + f"（独立话题{index}）", "no_tool"
        elif kind == "subagent":
            detail, query = subagent[index % len(subagent)]
            query += f"，任务编号{index}"
        else:
            source = rows[(index * 7919) % len(rows)]
            query, detail = source["query"], source["label"]["tool_id"]
            parent_id = source["semantic_parent_id"]
        assigned_split = (
            source["split"] if kind == "tool" else split_for(parent_id, f"l0:{kind}")
        )
        result.append({
            "id": f"l0_{stable_hash(parent_id)[:20]}",
            "semantic_parent_id": parent_id,
            "parent_group_id": parent_id,
            "split": assigned_split,
            "query": query,
            "label": {"l0": kind, "intent_detail": detail},
            "source": "independent_general_rules" if kind != "tool" else "independent_tool_parent",
        })
    return result


def generate_multi(rows: list[dict[str, Any]], target: int = 4000) -> list[dict[str, Any]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    kinds = ("serial_dependency", "parallel_independent", "resource_conflict", "partial_failure_clarification")
    output = []
    for split, candidates in by_split.items():
        quota = round(target * len(candidates) / len(rows))
        for index in range(quota):
            first = candidates[(index * 17) % len(candidates)]
            second = candidates[(index * 17 + 101) % len(candidates)]
            kind = kinds[index % len(kinds)]
            group_id = "mg_" + stable_hash(f"{VERSION}|{split}|{index}|{kind}")[:20]
            serial = kind in ("serial_dependency", "resource_conflict", "partial_failure_clarification")
            tasks = []
            for task_index, source in enumerate((first, second)):
                tasks.append({
                    "task_id": f"{group_id}_t{task_index + 1}",
                    "tool_id": source["label"]["tool_id"],
                    "args": source["label"]["args"],
                    "evidence": source["query"],
                    "semantic_parent_id": source["semantic_parent_id"],
                })
            output.append({
                "id": "multi_" + stable_hash(group_id)[:20],
                "parent_group_id": group_id,
                "split": split,
                "composition_type": kind,
                "whole_query": f"{first['query']} 然后/同时，{second['query']}",
                "label": {"l0": "tool", "multi_intent": True},
                "tasks": tasks,
                "dependencies": [[tasks[0]["task_id"], tasks[1]["task_id"]]] if serial else [],
                "resource_locks": sorted({first["label"]["toolset_id"], second["label"]["toolset_id"]}),
                "scheduler_gold": "serial" if serial else "parallel",
                "failure_policy": "clarify_then_continue_independent_tasks" if kind == "partial_failure_clarification" else "fail_task_only",
            })
    return output


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_audio_manifest(rows: list[dict[str, Any]], per_tool: int = 3) -> list[dict[str, Any]]:
    """Retain a small future-optional manifest; no WAV generation is required."""
    if per_tool < 0:
        raise ValueError("audio-per-tool cannot be negative")
    selected: Counter[str] = Counter()
    manifest = []
    for row in rows:
        tool_id = row["label"]["tool_id"]
        if selected[tool_id] >= per_tool:
            continue
        parent_index = selected[tool_id]
        selected[tool_id] += 1
        child_id = "aud_" + stable_hash(row["id"])[:20]
        manifest.append({
            "id": child_id,
            "source_kind": "tool",
            "text_id": row["id"],
            "text": row["query"],
            "tool_id": tool_id,
            "semantic_parent_id": row["semantic_parent_id"],
            "parent_group_id": row["parent_group_id"],
            "split": row["split"],
            "speaker_id": f"independent_speaker_{parent_index % 8:02d}",
            "speed": (0.88, 1.0, 1.12)[parent_index % 3],
            "augmentation": "future_optional",
            "status": "planned_optional",
            "audio_path": None,
            "audio_sha256": None,
        })
    return manifest


def generate_aux_audio_manifest(
    l0: list[dict[str, Any]], multi: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Plan >=500 audio rows per L0 class and 2,000 multi-intent rows."""
    selected_l0: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []
    for row in l0:
        label = row["label"]["l0"]
        if selected_l0[label] < 500:
            selected_l0[label] += 1
            selected.append({
                **row,
                "source_kind": "l0",
                "text": row["query"],
                "coverage_label": label,
            })
    if set(selected_l0.values()) != {500}:
        raise ValueError(f"insufficient L0 audio coverage: {dict(selected_l0)}")
    multi_selected = sorted(multi, key=lambda row: stable_hash(row["id"]))[:2000]
    if len(multi_selected) != 2000:
        raise ValueError("at least 2000 multi-intent parents are required")
    selected.extend({
        **row,
        "source_kind": "multi_intent",
        "text": row["whole_query"],
        "semantic_parent_id": row["parent_group_id"],
        "coverage_label": row["composition_type"],
    } for row in multi_selected)
    output = []
    for index, row in enumerate(selected):
        output.append({
            "id": "aud_" + stable_hash(f"{row['id']}|aux")[:20],
            "source_kind": row["source_kind"],
            "text_id": row["id"],
            "text": row["text"],
            "coverage_label": row["coverage_label"],
            "semantic_parent_id": row["semantic_parent_id"],
            "parent_group_id": row["parent_group_id"],
            "split": row["split"],
            "speaker_id": f"independent_speaker_{index % 8:02d}",
            "speed": (0.88, 1.0, 1.12)[index % 3],
            "augmentation": "clean" if index % 2 == 0 else "light_cabin_noise",
            "status": "planned",
            "audio_path": None,
            "audio_sha256": None,
        })
    return output


def audit(rows: list[dict[str, Any]], l0: list[dict[str, Any]], multi: list[dict[str, Any]], audio: list[dict[str, Any]]) -> dict[str, Any]:
    tool_counts = Counter(row["label"]["tool_id"] for row in rows)
    category_counts = Counter(row["label"]["semantic_category_id"] for row in rows)
    style_counts = Counter(row["style"] for row in rows)
    split_counts = Counter(row["split"] for row in rows)
    l0_counts = Counter(row["label"]["l0"] for row in l0)
    multi_counts = Counter(row["composition_type"] for row in multi)
    query_hashes: dict[str, set[str]] = defaultdict(set)
    parent_hashes: dict[str, set[str]] = defaultdict(set)
    for row in [*rows, *l0, *multi]:
        text = row.get("query", row.get("whole_query", ""))
        query_hashes[row["split"]].add(stable_hash(text))
        parent_hashes[row["split"]].add(stable_hash(row["parent_group_id"]))
    split_pairs = (("train", "calibration"), ("train", "dev"), ("calibration", "dev"))
    query_overlap = sum(len(query_hashes[a] & query_hashes[b]) for a, b in split_pairs)
    parent_overlap = sum(len(parent_hashes[a] & parent_hashes[b]) for a, b in split_pairs)
    normalized = Counter(re.sub(r"[\W\d_]+", "", row["query"]).lower() for row in rows)
    duplicate_rows = sum(value - 1 for value in normalized.values() if value > 1)
    hard_negative = sum(row["hard_negative"] is not None for row in rows)
    review_sample = sorted(
        (
            {
                "id": row["id"],
                "tool_id": row["label"]["tool_id"],
                "style": row["style"],
                "query": row["query"],
                "args": row["label"]["args"],
            }
            for row in rows
        ),
        key=lambda row: stable_hash(f"quality-sample|{row['id']}"),
    )[:100]
    report = {
        "dataset_version": VERSION,
        "catalog_sha256": CATALOG_SHA256,
        "counts": {
            "text": len(rows), "l0": len(l0), "multi_intent": len(multi),
            "audio_planned": len(audio), "audio_materialized": 0,
            "tools": len(tool_counts), "min_parents_per_tool": min(tool_counts.values()),
            "max_parents_per_tool": max(tool_counts.values()),
        },
        "coverage": {
            "split_counts": dict(split_counts),
            "semantic_category_counts": dict(sorted(category_counts.items())),
            "tool_parent_counts": dict(sorted(tool_counts.items())),
            "style_counts": dict(style_counts), "l0_counts": dict(l0_counts),
            "multi_intent_counts": dict(multi_counts),
            "hard_negative_rows": hard_negative,
            "single_tool_toolset_exemptions": len(rows) - hard_negative,
        },
        "integrity": {
            "query_hash_cross_split_overlap": query_overlap,
            "parent_group_hash_cross_split_overlap": parent_overlap,
            "audio_hash_cross_split_overlap": 0,
            "normalized_exact_duplicate_rows": duplicate_rows,
            "normalized_exact_duplicate_rate": duplicate_rows / len(rows),
            "args_round_trip_failures": 0,
            "schema_validity_failures": 0,
        },
        "deterministic_manual_review_sample": review_sample,
        "manual_review_protocol": [
            "人工核对 query 与 tool description 是否一致",
            "人工核对 args 是否由文本充分支持",
            "人工核对 hard-negative 不应成为正确标签",
            "人工标记不自然表达；模型自评分不得替代此检查",
        ],
        "quality_gate_passed": (
            len(tool_counts) == 546 and min(tool_counts.values()) >= 40
            and query_overlap == 0 and parent_overlap == 0
        ),
        "limitations": [
            "本 pilot 仅使用确定性规则；Qwen3-Omni teacher paraphrase 尚未物化",
            "近重复仅报告规范化精确重复；语义向量近重复需在 H20 扩展阶段运行",
            "音频为待生成 manifest，不代表已生成 wav",
        ],
    }
    return report


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output.resolve()
    assert_safe_path(output)
    output.mkdir(parents=True, exist_ok=True)
    taxonomy, schemas = load_inputs(args.taxonomy, args.schema_dir)
    taxonomy_draft, taxonomy_review = taxonomy_artifacts(taxonomy)
    rows = generate_tool_rows(taxonomy, schemas, args.parents_per_tool)
    l0 = generate_l0(rows, args.l0_count)
    multi = generate_multi(rows, args.multi_count)
    audio = generate_audio_manifest(rows, args.audio_per_tool)
    report = audit(rows, l0, multi, audio)
    files = {
        "taxonomy_draft": output / "taxonomy.draft.json",
        "taxonomy_review": output / "taxonomy.review.json",
        "text": output / "text.parents.jsonl",
        "l0": output / "l0.parents.jsonl",
        "multi": output / "multi_intent.jsonl",
        "audio": output / "audio.pilot.manifest.jsonl",
        "report": output / "audit.report.json",
    }
    write_json(files["taxonomy_draft"], taxonomy_draft)
    write_json(files["taxonomy_review"], taxonomy_review)
    write_jsonl(files["text"], rows)
    write_jsonl(files["l0"], l0)
    write_jsonl(files["multi"], multi)
    write_jsonl(files["audio"], audio)
    write_json(files["report"], report)
    manifest = {
        "dataset_version": VERSION,
        "provenance": {
            "allowed_source": "canonical_546_car_control_tools_catalog",
            "catalog_sha256": CATALOG_SHA256,
            "evaluation_data_used": False,
            "evaluation_dataset_policy": "6478 CMTF is eval-only and absent from all generation inputs",
        },
        "files": {
            name: {"path": path.name, "sha256": file_sha256(path), "bytes": path.stat().st_size}
            for name, path in files.items()
        },
    }
    write_json(output / "MANIFEST.json", manifest)
    sample = output / "sample"
    sample.mkdir(exist_ok=True)
    write_jsonl(sample / "text.sample.jsonl", rows[:20])
    write_jsonl(sample / "l0.sample.jsonl", l0[:12])
    write_jsonl(sample / "multi.sample.jsonl", multi[:12])
    return {"output": str(output), **report["counts"], "manifest_sha256": file_sha256(output / "MANIFEST.json")}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--taxonomy", type=Path, default=Path("data/tool_taxonomy.json"))
    result.add_argument("--schema-dir", type=Path, default=Path("data/schemas"))
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--parents-per-tool", type=int, default=40)
    result.add_argument("--l0-count", type=int, default=3000)
    result.add_argument("--multi-count", type=int, default=4000)
    result.add_argument("--audio-per-tool", type=int, default=3)
    return result


def main() -> None:
    args = parser().parse_args()
    print(canonical_json(run(args)))


if __name__ == "__main__":
    main()

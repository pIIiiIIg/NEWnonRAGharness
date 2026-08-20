"""Single-call structured planner for unsplit multi-intent queries."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Any

from .interfaces import IntentLevel, ParallelPlan, PlannedTask
from .taxonomy import StaticTaxonomy, TaxonomyError

Completion = Callable[[str], str | Awaitable[str]]


class PlanValidationError(ValueError):
    pass


class ParallelIntentPlanner:
    """Plans every intent in one model call without pre-splitting the query."""

    def __init__(self, taxonomy: StaticTaxonomy, complete: Completion) -> None:
        self.taxonomy = taxonomy
        self.complete = complete

    async def classify(self, query: str) -> ParallelPlan:
        first = await self._complete(self._coarse_prompt(query))
        tasks = first.get("tasks") if isinstance(first, dict) else None
        if isinstance(tasks, list) and all(
            not isinstance(row, dict)
            or row.get("tool") is not None
            or row.get("class_path")
            for row in tasks
        ):
            return self._validate(query, first)
        categories = self._validate_coarse(query, first)
        second = await self._complete(
            self._detail_prompt(query, first, categories)
        )
        self._validate_detail_consistency(first, second)
        return self._validate(query, second)

    async def _complete(self, prompt: str) -> dict[str, Any]:
        outcome = self.complete(prompt)
        raw = await outcome if inspect.isawaitable(outcome) else outcome
        try:
            text = str(raw).strip()
            start = text.find("{")
            if start < 0:
                raise json.JSONDecodeError("missing object", text, 0)
            document, _ = json.JSONDecoder().raw_decode(text[start:])
        except (TypeError, json.JSONDecodeError) as exc:
            raise PlanValidationError("planner returned invalid JSON") from exc
        if not isinstance(document, dict):
            raise PlanValidationError("planner response must be an object")
        return document

    def _coarse_prompt(self, query: str) -> str:
        categories = [
            {"id": row.id, "label": row.label}
            for row in self.taxonomy.candidates(IntentLevel.SUPERCLASS)
        ]
        return (
            "车载整句多意图第一阶段。禁止思维过程，只输出一个JSON对象。"
            "找出全部任务，但此阶段只选择category，不选Toolset/tool。"
            "evidence必须是原句连续子串，support_span=[start,end]精确对应。"
            '格式{"tasks":[{"id":"t1","evidence":"...","support_span":[0,2],'
            '"category":"...","confidence":0.0}]}；闲聊返回tasks=[]。\n'
            f"query={json.dumps(query, ensure_ascii=False)}\n"
            f"categories={json.dumps(categories, ensure_ascii=False)}"
        )

    def _detail_prompt(
        self, query: str, coarse: dict[str, Any], categories: set[str]
    ) -> str:
        catalog = [
            row
            for row in self.taxonomy.planning_catalog()
            if row["category"] in categories
        ]
        return (
            "车载整句多意图第二阶段。禁止思维过程，只输出一个JSON对象。"
            "严格保持第一阶段任务id/evidence/support_span/category，不增删任务。"
            "识别全部任务并返回严格 JSON；不要解释。任务可以引用原句中的相关语义，"
            "但不得按标点预切句。category/toolset/tool 必须来自 catalog。"
            "每项必须原样摘录 evidence，并给出它在整句中的 support_span=[start,end]；"
            "candidate_tools 只能列 planner 在该任务 Toolset 内考虑过的工具；"
            "class_path 必须等于 [category,toolset,tool]。"
            "depends_on 填任务 id；同一硬件部件填写相同 resources 锁名。"
            "无依赖任务应保持 depends_on=[]。格式："
            '{"tasks":[{"id":"t1","query":"...","category":"...",'
            '"toolset":"...","tool":"...","arguments":{},'
            '"evidence":"...","support_span":[0,2],"candidate_tools":["..."],'
            '"class_path":["...","...","..."],'
            '"depends_on":[],"resources":[],"confidence":0.0}]}。\n'
            f"query={json.dumps(query, ensure_ascii=False)}\n"
            f"coarse={json.dumps(coarse, ensure_ascii=False)}\n"
            f"catalog={json.dumps(catalog, ensure_ascii=False)}"
        )

    def _validate_coarse(
        self, query: str, document: dict[str, Any]
    ) -> set[str]:
        tasks = document.get("tasks")
        if not isinstance(tasks, list):
            raise PlanValidationError("coarse planner must contain tasks")
        allowed = {
            row.id for row in self.taxonomy.candidates(IntentLevel.SUPERCLASS)
        }
        categories: set[str] = set()
        ids: set[str] = set()
        for row in tasks:
            if not isinstance(row, dict):
                raise PlanValidationError("coarse task must be an object")
            task_id = str(row.get("id") or "")
            category = str(row.get("category") or "")
            evidence = str(row.get("evidence") or "")
            span = row.get("support_span")
            if not task_id or task_id in ids:
                raise PlanValidationError("coarse task id missing or duplicate")
            if category not in allowed:
                raise PlanValidationError("coarse category escaped candidates")
            if (
                not isinstance(span, list)
                or len(span) != 2
                or not all(isinstance(value, int) for value in span)
            ):
                raise PlanValidationError("coarse evidence/span mismatch")
            if query[span[0] : span[1]] != evidence:
                repaired_start = query.find(evidence)
                if repaired_start < 0 or query.find(
                    evidence, repaired_start + 1
                ) >= 0:
                    raise PlanValidationError("coarse evidence/span mismatch")
                row["support_span"] = [
                    repaired_start,
                    repaired_start + len(evidence),
                ]
            ids.add(task_id)
            categories.add(category)
        return categories

    @staticmethod
    def _validate_detail_consistency(
        coarse: dict[str, Any], detail: dict[str, Any]
    ) -> None:
        fields = ("evidence", "support_span", "category")
        coarse_rows = {
            str(row.get("id")): row
            for row in coarse.get("tasks", [])
            if isinstance(row, dict)
        }
        detail_rows = {
            str(row.get("id")): row
            for row in detail.get("tasks", [])
            if isinstance(row, dict)
        }
        if set(coarse_rows) != set(detail_rows):
            raise PlanValidationError("detail stage changed task identities")
        for task_id, row in coarse_rows.items():
            if any(detail_rows[task_id].get(field) != row.get(field) for field in fields):
                raise PlanValidationError(
                    f"detail stage changed coarse task {task_id}"
                )

    def _validate(self, query: str, document: Any) -> ParallelPlan:
        if not isinstance(document, dict) or not isinstance(
            document.get("tasks"), list
        ):
            raise PlanValidationError("planner response must contain a tasks array")
        tasks: list[PlannedTask] = []
        ids: set[str] = set()
        for index, row in enumerate(document["tasks"]):
            if not isinstance(row, dict):
                raise PlanValidationError("task must be an object")
            task_id = str(row.get("id") or f"t{index + 1}")
            if task_id in ids:
                raise PlanValidationError(f"duplicate task id: {task_id}")
            ids.add(task_id)
            tool_id = row.get("tool")
            category = row.get("category")
            toolset = row.get("toolset")
            if tool_id is not None:
                try:
                    tool = self.taxonomy.tool(str(tool_id))
                    expected_toolset = self.taxonomy.toolset(tool["toolset_id"])
                except TaxonomyError as exc:
                    raise PlanValidationError(str(exc)) from exc
                if str(toolset) != tool["toolset_id"]:
                    raise PlanValidationError(f"toolset mismatch for {tool_id}")
                if str(category) != expected_toolset["superclass_id"]:
                    raise PlanValidationError(f"category mismatch for {tool_id}")
                default_resource = str(
                    tool.get("resource_id")
                    or tool.get("component")
                    or f"toolset:{tool['toolset_id']}"
                )
                allowed_candidates = {
                    item.id
                    for item in self.taxonomy.candidates(
                        IntentLevel.TOOL, (str(toolset),)
                    )
                }
            else:
                if toolset is not None:
                    try:
                        expected_toolset = self.taxonomy.toolset(str(toolset))
                    except TaxonomyError as exc:
                        raise PlanValidationError(str(exc)) from exc
                    if str(category) != expected_toolset["superclass_id"]:
                        raise PlanValidationError("category mismatch for toolset")
                    allowed_candidates = {
                        item.id
                        for item in self.taxonomy.candidates(
                            IntentLevel.TOOL, (str(toolset),)
                        )
                    }
                    default_resource = f"toolset:{toolset}"
                else:
                    default_resource = ""
                    allowed_candidates = set()
            arguments = row.get("arguments", {})
            if not isinstance(arguments, dict):
                raise PlanValidationError("task arguments must be an object")
            try:
                confidence = float(row.get("confidence", 1.0))
            except (TypeError, ValueError) as exc:
                raise PlanValidationError("task confidence must be numeric") from exc
            if not 0 <= confidence <= 1:
                raise PlanValidationError(
                    "task confidence must be between zero and one"
                )
            dependencies = row.get("depends_on", [])
            resources_value = row.get("resources", [])
            if not isinstance(dependencies, list) or not isinstance(
                resources_value, list
            ):
                raise PlanValidationError(
                    "task depends_on and resources must be arrays"
                )
            resources = {str(item) for item in resources_value}
            if default_resource and not resources:
                resources.add(default_resource)
            evidence = str(row.get("evidence") or "")
            span_value = row.get("support_span")
            support_span = None
            if evidence:
                if (
                    not isinstance(span_value, list)
                    or len(span_value) != 2
                    or not all(isinstance(value, int) for value in span_value)
                ):
                    raise PlanValidationError("task support_span must be [start,end]")
                start, end = span_value
                if start < 0 or end <= start or end > len(query):
                    start = query.find(evidence)
                    end = start + len(evidence)
                if query[start:end] != evidence:
                    start = query.find(evidence)
                    end = start + len(evidence)
                if start < 0 or query.find(evidence, start + 1) >= 0:
                    raise PlanValidationError(
                        "task evidence does not uniquely match query"
                    )
                support_span = (start, end)
            elif tool_id is not None:
                raise PlanValidationError("tool task requires evidence")
            candidate_value = row.get("candidate_tools", [])
            if not isinstance(candidate_value, list):
                raise PlanValidationError("task candidate_tools must be an array")
            candidate_tool_ids = tuple(dict.fromkeys(str(item) for item in candidate_value))
            if set(candidate_tool_ids) - allowed_candidates:
                raise PlanValidationError("candidate tool is outside task toolset")
            if tool_id is not None and str(tool_id) not in candidate_tool_ids:
                candidate_tool_ids = (str(tool_id), *candidate_tool_ids)
            if candidate_tool_ids and not evidence:
                raise PlanValidationError("candidate task requires evidence")
            class_path_value = row.get("class_path", [])
            if not isinstance(class_path_value, list):
                raise PlanValidationError("task class_path must be an array")
            expected_class_path = (
                (str(category), str(toolset), str(tool_id))
                if tool_id is not None
                else (
                    (str(category), str(toolset))
                    if toolset is not None
                    else ()
                )
            )
            class_path = tuple(str(item) for item in class_path_value)
            if class_path != expected_class_path:
                raise PlanValidationError("task class_path does not match hierarchy")
            tasks.append(
                PlannedTask(
                    id=task_id,
                    query=str(row.get("query") or query),
                    category=str(category) if category is not None else None,
                    toolset=str(toolset) if toolset is not None else None,
                    tool_id=str(tool_id) if tool_id is not None else None,
                    arguments=dict(arguments),
                    depends_on=tuple(str(item) for item in dependencies),
                    resources=tuple(sorted(resources)),
                    confidence=confidence,
                    evidence=evidence,
                    support_span=support_span,
                    candidate_tool_ids=candidate_tool_ids,
                    class_path=class_path,
                )
            )
        self._validate_graph(tasks)
        clarification = bool(document.get("needs_clarification", False))
        reason = str(document["reason"]) if document.get("reason") else None
        return ParallelPlan(query, tuple(tasks), clarification, reason)

    @staticmethod
    def _validate_graph(tasks: list[PlannedTask]) -> None:
        known = {task.id for task in tasks}
        graph = {task.id: task.depends_on for task in tasks}
        for task in tasks:
            unknown = set(task.depends_on) - known
            if unknown:
                raise PlanValidationError(
                    f"unknown dependencies for {task.id}: {','.join(sorted(unknown))}"
                )
            if task.id in task.depends_on:
                raise PlanValidationError(f"task {task.id} depends on itself")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> None:
            if task_id in visiting:
                raise PlanValidationError("task dependency graph contains a cycle")
            if task_id in visited:
                return
            visiting.add(task_id)
            for dependency in graph[task_id]:
                visit(dependency)
            visiting.remove(task_id)
            visited.add(task_id)

        for task_id in graph:
            visit(task_id)

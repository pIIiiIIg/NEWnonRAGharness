"""Single-call structured planner for unsplit multi-intent queries."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Any

from .interfaces import ParallelPlan, PlannedTask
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
        prompt = self._prompt(query)
        outcome = self.complete(prompt)
        raw = await outcome if inspect.isawaitable(outcome) else outcome
        try:
            document = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise PlanValidationError("planner returned invalid JSON") from exc
        return self._validate(query, document)

    def _prompt(self, query: str) -> str:
        catalog = self.taxonomy.planning_catalog()
        return (
            "你是车载多意图规划器。整句输入只能规划一次，禁止改写后再次分类。"
            "识别全部任务并返回严格 JSON；不要解释。任务可以引用原句中的相关语义，"
            "但不得按标点预切句。category/toolset/tool 必须来自 catalog。"
            "depends_on 填任务 id；同一硬件部件填写相同 resources 锁名。"
            "无依赖任务应保持 depends_on=[]。格式："
            '{"tasks":[{"id":"t1","query":"...","category":"...",'
            '"toolset":"...","tool":"...","arguments":{},'
            '"depends_on":[],"resources":[],"confidence":0.0}]}。\n'
            f"query={json.dumps(query, ensure_ascii=False)}\n"
            f"catalog={json.dumps(catalog, ensure_ascii=False)}"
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
            else:
                default_resource = ""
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

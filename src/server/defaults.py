"""Production defaults for single-plan, resource-aware parallel execution."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import httpx

from agenda.engine import AgendaTask, TaskAgenda, ToolReceipt
from context.assembler import ContextAssembler
from intent.interfaces import ParallelPlan
from intent.parallel_planner import ParallelIntentPlanner
from intent.taxonomy import StaticTaxonomy
from routing.enhancement import EnhancementFlags, TaskEnhancer
from routing.param_compiler import ParameterCompiler
from routing.schema_store import LazySchemaStore


def data_directory() -> Path:
    configured = os.getenv("NONRAG_DATA_DIR", "").strip()
    return (
        Path(configured).expanduser()
        if configured
        else Path(__file__).resolve().parents[2] / "data"
    )


class OpenAICompletion:
    """Small async adapter for an OpenAI-compatible constrained classifier."""

    def __init__(self) -> None:
        self.url = os.getenv(
            "INTENT_LLM_URL", "http://127.0.0.1:8001/v1/chat/completions"
        )
        self.model = os.getenv("INTENT_LLM_MODEL", "Qwen3-Omni")
        self.timeout = float(os.getenv("INTENT_LLM_TIMEOUT_SECONDS", "15"))

    async def __call__(self, prompt: str) -> str:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": int(os.getenv("INTENT_PLAN_MAX_TOKENS", "2048")),
            "response_format": {"type": "json_object"},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.url, json=request)
            response.raise_for_status()
            body = response.json()
        text = str(body["choices"][0]["message"]["content"]).strip()
        if text.startswith("```"):
            text = text.removeprefix("```json").removeprefix("```")
            text = text.removesuffix("```").strip()
        return text


def build_classifier() -> Any:
    taxonomy = StaticTaxonomy.from_path(data_directory() / "tool_taxonomy.json")
    allow_incomplete = os.getenv(
        "NONRAG_ALLOW_INCOMPLETE_DATA", "0"
    ).strip().lower() in {"1", "true", "yes"}
    if not allow_incomplete and not taxonomy.integrity.get("canonical_complete"):
        raise RuntimeError(
            "canonical 546-tool taxonomy is required; "
            "set NONRAG_ALLOW_INCOMPLETE_DATA=1 only for isolated tests"
        )
    mode = os.getenv("INTENT_CLASSIFIER", "prompt").strip().lower()
    if mode != "prompt":
        raise ValueError(
            "parallel non-split planning currently requires INTENT_CLASSIFIER=prompt"
        )
    return ParallelIntentPlanner(taxonomy, OpenAICompletion())


class HttpToolExecutor:
    """Execute one schema-validated call and wait for its external receipt."""

    def __init__(self) -> None:
        self.url = os.getenv(
            "TOOL_EXECUTOR_URL", "http://127.0.0.1:8861/v1/tools/execute"
        )
        self.timeout = float(os.getenv("TOOL_EXECUTOR_TIMEOUT_SECONDS", "10"))

    async def execute(
        self, task: AgendaTask, tool_id: str, arguments: Mapping[str, Any]
    ) -> ToolReceipt:
        request = {
            "task_id": task.id,
            "tool_id": tool_id,
            "arguments": dict(arguments),
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(self.url, json=request)
                response.raise_for_status()
                body = response.json()
            return ToolReceipt(
                task.id,
                bool(body.get("success")),
                payload=body.get("payload"),
                error=body.get("error"),
            )
        except Exception as exc:
            return ToolReceipt(task.id, False, error=f"executor_error:{exc}")


class IntegratedAgenda:
    """Validate and execute one structured plan, then feed receipts to Qwen."""

    def __init__(self, classifier: Any, executor: Any | None = None) -> None:
        self.classifier = classifier
        self.taxonomy: StaticTaxonomy = classifier.taxonomy
        self.schemas = LazySchemaStore(data_directory())
        self.compiler = ParameterCompiler()
        self.enhancement_flags = EnhancementFlags.from_env()
        self.enhancer = TaskEnhancer(self.taxonomy, self.enhancement_flags)
        self.executor = executor or HttpToolExecutor()
        self.assembler = ContextAssembler()

    @staticmethod
    def _task_rows(agenda: TaskAgenda) -> list[dict[str, Any]]:
        return [
            {
                "id": task.id,
                "query": task.query,
                "status": task.status.value,
                "attempts": task.attempts,
                "depends_on": list(task.depends_on),
                "resources": list(task.resources),
                "category": task.category,
                "toolset": task.toolset,
                "tool_id": task.tool_id,
                "evidence": task.evidence,
                "support_span": list(task.support_span) if task.support_span else None,
                "candidate_tool_ids": list(task.candidate_tool_ids),
                "class_path": list(task.class_path),
                "enhancement_trace": list(task.enhancement_trace),
                "error": task.error,
            }
            for task in agenda.tasks
        ]

    async def run(
        self, text: str, classification: ParallelPlan
    ) -> AsyncIterator[dict[str, Any]]:
        agenda = TaskAgenda(
            max_retries=int(os.getenv("AGENDA_MAX_RETRIES", "0"))
        )
        if classification.query != text:
            raise ValueError("plan query does not match the untouched input")
        agenda.enqueue_tasks(
            [
                AgendaTask(
                    query=item.query,
                    id=item.id,
                    depends_on=item.depends_on,
                    resources=item.resources,
                    category=item.category,
                    toolset=item.toolset,
                    tool_id=item.tool_id,
                    arguments=item.arguments,
                    confidence=item.confidence,
                    evidence=item.evidence,
                    support_span=item.support_span,
                    candidate_tool_ids=item.candidate_tool_ids,
                    class_path=item.class_path,
                )
                for item in classification.tasks
            ]
        )
        yield {"type": "agenda.state", "tasks": self._task_rows(agenda)}
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async def execute(active: AgendaTask) -> ToolReceipt:
            if (
                active.tool_id is None
                and active.toolset
                and active.candidate_tool_ids
            ):
                recovered, recovery_trace = self.enhancer.recover_missing_call(
                    whole_query=text,
                    evidence=active.evidence,
                    toolset_id=active.toolset,
                    planner_candidates=active.candidate_tool_ids,
                )
                active.enhancement_trace.extend(recovery_trace)
                active.tool_id = recovered
            if classification.needs_clarification:
                receipt = ToolReceipt(
                    active.id,
                    False,
                    error=classification.reason or "clarification_required",
                )
            elif active.tool_id is None:
                receipt = ToolReceipt(
                    active.id,
                    True,
                    payload={"kind": "conversation", "query": active.query},
                )
            else:
                corrected_tool, correction_trace = self.enhancer.correct_tool(
                    whole_query=text,
                    evidence=active.evidence,
                    tool_id=active.tool_id,
                    toolset_id=str(active.toolset),
                    planner_candidates=active.candidate_tool_ids,
                )
                active.enhancement_trace.extend(correction_trace)
                active.tool_id = corrected_tool
                schema = self.schemas.load_for(active.id, corrected_tool)
                try:
                    executor_id = str(
                        self.taxonomy.tool(corrected_tool).get("executor_id")
                        or corrected_tool
                    )
                    compile_query = (
                        active.evidence
                        if self.enhancement_flags.param_compiler
                        else ""
                    )
                    before_arguments = dict(active.arguments)
                    compiled = self.compiler.compile(
                        compile_query,
                        active.arguments,
                        schema,
                        classification_confidence=active.confidence,
                    )
                    active.enhancement_trace.append(
                        {
                            "stage": "param_compiler",
                            "before": before_arguments,
                            "after": dict(compiled.arguments),
                            "changed": before_arguments != compiled.arguments,
                            "reason": (
                                compiled.reason
                                or (
                                    "task_evidence_compiled"
                                    if self.enhancement_flags.param_compiler
                                    else "disabled_validation_only"
                                )
                            ),
                            "evidence": compile_query,
                        }
                    )
                    if compiled.needs_clarification:
                        receipt = ToolReceipt(
                            active.id,
                            False,
                            payload={"arguments": compiled.arguments},
                            error=compiled.reason,
                        )
                    else:
                        receipt = await self.executor.execute(
                            active, executor_id, compiled.arguments
                        )
                finally:
                    self.schemas.release_task(active.id)
            await queue.put(
                {
                    "type": "tool.receipt",
                    "task_id": receipt.task_id,
                    "tool_id": active.tool_id,
                    "success": receipt.success,
                    "payload": receipt.payload,
                    "error": receipt.error,
                }
            )
            return receipt

        async def state_changed(rows: list[AgendaTask]) -> None:
            doing = [task.id for task in rows if task.status.value == "doing"]
            ui_mode = os.getenv("AGENDA_UI_EVENTS", "all").strip().lower()
            if doing and ui_mode in {"all", "batch"}:
                await queue.put({"type": "parallel.batch", "task_ids": doing})
            if ui_mode in {"all", "state"}:
                await queue.put(
                    {"type": "agenda.state", "tasks": self._task_rows(agenda)}
                )

        runner = asyncio.create_task(agenda.run_all(execute, state_changed))
        try:
            while not runner.done() or not queue.empty():
                if queue.empty():
                    await asyncio.sleep(0)
                    continue
                yield await queue.get()
            await runner
        finally:
            if not runner.done():
                runner.cancel()
                await asyncio.gather(runner, return_exceptions=True)

        feedback = [
            {
                "task_id": row.task_id,
                "success": row.success,
                "payload": row.payload,
                "error": row.error,
            }
            for row in agenda.feedback
        ]
        segments = self.assembler.assemble(
            system_prompt="依据真实工具回执简洁回复，不得声称失败操作已完成。",
            conversation_history=[],
            current_input=text,
            task_plan=self._task_rows(agenda),
            external_feedback=feedback,
        )
        yield {"type": "context", "text": segments.to_prompt()}


def build_agenda(classifier: Any) -> IntegratedAgenda:
    return IntegratedAgenda(classifier)

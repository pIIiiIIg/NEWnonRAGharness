"""Production defaults wiring intent classification to the serial Agenda."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import httpx

from agenda.engine import AgendaTask, TaskAgenda, ToolReceipt
from context.assembler import ContextAssembler
from intent.head_classifier import QwenIntentHeadClassifier
from intent.interfaces import ClassificationPath, IntentLevel
from intent.prompt_classifier import PromptClassifier
from intent.taxonomy import StaticTaxonomy
from routing.enhancement import EnhancementFlags, SerialTaskEnhancer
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
            "max_tokens": 64,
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
    confidence = float(os.getenv("INTENT_MIN_CONFIDENCE", "0.55"))
    if mode == "prompt":
        return PromptClassifier(
            taxonomy, OpenAICompletion(), min_confidence=confidence
        )
    if mode == "head":
        return QwenIntentHeadClassifier(
            taxonomy,
            os.getenv(
                "INTENT_HEAD_URL", "http://127.0.0.1:22610/v1/classify"
            ),
            min_confidence=confidence,
        )
    raise ValueError("INTENT_CLASSIFIER must be 'prompt' or 'head'")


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
    """Split, classify, validate, execute, and feed receipts back to Qwen."""

    def __init__(self, classifier: Any, executor: Any | None = None) -> None:
        self.classifier = classifier
        self.taxonomy: StaticTaxonomy = classifier.taxonomy
        self.schemas = LazySchemaStore(data_directory())
        self.compiler = ParameterCompiler()
        self.enhancement_flags = EnhancementFlags.from_env()
        self.enhancer = SerialTaskEnhancer(self.taxonomy, self.enhancement_flags)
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
                "tool_id": task.tool_id,
                "enhancement_trace": list(task.enhancement_trace),
                "error": task.error,
            }
            for task in agenda.tasks
        ]

    @staticmethod
    def _confidence(path: ClassificationPath) -> float:
        tool = next(
            (
                row
                for row in reversed(path.decisions)
                if row.level is IntentLevel.TOOL
            ),
            None,
        )
        return tool.confidence if tool else 0.0

    @staticmethod
    def _selected(path: ClassificationPath, level: IntentLevel) -> str | None:
        return next(
            (
                row.candidate_id
                for row in reversed(path.decisions)
                if row.level is level
            ),
            None,
        )

    async def run(
        self, text: str, classification: ClassificationPath
    ) -> AsyncIterator[dict[str, Any]]:
        agenda = TaskAgenda(
            max_retries=int(os.getenv("AGENDA_MAX_RETRIES", "0"))
        )
        tasks = agenda.enqueue_query(text, sequential_dependencies=True)
        yield {"type": "agenda.state", "tasks": self._task_rows(agenda)}
        contexts: list[str] = []

        for task in tasks:
            path = (
                classification
                if len(tasks) == 1 and task.query == text
                else await self.classifier.classify(task.query)
            )
            yield {
                "type": "agenda.classification",
                "task_id": task.id,
                "classification": path,
            }

            async def execute(active: AgendaTask) -> ToolReceipt:
                if path.needs_clarification:
                    return ToolReceipt(
                        active.id, False, error=path.reason or "clarification_required"
                    )
                tool_id = path.tool_id
                if tool_id is None:
                    return ToolReceipt(
                        active.id,
                        True,
                        payload={"kind": "conversation", "query": active.query},
                    )
                toolset_id = self._selected(path, IntentLevel.TOOLSET)
                if not toolset_id:
                    return ToolReceipt(
                        active.id, False, error="missing_classified_toolset"
                    )
                corrected_tool, correction_trace = self.enhancer.correct_tool(
                    active.query, tool_id, toolset_id
                )
                active.tool_id = corrected_tool
                active.enhancement_trace.extend(correction_trace)
                schema = self.schemas.load(corrected_tool)
                try:
                    executor_id = str(
                        self.taxonomy.tool(corrected_tool).get("executor_id")
                        or corrected_tool
                    )
                    compile_query = (
                        active.query
                        if self.enhancement_flags.param_compiler
                        else ""
                    )
                    compiled = self.compiler.compile(
                        compile_query,
                        {},
                        schema,
                        classification_confidence=self._confidence(path),
                    )
                    active.enhancement_trace.append(
                        {
                            "stage": "param_compiler",
                            "before": {},
                            "after": dict(compiled.arguments),
                            "changed": bool(compiled.arguments),
                            "reason": (
                                compiled.reason
                                or (
                                    "task_query_compiled"
                                    if self.enhancement_flags.param_compiler
                                    else "disabled_validation_only"
                                )
                            ),
                            "query_source": "split_task_query",
                            "task_query": compile_query,
                        }
                    )
                    if compiled.needs_clarification:
                        return ToolReceipt(
                            active.id,
                            False,
                            payload={"arguments": compiled.arguments},
                            error=compiled.reason,
                        )
                    return await self.executor.execute(
                        active, executor_id, compiled.arguments
                    )
                finally:
                    self.schemas.release(corrected_tool)

            completed = await agenda.run_next(execute)
            if completed is None:
                break
            receipt = agenda.feedback[-1]
            yield {
                "type": "tool.receipt",
                "task_id": receipt.task_id,
                "tool_id": task.tool_id or path.tool_id,
                "success": receipt.success,
                "payload": receipt.payload,
                "error": receipt.error,
            }
            yield {"type": "agenda.state", "tasks": self._task_rows(agenda)}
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
                current_task_id=task.id,
                current_task_query=task.query,
            )
            contexts.append(segments.to_prompt())
            if not receipt.success:
                await agenda.run_next(execute)
                yield {"type": "agenda.state", "tasks": self._task_rows(agenda)}
                break

        yield {"type": "context", "text": "\n".join(contexts)}


def build_agenda(classifier: Any) -> IntegratedAgenda:
    return IntegratedAgenda(classifier)

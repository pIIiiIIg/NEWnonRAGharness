"""DAG and resource-aware parallel Task Agenda."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    TODO = "todo"
    DOING = "doing"
    DONE = "done"
    FAILED = "failed"


@dataclass
class AgendaTask:
    query: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: TaskStatus = TaskStatus.TODO
    attempts: int = 0
    depends_on: tuple[str, ...] = ()
    resources: tuple[str, ...] = ()
    category: str | None = None
    toolset: str | None = None
    tool_id: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    evidence: str = ""
    support_span: tuple[int, int] | None = None
    candidate_tool_ids: tuple[str, ...] = ()
    class_path: tuple[str, ...] = ()
    enhancement_trace: list[dict[str, Any]] = field(default_factory=list)
    result: Any = None
    error: str | None = None


@dataclass(frozen=True)
class ToolReceipt:
    task_id: str
    success: bool
    payload: Any = None
    error: str | None = None


TaskRunner = Callable[[AgendaTask], ToolReceipt | Awaitable[ToolReceipt]]
StateCallback = Callable[[list[AgendaTask]], Awaitable[None]]


class AgendaBlocked(RuntimeError):
    pass


class TaskAgenda:
    def __init__(self, *, max_retries: int = 0) -> None:
        self.tasks: list[AgendaTask] = []
        self.feedback: list[ToolReceipt] = []
        self.max_retries = max_retries
        self.parallel_batches: list[tuple[str, ...]] = []

    def enqueue_query(self, query: str) -> list[AgendaTask]:
        """Compatibility helper that deliberately keeps the query intact."""
        normalized = query.strip()
        if not normalized:
            return []
        task = AgendaTask(normalized)
        self.tasks.append(task)
        return [task]

    def enqueue_tasks(self, tasks: list[AgendaTask]) -> list[AgendaTask]:
        existing = {task.id for task in self.tasks}
        incoming = {task.id for task in tasks}
        if len(incoming) != len(tasks) or existing & incoming:
            raise ValueError("task IDs must be unique")
        known = existing | incoming
        for task in tasks:
            if set(task.depends_on) - known:
                raise ValueError(f"unknown dependency for task {task.id}")
        self.tasks.extend(tasks)
        return tasks

    def _ready_batch(self) -> list[AgendaTask]:
        by_id = {task.id: task for task in self.tasks}
        candidates: list[AgendaTask] = []
        for task in self.tasks:
            if task.status is not TaskStatus.TODO:
                continue
            dependencies = [by_id[item] for item in task.depends_on]
            if any(item.status is TaskStatus.FAILED for item in dependencies):
                task.status = TaskStatus.FAILED
                task.error = "dependency_failed"
                continue
            if all(item.status is TaskStatus.DONE for item in dependencies):
                candidates.append(task)
        batch: list[AgendaTask] = []
        locked: set[str] = set()
        for task in candidates:
            resources = set(task.resources)
            if resources & locked:
                continue
            batch.append(task)
            locked.update(resources)
        return batch

    async def _execute(self, task: AgendaTask, runner: TaskRunner) -> None:
        try:
            outcome = runner(task)
            receipt = await outcome if isinstance(outcome, Awaitable) else outcome
            if receipt.task_id != task.id:
                raise ValueError("receipt task ID mismatch")
        except asyncio.CancelledError:
            task.status = TaskStatus.FAILED
            task.error = "interrupted"
            raise
        except Exception as exc:
            receipt = ToolReceipt(task.id, False, error=str(exc))
        self.feedback.append(receipt)
        if receipt.success:
            task.status = TaskStatus.DONE
            task.result = receipt.payload
            task.error = None
        else:
            task.error = receipt.error or "tool_failed"
            task.status = (
                TaskStatus.TODO
                if task.attempts <= self.max_retries
                else TaskStatus.FAILED
            )

    async def run_all(
        self, runner: TaskRunner, on_state: StateCallback | None = None
    ) -> list[AgendaTask]:
        while any(task.status is TaskStatus.TODO for task in self.tasks):
            batch = self._ready_batch()
            if not batch:
                # _ready_batch may only have propagated dependency failures.
                if not any(task.status is TaskStatus.TODO for task in self.tasks):
                    break
                raise AgendaBlocked("no runnable task; dependency graph is blocked")
            self.parallel_batches.append(tuple(task.id for task in batch))
            for task in batch:
                task.status = TaskStatus.DOING
                task.attempts += 1
            if on_state:
                await on_state(self.tasks)
            workers = [
                asyncio.create_task(self._execute(task, runner)) for task in batch
            ]
            try:
                await asyncio.gather(*workers)
            except asyncio.CancelledError:
                for worker in workers:
                    worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                for task in self.tasks:
                    if task.status in {TaskStatus.TODO, TaskStatus.DOING}:
                        task.status = TaskStatus.FAILED
                        task.error = "interrupted"
                if on_state:
                    await asyncio.shield(on_state(self.tasks))
                raise
            if on_state:
                await on_state(self.tasks)
        return self.tasks

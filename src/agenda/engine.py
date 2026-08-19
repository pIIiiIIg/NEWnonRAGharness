"""Strictly serial Task Agenda with external receipt feedback."""

from __future__ import annotations

import asyncio
import inspect
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .splitter import split_query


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
    tool_id: str | None = None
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


class AgendaBlocked(RuntimeError):
    pass


class TaskAgenda:
    def __init__(self, *, max_retries: int = 0) -> None:
        self.tasks: list[AgendaTask] = []
        self.feedback: list[ToolReceipt] = []
        self.max_retries = max_retries
        self._lock = asyncio.Lock()

    def enqueue_query(self, query: str, *, sequential_dependencies: bool = False) -> list[AgendaTask]:
        created: list[AgendaTask] = []
        previous_id: str | None = None
        for part in split_query(query):
            dependencies = (previous_id,) if sequential_dependencies and previous_id else ()
            task = AgendaTask(part, depends_on=dependencies)
            self.tasks.append(task)
            created.append(task)
            previous_id = task.id
        return created

    def _next(self) -> AgendaTask | None:
        by_id = {task.id: task for task in self.tasks}
        for task in self.tasks:
            if task.status is not TaskStatus.TODO:
                continue
            dependencies = [by_id[item] for item in task.depends_on]
            if any(item.status is TaskStatus.FAILED for item in dependencies):
                task.status = TaskStatus.FAILED
                task.error = "dependency_failed"
                continue
            if all(item.status is TaskStatus.DONE for item in dependencies):
                return task
        return None

    async def run_next(self, runner: TaskRunner) -> AgendaTask | None:
        async with self._lock:
            if any(task.status is TaskStatus.DOING for task in self.tasks):
                raise AgendaBlocked("another task is already running")
            task = self._next()
            if task is None:
                return None
            task.status = TaskStatus.DOING
            task.attempts += 1
            try:
                outcome = runner(task)
                receipt = await outcome if inspect.isawaitable(outcome) else outcome
                if receipt.task_id != task.id:
                    raise ValueError("receipt task ID mismatch")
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
            return task

    async def run_all(self, runner: TaskRunner) -> list[AgendaTask]:
        while True:
            before = [(task.id, task.status, task.attempts) for task in self.tasks]
            task = await self.run_next(runner)
            after = [(item.id, item.status, item.attempts) for item in self.tasks]
            if task is None or before == after:
                break
        return self.tasks

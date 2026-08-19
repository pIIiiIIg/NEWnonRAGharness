from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agenda.engine import AgendaTask, TaskAgenda, TaskStatus, ToolReceipt
from context.assembler import ContextAssembler
from routing.family_router import FamilyCandidate, FamilyRouter
from routing.param_compiler import ParameterCompiler
from routing.schema_store import LazySchemaStore


class AgendaRoutingTests(unittest.TestCase):
    def test_query_is_not_split(self) -> None:
        query = "打开空调，然后把主驾温度调到二十二度；播放音乐"
        agenda = TaskAgenda()
        tasks = agenda.enqueue_query(query)
        self.assertEqual([task.query for task in tasks], [query])

    def test_independent_tasks_run_in_parallel(self) -> None:
        async def run() -> None:
            agenda = TaskAgenda()
            tasks = agenda.enqueue_tasks(
                [AgendaTask("打开空调", id="ac"), AgendaTask("播放音乐", id="music")]
            )
            active = 0
            maximum = 0

            async def execute(task):
                nonlocal active, maximum
                active += 1
                maximum = max(maximum, active)
                await asyncio.sleep(0.01)
                active -= 1
                return ToolReceipt(task.id, True, {"ok": True})

            await agenda.run_all(execute)
            self.assertTrue(all(task.status is TaskStatus.DONE for task in tasks))
            self.assertEqual(maximum, 2)
            self.assertEqual(agenda.parallel_batches, [("ac", "music")])

        asyncio.run(run())

    def test_resource_lock_and_dependency_are_serial(self) -> None:
        async def run() -> None:
            agenda = TaskAgenda()
            tasks = agenda.enqueue_tasks(
                [
                    AgendaTask("打开左窗", id="left", resources=("window",)),
                    AgendaTask("关闭右窗", id="right", resources=("window",)),
                    AgendaTask("播放音乐", id="music", depends_on=("left",)),
                ]
            )
            order: list[str] = []

            async def execute(task):
                order.append(task.id)
                await asyncio.sleep(0)
                return ToolReceipt(task.id, True)

            await agenda.run_all(execute)
            self.assertEqual(agenda.parallel_batches, [("left",), ("right", "music")])
            self.assertEqual(order[0], "left")
            self.assertTrue(all(task.status is TaskStatus.DONE for task in tasks))

        asyncio.run(run())

    def test_partial_failure_and_interruption(self) -> None:
        async def partial_failure() -> None:
            agenda = TaskAgenda()
            tasks = agenda.enqueue_tasks(
                [
                    AgendaTask("失败", id="bad"),
                    AgendaTask("成功", id="good"),
                    AgendaTask("依赖", id="dependent", depends_on=("bad",)),
                ]
            )

            async def execute(task):
                return ToolReceipt(task.id, task.id != "bad", error="hardware_error")

            await agenda.run_all(execute)
            self.assertEqual(tasks[0].status, TaskStatus.FAILED)
            self.assertEqual(tasks[1].status, TaskStatus.DONE)
            self.assertEqual(tasks[2].error, "dependency_failed")

        async def interruption() -> None:
            agenda = TaskAgenda()
            tasks = agenda.enqueue_tasks(
                [AgendaTask("一", id="one"), AgendaTask("二", id="two")]
            )
            started = asyncio.Event()

            async def execute(task):
                started.set()
                await asyncio.sleep(60)
                return ToolReceipt(task.id, True)

            running = asyncio.create_task(agenda.run_all(execute))
            await started.wait()
            running.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await running
            self.assertTrue(all(task.status is TaskStatus.FAILED for task in tasks))
            self.assertTrue(all(task.error == "interrupted" for task in tasks))

        asyncio.run(partial_failure())
        asyncio.run(interruption())

    def test_router_cannot_cross_toolset(self) -> None:
        candidates = [
            FamilyCandidate("door_open", "door", ("打开车门",)),
            FamilyCandidate("door_lock", "door", ("锁车门",)),
            FamilyCandidate("window_open", "window", ("打开车窗",)),
        ]
        result = FamilyRouter().route("锁车门", "door_open", "door", candidates)
        self.assertEqual(result.tool_id, "door_lock")
        result = FamilyRouter().route("打开车窗", "door_open", "door", candidates)
        self.assertEqual(result.tool_id, "door_open")

    def test_param_compiler_types_and_danger_gate(self) -> None:
        schema = {
            "type": "object",
            "required": ["action", "temperature"],
            "properties": {
                "action": {"type": "string", "enum": ["on", "off"]},
                "temperature": {"type": "number", "minimum": 16, "maximum": 30},
            },
            "additionalProperties": False,
            "x-dangerous": True,
        }
        compiler = ParameterCompiler()
        gated = compiler.compile("打开并设为22度", {}, schema)
        self.assertTrue(gated.needs_clarification)
        accepted = compiler.compile("我确认打开并设为22度", {}, schema)
        self.assertEqual(accepted.arguments, {"action": "on", "temperature": 22.0})

    def test_schema_is_loaded_one_at_a_time_and_context_is_ephemeral(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "schemas").mkdir()
            (root / "schema_index.json").write_text(
                json.dumps({"schemas": {"a": "a.json", "b": "b.json"}}),
                encoding="utf-8",
            )
            for tool_id in ("a", "b"):
                (root / "schemas" / f"{tool_id}.json").write_text(
                    json.dumps({"tool_id": tool_id, "properties": {}}),
                    encoding="utf-8",
                )
            store = LazySchemaStore(root)
            schema = store.load("a")
            self.assertEqual(store.loaded_tool_id, "a")
            segments = ContextAssembler().assemble(
                system_prompt="system",
                conversation_history=[],
                current_input="input",
                task_plan=[],
                external_feedback=[],
                current_task_id="1",
                current_task_query="query",
                tool_id="a",
                tool_schema=schema,
            )
            self.assertIn("tool_schema", segments.current_task_prompt)
            store.release("a")
            self.assertIsNone(store.loaded_tool_id)
            next_segments = ContextAssembler().assemble(
                system_prompt="system",
                conversation_history=[],
                current_input="input",
                task_plan=[],
                external_feedback=[],
                current_task_id="2",
                current_task_query="chat",
            )
            self.assertNotIn("tool_schema", next_segments.current_task_prompt)


if __name__ == "__main__":
    unittest.main()

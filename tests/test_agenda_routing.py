from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agenda.engine import TaskAgenda, TaskStatus, ToolReceipt
from agenda.splitter import split_query
from context.assembler import ContextAssembler
from routing.family_router import FamilyCandidate, FamilyRouter
from routing.param_compiler import ParameterCompiler
from routing.schema_store import LazySchemaStore


class AgendaRoutingTests(unittest.TestCase):
    def test_split_and_serial_receipts(self) -> None:
        self.assertEqual(
            split_query("打开空调，然后把主驾温度调到二十二度；播放音乐"),
            ["打开空调", "把主驾温度调到二十二度", "播放音乐"],
        )

        async def run() -> None:
            agenda = TaskAgenda()
            tasks = agenda.enqueue_query("打开空调，然后播放音乐")
            active = 0

            async def execute(task):
                nonlocal active
                active += 1
                self.assertEqual(active, 1)
                await asyncio.sleep(0)
                active -= 1
                return ToolReceipt(task.id, True, {"ok": True})

            await asyncio.gather(agenda.run_all(execute), agenda.run_all(execute))
            self.assertTrue(all(task.status is TaskStatus.DONE for task in tasks))
            self.assertEqual([receipt.task_id for receipt in agenda.feedback], [t.id for t in tasks])

        asyncio.run(run())

    def test_dependency_failure_blocks_following_task(self) -> None:
        async def run() -> None:
            agenda = TaskAgenda()
            tasks = agenda.enqueue_query(
                "打开充电口，然后开始充电", sequential_dependencies=True
            )

            def fail(task):
                return ToolReceipt(task.id, False, error="hardware_error")

            await agenda.run_all(fail)
            self.assertEqual(tasks[0].status, TaskStatus.FAILED)
            self.assertEqual(tasks[1].status, TaskStatus.FAILED)
            self.assertEqual(tasks[1].error, "dependency_failed")

        asyncio.run(run())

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

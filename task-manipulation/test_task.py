from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call

from geometry import T_GOAL
from main import ManipulationTask


class BatchTest(IsolatedAsyncioTestCase):
    async def test_capture_cleanup_and_next_seed_after_policy_error(self):
        task = ManipulationTask("test")
        task.task = "push-t"
        task.reset = AsyncMock(return_value=T_GOAL)
        task.trigger = AsyncMock(side_effect=[RuntimeError("jammed"), None])
        task.eval = AsyncMock(return_value={"pass": True, "iou": 1.0})
        task.world = AsyncMock()
        task.world.do_command.side_effect = [{}, {"path": "failed"}, {}, {"path": "passed"}]

        result = await task.do_command({"command": "batch", "seed": 10, "n": 2, "capture": {"episode_id": "check"}})

        self.assertEqual(task.reset.await_args_list, [call(10), call(11)])
        self.assertEqual(result, {"scores": [
            {"pass": False, "error": {"type": "RuntimeError", "message": "jammed"}},
            {"pass": True, "iou": 1.0, "capture": {"path": "passed"}},
        ]})
        commands = [entry.args[0] for entry in task.world.do_command.await_args_list]
        self.assertEqual([commands[i]["episode_id"] for i in (0, 2)], ["check-000000", "check-000001"])
        self.assertEqual([commands[i]["outcome"] for i in (1, 3)], ["failure", "success"])

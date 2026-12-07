from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call

from main import ClutterPickTask, PropPose, Score


class ClutterBatchTest(IsolatedAsyncioTestCase):
    async def test_batch_records_errors_and_continues(self):
        task = ClutterPickTask("test")
        task.reset = AsyncMock(return_value=PropPose((0.30, 0.08, 0.01565), (1.0, 0.0, 0.0, 0.0)))
        task.trigger = AsyncMock(side_effect=[None, RuntimeError("missed"), None])
        task.eval = AsyncMock(side_effect=[
            Score(passed=True, distance=0.01, in_tray=True, settled=True),
            Score(passed=False, distance=0.22, in_tray=False, settled=True),
        ])

        result = await task.do_command({"command": "batch", "seed": 5, "n": 3})

        self.assertEqual(task.reset.await_args_list, [call(5), call(6), call(7)])
        self.assertEqual(result, {"scores": [
            {"pass": True, "distance": 0.01, "in_tray": True, "settled": True},
            {"pass": False, "error": {"type": "RuntimeError", "message": "missed"}},
            {"pass": False, "distance": 0.22, "in_tray": False, "settled": True},
        ]})

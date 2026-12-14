from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call

from main import ConnectorPlugTask, Score
from rj45 import MOUTH_Z, SEATED_TIP_Z, PropPose, Seating


class ConnectorBatchTest(IsolatedAsyncioTestCase):
    async def test_batch_records_errors_and_continues(self):
        task = ConnectorPlugTask("test")
        task.reset = AsyncMock(return_value=PropPose((0.30, 0.12, 0.028), (1.0, 0.0, 0.0, 0.0)))
        task.trigger = AsyncMock(side_effect=[None, RuntimeError("jammed"), None])
        depth = MOUTH_Z - SEATED_TIP_Z
        passing = Score(True, 0.0, True, True, Seating(0.0, depth, 0.0))
        failing = Score(False, 0.15, False, True, Seating(0.15, depth, 0.0))
        task.eval = AsyncMock(side_effect=[passing, failing])

        result = await task.do_command({"command": "batch", "seed": 1, "n": 3})

        self.assertEqual(task.reset.await_args_list, [call(1), call(2), call(3)])
        self.assertEqual(result, {"scores": [
            passing.to_dict(),
            {"pass": False, "error": {"type": "RuntimeError", "message": "jammed"}},
            failing.to_dict(),
        ]})

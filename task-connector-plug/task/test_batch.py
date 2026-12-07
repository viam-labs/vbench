from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call

from main import ConnectorPlugTask, PropPose, Score


class ConnectorBatchTest(IsolatedAsyncioTestCase):
    async def test_batch_records_errors_and_continues(self):
        task = ConnectorPlugTask("test")
        task.reset = AsyncMock(return_value=PropPose((0.30, 0.12, 0.028), (1.0, 0.0, 0.0, 0.0)))
        task.trigger = AsyncMock(side_effect=[None, RuntimeError("jammed"), None])
        task.eval = AsyncMock(side_effect=[
            Score(passed=True, distance=0.002, seated=True, settled=True),
            Score(passed=False, distance=0.15, seated=False, settled=True),
        ])

        result = await task.do_command({"command": "batch", "seed": 1, "n": 3})

        self.assertEqual(task.reset.await_args_list, [call(1), call(2), call(3)])
        self.assertEqual(result, {"scores": [
            {"pass": True, "distance": 0.002, "seated": True, "settled": True},
            {"pass": False, "error": {"type": "RuntimeError", "message": "jammed"}},
            {"pass": False, "distance": 0.15, "seated": False, "settled": True},
        ]})

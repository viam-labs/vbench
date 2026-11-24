from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from main import OmtsTask, Score


class BatchTest(IsolatedAsyncioTestCase):
    async def test_failed_pick_is_recorded_and_next_attempt_runs(self):
        task = OmtsTask("test")
        task.reset = AsyncMock()
        task.trigger = AsyncMock(side_effect=[None, RuntimeError("missed grasp"), None])
        task.eval = AsyncMock(side_effect=[
            Score(passed=True, distance=0.01, settled=True),
            Score(passed=False, distance=0.08, settled=True),
        ])

        result = await task.do_command({"command": "batch", "seed": 42, "n": 3})

        self.assertEqual(result, {"scores": [
            {"pass": True, "distance": 0.01, "settled": True},
            {"pass": False, "error": {"type": "RuntimeError", "message": "missed grasp"}},
            {"pass": False, "distance": 0.08, "settled": True},
        ]})

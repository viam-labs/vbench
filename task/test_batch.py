from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call

from main import OmtsTask, PropPose, Score


class BatchTest(IsolatedAsyncioTestCase):
    async def test_failed_pick_is_recorded_and_next_attempt_runs(self):
        task = OmtsTask("test")
        task.reset = AsyncMock(return_value=PropPose(position=(0.38, 0.02, 1.06), orientation_wxyz=(1, 0, 0, 0)))
        task.trigger = AsyncMock(side_effect=[None, RuntimeError("missed grasp"), None])
        task.eval = AsyncMock(side_effect=[
            Score(passed=True, distance=0.01, settled=True),
            Score(passed=False, distance=0.08, settled=True),
        ])

        result = await task.do_command({"command": "batch", "seed": 42, "n": 3})

        self.assertEqual(task.reset.await_args_list, [call(42), call(43), call(44)])
        self.assertEqual(result, {"scores": [
            {"pass": True, "distance": 0.01, "settled": True},
            {"pass": False, "error": {"type": "RuntimeError", "message": "missed grasp"}},
            {"pass": False, "distance": 0.08, "settled": True},
        ]})

    async def test_batch_capture_starts_and_stops_episodes_including_failures(self):
        task = OmtsTask("test")
        task.world = AsyncMock()
        task.world.do_command = AsyncMock(side_effect=[
            {"ok": True},
            {"path": "runs/ep/000000", "upload": {"file_id": "f1"}},
            {"ok": True},
            {"path": "runs/ep/000001", "upload": {"file_id": "f2"}},
        ])
        task.reset = AsyncMock(return_value=PropPose(position=(0.38, 0.02, 1.06), orientation_wxyz=(1, 0, 0, 0)))
        task.trigger = AsyncMock(side_effect=[None, RuntimeError("dropped")])
        task.eval = AsyncMock(return_value=Score(passed=True, distance=0.005, settled=True))

        result = await task.do_command({
            "command": "batch",
            "seed": 10,
            "n": 2,
            "capture": {
                "output_dir": "runs/ep",
                "upload": {"dataset_id": "ds-123", "tags": ["bench"]},
            },
        })

        self.assertEqual(result, {"scores": [
            {
                "pass": True,
                "distance": 0.005,
                "settled": True,
                "capture": {"path": "runs/ep/000000", "upload": {"file_id": "f1"}},
            },
            {"pass": False, "error": {"type": "RuntimeError", "message": "dropped"}},
        ]})
        stop_outcomes = [
            c.args[0]["outcome"]
            for c in task.world.do_command.await_args_list
            if c.args[0].get("command") == "stop_episode"
        ]
        self.assertEqual(stop_outcomes, ["success", "failure"])

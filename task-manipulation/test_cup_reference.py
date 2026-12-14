import asyncio
import math
import unittest
from unittest.mock import AsyncMock

from geometry import CUP_BASE, CUPS, Pose, spawn, yaw_pose
from reference import CupDropped, ManipulationReference, raised


class CupRecoveryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.policy = ManipulationReference("pick")
        self.poses = spawn("stacking-cups", 0)
        self.policy.pose = AsyncMock(side_effect=self.poses.__getitem__)
        self.visits = []

    async def place(self, index, upper, lower):
        self.visits.append((index, upper))
        self.poses[CUPS[index]] = Pose(raised(lower.position, CUP_BASE), upper.orientation)

    async def test_first_attempt(self):
        self.policy._place_cup = self.place
        await self.policy.cups()
        self.assertEqual([index for index, _ in self.visits], [1, 2])

    async def test_settling_allows_temporary_receiver_displacement(self):
        async def place(index, upper, lower):
            await self.place(index, upper, lower)
            if index != 2:
                return
            center = self.poses[CUPS[1]]
            x, y, z = center.position
            off_center = Pose((x + 0.004, y, z), center.orientation)
            readings = iter((off_center, off_center))
            self.policy.pose.side_effect = lambda name: (
                next(readings, center) if name == CUPS[1] else self.poses[name]
            )

        self.policy._place_cup = place
        await self.policy.cups()
        self.assertEqual([index for index, _ in self.visits], [1, 2])

    async def test_alignment_corrects_measured_offset_before_descent(self):
        receiver = yaw_pose((0.30, 0.0, 0.009), 0)
        self.poses[CUPS[1]] = receiver
        picks = []

        async def carry(name, stage, target, theta, grip):
            picks.append(target)
            self.poses[name] = yaw_pose((target[0] + 0.002, target[1], 0.071), 0)

        self.policy._carry = carry
        self.policy._tcp = AsyncMock(return_value=(0.30, 0, 0.1))
        release = await self.policy._align_cup(2, (0.30, 0, 0.05), 0.009, (0, 0, 0), 0, (0, 0, 0))
        self.assertEqual(len(picks), 2)
        self.assertAlmostEqual(release[0], 0.2982)
        self.assertLess(release[2], picks[-1][2])

    async def test_attempt_limit_per_cup(self):
        async def fail(index, upper, lower):
            if index == 1:
                return await self.place(index, upper, lower)
            self.visits.append((index, upper))
            raise CupDropped("no lift")
        self.policy._place_cup = fail
        with self.assertRaisesRegex(RuntimeError, "cup_small: three attempts"):
            await self.policy.cups()
        self.assertEqual([index for index, _ in self.visits], [1, 2, 2, 2])

    async def test_drop_cancels_motion_before_replanning(self):
        dropped = yaw_pose((0.29, 0.04, 0), math.pi / 3)
        events = []

        async def transport(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                events.append("cancelled")

        async def stop():
            events.append("stopped")
            self.poses[CUPS[1]] = dropped

        async def transfer(index, upper, lower):
            if not events:
                await self.policy._carry(CUPS[1], "transport cup", (0.32, 0, 0.12), 0, (0, -0.051, -0.047))
            self.assertEqual(events, ["cancelled", "stopped"])
            await self.place(index, upper, lower)

        self.policy.move = transport
        self.policy.arm = AsyncMock()
        self.policy.arm.stop.side_effect = stop
        self.policy.arm.is_moving.return_value = False
        self.policy._tcp = AsyncMock(return_value=(0.25, 0.118, 0.12))
        self.policy._place_cup = transfer
        await asyncio.wait_for(self.policy.cups(), timeout=2)
        self.assertEqual(self.visits[0], (1, dropped))

    async def test_planner_failure_does_not_retry(self):
        self.policy._place_cup = AsyncMock(side_effect=RuntimeError("IK failed"))
        with self.assertRaisesRegex(RuntimeError, "IK failed"):
            await self.policy.cups()
        self.policy._place_cup.assert_awaited_once()

    async def test_tipped_cup_is_not_regrasped(self):
        async def topple(index, upper, lower):
            self.poses[CUPS[index]] = Pose(upper.position, (0, 1, 0, 0))
            raise CupDropped("tipped")
        self.policy._place_cup = AsyncMock(side_effect=topple)
        with self.assertRaisesRegex(RuntimeError, "unsafe to regrasp"):
            await self.policy.cups()
        self.policy._place_cup.assert_awaited_once()

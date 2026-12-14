import math
import unittest

from geometry import (
    BLOCK, CUP_BASE, CUP_BASE_XY, CUPS, DRAWER, DRAWER_BLOCK_SIZE, DRAWER_CLOSED, DRAWER_FLOOR,
    DRAWER_TRAVEL, T_BLOCK, T_GOAL, Pose, Progress, score, spawn, t_overlap, yaw_pose,
)


class DrawerScoringTest(unittest.TestCase):
    def test_end_pose_alone_does_not_pass(self):
        x, y, z = DRAWER_CLOSED
        block_z = z + DRAWER_FLOOR + DRAWER_BLOCK_SIZE / 2
        drawer_open = Pose((x, y + DRAWER_TRAVEL, z))
        block_out = Pose((0.25, 0.20, 0.013))
        block_in_open = Pose((x, y + DRAWER_TRAVEL, block_z))
        finish = {DRAWER: Pose(DRAWER_CLOSED), BLOCK: Pose((x, y, block_z))}
        progress = Progress()
        self.assertFalse(score("drawer-open-place-close", finish, True, progress)["pass"])
        progress.observe_drawer(drawer_open, block_in_open)  # Observed already loaded.
        self.assertFalse(score("drawer-open-place-close", finish, True, progress)["pass"])
        progress.observe_drawer(drawer_open, block_out)
        self.assertFalse(score("drawer-open-place-close", finish, True, progress)["pass"])
        progress.observe_drawer(drawer_open, block_in_open)
        self.assertFalse(score("drawer-open-place-close", {DRAWER: drawer_open, BLOCK: block_in_open}, True, progress)["pass"])
        self.assertFalse(score("drawer-open-place-close", finish, False, progress)["pass"])
        self.assertTrue(score("drawer-open-place-close", finish, True, progress)["pass"])
        finish[BLOCK] = Pose((x + 0.048, y, block_z))  # Center in cavity, but block crosses the wall.
        self.assertFalse(score("drawer-open-place-close", finish, True, progress)["pass"])


class PushTScoringTest(unittest.TestCase):
    def test_overlapping_center_is_not_enough(self):
        x, y, z = T_GOAL.position
        progress = Progress()
        self.assertAlmostEqual(t_overlap(T_GOAL), 1)
        self.assertAlmostEqual(t_overlap(Pose((x + 0.2, y, z))), 0)
        for pose in (yaw_pose((x, y, z), math.pi), Pose((x + 0.024, y, z)), Pose((x, y, z + 0.02))):
            with self.subTest(pose=pose):
                self.assertFalse(score("push-t", {T_BLOCK: pose}, True, progress)["pass"])
        goal = {T_BLOCK: Pose((x + 0.001, y, z))}
        self.assertTrue(score("push-t", goal, True, progress)["pass"])
        progress.observe_t(Pose((x, y, z + 0.025)))
        self.assertFalse(score("push-t", goal, True, progress)["pass"])


class CupScoringTest(unittest.TestCase):
    def test_wrong_order_and_hovering_do_not_pass(self):
        x, y = CUP_BASE_XY
        poses = {cup: Pose((x, y, i * CUP_BASE)) for i, cup in enumerate(CUPS)}
        progress = Progress()
        self.assertTrue(score("stacking-cups", poses, True, progress)["pass"])
        self.assertFalse(score("stacking-cups", poses, False, progress)["pass"])
        self.assertFalse(score("stacking-cups", {**poses, CUPS[2]: Pose((x, y, 3 * CUP_BASE))}, True, progress)["pass"])
        self.assertFalse(score("stacking-cups", {**poses, CUPS[2]: Pose((x, y, 2 * CUP_BASE), (0, 1, 0, 0))}, True, progress)["pass"])
        poses[CUPS[1]], poses[CUPS[2]] = poses[CUPS[2]], poses[CUPS[1]]
        self.assertFalse(score("stacking-cups", poses, True, progress)["pass"])

    def test_seeded_resets_are_reproducible_unsolved(self):
        for name in ("drawer-open-place-close", "push-t", "stacking-cups"):
            with self.subTest(name=name):
                first = spawn(name, 7)
                self.assertEqual(first, spawn(name, 7))
                self.assertNotEqual(first, spawn(name, 8))
                self.assertFalse(score(name, first, True, Progress())["pass"])

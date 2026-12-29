"""Offline checks on the Franka/Robotiq 3-Red-Solo-Cup stacking geometry and order-invariant scorer."""
from __future__ import annotations

import json
import math
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare_cups import (
    CUPS,
    SOLO_BASE_R,
    SOLO_FLARE,
    SOLO_HEIGHT,
    SOLO_SHELF_Z,
    SOLO_WALL,
    generate,
)


def load_scorer(bundle: Path) -> SimpleNamespace:
    return SimpleNamespace(**runpy.run_path(str(bundle / "scorer/geometry.py")))


class CupsVariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bundle = Path(cls.tmp.name) / "bundle"
        generate(cls.bundle, Path("/sim/cups"), Path("/sim/isaac/run.sh"), Path("/sim/robot.usd"))
        cls.geometry = load_scorer(cls.bundle)
        cls.machine = json.loads((cls.bundle / "machine.json").read_text())

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_solo_cup_dimensions_fit_robotiq_and_cannot_tip_or_wedge(self) -> None:
        outer_rim_diam = 2 * (SOLO_BASE_R + SOLO_FLARE)
        inner_mouth_diam = 2 * (SOLO_BASE_R + SOLO_FLARE - SOLO_WALL)
        self.assertLess(outer_rim_diam, 0.080)  # fits inside 85 mm Robotiq open jaw
        # Diagonal exceeds inner mouth diameter so an upper cup cannot tip sideways.
        diag = math.hypot(2 * SOLO_BASE_R, SOLO_HEIGHT)
        self.assertGreater(diag, inner_mouth_diam + 0.020)
        # At z = SOLO_SHELF_Z, lower inner cone radius clears upper outer base radius by > 1.5 mm.
        inner_at_shelf = SOLO_BASE_R + SOLO_FLARE * (SOLO_SHELF_Z / SOLO_HEIGHT) - SOLO_WALL
        self.assertGreater(inner_at_shelf - SOLO_BASE_R, 0.0015)

    def test_spawn_regions_stay_well_separated(self) -> None:
        g = self.geometry
        rim_r = SOLO_BASE_R + SOLO_FLARE
        for seed in range(25):
            poses = g.spawn("stacking-cups", seed)
            for i in range(len(CUPS)):
                for j in range(i + 1, len(CUPS)):
                    p_i = poses[CUPS[i]].position[:2]
                    p_j = poses[CUPS[j]].position[:2]
                    self.assertGreater(math.dist(p_i, p_j) - 2 * rim_r, 0.035)

    def test_permutation_invariant_scorer_accepts_any_stack_order(self) -> None:
        g = self.geometry
        progress = g.Progress()
        # Stack in reverse order: cup_small on bottom, cup_large in middle, cup_medium on top.
        poses = {
            "cup_small": g.Pose((0.35, -0.05, 0.0)),
            "cup_large": g.Pose((0.352, -0.048, SOLO_SHELF_Z)),
            "cup_medium": g.Pose((0.349, -0.051, 2 * SOLO_SHELF_Z)),
        }
        res = g.score("stacking-cups", poses, True, progress)
        self.assertTrue(res["pass"])
        self.assertTrue(res["two_stacked"] and res["three_stacked"])

        # Two cups stacked and one still on table reports two_stacked=True, pass=False.
        poses_two = {
            "cup_small": g.Pose((0.35, -0.05, 0.0)),
            "cup_large": g.Pose((0.352, -0.048, SOLO_SHELF_Z)),
            "cup_medium": g.Pose((0.42, 0.02, 0.0)),
        }
        res_two = g.score("stacking-cups", poses_two, True, progress)
        self.assertFalse(res_two["pass"])
        self.assertTrue(res_two["two_stacked"])
        self.assertFalse(res_two["three_stacked"])


if __name__ == "__main__":
    unittest.main()

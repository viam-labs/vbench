"""Offline checks on the Franka/Robotiq push-t and connector-plug bundles and partial-success scorers."""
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
import prepare_plug
import prepare_pusht


class PushTAndPlugVariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.pusht = root / "pusht"
        cls.plug = root / "plug"
        prepare_pusht.generate(cls.pusht, Path("/sim/pusht"), Path("/sim/isaac/run.sh"), Path("/sim/robot.usd"))
        prepare_plug.generate(cls.plug, Path("/sim/plug"), Path("/sim/isaac/run.sh"), Path("/sim/robot.usd"))
        cls.pusht_geom = SimpleNamespace(**runpy.run_path(str(cls.pusht / "scorer/geometry.py")))
        cls.plug_geom = SimpleNamespace(**runpy.run_path(str(cls.plug / "scorer/rj45.py")))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_pusht_partial_and_full_scoring_and_timeout(self) -> None:
        g = self.pusht_geom
        progress = g.Progress()
        # Exact goal pose passes.
        full = g.score("push-t", {"t_block": g.T_GOAL}, True, progress)
        self.assertTrue(full["pass"])
        self.assertTrue(full["moved"] and full["halfway"])
        self.assertAlmostEqual(full["iou"], 1.0, places=3)

        # Partial push half-aligned reports moved + closer_to_goal + halfway while pass=False.
        partial_pose = g.yaw_pose((0.32, -0.04, g.T_THICKNESS / 2), 0.25)
        part = g.score("push-t", {"t_block": partial_pose}, True, progress)
        self.assertFalse(part["pass"])
        self.assertTrue(part["moved"] and part["closer_to_goal"] and part["halfway"])
        self.assertGreater(part["iou"], 0.15)
        self.assertGreater(part["progress_fraction"], 0.50)

        # Main scorer wraps evaluate() in an explicit asyncio.timeout.
        main_src = (self.pusht / "scorer/main.py").read_text()
        self.assertIn("asyncio.timeout(15.0)", main_src)

    def test_plug_scorer_seating_and_partial_metrics(self) -> None:
        r = self.plug_geom
        socket = r.PropPose(r.SOCKET_POSITION)
        # Seated pose satisfies seating().seated.
        fit = r.seating(r.seated_pose(socket), socket)
        self.assertTrue(fit.seated)

        # Spawn pose is unseated with ~26 cm port distance.
        sp = r.spawn(0)
        unseated = r.seating(sp, socket)
        self.assertFalse(unseated.seated)
        self.assertGreater(math.dist(sp.in_world(r.TIP), socket.in_world((0.0, 0.0, r.MOUTH_Z))), 0.20)

        # Local scorer defines explicit eval & reset timeouts and partial progress flags.
        main_src = (self.plug / "scorer/main.py").read_text()
        for token in ("EVAL_TIMEOUT_S = 15.0", "RESET_TIMEOUT_S = 20.0", "touched_or_moved", "lifted", "near_port", "progress_fraction"):
            self.assertIn(token, main_src)

        machine = json.loads((self.plug / "machine.json").read_text())
        names = {c["name"] for c in machine["components"]}
        self.assertEqual(names, {"sim-world", "arm", "gripper", "scene-cam", "wrist-cam", "task", "floor-obstacle"})


if __name__ == "__main__":
    unittest.main()

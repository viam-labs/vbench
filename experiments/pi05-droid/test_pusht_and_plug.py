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
import oracle
import prepare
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

    def test_franka_jacobian_and_clutter_target_root(self) -> None:
        q0 = list(oracle.HOME_JOINTS)
        jac, p0, orient0 = oracle.franka_tcp_jacobian(q0)
        # Home pose TCP should point straight down (+Z -> -Z in world) in front of base (-0.18, 0, 0).
        down = oracle._rot(orient0, (0.0, 0.0, 1.0))
        self.assertAlmostEqual(down[2], -1.0, places=3)
        self.assertGreater(p0[0], 0.10)

        # Finite-difference check on linear rows of the 6x7 Jacobian.
        eps = 1e-6
        for k in range(7):
            qp = list(q0)
            qp[k] += eps
            _, pp, _ = oracle.franka_tcp_jacobian(qp)
            for r in range(3):
                self.assertAlmostEqual((pp[r] - p0[r]) / eps, jac[r][k], places=4)

        dq = oracle.damped_step(jac, (0.002, -0.001, -0.003, 0.0, 0.0, 0.01))
        self.assertEqual(len(dq), 7)

        meta = json.loads((oracle.ROOT / "meta.json").read_text())
        self.assertEqual(meta["module_id"], "benchmarks:pi05-droid")
        self.assertEqual(meta["visibility"], "public")
        self.assertEqual(meta["models"][0]["model"], "benchmarks:pi05-droid:policy")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "clutter"
            prepare.prepare(
                out,
                Path("/sim/isaac/run.sh"),
                Path("/sim/robot.usd"),
                target_root=Path("/sim/clutter"),
                clutter=True,
            )
            cfg = json.loads((out / "machine.json").read_text())
            self.assertTrue(any(s["api"] == "rdk:service:shell" for s in cfg.get("services", [])))
            self.assertIn("@/sim/robot.usd@", (out / "assets/robot-parallel-grip.usda").read_text())


if __name__ == "__main__":
    unittest.main()

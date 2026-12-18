"""Offline checks for the enlarged drawer bundle and scoring contract."""
import json
import math
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

from prepare_drawer import CABINET, JITTER, generate, tray_boxes


class DrawerVariantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="drawer variant ")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        config = generate(cls.root, cls.root, Path("/sim/isaac/run-sdk.sh"), Path("/sim/scene/robot.usd"))
        cls.config = json.loads(config.read_text())
        cls.components = {c["name"]: c for c in cls.config["components"]}
        cls.props = {p["name"]: p for p in cls.components["sim-world"]["attributes"]["props"]}
        cls.geo = SimpleNamespace(**runpy.run_path(str(cls.root / "scorer/geometry.py")))
        cls.runner_geo = SimpleNamespace(**runpy.run_path(str(cls.root / "geometry.py")))
        cls.task = "drawer-open-place-close"

    def test_close_with_a_50_mm_block_under_the_top(self):
        g = self.geo
        top = CABINET[0]
        top_underside = top.center[2] - top.size[2] / 2
        floor = self.props[g.DRAWER]["position"][2] + tray_boxes()[0].size[2] / 2
        size = self.props[g.BLOCK]["size"]
        self.assertEqual(size, 0.050)
        self.assertAlmostEqual(top_underside - floor - size, 0.030)
        self.assertLess(size / math.sqrt(2), min(g.DRAWER_INNER))
        rest = g.Pose((*g.DRAWER_CLOSED[:2], floor + size / 2))
        self.assertTrue(g.contained(g.Pose(g.DRAWER_CLOSED), rest))
        # At this offset a 26 mm cube would be accepted, but a 50 mm cube
        # would intrude into the wall at 45 degrees yaw.
        at_wall = g.yaw_pose((rest.position[0] + 0.077, *rest.position[1:]), math.pi / 4)
        self.assertFalse(g.contained(g.Pose(g.DRAWER_CLOSED), at_wall))

    def test_reset_region_clears_tray_and_handle_at_every_extension(self):
        g = self.geo
        spawn = self.props[g.BLOCK]["position"]
        cx, cy, _ = self.props[g.DRAWER]["position"]
        size = self.props[g.BLOCK]["size"]
        radius = size / math.sqrt(2)  # conservative across any cube yaw
        margin = radius + JITTER
        bx, by, _ = spawn
        # Test the complete spawn rectangle against each swept tray part, and
        # also against the fixed cabinet. No particular RNG draw is required.
        for parts, (px, py), travel in ((tray_boxes(), (cx, cy), g.DRAWER_TRAVEL), (CABINET, (0, 0), 0)):
            for box in parts:
                x, y, _ = box.center
                dx, dy, _ = box.size
                sweep_x = (px + x - dx / 2, px + x + dx / 2)
                sweep_y = (py + y - dy / 2, py + y + dy / 2 + travel)
                self.assertTrue(bx + margin < sweep_x[0] or bx - margin > sweep_x[1]
                                or by + margin < sweep_y[0] or by - margin > sweep_y[1], box.name)
        for seed in range(32):
            scorer = g.spawn(self.task, seed)
            self.assertEqual(scorer[g.DRAWER].position, (cx, cy, 0.050))
            x, y, z = scorer[g.BLOCK].position
            self.assertLessEqual(max(abs(x - bx), abs(y - by)), JITTER)
            self.assertAlmostEqual(z, size / 2)
            self.assertEqual({k: v.position for k, v in scorer.items()},
                             {k: v.position for k, v in self.runner_geo.spawn(self.task, seed).items()})

    def test_scoring_requires_open_empty_then_place_while_open_then_close_settled(self):
        g = self.geo
        x, y, z = g.DRAWER_CLOSED
        closed = g.Pose((x, y, z))
        open_drawer = g.Pose((x, y + 0.275, z))
        inside_closed = g.Pose((x, y, z + g.DRAWER_FLOOR + g.DRAWER_BLOCK_SIZE / 2))
        inside_open = g.Pose((x, open_drawer.position[1], inside_closed.position[2]))
        outside = g.spawn(self.task, 0)[g.BLOCK]
        progress = g.Progress()

        def passed(drawer=closed, block=inside_closed, settled=True):
            return g.score(self.task, {g.DRAWER: drawer, g.BLOCK: block}, settled, progress)["pass"]

        progress.observe_drawer(open_drawer, inside_open)
        self.assertFalse(progress.placed_while_open)  # starting full and already open does not record open-then-place
        progress.observe_drawer(g.Pose((x, y + 0.060, z)), outside)
        self.assertFalse(progress.opened)  # partial crack narrower than the block does not count
        progress.observe_drawer(open_drawer, outside)
        self.assertTrue(progress.opened)
        self.assertFalse(progress.placed_while_open)
        progress.observe_drawer(open_drawer, inside_open)
        self.assertTrue(progress.placed_while_open)
        self.assertFalse(passed(open_drawer, inside_open))
        self.assertFalse(passed(settled=False))
        self.assertFalse(passed(block=outside))
        rolled_closed = g.Pose(inside_closed.position, (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0))
        self.assertTrue(passed(block=rolled_closed))
        self.assertTrue(passed())

    def test_cabinet_planner_boxes_are_centered_on_the_world_colliders(self):
        obstacles = [c for c in self.config["components"] if c["name"].startswith("cabinet-")]
        self.assertEqual(len(obstacles), 4)
        for component, physical in zip(obstacles, CABINET, strict=True):
            self.assertEqual(component["frame"]["parent"], "world")
            shape, = component["attributes"]["geometries"]
            for axis, center, size in zip("xyz", physical.center, physical.size, strict=True):
                self.assertAlmostEqual(component["frame"]["translation"][axis] / 1000, center)
                self.assertAlmostEqual(shape[axis] / 1000, size)

    def test_staged_paths_resolve_from_outside_the_source_tree(self):
        g = self.geo
        world = self.components["sim-world"]["attributes"]
        urdf = urlparse(self.components["arm"]["attributes"]["kinematics_url"])
        paths = (Path(world["usd_stage"]), Path(self.props[g.DRAWER]["usd_path"]), Path(unquote(urdf.path)))
        for path in paths:
            self.assertTrue(path.is_relative_to(self.root / "assets"))
            self.assertTrue(path.is_file())
        module = next(m for m in self.config["modules"] if m["name"] == "manipulation-tasks-local")
        self.assertTrue(os.access(module["executable_path"], os.X_OK))


if __name__ == "__main__":
    unittest.main()

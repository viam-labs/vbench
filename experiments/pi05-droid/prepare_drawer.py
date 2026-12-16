#!/usr/bin/env python3
"""Stage the enlarged Franka/Robotiq drawer and its local scorer, without Isaac or network access."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# The stable drawer used manipulation-tasks 0.1.0; pin its matching sources.
SCORER_REV = "62dc34867b9f4c17850fa8c7b176a1f110975235"
SCORER_FILES = ("geometry.py", "reference.py", "main.py", "pyproject.toml", "uv.lock", "run.sh")

Point = tuple[float, float, float]
CLOSED = (0.32, -0.10, 0.050)
TRAVEL = 0.290
OPEN_MIN = 0.240
HANDLE = (0.0, 0.200, 0.134)  # tray-local center of the pinchable knob
INNER = (0.102, 0.102)  # tray-local half-extents
FLOOR = 0.008  # floor top in tray-local Z
BLOCK_SIZE = 0.050
BLOCK_XY = (0.105, 0.195)
JITTER = 0.018
SLATE = (0.28, 0.42, 0.55)
METAL = (0.54, 0.63, 0.68)
GOLD = (0.94, 0.58, 0.12)


@dataclass(frozen=True)
class Box:
    name: str
    center: Point
    size: Point
    color: Point

    def usda(self) -> str:
        return f'''    def Cube "{self.name}" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI"])
    {{
        double size = 1
        double3 xformOp:translate = {vec(self.center)}
        double3 xformOp:scale = {vec(self.size)}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        color3f[] primvars:displayColor = [{vec(self.color)}]
        float physxCollision:contactOffset = 0.001
        float physxCollision:restOffset = 0
    }}
'''

    def obstacle(self) -> dict:
        def mm(values: Point) -> dict:
            return dict(zip("xyz", (round(v * 1000, 6) for v in values), strict=True))

        name = self.name.replace("_", "-")
        return {
            "name": f"{name}-obstacle",
            "api": "rdk:component:generic",
            "model": "viam:obstacle-pack:obstacle",
            "attributes": {"geometries": [{"label": name, "type": "box", **mm(self.size)}]},
            "frame": {"parent": "world", "translation": mm(self.center)},
        }


def vec(values: Point) -> str:
    return "(" + ", ".join(f"{v:.9g}" for v in values) + ")"


BENCH = Box("bench", (0.2, 0, -0.025), (1.2, 1.2, 0.05), (0.26, 0.29, 0.33))
X, Y, _ = CLOSED
CABINET = (
    Box("cabinet_top", (X, Y, 0.150), (0.306, 0.246, 0.024), SLATE),
    Box("cabinet_side0", (X - 0.138, Y, 0.070), (0.030, 0.246, 0.140), SLATE),
    Box("cabinet_side1", (X + 0.138, Y, 0.070), (0.030, 0.246, 0.140), SLATE),
    Box("cabinet_back", (X, Y - 0.132, 0.064), (0.278, 0.020, 0.128), SLATE),
)


def tray_boxes() -> tuple[Box, ...]:
    ix, iy = INNER
    wall = 0.012
    ox, oy = ix + wall, iy + wall
    hx, hy, hz = HANDLE
    return (
        Box("floor", (0, 0, 0), (2 * ox, 2 * oy, 2 * FLOOR), METAL),
        *(Box(f"wall_x{i}", (side * (ix + wall / 2), 0, 0.040), (wall, 2 * oy, 0.064), METAL)
          for i, side in enumerate((-1, 1))),
        *(Box(f"wall_y{i}", (0, side * (iy + wall / 2), 0.040), (2 * ix, wall, 0.064), METAL)
          for i, side in enumerate((-1, 1))),
        Box("handle_bridge", (hx, (hy + oy) / 2, 0.056), (0.038, hy - oy + 0.008, 0.026), METAL),
        Box("handle_pedestal", (hx, hy, (hz + 0.044) / 2), (0.032, 0.026, hz - 0.044), METAL),
        Box("handle", HANDLE, (0.060, 0.032, 0.050), GOLD),
    )


def asset(prim: str, body: str, *, mass: float | None = None) -> str:
    schemas = ''
    if mass is not None:
        schemas = ' (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])'
        body = f"    float physics:mass = {mass}\n" + body
    return f'''#usda 1.0
(
    defaultPrim = "{prim}"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "{prim}"{schemas}
{{
{body}}}
'''


def write_assets(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tray = "".join(box.usda() for box in tray_boxes())
    (out / "drawer_tray.usda").write_text(asset("Drawer", tray, mass=0.12))
    world = "".join(box.usda() for box in (BENCH, *CABINET))
    joint = f'''    def PhysicsPrismaticJoint "drawer_slide"
    {{
        rel physics:body1 = </World/drawer_tray>
        uniform token physics:axis = "Y"
        point3f physics:localPos0 = {vec(CLOSED)}
        point3f physics:localPos1 = (0, 0, 0)
        float physics:lowerLimit = 0
        float physics:upperLimit = {TRAVEL}
    }}
'''
    (out / "workcell.usda").write_text(asset("World", world + joint))
    shutil.copyfile(HERE / "assets/robot.urdf", out / "robot.urdf")


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Expected one match in the pinned source for {old!r}")
    return source.replace(old, new, 1)


def scorer_geometry(source: str) -> str:
    # The stock predicate, progress watcher, timing and closed/settled tolerances
    # stay untouched. Only the geometry and seeded reset region change.
    values = {
        "DRAWER_CLOSED": CLOSED, "DRAWER_TRAVEL": TRAVEL, "DRAWER_OPEN_MIN": OPEN_MIN,
        "DRAWER_HANDLE": HANDLE, "DRAWER_FLOOR": FLOOR, "DRAWER_INNER": INNER,
        "DRAWER_BLOCK_SIZE": BLOCK_SIZE,
    }
    for key, value in values.items():
        source, count = re.subn(rf"^{key} = [^\n]+", f"{key} = {value!r}", source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Expected one definition of {key} in the pinned source")
    return replace_once(source, "jitter(0.26, 0.195, DRAWER_BLOCK_SIZE / 2, 0.018)",
                        f"jitter({BLOCK_XY[0]}, {BLOCK_XY[1]}, DRAWER_BLOCK_SIZE / 2, {JITTER})")


def scorer_reference(source: str) -> str:
    # These helpers are only used by the drawer. With a down-pointing TCP,
    # theta=90 aligns the Robotiq's local Y closing direction with world X.
    start = source.index("    async def grasp(")
    end = source.index("    async def _tcp(", start)
    drawer = source[start:end]
    drawer = re.sub(r"(await self\.move\([^\n]+)\)$", r"\1, theta=90)", drawer, flags=re.MULTILINE)
    drawer = replace_once(drawer, """        # Keep the TCP above the 81 mm cabinet top. Even the distal 10 mm
        # of the pads straddle the handle (top 104.5 mm) at this height.""",
                          "        # Keep the TCP above the 162 mm cabinet top during the slide.")
    drawer = replace_once(drawer, """        # Overlap the upper face while keeping the finger bases clear of it.
        tcp = (bx, by, bz + 0.009 - PAD_ABOVE_TCP)""",
                          """        # Center the Robotiq pads on the 50 mm block, clear of the bench.
        tcp = (bx, by, bz - 0.007)""")
    return source[:start] + drawer + source[end:]


def write_scorer(out: Path) -> None:
    scorer = out / "scorer"
    scorer.mkdir(parents=True, exist_ok=True)
    for name in SCORER_FILES:
        pinned = subprocess.check_output(
            ["git", "show", f"{SCORER_REV}:task-manipulation/{name}"], cwd=REPO,
        )
        if name == "geometry.py":
            pinned = scorer_geometry(pinned.decode()).encode()
            # The existing drawer rollout imports its sibling geometry to check
            # reset poses; both callers must see exactly the same geometry.
            (out / name).write_bytes(pinned)
        elif name == "reference.py":
            pinned = scorer_reference(pinned.decode()).encode()
        (scorer / name).write_bytes(pinned)
    (scorer / "run.sh").chmod(0o755)


def generate(out: Path, target: Path, isaac_exe: Path, robot_usd: Path) -> Path:
    if not all(p.is_absolute() for p in (target, isaac_exe, robot_usd)):
        raise ValueError("target root, Isaac entrypoint and robot USD must be absolute simulator-side paths")
    write_assets(out / "assets")
    write_scorer(out)
    assets = target / "assets"
    config = json.loads((HERE / "drawer-stable-base.json").read_text())
    components = {c["name"]: c["attributes"] for c in config["components"]}
    world = components["sim-world"]
    world["usd_stage"] = str(assets / "workcell.usda")
    props = {prop["name"]: prop for prop in world["props"]}
    props["drawer_tray"].update(position=CLOSED, usd_path=str(assets / "drawer_tray.usda"))
    props["drawer_block"].update(position=(*BLOCK_XY, BLOCK_SIZE / 2), size=BLOCK_SIZE)
    components["arm"].update(usd_path=str(robot_usd), kinematics_url=(assets / "robot.urdf").as_uri())
    components["scene-cam"]["target"] = [0.27, 0.08, 0.072]
    config["components"].extend(box.obstacle() for box in CABINET)
    modules = {m["name"]: m for m in config["modules"]}
    modules["viam-labs_isaac-sim"]["executable_path"] = str(isaac_exe)
    modules["manipulation-tasks-local"]["executable_path"] = str(target / "scorer/run.sh")
    path = out / "machine.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Local directory to receive the bundle")
    parser.add_argument("--target-root", type=Path, help="Absolute simulator path for the bundle (default: local output path)")
    parser.add_argument("--isaac-exe", required=True, type=Path, help="Simulator-side Isaac module entrypoint")
    parser.add_argument("--robot-usd", required=True, type=Path, help="Simulator-side pinned Franka/Robotiq USD")
    args = parser.parse_args()
    if any(path is not None and not path.is_absolute() for path in (args.target_root, args.isaac_exe, args.robot_usd)):
        parser.error("target root, Isaac entrypoint and robot USD must be absolute simulator-side paths")
    print(generate(args.output.resolve(), args.target_root or args.output.resolve(), args.isaac_exe, args.robot_usd))


if __name__ == "__main__":
    main()

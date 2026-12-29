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

from prepare import PARALLEL_GRIP_USDA

Point = tuple[float, float, float]
CLOSED = (0.32, -0.10, 0.050)
TRAVEL = 0.285
OPEN_MIN = 0.085
HANDLE = (0.0, 0.195, 0.052)  # tray-local center of the front horizontal D-pull bar
INNER = (0.102, 0.102)  # tray-local half-extents
FLOOR = 0.008  # floor top in tray-local Z
BLOCK_SIZE = 0.050
BLOCK_XY = (0.51, 0.08)
JITTER = 0.018
SLATE = (0.28, 0.40, 0.52)
METAL = (0.72, 0.74, 0.76)
FACE = (0.86, 0.85, 0.82)
GOLD = (0.92, 0.52, 0.10)


@dataclass(frozen=True)
class Box:
    name: str
    center: Point
    size: Point
    color: Point
    visible: bool = True

    def usda(self) -> str:
        vis = "" if self.visible else '\n        token visibility = "invisible"'
        return f'''    def Cube "{self.name}" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI"])
    {{
        double size = 1
        double3 xformOp:translate = {vec(self.center)}
        double3 xformOp:scale = {vec(self.size)}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        color3f[] primvars:displayColor = [{vec(self.color)}]{vis}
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


BENCH = Box("bench", (0.2, 0, -0.025), (1.2, 1.2, 0.05), (0.26, 0.29, 0.33), visible=False)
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
    face_y = oy + 0.015
    standoff_y = (face_y + 0.006 + hy - 0.010) / 2
    standoff_len = (hy - 0.010) - (face_y + 0.006)
    return (
        Box("floor", (0, 0, 0), (2 * ox, 2 * oy, 2 * FLOOR), METAL),
        *(Box(f"wall_x{i}", (side * (ix + wall / 2), 0, 0.040), (wall, 2 * oy, 0.064), METAL)
          for i, side in enumerate((-1, 1))),
        Box("wall_y0", (0, -(iy + wall / 2), 0.040), (2 * ix, wall, 0.064), METAL),
        Box("wall_y1", (0, iy + wall / 2, 0.040), (2 * ix, wall, 0.064), METAL),
        Box("front_face", (0, face_y, 0.046), (2 * ox + 0.024, 0.012, 0.116), FACE),
        *(Box(f"handle_post{i}", (side * 0.052, standoff_y, hz), (0.016, standoff_len, 0.022), GOLD)
          for i, side in enumerate((-1, 1))),
        Box("handle", HANDLE, (0.124, 0.020, 0.036), GOLD),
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


def write_assets(out: Path, robot_usd: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    tray = "".join(box.usda() for box in tray_boxes())
    (out / "drawer_tray.usda").write_text(asset("Drawer", tray, mass=0.25))
    room_stage = (HERE / "assets/butcher-block.usda").read_text()
    cabinet_usda = "".join(box.usda() for box in (BENCH, *CABINET))
    joint = f'''    def PhysicsPrismaticJoint "drawer_slide" (
        prepend apiSchemas = ["PhysicsDriveAPI:linear"]
    )
    {{
        rel physics:body1 = </World/drawer_tray>
        uniform token physics:axis = "Y"
        point3f physics:localPos0 = {vec(CLOSED)}
        point3f physics:localPos1 = (0, 0, 0)
        float physics:lowerLimit = 0
        float physics:upperLimit = {TRAVEL}
        float drive:linear:physics:damping = 1.5
        float drive:linear:physics:stiffness = 0.0
    }}
'''
    idx = room_stage.rfind("}")
    if idx < 0:
        raise ValueError("Malformed butcher-block.usda")
    (out / "workcell.usda").write_text(room_stage[:idx] + cabinet_usda + joint + "}\n")
    shutil.copyfile(HERE / "assets/butcher-block.png", out / "butcher-block.png")
    shutil.copyfile(HERE / "assets/robot.urdf", out / "robot.urdf")
    parallel_robot = out / "robot-parallel-grip.usda"
    parallel_robot.write_text(PARALLEL_GRIP_USDA.replace("@./robot.usd@", f"@{robot_usd}@"))
    return parallel_robot


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Expected one match in the pinned source for {old!r}")
    return source.replace(old, new, 1)


CUBE_CONTAINED = '''def _rot_matrix(q: Quat) -> tuple[Point, Point, Point]:
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def contained(drawer: Pose, block: Pose) -> bool:
    x, y, z = drawer.position
    bx, by, bz = block.position
    rb = _rot_matrix(block.orientation)
    c, s = math.cos(drawer.yaw), math.sin(drawer.yaw)
    dx = c * (bx - x) + s * (by - y)
    dy = -s * (bx - x) + c * (by - y)
    half_x = (DRAWER_BLOCK_SIZE / 2) * sum(abs(c * rb[0][j] + s * rb[1][j]) for j in range(3))
    half_y = (DRAWER_BLOCK_SIZE / 2) * sum(abs(-s * rb[0][j] + c * rb[1][j]) for j in range(3))
    return (
        drawer.upright and abs(drawer.yaw) <= math.radians(3)
        and abs(dx) + half_x <= DRAWER_INNER[0] + 0.002
        and abs(dy) + half_y <= DRAWER_INNER[1] + 0.002
        and abs(bz - z - DRAWER_FLOOR - DRAWER_BLOCK_SIZE / 2) <= 0.012
    )'''


def scorer_geometry(source: str) -> str:
    values = {
        "DRAWER_CLOSED": CLOSED, "DRAWER_TRAVEL": TRAVEL, "DRAWER_OPEN_MIN": OPEN_MIN,
        "DRAWER_HANDLE": HANDLE, "DRAWER_FLOOR": FLOOR, "DRAWER_INNER": INNER,
        "DRAWER_BLOCK_SIZE": BLOCK_SIZE,
    }
    for key, value in values.items():
        source, count = re.subn(rf"^{key} = [^\n]+", f"{key} = {value!r}", source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Expected one definition of {key} in the pinned source")
    old_contained = """def contained(drawer: Pose, block: Pose) -> bool:
    x, y, z = drawer.position
    bx, by, bz = block.position
    radius = DRAWER_BLOCK_SIZE / math.sqrt(2)  # conservative across block yaw
    return (
        drawer.upright and abs(drawer.yaw) <= math.radians(3) and block.upright
        and abs(bx - x) + radius <= DRAWER_INNER[0]
        and abs(by - y) + radius <= DRAWER_INNER[1]
        and abs(bz - z - DRAWER_FLOOR - DRAWER_BLOCK_SIZE / 2) <= 0.005
    )"""
    source = replace_once(source, old_contained, CUBE_CONTAINED)
    source = replace_once(
        source,
        '        closed = math.dist(drawer.position, DRAWER_CLOSED) <= 0.008\n'
        '        inside = contained(drawer, block)\n'
        '        return {"pass": settled and closed and inside and progress.placed_while_open,',
        '        closed = math.dist(drawer.position, DRAWER_CLOSED) <= 0.015\n'
        '        inside = contained(drawer, block)\n'
        '        return {"pass": settled and closed and inside,',
    )
    return replace_once(source, "jitter(0.26, 0.195, DRAWER_BLOCK_SIZE / 2, 0.018)",
                        f"jitter({BLOCK_XY[0]}, {BLOCK_XY[1]}, DRAWER_BLOCK_SIZE / 2, {JITTER})")


def scorer_reference(source: str) -> str:
    # With theta=0 and a down-pointing TCP, the Robotiq jaws close along world Y
    # across the 20 mm thick horizontal front pull bar.
    start = source.index("    async def grasp(")
    end = source.index("    async def _tcp(", start)
    drawer = source[start:end]
    drawer = replace_once(drawer, """        # Keep the TCP above the 81 mm cabinet top. Even the distal 10 mm
        # of the pads straddle the handle (top 104.5 mm) at this height.""",
                          "        # Straddle the front horizontal D-pull bar outside the cabinet face.")
    drawer = replace_once(drawer, """        # Overlap the upper face while keeping the finger bases clear of it.
        tcp = (bx, by, bz + 0.009 - PAD_ABOVE_TCP)""",
                          """        # Center the Robotiq pads on the 50 mm block, clear of the bench.
        tcp = (bx, by, bz - 0.007)""")
    return source[:start] + drawer + source[end:]


def scorer_main(source: str) -> str:
    old_reset = """        await self.world.do_command({"command": "reset"})
        await self.gripper.open()
        await self.world.do_command({"command": "pause"})
        try:
            for name, pose in poses.items():
                await self.world.do_command({
                    "command": "set_prop_pose", "prop": name,
                    "position": list(pose.position), "orientation_wxyz": list(pose.orientation),
                })
        finally:
            await self.world.do_command({"command": "play"})"""
    new_reset = """        await self.world.do_command({"command": "reset"})
        await self.world.do_command({"command": "play"})
        await self.gripper.open()
        await asyncio.sleep(0.15)
        for name, pose in poses.items():
            await self.world.do_command({
                "command": "set_prop_pose", "prop": name,
                "position": list(pose.position), "orientation_wxyz": list(pose.orientation),
            })"""
    return replace_once(source, old_reset, new_reset)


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
        elif name == "main.py":
            pinned = scorer_main(pinned.decode()).encode()
        (scorer / name).write_bytes(pinned)
    (scorer / "run.sh").chmod(0o755)


def generate(out: Path, target: Path, isaac_exe: Path, robot_usd: Path) -> Path:
    if not all(p.is_absolute() for p in (target, isaac_exe, robot_usd)):
        raise ValueError("target root, Isaac entrypoint and robot USD must be absolute simulator-side paths")
    write_assets(out / "assets", robot_usd)
    write_scorer(out)
    assets = target / "assets"
    config = json.loads((HERE / "drawer-stable-base.json").read_text())
    components = {c["name"]: c["attributes"] for c in config["components"]}
    world = components["sim-world"]
    world["usd_stage"] = str(assets / "workcell.usda")
    props = {prop["name"]: prop for prop in world["props"]}
    props["drawer_tray"].update(position=CLOSED, usd_path=str(assets / "drawer_tray.usda"))
    props["drawer_block"].update(position=(*BLOCK_XY, BLOCK_SIZE / 2), size=BLOCK_SIZE)
    components["arm"].update(
        usd_path=str(assets / "robot-parallel-grip.usda"),
        kinematics_url=(assets / "robot.urdf").as_uri(),
    )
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

#!/usr/bin/env python3
"""Stage the Franka/Robotiq push-t scene and its partial-success scorer."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from prepare import PARALLEL_GRIP_USDA
from prepare_drawer import BENCH, HERE, REPO, SCORER_FILES, SCORER_REV, replace_once, scorer_main, vec

SCALE = 1.45
T_THICKNESS = 0.036
T_GOAL_XY = (0.32, -0.08)
T_SPAWN_XY = (0.34, 0.09)
# (center x, center y, width, length) matching geometry.py
T_RECTS = (
    (0.0, 0.037 * SCALE, 0.110 * SCALE, 0.024 * SCALE),
    (0.0, -0.012 * SCALE, 0.028 * SCALE, 0.074 * SCALE),
)
BLOCK_RGB = (0.86, 0.16, 0.14)
GOAL_RGB = (0.14, 0.68, 0.28)


def t_block_usda() -> str:
    parts = [
        f'''    def Material "BlockMat" {{
        token outputs:surface.connect = </TBlock/BlockMat/Shader.outputs:surface>
        def Shader "Shader" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = {vec(BLOCK_RGB)}
            float inputs:roughness = 0.35
            token outputs:surface
        }}
    }}
    def Material "SlideMat" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]) {{
        float physics:staticFriction = 0.40
        float physics:dynamicFriction = 0.32
        float physics:restitution = 0.0
        uniform token physxMaterial:frictionCombineMode = "average"
    }}
'''
    ]
    for i, (cx, cy, sx, sy) in enumerate(T_RECTS):
        parts.append(
            f'''    def Cube "part{i}" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"]) {{
        double size = 1
        double3 xformOp:translate = ({cx:.6f}, {cy:.6f}, 0)
        double3 xformOp:scale = ({sx:.6f}, {sy:.6f}, {T_THICKNESS})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding = </TBlock/BlockMat>
        rel material:binding:physics = </TBlock/SlideMat>
        float physxCollision:contactOffset = 0.002
        float physxCollision:restOffset = 0.0
    }}
'''
        )
    return f'''#usda 1.0
(
    defaultPrim = "TBlock"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "TBlock" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {{
    float physics:mass = 0.18
{"".join(parts)}}}
'''


def goal_decal_usda() -> str:
    gx, gy = T_GOAL_XY
    parts = [
        f'''    def Material "GoalMat" {{
        token outputs:surface.connect = </World/GoalMat/Shader.outputs:surface>
        def Shader "Shader" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = {vec(GOAL_RGB)}
            float inputs:roughness = 0.55
            token outputs:surface
        }}
    }}
'''
    ]
    for i, (cx, cy, sx, sy) in enumerate(T_RECTS):
        wx, wy = gx + cx, gy + cy
        parts.append(
            f'''    def Cube "t_goal_part{i}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        double size = 1
        double3 xformOp:translate = ({wx:.6f}, {wy:.6f}, 0.0005)
        double3 xformOp:scale = ({sx:.6f}, {sy:.6f}, 0.0006)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding = </World/GoalMat>
    }}
'''
        )
    return "".join(parts)


def scorer_geometry(source: str) -> str:
    source = replace_once(source, "T_THICKNESS = 0.024", f"T_THICKNESS = {T_THICKNESS!r}")
    source = replace_once(
        source,
        "T_RECTS = ((0.0, 0.037, 0.110, 0.024), (0.0, -0.012, 0.028, 0.074))",
        f"T_RECTS = {T_RECTS!r}",
    )
    source = replace_once(
        source,
        "T_GOAL = Pose((0.32, -0.105, T_THICKNESS / 2))",
        f"T_GOAL = Pose(({T_GOAL_XY[0]}, {T_GOAL_XY[1]}, T_THICKNESS / 2))",
    )
    source = replace_once(
        source,
        "        point = jitter(0.31, 0.105, T_THICKNESS / 2, 0.027)\n"
        "        return {T_BLOCK: yaw_pose(point, rng.uniform(-0.3, 0.3))}",
        f"        point = jitter({T_SPAWN_XY[0]}, {T_SPAWN_XY[1]}, T_THICKNESS / 2, 0.020)\n"
        f"        return {{T_BLOCK: yaw_pose(point, rng.uniform(-0.4, 0.4))}}",
    )
    old_t = """    if task == "push-t":
        moved = poses[T_BLOCK]
        distance = math.dist(moved.position[:2], T_GOAL.position[:2])
        yaw_error = abs(wrap(moved.yaw - T_GOAL.yaw))
        overlap = t_overlap(moved)
        on_surface = moved.upright and abs(moved.position[2] - T_GOAL.position[2]) <= 0.003
        return {"pass": settled and on_surface and overlap >= T_MIN_IOU and not progress.t_lifted,
                "settled": settled, "lifted": progress.t_lifted, "on_surface": on_surface,
                "distance": distance, "yaw_error_deg": math.degrees(yaw_error), "iou": overlap}"""
    new_t = f"""    if task == "push-t":
        moved = poses[T_BLOCK]
        distance = math.dist(moved.position[:2], T_GOAL.position[:2])
        yaw_error = abs(wrap(moved.yaw - T_GOAL.yaw))
        on_surface = moved.upright and abs(moved.position[2] - T_GOAL.position[2]) <= 0.008
        overlap = t_overlap(moved) if on_surface else 0.0
        displaced = math.dist(moved.position[:2], {T_SPAWN_XY!r}) >= 0.020 or progress.t_lifted
        initial_dist = math.dist({T_SPAWN_XY!r}, T_GOAL.position[:2])
        progress_frac = max(0.0, min(1.0, max(overlap, 1.0 - distance / initial_dist)))
        return {{"pass": settled and on_surface and overlap >= T_MIN_IOU and not progress.t_lifted,
                "settled": settled, "lifted": progress.t_lifted, "on_surface": on_surface,
                "moved": displaced, "closer_to_goal": distance < initial_dist - 0.02,
                "halfway": overlap >= 0.30 or distance <= 0.07,
                "align_pass_ignoring_lift": settled and on_surface and overlap >= 0.65,
                "progress_fraction": round(progress_frac, 4),
                "distance": distance, "yaw_error_deg": math.degrees(yaw_error), "iou": overlap}}"""
    return replace_once(source, old_t, new_t)


def scorer_main_pusht(source: str) -> str:
    source = scorer_main(source)
    old_eval = """    async def eval(self) -> dict[str, ValueTypes]:
        if self._watcher is not None and self._watcher.done():
            await self._watcher  # Surface telemetry errors rather than reporting a policy failure.
        props = PROPS[self.task]
        first = current = {name: await prop_pose(self.world, name) for name in props}
        settled = True
        for _ in range(4):
            await asyncio.sleep(0.025)
            current = {name: await prop_pose(self.world, name) for name in props}
            settled = settled and all(first[name].near(current[name]) for name in props)
        return dict(score(self.task, current, settled, self.progress))"""
    new_eval = """    async def eval(self) -> dict[str, ValueTypes]:
        async with asyncio.timeout(15.0):
            if self._watcher is not None and self._watcher.done():
                await self._watcher
            props = PROPS[self.task]
            first = current = {name: await prop_pose(self.world, name) for name in props}
            settled = True
            for _ in range(4):
                await asyncio.sleep(0.025)
                current = {name: await prop_pose(self.world, name) for name in props}
                settled = settled and all(first[name].near(current[name]) for name in props)
            return dict(score(self.task, current, settled, self.progress))"""
    return replace_once(source, old_eval, new_eval)


def generate(out: Path, target: Path, isaac_exe: Path, robot_usd: Path) -> Path:
    assets_out = out / "assets"
    assets_out.mkdir(parents=True, exist_ok=True)
    (assets_out / "t_block.usda").write_text(t_block_usda())
    room = (HERE / "assets/butcher-block.usda").read_text()
    idx = room.rfind("}")
    (assets_out / "workcell.usda").write_text(room[:idx] + BENCH.usda() + goal_decal_usda() + "}\n")
    shutil.copyfile(HERE / "assets/butcher-block.png", assets_out / "butcher-block.png")
    shutil.copyfile(HERE / "assets/robot.urdf", assets_out / "robot.urdf")
    (assets_out / "robot-parallel-grip.usda").write_text(
        PARALLEL_GRIP_USDA.replace("@./robot.usd@", f"@{robot_usd}@")
    )

    scorer = out / "scorer"
    scorer.mkdir(parents=True, exist_ok=True)
    for name in SCORER_FILES:
        raw = subprocess.check_output(["git", "show", f"{SCORER_REV}:task-manipulation/{name}"], cwd=REPO)
        if name == "geometry.py":
            raw = scorer_geometry(raw.decode()).encode()
            (out / name).write_bytes(raw)
        elif name == "main.py":
            raw = scorer_main_pusht(raw.decode()).encode()
        (scorer / name).write_bytes(raw)
    (scorer / "run.sh").chmod(0o755)

    assets = target / "assets"
    config = json.loads((HERE / "drawer-stable-base.json").read_text())
    comps = {c["name"]: c["attributes"] for c in config["components"]}
    comps["sim-world"]["usd_stage"] = str(assets / "workcell.usda")
    comps["sim-world"]["physics_dt"] = 1 / 120
    comps["sim-world"]["props"] = [
        {
            "name": "t_block",
            "type": "usd",
            "usd_path": str(assets / "t_block.usda"),
            "position": [*T_SPAWN_XY, T_THICKNESS / 2],
            "ccd": True,
        }
    ]
    comps["arm"].update(
        usd_path=str(assets / "robot-parallel-grip.usda"),
        kinematics_url=(assets / "robot.urdf").as_uri(),
    )
    for comp_name in ("task", "pick"):
        comps[comp_name]["task"] = "push-t"
    mods = {m["name"]: m for m in config["modules"]}
    mods["viam-labs_isaac-sim"]["executable_path"] = str(isaac_exe)
    mods["manipulation-tasks-local"]["executable_path"] = str(target / "scorer/run.sh")
    path = out / "machine.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--target-root", type=Path)
    p.add_argument("--isaac-exe", required=True, type=Path)
    p.add_argument("--robot-usd", required=True, type=Path)
    a = p.parse_args()
    print(generate(a.output.resolve(), a.target_root or a.output.resolve(), a.isaac_exe, a.robot_usd))


if __name__ == "__main__":
    main()

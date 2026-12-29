#!/usr/bin/env python3
"""Stage the Franka/Robotiq 3-Red-Solo-Cup stacking scene and its local scorer."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

from prepare import PARALLEL_GRIP_USDA
from prepare_drawer import BENCH, HERE, REPO, SCORER_FILES, SCORER_REV, replace_once, scorer_main, vec

Point = tuple[float, float, float]
CUPS = ("cup_large", "cup_medium", "cup_small")

# Triangle in the shared view of both scene-cam and wrist-cam at home pose.
CUP_SPAWNS = (
    (0.33, -0.10),
    (0.29, 0.06),
    (0.42, 0.02),
)
JITTER = 0.012

# Identical tapered Solo cup geometry sized for Robotiq 2F-85 (85 mm max opening):
# - 49 mm base -> 77 mm outer rim (73 mm inner mouth), 90 mm tall, 2 mm wall.
# - Internal stacking shelf at z = 26 mm gives a constant 2.05 mm radial gap
#   between nested cones (no facet wedging) and a 26 mm rim reveal per stacked cup.
SOLO_BASE_R = 0.0245
SOLO_FLARE = 0.0140
SOLO_HEIGHT = 0.090
SOLO_WALL = 0.0020
SOLO_SHELF_Z = 0.026
SOLO_MASS = 0.095
SOLO_RED = (0.84, 0.08, 0.10)
SOLO_WHITE = (0.96, 0.96, 0.96)


def solo_cup_usda() -> str:
    sides = 32
    shelf_r = SOLO_BASE_R + SOLO_FLARE * (SOLO_SHELF_Z / SOLO_HEIGHT) - SOLO_WALL
    parts = [
        f'''    def Material "RedSoloMat"
    {{
        token outputs:surface.connect = </Cup/RedSoloMat/Shader.outputs:surface>
        def Shader "Shader"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = {vec(SOLO_RED)}
            float inputs:roughness = 0.24
            float inputs:metallic = 0.0
            token outputs:surface
        }}
    }}
    def Material "WhiteLinerMat"
    {{
        token outputs:surface.connect = </Cup/WhiteLinerMat/Shader.outputs:surface>
        def Shader "Shader"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = {vec(SOLO_WHITE)}
            float inputs:roughness = 0.30
            float inputs:metallic = 0.0
            token outputs:surface
        }}
    }}
    def Material "BasePhysMat" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"])
    {{
        float physics:staticFriction = 1.2
        float physics:dynamicFriction = 1.0
        float physics:restitution = 0.0
        uniform token physxMaterial:frictionCombineMode = "average"
    }}
    def Material "WallPhysMat" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"])
    {{
        float physics:staticFriction = 0.45
        float physics:dynamicFriction = 0.35
        float physics:restitution = 0.0
        uniform token physxMaterial:frictionCombineMode = "average"
    }}
    def Cylinder "base" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"])
    {{
        uniform token axis = "Z"
        double radius = {SOLO_BASE_R}
        double height = 0.008
        double3 xformOp:translate = (0, 0, 0.004)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        color3f[] primvars:displayColor = [{vec(SOLO_RED)}]
        rel material:binding = </Cup/RedSoloMat>
        rel material:binding:physics = </Cup/BasePhysMat>
        float physxCollision:contactOffset = 0.002
        float physxCollision:restOffset = 0.0
    }}
    def Cylinder "stack_shelf" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"])
    {{
        uniform token axis = "Z"
        double radius = {shelf_r:.6f}
        double height = {SOLO_SHELF_Z}
        double3 xformOp:translate = (0, 0, {SOLO_SHELF_Z / 2})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        color3f[] primvars:displayColor = [{vec(SOLO_WHITE)}]
        rel material:binding = </Cup/WhiteLinerMat>
        rel material:binding:physics = </Cup/WallPhysMat>
        float physxCollision:contactOffset = 0.002
        float physxCollision:restOffset = 0.0
    }}
'''
    ]
    inner_pts = []
    inner_counts = []
    inner_indices = []
    lip_pts = []
    lip_counts = []
    lip_indices = []

    for side in range(sides):
        a, b = (2 * math.pi * i / sides for i in (side, side + 1))
        corners = []
        for z in (0.0, SOLO_HEIGHT):
            outer = SOLO_BASE_R + (SOLO_FLARE if z else 0.0)
            for angle, r in ((a, outer), (b, outer), (b, outer - SOLO_WALL), (a, outer - SOLO_WALL)):
                corners.append((math.cos(angle) * r, math.sin(angle) * r, z))
        points = ", ".join(vec(v) for v in corners)
        parts.append(
            f'''    def Mesh "wall{side:02d}" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI", "PhysicsMeshCollisionAPI"])
    {{
        point3f[] points = [{points}]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
        uniform token subdivisionScheme = "none"
        uniform token physics:approximation = "convexHull"
        color3f[] primvars:displayColor = [{vec(SOLO_RED)}]
        rel material:binding = </Cup/RedSoloMat>
        rel material:binding:physics = </Cup/WallPhysMat>
        float physxCollision:contactOffset = 0.002
        float physxCollision:restOffset = 0.0
    }}
'''
        )
        # Visual white inner liner (inset 0.2 mm inside inner wall) + rolled white top lip
        r_in_bot = SOLO_BASE_R - SOLO_WALL - 0.0002
        r_in_top = SOLO_BASE_R + SOLO_FLARE - SOLO_WALL - 0.0002
        base_idx = len(inner_pts)
        inner_pts.extend([
            (math.cos(a) * r_in_bot, math.sin(a) * r_in_bot, SOLO_SHELF_Z),
            (math.cos(b) * r_in_bot, math.sin(b) * r_in_bot, SOLO_SHELF_Z),
            (math.cos(b) * r_in_top, math.sin(b) * r_in_top, SOLO_HEIGHT - 0.0005),
            (math.cos(a) * r_in_top, math.sin(a) * r_in_top, SOLO_HEIGHT - 0.0005),
        ])
        inner_counts.append(4)
        inner_indices.extend([base_idx + 3, base_idx + 2, base_idx + 1, base_idx])

        r_lip_in = SOLO_BASE_R + SOLO_FLARE - SOLO_WALL - 0.0003
        r_lip_out = SOLO_BASE_R + SOLO_FLARE + 0.0012
        z_lo, z_hi = SOLO_HEIGHT - 0.003, SOLO_HEIGHT + 0.0006
        lb = len(lip_pts)
        lip_pts.extend([
            (math.cos(a) * r_lip_out, math.sin(a) * r_lip_out, z_lo),
            (math.cos(b) * r_lip_out, math.sin(b) * r_lip_out, z_lo),
            (math.cos(b) * r_lip_out, math.sin(b) * r_lip_out, z_hi),
            (math.cos(a) * r_lip_out, math.sin(a) * r_lip_out, z_hi),
            (math.cos(a) * r_lip_in, math.sin(a) * r_lip_in, z_hi),
            (math.cos(b) * r_lip_in, math.sin(b) * r_lip_in, z_hi),
        ])
        lip_counts.extend([4, 4])
        lip_indices.extend([lb, lb + 1, lb + 2, lb + 3, lb + 3, lb + 2, lb + 5, lb + 4])

    parts.append(
        f'''    def Mesh "white_liner" (prepend apiSchemas = ["MaterialBindingAPI"])
    {{
        point3f[] points = [{", ".join(vec(v) for v in inner_pts)}]
        int[] faceVertexCounts = {inner_counts}
        int[] faceVertexIndices = {inner_indices}
        uniform token subdivisionScheme = "none"
        bool doubleSided = true
        rel material:binding = </Cup/WhiteLinerMat>
    }}
    def Mesh "white_lip" (prepend apiSchemas = ["MaterialBindingAPI"])
    {{
        point3f[] points = [{", ".join(vec(v) for v in lip_pts)}]
        int[] faceVertexCounts = {lip_counts}
        int[] faceVertexIndices = {lip_indices}
        uniform token subdivisionScheme = "none"
        bool doubleSided = true
        rel material:binding = </Cup/WhiteLinerMat>
    }}
'''
    )
    body = "".join(parts)
    return f'''#usda 1.0
(
    defaultPrim = "Cup"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Cup" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])
{{
    float physics:mass = {SOLO_MASS}
{body}}}
'''


def write_assets(out: Path, robot_usd: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cup_txt = solo_cup_usda()
    for name in CUPS:
        (out / f"{name}.usda").write_text(cup_txt)
    room_stage = (HERE / "assets/butcher-block.usda").read_text()
    idx = room_stage.rfind("}")
    if idx < 0:
        raise ValueError("Malformed butcher-block.usda")
    (out / "workcell.usda").write_text(room_stage[:idx] + BENCH.usda() + "}\n")
    shutil.copyfile(HERE / "assets/butcher-block.png", out / "butcher-block.png")
    shutil.copyfile(HERE / "assets/robot.urdf", out / "robot.urdf")
    (out / "robot-parallel-grip.usda").write_text(
        PARALLEL_GRIP_USDA.replace("@./robot.usd@", f"@{robot_usd}@")
    )


def scorer_geometry(source: str) -> str:
    replacements = {
        "CUP_BASE_XY = (0.32, -0.115)": f"CUP_BASE_XY = {CUP_SPAWNS[0]!r}",
        "CUP_RADII = (0.035, 0.030, 0.025)  # exterior radius at the base": f"CUP_RADII = {(SOLO_BASE_R, SOLO_BASE_R, SOLO_BASE_R)!r}  # exterior radius at the base",
        "CUP_HEIGHT = 0.048": f"CUP_HEIGHT = {SOLO_HEIGHT!r}",
        "CUP_FLARE = 0.007": f"CUP_FLARE = {SOLO_FLARE!r}",
        "CUP_WALL = 0.003": f"CUP_WALL = {SOLO_WALL!r}",
        "CUP_BASE = 0.009": f"CUP_BASE = {SOLO_SHELF_Z!r}",
    }
    for old, new in replacements.items():
        source = replace_once(source, old, new)

    old_spawn = """    return {
        CUPS[0]: yaw_pose((*CUP_BASE_XY, 0.0), 0),
        CUPS[1]: yaw_pose(jitter(0.235, 0.060, 0.0, 0.014), math.pi / 2),
        CUPS[2]: yaw_pose(jitter(0.377, 0.145, 0.0, 0.014), -math.pi / 2),
    }"""
    new_spawn = f"""    return {{
        CUPS[0]: yaw_pose(jitter({CUP_SPAWNS[0][0]}, {CUP_SPAWNS[0][1]}, 0.0, {JITTER}), 0),
        CUPS[1]: yaw_pose(jitter({CUP_SPAWNS[1][0]}, {CUP_SPAWNS[1][1]}, 0.0, {JITTER}), 0),
        CUPS[2]: yaw_pose(jitter({CUP_SPAWNS[2][0]}, {CUP_SPAWNS[2][1]}, 0.0, {JITTER}), 0),
    }}"""
    source = replace_once(source, old_spawn, new_spawn)

    old_score = """    base, middle, top = (poses[name] for name in CUPS)
    base_on_mark = (math.dist(base.position[:2], CUP_BASE_XY) <= 0.012
                    and abs(base.position[2]) <= 0.003 and base.upright)

    def nested(lower: Pose, upper: Pose) -> bool:
        return (upper.upright and math.dist(lower.position[:2], upper.position[:2]) <= 0.003
                and abs(upper.position[2] - lower.position[2] - CUP_BASE) <= 0.003)

    middle_nested, top_nested = nested(base, middle), nested(middle, top)
    return {"pass": settled and base_on_mark and middle_nested and top_nested, "settled": settled,
            "base_on_mark": base_on_mark, "medium_in_large": middle_nested, "small_in_medium": top_nested}"""
    new_score = """    # Permutation-invariant Solo cup stack: any cup may serve as bottom, middle, or top.
    bottom, middle, top = sorted((poses[name] for name in CUPS), key=lambda p: p.position[2])

    def cup_upright(pose: Pose, max_deg: float = 24.0) -> bool:
        _, x, y, _ = pose.orientation
        return 1 - 2 * (x * x + y * y) >= math.cos(math.radians(max_deg))

    bottom_on_table = abs(bottom.position[2]) <= 0.008 and cup_upright(bottom, 15.0)

    def nested(lower: Pose, upper: Pose) -> bool:
        dz = upper.position[2] - lower.position[2]
        return (cup_upright(upper) and math.dist(lower.position[:2], upper.position[:2]) <= 0.022
                and 0.016 <= dz <= 0.068)

    first_nested = nested(bottom, middle)
    second_nested = nested(middle, top)
    any_pair_nested = any(
        nested(poses[a], poses[b]) for a in CUPS for b in CUPS if a != b
    )
    return {
        "pass": settled and bottom_on_table and first_nested and second_nested,
        "settled": settled,
        "bottom_on_table": bottom_on_table,
        "two_stacked": any_pair_nested,
        "three_stacked": bottom_on_table and first_nested and second_nested,
        "medium_in_large": first_nested,
        "small_in_medium": second_nested,
    }"""
    return replace_once(source, old_score, new_score)


def write_scorer(out: Path) -> None:
    scorer = out / "scorer"
    scorer.mkdir(parents=True, exist_ok=True)
    for name in SCORER_FILES:
        pinned = subprocess.check_output(
            ["git", "show", f"{SCORER_REV}:task-manipulation/{name}"], cwd=REPO,
        )
        if name == "geometry.py":
            pinned = scorer_geometry(pinned.decode()).encode()
            (out / name).write_bytes(pinned)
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
    world["physics_dt"] = 1 / 240
    world["props"] = [
        {
            "name": name,
            "type": "usd",
            "usd_path": str(assets / f"{name}.usda"),
            "position": [*xy, 0.0],
            "ccd": True,
        }
        for name, xy in zip(CUPS, CUP_SPAWNS, strict=True)
    ]
    components["arm"].update(
        usd_path=str(assets / "robot-parallel-grip.usda"),
        kinematics_url=(assets / "robot.urdf").as_uri(),
    )
    for comp_name in ("task", "pick"):
        components[comp_name]["task"] = "stacking-cups"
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

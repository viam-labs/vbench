"""Write local machine config and self-contained USDA assets for one benchmark."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from geometry import (
    BLOCK, CUP_BASE, CUP_BASE_XY, CUP_FLARE, CUP_GRASP_Z, CUP_HEIGHT, CUP_RADII, CUP_TAB_LENGTH, CUP_WALL, CUPS,
    DRAWER, DRAWER_CLOSED, DRAWER_FLOOR, DRAWER_HANDLE, DRAWER_INNER, DRAWER_TRAVEL, PROPS,
    T_BLOCK, T_GOAL, T_RECTS, T_THICKNESS, Point, cup_handle,
)

HERE = Path(__file__).resolve().parent


def vec(values: tuple[float, ...]) -> str:
    return "(" + ", ".join(f"{v:.9g}" for v in values) + ")"


def declare(kind: str, name: str, body: str, schemas: str = "") -> str:
    metadata = f' (prepend apiSchemas = [{schemas}])' if schemas else ""
    return f'def {kind} "{name}"{metadata}\n{{\n{body}\n}}\n'


def color(rgb: Point) -> str:
    return f"color3f[] primvars:displayColor = [{vec(rgb)}]"


COLLIDER = '"PhysicsCollisionAPI", "PhysxCollisionAPI"'
COLLISION_OFFSETS = "float physxCollision:contactOffset = 0.001\nfloat physxCollision:restOffset = 0\n"


def box(name: str, at: Point, size: Point, rgb: Point, *, solid: bool = True, material: str | None = None) -> str:
    body = f'''double size = 1
    double3 xformOp:translate = {vec(at)}
    double3 xformOp:scale = {vec(size)}
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    {color(rgb)}'''
    schemas = COLLIDER if solid else ""
    if material:
        schemas += ', "MaterialBindingAPI"'
        body += f"\nrel material:binding:physics = <{material}>"
    return declare("Cube", name, body + ("\n" + COLLISION_OFFSETS if solid else ""), schemas)


def asset(path: Path, name: str, parts: str, *, mass: float | None = None) -> None:
    text = f'#usda 1.0\n(\n    defaultPrim = "{name}"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
    schemas = ''
    if mass is not None:
        schemas = '"PhysicsRigidBodyAPI", "PhysicsMassAPI"'
        parts = f"float physics:mass = {mass}\n" + parts
    path.write_text(text + declare("Xform", name, parts, schemas))


def drawer_scene(out: Path) -> str:
    slate = (0.28, 0.42, 0.55)
    metal = (0.54, 0.63, 0.68)
    grip = (0.94, 0.58, 0.12)
    inner_x, inner_y = DRAWER_INNER
    wall = 0.006
    half_x, half_y = inner_x + wall, inner_y + wall
    parts = box("floor", (0, 0, 0), (2 * half_x, 2 * half_y, 2 * DRAWER_FLOOR), metal)
    for index, sign in enumerate((-1, 1)):
        parts += box(f"wall_x{index}", (sign * (inner_x + wall / 2), 0, 0.020), (wall, 2 * half_y, 0.032), metal)
        parts += box(f"wall_y{index}", (0, sign * (inner_y + wall / 2), 0.020), (2 * inner_x, wall, 0.032), metal)
    hx, hy, hz = DRAWER_HANDLE
    parts += box("handle_bridge", (hx, (hy + half_y) / 2, 0.028), (0.019, hy - half_y + 0.004, 0.013), metal)
    parts += box("handle_pedestal", (hx, hy, (hz + 0.022) / 2), (0.016, 0.013, hz - 0.022), metal)
    parts += box("handle", DRAWER_HANDLE, (0.020, 0.016, 0.025), grip)
    asset(out / f"{DRAWER}.usda", "Drawer", parts, mass=0.12)

    x, y, _ = DRAWER_CLOSED
    cabinet = box("cabinet_top", (x, y, 0.075), (0.153, 0.123, 0.012), slate)
    for index, sign in enumerate((-1, 1)):
        cabinet += box(f"cabinet_side{index}", (x + sign * 0.069, y, 0.035), (0.015, 0.123, 0.070), slate)
    cabinet += box("cabinet_back", (x, y - 0.066, 0.032), (0.139, 0.010, 0.064), slate)
    # Anchor body0 to world, align both joint frames at the closed tray pose.
    joint = f'''rel physics:body1 = </World/{DRAWER}>
    uniform token physics:axis = "Y"
    point3f physics:localPos0 = {vec(DRAWER_CLOSED)}
    point3f physics:localPos1 = (0, 0, 0)
    float physics:lowerLimit = 0
    float physics:upperLimit = {DRAWER_TRAVEL}'''
    return cabinet + declare("PhysicsPrismaticJoint", "drawer_slide", joint)


def t_scene(out: Path) -> str:
    blue = (0.09, 0.36, 0.88)
    green = (0.28, 0.74, 0.43)
    parts = ""
    goal = ""
    gx, gy, _ = T_GOAL.position
    for index, (x, y, width, depth) in enumerate(T_RECTS):
        parts += box(f"segment{index}", (x, y, 0), (width, depth, T_THICKNESS), blue)
        goal += box(f"target{index}", (gx + x, gy + y, 0.00015), (width, depth, 0.0002), green, solid=False)
    asset(out / f"{T_BLOCK}.usda", "T", parts, mass=0.10)
    return goal


def cylinder(name: str, at: Point, radius: float, height: float, rgb: Point, *, solid: bool) -> str:
    return declare("Cylinder", name, f'''uniform token axis = "Z"
    double radius = {radius}
    double height = {height}
    double3 xformOp:translate = {vec(at)}
    uniform token[] xformOpOrder = ["xformOp:translate"]
    {color(rgb)}\n''' + (COLLISION_OFFSETS if solid else ""), COLLIDER if solid else "")


def cup_scene(out: Path) -> str:
    palette = ((0.17, 0.45, 0.82), (0.18, 0.72, 0.58), (0.96, 0.49, 0.18))
    sides = 24
    for index, (name, radius, rgb) in enumerate(zip(CUPS, CUP_RADII, palette, strict=True)):
        parts = cylinder("base", (0, 0, CUP_BASE / 2), radius, CUP_BASE, rgb, solid=True)
        for side in range(sides):
            # Separate convex wedge colliders leave the center hollow. Build inner
            # and outer frustums with matching faceting so the cups can actually nest.
            a, b = [2 * math.pi * i / sides for i in (side, side + 1)]
            corners = []
            for z in (0.0, CUP_HEIGHT):
                outer = radius + (CUP_FLARE if z else 0)
                for angle, r in ((a, outer), (b, outer), (b, outer - CUP_WALL), (a, outer - CUP_WALL)):
                    corners.append((math.cos(angle) * r, math.sin(angle) * r, z))
            points = ", ".join(vec(v) for v in corners)
            mesh = f'''point3f[] points = [{points}]
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    uniform token subdivisionScheme = "none"
    uniform token physics:approximation = "convexHull"
    {COLLISION_OFFSETS}
    {color(rgb)}'''
            parts += declare("Mesh", f"wall{side:02}", mesh, COLLIDER + ', "PhysicsMeshCollisionAPI"')
        hx, _, _ = cup_handle(index)
        parts += box("tab_stem", (radius + CUP_FLARE + 0.001, 0, CUP_HEIGHT + 0.001), (0.012, 0.014, 0.005), rgb)
        # Only the two lifted cups need higher-friction, wider grasp tabs.
        friction, width = (3, 0.020) if index else (2, 0.014)
        parts += declare("Material", "Grip", f'''float physics:staticFriction = {friction}
    float physics:dynamicFriction = {friction}
    uniform token physxMaterial:frictionCombineMode = "average"''', '"PhysicsMaterialAPI", "PhysxMaterialAPI"')
        parts += box("grasp_tab", (hx, 0, CUP_GRASP_Z), (CUP_TAB_LENGTH, width, 0.019), rgb, material="/Cup/Grip")
        asset(out / f"{name}.usda", "Cup", parts, mass=(0.080, 0.045, 0.050)[index])
    return cylinder("stack_marker", (*CUP_BASE_XY, 0.00015), 0.051, 0.0002, (0.65, 0.67, 0.70), solid=False)


def prepare(task: str, destination: Path, isaac_exe: Path | None, obstacle_exe: Path | None) -> Path:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    details = json.loads((HERE / "scenes" / f"{task}.json").read_text())
    config = json.loads((HERE / "scenes" / "workcell.json").read_text())
    props = details["props"]
    for prop in props:
        if "usd_path" in prop:
            prop["usd_path"] = str(destination / prop["usd_path"])
    scene = {"drawer-open-place-close": drawer_scene, "push-t": t_scene, "stacking-cups": cup_scene}[task](destination)
    floor = box("bench", (0.2, 0, -0.025), (1.2, 1.2, 0.05), (0.26, 0.29, 0.33))
    stage = destination / "workcell.usda"
    asset(stage, "World", floor + scene)
    world = next(c for c in config["components"] if c["name"] == "sim-world")
    world["attributes"].update(usd_stage=str(stage), props=props)
    if task != "push-t":
        # Resolve contact with the thin 2.2 mm effort-driven finger pads.
        world["attributes"]["physics_dt"] = 1 / 240
    if "obstacle" in details:
        config["components"].append(details["obstacle"])
    for entry in config["components"]:
        if entry["name"] in ("task", "pick"):
            entry["attributes"] = {"task": task}
        elif task == "stacking-cups" and entry["name"] == "gripper":
            entry["attributes"].update(static_friction=3.0, dynamic_friction=3.0)
    base = HERE / "run.sh"
    config["modules"].append({"name": "bench-tasks", "type": "local", "executable_path": str(base)})
    for entry, exe in zip(config["modules"], (isaac_exe, obstacle_exe)):
        if exe is not None:
            name = entry["name"]
            entry.clear()
            entry.update(name=name, type="local", executable_path=str(exe.resolve()))
    path = destination / "machine.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=PROPS)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--isaac-exe", type=Path, help="Path to the local Isaac Sim module entrypoint")
    parser.add_argument("--obstacle-exe", type=Path, help="Path to the local obstacle-pack module entrypoint")
    args = parser.parse_args()
    print(prepare(args.task, args.destination, args.isaac_exe, args.obstacle_exe))


if __name__ == "__main__":
    main()

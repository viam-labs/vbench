#!/usr/bin/env python3
"""Stage the Franka/Robotiq RJ45 connector-plug scene and its partial-success scorer."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from prepare import PARALLEL_GRIP_USDA
from prepare_drawer import BENCH, Box, HERE, REPO, vec

NIST_BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Factory/NIST"
SOCKET_POS = (0.320, -0.140, 0.035)
PICKUP_XY = (0.300, 0.120)
PICKUP_RAIL_Z = 0.020
PICKUP_ORIGIN_Z = PICKUP_RAIL_Z - 0.016106


def _box_prim(name: str, lo: tuple[float, float, float], hi: tuple[float, float, float], *, guide: bool = False, rgb: tuple[float, float, float] | None = None, mat: str | None = None, phys_mat: str | None = None, contact_offset: float = 0.001) -> str:
    cx, cy, cz = ((a + b) / 2 for a, b in zip(lo, hi, strict=True))
    sx, sy, sz = (b - a for a, b in zip(lo, hi, strict=True))
    extra = ['        uniform token purpose = "guide"'] if guide else []
    if rgb is not None:
        extra.append(f"        color3f[] primvars:displayColor = [{vec(rgb)}]")
    if mat is not None:
        extra.append(f"        rel material:binding = <{mat}>")
    if phys_mat is not None:
        extra.append(f"        rel material:binding:physics = <{phys_mat}>")
    schemas = '["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"]' if (mat or phys_mat) else '["PhysicsCollisionAPI", "PhysxCollisionAPI"]'
    extra_txt = ("\n" + "\n".join(extra)) if extra else ""
    return f'''    def Cube "{name}" (prepend apiSchemas = {schemas}) {{
        double size = 1
        double3 xformOp:translate = ({cx:.6f}, {cy:.6f}, {cz:.6f})
        double3 xformOp:scale = ({sx:.6f}, {sy:.6f}, {sz:.6f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        float physxCollision:contactOffset = {contact_offset}
        float physxCollision:restOffset = 0.0{extra_txt}
    }}
'''


def socket_usda(socket_ref: str) -> str:
    return f'''#usda 1.0
(
    defaultPrim = "Socket"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Socket" (
    apiSchemas = []
    prepend references = @{socket_ref}@</factory_rj45_socket/factory_rj45_socket>
) {{
    over "collision" (
        apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxCollisionAPI"]
    ) {{
        uniform token physics:approximation = "none"
        float physxCollision:contactOffset = 0.00005
        float physxCollision:restOffset = 0.0
    }}
    def Material "PortHighlightMat" {{
        token outputs:surface.connect = </Socket/PortHighlightMat/Shader.outputs:surface>
        def Shader "Shader" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.95, 0.72, 0.12)
            float inputs:roughness = 0.32
            token outputs:surface
        }}
    }}
    def Material "FunnelSlide" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]) {{
        float physics:staticFriction = 0.08
        float physics:dynamicFriction = 0.06
        float physics:restitution = 0.0
        uniform token physxMaterial:frictionCombineMode = "min"
    }}
    def Cube "port_collar" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        double size = 1
        double3 xformOp:translate = (0, 0, 0.027)
        double3 xformOp:scale = (0.040, 0.040, 0.002)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding = </Socket/PortHighlightMat>
    }}
    def Cube "bevel_px" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"]) {{
        double size = 1
        double3 xformOp:translate = (0.00906, 0, 0.03094)
        float3 xformOp:rotateXYZ = (0, 45, 0)
        double3 xformOp:scale = (0.003, 0.026, 0.0099)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
        rel material:binding = </Socket/PortHighlightMat>
        rel material:binding:physics = </Socket/FunnelSlide>
        float physxCollision:contactOffset = 0.0002
        float physxCollision:restOffset = 0.0
    }}
    def Cube "bevel_nx" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"]) {{
        double size = 1
        double3 xformOp:translate = (-0.00906, 0, 0.03094)
        float3 xformOp:rotateXYZ = (0, -45, 0)
        double3 xformOp:scale = (0.003, 0.026, 0.0099)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
        rel material:binding = </Socket/PortHighlightMat>
        rel material:binding:physics = </Socket/FunnelSlide>
        float physxCollision:contactOffset = 0.0002
        float physxCollision:restOffset = 0.0
    }}
    def Cube "bevel_py" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"]) {{
        double size = 1
        double3 xformOp:translate = (0, 0.01096, 0.03094)
        float3 xformOp:rotateXYZ = (-45, 0, 0)
        double3 xformOp:scale = (0.024, 0.003, 0.0099)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
        rel material:binding = </Socket/PortHighlightMat>
        rel material:binding:physics = </Socket/FunnelSlide>
        float physxCollision:contactOffset = 0.0002
        float physxCollision:restOffset = 0.0
    }}
    def Cube "bevel_ny" (prepend apiSchemas = ["MaterialBindingAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"]) {{
        double size = 1
        double3 xformOp:translate = (0, -0.01096, 0.03094)
        float3 xformOp:rotateXYZ = (45, 0, 0)
        double3 xformOp:scale = (0.024, 0.003, 0.0099)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
        rel material:binding = </Socket/PortHighlightMat>
        rel material:binding:physics = </Socket/FunnelSlide>
        float physxCollision:contactOffset = 0.0002
        float physxCollision:restOffset = 0.0
    }}
}}
'''


def plug_usda(plug_ref: str) -> str:
    parts_mm = {
        "KeyTip": ((-4.23, -3.18, 15.106), (-2.27, 3.78, 17.106), 0.00005),
        "LeadingShoulder": ((-2.25, -5.18, 16.106), (2.74, 5.78, 17.106), 0.00005),
        "MatingBody": ((-3.24, -5.18, 17.106), (2.74, 5.78, 30.255), 0.00005),
        "GraspBody": ((-3.24, -5.18, 30.255), (3.74, 5.78, 42.106), 0.0005),
        "StrainRelief": ((-2.24, -2.19, 42.106), (2.74, 2.79, 77.106), 0.001),
    }
    colliders = "".join(
        _box_prim(
            name,
            tuple(v / 1000 for v in lo),
            tuple(v / 1000 for v in hi),
            guide=True,
            phys_mat="/Plug/Contact",
            contact_offset=co,
        )
        for name, (lo, hi, co) in parts_mm.items()
    )
    # High-contrast 28x30 mm blue grip boot (z = 45..75 mm) with 3 mm top/bottom anti-roll lip flanges
    grip_boot = (
        _box_prim(
            "RobotiqBoot",
            (-0.014, -0.015, 0.045),
            (0.014, 0.015, 0.075),
            mat="/Plug/BootMat",
            phys_mat="/Plug/BootGrip",
            contact_offset=0.001,
        )
        + _box_prim(
            "BootLipLo",
            (-0.0165, -0.0180, 0.042),
            (0.0165, 0.0180, 0.045),
            mat="/Plug/BootMat",
            phys_mat="/Plug/BootGrip",
            contact_offset=0.001,
        )
        + _box_prim(
            "BootLipHi",
            (-0.0165, -0.0180, 0.075),
            (0.0165, 0.0180, 0.078),
            mat="/Plug/BootMat",
            phys_mat="/Plug/BootGrip",
            contact_offset=0.001,
        )
    )
    return f'''#usda 1.0
(
    defaultPrim = "Plug"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Plug" (
    prepend references = @{plug_ref}@</factory_rj45_plug/factory_rj45_plug>
) {{
    over "collision" {{
        bool physics:collisionEnabled = 0
    }}
    def Material "Contact" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]) {{
        float physics:staticFriction = 0.65
        float physics:dynamicFriction = 0.45
        float physics:restitution = 0.0
    }}
    def Material "BootGrip" (prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]) {{
        float physics:staticFriction = 1.6
        float physics:dynamicFriction = 1.4
        float physics:restitution = 0.0
        uniform token physxMaterial:frictionCombineMode = "max"
    }}
    def Material "BootMat" {{
        token outputs:surface.connect = </Plug/BootMat/Shader.outputs:surface>
        def Shader "Shader" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.12, 0.44, 0.88)
            float inputs:roughness = 0.32
            token outputs:surface
        }}
    }}
{colliders}{grip_boot}}}
'''


SCORER_MAIN = '''"""Partial-success + timeout scorer for Franka/Robotiq RJ45 connector-plug."""
import asyncio
import math
import sys
from collections.abc import Mapping
from typing import ClassVar

from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from rj45 import MOUTH_Z, PLUG, PropPose, SETTLE_SECONDS, SOCKET, SOCKET_POSITION, TIP, seating, spawn

SETTLE_DT_S = 0.05
EVAL_TIMEOUT_S = 15.0
RESET_TIMEOUT_S = 20.0


async def prop_pose(world: Generic, name: str) -> PropPose:
    resp = await world.do_command({"command": "get_prop_pose", "prop": name}, timeout=5.0)
    return PropPose.from_result(resp)


class ConnectorPlugLocalTask(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("benchmarks", "connector-plug-local"), "task")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]):
        self = super().new(config, dependencies)
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        return ["sim-world", "gripper"], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.world = dependencies[Generic.get_resource_name("sim-world")]
        self.gripper = dependencies[Gripper.get_resource_name("gripper")]
        self._spawn_pose = spawn(0)
        self._socket_pose = PropPose(SOCKET_POSITION)
        self._reset_metrics()
        self._restart_watcher()

    def _mouth_world(self) -> tuple[float, float, float]:
        return self._socket_pose.in_world((0.0, 0.0, MOUTH_Z))

    def _reset_metrics(self) -> None:
        self.max_displacement_m = 0.0
        self.max_height_gain_m = 0.0
        tip0 = self._spawn_pose.in_world(TIP)
        self.min_port_distance_m = math.dist(tip0, self._mouth_world())

    def _restart_watcher(self) -> None:
        old = getattr(self, "_watcher", None)
        if old is not None:
            old.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._watcher = None
            return
        self._watcher = loop.create_task(self._watch_loop())

    def _observe(self, plug: PropPose, socket: PropPose) -> None:
        self._socket_pose = socket
        self.max_displacement_m = max(self.max_displacement_m, math.dist(plug.position, self._spawn_pose.position))
        self.max_height_gain_m = max(self.max_height_gain_m, plug.position[2] - self._spawn_pose.position[2])
        self.min_port_distance_m = min(self.min_port_distance_m, math.dist(plug.in_world(TIP), socket.in_world((0.0, 0.0, MOUTH_Z))))

    async def _watch_loop(self) -> None:
        while True:
            try:
                plug, socket = await asyncio.gather(prop_pose(self.world, PLUG), prop_pose(self.world, SOCKET))
                self._observe(plug, socket)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(0.05)

    async def close(self) -> None:
        old = getattr(self, "_watcher", None)
        if old is not None:
            old.cancel()

    async def reset(self, seed: int) -> dict[str, object]:
        async with asyncio.timeout(RESET_TIMEOUT_S):
            await self.world.do_command({"command": "reset"}, timeout=10.0)
            await self.world.do_command({"command": "play"}, timeout=10.0)
            await self.gripper.open(timeout=8.0)
            target = spawn(seed)
            await self.world.do_command({
                "command": "set_prop_pose",
                "prop": PLUG,
                "position": list(target.position),
                "orientation_wxyz": list(target.orientation_wxyz),
            }, timeout=8.0)
            self._spawn_pose = target
            self._socket_pose = await prop_pose(self.world, SOCKET)
            self._reset_metrics()
            self._restart_watcher()
            return {"ok": True, "seed": seed, "spawn_position": list(target.position)}

    async def score_now(self) -> dict[str, object]:
        async with asyncio.timeout(EVAL_TIMEOUT_S):
            steps = max(1, round(SETTLE_SECONDS / SETTLE_DT_S))
            first, socket = await asyncio.gather(prop_pose(self.world, PLUG), prop_pose(self.world, SOCKET))
            self._observe(first, socket)
            settled = True
            current = first
            for _ in range(steps):
                await asyncio.sleep(SETTLE_DT_S)
                current = await prop_pose(self.world, PLUG)
                self._observe(current, socket)
                if not current.near(first):
                    settled = False
            fit = seating(current, socket)
            mouth = socket.in_world((0.0, 0.0, MOUTH_Z))
            initial_port_dist = math.dist(self._spawn_pose.in_world(TIP), mouth)
            final_port_dist = math.dist(current.in_world(TIP), mouth)
            progress_frac = max(0.0, min(1.0, 1.0 - self.min_port_distance_m / initial_port_dist))
            return {
                "pass": fit.seated and settled,
                "seated": fit.seated,
                "settled": settled,
                "touched_or_moved": self.max_displacement_m >= 0.015,
                "lifted": self.max_height_gain_m >= 0.018,
                "carried_toward_port": self.min_port_distance_m <= 0.14,
                "near_port": self.min_port_distance_m <= 0.050,
                "partially_inserted": fit.insertion_depth_m >= 0.002 and fit.lateral_error_m <= 0.008,
                "progress_fraction": round(progress_frac, 4),
                "min_port_distance_m": round(self.min_port_distance_m, 5),
                "final_port_distance_m": round(final_port_dist, 5),
                "max_height_gain_m": round(self.max_height_gain_m, 5),
                "max_displacement_m": round(self.max_displacement_m, 5),
                "lateral_error_m": round(fit.lateral_error_m, 6),
                "insertion_depth_m": round(fit.insertion_depth_m, 6),
                "depth_error_m": round(fit.depth_error_m, 6),
                "angular_error_deg": round(fit.angular_error_deg, 3),
            }

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: float | None = None, **kwargs: object) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "eval":
            return await self.score_now()
        if cmd == "reset":
            return await self.reset(int(command.get("seed", 0)))
        raise ValueError(f"unknown command {cmd!r}; expected \'eval\' or \'reset\'")


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11+ required")
    asyncio.run(Module.run_from_registry())
'''


def fixtures_usda() -> str:
    sx, sy, sz = SOCKET_POS
    px, py = PICKUP_XY
    rail_lo = PICKUP_RAIL_Z - 0.002
    boxes = (
        Box("socket_mount", (sx, sy, sz / 2), (0.070, 0.036, sz), (0.28, 0.34, 0.42)),
        Box("plug_stand", (px, py, rail_lo / 2), (0.084, 0.030, rail_lo), (0.34, 0.38, 0.44)),
        Box("rail_minus", (px, py - 0.0093, PICKUP_RAIL_Z - 0.001), (0.084, 0.0114, 0.002), (0.34, 0.38, 0.44)),
        Box("rail_plus", (px, py + 0.0096, PICKUP_RAIL_Z - 0.001), (0.084, 0.0108, 0.002), (0.34, 0.38, 0.44)),
    )
    return "".join(b.usda() for b in boxes)


def generate(
    out: Path,
    target: Path,
    isaac_exe: Path,
    robot_usd: Path,
    *,
    socket_usd: str = f"{NIST_BASE}/rj45_socket.usd",
    plug_usd: str = f"{NIST_BASE}/rj45_plug.usd",
) -> Path:
    assets_out = out / "assets"
    assets_out.mkdir(parents=True, exist_ok=True)
    (assets_out / "bench_socket.usda").write_text(socket_usda(socket_usd))
    (assets_out / "bench_plug.usda").write_text(plug_usda(plug_usd))

    room = (HERE / "assets/butcher-block.usda").read_text()
    idx = room.rfind("}")
    (assets_out / "workcell.usda").write_text(room[:idx] + BENCH.usda() + fixtures_usda() + "}\n")
    shutil.copyfile(HERE / "assets/butcher-block.png", assets_out / "butcher-block.png")
    shutil.copyfile(HERE / "assets/robot.urdf", assets_out / "robot.urdf")
    (assets_out / "robot-parallel-grip.usda").write_text(
        PARALLEL_GRIP_USDA.replace("@./robot.usd@", f"@{robot_usd}@")
    )

    scorer = out / "scorer"
    scorer.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "task-connector-plug/task/rj45.py", scorer / "rj45.py")
    shutil.copyfile(REPO / "task-connector-plug/task/rj45.py", out / "rj45.py")
    (scorer / "main.py").write_text(SCORER_MAIN)
    shutil.copyfile(REPO / "task-connector-plug/task/pyproject.toml", scorer / "pyproject.toml")
    shutil.copyfile(REPO / "task-connector-plug/task/run.sh", scorer / "run.sh")
    (scorer / "run.sh").chmod(0o755)

    assets = target / "assets"
    config = json.loads((HERE / "drawer-stable-base.json").read_text())
    comps = {c["name"]: c["attributes"] for c in config["components"]}
    comps["sim-world"]["usd_stage"] = str(assets / "workcell.usda")
    comps["sim-world"]["physics_dt"] = 1 / 240
    comps["sim-world"]["props"] = [
        {
            "name": "rj45_socket",
            "type": "usd",
            "fixed": True,
            "usd_path": str(assets / "bench_socket.usda"),
            "position": list(SOCKET_POS),
        },
        {
            "name": "connector_workpiece",
            "type": "usd",
            "usd_path": str(assets / "bench_plug.usda"),
            "position": [PICKUP_XY[0], PICKUP_XY[1], PICKUP_ORIGIN_Z + 0.0003],
            "ccd": True,
        },
    ]
    comps["arm"].update(
        usd_path=str(assets / "robot-parallel-grip.usda"),
        kinematics_url=(assets / "robot.urdf").as_uri(),
    )
    config["components"] = [c for c in config["components"] if c["name"] != "pick"]
    for c in config["components"]:
        if c["name"] == "task":
            c["model"] = "benchmarks:connector-plug-local:task"
            c["attributes"] = {}
    for m in config["modules"]:
        if m["name"] == "viam-labs_isaac-sim":
            m["executable_path"] = str(isaac_exe)
        elif m["name"] == "manipulation-tasks-local":
            m["name"] = "connector-plug-local"
            m["executable_path"] = str(target / "scorer/run.sh")
    path = out / "machine.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--target-root", type=Path)
    p.add_argument("--isaac-exe", required=True, type=Path)
    p.add_argument("--robot-usd", required=True, type=Path)
    p.add_argument("--socket-usd", default=f"{NIST_BASE}/rj45_socket.usd")
    p.add_argument("--plug-usd", default=f"{NIST_BASE}/rj45_plug.usd")
    a = p.parse_args()
    print(
        generate(
            a.output.resolve(),
            a.target_root or a.output.resolve(),
            a.isaac_exe,
            a.robot_usd,
            socket_usd=a.socket_usd,
            plug_usd=a.plug_usd,
        )
    )


if __name__ == "__main__":
    main()

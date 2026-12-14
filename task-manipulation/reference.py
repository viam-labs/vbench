from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from typing import Any, Self, cast

from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Pose as ViamPose
from viam.proto.common import PoseInFrame, ResourceName
from viam.proto.service.motion import Constraints, LinearConstraint
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.services.motion import Motion
from viam.utils import ValueTypes, struct_to_dict

from geometry import (
    BLOCK, CUP_BASE, CUPS, DRAWER, DRAWER_BLOCK_SIZE, DRAWER_CLOSED, DRAWER_FLOOR,
    DRAWER_HANDLE, DRAWER_TRAVEL, PROPS, T_BLOCK, T_GOAL, T_MIN_IOU, T_THICKNESS,
    Point, Pose, cup_handle, in_world, t_overlap, wrap, yaw_pose,
)

LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=2, orientation_tolerance_degs=3)])
CLEARANCE = 0.10


def task_name(config: ComponentConfig) -> str:
    name = str(struct_to_dict(config.attributes).get("task", ""))
    if name not in PROPS:
        raise ValueError(f"attributes.task must be one of {', '.join(PROPS)}")
    return name


async def prop_pose(world: Generic, name: str) -> Pose:
    result = await world.do_command({"command": "get_prop_pose", "prop": name})
    pose = cast(Mapping[str, Any], result["pose"])
    x, y, z = map(float, pose["position"])
    qw, qx, qy, qz = map(float, pose["orientation_wxyz"])
    return Pose((x, y, z), (qw, qx, qy, qz))


def raised(point: Point, dz: float = CLEARANCE) -> Point:
    return point[0], point[1], point[2] + dz


class ManipulationReference(Generic, EasyResource):
    MODEL = "awinter:manipulation-tasks:pick"

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        task_name(config)
        return ["sim-world", "gripper", "builtin"], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        policy = cls(config.name)
        policy._lock = asyncio.Lock()
        policy.reconfigure(config, dependencies)
        return policy

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.task = task_name(config)
        self.world = cast(Generic, dependencies[Generic.get_resource_name("sim-world")])
        self.gripper = cast(Gripper, dependencies[Gripper.get_resource_name("gripper")])
        self.motion = cast(Motion, dependencies[Motion.get_resource_name("builtin")])

    async def move(self, stage: str, point: Point, *, linear: bool = False) -> None:
        x, y, z = (v * 1000 for v in point)
        destination = PoseInFrame(reference_frame="world", pose=ViamPose(x=x, y=y, z=z, o_z=-1))
        if not await self.motion.move(self.gripper.name, destination, constraints=LINEAR if linear else None):
            raise RuntimeError(f"{self.task}: cannot complete {stage}")

    async def pose(self, prop: str) -> Pose:
        return await prop_pose(self.world, prop)

    async def open(self) -> None:
        await self.gripper.open()
        await asyncio.sleep(0.30)

    async def grasp(self, point: Point) -> None:
        await self.open()
        await self.move("approach grasp", raised(point))
        await self.move("descend to grasp", point, linear=True)
        await self.gripper.grab()
        await asyncio.sleep(0.45)

    async def transfer(self, name: str, grasp: Point, destination: Point) -> None:
        before = (await self.pose(name)).position
        await self.grasp(grasp)
        await self.move("lift grasped prop", raised(grasp), linear=True)
        lifted = (await self.pose(name)).position
        if lifted[2] - before[2] < 0.04:
            await self.open()
            raise RuntimeError(f"{name} did not lift with the gripper")
        tcp = (await self.motion.get_pose(self.gripper.name, "world")).pose
        offsets = tuple(a - b / 1000 for a, b in zip(lifted, (tcp.x, tcp.y, tcp.z), strict=True))
        release = cast(Point, tuple(a - b for a, b in zip(destination, offsets, strict=True)))
        await self.move("align above destination", raised(release))
        await self.move("lower prop", release, linear=True)
        await self.open()
        await self.move("retreat after release", raised(release), linear=True)

    async def slide_drawer(self, target_y: float) -> None:
        drawer = await self.pose(DRAWER)
        handle = in_world(drawer, DRAWER_HANDLE)
        await self.grasp(handle)
        # Stop just shy of the hard joint stops; allow for measured handle motion.
        end = (handle[0], handle[1] + target_y - drawer.position[1], handle[2])
        await self.move("slide drawer", end, linear=True)
        await self.open()
        await self.move("retreat from handle", raised(end), linear=True)
        if abs((await self.pose(DRAWER)).position[1] - target_y) > 0.006:
            raise RuntimeError("drawer did not follow the gripper")

    async def drawer(self) -> None:
        await self.slide_drawer(DRAWER_CLOSED[1] + DRAWER_TRAVEL - 0.003)
        x, y, z = (await self.pose(DRAWER)).position
        bx, by, bz = (await self.pose(BLOCK)).position
        await self.transfer(BLOCK, (bx, by, bz + 0.006), (x, y, z + DRAWER_FLOOR + DRAWER_BLOCK_SIZE / 2 + 0.002))
        # Keep the placement visible to the task's independent pose watcher before closing.
        await asyncio.sleep(0.20)
        await self.slide_drawer(DRAWER_CLOSED[1] + 0.002)

    async def cups(self) -> None:
        for index in range(1, len(CUPS)):
            upper = await self.pose(CUPS[index])
            x, y, z = (await self.pose(CUPS[index - 1])).position
            await self.transfer(CUPS[index], in_world(upper, cup_handle(index)), (x, y, z + CUP_BASE + 0.001))

    async def push_t(self) -> None:
        # Use the closed fingers as a pusher. Read back the T after each contact,
        # since the displacement and rotation depend on the actual friction and slip.
        await self.gripper.grab()
        await asyncio.sleep(0.30)
        for _ in range(36):
            pose = await self.pose(T_BLOCK)
            if t_overlap(pose) >= T_MIN_IOU and pose.upright:
                return
            if not pose.upright:
                raise RuntimeError("T block tipped during push")
            approach, contact, end = choose_push(pose)
            await self.move("approach push", raised(approach))
            await self.move("descend beside T", approach, linear=True)
            await self.move("touch T", contact, linear=True)
            await self.move("push T", end, linear=True)
            await self.move("retreat from T", raised(end), linear=True)
            await asyncio.sleep(0.12)

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: float | None = None,
                         **kwargs: Any) -> Mapping[str, ValueTypes]:
        if command.get("command") not in ("pick", "trigger"):
            raise ValueError('expected {"command": "pick"}')
        async with asyncio.timeout(timeout), self._lock:
            await {"drawer-open-place-close": self.drawer, "push-t": self.push_t, "stacking-cups": self.cups}[self.task]()
        return {}


def choose_push(pose: Pose) -> tuple[Point, Point, Point]:
    # (surface point XY, inward normal XY); avoid interior T corners and keep
    # multiple contacts per direction so the policy can impart either torque sign.
    contacts = (
        (-0.033, 0.049, 0, -1), (0, 0.049, 0, -1), (0.033, 0.049, 0, -1),
        (0, -0.049, 0, 1), (-0.055, 0.038, 1, 0), (0.055, 0.038, -1, 0),
        (-0.014, -0.028, 1, 0), (0.014, -0.028, -1, 0),
        (-0.037, 0.025, 0, 1), (0.037, 0.025, 0, 1),
    )
    px, py, pz = pose.position
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)

    def objective(candidate: Pose) -> float:
        return math.dist(candidate.position[:2], T_GOAL.position[:2]) + 0.045 * abs(wrap(candidate.yaw - T_GOAL.yaw))

    best = None
    for x, y, dx, dy in contacts:
        world_dx, world_dy = c * dx - s * dy, s * dx + c * dy
        moment = x * dy - (y - 0.015) * dx  # Approximate center of friction of the T.
        for travel in (0.005, 0.012, 0.024, 0.039):
            prediction = yaw_pose((px + travel * world_dx, py + travel * world_dy, pz), pose.yaw + 270 * travel * moment)
            cost = objective(prediction)
            if best is None or cost < best[0]:
                best = cost, x, y, dx, dy, travel
    assert best is not None
    _, x, y, dx, dy, travel = best
    height = T_THICKNESS * 0.62 - pz
    return tuple(in_world(pose, (x + d * dx, y + d * dy, height)) for d in (-0.035, -0.010, travel - 0.010))

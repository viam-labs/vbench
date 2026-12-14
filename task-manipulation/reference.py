from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from typing import Any, Self, cast

from viam.components.arm import Arm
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
    BLOCK, CUP_BASE, CUP_BASE_XY, CUP_FLARE, CUP_HEIGHT, CUP_RADII, CUPS, DRAWER, DRAWER_BLOCK_SIZE, DRAWER_CLOSED, DRAWER_FLOOR,
    DRAWER_HANDLE, DRAWER_TRAVEL, PROPS, T_BLOCK, T_GOAL, T_MIN_IOU, T_THICKNESS,
    Point, Pose, cup_handle, in_world, t_overlap, wrap, yaw_pose,
)

LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=2, orientation_tolerance_degs=3)])
CLEARANCE = 0.10
# rc4 Lite6 outer_tip: pad centre 12.05 mm beyond the finger joint,
# not at the nominal end of the tool. Half the pad length is 7.375 mm.
PAD_ABOVE_TCP = 0.0836 - (0.0543 + 0.01205)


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


class CupDropped(RuntimeError):
    """A measured loss of the cup, not a motion or telemetry error."""


def cup_nested(lower: Pose, upper: Pose) -> bool:
    return (upper.upright and math.dist(lower.position[:2], upper.position[:2]) <= 0.003
            and abs(upper.position[2] - lower.position[2] - CUP_BASE) <= 0.003)


class ManipulationReference(Generic, EasyResource):
    MODEL = "benchmarks:manipulation-tasks:pick"

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        dependencies = ["sim-world", "gripper", "builtin"]
        if task_name(config) == "stacking-cups":
            dependencies.append("arm")
        return dependencies, []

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
        if self.task == "stacking-cups":
            self.arm = cast(Arm, dependencies[Arm.get_resource_name("arm")])

    async def move(self, stage: str, point: Point, *, linear: bool = False, theta: float = 0) -> None:
        x, y, z = (v * 1000 for v in point)
        destination = PoseInFrame(reference_frame="world", pose=ViamPose(x=x, y=y, z=z, o_z=-1, theta=theta))
        try:
            moved = await self.motion.move(self.gripper.name, destination, constraints=LINEAR if linear else None)
        except Exception as exc:
            raise RuntimeError(f"{self.task}: {stage} at {point} failed: {exc}") from exc
        if not moved:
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
        await self.move("align above destination", raised(release), linear=True)
        await self.move("lower prop", release, linear=True)
        await self.open()
        await self.move("retreat after release", raised(release), linear=True)

    async def slide_drawer(self, target_y: float) -> None:
        drawer = await self.pose(DRAWER)
        # Keep the TCP above the 81 mm cabinet top. Even the distal 10 mm
        # of the pads straddle the handle (top 104.5 mm) at this height.
        handle = raised(in_world(drawer, DRAWER_HANDLE), -0.007)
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
        # Overlap the upper face while keeping the finger bases clear of it.
        tcp = (bx, by, bz + 0.009 - PAD_ABOVE_TCP)
        await self.transfer(BLOCK, tcp, (x, y, z + DRAWER_FLOOR + DRAWER_BLOCK_SIZE / 2 + 0.002))
        # Keep the placement visible to the task's independent pose watcher before closing.
        await asyncio.sleep(0.20)
        await self.slide_drawer(DRAWER_CLOSED[1] + 0.002)

    async def _tcp(self) -> Point:
        pose = (await self.motion.get_pose(self.gripper.name, "world")).pose
        return pose.x / 1000, pose.y / 1000, pose.z / 1000

    async def _cup_offset(self, name: str) -> Point:
        cup, tcp = await asyncio.gather(self.pose(name), self._tcp())
        x, y, z = cup.position
        return x - tcp[0], y - tcp[1], z - tcp[2]

    async def _carry(self, name: str, stage: str, target: Point, theta: float, grip: Point) -> Point:
        motion = asyncio.create_task(self.move(stage, target, linear=True, theta=theta))
        try:
            while True:
                done, _ = await asyncio.wait({motion}, timeout=0.04)
                if done:
                    await motion  # Propagate planner errors; never retry them as drops.
                offset = await self._cup_offset(name)
                # A pad is 14.75 mm tall. The measured cup centre also moves
                # laterally as the off-centre grip pitches under load.
                if abs(offset[2] - grip[2]) > 0.015 or math.dist(offset[:2], grip[:2]) > 0.020:
                    raise CupDropped(f"{name} slipped during {stage}: {grip} -> {offset}")
                if done:
                    return offset
        finally:
            if not motion.done():
                motion.cancel()
                await asyncio.gather(motion, return_exceptions=True)
                await self.arm.stop()
                async with asyncio.timeout(5):
                    while await self.arm.is_moving():
                        await asyncio.sleep(0.04)

    async def _place_cup(self, index: int, upper: Pose, lower: Pose) -> None:
        name = CUPS[index]
        # Downward theta rotates clockwise. Align the wide pads radially
        # with the 30 mm tab, including yaw changes after a failed pinch.
        theta = math.degrees(math.remainder(math.pi / 2 - upper.yaw, math.pi))
        tcp = raised(in_world(upper, cup_handle(index)), 0.00575 - PAD_ABOVE_TCP)
        await self.open()
        await self.move("approach cup", raised(tcp, 0.075), theta=theta)
        await self.move("descend to tab", tcp, linear=True, theta=theta)
        await self.gripper.grab()
        await asyncio.sleep(0.45)
        grip = await self._cup_offset(name)
        try:
            lifted = await self._carry(name, "lift cup", raised(tcp, 0.075), theta, grip)
            x, y, z = lower.position
            above = x - lifted[0], y - lifted[1], z + 0.075 - lifted[2]
            carried = await self._carry(name, "transport cup", above, theta, grip)
            release = x - carried[0], y - carried[1], z + CUP_BASE + 0.001 - carried[2]
            if index == 2:
                release = await self._align_cup(index, release, z, carried, theta, grip)
            await self._carry(name, "nest cup", release, theta, grip)
        except CupDropped:
            await self.open()
            await self.move("clear dropped cup", raised(await self._tcp(), 0.075), linear=True, theta=theta)
            raise
        await self.open()
        await self.move("clear nested cup", raised(release, 0.075), linear=True, theta=theta)

    async def _align_cup(self, index: int, release: Point, lower_z: float,
                         carried: Point, theta: float, grip: Point) -> Point:
        name, receiver_name = CUPS[index], CUPS[index - 1]
        aim = release[0], release[1], lower_z + CUP_HEIGHT + 0.014 - carried[2]
        await self._carry(name, "approach rim", aim, theta, grip)
        for step in range(4):
            held, receiver, tcp = await asyncio.gather(self.pose(name), self.pose(receiver_name), self._tcp())
            dx, dy, dz = (b - a for a, b in zip(held.position, receiver.position, strict=True))
            if -dz < CUP_HEIGHT + 0.008:
                raise CupDropped("insufficient rim clearance during alignment")
            error = math.hypot(dx, dy)
            if error < 0.0008 or step == 3:
                if error > 0.003:
                    raise RuntimeError("alignment did not converge over rim")
                # Keep XY fixed once the cup descends into the rim.
                return aim[0], aim[1], tcp[2] + dz + CUP_BASE + 0.001
            gain = min(0.9, 0.004 / error)
            aim = aim[0] + gain * dx, aim[1] + gain * dy, aim[2]
            await self._carry(name, "center over receiver", aim, theta, grip)
        raise AssertionError("alignment loop must return or raise")

    async def _wait_nested(self, index: int) -> bool:
        clock = asyncio.get_running_loop().time
        deadline = clock() + 4
        anchor: tuple[Pose, ...] = ()
        stable = 0
        async with asyncio.timeout(6):
            while True:
                sample = tuple(await asyncio.gather(*(self.pose(c) for c in CUPS[:index + 1])))
                base = sample[0]
                marker = math.dist(base.position[:2], CUP_BASE_XY)
                pairs = tuple(zip(sample, sample[1:]))
                if (marker > 0.04 or any(math.dist(a.position[:2], b.position[:2]) > 0.04 for a, b in pairs)
                        or any(math.hypot(*p.orientation[1:3]) > math.sin(math.radians(20)) for p in sample)):
                    return False
                nested = (marker <= 0.012 and abs(base.position[2]) <= 0.003 and base.upright
                          and all(cup_nested(a, b) for a, b in pairs))
                if not nested:
                    stable = 0
                elif not stable or not all(a.near(b) for a, b in zip(anchor, sample, strict=True)):
                    anchor, stable = sample, 1
                else:
                    stable += 1
                if stable >= 5:
                    return True
                if clock() >= deadline:
                    return False
                await asyncio.sleep(0.05)

    async def _stack_top(self, index: int) -> Pose:
        top = await self.pose(CUPS[0])
        if not top.upright or math.dist(top.position[:2], CUP_BASE_XY) > 0.012 or abs(top.position[2]) > 0.003:
            raise RuntimeError("large cup displaced from marker")
        for i in range(1, index):
            upper = await self.pose(CUPS[i])
            if not cup_nested(top, upper):
                raise RuntimeError(f"{CUPS[i]} no longer nested")
            top = upper
        return top

    async def cups(self) -> None:
        for index in range(1, len(CUPS)):
            name = CUPS[index]
            for attempt in range(3):
                lower = await self._stack_top(index)
                upper = await self.pose(name)
                if cup_nested(lower, upper):
                    break
                # Re-pick only upright, grounded cups clear of the stack.
                clearance = CUP_RADII[0] + CUP_RADII[index] + 2 * CUP_FLARE
                if (not upper.upright or abs(upper.position[2]) > 0.003
                        or math.dist(lower.position[:2], upper.position[:2]) < clearance):
                    raise RuntimeError(f"{name} unsafe to regrasp at {upper}")
                try:
                    await self._place_cup(index, upper, lower)
                except CupDropped as exc:
                    if attempt == 2:
                        raise RuntimeError(f"{name}: three attempts exhausted") from exc
                    continue
                if not await self._wait_nested(index):
                    raise RuntimeError(f"{name} did not nest after release")
                break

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
            approach, end = choose_push(pose)
            await self.move("approach push", raised(approach, 0.04))
            await self.move("descend beside T", approach, linear=True)
            await self.move("push T", end, linear=True)
            await self.move("retreat from T", raised(end, 0.04), linear=True)
            await asyncio.sleep(0.12)

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: float | None = None,
                         **kwargs: Any) -> Mapping[str, ValueTypes]:
        if command.get("command") not in ("pick", "trigger"):
            raise ValueError('expected {"command": "pick"}')
        async with asyncio.timeout(timeout), self._lock:
            await {"drawer-open-place-close": self.drawer, "push-t": self.push_t, "stacking-cups": self.cups}[self.task]()
        return {}


def choose_push(pose: Pose) -> tuple[Point, Point]:
    # (surface point XY, inward normal XY). Use short strokes: a long
    # push lets the T rotate out from under the pusher.
    contacts = (
        (-0.033, 0.049, 0, -1), (0, 0.049, 0, -1), (0.033, 0.049, 0, -1),
        (0, -0.049, 0, 1), (-0.055, 0.038, 1, 0), (0.055, 0.038, -1, 0),
        (-0.014, -0.028, 1, 0), (0.014, -0.028, -1, 0),
        (-0.037, 0.025, 0, 1), (0.037, 0.025, 0, 1),
    )
    px, py, pz = pose.position
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    height = T_THICKNESS / 4 - pz
    best = None
    for x, y, dx, dy in contacts:
        wx, wy = c * dx - s * dy, s * dx + c * dy
        moment = x * dy - (y - 0.015) * dx
        # Closed wide fingers span +/-14.5 mm in Y, +/-5 mm in X.
        radius = 0.005 * abs(wx) + 0.0145 * abs(wy)
        approach = in_world(pose, (x - (radius + 0.009) * dx, y - (radius + 0.009) * dy, height))
        for travel in (0.003, 0.006, 0.012, 0.024, 0.039):
            end = in_world(pose, (x + (travel - radius) * dx, y + (travel - radius) * dy, height))
            # Downward wrist: 83.6 mm tool + 61.5 mm wrist, shoulder at
            # 243.3 mm. Leave margin inside the 200 + hypot(87,227.6) mm reach.
            if any(math.hypot(a, b, z - 0.0982) > 0.425 for a, b, z in (approach, end)):
                continue
            prediction = yaw_pose((px + travel * wx, py + travel * wy, pz), pose.yaw + 270 * travel * moment)
            cost = math.dist(prediction.position[:2], T_GOAL.position[:2]) + 0.045 * abs(wrap(prediction.yaw - T_GOAL.yaw))
            if best is None or cost < best[0]:
                best = cost, approach, end
    if best is None:
        raise RuntimeError(f"no reachable push at {pose}")
    return best[1], best[2]

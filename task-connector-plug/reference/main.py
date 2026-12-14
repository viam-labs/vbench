import asyncio
import math
from collections.abc import Mapping
from typing import Any, Self, cast

from rj45 import (
    GRASP,
    PLUG,
    SOCKET,
    Point,
    PropPose,
    add,
    rotate,
    seated_pose,
    seating,
    sub,
)
from viam.components.component_base import ValueTypes
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Pose, PoseInFrame, ResourceName
from viam.proto.service.motion import Constraints, LinearConstraint
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.services.motion import Motion

APPROACH_CLEARANCE = 0.085
RELEASE_CLEARANCE = 0.0004
# Isaac 5 Lite6: finger joint z=54.3 mm; rc4 pad centre z=12.05 mm
# and depth=14.75 mm in the finger. The configured TCP is at 83.6 mm.
# Align the distal pad edge, not the TCP, with the NIST grasp feature.
PAD_TO_TCP = 0.0836 - (0.0543 + 0.01205 + 0.01475 / 2)
JAW_TIMEOUT = 10.0
JAW_POLL_INTERVAL = 0.04
JAW_OPEN_SECONDS = 0.25
JAW_CLOSE_SECONDS = 0.60
LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=0.35, orientation_tolerance_degs=0.6)])


class ConnectorPlugReference(Generic, EasyResource):
    MODEL = "awinter:connector-plug-reference:pick"

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        return ["sim-world", "gripper", "builtin"], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        pick = cls(config.name)
        pick._lock = asyncio.Lock()
        pick.reconfigure(config, dependencies)
        return pick

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.world = cast(Generic, dependencies[Generic.get_resource_name("sim-world")])
        self.gripper = cast(Gripper, dependencies[Gripper.get_resource_name("gripper")])
        self.motion = cast(Motion, dependencies[Motion.get_resource_name("builtin")])

    async def _pose(self, prop: str) -> PropPose:
        result = await self.world.do_command({"command": "get_prop_pose", "prop": prop})
        return PropPose.from_result(result)

    async def _move(self, stage: str, point: Point, *, linear: bool = False, theta: float = 0.0) -> None:
        x, y, z = (coord * 1000 for coord in point)
        destination = PoseInFrame(
            reference_frame="world",
            pose=Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=theta),
        )
        if not await self.motion.move(self.gripper.name, destination, constraints=LINEAR if linear else None):
            raise RuntimeError(f"connector-plug: motion could not complete {stage}")

    async def _offset(self, plug: PropPose) -> Point:
        tcp = (await self.motion.get_pose(self.gripper.name, "world")).pose
        return sub(plug.position, (tcp.x / 1000, tcp.y / 1000, tcp.z / 1000))

    async def _sim_time(self) -> float:
        status = await self.world.do_command({"command": "status"})
        if not status.get("playing"):
            raise RuntimeError("connector-plug: physics paused while waiting for Lite6 jaws")
        return float(cast(Any, status["sim_time"]))

    async def _wait_for_jaws(self, seconds: float) -> None:
        # Lite6 returns immediately, and rc4's measured holding RPC depends on
        # PhysX contact tensors. Give the jaw drive time in physics steps and
        # check the object's actual lift instead of trusting the Grab result.
        start = await self._sim_time()
        try:
            async with asyncio.timeout(JAW_TIMEOUT):
                while await self._sim_time() - start < seconds:
                    await asyncio.sleep(JAW_POLL_INTERVAL)
        except TimeoutError as exc:
            raise RuntimeError("connector-plug: physics did not advance while waiting for Lite6 jaws") from exc

    async def _open_gripper(self) -> None:
        await self.gripper.open()
        await self._wait_for_jaws(JAW_OPEN_SECONDS)

    async def _seat_connector(self) -> None:
        await self._open_gripper()
        plug, socket = await self._pose(PLUG), await self._pose(SOCKET)
        target = seated_pose(socket)
        grasp = plug.in_world(add(GRASP, (0.0, 0.0, -PAD_TO_TCP)))
        hover = add(grasp, (0.0, 0.0, APPROACH_CLEARANCE))
        await self._move("approach above plug", hover)
        await self._move("grasp descent", grasp, linear=True)
        if not await self.gripper.grab():
            raise RuntimeError("connector-plug: gripper rejected the grasp command")
        await self._wait_for_jaws(JAW_CLOSE_SECONDS)

        await self._move("lift plug", hover, linear=True)
        lifted = await self._pose(PLUG)
        rise = lifted.position[2] - plug.position[2]
        if rise < 0.05:
            await self.gripper.open()
            raise RuntimeError(f"connector-plug: plug rose only {rise * 1000:.1f} mm during an 85 mm lift")
        # Correct the measured pick-induced yaw before descending. At the
        # downward pole, positive Viam theta gives negative world yaw.
        axis = rotate(lifted.orientation_wxyz, (1.0, 0.0, 0.0))
        desired_axis = rotate(socket.orientation_wxyz, (1.0, 0.0, 0.0))
        yaw_err = math.remainder(math.atan2(axis[1], axis[0]) - math.atan2(desired_axis[1], desired_axis[0]), math.tau)
        turn = (math.cos(yaw_err / 2), 0.0, 0.0, -math.sin(yaw_err / 2))
        theta = math.degrees(yaw_err)
        above_root = socket.in_world((0.0, 0.0, APPROACH_CLEARANCE))
        await self._move("align above socket", sub(above_root, rotate(turn, await self._offset(lifted))), theta=theta)
        aligned = await self._pose(PLUG)
        if seating(aligned, socket).angular_error_deg > 1.5:
            await self.gripper.open()
            raise RuntimeError("connector-plug: plug tilted or slipped during the grasp; cannot enter the keyed cavity")
        offset = await self._offset(aligned)
        above = sub(above_root, offset)
        entry = sub(socket.in_world((0.0, 0.0, 0.016)), offset)
        release = sub(target.in_world((0.0, 0.0, RELEASE_CLEARANCE)), offset)
        await self._move("approach cavity mouth", entry, linear=True, theta=theta)
        # Descend in a straight line without intentional interference or a
        # teleport, then release for the final sub-mm of gravity seating.
        await self._move("insert into socket", release, linear=True, theta=theta)
        await self._open_gripper()
        await self._move("retreat from socket", above, linear=True, theta=theta)

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: float | None = None, **kwargs: Any
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") not in ("pick", "trigger"):
            raise ValueError('expected {"command": "pick"}')
        async with asyncio.timeout(timeout), self._lock:
            await self._seat_connector()
            plug, socket = await self._pose(PLUG), await self._pose(SOCKET)
        return {
            "position_m": list(plug.position),
            "distance_m": math.dist(plug.position, seated_pose(socket).position),
        }


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

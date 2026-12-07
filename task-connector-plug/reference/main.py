import asyncio
import math
from collections.abc import Mapping
from typing import Any, Self, cast

from viam.components.arm import Arm, JointPositions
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

Point = tuple[float, float, float]
HOME_JOINTS_DEG = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
RECEPTACLE_TARGET = (0.320, -0.140, 0.048)
APPROACH_CLEARANCE = 0.120
# Grasp near the upper half of the 56mm tall workpiece so jaws stay well above the receptacle rim (z=0.050).
GRASP_TOP_OFFSET = 0.014
RELEASE_CLEARANCE = 0.004
LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=3, orientation_tolerance_degs=3)])


class ConnectorPlugReference(Generic, EasyResource):
    MODEL = "awinter:connector-plug-reference:pick"

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        return ["sim-world", "arm", "gripper", "builtin"], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        pick = cls(config.name)
        pick._lock = asyncio.Lock()
        pick.reconfigure(config, dependencies)
        return pick

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.world = cast(Generic, dependencies[Generic.get_resource_name("sim-world")])
        self.arm = cast(Arm, dependencies[Arm.get_resource_name("arm")])
        self.gripper = cast(Gripper, dependencies[Gripper.get_resource_name("gripper")])
        self.motion = cast(Motion, dependencies[Motion.get_resource_name("builtin")])

    async def _workpiece_center(self) -> Point:
        response = await self.world.do_command({"command": "get_prop_pose", "prop": "connector_workpiece"})
        pose = cast(Mapping[str, Any], response["pose"])
        x, y, z = map(float, pose["position"])
        return x, y, z

    async def _move(self, stage: str, point: Point, *, linear: bool = False) -> None:
        x, y, z = (coord * 1000 for coord in point)
        destination = PoseInFrame(
            reference_frame="world",
            pose=Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=-1, theta=0),
        )
        if not await self.motion.move(self.gripper.name, destination, constraints=LINEAR if linear else None):
            raise RuntimeError(f"connector-plug: motion could not complete {stage}")

    async def _seat_connector(self) -> Point:
        await self.gripper.open()
        await asyncio.sleep(0.25)
        await self.arm.move_to_joint_positions(JointPositions(values=HOME_JOINTS_DEG))

        x, y, z = await self._workpiece_center()
        hover = (x, y, z + APPROACH_CLEARANCE)
        grasp = (x, y, z + GRASP_TOP_OFFSET)

        await self._move("approach above workpiece", hover)
        await self._move("grasp descent", grasp, linear=True)
        await self.gripper.grab()
        await asyncio.sleep(0.6)

        await self._move("lift workpiece", hover, linear=True)
        lifted = await self._workpiece_center()
        if lifted[2] - z < 0.04:
            await self.gripper.open()
            raise RuntimeError("connector-plug: workpiece did not follow gripper during lift")

        tcp = (await self.motion.get_pose(self.gripper.name, "world")).pose
        offset = (lifted[0] - tcp.x / 1000, lifted[1] - tcp.y / 1000, lifted[2] - tcp.z / 1000)
        tx, ty, tz = (target - delta for target, delta in zip(RECEPTACLE_TARGET, offset, strict=True))

        above_receptacle = (tx, ty, tz + APPROACH_CLEARANCE)
        seat_pose = (tx, ty, tz + RELEASE_CLEARANCE)

        await self._move("align above receptacle", above_receptacle)
        await self._move("seat into receptacle", seat_pose, linear=True)
        await self.gripper.open()
        await asyncio.sleep(0.4)
        await self._move("retreat from receptacle", above_receptacle, linear=True)
        await self.arm.move_to_joint_positions(JointPositions(values=HOME_JOINTS_DEG))
        return await self._workpiece_center()

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: float | None = None, **kwargs: Any
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") not in ("pick", "trigger"):
            raise ValueError('expected {"command": "pick"}')
        async with asyncio.timeout(timeout), self._lock:
            position = await self._seat_connector()
        return {
            "position_m": list(position),
            "distance_m": math.dist(position, RECEPTACLE_TARGET),
        }


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

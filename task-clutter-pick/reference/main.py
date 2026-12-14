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
TRAY_DROP_POINT = (0.30, -0.22, 0.13)
TRAY_HOVER_POINT = (0.30, -0.22, 0.24)
APPROACH_CLEARANCE = 0.14
GRASP_Z_OFFSET = -0.002
LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=5, orientation_tolerance_degs=5)])


class ClutterPickReference(Generic, EasyResource):
    MODEL = "benchmarks:clutter-pick-reference:pick"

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

    async def _target_center(self) -> Point:
        response = await self.world.do_command({"command": "get_prop_pose", "prop": "target_block"})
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
            raise RuntimeError(f"clutter-pick: motion could not complete {stage}")

    async def _pick_into_tray(self) -> Point:
        await self.gripper.open()
        await asyncio.sleep(0.25)
        await self.arm.move_to_joint_positions(JointPositions(values=HOME_JOINTS_DEG))

        x, y, z = await self._target_center()
        hover = (x, y, z + APPROACH_CLEARANCE)
        grasp = (x, y, max(0.013, z + GRASP_Z_OFFSET))

        await self._move("approach above target", hover)
        await self._move("grasp descent", grasp, linear=True)
        await self.gripper.grab()
        await asyncio.sleep(0.6)

        await self._move("lift from clutter", hover, linear=True)
        lifted = await self._target_center()
        if lifted[2] - z < 0.04:
            await self.gripper.open()
            raise RuntimeError("clutter-pick: target block was not lifted")

        await self._move("carry above tray", TRAY_HOVER_POINT)
        await self._move("lower into tray", TRAY_DROP_POINT, linear=True)
        await self.gripper.open()
        await asyncio.sleep(0.4)
        await self._move("retreat above tray", TRAY_HOVER_POINT, linear=True)
        await self.arm.move_to_joint_positions(JointPositions(values=HOME_JOINTS_DEG))
        return await self._target_center()

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: float | None = None, **kwargs: Any
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") not in ("pick", "trigger"):
            raise ValueError('expected {"command": "pick"}')
        async with asyncio.timeout(timeout), self._lock:
            position = await self._pick_into_tray()
        return {
            "position_m": list(position),
            "distance_m": math.hypot(position[0] - TRAY_DROP_POINT[0], position[1] - TRAY_DROP_POINT[1]),
        }


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

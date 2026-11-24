import asyncio
import math
from collections.abc import Mapping
from typing import Any, Self, cast

from viam.components.arm import Arm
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
# Meters, matching the OMTS scene and the task scorer's billet center.
VISE_CENTER = (-0.525, -0.300, 1.2228)
APPROACH_HEIGHT = 0.100
RELEASE_GAP = 0.004
LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=2, orientation_tolerance_degs=2)])


class OmtsPick(Generic, EasyResource):
    MODEL = "awinter:omts-example:pick"

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        return ["sim-world", "cnc-cover", "gripper", "builtin"], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        pick = cls(config.name)
        pick._lock = asyncio.Lock()
        pick.reconfigure(config, dependencies)
        return pick

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.world = cast(Generic, dependencies[Generic.get_resource_name("sim-world")])
        self.cover = cast(Arm, dependencies[Arm.get_resource_name("cnc-cover")])
        self.gripper = cast(Gripper, dependencies[Gripper.get_resource_name("gripper")])
        self.motion = cast(Motion, dependencies[Motion.get_resource_name("builtin")])

    async def _stock_center(self) -> Point:
        response = await self.world.do_command({"command": "get_prop_pose", "prop": "raw_stock"})
        pose = cast(Mapping[str, Any], response["pose"])
        x, y, z = map(float, pose["position"])
        return x, y, z

    async def _move(self, stage: str, point: Point, *, linear: bool = False) -> None:
        x, y, z = (coordinate * 1000 for coordinate in point)
        # Tool +Z points down, with the jaw opening aligned to the billet's short Y axis.
        destination = PoseInFrame(reference_frame="world", pose=Pose(x=x, y=y, z=z, o_z=-1, theta=0))
        if not await self.motion.move(self.gripper.name, destination, constraints=LINEAR if linear else None):
            raise RuntimeError(f"OMTS pick: motion could not complete {stage}")

    async def _pick_and_place(self) -> Point:
        # The benchmark reset leaves the billet flat and aligned to world axes.
        joints = (await self.cover.get_joint_positions()).values
        if len(joints) != 1 or not abs(joints[0]) <= 1:
            raise RuntimeError("OMTS pick requires the CNC cover fully open")
        stock = await self._stock_center()
        x, y, z = stock
        hover = (x, y, z + APPROACH_HEIGHT)
        await self.gripper.open()
        await self._move("infeed approach", hover)
        await self._move("grasp descent", stock, linear=True)
        if not await self.gripper.grab():
            await self.gripper.open()
            await self._move("retreat after missed grasp", hover, linear=True)
            raise RuntimeError("OMTS pick: gripper did not grasp the billet")
        await self._move("billet lift", hover, linear=True)

        lifted = await self._stock_center()
        if lifted[2] - z < APPROACH_HEIGHT / 2:
            raise RuntimeError("OMTS pick: billet did not follow the gripper during lift")
        # Correct for contact offset instead of assuming Isaac's physical grip point
        # is exactly the configured TCP. The transfer holds tool orientation fixed.
        tcp = (await self.motion.get_pose(self.gripper.name, "world")).pose
        offset = (lifted[0] - tcp.x / 1000, lifted[1] - tcp.y / 1000, lifted[2] - tcp.z / 1000)
        px, py, pz = (target - delta for target, delta in zip(VISE_CENTER, offset, strict=True))
        above_vise = (px, py, pz + APPROACH_HEIGHT)
        await self._move("transfer above vise", above_vise)
        await self._move("vise descent", (px, py, pz + RELEASE_GAP), linear=True)
        await self.gripper.open()
        await self._move("clear vise", above_vise, linear=True)
        return await self._stock_center()

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: float | None = None, **kwargs: Any
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") != "pick":
            raise ValueError("expected {\"command\": \"pick\"}")
        async with asyncio.timeout(timeout), self._lock:
            position = await self._pick_and_place()
        return {"position_m": list(position), "distance_m": math.dist(position, VISE_CENTER)}


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

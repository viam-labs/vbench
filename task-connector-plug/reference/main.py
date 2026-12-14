import asyncio
import math
from collections.abc import Mapping
from typing import Any, Self, cast

from lite6 import joint_step, tcp_jacobian
from rj45 import (
    GRASP,
    PLUG,
    SOCKET,
    Point,
    PropPose,
    Quaternion,
    add,
    conjugate,
    multiply,
    rotate,
    seated_pose,
    seating,
    sub,
)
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

APPROACH_CLEARANCE = 0.085
MOUTH_CLEARANCE = 0.019
# Keep strokes short through the native cavity, then leave the last 0.5 mm to gravity.
INSERTION_HEIGHTS = (0.018, 0.016, 0.014, 0.012, 0.010, 0.008, 0.006, 0.004, 0.002, 0.0005)
SERVO_MAX_STEPS = 18
SERVO_STEP_RAD = 0.006
SERVO_MAX_TRACKING_ERROR_RAD = 0.035
# The Lite6 palm hits the plug's top before its short fingers reach the
# NIST body grasp. Pinch the straight 4.98 mm strain relief (57.106–77.106
# mm) instead. Leave 2 mm extra clearance for wrist tracking error.
PAD_TO_TCP = 0.0836 - (0.0543 + 0.01205)
PICKUP_TCP = (GRASP[0], GRASP[1], 0.067106 + 0.002 - PAD_TO_TCP)
JAW_TIMEOUT = 10.0
JAW_POLL_INTERVAL = 0.04
JAW_OPEN_SECONDS = 0.25
JAW_CLOSE_SECONDS = 0.60
LINEAR = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=0.35, orientation_tolerance_degs=0.6)])


def _z_rotation(angle: float) -> Quaternion:
    return math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)


def _direction_rotation(x: float, y: float, z: float) -> Quaternion:
    # Match RDK's orientation-vector convention: within its pole radius,
    # theta is measured at zero longitude, without losing the tilt axis.
    radial = math.hypot(x, y)
    lon = math.atan2(y, x) if radial > 1e-8 else 0.0
    lat = math.atan2(radial, z)
    base = multiply(_z_rotation(lon), (math.cos(lat / 2), 0.0, math.sin(lat / 2), 0.0))
    if 1 - abs(z) / math.hypot(radial, z) <= 0.0001:
        return multiply(base, _z_rotation(-lon if z > 0 else lon))
    return base


def _pose_orientation(pose: Pose) -> Quaternion:
    return multiply(_direction_rotation(pose.o_x, pose.o_y, pose.o_z), _z_rotation(math.radians(pose.theta)))


def _orientation_vector(q: Quaternion) -> tuple[float, float, float, float]:
    x, y, z = rotate(q, (0.0, 0.0, 1.0))
    if math.hypot(x, y) < 1e-8:
        x, y, z = 0.0, 0.0, math.copysign(1.0, z)
    w, _, _, k = multiply(conjugate(_direction_rotation(x, y, z)), q)
    theta = math.remainder(2 * math.degrees(math.atan2(k, w)), 360.0)
    return x, y, z, theta


class ConnectorPlugReference(Generic, EasyResource):
    MODEL = "benchmarks:connector-plug-reference:pick"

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

    async def _pose(self, prop: str) -> PropPose:
        result = await self.world.do_command({"command": "get_prop_pose", "prop": prop})
        return PropPose.from_result(result)

    async def _move(
        self, stage: str, point: Point, *, linear: bool = False,
        orientation: tuple[float, float, float, float] = (0.0, 0.0, -1.0, 90.0),
    ) -> None:
        x, y, z = (coord * 1000 for coord in point)
        ox, oy, oz, theta = orientation
        destination = PoseInFrame(
            reference_frame="world",
            pose=Pose(x=x, y=y, z=z, o_x=ox, o_y=oy, o_z=oz, theta=theta),
        )
        if not await self.motion.move(self.gripper.name, destination, constraints=LINEAR if linear else None):
            raise RuntimeError(f"connector-plug: motion could not complete {stage}")

    async def _tcp(self) -> PropPose:
        tcp = (await self.motion.get_pose(self.gripper.name, "world")).pose
        return PropPose((tcp.x / 1000, tcp.y / 1000, tcp.z / 1000), _pose_orientation(tcp))

    async def _sim_time(self) -> float:
        status = await self.world.do_command({"command": "status"})
        if not status.get("playing"):
            raise RuntimeError("connector-plug: physics paused while waiting for Lite6 jaws")
        return float(cast(Any, status["sim_time"]))

    async def _wait_for_physics(self, seconds: float) -> None:
        start = await self._sim_time()
        try:
            async with asyncio.timeout(JAW_TIMEOUT):
                while await self._sim_time() - start < seconds:
                    await asyncio.sleep(JAW_POLL_INTERVAL)
        except TimeoutError as exc:
            raise RuntimeError("connector-plug: simulator physics stopped advancing") from exc

    async def _open_gripper(self) -> None:
        await self.gripper.open()
        await self._wait_for_physics(JAW_OPEN_SECONDS)

    async def _seat_connector(self) -> None:
        await self._open_gripper()
        plug, socket = await self._pose(PLUG), await self._pose(SOCKET)
        target = seated_pose(socket)
        grasp = plug.in_world(PICKUP_TCP)
        hover = add(grasp, (0.0, 0.0, APPROACH_CLEARANCE))
        # Close along X so the pads oppose pitching about the narrow shaft.
        await self._move("approach above plug", hover)
        await self._move("grasp descent", grasp, linear=True)
        if not await self.gripper.grab():
            raise RuntimeError("connector-plug: gripper rejected the grasp command")
        # Lite6 Grab acknowledges immediately; the subsequent lift is the
        # physical grip check, not the unsupported rc4 contact-tensor RPC.
        await self._wait_for_physics(JAW_CLOSE_SECONDS)

        await self._move("lift plug", hover, linear=True)
        lifted = await self._pose(PLUG)
        rise = lifted.position[2] - plug.position[2]
        if rise < 0.05:
            await self.gripper.open()
            raise RuntimeError(f"connector-plug: plug rose only {rise * 1000:.1f} mm during an 85 mm lift")
        tcp = await self._tcp()
        offset = sub(lifted.position, tcp.position)
        await self._move("transfer above socket", sub(socket.in_world((0.0, 0.0, APPROACH_CLEARANCE)), offset),
                         linear=True)

        # Re-measure after transfer. The grasp fixes the plug to the tool at
        # an imperfect angle, so correct both tilt and yaw before entering.
        aligned = await self._pose(PLUG)
        tcp = await self._tcp()
        correction = multiply(target.orientation_wxyz, conjugate(aligned.orientation_wxyz))
        orientation = _orientation_vector(multiply(correction, tcp.orientation_wxyz))
        offset = rotate(correction, sub(aligned.position, tcp.position))
        goal = socket.in_world((0.0, 0.0, MOUTH_CLEARANCE))
        await self._move("approach cavity mouth", sub(goal, offset), orientation=orientation)
        try:
            tcp = await self._insert(socket, target)
        except RuntimeError:
            await self.arm.stop()
            raise
        await self._open_gripper()
        above = add(tcp.position, rotate(socket.orientation_wxyz, (0.0, 0.0, APPROACH_CLEARANCE)))
        await self._move("retreat from socket", above, linear=True, orientation=_orientation_vector(tcp.orientation_wxyz))

    async def _joints(self) -> list[float]:
        return [math.radians(joint) for joint in (await self.arm.get_joint_positions()).values]

    async def _insert(self, socket: PropPose, target: PropPose) -> PropPose:
        # Planned Cartesian moves can finish millimetres off the request;
        # use them for collision-checked transport, then servo only within
        # the small insertion envelope using measured plug/tool poses.
        command = await self._joints()
        for index, height in enumerate(INSERTION_HEIGHTS):
            goal = target.in_world((0.0, 0.0, height))
            for _ in range(SERVO_MAX_STEPS):
                plug = await self._pose(PLUG)
                tcp = await self._tcp()
                fit = seating(plug, socket)
                if fit.angular_error_deg > 5.0 or fit.lateral_error_m > 0.008 or (index == 0 and fit.insertion_depth_m >= 0):
                    raise RuntimeError(f"connector-plug: lost keyed approach at {fit}")
                error = sub(goal, plug.position)
                if math.hypot(*error) < 0.00018 and fit.angular_error_deg < 0.17:
                    break

                correction = multiply(target.orientation_wxyz, conjugate(plug.orientation_wxyz))
                lever = sub(tcp.position, plug.position)
                shift = add(error, sub(rotate(correction, lever), lever))
                sign = math.copysign(2.0, correction[0])
                joint_angles = await self._joints()
                jacobian, model_tcp = tcp_jacobian(joint_angles)
                if math.dist(model_tcp, tcp.position) > 0.008:
                    raise RuntimeError("connector-plug: actual gripper does not match the Lite6 insertion model")
                step = joint_step(jacobian, (*shift, *(sign * v for v in correction[1:])))
                gain = min(0.5, SERVO_STEP_RAD / max(max(map(abs, step)), 0.0001))
                command = [q + gain*dq for q, dq in zip(command, step, strict=True)]
                if any(abs(q - actual) > SERVO_MAX_TRACKING_ERROR_RAD for q, actual in zip(command, joint_angles, strict=True)):
                    raise RuntimeError(f"connector-plug: insertion drive blocked at {fit}")
                await self.arm.do_command({"command": "set_joint_targets_radians", "values": command})
                await self._wait_for_physics(0.06)
            else:
                raise RuntimeError(f"connector-plug: could not align at insertion height {height * 1000:.1f} mm: {fit}")
        return tcp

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

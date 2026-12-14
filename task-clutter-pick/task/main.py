from __future__ import annotations

import asyncio
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self, cast

from viam.components.component_base import ValueTypes
from viam.components.generic import Generic
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource

# Meters in world coordinates.
TARGET_SPAWN_CENTER = (0.30, 0.08, 0.01565)
TARGET_SPAWN_JITTER_X = 0.04
TARGET_SPAWN_JITTER_Y = 0.03
MIN_CLUTTER_SEPARATION = 0.11

CLUTTER_SPECS = (
    ("clutter_sugar", (0.42, 0.17, 0.025)),
    ("clutter_soup", (0.20, 0.18, 0.035)),
    ("clutter_block_blue", (0.38, 0.01, 0.016)),
    ("clutter_block_yellow", (0.21, 0.02, 0.016)),
)
CLUTTER_JITTER = 0.015

# KLT tray centered at (0.30, -0.22), rotated 90 deg around Z -> ~0.29m along X, ~0.19m along Y.
TRAY_CENTER = (0.30, -0.22, 0.020)
TRAY_HALF_EXTENTS_XY = (0.11, 0.065)
TRAY_MAX_Z = 0.090

SETTLE_INTERVAL = 0.025
SETTLE_SAMPLES = 4
SETTLE_POSITION = 0.002
SETTLE_ROTATION = 2 * math.sin(math.radians(2) / 4)


@dataclass(frozen=True)
class PropPose:
    position: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]

    @classmethod
    def from_result(cls, result: Mapping[str, Any]) -> PropPose:
        pose = cast(Mapping[str, Any], result["pose"])
        pos = tuple(float(v) for v in pose["position"])
        ori = tuple(float(v) for v in pose["orientation_wxyz"])
        return cls((pos[0], pos[1], pos[2]), (ori[0], ori[1], ori[2], ori[3]))

    def near(self, other: PropPose) -> bool:
        rotation = min(
            math.dist(self.orientation_wxyz, other.orientation_wxyz),
            math.dist(self.orientation_wxyz, [-v for v in other.orientation_wxyz]),
        )
        return math.dist(self.position, other.position) <= SETTLE_POSITION and rotation <= SETTLE_ROTATION


@dataclass(frozen=True)
class Score:
    passed: bool
    distance: float
    in_tray: bool
    settled: bool
    capture: Mapping[str, ValueTypes] | None = None

    def to_dict(self) -> dict[str, ValueTypes]:
        out: dict[str, ValueTypes] = {
            "pass": self.passed,
            "distance": self.distance,
            "in_tray": self.in_tray,
            "settled": self.settled,
        }
        if self.capture is not None:
            out["capture"] = self.capture
        return out


def _yaw_quat(yaw_rad: float) -> list[float]:
    return [math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)]


class ClutterPickTask(Generic, EasyResource):
    MODEL = "benchmarks:clutter-pick-task:task"

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        return ["sim-world", "pick"], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        task = cls(config.name)
        task.reconfigure(config, dependencies)
        return task

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.world = cast(Generic, dependencies[Generic.get_resource_name("sim-world")])
        self.pick = cast(Generic, dependencies[Generic.get_resource_name("pick")])

    async def reset(self, seed: int) -> PropPose:
        rng = random.Random(seed)
        tx = TARGET_SPAWN_CENTER[0] + rng.uniform(-TARGET_SPAWN_JITTER_X, TARGET_SPAWN_JITTER_X)
        ty = TARGET_SPAWN_CENTER[1] + rng.uniform(-TARGET_SPAWN_JITTER_Y, TARGET_SPAWN_JITTER_Y)
        tz = TARGET_SPAWN_CENTER[2]
        target_pos = (tx, ty, tz)
        target_quat = (1.0, 0.0, 0.0, 0.0)

        await self.world.do_command({
            "command": "set_prop_pose",
            "prop": "target_block",
            "position": list(target_pos),
            "orientation_wxyz": list(target_quat),
        })

        for name, (cx, cy, cz) in CLUTTER_SPECS:
            px, py = cx, cy
            for _ in range(16):
                cand_x = cx + rng.uniform(-CLUTTER_JITTER, CLUTTER_JITTER)
                cand_y = cy + rng.uniform(-CLUTTER_JITTER, CLUTTER_JITTER)
                if math.hypot(cand_x - tx, cand_y - ty) >= MIN_CLUTTER_SEPARATION:
                    px, py = cand_x, cand_y
                    break
            yaw = rng.uniform(-0.35, 0.35)
            await self.world.do_command({
                "command": "set_prop_pose",
                "prop": name,
                "position": [px, py, cz],
                "orientation_wxyz": _yaw_quat(yaw),
            })

        await asyncio.sleep(0.15)
        return PropPose(position=target_pos, orientation_wxyz=target_quat)

    async def trigger(self) -> None:
        await self.pick.do_command({"command": "pick"})

    async def _target_pose(self) -> PropPose:
        result = await self.world.do_command({"command": "get_prop_pose", "prop": "target_block"})
        return PropPose.from_result(result)

    async def eval(self) -> Score:
        first = current = await self._target_pose()
        settled = True
        for _ in range(SETTLE_SAMPLES):
            await asyncio.sleep(SETTLE_INTERVAL)
            current = await self._target_pose()
            settled = settled and first.near(current)
        x, y, z = current.position
        dx = abs(x - TRAY_CENTER[0])
        dy = abs(y - TRAY_CENTER[1])
        in_tray = dx <= TRAY_HALF_EXTENTS_XY[0] and dy <= TRAY_HALF_EXTENTS_XY[1] and 0.005 <= z <= TRAY_MAX_Z
        distance = math.hypot(x - TRAY_CENTER[0], y - TRAY_CENTER[1])
        return Score(passed=in_tray and settled, distance=distance, in_tray=in_tray, settled=settled)

    async def _start_capture(
        self, capture: Mapping[str, Any], episode_id: str, seed: int, target: PropPose
    ) -> None:
        await self.world.do_command({
            "command": "start_episode",
            "output_dir": str(capture.get("output_dir", "runs/episodes")),
            "episode_id": episode_id,
            "seed": seed,
            "task": str(capture.get("task", "Pick the red target block from clutter and place it in the KLT tray")),
            "arm": str(capture.get("arm", "arm")),
            "gripper": str(capture.get("gripper", "gripper")),
            "fixed_camera": str(capture.get("fixed_camera", "scene-cam")),
            "fixed_camera_2": str(capture.get("fixed_camera_2", "")),
            "wrist_camera": str(capture.get("wrist_camera", "wrist-cam")),
            "target": {
                "prop_name": "target_block",
                "position_m": list(target.position),
                "rotation_wxyz": list(target.orientation_wxyz),
            },
        })

    async def _stop_capture(self, capture: Mapping[str, Any], outcome: str) -> Mapping[str, ValueTypes]:
        command: dict[str, ValueTypes] = {"command": "stop_episode", "outcome": outcome}
        if capture.get("upload") is not None:
            command["upload"] = capture["upload"]
        return await self.world.do_command(command)

    async def run(
        self, seed: int, *, capture: Mapping[str, Any] | None = None, episode_id: str | None = None
    ) -> Score:
        target = await self.reset(seed)
        if capture is None:
            await self.trigger()
            return await self.eval()

        resolved_id = episode_id or str(capture.get("episode_id") or f"seed-{seed:06d}")
        await self._start_capture(capture, resolved_id, seed, target)
        outcome = "incomplete"
        score: Score | None = None
        try:
            await self.trigger()
            score = await self.eval()
            outcome = "success" if score.passed else "failure"
        except Exception:
            outcome = "failure"
            raise
        finally:
            capture_result = await self._stop_capture(capture, outcome)
        return Score(
            passed=score.passed,
            distance=score.distance,
            in_tray=score.in_tray,
            settled=score.settled,
            capture=capture_result,
        )

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: float | None = None, **kwargs: Any
    ) -> Mapping[str, ValueTypes]:
        cmd = str(command.get("command", ""))
        seed = int(cast(Any, command.get("seed", 0)))
        raw_capture = command.get("capture")
        capture = cast(Mapping[str, Any], raw_capture) if isinstance(raw_capture, Mapping) else None

        if cmd == "reset":
            await self.reset(seed)
            return {}
        if cmd == "eval":
            return (await self.eval()).to_dict()
        if cmd == "trigger":
            await self.trigger()
            return {}
        if cmd == "run":
            return (await self.run(seed, capture=capture)).to_dict()
        if cmd == "batch":
            n = int(cast(Any, command.get("n", 1)))
            if n < 1:
                raise ValueError("n must be >= 1")
            scores: list[Mapping[str, ValueTypes]] = []
            prefix = f"{capture['episode_id']}-" if capture and capture.get("episode_id") else ""
            for index in range(n):
                attempt_seed = seed + index
                episode_id = f"{prefix}{index:06d}" if capture else None
                try:
                    score = await self.run(attempt_seed, capture=capture, episode_id=episode_id)
                    scores.append(score.to_dict())
                except Exception as exc:  # noqa: BLE001
                    scores.append({"pass": False, "error": {"type": type(exc).__name__, "message": str(exc)}})
            return {"scores": scores}
        raise ValueError(f"unknown command {cmd!r}")


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

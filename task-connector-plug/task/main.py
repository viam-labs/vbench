from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Self, cast

from viam.components.component_base import ValueTypes
from viam.components.generic import Generic
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource

from rj45 import PLUG, SETTLE_SECONDS, SOCKET, PropPose, Seating, seated_pose, seating, spawn

SAMPLE_INTERVAL = 0.04


@dataclass(frozen=True)
class Score:
    passed: bool
    distance: float
    seated: bool
    settled: bool
    fit: Seating
    capture: Mapping[str, ValueTypes] | None = None

    def to_dict(self) -> dict[str, ValueTypes]:
        out: dict[str, ValueTypes] = {
            "pass": self.passed,
            "distance": self.distance,
            "seated": self.seated,
            "settled": self.settled,
            "lateral_error_m": self.fit.lateral_error_m,
            "insertion_depth_m": self.fit.insertion_depth_m,
            "depth_error_m": self.fit.depth_error_m,
            "angular_error_deg": self.fit.angular_error_deg,
        }
        if self.capture is not None:
            out["capture"] = self.capture
        return out


class ConnectorPlugTask(Generic, EasyResource):
    MODEL = "benchmarks:connector-plug-task:task"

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
        # rc4 registers USD props as Xforms, not DynamicCuboids. Reset the
        # physics timeline to clear old rigid-body velocities before teleporting.
        await self.world.do_command({"command": "reset"})
        target = spawn(seed)
        await self.world.do_command({
            "command": "set_prop_pose",
            "prop": PLUG,
            "position": list(target.position),
            "orientation_wxyz": list(target.orientation_wxyz),
        })
        await asyncio.sleep(0.25)
        placed = await self._pose(PLUG)
        if not target.near(placed):
            raise RuntimeError("RJ45 reset did not leave the plug upright at its seeded loading position")
        return placed

    async def trigger(self) -> None:
        await self.pick.do_command({"command": "pick"})

    async def _pose(self, prop: str) -> PropPose:
        result = await self.world.do_command({"command": "get_prop_pose", "prop": prop})
        return PropPose.from_result(result)

    async def _sim_time(self) -> float:
        status = await self.world.do_command({"command": "status"})
        if not status.get("playing"):
            raise RuntimeError("Cannot measure RJ45 stability while physics is not running")
        return float(cast(Any, status["sim_time"]))

    async def eval(self) -> Score:
        socket = await self._pose(SOCKET)
        first = current = await self._pose(PLUG)
        start = await self._sim_time()
        fit = seating(first, socket)
        seated_throughout, settled = fit.seated, True
        # Time in PhysX, not wall time: a slow or paused simulator must not
        # pass on a single repeated transform.
        async with asyncio.timeout(10):
            while True:
                await asyncio.sleep(SAMPLE_INTERVAL)
                now = await self._sim_time()
                current = await self._pose(PLUG)
                fit = seating(current, socket)
                settled = settled and first.near(current)
                seated_throughout = seated_throughout and fit.seated
                if now - start >= SETTLE_SECONDS:
                    break
        distance = math.dist(current.position, seated_pose(socket).position)
        return Score(fit.seated and seated_throughout and settled, distance, fit.seated, settled, fit)

    async def _start_capture(
        self, capture: Mapping[str, Any], episode_id: str, seed: int, target: PropPose
    ) -> None:
        await self.world.do_command({
            "command": "start_episode",
            "output_dir": str(capture.get("output_dir", "runs/episodes")),
            "episode_id": episode_id,
            "seed": seed,
            "task": str(capture.get("task", "Seat the NIST RJ45 plug in its matching socket")),
            "arm": str(capture.get("arm", "arm")),
            "gripper": str(capture.get("gripper", "gripper")),
            "fixed_camera": str(capture.get("fixed_camera", "scene-cam")),
            "fixed_camera_2": str(capture.get("fixed_camera_2", "")),
            "wrist_camera": str(capture.get("wrist_camera", "wrist-cam")),
            "target": {
                "prop_name": PLUG,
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
        return replace(score, capture=capture_result)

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

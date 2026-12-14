from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from typing import Any, Self, cast

from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.utils import ValueTypes

from geometry import BLOCK, DRAWER, INSTRUCTIONS, PROPS, TARGET, T_BLOCK, Pose, Progress, score, spawn
from reference import ManipulationReference, prop_pose, task_name

# Importing the reference registers it alongside the scorer in the same module.
__all__ = ["ManipulationTask", "ManipulationReference"]


class ManipulationTask(Generic, EasyResource):
    MODEL = "benchmarks:manipulation-tasks:task"

    def __init__(self, name: str):
        super().__init__(name)
        self._lock = asyncio.Lock()
        self._watcher: asyncio.Task[None] | None = None
        self.progress = Progress()

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        task_name(config)
        return ["sim-world", "gripper", "pick"], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        task = cls(config.name)
        task.reconfigure(config, dependencies)
        return task

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.task = task_name(config)
        self.world = cast(Generic, dependencies[Generic.get_resource_name("sim-world")])
        self.pick = cast(Generic, dependencies[Generic.get_resource_name("pick")])
        self.gripper = cast(Gripper, dependencies[Gripper.get_resource_name("gripper")])

    async def _stop_watcher(self) -> None:
        if self._watcher is not None:
            watcher, self._watcher = self._watcher, None
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

    async def close(self) -> None:
        await self._stop_watcher()

    async def _watch_progress(self) -> None:
        # Both autonomous policies and manual controllers may move while the scorer is idle.
        if self.task == "push-t":
            while not self.progress.t_lifted:
                self.progress.observe_t(await prop_pose(self.world, T_BLOCK))
                await asyncio.sleep(0.025)
        else:
            while not self.progress.placed_while_open:
                drawer = await prop_pose(self.world, DRAWER)
                block = await prop_pose(self.world, BLOCK)
                # Do not record a placement if the drawer closed between pose reads.
                if drawer.near(await prop_pose(self.world, DRAWER)):
                    self.progress.observe_drawer(drawer, block)
                await asyncio.sleep(0.025)

    async def reset(self, seed: int) -> Pose:
        await self._stop_watcher()
        self.progress = Progress()
        poses = spawn(self.task, seed)
        # USD props are not registered Isaac scene objects; set_prop_pose on its own
        # does not zero their rigid body velocities. Reset the timeline first.
        await self.world.do_command({"command": "reset"})
        await self.gripper.open()
        await self.world.do_command({"command": "pause"})
        try:
            for name, pose in poses.items():
                await self.world.do_command({
                    "command": "set_prop_pose", "prop": name,
                    "position": list(pose.position), "orientation_wxyz": list(pose.orientation),
                })
        finally:
            await self.world.do_command({"command": "play"})
        await asyncio.sleep(0.20)
        if self.task in ("drawer-open-place-close", "push-t"):
            self._watcher = asyncio.create_task(self._watch_progress())
        return poses[TARGET[self.task]]

    async def trigger(self) -> None:
        await self.pick.do_command({"command": "pick"})

    async def eval(self) -> dict[str, ValueTypes]:
        if self._watcher is not None and self._watcher.done():
            await self._watcher  # Surface telemetry errors rather than reporting a policy failure.
        props = PROPS[self.task]
        first = current = {name: await prop_pose(self.world, name) for name in props}
        settled = True
        for _ in range(4):
            await asyncio.sleep(0.025)
            current = {name: await prop_pose(self.world, name) for name in props}
            settled = settled and all(first[name].near(current[name]) for name in props)
        return dict(score(self.task, current, settled, self.progress))

    async def run(self, seed: int, capture: Mapping[str, Any] | None = None,
                  episode_id: str | None = None) -> dict[str, ValueTypes]:
        target = await self.reset(seed)
        recording = False
        outcome = "incomplete"
        result: dict[str, ValueTypes]
        try:
            if capture is not None:
                await self.world.do_command({
                    "command": "start_episode",
                    "output_dir": str(capture.get("output_dir", "runs/episodes")),
                    "episode_id": episode_id or str(capture.get("episode_id") or f"seed-{seed:06d}"),
                    "seed": seed, "task": str(capture.get("task", INSTRUCTIONS[self.task])),
                    "arm": "arm", "gripper": "gripper", "fixed_camera": "scene-cam", "wrist_camera": "wrist-cam",
                    "target": {"prop_name": TARGET[self.task], "position_m": list(target.position),
                               "rotation_wxyz": list(target.orientation)},
                })
                recording = True
            await self.trigger()
            result = await self.eval()
            outcome = "success" if result["pass"] else "failure"
        except Exception:
            outcome = "failure"
            raise
        finally:
            try:
                if recording:
                    capture_result = await self.world.do_command({"command": "stop_episode", "outcome": outcome})
            finally:
                await self._stop_watcher()
        if recording:
            result["capture"] = capture_result
        return result

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: float | None = None,
                         **kwargs: Any) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        seed = int(cast(Any, command.get("seed", 0)))
        raw_capture = command.get("capture")
        capture = cast(Mapping[str, Any], raw_capture) if isinstance(raw_capture, Mapping) else None
        async with asyncio.timeout(timeout), self._lock:
            if cmd == "reset":
                await self.reset(seed)
                return {}
            if cmd == "trigger":
                await self.trigger()
                return {}
            if cmd == "eval":
                return await self.eval()
            if cmd == "run":
                return await self.run(seed, capture)
            if cmd == "batch":
                n = int(cast(Any, command.get("n", 1)))
                if n < 1:
                    raise ValueError("n must be >= 1")
                scores: list[Mapping[str, ValueTypes]] = []
                for index in range(n):
                    prefix = capture.get("episode_id") if capture else None
                    episode_id = f"{prefix}-{index:06d}" if prefix else None
                    try:
                        scores.append(await self.run(seed + index, capture, episode_id))
                    except Exception as exc:  # Keep the rest of the batch if a policy attempt fails.
                        scores.append({"pass": False, "error": {"type": type(exc).__name__, "message": str(exc)}})
                return {"scores": scores}
        raise ValueError(f"unknown command {cmd!r}")


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

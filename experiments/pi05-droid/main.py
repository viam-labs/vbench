#!/usr/bin/env python3
"""Viam Registry module wrapping Physical Intelligence pi0.5 DROID policy inference."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes, struct_to_dict

from rollout import (
    CUPS_STAGES,
    DRAWER_STAGES,
    PLUG_STAGES,
    PROMPT,
    PUSHT_STAGES,
    ROOT,
     JawCalibration,
    action_prefix,
)

TASK_SCHEDULES: dict[str, Sequence[tuple[str, int]]] = {
    "clutter": ((PROMPT, 40),),
    "drawer": DRAWER_STAGES,
    "cups": CUPS_STAGES,
    "pusht": PUSHT_STAGES,
    "plug": PLUG_STAGES,
}


class Pi05DroidPolicy(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("benchmarks", "pi05-droid"), "policy")

    arm: Arm
    gripper: Gripper
    world: Generic
    scene_camera: Camera
    wrist_camera: Camera
    task_res: Generic | None
    jaw: JawCalibration
    runtime_dir: Path
    checkpoint: str
    mode: str
    horizon: int
    binary_gripper: bool
    default_task: str
    default_prompt: str | None
    default_chunks: int
    episode_timeout: float
    _worker: asyncio.subprocess.Process | None
    _lock: asyncio.Lock

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Pi05DroidPolicy:
        self = super().new(config, dependencies)
        self._worker = None
        self._lock = asyncio.Lock()
        self.jaw = JawCalibration(json.loads((ROOT / "assets/jaw-map.json").read_text())["points"])
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        mode = str(attrs.get("mode", "jointpos"))
        if mode not in ("jointpos", "velocity"):
            raise ValueError(f"mode must be 'jointpos' or 'velocity', got {mode!r}")
        req = [
            str(attrs.get("arm", "arm")),
            str(attrs.get("gripper", "gripper")),
            str(attrs.get("world", "sim-world")),
            str(attrs.get("scene_camera", "scene-cam")),
            str(attrs.get("wrist_camera", "wrist-cam")),
        ]
        opt = [str(attrs["task"])] if attrs.get("task") else []
        return req, opt

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        by_name = {rn.name: res for rn, res in dependencies.items()}
        self.arm_name = str(attrs.get("arm", "arm"))
        self.gripper_name = str(attrs.get("gripper", "gripper"))
        self.world_name = str(attrs.get("world", "sim-world"))
        scene_name = str(attrs.get("scene_camera", "scene-cam"))
        wrist_name = str(attrs.get("wrist_camera", "wrist-cam"))
        task_name = str(attrs["task"]) if attrs.get("task") else None

        self.arm = by_name[self.arm_name]  # type: ignore[assignment]
        self.gripper = by_name[self.gripper_name]  # type: ignore[assignment]
        self.world = by_name[self.world_name]  # type: ignore[assignment]
        self.scene_camera = by_name[scene_name]  # type: ignore[assignment]
        self.wrist_camera = by_name[wrist_name]  # type: ignore[assignment]
        self.task_res = by_name.get(task_name) if task_name else None  # type: ignore[assignment]

        self.mode = str(attrs.get("mode", "jointpos"))
        default_ckpt = "pi05_droid_jointpos" if self.mode == "jointpos" else "pi05_droid"
        self.checkpoint = str(attrs.get("checkpoint", default_ckpt))
        self.runtime_dir = Path(str(attrs.get("runtime_dir", "/tmp/vbench-pi05-runtime")))
        self.horizon = int(attrs.get("horizon", 8))
        self.binary_gripper = bool(attrs.get("binary_gripper", True))
        self.default_task = str(attrs.get("default_task", "clutter"))
        self.default_prompt = str(attrs["prompt"]) if attrs.get("prompt") else None
        self.default_chunks = int(attrs.get("chunks", 45))
        self.episode_timeout = float(attrs.get("episode_timeout_s", 180.0))

    async def _ensure_worker(self) -> asyncio.subprocess.Process:
        if self._worker is not None and self._worker.returncode is None:
            return self._worker
        ckpt_dir = self.runtime_dir / "direct/checkpoints" / self.checkpoint
        worker_py = self.runtime_dir / "openpi/.venv/bin/python"
        env = dict(os.environ)
        nvidia_lib = "/usr/local/nvidia/lib64"
        if Path(nvidia_lib).is_dir() and nvidia_lib not in env.get("LD_LIBRARY_PATH", ""):
            env["LD_LIBRARY_PATH"] = f"{nvidia_lib}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else nvidia_lib
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = env.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.45")

        if not (ckpt_dir / "params/_METADATA").is_file() or not worker_py.is_file():
            proc = await asyncio.create_subprocess_exec(
                str(ROOT / "setup.sh"),
                str(self.runtime_dir),
                self.checkpoint,
                env=env,
            )
            rc = await proc.wait()
            if rc != 0:
                raise RuntimeError(f"setup.sh failed with exit code {rc}")

        self._worker = await asyncio.create_subprocess_exec(
            str(worker_py),
            str(ROOT / "rollout.py"),
            str(self.runtime_dir),
            "--worker",
            "--mode",
            self.mode,
            "--checkpoint",
            str(ckpt_dir),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=1 << 20,
            env=env,
        )
        assert self._worker.stdout is not None
        ready = await asyncio.wait_for(self._worker.stdout.readline(), 180.0)
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError(f"pi05 worker failed to start: {ready!r}")
        return self._worker

    async def _observe(self, prompt_text: str) -> dict[str, Any]:
        async def rgb(cam: Camera) -> str:
            images, _ = await cam.get_images(timeout=8.0)
            return base64.b64encode(images[0].data).decode("ascii")

        async def joints() -> list[float]:
            reply = await self.arm.do_command({"command": "get_joint_positions_radians"}, timeout=8.0)
            return [float(v) for v in reply["values"]]

        exterior, hand, q, grip_inputs = await asyncio.gather(
            rgb(self.scene_camera),
            rgb(self.wrist_camera),
            joints(),
            self.gripper.get_current_inputs(timeout=8.0),
        )
        (motor_closure,) = grip_inputs
        grip_obs = float(motor_closure) if self.mode == "jointpos" else self.jaw.closure(1.0 - float(motor_closure))
        return {
            "observation/exterior_image_1_left": exterior,
            "observation/wrist_image_left": hand,
            "observation/joint_position": q,
            "observation/gripper_position": [grip_obs],
            "prompt": prompt_text,
        }

    async def _infer(self, observation: Mapping[str, Any]) -> list[list[float]]:
        worker = await self._ensure_worker()
        assert worker.stdin is not None and worker.stdout is not None
        worker.stdin.write(json.dumps(observation).encode() + b"\n")
        await worker.stdin.drain()
        line = await asyncio.wait_for(worker.stdout.readline(), 150.0)
        if not line:
            raise RuntimeError("pi05 worker exited during inference")
        return json.loads(line)

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Mapping[str, ValueTypes]:
        verb = str(command.get("command", "run"))
        async with self._lock:
            if verb == "warmup":
                obs = await self._observe(self.default_prompt or PROMPT)
                latencies = []
                for _ in range(2):
                    t0 = time.monotonic()
                    await self._infer(obs)
                    latencies.append(round(time.monotonic() - t0, 3))
                return {"ok": True, "warmup_seconds": latencies}

            if verb not in ("run", "pick"):
                raise ValueError(f"unsupported command {verb!r}; expected 'run', 'pick', or 'warmup'")

            prompt_override = command.get("prompt", self.default_prompt)
            chunks_override = int(command.get("chunks", self.default_chunks))
            horizon = int(command.get("horizon", self.horizon))
            ep_timeout = float(command.get("episode_timeout_s", timeout or self.episode_timeout))
            task_key = str(command.get("task", self.default_task))

            if prompt_override:
                schedule: Sequence[tuple[str, int]] = ((str(prompt_override), chunks_override),)
            else:
                schedule = TASK_SCHEDULES.get(task_key, ((PROMPT, chunks_override),))

            timed_out = False
            chunks_done = 0
            try:
                async with asyncio.timeout(ep_timeout):
                    for stage_prompt, stage_chunks in schedule:
                        for _ in range(stage_chunks):
                            obs = await self._observe(stage_prompt)
                            actions = await self._infer(obs)
                            prefix = action_prefix(
                                obs["observation/joint_position"],
                                actions,
                                self.jaw,
                                mode=self.mode,
                                horizon=horizon,
                                binary_gripper=self.binary_gripper,
                            )
                            reply = await self.world.do_command(
                                {
                                    "command": "stream_joint_and_gripper",
                                    "arm": self.arm_name,
                                    "gripper": self.gripper_name,
                                    "actions": prefix,
                                },
                                timeout=20.0,
                            )
                            if len(reply.get("ticks", ())) != len(prefix):
                                raise RuntimeError(f"incomplete stream chunk at chunk {chunks_done}")
                            chunks_done += 1
            except TimeoutError:
                timed_out = True

            result: dict[str, ValueTypes] = {
                "ok": not timed_out,
                "timed_out": timed_out,
                "chunks_completed": chunks_done,
                "checkpoint": self.checkpoint,
                "horizon": horizon,
            }
            if self.task_res is not None and bool(command.get("eval", True)):
                result["score"] = dict(await self.task_res.do_command({"command": "eval"}, timeout=20.0))
            return result

    async def close(self) -> None:
        if self._worker is not None and self._worker.returncode is None:
            self._worker.terminate()
            await asyncio.gather(self._worker.wait(), return_exceptions=True)
        self._worker = None


if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

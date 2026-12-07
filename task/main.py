import asyncio
import math
import random
from collections.abc import Mapping
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, Field, TypeAdapter
from viam.components.component_base import ValueTypes
from viam.components.generic import Generic
from viam.module.module import Module
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource


# Meters, from the raw_stock prop and SeatSurface in the OMTS scene.
INFEED_CENTER = (0.3807, 0.0167, 1.0581)
TARGET_CENTER = (-0.525, -0.300, 1.1847 + 0.0762 / 2)
INFEED_JITTER = 0.05
PASS_DISTANCE = 0.30 * 0.127
SETTLE_INTERVAL = 0.025
SETTLE_SAMPLES = 4  # 100 ms after the first reading
SETTLE_POSITION = 0.001
SETTLE_ROTATION = 2 * math.sin(math.radians(1) / 4)  # 1 degree as quaternion chord length


class PropPose(BaseModel):
    position: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]

    def near(self, other: PropPose) -> bool:
        # q and -q represent the same orientation.
        rotation = min(
            math.dist(self.orientation_wxyz, other.orientation_wxyz),
            math.dist(self.orientation_wxyz, [-v for v in other.orientation_wxyz]),
        )
        return math.dist(self.position, other.position) <= SETTLE_POSITION and rotation <= SETTLE_ROTATION


class PropPoseResponse(BaseModel):
    pose: PropPose


class EpisodeUploadConfig(BaseModel):
    dataset_id: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)
    app_url: str | None = None


class CaptureConfig(BaseModel):
    output_dir: str = "runs/episodes"
    episode_id: str | None = None
    task: str = "Pick raw stock and place it in the CNC vise"
    arm: str = "ur5e"
    gripper: str = "gripper"
    fixed_camera: str = "scene-cam"
    fixed_camera_2: str = ""
    wrist_camera: str = "wrist-cam"
    upload: EpisodeUploadConfig | None = None


class Score(BaseModel):
    passed: bool = Field(serialization_alias="pass")
    distance: float
    settled: bool
    capture: dict[str, Any] | None = Field(default=None, exclude_none=True)


class Reset(BaseModel):
    command: Literal["reset"]
    seed: int = 0


class Eval(BaseModel):
    command: Literal["eval"]


class Trigger(BaseModel):
    command: Literal["trigger"]


class Run(BaseModel):
    command: Literal["run"]
    seed: int = 0
    capture: CaptureConfig | None = None


class Batch(BaseModel):
    command: Literal["batch"]
    seed: int = 0
    n: int = Field(default=1, ge=1)
    capture: CaptureConfig | None = None


COMMAND = TypeAdapter(Annotated[Reset | Eval | Trigger | Run | Batch, Field(discriminator="command")])

class OmtsTask(Generic, EasyResource):
    MODEL = "awinter:omts-task:task"

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[list[str], list[str]]:
        return ["sim-world", "pick"], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> OmtsTask:
        task = cls(config.name)
        task.reconfigure(config, dependencies)
        return task

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.world = cast(Generic, dependencies[Generic.get_resource_name("sim-world")])
        self.pick = cast(Generic, dependencies[Generic.get_resource_name("pick")])

    async def reset(self, seed: int) -> PropPose:
        rng = random.Random(seed)
        x, y, z = INFEED_CENTER
        dx, dy = (rng.uniform(-INFEED_JITTER, INFEED_JITTER) for _ in range(2))
        position = (x + dx, y + dy, z)
        orientation = (1.0, 0.0, 0.0, 0.0)
        await self.world.do_command({
            "command": "set_prop_pose",
            "prop": "raw_stock",
            "position": list(position),
            "orientation_wxyz": list(orientation),
        })
        return PropPose(position=position, orientation_wxyz=orientation)

    async def trigger(self) -> None:
        await self.pick.do_command({"command": "pick"})

    async def _stock_pose(self) -> PropPose:
        result = await self.world.do_command({"command": "get_prop_pose", "prop": "raw_stock"})
        return PropPoseResponse.model_validate(result).pose

    async def eval(self) -> Score:
        first = current = await self._stock_pose()
        settled = True
        for _ in range(SETTLE_SAMPLES):
            await asyncio.sleep(SETTLE_INTERVAL)
            current = await self._stock_pose()
            settled = settled and first.near(current)
        distance = math.dist(current.position, TARGET_CENTER)
        return Score(passed=distance < PASS_DISTANCE, distance=distance, settled=settled)

    async def _start_capture(self, capture: CaptureConfig, episode_id: str, seed: int, target: PropPose) -> None:
        await self.world.do_command({
            "command": "start_episode",
            "output_dir": capture.output_dir,
            "episode_id": episode_id,
            "seed": seed,
            "task": capture.task,
            "arm": capture.arm,
            "gripper": capture.gripper,
            "fixed_camera": capture.fixed_camera,
            "fixed_camera_2": capture.fixed_camera_2,
            "wrist_camera": capture.wrist_camera,
            "target": {
                "prop_name": "raw_stock",
                "position_m": list(target.position),
                "rotation_wxyz": list(target.orientation_wxyz),
            },
        })

    async def _stop_capture(self, capture: CaptureConfig, outcome: str) -> Mapping[str, ValueTypes]:
        command: dict[str, ValueTypes] = {"command": "stop_episode", "outcome": outcome}
        if capture.upload is not None:
            command["upload"] = capture.upload.model_dump(exclude_none=True)
        return await self.world.do_command(command)

    async def run(
        self, seed: int, *, capture: CaptureConfig | None = None, episode_id: str | None = None
    ) -> Score:
        target = await self.reset(seed)
        if capture is None:
            await self.trigger()
            return await self.eval()

        resolved_id = episode_id or capture.episode_id or f"seed-{seed:06d}"
        await self._start_capture(capture, resolved_id, seed, target)
        outcome = "incomplete"
        score: Score | None = None
        capture_result: Mapping[str, ValueTypes] | None = None
        try:
            await self.trigger()
            score = await self.eval()
            outcome = "success" if score.passed else "failure"
        except Exception:
            outcome = "failure"
            raise
        finally:
            capture_result = await self._stop_capture(capture, outcome)
        return score.model_copy(update={"capture": capture_result})

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: float | None = None, **kwargs
    ) -> Mapping[str, ValueTypes]:
        match COMMAND.validate_python(command):
            case Reset(seed=seed):
                await self.reset(seed)
                return {}
            case Eval():
                return (await self.eval()).model_dump(by_alias=True, exclude_none=True)
            case Trigger():
                await self.trigger()
                return {}
            case Run(seed=seed, capture=capture):
                return (await self.run(seed, capture=capture)).model_dump(by_alias=True, exclude_none=True)
            case Batch(seed=seed, n=n, capture=capture):
                scores: list[Mapping[str, ValueTypes]] = []
                prefix = f"{capture.episode_id}-" if capture and capture.episode_id else ""
                for index in range(n):
                    attempt_seed = seed + index
                    episode_id = f"{prefix}{index:06d}" if capture else None
                    try:
                        score = await self.run(attempt_seed, capture=capture, episode_id=episode_id)
                        scores.append(score.model_dump(by_alias=True, exclude_none=True))
                    except Exception as exc:  # noqa: BLE001
                        scores.append({"pass": False, "error": {"type": type(exc).__name__, "message": str(exc)}})
                return {"scores": scores}

if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())

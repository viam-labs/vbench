#!/usr/bin/env python3
"""Run Franka/Robotiq oracle solutions on all 5 new-style workcells and record MP4 + JPG previews."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from rollout import HOME_JOINTS, JOINT_HIGH, JOINT_LOW, reset_scene

ROOT = Path(__file__).resolve().parent

Point = tuple[float, float, float]
Quat = tuple[float, float, float, float]
IDENTITY: Quat = (1.0, 0.0, 0.0, 0.0)
DOWN_QUAT: Quat = (0.0, 1.0, 0.0, 0.0)  # Exact TCP orientation at HOME_JOINTS


def _add(a: Point, b: Point) -> Point:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def _sub(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _cross(a: Point, b: Point) -> Point:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _conj(q: Quat) -> Quat:
    return q[0], -q[1], -q[2], -q[3]


def _norm_q(q: Quat) -> Quat:
    n = math.sqrt(sum(v * v for v in q))
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n) if n > 0 else IDENTITY


def _mul(a: Quat, b: Quat) -> Quat:
    w, x, y, z = a
    v, i, j, k = b
    return (
        w * v - x * i - y * j - z * k,
        w * i + x * v + y * k - z * j,
        w * j - x * k + y * v + z * i,
        w * k + x * j - y * i + z * v,
    )


def _slerp(a: Quat, b: Quat, t: float) -> Quat:
    a = _norm_q(a)
    b = _norm_q(b)
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if dot < 0.0:
        b = (-b[0], -b[1], -b[2], -b[3])
        dot = -dot
    if dot > 0.9995:
        return _norm_q(tuple(x + t * (y - x) for x, y in zip(a, b, strict=True)))  # type: ignore[return-value]
    theta_0 = math.acos(min(1.0, dot))
    sin_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_0
    s1 = math.sin(theta) / sin_0
    return _norm_q(tuple(s0 * x + s1 * y for x, y in zip(a, b, strict=True)))  # type: ignore[return-value]


def _rot(q: Quat, p: Point) -> Point:
    _, x, y, z = _mul(_mul(q, (0.0, *p)), _conj(q))
    return x, y, z


def _rx(rad: float) -> Quat:
    return math.cos(rad / 2), math.sin(rad / 2), 0.0, 0.0


def _rz(rad: float) -> Quat:
    return math.cos(rad / 2), 0.0, 0.0, math.sin(rad / 2)


def down_yaw(yaw_rad: float = 0.0) -> Quat:
    return _mul(_rz(yaw_rad), DOWN_QUAT)


# Exact Panda URDF chain (experiments/pi05-droid/assets/robot.urdf) with arm base at (-0.18, 0, 0)
# and gripper TCP at (0, 0, 0.256) on panda_link7.
_PANDA_JOINTS: tuple[tuple[Point, Quat], ...] = (
    ((0.0, 0.0, 0.333), IDENTITY),
    ((0.0, 0.0, 0.0), _rx(-math.pi / 2)),
    ((0.0, -0.316, 0.0), _rx(math.pi / 2)),
    ((0.0825, 0.0, 0.0), _rx(math.pi / 2)),
    ((-0.0825, 0.384, 0.0), _rx(-math.pi / 2)),
    ((0.0, 0.0, 0.0), _rx(math.pi / 2)),
    ((0.088, 0.0, 0.0), _rx(math.pi / 2)),
)
_ARM_BASE_WORLD: Point = (-0.180, 0.0, 0.0)
_GRIPPER_TCP_LOCAL: Point = (0.0, 0.0, 0.256)


def franka_tcp_jacobian(
    joints_rad: Sequence[float],
    *,
    base_world: Point = _ARM_BASE_WORLD,
    tcp_local: Point = _GRIPPER_TCP_LOCAL,
) -> tuple[list[list[float]], Point, Quat]:
    """Return (6x7 spatial-twist Jacobian at TCP, world TCP position, world TCP quaternion)."""
    if len(joints_rad) != 7:
        raise ValueError(f"expected 7 Panda joints, got {len(joints_rad)}")
    pos = base_world
    orient = IDENTITY
    origins: list[Point] = []
    axes: list[Point] = []
    for angle, (xyz, q_origin) in zip(joints_rad, _PANDA_JOINTS, strict=True):
        pos = _add(pos, _rot(orient, xyz))
        orient = _mul(orient, q_origin)
        origins.append(pos)
        axes.append(_rot(orient, (0.0, 0.0, 1.0)))
        orient = _mul(orient, _rz(float(angle)))
    tcp = _add(pos, _rot(orient, tcp_local))
    cols = [_cross(ax, _sub(tcp, org)) + ax for org, ax in zip(origins, axes, strict=True)]
    jac = [[cols[c][r] for c in range(7)] for r in range(6)]
    return jac, tcp, orient


def _clamp_joints(q: Sequence[float]) -> list[float]:
    return [min(JOINT_HIGH[i] - 0.02, max(JOINT_LOW[i] + 0.02, float(v))) for i, v in enumerate(q)]


def damped_step(
    jac: Sequence[Sequence[float]],
    twist: Sequence[float],
    *,
    damping: float = 0.02,
    q_current: Sequence[float] | None = None,
    nullspace_gain: float = 0.0,
) -> list[float]:
    """Solve J^T (J J^T + lambda^2 I)^-1 twist (+ optional nullspace home bias)."""
    lam2 = damping * damping
    jjt = [
        [sum(jac[i][k] * jac[j][k] for k in range(7)) + (lam2 if i == j else 0.0) for j in range(6)]
        for i in range(6)
    ]

    def solve6(rhs: Sequence[float]) -> list[float]:
        aug = [list(jjt[i]) + [float(rhs[i])] for i in range(6)]
        for i in range(6):
            piv = max(range(i, 6), key=lambda r: abs(aug[r][i]))
            aug[i], aug[piv] = aug[piv], aug[i]
            scale = aug[i][i]
            if abs(scale) < 1e-10:
                raise RuntimeError("singular damped Jacobian")
            aug[i] = [v / scale for v in aug[i]]
            for r in range(6):
                if r != i:
                    f = aug[r][i]
                    aug[r] = [a - f * b for a, b in zip(aug[r], aug[i], strict=True)]
        return [row[6] for row in aug]

    x = solve6(twist)
    dq = [sum(jac[i][k] * x[i] for i in range(6)) for k in range(7)]
    if q_current is not None and nullspace_gain > 0.0:
        q_null = [nullspace_gain * (HOME_JOINTS[k] - float(q_current[k])) for k in range(7)]
        jq = [sum(jac[i][k] * q_null[k] for k in range(7)) for i in range(6)]
        y = solve6(jq)
        proj = [q_null[k] - sum(jac[i][k] * y[i] for i in range(6)) for k in range(7)]
        dq = [a + b for a, b in zip(dq, proj, strict=True)]
    return dq


def solve_ik_step(q_seed: Sequence[float], target_pos: Point, target_quat: Quat, *, iters: int = 8) -> list[float]:
    q = list(q_seed)
    for _ in range(iters):
        jac, pos, quat = franka_tcp_jacobian(q)
        pos_err = _sub(target_pos, pos)
        rot_err = _mul(target_quat, _conj(quat))
        sign = math.copysign(2.0, rot_err[0])
        ang_err = (sign * rot_err[1], sign * rot_err[2], sign * rot_err[3])
        if math.hypot(*pos_err) < 1e-5 and math.hypot(*ang_err) < 1e-4:
            break
        dq = damped_step(jac, (*pos_err, *ang_err), damping=0.02, q_current=q, nullspace_gain=0.08)
        scale = min(1.0, 0.25 / max(max(map(abs, dq)), 1e-6))
        q = _clamp_joints([qi + scale * dqi for qi, dqi in zip(q, dq, strict=True)])
    return q


class ArmController:
    """Smooth 15 Hz lockstep Cartesian & joint streamer over sim-world."""

    def __init__(self, arm: Any, world: Any, *, rate_hz: float = 15.0) -> None:
        self.arm = arm
        self.world = world
        self.rate_hz = rate_hz
        self.grip_open: float = 1.0

    async def joints(self) -> list[float]:
        resp = await self.arm.do_command({"command": "get_joint_positions_radians"}, timeout=8.0)
        return [float(v) for v in resp["values"]]

    async def tcp_pose(self) -> tuple[Point, Quat]:
        _, pos, quat = franka_tcp_jacobian(await self.joints())
        return pos, quat

    async def stream(self, actions: list[dict[str, Any]]) -> None:
        for idx in range(0, len(actions), 15):
            batch = actions[idx : idx + 15]
            await self.world.do_command(
                {
                    "command": "stream_joint_and_gripper",
                    "arm": "arm",
                    "gripper": "gripper",
                    "actions": batch,
                },
                timeout=20.0,
            )

    async def move_cartesian(
        self,
        target_pos: Point,
        *,
        target_quat: Quat = DOWN_QUAT,
        speed_m_s: float = 0.24,
        min_seconds: float = 0.45,
        hold_steps: int = 4,
    ) -> None:
        q0 = await self.joints()
        _, p0, quat0 = franka_tcp_jacobian(q0)
        dist = math.dist(p0, target_pos)
        dot = min(1.0, abs(sum(a * b for a, b in zip(quat0, target_quat, strict=True))))
        ang = 2.0 * math.acos(dot)
        duration = max(min_seconds, dist / speed_m_s, ang / 1.4)
        steps = max(6, round(duration * self.rate_hz))
        q = q0
        actions: list[dict[str, Any]] = []
        for i in range(1, steps + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            pi = (p0[0] + s * (target_pos[0] - p0[0]), p0[1] + s * (target_pos[1] - p0[1]), p0[2] + s * (target_pos[2] - p0[2]))
            qi = _slerp(quat0, target_quat, s)
            q = solve_ik_step(q, pi, qi)
            actions.append({"joint_positions": q, "percent_open": self.grip_open})
        for _ in range(hold_steps):
            actions.append({"joint_positions": q, "percent_open": self.grip_open})
        await self.stream(actions)

    async def move_home(self, seconds: float = 0.9) -> None:
        q0 = await self.joints()
        steps = max(8, round(seconds * self.rate_hz))
        actions: list[dict[str, Any]] = []
        for i in range(1, steps + 1):
            s = 0.5 * (1.0 - math.cos(math.pi * i / steps))
            q = [q0[k] + s * (HOME_JOINTS[k] - q0[k]) for k in range(7)]
            actions.append({"joint_positions": q, "percent_open": self.grip_open})
        for _ in range(5):
            actions.append({"joint_positions": list(HOME_JOINTS), "percent_open": self.grip_open})
        await self.stream(actions)

    async def set_gripper(self, percent_open: float, seconds: float = 0.50) -> None:
        q = await self.joints()
        start = self.grip_open
        self.grip_open = float(percent_open)
        steps = max(6, round(seconds * self.rate_hz))
        actions = [
            {
                "joint_positions": q,
                "percent_open": start + (self.grip_open - start) * min(1.0, i / max(1, steps // 2)),
            }
            for i in range(1, steps + 1)
        ]
        await self.stream(actions)


class FrameRecorder:
    """Poll scene camera during an oracle episode and encode H.264 MP4 + JPG poster."""

    def __init__(self, camera: Any, poll_dt: float = 0.075) -> None:
        self.camera = camera
        self.poll_dt = poll_dt
        self.frames: list[bytes] = []
        self.poster_bytes: bytes | None = None
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def mark_poster(self) -> None:
        images, _ = await self.camera.get_images(timeout=8.0)
        self.poster_bytes = images[0].data

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                images, _ = await self.camera.get_images(timeout=5.0)
                self.frames.append(images[0].data)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(self.poll_dt)

    def save(self, video_path: Path | None, poster_path: Path | None, *, fps: int = 24) -> None:
        import av
        import numpy as np
        from PIL import Image

        if not self.frames:
            raise RuntimeError("FrameRecorder captured 0 frames")
        if poster_path is not None:
            poster_path.parent.mkdir(parents=True, exist_ok=True)
            raw_poster = self.poster_bytes or self.frames[len(self.frames) * 2 // 3]
            with Image.open(io.BytesIO(raw_poster)) as im:
                im.convert("RGB").save(poster_path, format="JPEG", quality=90, optimize=True)

        if video_path is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = video_path.with_suffix(".tmp.mp4")
            with Image.open(io.BytesIO(self.frames[0])) as first:
                width, height = first.size
            out = av.open(str(tmp_path), mode="w", options={"movflags": "+faststart"})
            try:
                stream = out.add_stream("libx264", rate=Fraction(fps, 1))
                stream.width = width
                stream.height = height
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "23", "preset": "medium"}
                for idx, raw in enumerate(self.frames):
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb = np.asarray(im.convert("RGB"))
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    if idx == 0:
                        frame.pict_type = av.video.frame.PictureType.I
                    for packet in stream.encode(frame):
                        out.mux(packet)
                for packet in stream.encode():
                    out.mux(packet)
            finally:
                out.close()
            tmp_path.replace(video_path)


async def _prop_pos(world: Any, prop: str) -> tuple[Point, Quat]:
    resp = await world.do_command({"command": "get_prop_pose", "prop": prop}, timeout=8.0)
    pose = resp["pose"]
    p = pose["position"]
    q = pose["orientation_wxyz"]
    return (float(p[0]), float(p[1]), float(p[2])), (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


async def oracle_clutter(ctrl: ArmController, grip: Any, world: Any, rec: FrameRecorder, seed: int) -> None:
    import random

    await reset_scene(world, grip, seed, spread_clutter=False)
    ctrl.grip_open = 1.0
    rng = random.Random(seed)
    tx, ty, _ = (await _prop_pos(world, "target_block"))[0]
    clutter_specs = (
        ("clutter_sugar", (0.40, 0.17, 0.035)),
        ("clutter_mustard", (0.22, 0.18, 0.030)),
        ("clutter_block_blue", (0.37, 0.02, 0.020)),
        ("clutter_block_yellow", (0.22, 0.03, 0.020)),
    )
    for name, (cx, cy, cz) in clutter_specs:
        px, py = cx, cy
        for _ in range(16):
            cand_x = cx + rng.uniform(-0.015, 0.015)
            cand_y = cy + rng.uniform(-0.015, 0.015)
            if math.hypot(cand_x - tx, cand_y - ty) >= 0.11:
                px, py = cand_x, cand_y
                break
        yaw = rng.uniform(-0.35, 0.35)
        await world.do_command({
            "command": "set_prop_pose",
            "prop": name,
            "position": [px, py, cz],
            "orientation_wxyz": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
        }, timeout=10.0)
    await ctrl.move_home(0.6)

    bx, by, bz = (await _prop_pos(world, "target_block"))[0]
    await ctrl.move_cartesian((bx, by, bz + 0.15))
    await ctrl.move_cartesian((bx, by, max(0.018, bz - 0.006)), speed_m_s=0.14)
    await ctrl.set_gripper(0.0, seconds=0.55)
    await ctrl.move_cartesian((bx, by, bz + 0.17), speed_m_s=0.18)
    await rec.mark_poster()
    await ctrl.move_cartesian((0.30, -0.22, 0.24))
    await ctrl.move_cartesian((0.30, -0.22, 0.14), speed_m_s=0.14)
    await ctrl.set_gripper(1.0, seconds=0.45)
    await ctrl.move_cartesian((0.30, -0.22, 0.25), speed_m_s=0.20)
    await ctrl.move_home(0.8)


async def oracle_drawer(ctrl: ArmController, world: Any, task: Any, rec: FrameRecorder, seed: int) -> None:
    from prepare_drawer import BLOCK_SIZE, CLOSED, FLOOR, HANDLE, TRAVEL

    await task.do_command({"command": "reset", "seed": seed}, timeout=20.0)
    ctrl.grip_open = 1.0
    await ctrl.move_home(0.5)

    async def slide_drawer(target_y: float) -> None:
        (dx, dy, dz), _ = await _prop_pos(world, "drawer_tray")
        handle = (dx + HANDLE[0], dy + HANDLE[1], dz + HANDLE[2] - 0.007)
        await ctrl.set_gripper(1.0, seconds=0.30)
        await ctrl.move_cartesian((handle[0], handle[1], handle[2] + 0.11))
        await ctrl.move_cartesian(handle, speed_m_s=0.14)
        await ctrl.set_gripper(0.0, seconds=0.50)
        end = (handle[0], handle[1] + target_y - dy, handle[2])
        await ctrl.move_cartesian(end, speed_m_s=0.14)
        await ctrl.set_gripper(1.0, seconds=0.35)
        await ctrl.move_cartesian((end[0], end[1], end[2] + 0.11), speed_m_s=0.18)

    await slide_drawer(CLOSED[1] + TRAVEL - 0.015)
    (dx, dy, dz), _ = await _prop_pos(world, "drawer_tray")
    (bx, by, bz), _ = await _prop_pos(world, "drawer_block")
    await ctrl.move_cartesian((bx, by, bz + 0.14))
    await ctrl.move_cartesian((bx, by, max(0.018, bz - 0.007)), speed_m_s=0.14)
    await ctrl.set_gripper(0.0, seconds=0.50)
    await ctrl.move_cartesian((bx, by, bz + 0.16), speed_m_s=0.18)
    lifted_pos, _ = await _prop_pos(world, "drawer_block")
    tcp_pos, _ = await ctrl.tcp_pose()
    off = _sub(lifted_pos, tcp_pos)
    dest = (dx, dy, dz + FLOOR + BLOCK_SIZE / 2 + 0.005)
    rel = _sub(dest, off)
    await ctrl.move_cartesian((rel[0], rel[1], rel[2] + 0.14))
    await ctrl.move_cartesian(rel, speed_m_s=0.14)
    await ctrl.set_gripper(1.0, seconds=0.40)
    await ctrl.move_cartesian((rel[0], rel[1], rel[2] + 0.14), speed_m_s=0.18)
    await rec.mark_poster()
    await slide_drawer(CLOSED[1] - 0.018)
    await ctrl.move_home(0.8)


async def oracle_cups(ctrl: ArmController, world: Any, task: Any, rec: FrameRecorder, seed: int) -> None:
    from prepare_cups import CUPS, SOLO_SHELF_Z

    await task.do_command({"command": "reset", "seed": seed}, timeout=20.0)
    ctrl.grip_open = 1.0
    await ctrl.move_home(0.5)

    for idx in (1, 2):
        upper_name = CUPS[idx]
        lower_name = CUPS[idx - 1]
        (ux, uy, uz), _ = await _prop_pos(world, upper_name)
        (lx, ly, lz), _ = await _prop_pos(world, lower_name)
        # Single-wall rim pinch at +Y rim (r = 37.2 mm): inner finger enters hollow center, outer finger clears outside.
        rim_y = uy + 0.0372
        await ctrl.set_gripper(1.0, seconds=0.30)
        await ctrl.move_cartesian((ux, rim_y, uz + 0.22))
        await ctrl.move_cartesian((ux, rim_y, uz + 0.076), speed_m_s=0.13)
        await ctrl.set_gripper(0.0, seconds=0.55)
        await ctrl.move_cartesian((ux, rim_y, uz + 0.25), speed_m_s=0.15)
        held_pos, _ = await _prop_pos(world, upper_name)
        tcp_pos, _ = await ctrl.tcp_pose()
        off = _sub(held_pos, tcp_pos)
        above = (lx - off[0], ly - off[1], lz + 0.16 - off[2])
        await ctrl.move_cartesian(above, speed_m_s=0.18)
        held_pos, _ = await _prop_pos(world, upper_name)
        (lx, ly, lz), _ = await _prop_pos(world, lower_name)
        tcp_pos, _ = await ctrl.tcp_pose()
        dx, dy = lx - held_pos[0], ly - held_pos[1]
        target_cup_z = lz + SOLO_SHELF_Z + 0.012
        drop_tcp = (tcp_pos[0] + dx, tcp_pos[1] + dy, tcp_pos[2] + (target_cup_z - held_pos[2]))
        await ctrl.move_cartesian((drop_tcp[0], drop_tcp[1], above[2]), speed_m_s=0.12)
        await ctrl.move_cartesian(drop_tcp, speed_m_s=0.09)
        await ctrl.set_gripper(1.0, seconds=0.45)
        await ctrl.move_cartesian((drop_tcp[0], drop_tcp[1], drop_tcp[2] + 0.14), speed_m_s=0.18)

    await ctrl.move_home(0.8)
    await asyncio.sleep(0.35)
    await rec.mark_poster()


async def oracle_pusht(ctrl: ArmController, world: Any, task: Any, rec: FrameRecorder, seed: int, geom_path: Path) -> None:
    import runpy

    geom = runpy.run_path(str(geom_path))
    Pose = geom["Pose"]
    in_world = geom["in_world"]
    yaw_pose = geom["yaw_pose"]
    wrap = geom["wrap"]
    t_overlap = geom["t_overlap"]
    T_GOAL = geom["T_GOAL"]
    T_MIN_IOU = geom["T_MIN_IOU"]
    scale = 1.45

    contacts = tuple(
        (x * scale, y * scale, dx, dy)
        for x, y, dx, dy in (
            (-0.033, 0.049, 0, -1),
            (0.0, 0.049, 0, -1),
            (0.033, 0.049, 0, -1),
            (0.0, -0.049, 0, 1),
            (-0.055, 0.038, 1, 0),
            (0.055, 0.038, -1, 0),
            (-0.014, -0.028, 1, 0),
            (0.014, -0.028, -1, 0),
            (-0.037, 0.025, 0, 1),
            (0.037, 0.025, 0, 1),
        )
    )

    def choose_push(pose: Any) -> tuple[Point, Point]:
        px, py, pz = pose.position
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        # Closed fingertip bottom stays ~10 mm above bench while contacting middle of 36 mm T-block.
        height = 0.028 - pz
        best = None
        for x, y, dx, dy in contacts:
            wx, wy = c * dx - s * dy, s * dx + c * dy
            moment = x * dy - (y - 0.015 * scale) * dx
            radius = 0.012 * abs(wx) + 0.014 * abs(wy)
            approach = in_world(pose, (x - (radius + 0.014) * dx, y - (radius + 0.014) * dy, height))
            for travel in (0.004, 0.008, 0.016, 0.028, 0.042):
                end = in_world(pose, (x + (travel - radius) * dx, y + (travel - radius) * dy, height))
                pred = yaw_pose((px + travel * wx, py + travel * wy, pz), pose.yaw + (270.0 / (scale * scale)) * travel * moment)
                cost = math.dist(pred.position[:2], T_GOAL.position[:2]) + 0.055 * abs(wrap(pred.yaw - T_GOAL.yaw))
                if best is None or cost < best[0]:
                    best = (cost, approach, end)
        assert best is not None
        return best[1], best[2]

    await task.do_command({"command": "reset", "seed": seed}, timeout=20.0)
    ctrl.grip_open = 1.0
    await ctrl.move_home(0.5)
    await ctrl.set_gripper(0.0, seconds=0.45)

    poster_taken = False
    for _ in range(42):
        pos, quat = await _prop_pos(world, "t_block")
        pose = Pose(pos, quat)
        iou = t_overlap(pose)
        if not poster_taken and iou >= 0.35:
            await rec.mark_poster()
            poster_taken = True
        if iou >= max(T_MIN_IOU, 0.87) and pose.upright:
            break
        approach, end = choose_push(pose)
        await ctrl.move_cartesian((approach[0], approach[1], approach[2] + 0.055), speed_m_s=0.28, min_seconds=0.30, hold_steps=2)
        await ctrl.move_cartesian(approach, speed_m_s=0.14, min_seconds=0.25, hold_steps=2)
        await ctrl.move_cartesian(end, speed_m_s=0.10, min_seconds=0.30, hold_steps=3)
        await ctrl.move_cartesian((end[0], end[1], end[2] + 0.055), speed_m_s=0.22, min_seconds=0.25, hold_steps=2)

    if not poster_taken:
        await rec.mark_poster()
    await ctrl.move_home(0.8)
    await asyncio.sleep(0.25)


async def oracle_plug(ctrl: ArmController, world: Any, task: Any, rec: FrameRecorder, seed: int, rj45_path: Path) -> None:
    import runpy

    rj = runpy.run_path(str(rj45_path))
    PropPose = rj["PropPose"]
    PLUG = rj["PLUG"]
    SOCKET = rj["SOCKET"]
    seated_pose = rj["seated_pose"]
    seating = rj["seating"]

    async def pose_of(name: str) -> Any:
        p, q = await _prop_pos(world, name)
        return PropPose(p, q)

    await task.do_command({"command": "reset", "seed": seed}, timeout=20.0)
    ctrl.grip_open = 1.0
    await ctrl.move_home(0.5)

    plug, socket = await pose_of(PLUG), await pose_of(SOCKET)
    target = seated_pose(socket)
    # Grasp RobotiqBoot (plug-local z = 44..76 mm) at z_local = 0.064 m so pads stay well clear of rails and socket collar.
    grasp_pt = plug.in_world((0.0, 0.0, 0.064))
    hover_pt = _add(grasp_pt, (0.0, 0.0, 0.095))

    await ctrl.move_cartesian(hover_pt, target_quat=DOWN_QUAT)
    await ctrl.move_cartesian(grasp_pt, target_quat=DOWN_QUAT, speed_m_s=0.12)
    await ctrl.set_gripper(0.0, seconds=0.60)
    await ctrl.move_cartesian(hover_pt, target_quat=DOWN_QUAT, speed_m_s=0.14)

    lifted = await pose_of(PLUG)
    if lifted.position[2] - plug.position[2] < 0.045:
        raise RuntimeError(f"plug did not lift cleanly: {plug.position} -> {lifted.position}")

    tcp_p, _ = await ctrl.tcp_pose()
    off = _sub(lifted.position, tcp_p)
    await ctrl.move_cartesian(_sub(socket.in_world((0.0, 0.0, 0.115)), off), target_quat=DOWN_QUAT, speed_m_s=0.20)

    # Align plug orientation to socket cavity before approaching mouth.
    aligned = await pose_of(PLUG)
    tcp_p, tcp_q = await ctrl.tcp_pose()
    corr = _mul(target.orientation_wxyz, _conj(aligned.orientation_wxyz))
    desired_tcp_q = _norm_q(_mul(corr, tcp_q))
    off_corr = _rot(corr, _sub(aligned.position, tcp_p))
    mouth_hover = target.in_world((0.0, 0.0, 0.020))
    await ctrl.move_cartesian(_sub(mouth_hover, off_corr), target_quat=desired_tcp_q, speed_m_s=0.10, min_seconds=0.55)

    # Closed-loop 7-DOF Jacobian servo down the keyed RJ45 cavity.
    q_cmd = await ctrl.joints()
    heights = (0.018, 0.016, 0.014, 0.012, 0.010, 0.008, 0.006, 0.004, 0.002, 0.0004)
    for height in heights:
        goal = target.in_world((0.0, 0.0, height))
        for _ in range(28):
            cur_plug = await pose_of(PLUG)
            fit = seating(cur_plug, socket)
            err = _sub(goal, cur_plug.position)
            if math.hypot(*err) < 0.00022 and fit.angular_error_deg < 0.35:
                break
            q_now = await ctrl.joints()
            jac, tcp_p, _ = franka_tcp_jacobian(q_now)
            rot_err = _mul(target.orientation_wxyz, _conj(cur_plug.orientation_wxyz))
            lever = _sub(tcp_p, cur_plug.position)
            shift = _add(err, _sub(_rot(rot_err, lever), lever))
            sign = math.copysign(2.0, rot_err[0])
            twist = (*shift, sign * rot_err[1], sign * rot_err[2], sign * rot_err[3])
            dq = damped_step(jac, twist, damping=0.025, q_current=q_now, nullspace_gain=0.04)
            gain = min(0.55, 0.006 / max(max(map(abs, dq)), 1e-4))
            q_cmd = _clamp_joints([q + gain * d for q, d in zip(q_cmd, dq, strict=True)])
            await ctrl.stream([{"joint_positions": q_cmd, "percent_open": 0.0}, {"joint_positions": q_cmd, "percent_open": 0.0}])

    await ctrl.set_gripper(1.0, seconds=0.50)
    tcp_p, tcp_q = await ctrl.tcp_pose()
    await ctrl.move_cartesian(_add(tcp_p, (0.0, 0.0, 0.10)), target_quat=tcp_q, speed_m_s=0.16)
    await ctrl.move_home(0.8)
    await asyncio.sleep(0.35)
    await rec.mark_poster()


async def run_oracle(args: argparse.Namespace) -> None:
    from grpclib.client import Channel
    from viam.components.arm.client import ArmClient
    from viam.components.camera.client import CameraClient
    from viam.components.generic.client import GenericClient
    from viam.components.gripper.client import GripperClient

    scene_cam_name = "droid-scene-cam" if args.task == "clutter" else "scene-cam"
    channel = Channel(path=args.socket)
    try:
        arm = ArmClient("arm", channel)
        grip = GripperClient("gripper", channel)
        world = GenericClient("sim-world", channel)
        task = GenericClient("task", channel)
        cam = CameraClient(scene_cam_name, channel)
        ctrl = ArmController(arm, world, rate_hz=15.0)

        rec = FrameRecorder(cam, poll_dt=args.poll_dt)
        rec.start()
        try:
            if args.task == "clutter":
                await oracle_clutter(ctrl, grip, world, rec, args.seed)
            elif args.task == "drawer":
                await oracle_drawer(ctrl, world, task, rec, args.seed)
            elif args.task == "cups":
                await oracle_cups(ctrl, world, task, rec, args.seed)
            elif args.task == "pusht":
                await oracle_pusht(ctrl, world, task, rec, args.seed, args.scene_dir / "geometry.py")
            elif args.task == "plug":
                await oracle_plug(ctrl, world, task, rec, args.seed, args.scene_dir / "rj45.py")
            await asyncio.sleep(0.45)
        finally:
            await rec.stop()

        score = dict(await task.do_command({"command": "eval"}, timeout=20.0))
        print("ORACLE_SCORE", json.dumps(score), flush=True)
        if not score.get("pass"):
            raise RuntimeError(f"Oracle run for {args.task} did not pass: {score}")
        rec.save(args.video, args.poster, fps=args.fps)
        print("ORACLE_MEDIA_SAVED", json.dumps({"frames": len(rec.frames), "video": str(args.video), "poster": str(args.poster)}), flush=True)
    finally:
        channel.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=("clutter", "drawer", "cups", "pusht", "plug"))
    p.add_argument("--socket", required=True, help="Path to viam-server parent.sock")
    p.add_argument("--scene-dir", type=Path, default=Path("."), help="Generated scene bundle directory (for geometry.py/rj45.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", type=Path, help="Output .mp4 path")
    p.add_argument("--poster", type=Path, help="Output .jpg path")
    p.add_argument("--poll-dt", type=float, default=0.075)
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()
    asyncio.run(run_oracle(args))


if __name__ == "__main__":
    main()

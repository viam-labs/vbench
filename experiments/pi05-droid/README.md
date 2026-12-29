# `benchmarks:pi05-droid`

Self-contained Viam Registry policy module and benchmark harness for running Physical Intelligence's official [`pi05_droid_jointpos`](https://github.com/Physical-Intelligence/openpi) (`π0.5-DROID`) vision-language-action checkpoint in closed loop at 15 Hz on a Franka Emika Panda + Robotiq 2F-85 workcell in Viam Isaac Sim.

## Overview

- **Model**: `benchmarks:pi05-droid:policy` (`rdk:component:generic`)
- **Default checkpoint**: `pi05_droid_jointpos` (pinned byte-for-byte via SHA-256 in `checkpoint-jointpos.manifest` and auto-bootstrapped into `runtime_dir` on first use)
- **Control loop**: 8-step open-loop joint-position chunks streamed lockstep at 15 Hz (`stream_joint_and_gripper`) with binary DROID gripper thresholding and calibrated exterior + wrist RGB cameras (`1280×720`, `224×224` model resize with aspect pad)

## Configuration

Add `benchmarks:pi05-droid` to a Franka Panda + Robotiq 2F-85 Viam workcell configuration:

```json
{
  "name": "policy",
  "api": "rdk:component:generic",
  "model": "benchmarks:pi05-droid:policy",
  "attributes": {
    "checkpoint": "pi05_droid_jointpos",
    "mode": "jointpos",
    "horizon": 8,
    "binary_gripper": true,
    "arm": "arm",
    "gripper": "gripper",
    "world": "sim-world",
    "scene_camera": "scene-cam",
    "wrist_camera": "wrist-cam",
    "task": "task",
    "default_task": "cups"
  }
}
```

### Calibrated DROID Workcell Settings

For zero-shot transfer without fine-tuning, configure the Franka + Robotiq workcell with:

- **Arm (`viam-labs:isaac-sim:arm`)**: base at `(-180, 0, 0)` mm, `stiffness: 400`, `damping: 80`, `disable_gravity: true`, `solver_position_iteration_count: 64`, `solver_velocity_iteration_count: 4`, `max_depenetration_velocity: 5.0`, home joints `[0, -36, 0, -144, 0, 108, 0]` deg.
- **Gripper (`viam-labs:isaac-sim:gripper`)**: Robotiq 2F-85 with `robotiq_parallel_grip: true`, `joint_name: "finger_joint"`, `open_position: 0.0`, `closed_position: 0.7854`, `drive_stiffness: 50`, `drive_damping: 3`, `tcp_offset_m: 0.256`.
- **Exterior camera (`scene-cam`)**: `1280×720`, `fov_deg: 104`, translation `(-130, 570, 660)` mm, orientation `(o_x: 0.6742, o_y: -0.6639, o_z: 0.3236, theta: 120.73)` in `world`.
- **Wrist camera (`wrist-cam`)**: `1280×720`, `fov_deg: 75`, parent `"arm"`, translation `(30, 62, 74)` mm, orientation `(o_x: -0.1449, o_y: 0.1449, o_z: -0.9788, theta: 91.21)`.

## `DoCommand` API

- **Warm up XLA compilation cache**:
  ```json
  {"command": "warmup"}
  ```
- **Run a benchmark task schedule (`clutter`, `drawer`, `cups`, `pusht`, `plug`)**:
  ```json
  {"command": "run", "task": "cups", "horizon": 8}
  ```
- **Run an arbitrary natural-language instruction**:
  ```json
  {"command": "run", "prompt": "stack the red cups", "chunks": 82, "horizon": 8}
  ```

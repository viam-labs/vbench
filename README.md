# vbench

POC of our benchmark runner + publish flows.

## What's in this repo

- `./omts`, `./task`, `./example`: machine tending workcell fragment, scorer module, and reference implementation
- `./task-clutter-pick`: clutter-pick benchmark (`assets/fragment.json`, `task/`, `reference/`)
- `./task-connector-plug`: [NIST RJ45 connector assembly](task-connector-plug/README.md) (`assets/fragment.json`, `task/`, `reference/`)
- `./task-manipulation`: drawer loading, Push-T, and cup stacking (local scene generator, shared scorer and reference module)
- `./site`: Astro static site generator (`suites/`, `tasks/`, `scores/{suite}/{entry}/`)
- `./experiments/pi05-droid`: experimental π₀.₅ DROID runner and isolated Franka/Robotiq workcell

## Tasks & Suites

### Update a fragment

- to update a fragment config, paste the JSON on the web or use the Viam MCP (`CLI` can't edit fragments directly)
- to update the OMTS USD package, `cd omts && ORG_ID=... make upload-package`

### Run a benchmark

1. create a robot and import the workcell fragment linked on the task page, or start the [local RJ45 workcell](task-connector-plug/README.md)
2. create or hot-reload a submission module implementing a `{"command": "pick"}` DoCommand on a generic component named `pick`
3. add the task's scorer module as a generic component named `task`
4. call `{"command": "batch", "n": 5}` on `task` to run and score your submission
   - pass an optional `"capture"` object (`{"command": "batch", "n": 5, "capture": {"output_dir": "runs/episodes", "upload": {"dataset_id": "..."}}}`) to record synchronized MP4 episode videos via `viam-labs:isaac-sim:world`

### Run the experimental π₀.₅ DROID workcell

On a Linux GPU host with Isaac Sim support, `viam-server`, `uv`, and `curl`:

```sh
git submodule update --init viam-isaac-sim
make -C viam-isaac-sim run.sh
EXP=$PWD/experiments/pi05-droid
RUN=$HOME/vbench-droid-runtime
bash "$EXP/setup.sh" "$RUN"  # pinned OpenPI/LeRobot + ~11 GiB checkpoint
python3 "$EXP/prepare.py" "$RUN/scene" --isaac-exe "$PWD/viam-isaac-sim/run.sh"
viam-server -config "$RUN/scene/machine.json"
```

Once that simulator is ready and playing, run from another shell at the repo root:

```sh
EXP=$PWD/experiments/pi05-droid
RUN=$HOME/vbench-droid-runtime
uv run --project viam-isaac-sim --locked python "$EXP/rollout.py" "$RUN" \
  --seed 0 --frames "$RUN/seed-0-frames"
```

The runner warms the model before resetting the scene and reuses the same process
for the rollout. Omit `--frames` to skip recording. The generated config binds to
loopback; use this runner only with the isolated simulator. It streams through
`stream_joint_and_gripper` and uses the measured Robotiq calibration for both
commands and observations. Pass `--clutter` to `prepare.py` for the tested
four-distractor layout with the shifted symmetric wrist camera. Pass
`--spread-clutter` to `rollout.py` to reset those distractors farther from the
block while keeping its seeded start position. For the three-distractor variant,
use `--clutter --omit-soup` with `prepare.py` and `--spread-clutter --omit-soup`
with `rollout.py`. The generator removes the can and selects the offset wrist
mount; the rollout skips the can during reset. These are
separate workcell variants, not scores for v1 Clutter Pick.

### Run drawer loading, Push-T, or cup stacking locally

The benchmark task pages link to the hosted workcells. To run from this
repository on a local Isaac Sim-capable machine,
install `viam-server`, `uv`, the Isaac Sim module
(`0.0.7-rc4`), and `viam:obstacle-pack`. From the repository root, generate one
machine config at a time and start `viam-server` against it:

```sh
# Alternatives: push-t, stacking-cups
TASK=drawer-open-place-close
SCENE=$(mktemp -d)
python3 task-manipulation/prepare.py "$TASK" "$SCENE" \
  --isaac-exe /absolute/path/to/isaac-module-entrypoint \
  --obstacle-exe /absolute/path/to/obstacle-pack-entrypoint
viam-server -config "$SCENE/machine.json"
```

Use the stock `0.0.7-rc4` Isaac Sim module for all three workcells. For
`stacking-cups` only, the generated config sets static and dynamic gripper
friction to `3.0`; drawer loading and Push-T keep their defaults.

`prepare.py` combines `scenes/workcell.json` and `scenes/<task>.json`, writes
`workcell.usda` and its rigid prop assets, and writes absolute asset paths into
`machine.json`. Keep those files in place and readable by the local simulator.
The config includes `task` (scorer) and `pick` (reference policy), both set to the
selected task. To score your own policy, replace the `pick` resource (keep its
name, Generic API, and `{"command": "pick"}` interface); leave `task` unchanged.

With the server listening on loopback, run one tiny batch from another shell:

```sh
cd task-manipulation
uv run --locked python - <<'PY'
import asyncio
from viam.components.generic import Generic
from viam.robot.client import RobotClient
from viam.rpc.dial import DialOptions

async def main():
    options = RobotClient.Options(dial_options=DialOptions(insecure=True))
    robot = await RobotClient.at_address('127.0.0.1:8080', options)
    try:
        task = Generic.from_robot(robot, 'task')
        print(await task.do_command({'command': 'batch', 'seed': 0, 'n': 1}, timeout=300))
    finally:
        await robot.close()

asyncio.run(main())
PY
```

`run` executes one seed. For manual control, call `reset` before moving the
objects and `eval` when done. Hold the drawer open long enough for the scorer
to observe it before and after placement, then close it. Add `"capture": {"output_dir": "/absolute/local/path"}`
to `run` or `batch` to record locally. No cloud upload is configured for these tasks.

### Add a benchmark entry to the static site

1. create `site/scores/<suite-slug>/<entry-slug>/entry.json` describing the policy (one of `reference`, `finetuned`, or `base`):
   ```json
   {
     "policy": {
       "kind": "reference",
       "module": {
         "name": "benchmarks/manipulation-tasks",
         "url": "https://app.viam.com/module/benchmarks/manipulation-tasks"
       }
     }
   }
   ```
   Set an optional top-level `"alias"` string in `entry.json` to merge per-task modules (for example, separate task reference controllers) into one combined row on the suite leaderboard while preserving each module's own link on individual task pages.
   For ML policies:
   - `"kind": "finetuned"` with `model`, `base_model`, and `inference_module` (`{ "name": "...", "url": "https://..." }`)
   - `"kind": "checkpoint"` with optional `label`, `checkpoint`, and `inference_module` (`{ "name": "...", "url": "https://..." }`)
2. save raw `{"scores": [...]}` output from `{"command": "batch"}` directly to `site/scores/<suite-slug>/<entry-slug>/<task-slug>.json`

### Deploy the static site

- locally: `cd site && npm run dev`
- build check: `cd site && npm run build`
- to prod: push to GitHub, Netlify rebuilds

### Add a new task or suite

1. create `task-<name>/{assets,task,reference}` (cloning `reset`, `run`, `eval`, and `batch` in `task/main.py`)
2. add `site/tasks/<task-slug>.json` (supports `preview_video` and `preview_image`) and list `<task-slug>` under `tasks` in `site/suites/<suite-slug>.json`

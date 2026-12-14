# NIST RJ45 connector assembly

Pick up the upright RJ45 plug from the loading rails and seat it in the matching fixed RJ45 socket. The task ID is still `connector-plug`, but scores and previews from the former cube-and-receptacle workcell are not comparable.

## Run locally

On an Isaac Sim-capable NVIDIA host, install `viam-server`, `uv`, the Isaac Sim module (`0.0.7-rc4`), and `viam:obstacle-pack`. Use local module entrypoints; no hosted Viam fragment or dataset is required. From the repository root:

```sh
SCENE=$(mktemp -d)
uv run --no-project --with usd-core python task-connector-plug/prepare.py "$SCENE" \
  --isaac-exe /absolute/path/to/isaac-module-entrypoint \
  --obstacle-exe /absolute/path/to/obstacle-pack-entrypoint
viam-server -config "$SCENE/machine.json"
```

The generator downloads and checks the two original USDs. To use previously downloaded originals, pass `--asset-dir` pointing to a directory containing `rj45_socket.usd` and `rj45_plug.usd`. Keep the generated stage, wrappers, and USDs together and readable. `assets/fragment.json` is a local config template, not the old hosted fragment.

In another shell, score the bundled oracle on one seed:

```sh
cd task-connector-plug/task
uv run python - <<'PY'
import asyncio
from viam.components.generic import Generic
from viam.robot.client import RobotClient
from viam.rpc.dial import DialOptions

async def main():
    robot = await RobotClient.at_address(
        '127.0.0.1:8080', RobotClient.Options(dial_options=DialOptions(insecure=True))
    )
    try:
        print(await Generic.from_robot(robot, 'task').do_command(
            {'command': 'batch', 'seed': 0, 'n': 1}, timeout=300
        ))
    finally:
        await robot.close()

asyncio.run(main())
PY
```

To score another policy, replace `pick` with your Generic component implementing `{"command": "pick"}`. For manual control, call `reset` with a seed, insert and release the plug, then call `eval`. To record locally, add `"capture": {"output_dir": "/absolute/local/path"}` to `run` or `batch`.

## Asset and scoring conventions

The [socket](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Factory/NIST/rj45_socket.usd) and [plug](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Factory/NIST/rj45_plug.usd) are NVIDIA Isaac 6.2 asset-pack originals: Z-up, `metersPerUnit = 1`, with an authored SDF collision mesh under each nested rigid body. The simulated pair retains its original scale, orientation, and visual geometry. The fixed socket uses the original concave collision mesh as static triangles; for CPU PhysX, the movable plug uses separate colliders for the tip, housing, and latch instead of its authored dynamic SDF. This keeps the socket open and avoids a convex hull over the plug's entire key profile. The simplified contact shapes do not model a flexing latch or electrical link.

The socket opens along +Z and insertion moves along −Z. The [Isaac Lab NIST keypoints](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/contrib/nist/assembly_keypoints.py) give a 28 mm mouth and 15 mm assembled tip; the collision mesh tip is 15.106 mm above the plug's authored root. The scorer measures the tip in the socket frame and requires a lateral error ≤0.8 mm, insertion depth within 1 mm of 12.894 mm, and rotation error ≤2.5° (including the keyed yaw). The plug must stay seated while moving no more than 0.5 mm and rotating no more than 0.75° over 0.25 simulated seconds. `eval` returns `pass`, `seated`, `settled`, and the measured fit errors.

Run scorer tests with `cd task-connector-plug/task && uv run python -m unittest`.

"""Run the experimental Franka/Robotiq Clutter Pick scene, not the v1 workcell."""
import argparse
import asyncio
import base64
import json
import math
import os
import random
import sys
import time
from contextlib import asynccontextmanager
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT = 'Pick up the red block and put it in the purple bin.'
JOINT_LOW = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
JOINT_HIGH = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
HOME_JOINTS = tuple(map(math.radians, (0, -36, 0, -144, 0, 108, 0)))
# Keep the distractors outside the seeded target window and tray entrance.
SPACED_CLUTTER = {
    'clutter_sugar': (0.445, 0.235, 0.025),
    'clutter_soup': (0.205, 0.235, 0.035),
    'clutter_block_blue': (0.415, 0.005, 0.016),
    'clutter_block_yellow': (0.195, 0.015, 0.016),
}


async def reset_scene(world, grip, seed, *, spread_clutter, omit_soup=False):
    async def timeline(command):
        reply = await world.do_command({'command': command}, timeout=20)
        if not reply.get('ok'):
            raise RuntimeError(f'{command} failed: {reply}')

    await timeline('reset')
    await timeline('play')
    await grip.open(timeout=8)
    rng = random.Random(seed)
    spawn = (0.30 + rng.uniform(-0.04, 0.04), 0.08 + rng.uniform(-0.03, 0.03), 0.025)
    poses = {'target_block': spawn}
    if spread_clutter:
        poses.update((name, position) for name, position in SPACED_CLUTTER.items()
                     if not omit_soup or name != 'clutter_soup')
        await timeline('pause')
    try:
        for prop, position in poses.items():
            await world.do_command({'command': 'set_prop_pose', 'prop': prop,
                                    'position': list(position), 'orientation_wxyz': [1, 0, 0, 0]}, timeout=20)
    finally:
        if spread_clutter:
            await timeline('play')
    await asyncio.sleep(0.2)
    return spawn


def interpolate(value, points):
    if value <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in pairwise(points):
        if value <= x1:
            return y0 + (value - x0) / (x1 - x0) * (y1 - y0)
    return points[-1][1]


class JawCalibration:
    def __init__(self, measurements):
        span = measurements[0][1] - measurements[-1][1]
        self.motor_to_closure = [(motor, (measurements[0][1] - gap) / span)
                                 for motor, gap in measurements]
        self.closure_to_motor = [(closure, motor) for motor, closure in self.motor_to_closure]

    def percent_open(self, closure):
        return 1.0 - interpolate(closure, self.closure_to_motor)

    def closure(self, percent_open):
        return interpolate(1.0 - percent_open, self.motor_to_closure)


def action_prefix(joints, actions, jaw):
    # DROID's normalized velocity is up to 0.2 rad per tick. Scale the
    # entire vector to preserve direction within the 45 deg/s speed budget.
    cap = math.radians(45) / 15
    low, high = list(joints), list(joints)
    prefix = []
    for action in actions[:5]:
        delta = [0.2 * value for value in action[:7]]
        peak = max(map(abs, delta))
        scale = min(1.0, cap / peak) if peak else 1.0
        # Reserve room for successive same-direction deltas even if a prior
        # target was not reached. Actual motion is governed by the sim drives.
        for i, v in enumerate(delta):
            room = JOINT_HIGH[i] - 0.015 - high[i] if v > 0 else low[i] - JOINT_LOW[i] - 0.015
            if v:
                scale = min(scale, max(0.0, room) / abs(v))
        delta = [scale * v for v in delta]
        for i, v in enumerate(delta):
            low[i] += min(0.0, v)
            high[i] += max(0.0, v)
        prefix.append({'joint_deltas': delta, 'percent_open': jaw.percent_open(action[7])})
    return prefix


def inference_worker(checkpoint):
    import io

    import numpy as np
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config
    from openpi_client.image_tools import resize_with_pad
    from PIL import Image

    config = get_config('pi05_droid')
    policy = create_trained_policy(config, checkpoint)
    print('READY', flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        for key in ('observation/exterior_image_1_left', 'observation/wrist_image_left'):
            with Image.open(io.BytesIO(base64.b64decode(request[key]))) as image:
                request[key] = resize_with_pad(np.asarray(image.convert('RGB')), 224, 224)
        for key in ('observation/joint_position', 'observation/gripper_position'):
            request[key] = np.asarray(request[key], dtype=np.float32)
        actions = np.asarray(policy.infer(request)['actions'])
        if actions.shape != (config.model.action_horizon, 8) or not np.isfinite(actions).all():
            raise ValueError(f'invalid action chunk: {actions.shape}')
        print(json.dumps(actions.tolist()), flush=True)


@asynccontextmanager
async def machine(socket):
    if socket is not None:
        from grpclib.client import Channel
        from viam.components.arm.client import ArmClient
        from viam.components.camera.client import CameraClient
        from viam.components.generic.client import GenericClient
        from viam.components.gripper.client import GripperClient

        channel = Channel(path=socket)
        try:
            yield (ArmClient('arm', channel), GripperClient('gripper', channel),
                   GenericClient('sim-world', channel), GenericClient('task', channel),
                   CameraClient('droid-scene-cam', channel), CameraClient('droid-wrist-cam', channel))
        finally:
            channel.close()
    else:
        from viam.components.arm import Arm
        from viam.components.camera import Camera
        from viam.components.generic import Generic
        from viam.components.gripper import Gripper
        from viam.robot.client import RobotClient
        from viam.rpc.dial import DialOptions

        client = await RobotClient.at_address('127.0.0.1:8080', RobotClient.Options(dial_options=DialOptions(insecure=True)))
        try:
            yield (Arm.from_robot(client, 'arm'), Gripper.from_robot(client, 'gripper'),
                   Generic.from_robot(client, 'sim-world'), Generic.from_robot(client, 'task'),
                   Camera.from_robot(client, 'droid-scene-cam'), Camera.from_robot(client, 'droid-wrist-cam'))
        finally:
            await client.close()


async def capture_views(directory, cameras):
    start = time.monotonic()
    with (directory / 'times.jsonl').open('x', buffering=1) as timestamps:
        for index in range(1200):
            views = await asyncio.gather(*(cam.get_images(timeout=8) for cam in cameras))
            names = []
            for label, (images, _) in zip(('scene', 'wrist'), views, strict=True):
                data = images[0].data
                ext = 'jpg' if data.startswith(b'\xff\xd8') else 'png'
                name = f'{label}-{index:05d}.{ext}'
                (directory / name).write_bytes(data)
                names.append(name)
            print(json.dumps([*names, time.monotonic() - start]), file=timestamps)
            await asyncio.sleep(0.23)


async def rollout(args):
    jaw = JawCalibration(json.loads((ROOT / 'assets/jaw-map.json').read_text()))
    runtime = args.runtime.resolve()
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false')
    env['PYTHONPATH'] = str(runtime / 'lerobot')
    policy = await asyncio.create_subprocess_exec(
        str(runtime / 'openpi/.venv/bin/python'), __file__, '--infer',
        str(runtime / 'direct/checkpoints/pi05_droid'), cwd=runtime / 'openpi', env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    recording = None
    try:
        async with asyncio.timeout(180):
            while (line := await policy.stdout.readline()) and line.strip() != b'READY':
                print(line.decode().rstrip(), file=sys.stderr)
            if not line:
                raise RuntimeError('policy worker exited before becoming ready')
        async with machine(args.socket) as (arm, grip, world, task, scene, wrist):
            status = await world.do_command({'command': 'status'}, timeout=8)
            if not status.get('playing') or status.get('mock'):
                raise RuntimeError(f'expected the running Isaac Sim world: {status}')

            async def joints():
                reply = await arm.do_command({'command':'get_joint_positions_radians'}, timeout=8)
                return reply['values']

            async def rgb(cam):
                images, _ = await cam.get_images(timeout=8)
                return base64.b64encode(images[0].data).decode('ascii')

            async def observe():
                exterior, hand, q, grip_inputs = await asyncio.gather(
                    rgb(scene), rgb(wrist), joints(), grip.get_current_inputs(timeout=8),
                )
                (motor_closure,) = grip_inputs
                percent = 1.0 - motor_closure
                return {'observation/exterior_image_1_left': exterior,
                        'observation/wrist_image_left': hand,
                        'observation/joint_position': q,
                        'observation/gripper_position': [jaw.closure(percent)], 'prompt': PROMPT}

            async def infer(observation):
                policy.stdin.write(json.dumps(observation).encode() + b'\n')
                await policy.stdin.drain()
                line = await asyncio.wait_for(policy.stdout.readline(), 150)
                if not line:
                    raise RuntimeError('policy worker exited during inference')
                return json.loads(line)

            warm_input = await observe()
            for _ in range(2):
                start = time.monotonic()
                await infer(warm_input)
                print('WARMUP', round(time.monotonic() - start, 3), flush=True)

            spawn = await reset_scene(world, grip, args.seed, spread_clutter=args.spread_clutter, omit_soup=args.omit_soup)
            block = await world.do_command({'command':'get_prop_pose', 'prop':'target_block'}, timeout=8)
            if math.dist(block['pose']['position'], spawn) > 0.003 or math.dist(await joints(), HOME_JOINTS) > 0.08:
                raise RuntimeError('reset did not restore the intended Robotiq workcell starting state')
            if args.frames:
                args.frames.mkdir()
                recording = asyncio.create_task(capture_views(args.frames, (scene, wrist)))
            try:
                for chunk in range(args.chunks):
                    observation = await observe()
                    actions = await infer(observation)
                    prefix = action_prefix(observation['observation/joint_position'], actions, jaw)
                    reply = await world.do_command({'command':'stream_joint_and_gripper', 'arm':'arm',
                                                    'gripper':'gripper', 'actions':prefix}, timeout=20)
                    ticks = reply['ticks']
                    if len(ticks) != len(prefix):
                        raise RuntimeError(f'incomplete stream chunk {chunk}')
                    for tick in ticks:
                        tick['measured_droid_closure'] = jaw.closure(tick['measured_percent_open'])
                    print('STREAM', json.dumps({'chunk':chunk, 'policy_actions':actions[:5], 'ticks':ticks}), flush=True)
                print('RESULT', json.dumps(await task.do_command({'command':'eval'}, timeout=20)), flush=True)
            finally:
                if recording is not None:
                    recording.cancel()
                    try:
                        await recording
                    except asyncio.CancelledError:
                        pass
    finally:
        if policy.returncode is None:
            policy.terminate()
            await policy.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--chunks', type=int, default=48)
    parser.add_argument('--socket', help='Explicit simulator viam-server Unix socket; default is 127.0.0.1:8080')
    parser.add_argument('--frames', type=Path, help='Save paired camera frames and timestamps in a new directory')
    parser.add_argument('--spread-clutter', action='store_true', help='Reset distractors farther from the target')
    parser.add_argument('--omit-soup', action='store_true', help='Skip resetting the soup can when it is absent from the scene')
    args = parser.parse_args()
    if not 1 <= args.chunks <= 48:
        parser.error('--chunks must be in [1, 48]')
    asyncio.run(rollout(args))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--infer':
        inference_worker(sys.argv[2])
    else:
        main()

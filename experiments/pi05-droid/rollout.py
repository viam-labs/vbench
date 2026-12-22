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
DRAWER_PROMPT = 'Open the drawer, put the red block in the drawer, and close the drawer.'
DRAWER_STAGES = (
    ('open the drawer', 26),
    ('put the red block in the drawer', 34),
    ('close the drawer', 36),
)
CUPS_STAGES = (
    ('stack the red cups', 82),
)
PUSHT_STAGES = (
    ('push the red T block onto the green T target', 50),
)
PLUG_STAGES = (
    ('pick up the blue connector and put it in the yellow socket', 55),
)
JOINT_LOW = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
JOINT_HIGH = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
HOME_JOINTS = tuple(map(math.radians, (0, -36, 0, -144, 0, 108, 0)))
# Keep the distractors outside the seeded target window and tray entrance.
SPACED_CLUTTER = {
    'clutter_sugar': (0.445, 0.235, 0.025),
    'clutter_mustard': (0.205, 0.235, 0.030),
    'clutter_block_blue': (0.415, 0.005, 0.016),
    'clutter_block_yellow': (0.195, 0.015, 0.016),
}


async def reset_scene(world, grip, seed, *, spread_clutter, omit_soup=False, keep_soup=False):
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
        clutter = dict(SPACED_CLUTTER)
        if keep_soup:
            clutter['clutter_soup'] = (0.205, 0.235, 0.035)
            del clutter['clutter_mustard']
        if omit_soup:
            clutter.pop('clutter_mustard', None)
            clutter.pop('clutter_soup', None)
        poses.update(clutter)
    for prop, position in poses.items():
        await world.do_command({'command': 'set_prop_pose', 'prop': prop,
                                'position': list(position), 'orientation_wxyz': [1, 0, 0, 0]}, timeout=20)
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


def clamp_joints(values):
    return [min(JOINT_HIGH[i] - 0.01, max(JOINT_LOW[i] + 0.01, float(v))) for i, v in enumerate(values)]


def action_prefix(joints, actions, jaw, *, mode='jointpos', horizon=8, binary_gripper=True, lock_gripper_closed=False, max_deg_s=124.0):
    prefix = []
    for action in actions[:horizon]:
        if lock_gripper_closed:
            percent = 0.0
        else:
            grip_cmd = (1.0 if action[7] > 0.5 else 0.0) if binary_gripper else min(1.0, max(0.0, float(action[7])))
            percent = 1.0 - grip_cmd if binary_gripper else jaw.percent_open(grip_cmd)
        if mode == 'jointpos':
            prefix.append({'joint_positions': clamp_joints(action[:7]), 'percent_open': percent})
        else:
            cap = math.radians(max_deg_s) / 15
            delta = [0.2 * float(value) for value in action[:7]]
            peak = max(map(abs, delta))
            scale = min(1.0, cap / peak) if peak else 1.0
            prefix.append({'joint_deltas': [scale * v for v in delta], 'percent_open': percent})
    return prefix


def inference_worker(checkpoint, mode='jointpos'):
    import dataclasses
    import io

    import jax
    import numpy as np
    cache_dir = Path(checkpoint).resolve().parents[2] / 'cache/jax'
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', str(cache_dir))
    import openpi.transforms as _transforms
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config
    from openpi_client.image_tools import resize_with_pad
    from PIL import Image

    config = get_config('pi05_droid')
    if mode == 'jointpos':
        base_factory = config.data.data_transforms
        config = dataclasses.replace(
            config,
            data=dataclasses.replace(
                config.data,
                data_transforms=lambda model: base_factory(model).push(
                    inputs=[_transforms.DeltaActions(_transforms.make_bool_mask(7, -1))],
                    outputs=[_transforms.AbsoluteActions(_transforms.make_bool_mask(7, -1))],
                ),
            ),
        )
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
async def machine(socket, address='127.0.0.1:8080', *, scene_cam='droid-scene-cam', wrist_cam='droid-wrist-cam'):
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
                   CameraClient(scene_cam, channel), CameraClient(wrist_cam, channel))
        finally:
            channel.close()
    else:
        from viam.components.arm import Arm
        from viam.components.camera import Camera
        from viam.components.generic import Generic
        from viam.components.gripper import Gripper
        from viam.robot.client import RobotClient
        from viam.rpc.dial import DialOptions

        api_key = os.environ.get('VIAM_API_KEY')
        api_key_id = os.environ.get('VIAM_API_KEY_ID')
        if api_key and api_key_id:
            opts = RobotClient.Options.with_api_key(api_key=api_key, api_key_id=api_key_id)
        else:
            opts = RobotClient.Options(dial_options=DialOptions(insecure=True))
        client = await RobotClient.at_address(address, opts)
        try:
            yield (Arm.from_robot(client, 'arm'), Gripper.from_robot(client, 'gripper'),
                   Generic.from_robot(client, 'sim-world'), Generic.from_robot(client, 'task'),
                   Camera.from_robot(client, scene_cam), Camera.from_robot(client, wrist_cam))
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
    ckpt_name = 'pi05_droid_jointpos' if args.mode == 'jointpos' else 'pi05_droid'
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_PYTHON_CLIENT_MEM_FRACTION='0.45')
    env['PYTHONPATH'] = str(runtime / 'lerobot')
    policy = await asyncio.create_subprocess_exec(
        str(runtime / 'openpi/.venv/bin/python'), __file__, '--infer',
        str(runtime / 'direct/checkpoints' / ckpt_name), args.mode, cwd=runtime / 'openpi', env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    recording = None
    try:
        async with asyncio.timeout(180):
            while (line := await policy.stdout.readline()) and line.strip() != b'READY':
                print(line.decode().rstrip(), file=sys.stderr)
            if not line:
                raise RuntimeError('policy worker exited before becoming ready')
        scene_cam = 'droid-scene-cam' if args.task == 'clutter' else 'scene-cam'
        wrist_cam = 'droid-wrist-cam' if args.task == 'clutter' else 'wrist-cam'
        async with machine(args.socket, args.address, scene_cam=scene_cam, wrist_cam=wrist_cam) as (
            arm, grip, world, task, scene, wrist
        ):
            status = await world.do_command({'command': 'status'}, timeout=8)
            if not status.get('playing') or status.get('mock'):
                raise RuntimeError(f'expected the running Isaac Sim world: {status}')

            async def joints():
                reply = await arm.do_command({'command':'get_joint_positions_radians'}, timeout=8)
                return reply['values']

            async def rgb(cam):
                images, _ = await cam.get_images(timeout=8)
                return base64.b64encode(images[0].data).decode('ascii')

            async def observe(prompt_text):
                exterior, hand, q, grip_inputs = await asyncio.gather(
                    rgb(scene), rgb(wrist), joints(), grip.get_current_inputs(timeout=8),
                )
                (motor_closure,) = grip_inputs
                percent = 1.0 - motor_closure
                grip_obs = motor_closure if args.mode == 'jointpos' else jaw.closure(percent)
                return {'observation/exterior_image_1_left': exterior,
                        'observation/wrist_image_left': hand,
                        'observation/joint_position': q,
                        'observation/gripper_position': [grip_obs], 'prompt': prompt_text}

            async def infer(observation):
                policy.stdin.write(json.dumps(observation).encode() + b'\n')
                await policy.stdin.drain()
                line = await asyncio.wait_for(policy.stdout.readline(), 150)
                if not line:
                    raise RuntimeError('policy worker exited during inference')
                return json.loads(line)

            if args.prompt is not None:
                schedule = [(args.prompt, args.chunks)]
            elif args.task == 'drawer':
                schedule = list(DRAWER_STAGES)
            elif args.task == 'cups':
                schedule = list(CUPS_STAGES)
            elif args.task == 'pusht':
                schedule = list(PUSHT_STAGES)
            elif args.task == 'plug':
                schedule = list(PLUG_STAGES)
            else:
                schedule = [(PROMPT, args.chunks)]
            warm_input = await observe(schedule[0][0])
            for _ in range(2):
                start = time.monotonic()
                await infer(warm_input)
                print('WARMUP', round(time.monotonic() - start, 3), flush=True)

            seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else [args.seed]
            collected_scores = []
            for episode_seed in seeds:
                if args.task in ('drawer', 'cups', 'pusht', 'plug'):
                    await task.do_command({'command': 'reset', 'seed': episode_seed}, timeout=20)
                    if args.lock_gripper_closed:
                        await grip.grab(timeout=8)
                        await asyncio.sleep(0.3)
                    if math.dist(await joints(), HOME_JOINTS) > 0.08:
                        raise RuntimeError(f'{args.task} reset did not restore arm home state')
                else:
                    spawn = await reset_scene(world, grip, episode_seed, spread_clutter=args.spread_clutter,
                                              omit_soup=args.omit_soup, keep_soup=args.keep_soup)
                    block = await world.do_command({'command':'get_prop_pose', 'prop':'target_block'}, timeout=8)
                    if math.dist(block['pose']['position'], spawn) > 0.006 or math.dist(await joints(), HOME_JOINTS) > 0.08:
                        raise RuntimeError(f'reset did not restore intended starting state: block={block} spawn={spawn}')
                frame_dir = (args.frames / f'seed-{episode_seed}' if len(seeds) > 1 else args.frames) if args.frames else None
                if frame_dir:
                    frame_dir.mkdir(parents=True, exist_ok=True)
                    recording = asyncio.create_task(capture_views(frame_dir, (scene, wrist)))
                try:
                    timed_out = False
                    chunk = 0
                    try:
                        async with asyncio.timeout(args.episode_timeout):
                            for stage_prompt, stage_chunks in schedule:
                                for _ in range(stage_chunks):
                                    observation = await observe(stage_prompt)
                                    actions = await infer(observation)
                                    prefix = action_prefix(observation['observation/joint_position'], actions, jaw,
                                                           mode=args.mode, horizon=args.horizon, binary_gripper=not args.continuous_gripper,
                                                           lock_gripper_closed=args.lock_gripper_closed)
                                    reply = await world.do_command({'command':'stream_joint_and_gripper', 'arm':'arm',
                                                                    'gripper':'gripper', 'actions':prefix}, timeout=20)
                                    ticks = reply['ticks']
                                    if len(ticks) != len(prefix):
                                        raise RuntimeError(f'incomplete stream chunk {chunk}')
                                    for tick in ticks:
                                        tick['measured_droid_closure'] = jaw.closure(tick['measured_percent_open'])
                                    print('STREAM', json.dumps({'seed':episode_seed, 'chunk':chunk, 'prompt':stage_prompt, 'policy_actions':actions[:args.horizon], 'ticks':ticks}), flush=True)
                                    chunk += 1
                    except TimeoutError:
                        timed_out = True
                    result = dict(await task.do_command({'command':'eval'}, timeout=20))
                    result['seed'] = episode_seed
                    result['timed_out'] = timed_out
                    result['chunks_completed'] = chunk
                    collected_scores.append(result)
                    print('RESULT', json.dumps(result), flush=True)
                finally:
                    if recording is not None:
                        recording.cancel()
                        try:
                            await recording
                        except asyncio.CancelledError:
                            pass
                        recording = None
            if args.scores_json is not None:
                import hashlib
                manifest_file = ROOT / ('checkpoint-jointpos.manifest' if args.mode == 'jointpos' else 'checkpoint.manifest')
                manifest_sha = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
                args.scores_json.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    'provenance': {
                        'seeds': seeds,
                        'task': args.task,
                        'checkpoint': ckpt_name,
                        'checkpoint_manifest_sha256': manifest_sha,
                        'mode': args.mode,
                        'horizon': args.horizon,
                        'binary_gripper': not args.continuous_gripper,
                        'spread_clutter': bool(args.spread_clutter),
                        'runner': 'experiments/pi05-droid/rollout.py',
                    },
                    'scores': collected_scores,
                }
                args.scores_json.write_text(json.dumps(payload, indent=2) + '\n')
    finally:
        if policy.returncode is None:
            policy.terminate()
            await policy.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--task', choices=('clutter', 'drawer', 'cups', 'pusht', 'plug'), default='clutter')
    parser.add_argument('--episode-timeout', type=float, default=180.0, help='Per-episode rollout timeout in seconds')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--seeds', help='Comma-separated list of seeds to evaluate in one warm worker session')
    parser.add_argument('--chunks', type=int, default=40)
    parser.add_argument('--horizon', type=int, default=8)
    parser.add_argument('--mode', choices=('jointpos', 'jointvel'), default='jointpos')
    parser.add_argument('--continuous-gripper', action='store_true')
    parser.add_argument('--lock-gripper-closed', action='store_true', help='Keep gripper closed throughout rollout (for planar pushing)')
    parser.add_argument('--prompt', default=None)
    parser.add_argument('--address', default='127.0.0.1:8080')
    parser.add_argument('--socket', help='Explicit simulator viam-server Unix socket; default is --address')
    parser.add_argument('--frames', type=Path, help='Save paired camera frames and timestamps in a directory')
    parser.add_argument('--scores-json', type=Path, help='Write site-compatible scores JSON payload to this path')
    parser.add_argument('--spread-clutter', action='store_true', help='Reset distractors farther from the target')
    parser.add_argument('--omit-soup', action='store_true', help='Skip resetting the fourth distractor when absent')
    parser.add_argument('--keep-soup', action='store_true', help='Reset clutter_soup instead of clutter_mustard')
    args = parser.parse_args()
    if not 1 <= args.chunks <= 120:
        parser.error('--chunks must be in [1, 120]')
    if not 1 <= args.horizon <= 15:
        parser.error('--horizon must be in [1, 15]')
    asyncio.run(rollout(args))


if __name__ == '__main__':
    if len(sys.argv) in (3, 4) and sys.argv[1] == '--infer':
        inference_worker(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else 'jointpos')
    else:
        main()

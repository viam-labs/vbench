"""Generate an Isaac Sim machine config and stage its scene assets."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSET_URL = (
    'https://huggingface.co/datasets/owhan/DROID-sim-environments/resolve/'
    '5b815672a9a2e3ae596ae845188ae4be5c5d2f34/franka_robotiq_2f_85_flattened.usd'
)
ASSET_SHA256 = 'c8d72259834e2e5290754f8580b37efbc0dec079ac6a98b27b167efe6461eb2c'


def check_asset(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != ASSET_SHA256:
        raise ValueError(f'Unexpected SHA-256 for {path}: {actual}')


def prepare(destination, isaac_exe, source, *, clutter=False, omit_soup=False):
    if omit_soup and not clutter:
        raise ValueError('omit_soup requires clutter')
    destination = destination.resolve()
    isaac_exe = isaac_exe.resolve(strict=True)
    assets = destination / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    robot = assets / 'robot.usd'
    if source is not None or not robot.is_file():
        with tempfile.TemporaryDirectory(dir=assets) as temp:
            downloaded = Path(temp) / 'robot.usd'
            if source is None:
                subprocess.run(['curl', '-qfLsS', '--max-time', '180', '-o', str(downloaded), ASSET_URL], check=True)
            else:
                shutil.copyfile(source, downloaded)
            check_asset(downloaded)
            downloaded.replace(robot)
    else:
        check_asset(robot)
    for name in ('robot.urdf', 'butcher-block.usda', 'butcher-block.png'):
        shutil.copyfile(ROOT / 'assets' / name, assets / name)

    config = json.loads((ROOT / 'workcell.json').read_text())
    components = {item['name']: item['attributes'] for item in config['components']}
    if clutter:
        fragment = json.loads((ROOT.parents[1] / 'fragments/clutter-pick.json').read_text())
        original = next(item['attributes'] for item in fragment['components'] if item['name'] == 'sim-world')
        components['sim-world']['props'].extend(
            p for p in original['props'] if p['name'].startswith('clutter_')
            and (not omit_soup or p['name'] != 'clutter_soup')
        )
        if omit_soup:
            components['droid-wrist-cam']['local_position'][1] = -0.0443333333333333
        else:
            components['droid-wrist-cam'].update(
                local_position=[0.001, 0, -0.105],
                local_orientation_wxyz=[-0.30492391874946645, 0.6379822911135299,
                                        0.6379822911135299, -0.30492391874946645],
            )
    components['sim-world']['usd_stage'] = str(assets / 'butcher-block.usda')
    components['arm']['usd_path'] = str(robot)
    components['arm']['kinematics_url'] = (assets / 'robot.urdf').as_uri()
    module = next(m for m in config['modules'] if m['type'] == 'local')
    module['executable_path'] = str(isaac_exe)
    config['network'] = {'bind_address': '127.0.0.1:8080'}
    path = destination / 'machine.json'
    path.write_text(json.dumps(config, indent=2) + '\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--isaac-exe', type=Path, required=True)
    parser.add_argument('--robot-usd', type=Path, help='Reuse a local copy of the pinned USD (still checksum verified)')
    parser.add_argument('--clutter', action='store_true', help='Use four distractors and the tested symmetric wrist mount')
    parser.add_argument('--omit-soup', action='store_true', help='With --clutter, omit the soup can and use the offset wrist mount')
    args = parser.parse_args()
    if args.omit_soup and not args.clutter:
        parser.error('--omit-soup requires --clutter')
    print(prepare(args.destination, args.isaac_exe, args.robot_usd,
                  clutter=args.clutter, omit_soup=args.omit_soup))


if __name__ == '__main__':
    main()

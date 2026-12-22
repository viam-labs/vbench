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


MUSTARD_USD = (
    'https://omniverse-content-production.s3-us-west-2.amazonaws.com/'
    'Assets/Isaac/5.0/Isaac/Props/YCB/Axis_Aligned_Physics/006_mustard_bottle.usd'
)

PARALLEL_GRIP_USDA = """#usda 1.0
(
    defaultPrim = "panda"
    metersPerUnit = 1
    upAxis = "Z"
    subLayers = [
        @./robot.usd@
    ]
)

over "panda" {
    over "Gripper" {
        over "Robotiq_2F_85" {
            over "Joints" {
                over "right_outer_knuckle_joint" (
                    apiSchemas = ["IsaacJointAPI", "PhysxJointAPI", "PhysxMimicJointAPI:rotZ", "PhysicsJointStateAPI:angular"]
                ) {
                    float drive:angular:physics:damping = 0
                    float drive:angular:physics:stiffness = 0
                    float physxMimicJoint:rotZ:dampingRatio = 0
                    float physxMimicJoint:rotZ:gearing = -1
                    float physxMimicJoint:rotZ:naturalFrequency = 0
                    rel physxMimicJoint:rotZ:referenceJoint = </panda/Gripper/Robotiq_2F_85/Joints/finger_joint>
                }
                over "right_inner_finger_joint" (
                    apiSchemas = ["IsaacJointAPI", "PhysxJointAPI", "PhysxMimicJointAPI:rotZ", "PhysicsJointStateAPI:angular"]
                ) {
                    float drive:angular:physics:damping = 0
                    float drive:angular:physics:stiffness = 0
                    float physxMimicJoint:rotZ:dampingRatio = 0
                    float physxMimicJoint:rotZ:gearing = -1
                    float physxMimicJoint:rotZ:naturalFrequency = 0
                    rel physxMimicJoint:rotZ:referenceJoint = </panda/Gripper/Robotiq_2F_85/Joints/finger_joint>
                }
                over "right_inner_finger_knuckle_joint" (
                    apiSchemas = ["IsaacJointAPI", "PhysxJointAPI", "PhysxMimicJointAPI:rotZ", "PhysicsJointStateAPI:angular"]
                ) {
                    float drive:angular:physics:damping = 0
                    float drive:angular:physics:stiffness = 0
                    float physxMimicJoint:rotZ:dampingRatio = 0
                    float physxMimicJoint:rotZ:gearing = 1
                    float physxMimicJoint:rotZ:naturalFrequency = 0
                    rel physxMimicJoint:rotZ:referenceJoint = </panda/Gripper/Robotiq_2F_85/Joints/finger_joint>
                }
                over "left_inner_finger_knuckle_joint" (
                    apiSchemas = ["IsaacJointAPI", "PhysxJointAPI", "PhysxMimicJointAPI:rotZ", "PhysicsJointStateAPI:angular"]
                ) {
                    float drive:angular:physics:damping = 0
                    float drive:angular:physics:stiffness = 0
                    float physxMimicJoint:rotZ:dampingRatio = 0
                    float physxMimicJoint:rotZ:gearing = 1
                    float physxMimicJoint:rotZ:naturalFrequency = 0
                    rel physxMimicJoint:rotZ:referenceJoint = </panda/Gripper/Robotiq_2F_85/Joints/finger_joint>
                }
                over "left_inner_finger_joint" (
                    apiSchemas = ["IsaacJointAPI", "PhysxJointAPI", "PhysxMimicJointAPI:rotZ", "PhysicsJointStateAPI:angular"]
                ) {
                    float drive:angular:physics:damping = 0
                    float drive:angular:physics:stiffness = 0
                    float physxMimicJoint:rotZ:dampingRatio = 0
                    float physxMimicJoint:rotZ:gearing = 1
                    float physxMimicJoint:rotZ:naturalFrequency = 0
                    rel physxMimicJoint:rotZ:referenceJoint = </panda/Gripper/Robotiq_2F_85/Joints/finger_joint>
                }
            }
            over "left_outer_finger_joint" (active = false) {}
            over "right_outer_finger_joint" (active = false) {}
            over "left_inner_knuckle_joint" (active = false) {}
            over "right_inner_knuckle_joint" (active = false) {}
        }
    }
}
"""


def prepare(destination, isaac_exe, source, *, target_root=None, clutter=False, omit_soup=False, mustard=True):
    if omit_soup and not clutter:
        raise ValueError('omit_soup requires clutter')
    destination = destination.resolve()
    assets = destination / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    if target_root is None:
        target_assets = assets
        isaac_exe = isaac_exe.resolve(strict=True)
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
        robot_ref = './robot.usd'
    else:
        if not target_root.is_absolute() or not isaac_exe.is_absolute():
            raise ValueError('target_root and isaac_exe must be absolute simulator-side paths')
        if source is None or not source.is_absolute():
            raise ValueError('--robot-usd must be an absolute simulator-side path when --target-root is set')
        target_assets = target_root / 'assets'
        robot_ref = str(source)
    for name in ('robot.urdf', 'butcher-block.usda', 'butcher-block.png'):
        shutil.copyfile(ROOT / 'assets' / name, assets / name)
    parallel_robot = assets / 'robot-parallel-grip.usda'
    parallel_robot.write_text(PARALLEL_GRIP_USDA.replace('@./robot.usd@', f'@{robot_ref}@'))

    config = json.loads((ROOT / 'workcell.json').read_text())
    components = {item['name']: item['attributes'] for item in config['components']}
    if clutter:
        fragment = json.loads((ROOT.parents[1] / 'fragments/clutter-pick.json').read_text())
        original = next(item['attributes'] for item in fragment['components'] if item['name'] == 'sim-world')
        for raw_prop in original['props']:
            if not raw_prop['name'].startswith('clutter_'):
                continue
            if omit_soup and raw_prop['name'] == 'clutter_soup':
                continue
            prop = dict(raw_prop)
            if prop['name'] == 'clutter_soup' and mustard:
                prop = {
                    'name': 'clutter_mustard',
                    'type': 'usd',
                    'usd_path': MUSTARD_USD,
                    'position': [0.22, 0.18, 0.03],
                    'orientation_wxyz': [1, 0, 0, 0],
                    'ccd': True,
                }
            elif prop.get('type') == 'cube':
                prop.setdefault('mass', 0.04)
                prop.setdefault('ccd', True)
            else:
                prop.setdefault('ccd', True)
            components['sim-world']['props'].append(prop)
    components['sim-world']['usd_stage'] = str(target_assets / 'butcher-block.usda')
    components['arm']['usd_path'] = str(target_assets / 'robot-parallel-grip.usda')
    components['arm']['kinematics_url'] = (target_assets / 'robot.urdf').as_uri()
    module = next(m for m in config['modules'] if m['type'] == 'local')
    module['executable_path'] = str(isaac_exe)
    if target_root is None:
        config['network'] = {'bind_address': '127.0.0.1:8080'}
    path = destination / 'machine.json'
    path.write_text(json.dumps(config, indent=2) + '\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--target-root', type=Path, help='Simulator-side bundle root for cloud configs')
    parser.add_argument('--isaac-exe', type=Path, required=True)
    parser.add_argument('--robot-usd', type=Path, help='Reuse a local copy or simulator-side path of the pinned USD')
    parser.add_argument('--clutter', action='store_true', help='Include the four clutter distractors')
    parser.add_argument('--omit-soup', action='store_true', help='With --clutter, omit the fourth distractor')
    parser.add_argument('--keep-soup', action='store_true', help='With --clutter, use tomato soup can instead of mustard bottle')
    args = parser.parse_args()
    if args.omit_soup and not args.clutter:
        parser.error('--omit-soup requires --clutter')
    print(prepare(args.destination, args.isaac_exe, args.robot_usd,
                  target_root=args.target_root, clutter=args.clutter,
                  omit_soup=args.omit_soup, mustard=not args.keep_soup))


if __name__ == '__main__':
    main()

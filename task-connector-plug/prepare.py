"""Generate local connector-plug machine config from the original NVIDIA NIST USDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from urllib.request import urlretrieve

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
# Reuse the scorer's geometry when this generator is run as a standalone script.
sys.path.insert(0, str(HERE / "task"))
from rj45 import PICKUP_RAIL_Z, PICKUP_XY, PLUG, SOCKET, SOCKET_POSITION, Point, spawn  # noqa: E402

NIST = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Factory/NIST"
ASSETS = {
    "socket": "936c021b7fc29514d1bf92abd9f301bd365769088bacaaebcb440be4aba1dc04",
    "plug": "e4574602f8dddaf157f374c58a1b2c2770bf504f177a8889ea3bc41aec944688",
}


def original(kind: str, out: Path, asset_dir: Path | None) -> Path:
    path = out / f"rj45_{kind}.usd"
    if asset_dir is not None:
        source = asset_dir / path.name
        if source.resolve() != path:
            shutil.copyfile(source, path)
    elif not path.exists():
        temporary = path.with_suffix(".download")
        try:
            urlretrieve(f"{NIST}/{path.name}", temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ASSETS[kind]:
        raise ValueError(f"Asset differs from the inspected NVIDIA release: {path}")
    return path


def collide(prim: Usd.Prim) -> None:
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    # usd-core does not ship the PhysX schemas. Preserve their names as USD metadata.
    schemas = (prim.GetMetadata("apiSchemas") or Sdf.TokenListOp()).GetAppliedItems()
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(list(dict.fromkeys([*schemas, "PhysxCollisionAPI"]))))
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.0005)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


def box(stage: Usd.Stage, path: str, lo: tuple, hi: tuple, *, guide: bool = False) -> Usd.Prim:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*((x + y) / 2 for x, y in zip(lo, hi, strict=True))))
    cube.AddScaleOp().Set(Gf.Vec3f(*(y - x for x, y in zip(lo, hi, strict=True))))
    if guide:
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
        cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    else:
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.26, 0.31, 0.37)])
    collide(cube.GetPrim())
    return cube.GetPrim()


def hull(stage: Usd.Stage, path: str, first: list[Point], second: list[Point]) -> Usd.Prim:
    # Two matching rings, measured in millimetres in the native asset frame.
    mesh = UsdGeom.Mesh.Define(stage, path)
    n = len(first)
    mesh.CreatePointsAttr([Gf.Vec3f(*(v / 1000 for v in point)) for point in (*first, *second)])
    mesh.CreateFaceVertexCountsAttr([n, n] + [4] * n)
    faces = [*range(n), *range(2 * n - 1, n - 1, -1)]
    for i in range(n):
        j = (i + 1) % n
        faces.extend([j, i, n + i, n + j])
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    prim = mesh.GetPrim()
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    collide(prim)
    return prim


def clip(stage: Usd.Stage) -> Usd.Prim:
    # Conservative convex slice of the latch ramp at native z=21.1–29.1 mm.
    # Values are x,z pairs measured from the collision-mesh cross-sections.
    outline = ((-3.55, 21.106), (-5.28, 24.106), (-5.42, 27.106),
               (-5.75, 29.106), (-5.10, 29.106), (-3.55, 23.0))
    return hull(stage, "/Plug/Latch", [(x, -1.25, z) for x, z in outline], [(x, 1.85, z) for x, z in outline])


def taper(stage: Usd.Stage) -> Usd.Prim:
    # The NIST relief is not a thin shaft immediately above the grip body.
    # Its cross-section tapers from 7x11 mm to 5x9 mm before narrowing at 57.106 mm.
    return hull(
        stage, "/Plug/Taper",
        [(-3.24, -5.18, 42.106), (-3.24, 5.78, 42.106), (3.74, 5.78, 42.106), (3.74, -5.18, 42.106)],
        [(-2.24, -4.18, 57.106), (-2.24, 4.78, 57.106), (2.74, 4.78, 57.106), (2.74, -4.18, 57.106)],
    )


def wrap(path: Path, source: Path, kind: str) -> None:
    asset = Usd.Stage.Open(str(source))
    expected = f"factory_rj45_{kind}"
    child = asset.GetDefaultPrim().GetChild(expected)
    native = child.GetChild("collision")
    if (UsdGeom.GetStageMetersPerUnit(asset) != 1 or UsdGeom.GetStageUpAxis(asset) != UsdGeom.Tokens.z
            or not child.HasAPI(UsdPhysics.RigidBodyAPI) or UsdPhysics.MeshCollisionAPI(native).GetApproximationAttr().Get() != "sdf"):
        raise ValueError(f"Unexpected NIST layer configuration in {source}")
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, f"/{kind.capitalize()}").GetPrim()
    stage.SetDefaultPrim(root)
    # Both NVIDIA files place the actual rigid body under an identity Xform.
    # Reference that child directly: get/set_prop_pose must track the moving body.
    root.GetReferences().AddReference(f"./{source.name}", child.GetPath())
    collider = root.GetChild("collision")
    if kind == "socket":
        # rc4 uses CPU PhysX by default; static triangle mesh preserves the real
        # keyed cavity (unlike a convex hull). Remove the source dynamic body.
        root.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit([]))
        collider.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]))
        UsdPhysics.MeshCollisionAPI(collider).CreateApproximationAttr("none")
        collide(collider)
        # Use a sub-clearance speculative contact envelope at the keyed fit.
        # The cavity and the leading shoulder have only 0.114 mm side clearance.
        collider.GetAttribute("physxCollision:contactOffset").Set(0.00005)
    else:
        # CPU PhysX cannot use the authored dynamic SDF plug. Keep the exact
        # NIST visual and 50 g rigid body, and approximate its contact surfaces
        # separately so that a single convex hull cannot bridge the latch gap.
        UsdPhysics.CollisionAPI(collider).CreateCollisionEnabledAttr(False)
        material = UsdShade.Material.Define(stage, "/Plug/Contact")
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(0.65)
        physics.CreateDynamicFrictionAttr(0.45)
        physics.CreateRestitutionAttr(0.0)
        parts = {
            # mm in the native plug frame; inset slightly at close-fit surfaces.
            "KeyTip": ((-4.23, -3.18, 15.106), (-2.27, 3.78, 17.106)),
            "LeadingShoulder": ((-2.25, -5.18, 16.106), (2.74, 5.78, 17.106)),
            "MatingBody": ((-3.24, -5.18, 17.106), (2.74, 5.78, 30.255)),
            "GraspBody": ((-3.24, -5.18, 30.255), (3.74, 5.78, 42.106)),
            "StrainRelief": ((-2.24, -2.19, 57.106), (2.74, 2.79, 77.106)),
        }
        shapes = [box(stage, f"/Plug/{name}", tuple(v / 1000 for v in lo), tuple(v / 1000 for v in hi), guide=True)
                  for name, (lo, hi) in parts.items()]
        shapes.extend((clip(stage), taper(stage)))
        for shape in shapes:
            if shape.GetName() not in ("StrainRelief", "Taper"):
                shape.GetAttribute("physxCollision:contactOffset").Set(0.00005)
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()


def prepare(out: Path, isaac_exe: Path, obstacle_exe: Path, asset_dir: Path | None, *, remote_assets: bool = False) -> Path:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for kind in ASSETS:
        wrap(out / f"bench_{kind}.usda", original(kind, out, asset_dir), kind)

    stage = Usd.Stage.CreateNew(str(out / "workcell.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    box(stage, "/World/Bench", (-0.4, -0.6, -0.05), (0.8, 0.6, 0.0))
    sx, sy, sz = SOCKET_POSITION
    # A mounting plate under the real socket; nothing is placed in its cavity.
    box(stage, "/World/Mount", (sx - 0.035, sy - 0.018, 0.0), (sx + 0.035, sy + 0.018, sz))
    x, y = PICKUP_XY
    # Rest the shoulders on the rails, not the narrow off-centre tip. The
    # channel is clear below the tip and runs along X for seeded randomization.
    box(stage, "/World/Stand", (x - 0.042, y - 0.015, 0.0), (x + 0.042, y + 0.015, PICKUP_RAIL_Z - 0.002))
    for name, near, far in (("RailMinus", -0.015, -0.0036), ("RailPlus", 0.0042, 0.015)):
        box(stage, f"/World/{name}", (x - 0.042, y + near, PICKUP_RAIL_Z - 0.002), (x + 0.042, y + far, PICKUP_RAIL_Z))
    stage.GetRootLayer().Save()

    config = json.loads((HERE / "assets/fragment.json").read_text())
    for mod, executable in zip(config["modules"], (isaac_exe, obstacle_exe), strict=True):
        name = mod["name"]
        mod.clear()
        mod.update(name=name, type="local", executable_path=str(executable.resolve(strict=True)))
    world = next(c["attributes"] for c in config["components"] if c["name"] == "sim-world")
    world["usd_stage"] = str(out / "workcell.usda")
    if remote_assets:
        # Author overrides against verified local layers first, then reference
        # NVIDIA's hosted originals without distributing their files.
        for kind in ASSETS:
            wrapper = Sdf.Layer.FindOrOpen(str(out / f"bench_{kind}.usda"))
            name = f"rj45_{kind}.usd"
            wrapper.UpdateExternalReference(f"./{name}", f"{NIST}/{name}")
            wrapper.Save()
    props = {prop["name"]: prop for prop in world["props"]}
    props[SOCKET].update(usd_path=str(out / "bench_socket.usda"), position=list(SOCKET_POSITION))
    props[PLUG].update(usd_path=str(out / "bench_plug.usda"), position=list(spawn(0).position))
    for directory in ("task", "reference"):
        config["modules"].append({"name": f"connector-{directory}", "type": "local",
                                  "executable_path": str(HERE / directory / "run.sh")})
    path = out / "machine.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--isaac-exe", type=Path, required=True)
    parser.add_argument("--obstacle-exe", type=Path, required=True)
    parser.add_argument("--asset-dir", type=Path, help="Directory containing the original NVIDIA USDs (optional)")
    parser.add_argument("--remote-assets", action="store_true", help="Reference NVIDIA's hosted USDs from the generated wrappers")
    args = parser.parse_args()
    print(prepare(args.destination, args.isaac_exe, args.obstacle_exe, args.asset_dir, remote_assets=args.remote_assets))


if __name__ == "__main__":
    main()

"""NIST RJ45 frames and scoring geometry (metres, quaternions in wxyz order)."""
from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

Point = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
IDENTITY: Quaternion = (1.0, 0.0, 0.0, 0.0)
PLUG = "connector_workpiece"  # Keep the input prop name for existing policies.
SOCKET = "rj45_socket"
SOCKET_POSITION: Point = (0.320, -0.140, 0.035)
PICKUP_XY = (0.300, 0.120)
PICKUP_JITTER_XY = (0.025, 0.0002)  # Most variation is along the loading rails.
PICKUP_RAIL_Z = 0.020
PICKUP_ORIGIN_Z = PICKUP_RAIL_Z - 0.016106

# Isaac Lab NIST assembly_keypoints.py: entry 28 mm, assembled tip 15 mm,
# grasp height 38.8 mm. The authored collision mesh tip is at 15.106 mm.
TIP: Point = (0.0, 0.0, 0.015106)
MOUTH_Z = 0.028
SEATED_TIP_Z = 0.015106
GRASP: Point = (0.00025, 0.00030, 0.0388)
LATERAL_TOLERANCE = 0.0008
DEPTH_TOLERANCE = 0.0010
ANGLE_TOLERANCE_DEG = 2.5
SETTLE_SECONDS = 0.25
SETTLE_POSITION = 0.0005
SETTLE_ANGLE_DEG = 0.75


def add(a: Point, b: Point) -> Point:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def sub(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def conjugate(q: Quaternion) -> Quaternion:
    return q[0], -q[1], -q[2], -q[3]


def multiply(a: Quaternion, b: Quaternion) -> Quaternion:
    w, x, y, z = a
    v, i, j, k = b
    return w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j, w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v


def rotate(q: Quaternion, p: Point) -> Point:
    _, x, y, z = multiply(multiply(q, (0.0, *p)), conjugate(q))
    return x, y, z


def angle_degrees(a: Quaternion, b: Quaternion) -> float:
    # Unit quaternions q and -q encode the same orientation.
    dot = abs(sum(x * y for x, y in zip(a, b, strict=True)))
    return math.degrees(2 * math.acos(min(1.0, dot)))


@dataclass(frozen=True)
class PropPose:
    position: Point
    orientation_wxyz: Quaternion = IDENTITY

    @classmethod
    def from_result(cls, result: Mapping[str, Any]) -> PropPose:
        x, y, z = map(float, result["pose"]["position"])
        w, i, j, k = map(float, result["pose"]["orientation_wxyz"])
        norm = math.hypot(w, i, j, k)
        if not norm or not math.isfinite(norm) or not all(map(math.isfinite, (x, y, z))):
            raise ValueError("invalid simulator prop pose")
        return cls((x, y, z), (w/norm, i/norm, j/norm, k/norm))

    def near(self, other: PropPose) -> bool:
        return (math.dist(self.position, other.position) <= SETTLE_POSITION
                and angle_degrees(self.orientation_wxyz, other.orientation_wxyz) <= SETTLE_ANGLE_DEG)

    def in_world(self, point: Point) -> Point:
        return add(self.position, rotate(self.orientation_wxyz, point))

    def in_local(self, point: Point) -> Point:
        return rotate(conjugate(self.orientation_wxyz), sub(point, self.position))


def spawn(seed: int) -> PropPose:
    rng = random.Random(seed)
    x, y = (p + rng.uniform(-jitter, jitter) for p, jitter in zip(PICKUP_XY, PICKUP_JITTER_XY, strict=True))
    return PropPose((x, y, PICKUP_ORIGIN_Z + 0.0003))


def seated_pose(socket: PropPose) -> PropPose:
    return PropPose(socket.in_world((0.0, 0.0, SEATED_TIP_Z - TIP[2])), socket.orientation_wxyz)


@dataclass(frozen=True)
class Seating:
    lateral_error_m: float
    insertion_depth_m: float
    angular_error_deg: float

    @property
    def depth_error_m(self) -> float:
        return abs(self.insertion_depth_m - (MOUTH_Z - SEATED_TIP_Z))

    @property
    def seated(self) -> bool:
        return (self.lateral_error_m <= LATERAL_TOLERANCE and self.depth_error_m <= DEPTH_TOLERANCE
                and self.angular_error_deg <= ANGLE_TOLERANCE_DEG)


def seating(plug: PropPose, socket: PropPose) -> Seating:
    x, y, z = socket.in_local(plug.in_world(TIP))
    return Seating(math.hypot(x, y), MOUTH_Z - z, angle_degrees(plug.orientation_wxyz, socket.orientation_wxyz))

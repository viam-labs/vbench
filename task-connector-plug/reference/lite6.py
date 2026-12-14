"""Local differential kinematics for the simulated Lite6 insertion stroke."""

import math
from collections.abc import Sequence

from rj45 import IDENTITY, Point, add, multiply, rotate, sub

# Viam Lite6 SVA chain: fixed link translations in metres and local joint
# axes. Derived from viam-ufactory-xarm/arm/lite6_kinematics.json, including
# the lower-forearm filler and the configured 83.6 mm gripper frame.
_CHAIN: tuple[tuple[Point, Point], ...] = (
    ((0, 0, 0), (0, 0, 1)),
    ((0, 0, .2433), (0, 1, 0)),
    ((0, 0, .2), (0, -1, 0)),
    ((.087, 0, 0), (0, 0, -1)),
    ((0, 0, -.2276), (0, 1, 0)),
    ((0, 0, -.0615), (0, 0, -1)),
)


def _cross(a: Point, b: Point) -> Point:
    x, y, z = a
    u, v, w = b
    return y*w - z*v, z*u - x*w, x*v - y*u


def tcp_jacobian(joints: Sequence[float]) -> tuple[list[tuple[float, ...]], Point]:
    """Return the world-frame TCP twist Jacobian and position at joint radians."""
    orientation = IDENTITY
    position: Point = (0, 0, 0)
    axes = []
    for angle, (link, axis) in zip(joints, _CHAIN, strict=True):
        position = add(position, rotate(orientation, link))
        axes.append((position, rotate(orientation, axis)))
        s = math.sin(angle / 2)
        orientation = multiply(orientation, (math.cos(angle / 2), s*axis[0], s*axis[1], s*axis[2]))
    # The terminal gripper mount is a half-turn about its local Y axis.
    tcp = add(position, rotate(orientation, (0, 0, -.0836)))
    columns = [_cross(axis, sub(tcp, origin)) + axis for origin, axis in axes]
    return list(zip(*columns, strict=True)), tcp


def joint_step(jacobian: list[tuple[float, ...]], twist: tuple[float, ...]) -> list[float]:
    """Solve the local 6-DOF step with partial pivoting; reject a singular pose."""
    rows = [list(row) + [value] for row, value in zip(jacobian, twist, strict=True)]
    for i in range(6):
        pivot = max(range(i, 6), key=lambda j: abs(rows[j][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        scale = rows[i][i]
        if abs(scale) < 1e-6:
            raise RuntimeError("connector-plug: singular Lite6 insertion pose")
        rows[i] = [v / scale for v in rows[i]]
        for j in range(6):
            if j != i:
                factor = rows[j][i]
                rows[j] = [a - factor*b for a, b in zip(rows[j], rows[i], strict=True)]
    return [row[-1] for row in rows]

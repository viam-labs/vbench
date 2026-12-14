"""World geometry and score predicates. Distances are in meters, angles in radians."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Point = tuple[float, float, float]
XY = tuple[float, float]
Quat = tuple[float, float, float, float]


@dataclass(frozen=True)
class Pose:
    position: Point
    orientation: Quat = (1.0, 0.0, 0.0, 0.0)

    @property
    def yaw(self) -> float:
        w, x, y, z = self.orientation
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def upright(self) -> bool:
        _, x, y, _ = self.orientation
        return 1 - 2 * (x * x + y * y) >= math.cos(math.radians(8))

    def near(self, other: Pose) -> bool:
        a, b = self.orientation, other.orientation
        rotation = min(math.dist(a, b), math.dist(a, tuple(-q for q in b)))
        return math.dist(self.position, other.position) <= 0.002 and rotation <= 2 * math.sin(math.radians(2) / 4)


def yaw_pose(position: Point, yaw: float) -> Pose:
    return Pose(position, (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))


def wrap(yaw: float) -> float:
    return math.atan2(math.sin(yaw), math.cos(yaw))


def in_world(pose: Pose, point: Point) -> Point:
    x, y, z = point
    px, py, pz = pose.position
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return px + c * x - s * y, py + s * x + c * y, pz + z


DRAWER = "drawer_tray"
BLOCK = "drawer_block"
DRAWER_CLOSED = (0.32, -0.10, 0.025)
DRAWER_TRAVEL = 0.145
DRAWER_OPEN_MIN = 0.120
DRAWER_HANDLE = (0.0, 0.100, 0.067)
DRAWER_FLOOR = 0.004
DRAWER_INNER = (0.051, 0.051)
DRAWER_BLOCK_SIZE = 0.026

T_BLOCK = "t_block"
T_THICKNESS = 0.024
# (center x, center y, width, length); the rectangles meet but do not overlap.
T_RECTS = ((0.0, 0.037, 0.110, 0.024), (0.0, -0.012, 0.028, 0.074))
T_GOAL = Pose((0.32, -0.105, T_THICKNESS / 2))
T_MIN_IOU = 0.85

CUPS = ("cup_large", "cup_medium", "cup_small")
CUP_BASE_XY = (0.32, -0.115)
CUP_RADII = (0.035, 0.030, 0.025)  # exterior radius at the base
CUP_HEIGHT = 0.048
CUP_FLARE = 0.007
CUP_WALL = 0.003
CUP_BASE = 0.009
CUP_GRASP_Z = CUP_HEIGHT + 0.010
# The wide jaws span 24.6–42.4 mm. Extend the tab radially outwards,
# preserving its original inner edge 1 mm inside the rim for nesting.
CUP_TAB_LENGTH = 0.030


def cup_handle(index: int) -> Point:
    return (CUP_RADII[index] + CUP_FLARE - 0.001 + CUP_TAB_LENGTH / 2, 0.0, CUP_GRASP_Z)


PROPS = {
    "drawer-open-place-close": (DRAWER, BLOCK),
    "push-t": (T_BLOCK,),
    "stacking-cups": CUPS,
}
TARGET = {"drawer-open-place-close": BLOCK, "push-t": T_BLOCK, "stacking-cups": CUPS[-1]}
INSTRUCTIONS = {
    "drawer-open-place-close": "Open the drawer, place the block inside, and close the drawer",
    "push-t": "Push the T block to match the target outline",
    "stacking-cups": "Nest the medium cup in the large cup and the small cup in the medium cup",
}


def spawn(task: str, seed: int) -> dict[str, Pose]:
    rng = random.Random(seed)

    def jitter(x: float, y: float, z: float, offset: float) -> Point:
        return x + rng.uniform(-offset, offset), y + rng.uniform(-offset, offset), z

    if task == "drawer-open-place-close":
        return {DRAWER: Pose(DRAWER_CLOSED), BLOCK: Pose(jitter(0.26, 0.195, DRAWER_BLOCK_SIZE / 2, 0.018))}
    if task == "push-t":
        point = jitter(0.31, 0.105, T_THICKNESS / 2, 0.027)
        return {T_BLOCK: yaw_pose(point, rng.uniform(-0.3, 0.3))}
    return {
        CUPS[0]: yaw_pose((*CUP_BASE_XY, 0.0), 0),
        CUPS[1]: yaw_pose(jitter(0.235, 0.060, 0.0, 0.014), math.pi / 2),
        CUPS[2]: yaw_pose(jitter(0.377, 0.145, 0.0, 0.014), -math.pi / 2),
    }


def contained(drawer: Pose, block: Pose) -> bool:
    x, y, z = drawer.position
    bx, by, bz = block.position
    radius = DRAWER_BLOCK_SIZE / math.sqrt(2)  # conservative across block yaw
    return (
        drawer.upright and abs(drawer.yaw) <= math.radians(3) and block.upright
        and abs(bx - x) + radius <= DRAWER_INNER[0]
        and abs(by - y) + radius <= DRAWER_INNER[1]
        and abs(bz - z - DRAWER_FLOOR - DRAWER_BLOCK_SIZE / 2) <= 0.005
    )


@dataclass
class Progress:
    opened: bool = False
    placed_while_open: bool = False
    t_lifted: bool = False

    def observe_drawer(self, drawer: Pose, block: Pose) -> None:
        if drawer.position[1] - DRAWER_CLOSED[1] >= DRAWER_OPEN_MIN:
            if not contained(drawer, block):
                self.opened = True
            elif self.opened:
                self.placed_while_open = True

    def observe_t(self, moved: Pose) -> None:
        if moved.position[2] > T_GOAL.position[2] + 0.008:
            self.t_lifted = True


def _rectangle(pose: Pose, rect: tuple[float, float, float, float]) -> list[XY]:
    x, y, w, h = rect
    return [in_world(pose, (x + sx * w / 2, y + sy * h / 2, 0))[:2]
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _intersection_area(poly: list[XY], clip: list[XY]) -> float:
    """Clip a convex polygon against a CCW convex polygon."""
    for a, b in zip(clip, clip[1:] + clip[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]

        def side(point: XY) -> float:
            return dx * (point[1] - a[1]) - dy * (point[0] - a[0])

        output: list[XY] = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            sp, sq = side(p), side(q)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                output.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
            if sq >= 0:
                output.append(q)
        poly = output
    return abs(sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(poly, poly[1:] + poly[:1]))) / 2


def t_overlap(moved: Pose) -> float:
    source = [_rectangle(moved, rect) for rect in T_RECTS]
    target = [_rectangle(T_GOAL, rect) for rect in T_RECTS]
    area = sum(w * h for _, _, w, h in T_RECTS)
    overlap = min(area, sum(_intersection_area(a, b) for a in source for b in target))
    return overlap / (2 * area - overlap)


def score(task: str, poses: dict[str, Pose], settled: bool, progress: Progress) -> dict[str, bool | float]:
    if task == "drawer-open-place-close":
        drawer, block = poses[DRAWER], poses[BLOCK]
        extension = drawer.position[1] - DRAWER_CLOSED[1]
        closed = math.dist(drawer.position, DRAWER_CLOSED) <= 0.008
        inside = contained(drawer, block)
        return {"pass": settled and closed and inside and progress.placed_while_open,
                "settled": settled, "opened": progress.opened, "placed_while_open": progress.placed_while_open,
                "closed": closed, "in_drawer": inside, "extension_m": extension}
    if task == "push-t":
        moved = poses[T_BLOCK]
        distance = math.dist(moved.position[:2], T_GOAL.position[:2])
        yaw_error = abs(wrap(moved.yaw - T_GOAL.yaw))
        overlap = t_overlap(moved)
        on_surface = moved.upright and abs(moved.position[2] - T_GOAL.position[2]) <= 0.003
        return {"pass": settled and on_surface and overlap >= T_MIN_IOU and not progress.t_lifted,
                "settled": settled, "lifted": progress.t_lifted, "on_surface": on_surface,
                "distance": distance, "yaw_error_deg": math.degrees(yaw_error), "iou": overlap}
    base, middle, top = (poses[name] for name in CUPS)
    base_on_mark = (math.dist(base.position[:2], CUP_BASE_XY) <= 0.012
                    and abs(base.position[2]) <= 0.003 and base.upright)

    def nested(lower: Pose, upper: Pose) -> bool:
        return (upper.upright and math.dist(lower.position[:2], upper.position[:2]) <= 0.003
                and abs(upper.position[2] - lower.position[2] - CUP_BASE) <= 0.003)

    middle_nested, top_nested = nested(base, middle), nested(middle, top)
    return {"pass": settled and base_on_mark and middle_nested and top_nested, "settled": settled,
            "base_on_mark": base_on_mark, "medium_in_large": middle_nested, "small_in_medium": top_nested}

import math
from unittest import TestCase

from main import _orientation_vector, _pose_orientation
from rj45 import angle_degrees, multiply, rotate
from viam.proto.common import Pose


class OrientationTest(TestCase):
    def test_near_downward_pole_preserves_heading_and_tilt(self):
        # A small world-X tilt of a downward, crosswise gripper. RDK
        # encodes the same theta as the untilted tool inside its pole radius.
        a = math.radians(0.25)
        tilt = (math.cos(a / 2), math.sin(a / 2), 0.0, 0.0)
        half = math.sqrt(0.5)
        down = (0.0, half, half, 0.0)
        expected = multiply(tilt, down)
        ox, oy, oz = rotate(expected, (0.0, 0.0, 1.0))
        pose = Pose(o_x=ox, o_y=oy, o_z=oz, theta=90.0)
        self.assertLess(angle_degrees(_pose_orientation(pose), expected), 0.00001)
        self.assertAlmostEqual(_orientation_vector(expected)[3], 90.0)

    def test_outside_pole_uses_longitude_relative_twist(self):
        a = math.radians(2.0)
        tilt = (math.cos(a / 2), math.sin(a / 2), 0.0, 0.0)
        expected = multiply(tilt, (0.0, 0.0, 1.0, 0.0))
        ox, oy, oz, theta = _orientation_vector(expected)
        pose = Pose(o_x=ox, o_y=oy, o_z=oz, theta=theta)
        self.assertLess(angle_degrees(_pose_orientation(pose), expected), 0.00001)
        self.assertGreater(abs(theta), 45.0)

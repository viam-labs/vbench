import math
from unittest import TestCase

from lite6 import joint_step, tcp_jacobian


class Lite6KinematicsTest(TestCase):
    def test_differential_step_has_requested_tcp_displacement(self):
        # Use a nonsingular, tilted insertion posture. A flipped joint axis
        # or lever-arm sign can make a servo diverge even above the socket.
        joints = [-0.41, 0.85, 1.45, -0.04, 0.59, 1.20]
        jacobian, before = tcp_jacobian(joints)
        requested = (0.0002, -0.0001, -0.00025)
        change = joint_step(jacobian, (*requested, 0.0, 0.0, 0.0))
        _, after = tcp_jacobian([a + b for a, b in zip(joints, change, strict=True)])
        self.assertLess(math.dist(after, [p + d for p, d in zip(before, requested, strict=True)]), 1e-6)

    def test_singular_pose_is_rejected_before_actuation(self):
        jacobian, _ = tcp_jacobian([0.0] * 6)
        with self.assertRaisesRegex(RuntimeError, "singular Lite6 insertion pose"):
            joint_step(jacobian, (0.0, 0.0, -0.001, 0.0, 0.0, 0.0))

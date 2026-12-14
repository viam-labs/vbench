import math
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from main import ConnectorPlugTask
from rj45 import PICKUP_JITTER_XY, PICKUP_XY, SOCKET_POSITION, PropPose, seated_pose, seating, spawn


def rz(degrees: float):
    half_angle = math.radians(degrees) / 2
    return math.cos(half_angle), 0.0, 0.0, math.sin(half_angle)


class SeatingTest(TestCase):
    def test_scores_keyed_orientation_not_just_upright(self):
        socket = PropPose(SOCKET_POSITION)
        rotated_plug = PropPose(socket.position, rz(180))
        self.assertFalse(seating(rotated_plug, socket).seated)
        self.assertAlmostEqual(seating(rotated_plug, socket).angular_error_deg, 180)

    def test_rejects_partial_and_excessive_insertion_and_misalignment(self):
        socket = PropPose(SOCKET_POSITION)
        self.assertTrue(seating(seated_pose(socket), socket).seated)
        for delta in ((0, 0, .004), (0, 0, -.002), (.002, 0, 0)):
            with self.subTest(delta=delta):
                self.assertFalse(seating(PropPose(socket.in_world(delta)), socket).seated)

    def test_uses_socket_frame_and_accepts_quaternion_sign_flip(self):
        socket = PropPose((.31, -.16, .04), rz(90))
        plug = PropPose(socket.position, tuple(-v for v in socket.orientation_wxyz))
        self.assertTrue(seating(plug, socket).seated)

    def test_seeded_pickup_stays_in_loading_channel(self):
        before = spawn(9)
        spawn(10)
        self.assertEqual(before, spawn(9))
        self.assertNotEqual(spawn(9).position, spawn(10).position)
        for seed in range(32):
            x, y, _ = spawn(seed).position
            self.assertLessEqual(abs(x - PICKUP_XY[0]), PICKUP_JITTER_XY[0])
            self.assertLessEqual(abs(y - PICKUP_XY[1]), PICKUP_JITTER_XY[1])


class ConnectorStabilityTest(IsolatedAsyncioTestCase):
    async def test_passes_on_stable_seat_and_rejects_transient_slip(self):
        socket = PropPose(SOCKET_POSITION)
        seated = seated_pose(socket)
        slip = PropPose(socket.in_world((.001, 0, 0)))
        for intermediate in (seated, slip):
            with self.subTest(intermediate=intermediate):
                task = ConnectorPlugTask('task')
                task._pose = AsyncMock(side_effect=[socket, seated, intermediate, seated])
                task._sim_time = AsyncMock(side_effect=[0, .1, .26])
                with patch('main.asyncio.sleep', new_callable=AsyncMock):
                    score = await task.eval()
                self.assertEqual(score.passed, intermediate == seated)
                self.assertEqual(score.settled, intermediate == seated)
                self.assertTrue(score.seated)  # End pose alone doesn't tell whether the episode passed.

    async def test_reset_rejects_a_plug_that_remained_in_the_socket(self):
        task = ConnectorPlugTask('task')
        task.world = AsyncMock()
        task._pose = AsyncMock(return_value=seated_pose(PropPose(SOCKET_POSITION)))
        with patch('main.asyncio.sleep', new_callable=AsyncMock), self.assertRaisesRegex(RuntimeError, 'seeded loading position'):
            await task.reset(9)

    async def test_paused_physics_does_not_look_settled(self):
        task = ConnectorPlugTask('task')
        task.world = AsyncMock()
        task.world.do_command.return_value = {'playing': False, 'sim_time': 2.0}
        task._pose = AsyncMock(return_value=PropPose(SOCKET_POSITION))
        with self.assertRaisesRegex(RuntimeError, 'physics is not running'):
            await task.eval()

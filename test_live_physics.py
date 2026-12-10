import math
import unittest

from live_physics import CONTACT_RADIUS, POCKET_FLOOR, POCKETS, STEP, LiveBall, Simulation
from physics import D, LENGTH, R, WIDTH


def solo(x, y, vx, vy):
    simulation = Simulation()
    simulation.next_shot = math.inf
    for ball in simulation.balls[1:]:
        ball.removed = True
    ball = simulation.balls[0] = LiveBall(x, y)
    ball.vx, ball.vy = vx, vy
    return simulation, ball


class ContinuousPoolTest(unittest.TestCase):
    def test_each_pocket_drops_then_removes_ball(self):
        for pocket in POCKETS:
            with self.subTest(pocket=pocket):
                sim, ball = solo(pocket.x-.22*pocket.dx, pocket.y-.22*pocket.dy,
                                 1.4*pocket.dx, 1.4*pocket.dy)
                sim.advance(.21)
                self.assertIs(ball.pocket, pocket)
                self.assertGreater(ball.z, R-POCKET_FLOOR)
                self.assertLess(ball.z, R)
                self.assertIn(0, [row[0] for row in sim.snapshot()['balls']])
                sim.advance(.35)
                self.assertEqual(sim.snapshot()['balls'], [])
                self.assertEqual(sim.pocketed, [0])

    def test_side_cushion_stops_ball_away_from_the_mouth(self):
        sim, ball = solo(.18, .44, .3, 5.8)
        sim.advance(.06)
        self.assertLess(ball.vy, 0)
        self.assertGreater(ball.vx, 0)
        self.assertLessEqual(ball.y, WIDTH/2-CONTACT_RADIUS)
        self.assertIsNone(ball.pocket)

    def test_jaw_and_shelf_hold_balls_without_clearance(self):
        sim, ball = solo(.030, .600, 0, 3.4)
        sim.advance(.020)
        self.assertIsNone(ball.pocket)
        self.assertEqual(ball.z, R)
        self.assertLess(ball.vx, 0)
        sim.advance(.04)
        self.assertIs(ball.pocket, POCKETS[4])
        self.assertLess(ball.z, R)
        sim, ball = solo(0, .63899, 0, .02)
        sim.advance(.15)
        self.assertIsNone(ball.pocket)
        self.assertEqual(ball.z, R)

    def test_shallow_falling_ball_blocks_the_next_ball(self):
        sim, follower = solo(0, .550, 0, 3.4)
        leader = sim.balls[1] = LiveBall(0, .677)
        leader.pocket = POCKETS[4]
        leader.z = R-.001
        sim.advance(.04)
        self.assertLess(follower.vy, 0)
        self.assertIsNone(follower.pocket)

    def test_two_fast_balls_close_the_gap_in_one_step(self):
        sim, left = solo(-.045, 0, 5.8, 0)
        right = sim.balls[3] = LiveBall(.045, 0)
        right.vx = -5.8
        sim.advance(STEP)
        self.assertLess(left.vx, 0)
        self.assertGreater(right.vx, 0)
        self.assertGreaterEqual(right.x - left.x, D)

    def test_stationary_ball_receives_impulse_in_either_index_order(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                sim, left = solo(-.034, 0, 0, 0)
                right = sim.balls[3] = LiveBall(.034, 0)
                moving, stationary = (left, right) if direction > 0 else (right, left)
                moving.vx = direction * 5.8
                sim.advance(STEP)
                self.assertGreater(direction * stationary.vx, 5.)
                self.assertGreaterEqual(right.x - left.x, D)

    def test_equal_time_contacts_use_ball_order(self):
        sim, right = solo(D, 0, -1, 0)
        left = sim.balls[3] = LiveBall(-D, 0)
        center = sim.balls[7] = LiveBall(0, 0)
        left.vx = 1
        sim.advance(STEP)
        # The right ball has the lower index and hits the center first.
        self.assertLess(center.vx, 0)
        self.assertLess(left.vx, 0)
        self.assertGreater(right.vx, 0)

    def test_scratch_defers_a_strike_until_cue_is_respotted(self):
        sim = Simulation()
        sim.balls[0] = LiveBall(0, .677)
        sim.balls[0].pocket = POCKETS[4]
        sim.balls[0].z = 0
        sim.next_shot = 0
        sim.advance(.4)
        self.assertEqual(sim.shots, 1)
        self.assertTrue(sim.balls[0].rolling)
        self.assertIn(0, sim.pocketed)

    def test_automatic_strikes_leave_a_valid_table_and_sink_balls(self):
        sim = Simulation(seed=42)
        for _ in range(60*36):
            sim.advance(1/60)
            rolling = [ball for ball in sim.balls if ball.rolling]
            for i, ball in enumerate(rolling):
                self.assertLessEqual(abs(ball.x), LENGTH/2+.053)
                self.assertLessEqual(abs(ball.y), WIDTH/2+.053)
                for other in rolling[:i]:
                    self.assertGreaterEqual(math.hypot(ball.x-other.x, ball.y-other.y), D-1e-7)
        self.assertEqual(sim.shots, 12)
        self.assertTrue(any(number != 0 for number in sim.pocketed) or sim.racks > 1)


if __name__ == '__main__':
    unittest.main()

import http.client
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import live_physics
import live_server
from live_physics import CONTACT_RADIUS, POCKET_FLOOR, POCKETS, STEP, LiveBall, Simulation
from live_server import (
    MAX_CONTROL_BODY,
    PAUSE_POLL_INTERVAL,
    PT_COMMON_ENV,
    PT_ENV_KEY_RE,
    PT_FLAG_HAS_3D_XYZ,
    PT_FLAG_HAS_QUATS,
    PT_FLAG_RESET_HISTORY,
    PT_MAX_SPP,
    PT_PRESETS,
    PT_QUATS_STRUCT,
    PT_RAW_MC_ENV,
    PT_REMOVED_BALL_XYZ,
    PT_REQ_MAGIC,
    PT_REQ_STRUCT,
    PT_RESP_MAGIC,
    PT_RESP_STRUCT,
    LiveServer,
    encode_rgb8_bmp,
    pack_pt_balls,
    pack_pt_quats,
    run_clock,
)
from physics import D, LENGTH, R, WIDTH, rack


def _wait_until(predicate, timeout=3.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= deadline:
            return value
        time.sleep(interval)


def _drain_stream_until_eof(worker, start_seq=-1, max_parts=64):
    last_seq = start_seq
    for _ in range(max_parts):
        item = worker.next_stream_part(last_seq)
        if item is None:
            return last_seq
        last_seq = item[0]
    raise AssertionError(f'stream did not reach EOF within {max_parts} parts')


def _assert_child_reaped(test_case, pid, timeout=2.0):
    """Verify a spawned child PID has exited and been reaped (immune to PID reuse on POSIX)."""
    if hasattr(os, 'waitpid') and hasattr(os, 'WNOHANG'):
        def _is_reaped():
            try:
                waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                # ECHILD: no longer an active or unreaped zombie child of this process.
                return True
            if waited_pid == pid:
                test_case.fail(f'child pid {pid} exited as an unreaped zombie')
            return False

        test_case.assertTrue(_wait_until(_is_reaped, timeout=timeout), f'child pid {pid} still alive')
        return

    def _is_gone():
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True
        except PermissionError:
            return False

    test_case.assertTrue(_wait_until(_is_gone, timeout=timeout), f'child pid {pid} still alive')


def solo(x, y, vx, vy):
    simulation = Simulation()
    simulation.next_shot = math.inf
    for ball in simulation.balls[1:]:
        ball.removed = True
    ball = simulation.balls[0] = LiveBall(x, y)
    ball.vx, ball.vy = vx, vy
    return simulation, ball


def _q_rotate(q, v):
    w, x, y, z = q
    t = live_physics._q_mul(q, (0.0, v[0], v[1], v[2]))
    r = live_physics._q_mul(t, (w, -x, -y, -z))
    return r[1], r[2], r[3]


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

    def test_no_slip_quaternion_rolling_direction_and_unit_norm(self):
        # Rolling +X by pi/2 * R must rotate top (0, 1, 0) to (+1, 0, 0) in scene.h Y-up coords.
        q_x = live_physics._q_roll_step((1.0, 0.0, 0.0, 0.0), 0.5 * math.pi * R, 0.0, R)
        rx, ry, rz = _q_rotate(q_x, (0.0, 1.0, 0.0))
        self.assertAlmostEqual(rx, 1.0, delta=1e-6)
        self.assertAlmostEqual(ry, 0.0, delta=1e-6)
        self.assertAlmostEqual(rz, 0.0, delta=1e-6)

        # Rolling +Y (scene.h +Z) by pi/2 * R must rotate top (0, 1, 0) to (0, 0, +1).
        q_y = live_physics._q_roll_step((1.0, 0.0, 0.0, 0.0), 0.0, 0.5 * math.pi * R, R)
        yx, yy, yz = _q_rotate(q_y, (0.0, 1.0, 0.0))
        self.assertAlmostEqual(yx, 0.0, delta=1e-6)
        self.assertAlmostEqual(yy, 0.0, delta=1e-6)
        self.assertAlmostEqual(yz, 1.0, delta=1e-6)

        # Degenerate displacement / radius leaves q unchanged; zero-norm result falls back to identity.
        self.assertEqual(live_physics._q_roll_step(q_x, 0.0, 0.0, R), q_x)
        self.assertEqual(live_physics._q_roll_step(q_x, 0.01, 0.0, 0.0), q_x)
        self.assertEqual(live_physics._q_roll_step((0.0, 0.0, 0.0, 0.0), 0.01, 0.0, R), (1.0, 0.0, 0.0, 0.0))

        # 1000 rolling steps along varying directions preserve unit norm.
        q = (1.0, 0.0, 0.0, 0.0)
        for step in range(1000):
            angle = step * 0.07
            q = live_physics._q_roll_step(q, 0.005 * math.cos(angle), 0.005 * math.sin(angle), R)
        self.assertAlmostEqual(math.hypot(*q), 1.0, delta=1e-6)

        # Simulation._step integrates rolling quaternions and snapshot exposes them for active balls.
        sim, ball = solo(0.0, 0.0, 1.0, 0.0)
        self.assertEqual(ball.q, (1.0, 0.0, 0.0, 0.0))
        sim.advance(0.05)
        traveled = ball.x
        expected_q = live_physics._q_roll_step((1.0, 0.0, 0.0, 0.0), traveled, 0.0, R)
        for got, exp in zip(ball.q, expected_q):
            self.assertAlmostEqual(got, exp, delta=1e-6)
        snap = sim.snapshot()
        self.assertEqual(len(snap['quats']), 1)
        self.assertEqual(snap['quats'][0][0], 0)
        self.assertEqual(tuple(snap['quats'][0][1:]), ball.q)
        sim.trigger_break()
        self.assertEqual(len(sim.snapshot()['quats']), 16)
        for row in sim.snapshot()['quats']:
            self.assertEqual(tuple(row[1:]), (1.0, 0.0, 0.0, 0.0))

    def test_no_slip_quaternion_rolling_is_path_dependent(self):
        quarter = 0.5 * math.pi * R
        q_xy = live_physics._q_roll_step((1.0, 0.0, 0.0, 0.0), quarter, 0.0, R)
        q_xy = live_physics._q_roll_step(q_xy, 0.0, quarter, R)

        q_yx = live_physics._q_roll_step((1.0, 0.0, 0.0, 0.0), 0.0, quarter, R)
        q_yx = live_physics._q_roll_step(q_yx, quarter, 0.0, R)

        top_xy = _q_rotate(q_xy, (0.0, 1.0, 0.0))
        top_yx = _q_rotate(q_yx, (0.0, 1.0, 0.0))
        self.assertAlmostEqual(top_xy[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(top_xy[1], 0.0, delta=1e-6)
        self.assertAlmostEqual(top_xy[2], 0.0, delta=1e-6)
        self.assertAlmostEqual(top_yx[0], 0.0, delta=1e-6)
        self.assertAlmostEqual(top_yx[1], 0.0, delta=1e-6)
        self.assertAlmostEqual(top_yx[2], 1.0, delta=1e-6)

        # Genuine SO(3) orientation difference (not merely q vs -q).
        dot = sum(a * b for a, b in zip(q_xy, q_yx))
        self.assertLess(abs(dot), 0.9)


class BreakReplaySimulationTest(unittest.TestCase):
    def test_auto_break_scatter_and_rerack_on_duration(self):
        sim = Simulation(seed=7, mode='break_replay', replay_duration=3.2,
                         pre_break_delay=0.5, min_roll_time=2.8, settle_speed=0.01)
        snap0 = sim.snapshot()
        self.assertEqual(snap0['mode'], 'break_replay')
        self.assertEqual(snap0['phase'], 'ready')
        self.assertFalse(snap0['paused'])
        self.assertEqual(snap0['racks'], 1)
        self.assertEqual(snap0['break_count'], 0)
        self.assertEqual(len(snap0['balls']), 16)
        json.dumps(snap0, allow_nan=False)

        # Before pre_break_delay, balls stay stationary in fresh rack.
        sim.advance(0.45)
        self.assertEqual(sim.phase, 'ready')
        self.assertEqual(sim.shots, 0)

        # Crossing pre_break_delay fires full-power break shot and scatters the triangle.
        sim.advance(0.60)
        self.assertEqual(sim.phase, 'rolling')
        self.assertEqual(sim.shots, 1)
        self.assertEqual(sim.break_count, 1)
        initial_rack = rack()
        moved_object_balls = sum(
            math.hypot(sim.balls[i].x - initial_rack[i].x, sim.balls[i].y - initial_rack[i].y) > 0.05
            for i in range(1, 16)
        )
        self.assertGreaterEqual(moved_object_balls, 8)

        # Advancing past replay_duration triggers automatic re-rack and schedules next break.
        sim.advance(2.75)
        self.assertEqual(sim.racks, 2)
        self.assertEqual(sim.phase, 'ready')
        self.assertEqual(sim.pocketed, [])
        self.assertEqual(len(sim.snapshot()['balls']), 16)

        # After pre_break_delay again, second break executes automatically.
        sim.advance(0.65)
        self.assertEqual(sim.shots, 2)
        self.assertEqual(sim.break_count, 2)
        self.assertEqual(sim.phase, 'rolling')

    def test_auto_rerack_on_settle_speed_after_min_roll_time(self):
        sim = Simulation(seed=11, mode='break_replay', replay_duration=10.0,
                         pre_break_delay=0.25, min_roll_time=1.0, settle_speed=0.25)
        sim.advance(0.30)
        self.assertEqual(sim.phase, 'rolling')
        # Artificially slow every ball below settle_speed before min_roll_time.
        for ball in sim.balls:
            ball.vx *= 0.01
            ball.vy *= 0.01
        sim.advance(0.50)
        # Elapsed < min_roll_time (0.55 < 1.0), so must NOT rerack yet.
        self.assertEqual(sim.racks, 1)
        self.assertEqual(sim.phase, 'rolling')
        # Crossing min_roll_time while settled triggers early auto-rerack well before replay_duration=10s.
        sim.advance(0.60)
        self.assertEqual(sim.racks, 2)
        self.assertEqual(sim.phase, 'ready')

    def test_trigger_break_paused_and_set_mode(self):
        sim = Simulation(seed=99, mode='break_replay', replay_duration=5.5, pre_break_delay=0.55)
        sim.advance(1.2)
        self.assertEqual(sim.shots, 1)
        self.assertEqual(sim.racks, 1)

        # Pause freezes physics completely.
        sim.paused = True
        frozen_time = sim.time
        frozen_snap = sim.snapshot()
        sim.advance(2.0)
        self.assertEqual(sim.time, frozen_time)
        self.assertEqual(sim.snapshot()['balls'], frozen_snap['balls'])
        self.assertTrue(sim.snapshot()['paused'])

        # trigger_break immediately re-racks and breaks on next unpaused tick.
        sim.paused = False
        sim.trigger_break()
        self.assertEqual(sim.racks, 2)
        self.assertEqual(sim.phase, 'ready')
        self.assertEqual(sim.pocketed, [])
        sim.advance(STEP * 4)
        self.assertEqual(sim.phase, 'rolling')
        self.assertEqual(sim.shots, 2)
        self.assertEqual(sim.break_count, 2)
        cue_speed = math.hypot(sim.balls[0].vx, sim.balls[0].vy)
        self.assertGreaterEqual(cue_speed, 5.4)
        self.assertLessEqual(cue_speed, 6.2)

        # Switching to continuous schedules follow-up shots without auto-rerack.
        sim.set_mode('continuous')
        self.assertEqual(sim.mode, 'continuous')
        racks_before = sim.racks
        sim.advance(sim.shot_interval + 0.5)
        self.assertGreater(sim.shots, 2)
        self.assertEqual(sim.racks, racks_before)

        # Switching back to break_replay resumes auto-reracking.
        sim.set_mode('break_replay')
        self.assertEqual(sim.mode, 'break_replay')
        sim.advance(sim.replay_duration + 0.2)
        self.assertGreater(sim.racks, racks_before)

        with self.assertRaises(ValueError):
            sim.set_mode('invalid_mode')

    def test_multiple_break_replay_cycles_preserve_bounds_and_vary_breaks(self):
        sim = Simulation(seed=123, mode='break_replay', replay_duration=3.5, pre_break_delay=0.4)
        cue_velocities = []
        last_shots = 0
        # Run 4 full consecutive break-replay cycles at 60 Hz steps.
        for _ in range(60 * 16):
            sim.advance(1 / 60)
            if sim.shots > last_shots:
                last_shots = sim.shots
                cue = sim.balls[0]
                cue_velocities.append((round(cue.vx, 4), round(cue.vy, 4)))
            rolling = [ball for ball in sim.balls if ball.rolling]
            for i, ball in enumerate(rolling):
                self.assertLessEqual(abs(ball.x), LENGTH / 2 + .053)
                self.assertLessEqual(abs(ball.y), WIDTH / 2 + .053)
                for other in rolling[:i]:
                    self.assertGreaterEqual(math.hypot(ball.x - other.x, ball.y - other.y), D - 1e-7)
            json.dumps(sim.snapshot(), allow_nan=False)
        self.assertGreaterEqual(sim.racks, 4)
        self.assertGreaterEqual(sim.break_count, 4)
        # Break aim & speed vary across cycles rather than repeating identically.
        self.assertGreater(len(set(cue_velocities)), 2)


class LiveServerControlTest(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(seed=42, mode='break_replay', replay_duration=5.5, pre_break_delay=0.55)
        self.server = LiveServer(('127.0.0.1', 0), self.sim.snapshot(), simulation=self.sim)
        self.host, self.port = self.server.server_address
        self.stop_event = threading.Event()
        self.http_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.clock_thread = threading.Thread(
            target=run_clock, args=(self.server, self.sim, self.stop_event), daemon=True,
        )
        self.http_thread.start()
        self.clock_thread.start()

    def tearDown(self):
        self.stop_event.set()
        self.clock_thread.join(timeout=2)
        self.server.close_streams()
        self.server.shutdown()
        self.http_thread.join(timeout=2)
        self.server.server_close()

    def _request_with_headers(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=3)
        try:
            req_headers = dict(headers or {})
            if body is not None and 'Content-Type' not in req_headers:
                req_headers['Content-Type'] = 'application/json'
            conn.request(method, path, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def _request(self, method, path, body=None, headers=None):
        status, _, raw = self._request_with_headers(method, path, body=body, headers=headers)
        return status, raw

    def _post_control(self, payload):
        raw_body = json.dumps(payload).encode('utf-8')
        status, raw = self._request('POST', '/control', body=raw_body)
        return status, json.loads(raw.decode('utf-8'))

    def test_control_actions_and_state_endpoint(self):
        # GET /state returns strict JSON snapshot with speed and mode.
        status, raw = self._request('GET', '/state')
        self.assertEqual(status, 200)
        state = json.loads(raw.decode('utf-8'))
        self.assertEqual(state['mode'], 'break_replay')
        self.assertEqual(state['speed'], 1.0)

        # pause / resume / toggle_pause
        status, data = self._post_control({'action': 'pause'})
        self.assertEqual(status, 200)
        self.assertTrue(data['ok'])
        self.assertTrue(data['paused'])
        t_paused = data['time']
        time.sleep(0.06)
        _, raw_after = self._request('GET', '/state')
        self.assertEqual(json.loads(raw_after.decode('utf-8'))['time'], t_paused)

        status, data = self._post_control({'action': 'resume'})
        self.assertEqual(status, 200)
        self.assertFalse(data['paused'])

        status, data = self._post_control({'action': 'toggle_pause'})
        self.assertEqual(status, 200)
        self.assertTrue(data['paused'])

        # break_now unpauses, increments racks immediately, and executes fresh break on clock tick.
        racks_before = data['racks']
        status, data = self._post_control({'action': 'break_now'})
        self.assertEqual(status, 200)
        self.assertTrue(data['ok'])
        self.assertFalse(data['paused'])
        self.assertEqual(data['racks'], racks_before + 1)

        def _rolling_after_break():
            _, raw_state = self._request('GET', '/state')
            st = json.loads(raw_state.decode('utf-8'))
            return st if (st['phase'] == 'rolling' and st['break_count'] >= 1) else None

        after_state = _wait_until(_rolling_after_break, timeout=2.0)
        self.assertIsNotNone(after_state, 'clock never advanced break_now into rolling phase')

        # set_mode
        status, data = self._post_control({'action': 'set_mode', 'mode': 'continuous'})
        self.assertEqual(status, 200)
        self.assertEqual(data['mode'], 'continuous')
        status, data = self._post_control({'action': 'set_mode', 'mode': 'break_replay'})
        self.assertEqual(status, 200)
        self.assertEqual(data['mode'], 'break_replay')

        # set_speed
        status, data = self._post_control({'action': 'set_speed', 'speed': 0.5})
        self.assertEqual(status, 200)
        self.assertEqual(data['speed'], 0.5)
        status, data = self._post_control({'action': 'set_speed', 'speed': 2.0})
        self.assertEqual(status, 200)
        self.assertEqual(data['speed'], 2.0)

    def test_control_rejects_malformed_and_invalid_payloads_with_400(self):
        # Malformed JSON
        status, raw = self._request('POST', '/control', body=b'{not-json')
        self.assertEqual(status, 400)
        self.assertFalse(json.loads(raw.decode('utf-8'))['ok'])

        # Non-object JSON
        status, raw = self._request('POST', '/control', body=b'[1,2,3]')
        self.assertEqual(status, 400)
        self.assertFalse(json.loads(raw.decode('utf-8'))['ok'])

        # Invalid action, mode, speed bounds, and bool-as-speed
        bad_payloads = [
            {},
            {'action': 'unknown_cmd'},
            {'action': 'set_mode', 'mode': 'bogus'},
            {'action': 'set_speed', 'speed': 0.1},
            {'action': 'set_speed', 'speed': 5.0},
            {'action': 'set_speed', 'speed': True},
            {'action': 'set_speed', 'speed': 'fast'},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, data = self._post_control(payload)
                self.assertEqual(status, 400)
                self.assertFalse(data['ok'])

        # Server remains healthy and serves the HTML frontend after malformed requests.
        status, headers, raw = self._request_with_headers('GET', '/')
        self.assertEqual(status, 200)
        self.assertTrue((headers.get('Content-Type') or '').lower().startswith('text/html'))
        self.assertGreater(len(raw), 0)

    def test_set_mode_accepts_hyphenated_alias_and_rejects_nonfinite_or_oversized(self):
        # Hyphenated CLI alias 'break-replay' normalizes to 'break_replay'.
        status, data = self._post_control({'action': 'set_mode', 'mode': 'continuous'})
        self.assertEqual(status, 200)
        self.assertEqual(data['mode'], 'continuous')
        status, data = self._post_control({'action': 'set_mode', 'mode': 'break-replay'})
        self.assertEqual(status, 200)
        self.assertEqual(data['mode'], 'break_replay')
        status, data = self._post_control({'action': 'set_mode', 'mode': 'break_replay'})
        self.assertEqual(status, 200)
        self.assertEqual(data['mode'], 'break_replay')

        # Non-standard JSON NaN / Infinity speeds are cleanly rejected with 400.
        for raw_payload in (
            b'{"action":"set_speed","speed":NaN}',
            b'{"action":"set_speed","speed":Infinity}',
            b'{"action":"set_speed","speed":-Infinity}',
        ):
            with self.subTest(raw_payload=raw_payload):
                status, raw = self._request('POST', '/control', body=raw_payload)
                self.assertEqual(status, 400)
                self.assertFalse(json.loads(raw.decode('utf-8'))['ok'])

        # Oversized POST body (> MAX_CONTROL_BODY) is rejected with 400.
        huge = b'{"action":"pause","pad":"' + b'x' * (MAX_CONTROL_BODY + 32) + b'"}'
        status, raw = self._request('POST', '/control', body=huge)
        self.assertEqual(status, 400)
        self.assertFalse(json.loads(raw.decode('utf-8'))['ok'])

    def test_monotonic_seq_across_concurrent_clock_and_control_requests(self):
        # Attach a live SSE /events reader while concurrent control calls race with run_clock.
        sse_conn = http.client.HTTPConnection(self.host, self.port, timeout=3)
        sse_conn.request('GET', '/events')
        sse_resp = sse_conn.getresponse()
        self.assertEqual(sse_resp.status, 200)

        seen_seqs = []
        server_ids = set()
        sse_lock = threading.Lock()
        first_frame_ev = threading.Event()
        target_ready_ev = threading.Event()
        target_seq = [None]
        stop_reader = threading.Event()

        def _maybe_signal_locked():
            goal = target_seq[0]
            # Wait for the latest control seq and at least 3 frames to observe concurrent clock + control ticks.
            if goal is not None and seen_seqs and seen_seqs[-1] >= goal and len(seen_seqs) >= 3:
                target_ready_ev.set()

        def read_sse():
            while not stop_reader.is_set():
                line = sse_resp.fp.readline()
                if not line:
                    break
                if line.startswith(b'data: '):
                    frame = json.loads(line[6:].decode('utf-8'))
                    with sse_lock:
                        seen_seqs.append(frame['seq'])
                        server_ids.add(frame['server_id'])
                        first_frame_ev.set()
                        _maybe_signal_locked()

        reader = threading.Thread(target=read_sse, daemon=True)
        reader.start()
        self.assertTrue(first_frame_ev.wait(timeout=3.0), 'SSE client did not receive initial frame')

        control_seqs = []
        actions = [
            {'action': 'set_speed', 'speed': 1.5},
            {'action': 'break_now'},
            {'action': 'set_mode', 'mode': 'continuous'},
            {'action': 'set_speed', 'speed': 0.5},
            {'action': 'set_mode', 'mode': 'break-replay'},
            {'action': 'break_now'},
            {'action': 'set_speed', 'speed': 2.0},
        ]
        for payload in actions:
            status, data = self._post_control(payload)
            self.assertEqual(status, 200)
            control_seqs.append(data['seq'])

        with sse_lock:
            target_seq[0] = control_seqs[-1]
            _maybe_signal_locked()
        self.assertTrue(target_ready_ev.wait(timeout=3.0), 'SSE client did not catch up to latest control seq')
        stop_reader.set()
        sse_conn.close()
        reader.join(timeout=2)

        # Control responses and SSE frames both have strictly increasing seq and consistent server_id.
        self.assertEqual(control_seqs, sorted(control_seqs))
        self.assertEqual(len(control_seqs), len(set(control_seqs)))
        self.assertGreaterEqual(len(seen_seqs), 3)
        for prev, curr in zip(seen_seqs, seen_seqs[1:]):
            self.assertGreater(curr, prev)
        self.assertEqual(len(server_ids), 1)

    def test_close_streams_latches_and_exits_active_sse_promptly(self):
        # Spin up an isolated server so we can verify latched close_streams() + server_close().
        sim = Simulation(seed=17, mode='break_replay')
        server = LiveServer(('127.0.0.1', 0), sim.snapshot(), simulation=sim)
        host, port = server.server_address
        http_thread = threading.Thread(target=server.serve_forever, daemon=True)
        http_thread.start()

        # Connect an active SSE client and consume the initial snapshot.
        sse_conn = http.client.HTTPConnection(host, port, timeout=3)
        sse_conn.request('GET', '/events')
        sse_resp = sse_conn.getresponse()
        self.assertEqual(sse_resp.status, 200)
        first_line = sse_resp.fp.readline()
        self.assertTrue(first_line.startswith(b'data: '))
        # Consume blank separator line.
        sse_resp.fp.readline()

        # Latch stream shutdown, then race a publish() after close_streams().
        server.close_streams()
        self.assertTrue(server.closed)
        server.publish(sim.snapshot())
        self.assertIsNone(server.next_frame(None))

        # Active SSE client observes clean EOF, and shutdown()/server_close() finish promptly.
        t0 = time.monotonic()
        eof_line = sse_resp.fp.readline()
        self.assertEqual(eof_line, b'')
        sse_conn.close()
        server.shutdown()
        http_thread.join(timeout=2)
        server.server_close()
        elapsed = time.monotonic() - t0
        self.assertFalse(http_thread.is_alive())
        self.assertLess(elapsed, 2.0)


def _write_mock_pt_script(directory, log_path):
    script_path = Path(directory) / 'mock_render_live.py'
    script = f"""#!{sys.executable}
import json
import os
import struct
import sys

REQ_STRUCT = struct.Struct('<IIIQII48f')
RESP_STRUCT = struct.Struct('<IIIIQfff')
REQ_MAGIC = 0x41434751
RESP_MAGIC = 0x41434752
LOG_PATH = {str(log_path)!r}

def log_event(event):
    with open(LOG_PATH, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(event) + '\\n')

def read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b''.join(chunks)

def main():
    if len(sys.argv) != 5 or sys.argv[1] != '--live-pipe':
        sys.stderr.write(f'bad argv: {{sys.argv}}\\n')
        sys.stderr.flush()
        return 2
    width = int(sys.argv[2])
    height = int(sys.argv[3])
    spp = int(sys.argv[4])
    acg_env = {{k: v for k, v in os.environ.items() if k.startswith('ACG_')}}
    log_event({{'type': 'start', 'pid': os.getpid(), 'width': width, 'height': height, 'spp': spp, 'env': acg_env}})

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    pixel_count = width * height
    while True:
        raw = read_exact(stdin, REQ_STRUCT.size)
        if raw is None:
            log_event({{'type': 'eof', 'pid': os.getpid()}})
            return 0
        fields = REQ_STRUCT.unpack(raw)
        magic, frame_id, flags, pose_ts_ns, stage, spp_override = fields[:6]
        balls = list(fields[6:])
        if magic != REQ_MAGIC:
            sys.stderr.write(f'bad magic: 0x{{magic:08x}}\\n')
            sys.stderr.flush()
            return 3
        log_event({{
            'type': 'frame',
            'pid': os.getpid(),
            'magic': magic,
            'frame_id': frame_id,
            'flags': flags,
            'pose_ts_ns': pose_ts_ns,
            'stage': stage,
            'spp_override': spp_override,
            'balls': balls,
        }})
        hdr = RESP_STRUCT.pack(RESP_MAGIC, frame_id, width, height, pose_ts_ns, 12.5, 3.25, 16.0)
        rgb = bytes(((frame_id * 17 + i) & 0xFF) for i in range(pixel_count * 3))
        stdout.write(hdr)
        stdout.write(rgb)
        stdout.flush()
        sys.stderr.write(f'mock_frame={{frame_id}} flags={{flags}}\\n')
        sys.stderr.flush()

if __name__ == '__main__':
    raise SystemExit(main())
"""
    script_path.write_text(script, encoding='utf-8')
    script_path.chmod(0o755)
    return str(script_path)


def _read_trace_events(log_path):
    p = Path(log_path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]


def _assert_valid_encoded_image(test_case, payload, content_type):
    if content_type == 'image/jpeg':
        test_case.assertTrue(payload.startswith(b'\xff\xd8'))
        test_case.assertTrue(payload.endswith(b'\xff\xd9'))
    elif content_type == 'image/bmp':
        test_case.assertTrue(payload.startswith(b'BM'))
        file_size = struct.unpack_from('<I', payload, 2)[0]
        test_case.assertEqual(file_size, len(payload))
    else:
        test_case.fail(f'unexpected image Content-Type: {content_type}')


class PathTraceWireAndEncoderTest(unittest.TestCase):
    def test_wire_contract_sizes_and_presets(self):
        # Binary wire ABI shared with `<pt_bin> --live-pipe`.
        self.assertEqual(PT_REQ_STRUCT.size, 220)
        self.assertEqual(PT_QUATS_STRUCT.size, 256)
        self.assertEqual(PT_RESP_STRUCT.size, 36)
        self.assertEqual(PT_FLAG_HAS_QUATS, 4)
        self.assertEqual(PT_REQ_MAGIC, 0x41434751)
        self.assertEqual(PT_RESP_MAGIC, 0x41434752)

        # Structural invariants for presets and denoise env maps (avoid mirroring tuning literals).
        self.assertEqual(set(PT_PRESETS.keys()), {'fast', 'balanced', 'hq'})
        distinct_configs = set()
        for name, cfg in PT_PRESETS.items():
            with self.subTest(preset=name):
                self.assertIsInstance(cfg['spp'], int)
                self.assertGreaterEqual(cfg['spp'], 1)
                self.assertLessEqual(cfg['spp'], PT_MAX_SPP)
                self.assertIsInstance(cfg['env'], dict)
                self.assertTrue(cfg['env'])
                for k, v in cfg['env'].items():
                    self.assertRegex(k, PT_ENV_KEY_RE)
                    self.assertIsInstance(v, str)
                    self.assertFalse(any(ch in v for ch in ('\x00', '\n', '\r')))
                distinct_configs.add((cfg['spp'], tuple(sorted(cfg['env'].items()))))
        # Presets must actually differ from each other rather than collapsing into duplicates.
        self.assertEqual(len(distinct_configs), len(PT_PRESETS))
        for map_name, env_map in (('PT_COMMON_ENV', PT_COMMON_ENV), ('PT_RAW_MC_ENV', PT_RAW_MC_ENV)):
            for k, v in env_map.items():
                with self.subTest(env_map=map_name, key=k):
                    self.assertRegex(k, PT_ENV_KEY_RE)
                    self.assertIsInstance(v, str)
                    self.assertFalse(any(ch in v for ch in ('\x00', '\n', '\r')))
        self.assertNotEqual(PT_COMMON_ENV['ACG_SVGF'], '0')
        self.assertEqual(PT_RAW_MC_ENV['ACG_SVGF'], '0')

    def test_pack_pt_balls_maps_axes_and_removed_slots(self):
        sim = Simulation(seed=5, mode='break_replay')
        sim.balls[0].x, sim.balls[0].y, sim.balls[0].z = 0.25, -0.15, 0.028575
        sim.balls[5].removed = True
        sim.balls[12].removed = True

        coords = pack_pt_balls(sim.snapshot())
        self.assertEqual(len(coords), 48)
        # Non-removed: (bx, by, bz) -> (bx, bz, by)
        self.assertAlmostEqual(coords[0], 0.25, places=6)
        self.assertAlmostEqual(coords[1], 0.028575, places=6)
        self.assertAlmostEqual(coords[2], -0.15, places=6)
        # Removed balls -> (0.0, -0.35, 0.0)
        for slot in (5, 12):
            self.assertEqual(tuple(coords[slot * 3:(slot + 1) * 3]), PT_REMOVED_BALL_XYZ)

    def test_pack_pt_quats_defaults_normalization_and_nonfinite_fallback(self):
        # Missing quats defaults every slot to identity (1, 0, 0, 0).
        default_q = pack_pt_quats({})
        self.assertEqual(len(default_q), 64)
        for slot in range(16):
            self.assertEqual(default_q[slot * 4:(slot + 1) * 4], [1.0, 0.0, 0.0, 0.0])

        snap = {
            'quats': [
                [0, 3.0, 0.0, 4.0, 0.0],             # unnormalized -> (0.6, 0, 0.8, 0)
                [1, 0.0, 0.0, 0.0, 0.0],             # zero norm -> identity
                [2, 1e-13, 0.0, 0.0, 0.0],           # tiny norm <= 1e-12 -> identity
                [3, float('nan'), 0.0, 0.0, 0.0],    # NaN -> identity
                [4, 1.0, float('inf'), 0.0, 0.0],    # +Inf -> identity
                [5, 0.0, 0.0, float('-inf'), 0.0],   # -Inf -> identity
                [-1, 0.0, 1.0, 0.0, 0.0],            # out-of-range ignored
                [16, 0.0, 1.0, 0.0, 0.0],            # out-of-range ignored
            ],
        }
        packed = pack_pt_quats(snap)
        self.assertEqual(len(packed), 64)
        self.assertAlmostEqual(packed[0], 0.6, places=6)
        self.assertAlmostEqual(packed[1], 0.0, places=6)
        self.assertAlmostEqual(packed[2], 0.8, places=6)
        self.assertAlmostEqual(packed[3], 0.0, places=6)
        for slot in range(1, 16):
            self.assertEqual(packed[slot * 4:(slot + 1) * 4], [1.0, 0.0, 0.0, 0.0])

        # Active rolled ball packs unit quaternion while removed ball falls back to identity.
        sim, ball = solo(0.0, 0.0, 1.0, 0.0)
        sim.advance(0.05)
        packed_sim = pack_pt_quats(sim.snapshot())
        for got, exp in zip(packed_sim[0:4], ball.q):
            self.assertAlmostEqual(got, exp, places=6)
        self.assertEqual(packed_sim[4:8], [1.0, 0.0, 0.0, 0.0])

    def test_bmp_fallback_encoder_padding_and_bgr_pixels(self):
        # 5x3 image: row_bytes = 15, stride = 16 (1 pad byte per row).
        width, height = 5, 3
        rgb = bytearray(width * height * 3)
        # Top-left (x=0, y=0): pure red (255, 0, 0)
        rgb[0:3] = bytes((255, 0, 0))
        # Bottom-right (x=4, y=2): pure blue (0, 0, 255)
        br = ((height - 1) * width + (width - 1)) * 3
        rgb[br:br + 3] = bytes((0, 0, 255))

        bmp = encode_rgb8_bmp(bytes(rgb), width, height)
        self.assertEqual(bmp[:2], b'BM')
        file_size, _, _, offset = struct.unpack_from('<IHHI', bmp, 2)
        bi_size, bi_w, bi_h, planes, bpp, comp, img_size = struct.unpack_from('<IiiHHII', bmp, 14)
        self.assertEqual(offset, 54)
        self.assertEqual(bi_size, 40)
        self.assertEqual((bi_w, bi_h, planes, bpp, comp), (5, 3, 1, 24, 0))
        self.assertEqual(img_size, 16 * 3)
        self.assertEqual(file_size, 54 + 16 * 3)
        self.assertEqual(len(bmp), file_size)
        # Bottom-up BMP: first stored row is y=2, pixel x=4 is BGR=(255, 0, 0) for pure blue.
        self.assertEqual(bmp[54 + 4 * 3:54 + 4 * 3 + 3], b'\xff\x00\x00')
        self.assertEqual(bmp[54 + 15], 0)  # row padding byte
        # Last stored row is y=0, pixel x=0 is BGR=(0, 0, 255) for pure red.
        top_row = 54 + 2 * 16
        self.assertEqual(bmp[top_row:top_row + 3], b'\x00\x00\xff')
        self.assertEqual(bmp[top_row + 15], 0)


class PathTraceLiveServerTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmpdir.name) / 'pt_trace.jsonl'
        self.mock_bin = _write_mock_pt_script(self.tmpdir.name, self.log_path)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _start_server(self, pt_bin, with_clock=False, width=16, height=12, spp=2):
        sim = Simulation(seed=42, mode='break_replay', replay_duration=5.5, pre_break_delay=0.55)
        server = LiveServer(
            ('127.0.0.1', 0),
            sim.snapshot(),
            simulation=sim,
            pt_bin=pt_bin,
            pt_width=width,
            pt_height=height,
            pt_spp=spp,
        )
        host, port = server.server_address
        stop_event = threading.Event()
        http_thread = threading.Thread(target=server.serve_forever, daemon=True)
        http_thread.start()
        clock_thread = None
        if with_clock:
            clock_thread = threading.Thread(
                target=run_clock, args=(server, sim, stop_event), daemon=True,
            )
            clock_thread.start()

        def cleanup():
            stop_event.set()
            if clock_thread is not None:
                clock_thread.join(timeout=2)
            server.close_streams()
            server.shutdown()
            http_thread.join(timeout=2)
            server.server_close()

        self.addCleanup(cleanup)
        return sim, server, host, port

    def _request(self, host, port, method, path, body=None):
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            headers = {'Content-Type': 'application/json'} if body is not None else {}
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()

    def _post_control(self, host, port, payload):
        status, _, raw = self._request(host, port, 'POST', '/control', json.dumps(payload).encode('utf-8'))
        return status, json.loads(raw.decode('utf-8'))

    def test_pt_unavailable_stats_and_503_responses(self):
        _, _, host, port = self._start_server(pt_bin=None)
        status, _, raw = self._request(host, port, 'GET', '/pt/stats')
        self.assertEqual(status, 200)
        stats = json.loads(raw.decode('utf-8'))
        self.assertFalse(stats['available'])
        self.assertFalse(stats['active'])
        self.assertEqual(stats['frames_rendered'], 0)
        for key in (
            'fps', 'render_ms', 'svgf_ms', 'cpp_total_ms', 'encode_ms',
            'pose_to_display_ms', 'p50_e2e_ms', 'p95_e2e_ms',
            'frames_rendered', 'active', 'available', 'preset', 'width', 'height',
        ):
            self.assertIn(key, stats)

        for ep in ('/pt/frame', '/pt/stream'):
            st, _, body = self._request(host, port, 'GET', ep)
            self.assertEqual(st, 503)
            self.assertFalse(json.loads(body.decode('utf-8'))['ok'])

        st, data = self._post_control(host, port, {'action': 'set_renderer', 'renderer': 'pathtrace'})
        self.assertEqual(st, 503)
        self.assertFalse(data['ok'])

        st, data = self._post_control(host, port, {'action': 'set_pt_preset', 'preset': 'bogus'})
        self.assertEqual(st, 400)
        self.assertFalse(data['ok'])

    def test_pt_frame_lazy_start_rerack_reset_history_and_removed_ball(self):
        sim, server, host, port = self._start_server(pt_bin=self.mock_bin, width=16, height=12, spp=2)

        # Lazy start: before any frame/stream request, subprocess is not spawned.
        status, _, raw = self._request(host, port, 'GET', '/pt/stats')
        self.assertEqual(status, 200)
        stats0 = json.loads(raw.decode('utf-8'))
        self.assertTrue(stats0['available'])
        self.assertFalse(stats0['active'])
        self.assertEqual(_read_trace_events(self.log_path), [])

        # Set deterministic ball positions including a removed ball.
        with server.sim_lock:
            sim.balls[0].x, sim.balls[0].y, sim.balls[0].z = 0.31, -0.22, 0.028575
            sim.balls[5].removed = True

        # Frame 1: first frame must set reset_history (bit 0) and has_3d_xyz (bit 1) -> flags == 3.
        st1, hdr1, img1 = self._request(host, port, 'GET', '/pt/frame')
        self.assertEqual(st1, 200)
        _assert_valid_encoded_image(self, img1, hdr1.get('Content-Type'))

        # Frame 2 (same rack): reset_history cleared -> flags == 2.
        st2, hdr2, img2 = self._request(host, port, 'GET', '/pt/frame')
        self.assertEqual(st2, 200)
        _assert_valid_encoded_image(self, img2, hdr2.get('Content-Type'))

        # Re-rack via break_now -> Frame 3 must set reset_history again -> flags == 3.
        st_brk, brk_data = self._post_control(host, port, {'action': 'break_now'})
        self.assertEqual(st_brk, 200)
        self.assertEqual(brk_data['racks'], 2)

        st3, hdr3, img3 = self._request(host, port, 'GET', '/pt/frame')
        self.assertEqual(st3, 200)
        _assert_valid_encoded_image(self, img3, hdr3.get('Content-Type'))

        events = _read_trace_events(self.log_path)
        starts = [e for e in events if e['type'] == 'start']
        frames = [e for e in events if e['type'] == 'frame']
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]['width'], 16)
        self.assertEqual(starts[0]['height'], 12)
        self.assertEqual(starts[0]['spp'], 2)
        for k, v in PT_COMMON_ENV.items():
            self.assertEqual(starts[0]['env'].get(k), v)
        for k, v in PT_PRESETS['balanced']['env'].items():
            self.assertEqual(starts[0]['env'].get(k), v)

        self.assertEqual(len(frames), 3)
        self.assertEqual([f['frame_id'] for f in frames], [1, 2, 3])
        self.assertEqual(frames[0]['flags'], PT_FLAG_RESET_HISTORY | PT_FLAG_HAS_3D_XYZ)
        self.assertEqual(frames[1]['flags'], PT_FLAG_HAS_3D_XYZ)
        self.assertEqual(frames[2]['flags'], PT_FLAG_RESET_HISTORY | PT_FLAG_HAS_3D_XYZ)
        self.assertEqual(frames[0]['stage'], 2)
        self.assertEqual(frames[0]['spp_override'], 2)
        self.assertGreater(frames[0]['pose_ts_ns'], 0)

        # Verify (bx, by, bz) -> (bx, bz, by) and removed ball (0, -0.35, 0) on wire.
        f0_balls = frames[0]['balls']
        self.assertAlmostEqual(f0_balls[0], 0.31, places=5)
        self.assertAlmostEqual(f0_balls[1], 0.028575, places=5)
        self.assertAlmostEqual(f0_balls[2], -0.22, places=5)
        self.assertAlmostEqual(f0_balls[5 * 3], 0.0, places=5)
        self.assertAlmostEqual(f0_balls[5 * 3 + 1], -0.35, places=5)
        self.assertAlmostEqual(f0_balls[5 * 3 + 2], 0.0, places=5)

        # Verify rolling telemetry in /pt/stats.
        st_s, _, raw_s = self._request(host, port, 'GET', '/pt/stats')
        self.assertEqual(st_s, 200)
        stats = json.loads(raw_s.decode('utf-8'))
        self.assertTrue(stats['available'])
        self.assertTrue(stats['active'])
        self.assertEqual(stats['frames_rendered'], 3)
        self.assertEqual(stats['preset'], 'balanced')
        self.assertEqual(stats['width'], 16)
        self.assertEqual(stats['height'], 12)
        self.assertAlmostEqual(stats['render_ms'], 12.5, places=2)
        self.assertAlmostEqual(stats['svgf_ms'], 3.25, places=2)
        self.assertAlmostEqual(stats['cpp_total_ms'], 16.0, places=2)
        self.assertGreaterEqual(stats['encode_ms'], 0.0)
        self.assertGreaterEqual(stats['pose_to_display_ms'], 0.0)
        self.assertGreaterEqual(stats['p95_e2e_ms'], stats['p50_e2e_ms'])

    def test_pt_preset_switch_restarts_worker_with_new_env_and_reset_history(self):
        _, _, host, port = self._start_server(pt_bin=self.mock_bin, width=16, height=12, spp=2)

        # Initial balanced frame, then switch fast -> hq -> fast to verify clean restarts and env reset.
        sequence = ['balanced', 'fast', 'hq', 'fast']
        st, _, _ = self._request(host, port, 'GET', '/pt/frame')
        self.assertEqual(st, 200)

        for preset_name in sequence[1:]:
            st, res = self._post_control(host, port, {'action': 'set_pt_preset', 'preset': preset_name})
            self.assertEqual(st, 200)
            self.assertTrue(res['ok'])
            self.assertEqual(res['preset'], preset_name)
            st, _, _ = self._request(host, port, 'GET', '/pt/frame')
            self.assertEqual(st, 200)

        events = _read_trace_events(self.log_path)
        starts = [e for e in events if e['type'] == 'start']
        eofs = [e for e in events if e['type'] == 'eof']
        frames = [e for e in events if e['type'] == 'frame']

        self.assertEqual(len(starts), len(sequence))
        # Every prior worker process exited cleanly via stdin EOF and was reaped.
        for prev_start in starts[:-1]:
            _assert_child_reaped(self, prev_start['pid'])
        self.assertEqual(len(eofs), len(sequence) - 1)

        all_preset_keys = set().union(*(cfg['env'].keys() for cfg in PT_PRESETS.values()))
        for start_ev, preset_name in zip(starts, sequence):
            preset_cfg = PT_PRESETS[preset_name]
            self.assertEqual(start_ev['spp'], preset_cfg['spp'])
            # Target preset overrides and baseline common keys must be applied.
            for k, v in preset_cfg['env'].items():
                self.assertEqual(start_ev['env'].get(k), v)
            for k, v in PT_COMMON_ENV.items():
                if k not in preset_cfg['env']:
                    self.assertEqual(start_ev['env'].get(k), v)
            # Keys exclusive to other presets must not leak across restarts (e.g. hq -> fast).
            for k in all_preset_keys - set(preset_cfg['env']) - set(PT_COMMON_ENV):
                self.assertNotIn(k, start_ev['env'])

        # Every frame immediately after preset switch has reset_history set and carries preset spp.
        expected_flags = PT_FLAG_RESET_HISTORY | PT_FLAG_HAS_3D_XYZ
        self.assertEqual([f['flags'] for f in frames], [expected_flags] * len(sequence))
        self.assertEqual([f['spp_override'] for f in frames], [PT_PRESETS[p]['spp'] for p in sequence])

    def test_pt_stream_multipart_frames_and_clean_disconnect_shutdown(self):
        _, server, host, port = self._start_server(pt_bin=self.mock_bin, width=16, height=12, spp=2)

        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request('GET', '/pt/stream')
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader('Content-Type'), 'multipart/x-mixed-replace; boundary=acgframe')

        parsed_frames = []
        for _ in range(3):
            boundary_line = resp.fp.readline()
            while boundary_line == b'\r\n':
                boundary_line = resp.fp.readline()
            self.assertEqual(boundary_line, b'--acgframe\r\n')
            part_headers = {}
            while True:
                hline = resp.fp.readline()
                if hline in (b'\r\n', b''):
                    break
                k, _, v = hline.decode('ascii').partition(':')
                part_headers[k.strip().lower()] = v.strip()
            length = int(part_headers['content-length'])
            body = resp.fp.read(length)
            self.assertEqual(len(body), length)
            _assert_valid_encoded_image(self, body, part_headers['content-type'])
            parsed_frames.append(body)

        self.assertEqual(len(parsed_frames), 3)
        resp.close()
        conn.close()

        # Wait for server handler to release the disconnected stream client.
        self.assertTrue(_wait_until(lambda: server.pt_stats()['stream_clients'] == 0, timeout=2.0))

        # next_stream_part returns None only after pump exits and encode drains; verify quiescence after EOF.
        _drain_stream_until_eof(server.pt_worker, start_seq=-1)
        rendered_after_stop = server.pt_stats()['frames_rendered']
        quiesce_window = 0.1
        time.sleep(quiesce_window)
        self.assertEqual(server.pt_stats()['frames_rendered'], rendered_after_stop)

        # Closing server streams cleanly sends EOF to worker subprocess.
        server.close_streams()
        events = _read_trace_events(self.log_path)
        starts = [e for e in events if e['type'] == 'start']
        eofs = [e for e in events if e['type'] == 'eof']
        self.assertEqual(len(starts), len(eofs))

    def test_paused_clock_does_not_spam_sse_and_wakes_promptly_on_resume(self):
        _, server, host, port = self._start_server(pt_bin=None, with_clock=True)

        st, pause_data = self._post_control(host, port, {'action': 'pause'})
        self.assertEqual(st, 200)
        self.assertTrue(pause_data['paused'])
        seq_after_pause = pause_data['seq']

        # Across >2x PAUSE_POLL_INTERVAL, run_clock must NOT publish any SSE tick.
        pause_observe_s = 2.5 * PAUSE_POLL_INTERVAL
        time.sleep(pause_observe_s)
        self.assertEqual(server.current_state()['seq'], seq_after_pause)

        # Resuming wakes run_clock promptly (well within timeout) and resumes publishing.
        st, resume_data = self._post_control(host, port, {'action': 'resume'})
        self.assertEqual(st, 200)
        self.assertFalse(resume_data['paused'])
        seq_on_resume = resume_data['seq']

        self.assertTrue(
            _wait_until(
                lambda: server.current_state()['seq'] > seq_on_resume,
                timeout=max(0.5, 5 * PAUSE_POLL_INTERVAL),
                interval=0.005,
            ),
            'run_clock did not resume publishing after unpause',
        )

    def test_pt_worker_env_scrub_relative_path_and_bounds(self):
        # 1. Explicit relative path resolves to an absolute executable path.
        old_cwd = os.getcwd()
        try:
            os.chdir(self.tmpdir.name)
            rel = './' + os.path.basename(self.mock_bin)
            resolved = live_server.discover_pt_bin(rel)
            self.assertIsNotNone(resolved)
            self.assertTrue(os.path.isabs(resolved))
            self.assertEqual(os.path.realpath(resolved), os.path.realpath(self.mock_bin))
        finally:
            os.chdir(old_cwd)

        # 2. Constructor enforces renderer protocol dimension and SPP bounds.
        sim = Simulation(seed=42)
        with self.assertRaises(ValueError):
            live_server.PathTraceWorker(lambda: (sim.snapshot(), time.monotonic_ns()),
                                        pt_bin=None, width=8193, height=64, spp=2)
        with self.assertRaises(ValueError):
            live_server.PathTraceWorker(lambda: (sim.snapshot(), time.monotonic_ns()),
                                        pt_bin=None, width=64, height=64, spp=257)

        # 3. Ambient ACG_* shell variables must be scrubbed before launching the worker subprocess.
        with mock.patch.dict(os.environ, {'ACG_BVH_SAH': '1', 'ACG_CAMERA_VIEW': '2'}):
            worker = live_server.PathTraceWorker(
                lambda: (sim.snapshot(), time.monotonic_ns()),
                pt_bin=self.mock_bin,
                width=16,
                height=12,
                spp=2,
            )
            try:
                frame_bytes, ctype, err = worker.render_frame()
                self.assertIsNone(err)
                _assert_valid_encoded_image(self, frame_bytes, ctype)
            finally:
                worker.close()

        starts = [e for e in _read_trace_events(self.log_path) if e['type'] == 'start']
        self.assertEqual(len(starts), 1)
        child_env = starts[0]['env']
        self.assertNotIn('ACG_BVH_SAH', child_env)
        self.assertNotIn('ACG_CAMERA_VIEW', child_env)
        self.assertEqual(child_env['ACG_BVH'], 'scan')
        self.assertEqual(child_env['ACG_SVGF'], PT_COMMON_ENV['ACG_SVGF'])

    def test_pt_close_unblocks_stalled_single_frame_request(self):
        ready_marker = Path(self.tmpdir.name) / 'stall_ready.flag'
        stall_script = Path(self.tmpdir.name) / 'stall_pt.py'
        stall_script.write_text(
            f'#!{sys.executable}\n'
            'import pathlib, sys, time\n'
            'data = sys.stdin.buffer.read(220)\n'
            'if len(data) == 220:\n'
            f'    pathlib.Path({str(ready_marker)!r}).write_text("ready", encoding="utf-8")\n'
            'time.sleep(30)\n',
            encoding='utf-8',
        )
        stall_script.chmod(0o755)
        sim = Simulation(seed=42)
        worker = live_server.PathTraceWorker(
            lambda: (sim.snapshot(), time.monotonic_ns()),
            pt_bin=str(stall_script),
            width=16,
            height=12,
            spp=2,
        )
        result = {}

        def _req():
            result['res'] = worker.render_frame()

        t = threading.Thread(target=_req, daemon=True)
        t.start()
        # Wait deterministically until the stalled worker actually received the 220 B request.
        self.assertTrue(
            _wait_until(ready_marker.exists, timeout=3.0),
            'stalled worker never entered blocking read',
        )
        t0 = time.monotonic()
        worker.close()
        close_s = time.monotonic() - t0
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertLess(close_s, 3.5)
        self.assertIsNone(result['res'][0])

    def test_pt_encoder_error_and_closed_renderer_return_503(self):
        _, server, host, port = self._start_server(pt_bin=self.mock_bin, width=16, height=12, spp=2)
        with mock.patch.object(live_server, 'encode_rgb8', side_effect=RuntimeError('jpeg boom')):
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request('GET', '/pt/frame')
            resp = conn.getresponse()
            body = json.loads(resp.read().decode('utf-8'))
            conn.close()
            self.assertEqual(resp.status, 503)
            self.assertIn('encode failed: jpeg boom', body['error'])
            self.assertIn('encode failed: jpeg boom', server.pt_stats()['last_error'])

        # After closing worker, set_renderer='pathtrace' must fail cleanly with 503.
        server.pt_worker.close()
        st, body = self._post_control(host, port, {'action': 'set_renderer', 'renderer': 'pathtrace'})
        self.assertEqual(st, 503)
        self.assertFalse(body['ok'])

    def test_ball_scale_150_simulation_and_geometry(self):
        g = live_physics.geometry(ball_scale=1.5)
        self.assertAlmostEqual(g['radius'], live_physics.R * 1.5, places=9)
        self.assertEqual(g['ball_scale'], 1.5)
        self.assertFalse(g['pockets_enabled'])

        # Canonical 1.0x must stay bit-exact with default Simulation().
        s_def = live_physics.Simulation(seed=42, mode='break_replay')
        s_one = live_physics.Simulation(seed=42, mode='break_replay', ball_scale=1.0)
        s_def.advance(1.5)
        s_one.advance(1.5)
        self.assertEqual(s_def.snapshot()['balls'], s_one.snapshot()['balls'])

        # 1.5x scaled balls (Haifeng LHF scene) must break cleanly with zero NaNs,
        # zero pocket-radius glitches, and zero rail/ball penetration.
        sim = live_physics.Simulation(seed=42, mode='break_replay', ball_scale=1.5)
        sim.advance(3.5)
        snap = sim.snapshot()
        self.assertEqual(len(snap['balls']), 16)
        self.assertEqual(snap['pocketed'], [])
        self.assertGreaterEqual(snap['shots'], 1)
        r = live_physics.R * 1.5
        xmax = live_physics.LENGTH / 2.0 - r + 1e-5
        ymax = live_physics.WIDTH / 2.0 - r + 1e-5
        for idx, x, y, z, vx, vy in snap['balls']:
            self.assertTrue(all(math.isfinite(v) for v in (x, y, z, vx, vy)), f'ball {idx} non-finite')
            self.assertAlmostEqual(z, r, places=7)
            self.assertLessEqual(abs(x), xmax)
            self.assertLessEqual(abs(y), ymax)
        for i in range(len(snap['balls'])):
            for j in range(i + 1, len(snap['balls'])):
                dx = snap['balls'][i][1] - snap['balls'][j][1]
                dy = snap['balls'][i][2] - snap['balls'][j][2]
                self.assertGreaterEqual(math.hypot(dx, dy), 2.0 * r - 1e-4)

    def test_pt_denoise_bvh_env_validation_and_strict_engine(self):
        # Validate --pt-env whitelist parsing (including trailing newline & compile-time macro rejection).
        parsed = live_server.parse_pt_env_overrides(['ACG_RT_AMORTIZE=0', 'ACG_SVGF_LEVELS=1'])
        self.assertEqual(parsed, {'ACG_RT_AMORTIZE': '0', 'ACG_SVGF_LEVELS': '1'})
        for bad in (
            ['FOO=1'],
            ['ACG_lower=1'],
            ['ACG_BVH\n=scan'],
            ['ACG_SCENE_LHF=1'],
            ['ACG_SVGF=0'],
            ['NO_EQUALS'],
            ['ACG_OK=line1\nline2'],
        ):
            with self.assertRaises(ValueError):
                live_server.parse_pt_env_overrides(bad)

        # Explicit table_mode validation.
        with self.assertRaises(ValueError):
            live_physics.Simulation(ball_scale=1.5, table_mode='pocketed')
        self.assertEqual(live_physics.geometry(ball_scale=1.5, table_mode='box')['table_mode'], 'box')

        # Strict --engine pt must fail fast if PT binary is unavailable (no silent WebGL fallback).
        sim = live_physics.Simulation(seed=42, mode='break_replay')
        with self.assertRaises(RuntimeError):
            live_server.LiveServer(('127.0.0.1', 0), sim.snapshot(), simulation=sim, pt_bin=None, engine='pt')

        # Inspect worker env under denoise=True vs False, bvh=sah vs scan, and --pt-env overrides.
        probe_trace = Path(self.tmpdir.name) / 'env_probe_trace.jsonl'
        env_probe_bin = Path(self.tmpdir.name) / 'env_probe_pt.py'
        env_probe_bin.write_text(f"""#!{sys.executable}
import json, os, struct, sys
if len(sys.argv) == 2 and sys.argv[1] == '--print-build-info':
    print(json.dumps({{"backend": "cpu", "openmp": True, "cuda_arch": "cpu", "cuda_min_blocks": 0, "git_sha": "abc1234", "git_dirty": False, "scene": "lhf", "table_mode": "box", "ball_scale": 1.5, "glass_slots": [1, 6, 9, 14]}}))
    sys.exit(0)
REQ = struct.Struct('<IIIQII48f')
RESP = struct.Struct('<IIIIQfff')
TRACE = {str(probe_trace)!r}
def log(ev):
    with open(TRACE, 'a', encoding='utf-8') as f:
        f.write(json.dumps(ev) + '\\n')
w, h = int(sys.argv[2]), int(sys.argv[3])
log({{'type': 'start', 'pid': os.getpid(), 'env': {{k: v for k, v in os.environ.items() if k.startswith('ACG_')}}}})
while True:
    raw = sys.stdin.buffer.read(REQ.size)
    if len(raw) < REQ.size:
        log({{'type': 'eof', 'pid': os.getpid()}})
        break
    magic, fid, flags, ts, stage, spp, *coords = REQ.unpack(raw)
    svgf_ms = 0.0 if os.environ.get('ACG_SVGF') == '0' else 1.5
    sys.stdout.buffer.write(RESP.pack(0x41434752, fid, w, h, ts, 4.0, svgf_ms, 4.0 + svgf_ms))
    sys.stdout.buffer.write(bytes([64, 160, 96]) * (w * h))
    sys.stdout.buffer.flush()
""", encoding='utf-8')
        os.chmod(env_probe_bin, 0o755)

        sim2 = live_physics.Simulation(seed=42, mode='break_replay', ball_scale=1.5, table_mode='box')
        server = live_server.LiveServer(
            ('127.0.0.1', 0), sim2.snapshot(), simulation=sim2,
            pt_bin=str(env_probe_bin), pt_width=16, pt_height=12, pt_spp=2,
            pt_bvh='sah', pt_denoise=True, pt_env=['ACG_RT_AMORTIZE=0'], engine='pt',
        )
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        host, port = server.server_address
        try:
            st = server.pt_stats()
            self.assertEqual(st['avg_frame_kb'], 0.0)
            self.assertEqual(st['default_engine'], 'pathtrace')
            self.assertTrue(st['strict_pt'])
            self.assertEqual(st['backend'], 'cpu')
            self.assertEqual(st['git_sha'], 'abc1234')
            self.assertEqual(st['scene'], 'lhf')
            self.assertEqual(st['table_mode'], 'box')
            self.assertEqual(st['ball_scale'], 1.5)
            self.assertEqual(st['glass_slots'], [1, 6, 9, 14])
            self.assertEqual(st['bvh'], 'sah')
            self.assertTrue(st['denoise'])
            self.assertEqual(st['pt_env'], {'ACG_RT_AMORTIZE': '0'})

            # Strict --engine pt rejects switching to webgl raster preview with 403.
            code_forbid, body_forbid = self._post_control(host, port, {'action': 'set_renderer', 'renderer': 'webgl'})
            self.assertEqual(code_forbid, 403)
            self.assertFalse(body_forbid['ok'])

            # Render one denoised frame and check env.
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request('GET', '/pt/frame')
            resp = conn.getresponse()
            _assert_valid_encoded_image(self, resp.read(), resp.getheader('Content-Type'))
            self.assertEqual(resp.status, 200)
            starts_on = [e for e in _read_trace_events(probe_trace) if e['type'] == 'start']
            self.assertEqual(len(starts_on), 1)
            env_on = starts_on[0]['env']
            self.assertEqual(env_on['ACG_SVGF'], PT_COMMON_ENV['ACG_SVGF'])
            self.assertEqual(env_on['ACG_BVH'], 'auto')
            self.assertEqual(env_on['ACG_BVH_SAH'], '1')
            self.assertEqual(env_on['ACG_RT_AMORTIZE'], '0')
            st_on = server.pt_stats()
            self.assertTrue(st_on['active'])
            self.assertGreater(st_on['render_fps'], 0.0)
            self.assertIn('delivered_fps', st_on)
            self.assertGreater(st_on['avg_frame_kb'], 0.0)
            self.assertIn(st_on['encoding'], ('jpeg', 'bmp'))

            # Invalid non-bool set_pt_denoise must return 400.
            code, err = self._post_control(host, port, {'action': 'set_pt_denoise', 'denoise': 'off'})
            self.assertEqual(code, 400)
            self.assertFalse(err['ok'])

            # Repeated set_pt_denoise toggles across live worker launches must stop & reap every prior process
            # (active drops to False immediately because worker launch is lazy until the next frame request).
            for want in (False, True, False, True):
                c_step, b_step = self._post_control(host, port, {'action': 'set_pt_denoise', 'denoise': want})
                self.assertEqual(c_step, 200)
                self.assertEqual(b_step['denoise'], want)
                self.assertFalse(b_step['pt']['active'])
                conn.request('GET', '/pt/frame')
                step_resp = conn.getresponse()
                _assert_valid_encoded_image(self, step_resp.read(), step_resp.getheader('Content-Type'))
                self.assertEqual(step_resp.status, 200)
                self.assertTrue(server.pt_stats()['active'])

            # Rapid consecutive toggles without intervening frames must remain clean and idempotent.
            for step in range(12):
                want = (step % 2 == 1)
                c_step, b_step = self._post_control(host, port, {'action': 'set_pt_denoise', 'denoise': want})
                self.assertEqual(c_step, 200)
                self.assertEqual(b_step['denoise'], want)
                self.assertFalse(b_step['pt']['active'])

            # Toggle live to raw un-denoised MC (denoise=False) and verify raw MC env + zero SVGF time.
            code, body = self._post_control(host, port, {'action': 'set_pt_denoise', 'denoise': False})
            self.assertEqual(code, 200)
            self.assertTrue(body['ok'])
            self.assertFalse(body['denoise'])
            self.assertFalse(body['pt']['denoise'])
            self.assertFalse(body['pt']['active'])
            self.assertEqual(body['pt']['avg_frame_kb'], 0.0)
            conn.request('GET', '/pt/frame')
            resp2 = conn.getresponse()
            _assert_valid_encoded_image(self, resp2.read(), resp2.getheader('Content-Type'))
            self.assertEqual(resp2.status, 200)
            events_so_far = _read_trace_events(probe_trace)
            starts_all = [e for e in events_so_far if e['type'] == 'start']
            self.assertEqual(len(starts_all), 6)
            for prev_ev in starts_all[:-1]:
                _assert_child_reaped(self, prev_ev['pid'])
            eofs_before_close = [e for e in _read_trace_events(probe_trace) if e['type'] == 'eof']
            self.assertEqual(len(eofs_before_close), 5)
            env_off = starts_all[-1]['env']
            self.assertEqual(env_off['ACG_SVGF'], PT_RAW_MC_ENV['ACG_SVGF'])
            self.assertEqual(env_off['ACG_RT_ADAPTIVE'], PT_RAW_MC_ENV['ACG_RT_ADAPTIVE'])
            self.assertEqual(env_off['ACG_BVH'], 'auto')
            self.assertEqual(env_off['ACG_BVH_SAH'], '1')
            self.assertEqual(server.pt_stats()['svgf_ms'], 0.0)
            conn.close()
        finally:
            server.close_streams()
            server.shutdown()
            server.server_close()
            t.join(timeout=2)

        final_events = _read_trace_events(probe_trace)
        self.assertEqual(
            len([e for e in final_events if e['type'] == 'start']),
            len([e for e in final_events if e['type'] == 'eof']),
        )

    def test_stream_delivery_dedup_reflected_in_delivered_fps(self):
        # Verify duplicate and out-of-order seq deliveries are deduplicated via public delivered_fps
        # using injected timestamps (no process-wide time.monotonic monkeypatching).
        hold_bin = Path(self.tmpdir.name) / 'hold_pt.py'
        hold_bin.write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            "sys.stdin.buffer.read()\n",
            encoding='utf-8',
        )
        os.chmod(hold_bin, 0o755)
        sim = Simulation(seed=42)

        def _make_worker():
            return live_server.PathTraceWorker(
                lambda: (sim.snapshot(), time.monotonic_ns()),
                pt_bin=str(hold_bin),
                width=16,
                height=12,
                spp=1,
                preset='fast',
            )

        clean_worker = _make_worker()
        dup_worker = _make_worker()
        try:
            self.assertTrue(clean_worker.acquire_stream())
            self.assertTrue(dup_worker.acquire_stream())

            # Baseline unique deliveries: seq 1 at t=100.0, seq 2 at t=101.0 -> 1.0 FPS.
            clean_worker.record_stream_delivery(seq=1, now=100.0)
            clean_worker.record_stream_delivery(seq=2, now=101.0)
            expected_fps_2 = clean_worker.stats()['delivered_fps']
            self.assertAlmostEqual(expected_fps_2, 1.0, places=2)

            # Same unique deliveries interspersed with duplicates must yield identical delivered_fps.
            dup_worker.record_stream_delivery(seq=1, now=100.0)
            for step in range(1, 5):
                dup_worker.record_stream_delivery(seq=1, now=100.0 + step * 0.2)
            dup_worker.record_stream_delivery(seq=2, now=101.0)
            self.assertEqual(dup_worker.stats()['delivered_fps'], expected_fps_2)

            # Advance to seq 3, then send an out-of-order older seq; delivered_fps must match clean sequence.
            clean_worker.record_stream_delivery(seq=3, now=101.5)
            dup_worker.record_stream_delivery(seq=3, now=101.5)
            expected_fps_3 = clean_worker.stats()['delivered_fps']
            dup_worker.record_stream_delivery(seq=2, now=101.6)
            self.assertEqual(dup_worker.stats()['delivered_fps'], expected_fps_3)

            clean_worker.release_stream()
            dup_worker.release_stream()
        finally:
            clean_worker.close()
            dup_worker.close()

    def test_real_live_pipe_binary_if_configured(self):
        real_bin = os.environ.get('ACG_LIVE_PT_BIN')
        if not real_bin or not os.path.isfile(real_bin):
            self.skipTest('ACG_LIVE_PT_BIN not set')
        info = live_server.probe_pt_build_info(real_bin)
        self.assertIn(info.get('backend'), ('cpu', 'cuda'))
        self.assertIn(info.get('scene'), ('canonical', 'lhf'))
        self.assertGreater(info.get('ball_radius_m', 0.0), 0.02)

        _, server, host, port = self._start_server(pt_bin=real_bin, width=64, height=36, spp=1)
        conn = http.client.HTTPConnection(host, port, timeout=15)
        conn.request('GET', '/pt/frame')
        resp = conn.getresponse()
        body = resp.read()
        self.assertEqual(resp.status, 200)
        _assert_valid_encoded_image(self, body, resp.getheader('Content-Type'))
        st = server.pt_stats()
        self.assertEqual(st['frames_rendered'], 1)
        self.assertGreater(st['cpp_total_ms'], 0.0)
        self.assertGreater(st['render_fps'], 0.0)
        self.assertTrue(st['denoise'])

        # Live toggle to raw un-denoised Monte Carlo and back to Wave-10 SVGF on the real binary.
        code, res = self._post_control(host, port, {'action': 'set_pt_denoise', 'denoise': False})
        self.assertEqual(code, 200)
        self.assertFalse(res['denoise'])
        conn.request('GET', '/pt/frame')
        resp_raw = conn.getresponse()
        body_raw = resp_raw.read()
        self.assertEqual(resp_raw.status, 200)
        _assert_valid_encoded_image(self, body_raw, resp_raw.getheader('Content-Type'))
        self.assertEqual(server.pt_stats()['svgf_ms'], 0.0)

        code2, res2 = self._post_control(host, port, {'action': 'set_pt_denoise', 'denoise': True})
        self.assertEqual(code2, 200)
        self.assertTrue(res2['denoise'])
        conn.close()

    def test_pipeline_generation_cutover_and_reconnect_freshness(self):
        sim = Simulation(seed=7)
        worker = live_server.PathTraceWorker(
            lambda: (sim.snapshot(), time.monotonic_ns()),
            pt_bin=str(self.mock_bin),
            width=32,
            height=18,
            spp=1,
            preset='fast',
        )
        try:
            self.assertTrue(worker.acquire_stream())
            first = worker.next_stream_part(-1)
            self.assertIsNotNone(first)
            seq1, part1 = first
            self.assertIn(b'Content-Length:', part1)

            # Cutover generation via set_denoise: stale pre-cutover frames must not leak.
            worker.set_denoise(False)
            after_cut = worker.next_stream_part(seq1)
            self.assertIsNotNone(after_cut)
            seq2, _ = after_cut
            self.assertGreater(seq2, seq1)
            self.assertFalse(worker.stats()['denoise'])

            # Release all clients, observe clean teardown via public stream EOF, then reconnect.
            worker.release_stream()
            last_seq = _drain_stream_until_eof(worker, start_seq=seq2)
            self.assertTrue(worker.acquire_stream())
            reconn = worker.next_stream_part(-1)
            self.assertIsNotNone(reconn)
            seq3, _ = reconn
            self.assertGreater(seq3, last_seq)
            worker.release_stream()
        finally:
            worker.close()

    def test_pipeline_slow_encoder_bounded_queue_and_clean_close(self):
        sim = Simulation(seed=11)
        orig_encode = live_server.encode_rgb8
        encode_calls = []
        first_encode_started = threading.Event()
        release_first_encode = threading.Event()
        produced_while_blocked = {'n': 0}
        produced_many = threading.Event()

        def pose_provider():
            if first_encode_started.is_set():
                produced_while_blocked['n'] += 1
                if produced_while_blocked['n'] >= 8:
                    produced_many.set()
            return sim.snapshot(), time.monotonic_ns()

        def gated_encode(raw, w, h, use_pillow=True):
            call_idx = len(encode_calls) + 1
            encode_calls.append(call_idx)
            if call_idx == 1:
                first_encode_started.set()
                release_first_encode.wait(timeout=3.0)
            return orig_encode(raw, w, h, use_pillow=use_pillow)

        worker = live_server.PathTraceWorker(
            pose_provider,
            pt_bin=str(self.mock_bin),
            width=32,
            height=18,
            spp=1,
            preset='fast',
        )
        with mock.patch.object(live_server, 'encode_rgb8', side_effect=gated_encode):
            try:
                self.assertTrue(worker.acquire_stream())
                self.assertTrue(first_encode_started.wait(timeout=3.0), 'encoder never received first frame')
                self.assertTrue(
                    produced_many.wait(timeout=3.0),
                    'pump stalled instead of dropping oldest frames while encoder was blocked',
                )
                blocked_produced = produced_while_blocked['n']
                worker.release_stream()
                release_first_encode.set()
                _drain_stream_until_eof(worker, start_seq=-1)
                # Bounded size-1 drop-oldest queue: blocked frame plus at most 1 queued (+1 racing)
                # frame may be encoded, strictly fewer than the >=8 frames produced while blocked.
                self.assertGreaterEqual(len(encode_calls), 1)
                self.assertLessEqual(len(encode_calls), 3)
                self.assertLess(len(encode_calls), blocked_produced)
            finally:
                release_first_encode.set()
                t0 = time.monotonic()
                worker.close()
                elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.5)
        self.assertFalse(worker.stats()['active'])

    def test_run_clock_survives_physics_exception(self):
        sim = Simulation(seed=5)
        server = live_server.LiveServer(('127.0.0.1', 0), sim.snapshot(), simulation=sim, pt_bin=None)
        stop = threading.Event()
        err_msg = 'injected contact convergence failure'

        def boom(_dt):
            raise RuntimeError(err_msg)

        sim.advance = boom
        t = threading.Thread(target=live_server.run_clock, args=(server, sim, stop), daemon=True)
        t.start()
        try:
            self.assertTrue(
                _wait_until(lambda: server.current_state().get('physics_error') == err_msg, timeout=2.0),
                'run_clock did not publish physics_error after exception',
            )
            self.assertTrue(t.is_alive())
            self.assertTrue(sim.paused)
            self.assertEqual(server.current_state().get('physics_error'), err_msg)
        finally:
            stop.set()
            server.close_streams()
            server.server_close()
            t.join(timeout=2)

    def test_zero_distance_ball_collision_guard(self):
        sim = Simulation(seed=3)
        # Force near-zero separation with active approach velocity to exercise the fallback normal branch.
        sim.balls[0].x = 0.0
        sim.balls[0].y = 0.0
        sim.balls[1].x = 5e-10
        sim.balls[1].y = 0.0
        sim.balls[0].vx = 5.0
        sim.balls[1].vx = -5.0
        for _ in range(3):
            sim.advance(live_server.PHYSICS_STEP)
        for b in sim.balls:
            self.assertTrue(math.isfinite(b.x) and math.isfinite(b.y))
            self.assertTrue(math.isfinite(b.vx) and math.isfinite(b.vy))
        self.assertGreater(math.hypot(sim.balls[0].x - sim.balls[1].x, sim.balls[0].y - sim.balls[1].y), 1e-4)

    def test_pipeline_stale_gen_encoder_error_does_not_kill_stream(self):
        sim = Simulation(seed=19)
        orig_encode = live_server.encode_rgb8
        started = threading.Event()
        release = threading.Event()
        state = {'first': True}

        def stale_failing_encode(raw, w, h, use_pillow=True):
            if state['first']:
                state['first'] = False
                started.set()
                release.wait(timeout=2.0)
                raise RuntimeError('stale gen encode boom')
            return orig_encode(raw, w, h, use_pillow=use_pillow)

        worker = live_server.PathTraceWorker(
            lambda: (sim.snapshot(), time.monotonic_ns()),
            pt_bin=str(self.mock_bin),
            width=32,
            height=18,
            spp=1,
            preset='fast',
        )
        with mock.patch.object(live_server, 'encode_rgb8', side_effect=stale_failing_encode):
            try:
                self.assertTrue(worker.acquire_stream())
                self.assertTrue(started.wait(timeout=2.0))
                # Bump generation while stale encode is in flight, then let stale encode fail.
                worker.set_denoise(False)
                release.set()
                item = worker.next_stream_part(-1)
                self.assertIsNotNone(item)
                self.assertIsNone(worker.stats()['last_error'])
                self.assertFalse(worker.stats()['denoise'])
                worker.release_stream()
            finally:
                release.set()
                worker.close()

    def test_pipeline_encoder_failure_unblocks_stream(self):
        sim = Simulation(seed=13)

        def broken_encode(*_args, **_kwargs):
            raise RuntimeError('injected pillow failure')

        worker = live_server.PathTraceWorker(
            lambda: (sim.snapshot(), time.monotonic_ns()),
            pt_bin=str(self.mock_bin),
            width=32,
            height=18,
            spp=1,
            preset='fast',
        )
        with mock.patch.object(live_server, 'encode_rgb8', side_effect=broken_encode):
            try:
                self.assertTrue(worker.acquire_stream())
                t0 = time.monotonic()
                item = worker.next_stream_part(-1)
                elapsed = time.monotonic() - t0
                self.assertIsNone(item)
                self.assertLess(elapsed, 2.0)
                self.assertIn('injected pillow failure', worker.stats()['last_error'] or '')
            finally:
                try:
                    worker.release_stream()
                finally:
                    worker.close()

    def test_close_unblocks_partial_header_stalled_subprocess(self):
        sim = Simulation(seed=23)
        ready_pid_file = Path(self.tmpdir.name) / 'partial_hdr.pid'
        hang_bin = Path(self.tmpdir.name) / 'mock_partial_hdr_pt.py'
        hang_bin.write_text(
            f"#!{sys.executable}\n"
            "import os, struct, sys, time\n"
            f"pid_file = {str(ready_pid_file)!r}\n"
            "req_sz = struct.calcsize('<IIIQII48f')\n"
            "if '--live-pipe' not in sys.argv:\n"
            "    sys.exit(0)\n"
            "while True:\n"
            "    buf = sys.stdin.buffer.read(req_sz)\n"
            "    if len(buf) < req_sz:\n"
            "        break\n"
            "    # Write only half of the response header, publish our PID, then stall.\n"
            "    sys.stdout.buffer.write(struct.pack('<II', 0x41434752, 1))\n"
            "    sys.stdout.buffer.flush()\n"
            "    tmp = pid_file + '.tmp'\n"
            "    with open(tmp, 'w', encoding='utf-8') as f:\n"
            "        f.write(str(os.getpid()))\n"
            "    os.replace(tmp, pid_file)\n"
            "    time.sleep(30.0)\n",
            encoding='utf-8',
        )
        os.chmod(hang_bin, 0o755)
        worker = live_server.PathTraceWorker(
            lambda: (sim.snapshot(), time.monotonic_ns()),
            pt_bin=str(hang_bin),
            width=16,
            height=12,
            spp=1,
            preset='fast',
        )
        try:
            self.assertTrue(worker.acquire_stream())
            self.assertTrue(
                _wait_until(ready_pid_file.exists, timeout=3.0),
                'stalled subprocess never wrote partial header',
            )
            child_pid = int(ready_pid_file.read_text(encoding='utf-8').strip())
            t0 = time.monotonic()
            worker.close()
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 3.5)
            self.assertFalse(worker.stats()['active'])
            _assert_child_reaped(self, child_pid)
        finally:
            worker.close()

    def test_serial_pipeline_disabled_streams_cleanly(self):
        sim = Simulation(seed=17)
        with mock.patch.dict(os.environ, {'ACG_LIVE_PIPELINE': '0'}):
            worker = live_server.PathTraceWorker(
                lambda: (sim.snapshot(), time.monotonic_ns()),
                pt_bin=str(self.mock_bin),
                width=32,
                height=18,
                spp=1,
                preset='fast',
            )
            try:
                self.assertTrue(worker.acquire_stream())
                item = worker.next_stream_part(-1)
                self.assertIsNotNone(item)
                seq, part = item
                self.assertGreater(seq, 0)
                self.assertIn(b'Content-Length:', part)
                worker.release_stream()
            finally:
                worker.close()

    def test_read_exact_readinto_partial_eof_nonblocking_and_fallback(self):
        class PartialReadInto:
            def __init__(self, payload, step=3):
                self._data = payload
                self._pos = 0
                self._step = step

            def readinto(self, mv):
                if self._pos >= len(self._data):
                    return 0
                n = min(len(mv), self._step, len(self._data) - self._pos)
                mv[:n] = self._data[self._pos:self._pos + n]
                self._pos += n
                return n

        class NonBlockingReadInto:
            def readinto(self, _mv):
                return None

        class LegacyReadOnly:
            def __init__(self, payload, step=4):
                self._data = payload
                self._pos = 0
                self._step = step

            def read(self, n):
                if self._pos >= len(self._data):
                    return b''
                k = min(n, self._step, len(self._data) - self._pos)
                out = self._data[self._pos:self._pos + k]
                self._pos += k
                return out

        payload = bytes(range(48))
        self.assertEqual(live_server._read_exact(PartialReadInto(payload), 0), b'')
        got = live_server._read_exact(PartialReadInto(payload, step=5), 48)
        self.assertEqual(bytes(got), payload)
        enc, ctype = live_server.encode_rgb8(got, 4, 4)
        self.assertGreater(len(enc), 0)
        self.assertIn(ctype, ('image/jpeg', 'image/bmp'))
        with self.assertRaises(EOFError):
            live_server._read_exact(PartialReadInto(payload[:10], step=4), 16)
        with self.assertRaises(BlockingIOError):
            live_server._read_exact(NonBlockingReadInto(), 8)
        self.assertEqual(live_server._read_exact(LegacyReadOnly(payload, step=7), 48), payload)
        with self.assertRaises(EOFError):
            live_server._read_exact(LegacyReadOnly(payload[:5], step=3), 10)

    def test_pt_quats_wire_backward_compatibility_and_forbidden_macros(self):
        for macro in ('ACG_PBR_FINAL=1', 'ACG_PHYS_EDGE_LIGHTS=1', 'ACG_FELT_MICRO_WEAVE=1'):
            with self.subTest(macro=macro):
                with self.assertRaises(ValueError):
                    live_server.parse_pt_env_overrides([macro])

        def _make_probe(name, build_info, trace_path):
            script_path = Path(self.tmpdir.name) / name
            script_path.write_text(
                f"#!{sys.executable}\n"
                "import json, struct, sys\n"
                f"BUILD_INFO = {build_info!r}\n"
                "if len(sys.argv) == 2 and sys.argv[1] == '--print-build-info':\n"
                "    print(json.dumps(BUILD_INFO))\n"
                "    sys.exit(0)\n"
                "REQ = struct.Struct('<IIIQII48f')\n"
                "QUATS = struct.Struct('<64f')\n"
                "RESP = struct.Struct('<IIIIQfff')\n"
                f"TRACE = {str(trace_path)!r}\n"
                "def log(ev):\n"
                "    with open(TRACE, 'a', encoding='utf-8') as f:\n"
                "        f.write(json.dumps(ev) + '\\n')\n"
                "def read_exact(stream, size):\n"
                "    chunks = []\n"
                "    rem = size\n"
                "    while rem > 0:\n"
                "        c = stream.read(rem)\n"
                "        if not c:\n"
                "            return b''.join(chunks)\n"
                "        chunks.append(c)\n"
                "        rem -= len(c)\n"
                "    return b''.join(chunks)\n"
                "w, h = int(sys.argv[2]), int(sys.argv[3])\n"
                "stdin, stdout = sys.stdin.buffer, sys.stdout.buffer\n"
                "while True:\n"
                "    raw = read_exact(stdin, REQ.size)\n"
                "    if not raw:\n"
                "        log({'type': 'eof', 'trailing': 0})\n"
                "        sys.exit(0)\n"
                "    if len(raw) != REQ.size:\n"
                "        log({'type': 'short_req', 'got': len(raw)})\n"
                "        sys.exit(4)\n"
                "    magic, fid, flags, ts, stage, spp = REQ.unpack(raw)[:6]\n"
                "    if magic != 0x41434751:\n"
                "        log({'type': 'bad_magic', 'magic': magic})\n"
                "        sys.exit(3)\n"
                "    req_bytes = len(raw)\n"
                "    quats = None\n"
                "    if flags & 4:\n"
                "        qraw = read_exact(stdin, QUATS.size)\n"
                "        if len(qraw) != QUATS.size:\n"
                "            log({'type': 'short_quats', 'got': len(qraw)})\n"
                "            sys.exit(5)\n"
                "        req_bytes += len(qraw)\n"
                "        quats = list(QUATS.unpack(qraw))\n"
                "    log({'type': 'frame', 'frame_id': fid, 'flags': flags, 'req_bytes': req_bytes, 'quats': quats})\n"
                "    stdout.write(RESP.pack(0x41434752, fid, w, h, ts, 2.0, 0.5, 2.5))\n"
                "    stdout.write(bytes([32, 128, 64]) * (w * h))\n"
                "    stdout.flush()\n",
                encoding='utf-8',
            )
            script_path.chmod(0o755)
            return str(script_path)

        sim = Simulation(seed=42)
        sim.balls[0].q = live_physics._q_roll_step((1.0, 0.0, 0.0, 0.0), 0.5 * math.pi * R, 0.0, R)

        # 1. Legacy binary omitting has_quats (and explicit has_quats=False) -> exact 220-byte request.
        for tag, info in (
            ('omitted', {'backend': 'cpu', 'scene': 'canonical'}),
            ('false', {'backend': 'cpu', 'scene': 'canonical', 'has_quats': False}),
        ):
            with self.subTest(legacy_case=tag):
                trace = Path(self.tmpdir.name) / f'legacy_{tag}.jsonl'
                probe_bin = _make_probe(f'legacy_{tag}_pt.py', info, trace)
                worker = live_server.PathTraceWorker(
                    lambda: (sim.snapshot(), time.monotonic_ns()),
                    pt_bin=probe_bin,
                    width=16,
                    height=12,
                    spp=1,
                    preset='fast',
                )
                try:
                    for _ in range(2):
                        img, ctype, err = worker.render_frame()
                        self.assertIsNone(err)
                        _assert_valid_encoded_image(self, img, ctype)
                finally:
                    worker.close()
                events = _read_trace_events(trace)
                frames = [e for e in events if e['type'] == 'frame']
                self.assertEqual(len(frames), 2)
                self.assertEqual([f['req_bytes'] for f in frames], [220, 220])
                self.assertEqual([f['flags'] for f in frames], [
                    PT_FLAG_RESET_HISTORY | PT_FLAG_HAS_3D_XYZ,
                    PT_FLAG_HAS_3D_XYZ,
                ])
                self.assertEqual([e for e in events if e['type'] == 'eof'], [{'type': 'eof', 'trailing': 0}])

        # 2. Quats-capable binary (has_quats: true) -> 476-byte request with PT_FLAG_HAS_QUATS + packed quats.
        q_trace = Path(self.tmpdir.name) / 'quats_true.jsonl'
        q_bin = _make_probe(
            'quats_true_pt.py',
            {'backend': 'cpu', 'scene': 'canonical', 'has_quats': True},
            q_trace,
        )
        worker = live_server.PathTraceWorker(
            lambda: (sim.snapshot(), time.monotonic_ns()),
            pt_bin=q_bin,
            width=16,
            height=12,
            spp=1,
            preset='fast',
        )
        try:
            for _ in range(2):
                img, ctype, err = worker.render_frame()
                self.assertIsNone(err)
                _assert_valid_encoded_image(self, img, ctype)
        finally:
            worker.close()
        q_events = _read_trace_events(q_trace)
        q_frames = [e for e in q_events if e['type'] == 'frame']
        self.assertEqual(len(q_frames), 2)
        self.assertEqual([f['req_bytes'] for f in q_frames], [476, 476])
        self.assertEqual([f['flags'] for f in q_frames], [
            PT_FLAG_RESET_HISTORY | PT_FLAG_HAS_3D_XYZ | PT_FLAG_HAS_QUATS,
            PT_FLAG_HAS_3D_XYZ | PT_FLAG_HAS_QUATS,
        ])
        for got, exp in zip(q_frames[0]['quats'][0:4], sim.balls[0].q):
            self.assertAlmostEqual(got, exp, places=5)
        self.assertEqual(q_frames[0]['quats'][4:8], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual([e for e in q_events if e['type'] == 'eof'], [{'type': 'eof', 'trailing': 0}])


if __name__ == '__main__':
    unittest.main()

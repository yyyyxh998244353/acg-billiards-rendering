import http.client
import json
import math
import threading
import time
import unittest

from live_physics import CONTACT_RADIUS, POCKET_FLOOR, POCKETS, STEP, LiveBall, Simulation
from live_server import MAX_CONTROL_BODY, LiveServer, run_clock
from physics import D, LENGTH, R, WIDTH, rack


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

    def _request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=3)
        try:
            req_headers = dict(headers or {})
            if body is not None and 'Content-Type' not in req_headers:
                req_headers['Content-Type'] = 'application/json'
            conn.request(method, path, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, raw
        finally:
            conn.close()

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
        time.sleep(0.08)
        _, raw_after = self._request('GET', '/state')
        after_state = json.loads(raw_after.decode('utf-8'))
        self.assertEqual(after_state['phase'], 'rolling')
        self.assertGreaterEqual(after_state['break_count'], 1)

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

        # Server remains healthy and responsive after malformed requests.
        status, raw = self._request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn(b'id="table"', raw)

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
        stop_reader = threading.Event()

        def read_sse():
            while not stop_reader.is_set():
                line = sse_resp.fp.readline()
                if not line:
                    break
                if line.startswith(b'data: '):
                    frame = json.loads(line[6:].decode('utf-8'))
                    seen_seqs.append(frame['seq'])
                    server_ids.add(frame['server_id'])

        reader = threading.Thread(target=read_sse, daemon=True)
        reader.start()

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
            time.sleep(0.015)

        time.sleep(0.08)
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


if __name__ == '__main__':
    unittest.main()

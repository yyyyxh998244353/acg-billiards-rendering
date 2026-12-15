"""实时球台入口：运行 python3 live_server.py 后打开打印出的地址。"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import threading
import time
import uuid

from live_physics import STEP, VALID_MODES, Simulation, geometry


FRAME_PERIOD = 1 / 60
STEPS_PER_FRAME = 4
PHYSICS_STEP = STEP
MIN_SPEED = 0.25
MAX_SPEED = 2.0
MAX_CONTROL_BODY = 16384
CLI_MODE_MAP = {
    'break-replay': 'break_replay',
    'continuous': 'continuous',
}


def json_bytes(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _reject_json_constant(token):
    raise ValueError(f'non-standard JSON constant: {token}')


class LiveHandler(BaseHTTPRequestHandler):
    timeout = 3  # Applies both to reading the request and to writing a frame.
    disable_nagle_algorithm = True

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            # Closing a browser tab can interrupt a response at any point.
            pass

    def _send_json(self, status, payload):
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.partition('?')[0]
        if path == '/events':
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            frame = None
            while True:
                frame = self.server.next_frame(frame)
                if frame is None:
                    return
                self.wfile.write(frame)

        if path == '/state':
            state = self.server.current_state()
            self._send_json(200, state)
            return

        asset = self.server.assets.get(path)
        if asset is None:
            self.send_error(404)
            return
        content_type, body = asset
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = self.path.partition('?')[0]
        if path != '/control':
            self._send_json(404, {'ok': False, 'error': 'not found'})
            return

        raw_length = self.headers.get('Content-Length')
        if raw_length is None:
            self._send_json(400, {'ok': False, 'error': 'missing Content-Length'})
            return
        try:
            length = int(raw_length)
        except ValueError:
            self._send_json(400, {'ok': False, 'error': 'invalid Content-Length'})
            return
        if length <= 0 or length > MAX_CONTROL_BODY:
            self._send_json(400, {'ok': False, 'error': 'invalid request body size'})
            return

        try:
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode('utf-8'), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            self._send_json(400, {'ok': False, 'error': 'malformed json'})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {'ok': False, 'error': 'json body must be an object'})
            return
        action = payload.get('action')
        if not isinstance(action, str):
            self._send_json(400, {'ok': False, 'error': 'missing string action'})
            return

        status, response = self.server.apply_control(action, payload)
        self._send_json(status, response)


class LiveServer(ThreadingHTTPServer):
    daemon_threads = False  # server_close() joins the request threads.

    def __init__(self, address, initial_snapshot, simulation=None, sim_lock=None):
        root = Path(__file__).resolve().parent
        self.assets = {
            '/': ('text/html; charset=utf-8', (root / 'live.html').read_bytes()),
            '/live.js': ('text/javascript; charset=utf-8', (root / 'live.js').read_bytes()),
            '/geometry': ('application/json', json_bytes(geometry())),
        }
        self.simulation = simulation
        self.sim_lock = sim_lock if sim_lock is not None else threading.Lock()
        self.speed = 1.0
        self.server_id = uuid.uuid4().hex[:12]
        self._seq = 0
        self.closed = False
        self.condition = threading.Condition()
        self.latest_snapshot = None
        self.frame = None
        with self.sim_lock:
            snapshot = dict(initial_snapshot)
            snapshot.setdefault('speed', self.speed)
            self._publish_locked(snapshot)
        super().__init__(address, LiveHandler)

    def _publish_locked(self, snapshot):
        """Increment monotonic seq and publish while holding sim_lock.

        Enforces strict one-way lock order: sim_lock -> condition.
        """
        self._seq += 1
        snapshot['seq'] = self._seq
        snapshot['server_id'] = self.server_id
        self.publish(snapshot)
        return self._seq

    def current_state(self):
        if self.simulation is not None:
            with self.sim_lock:
                snap = self.simulation.snapshot()
                snap['speed'] = self.speed
                snap['seq'] = self._seq
                snap['server_id'] = self.server_id
                return snap
        with self.condition:
            return dict(self.latest_snapshot) if self.latest_snapshot is not None else {}

    def apply_control(self, action, payload):
        if self.simulation is None:
            return 503, {'ok': False, 'error': 'simulation unavailable'}

        with self.sim_lock:
            sim = self.simulation
            if action == 'break_now':
                sim.paused = False
                sim.trigger_break()
            elif action == 'pause':
                sim.paused = True
            elif action == 'resume':
                sim.paused = False
            elif action == 'toggle_pause':
                sim.paused = not sim.paused
            elif action == 'set_mode':
                mode = payload.get('mode')
                if isinstance(mode, str):
                    mode = CLI_MODE_MAP.get(mode, mode)
                if not isinstance(mode, str) or mode not in VALID_MODES:
                    return 400, {'ok': False, 'error': f'mode must be one of {list(VALID_MODES)}'}
                sim.set_mode(mode)
            elif action == 'set_speed':
                speed = payload.get('speed')
                if (isinstance(speed, bool) or not isinstance(speed, (int, float))
                        or not math.isfinite(speed) or not (MIN_SPEED <= float(speed) <= MAX_SPEED)):
                    return 400, {'ok': False, 'error': f'speed must be in [{MIN_SPEED}, {MAX_SPEED}]'}
                self.speed = float(speed)
            else:
                return 400, {'ok': False, 'error': f'unknown action: {action}'}

            snap = sim.snapshot()
            snap['speed'] = self.speed
            seq = self._publish_locked(snap)

        return 200, {
            'ok': True,
            'action': action,
            'mode': snap['mode'],
            'phase': snap['phase'],
            'paused': snap['paused'],
            'racks': snap['racks'],
            'shots': snap['shots'],
            'break_count': snap['break_count'],
            'speed': snap['speed'],
            'time': snap['time'],
            'seq': seq,
            'server_id': self.server_id,
        }

    def publish(self, snapshot):
        frame = b'data: ' + json_bytes(snapshot) + b'\n\n'
        with self.condition:
            if self.closed:
                return
            self.latest_snapshot = snapshot
            self.frame = frame
            self.condition.notify_all()

    def next_frame(self, previous):
        # All viewers share one immutable frame. A slow write holds no lock and
        # its next read skips directly to the newest complete snapshot.
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.frame is not previous)
            if self.closed:
                return None
            return self.frame

    def close_streams(self):
        with self.condition:
            self.closed = True
            self.frame = None
            self.condition.notify_all()


def run_clock(server, simulation, stop_event=None):
    deadline = time.monotonic() + FRAME_PERIOD
    sim_budget = 0.0
    while (stop_event is None or not stop_event.is_set()) and not server.closed:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            if stop_event is not None:
                if stop_event.wait(remaining):
                    break
            else:
                time.sleep(remaining)
        due = 1 + int((time.monotonic() - deadline) / FRAME_PERIOD)
        deadline += due * FRAME_PERIOD
        # Recover from scheduler jitter, but bound catch-up work after system sleep.
        frames = min(due, 8)
        with server.sim_lock:
            if server.closed:
                break
            speed = server.speed
            if not simulation.paused:
                sim_budget += frames * FRAME_PERIOD * speed
                sim_budget = min(sim_budget, 8 * FRAME_PERIOD * MAX_SPEED)
                steps = int(sim_budget / PHYSICS_STEP + 1e-9)
                sim_budget -= steps * PHYSICS_STEP
                for _ in range(steps):
                    simulation.advance(PHYSICS_STEP)
            else:
                sim_budget = 0.0
            snap = simulation.snapshot()
            snap['speed'] = speed
            server._publish_locked(snap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='监听地址（默认 127.0.0.1）')
    parser.add_argument('--port', type=int, default=8765, help='监听端口（默认 8765）')
    parser.add_argument('--seed', type=int, default=42, help='模拟随机种子（默认 42）')
    parser.add_argument('--mode', default='break-replay', choices=tuple(CLI_MODE_MAP),
                        help='模拟模式：break-replay 循环开球（默认）或 continuous 连续清台')
    parser.add_argument('--replay-duration', type=float, default=5.5,
                        help='循环开球模式下每次开球后的最长滚动秒数（默认 5.5）')
    parser.add_argument('--shot-interval', type=float, default=3.0, help='连续清台模式下两次击球间隔秒数（默认 3）')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('端口必须在 0 到 65535 之间')
    if not math.isfinite(args.shot_interval) or args.shot_interval < PHYSICS_STEP:
        parser.error('击球间隔至少为一个物理步长（1/240 秒）')
    if not math.isfinite(args.replay_duration) or args.replay_duration < PHYSICS_STEP:
        parser.error('循环开球时长至少为一个物理步长（1/240 秒）')

    sim_mode = CLI_MODE_MAP[args.mode]
    simulation = Simulation(
        seed=args.seed,
        shot_interval=args.shot_interval,
        mode=sim_mode,
        replay_duration=args.replay_duration,
    )
    with LiveServer((args.host, args.port), simulation.snapshot(), simulation=simulation) as server:
        listener = threading.Thread(target=server.serve_forever, name='live-http', daemon=True)
        try:
            listener.start()
            host, port = server.server_address
            print(f'Serving http://{host}:{port} (mode={args.mode})', flush=True)
            run_clock(server, simulation)
        except KeyboardInterrupt:
            pass
        finally:
            server.close_streams()
            if listener.ident is not None:
                server.shutdown()
                listener.join()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()

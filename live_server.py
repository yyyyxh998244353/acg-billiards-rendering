"""实时球台入口：运行 python3 live_server.py 后打开打印出的地址。"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import threading
import time

from live_physics import STEP, Simulation, geometry


FRAME_PERIOD = 1 / 60
STEPS_PER_FRAME = 4
PHYSICS_STEP = STEP


def json_bytes(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')


class LiveHandler(BaseHTTPRequestHandler):
    timeout = 3  # Applies both to reading the request and to writing a frame.
    disable_nagle_algorithm = True

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            # Closing a browser tab can interrupt a response at any point.
            pass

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

        asset = self.server.assets.get(path)
        if asset is None:
            self.send_error(404)
            return
        content_type, body = asset
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class LiveServer(ThreadingHTTPServer):
    daemon_threads = False  # server_close() joins the request threads.

    def __init__(self, address, initial_snapshot):
        root = Path(__file__).resolve().parent
        self.assets = {
            '/': ('text/html; charset=utf-8', (root / 'live.html').read_bytes()),
            '/live.js': ('text/javascript; charset=utf-8', (root / 'live.js').read_bytes()),
            '/geometry': ('application/json', json_bytes(geometry())),
        }
        self.condition = threading.Condition()
        self.publish(initial_snapshot)
        super().__init__(address, LiveHandler)

    def publish(self, snapshot):
        frame = b'data: ' + json_bytes(snapshot) + b'\n\n'
        with self.condition:
            self.frame = frame
            self.condition.notify_all()

    def next_frame(self, previous):
        # All viewers share one immutable frame. A slow write holds no lock and
        # its next read skips directly to the newest complete snapshot.
        with self.condition:
            self.condition.wait_for(lambda: self.frame is not previous or self.frame is None)
            return self.frame

    def close_streams(self):
        with self.condition:
            self.frame = None
            self.condition.notify_all()


def run_clock(server, simulation):
    deadline = time.monotonic() + FRAME_PERIOD
    while True:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        due = 1 + int((time.monotonic() - deadline) / FRAME_PERIOD)
        deadline += due * FRAME_PERIOD
        # Recover from scheduler jitter, but bound catch-up work after system sleep.
        for _ in range(min(due, 8) * STEPS_PER_FRAME):
            simulation.advance(PHYSICS_STEP)
        server.publish(simulation.snapshot())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='监听地址（默认 127.0.0.1）')
    parser.add_argument('--port', type=int, default=8765, help='监听端口（默认 8765）')
    parser.add_argument('--seed', type=int, default=42, help='模拟随机种子（默认 42）')
    parser.add_argument('--shot-interval', type=float, default=3.0, help='两次击球之间的秒数（默认 3）')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('端口必须在 0 到 65535 之间')
    if not math.isfinite(args.shot_interval) or args.shot_interval < PHYSICS_STEP:
        parser.error('击球间隔至少为一个物理步长（1/240 秒）')

    simulation = Simulation(seed=args.seed, shot_interval=args.shot_interval)
    with LiveServer((args.host, args.port), simulation.snapshot()) as server:
        listener = threading.Thread(target=server.serve_forever, name='live-http', daemon=True)
        try:
            listener.start()
            host, port = server.server_address
            print(f'Serving http://{host}:{port}', flush=True)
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

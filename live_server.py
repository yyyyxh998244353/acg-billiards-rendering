"""实时球台入口：运行 python3 live_server.py 后打开打印出的地址。"""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import threading
import time
import uuid

from live_physics import STEP, VALID_MODES, Simulation, geometry

try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None


FRAME_PERIOD = 1 / 60
PHYSICS_STEP = STEP
MIN_SPEED = 0.25
MAX_SPEED = 2.0
MAX_CONTROL_BODY = 16384
PAUSE_POLL_INTERVAL = 0.1
CLI_MODE_MAP = {
    'break-replay': 'break_replay',
    'continuous': 'continuous',
}

# Frozen binary wire contract for `<pt_bin> --live-pipe <width> <height> <spp>`.
PT_REQ_MAGIC = 0x41434751
PT_RESP_MAGIC = 0x41434752
PT_FLAG_RESET_HISTORY = 1
PT_FLAG_HAS_3D_XYZ = 2
PT_REQ_STRUCT = struct.Struct('<IIIQII48f')
PT_RESP_STRUCT = struct.Struct('<IIIIQfff')
PT_REMOVED_BALL_XYZ = (0.0, -0.35, 0.0)
PT_DEFAULT_STAGE = 2
PT_DEFAULT_WIDTH = 960
PT_DEFAULT_HEIGHT = 540
PT_DEFAULT_SPP = 2
PT_MAX_DIMENSION = 8192
PT_MAX_SPP = 256
PT_STREAM_BOUNDARY = b'acgframe'
PT_TELEMETRY_WINDOW = 60

PT_COMMON_ENV = {
    'ACG_SVGF': '2',
    'ACG_SVGF_LEVELS': '2',
    'ACG_SVGF_STEP_BASE': '3',
    'ACG_SVGF_KERNEL': '3',
    'ACG_SVGF_SEPARABLE': '1',
    'ACG_SVGF_FP16': '1',
    'ACG_SVGF_SPEC_DEMOD': '2',
    'ACG_SVGF_DIRECT_SPLIT': '4',
    'ACG_SVGF_STATIC_CAP': '1',
    'ACG_SVGF_STATIC_ALPHA_MIN': '0.05',
    'ACG_SVGF_STATIC_PENUMBRA': '4',
    'ACG_SVGF_ADAPTIVE_LEVELS': '5',
    'ACG_SVGF_GLASS_TEMPORAL': '1',
    'ACG_SVGF_BALL_TEMPORAL': '1',
    'ACG_SVGF_BALL_REPROJ': '5',
    'ACG_RT_ADAPTIVE': '2',
    'ACG_RT_GLASS_HALO': '2',
    'ACG_RT_BALL_ADAPT': '4',
    'ACG_RT_DISOCCLUDE': '2',
    'ACG_RT_WAKE_SPP': '4',
    'ACG_RT_STATIC_BALL_SPP': '4',
    'ACG_PRIMARY_NEE': '2',
    'ACG_INDIRECT_NEE': '2',
    'ACG_ANALYTIC_MODE': 'hybrid',
    'ACG_PENUMBRA_CLIP': '1',
    'ACG_UNOCC_AREA_SPP': '2',
    'ACG_GLASS_SPLIT': '3',
    'ACG_FLUX_NEE': '1',
    'ACG_AREA_STRATIFY': '1',
    'ACG_ANALYTIC_STRATIFY': '1',
    'ACG_ANALYTIC_AREA_CV': '2',
    'ACG_UNOCC_TIMBER': '6',
    'ACG_UNOCC_CUSHION': '2',
    'ACG_UNOCC_FLOOR': '2',
    'ACG_STBN': '1',
    'ACG_BOUNCE_STBN': '1',
    'ACG_TEMPORAL_SEED_ROTATE': '1',
    'ACG_RR_START': '0',
    'ACG_RR_MODE': '4',
    # Frozen C3 reference traversal for cross-platform (H100 + M5 Pro CPU) consistency.
    # Optional H100 variant ACG_BVH=auto ACG_BVH_SAH=1 (L04) measured -3.4% frame time at 720p.
    'ACG_BVH': 'scan',
}

PT_PRESETS = {
    'fast': {
        'spp': 1,
        'env': {
            'ACG_RT_GLASS_SPP': '8',
            'ACG_RT_BALL_SPP': '6',
            'ACG_RT_AMORTIZE': '5',
        },
    },
    'balanced': {
        'spp': 2,
        'env': {
            'ACG_RT_GLASS_SPP': '8',
            'ACG_RT_BALL_SPP': '8',
            'ACG_RT_AMORTIZE': '5',
        },
    },
    'hq': {
        'spp': 2,
        'env': {
            'ACG_RT_GLASS_SPP': '16',
            'ACG_RT_BALL_SPP': '12',
            'ACG_RT_WAKE_SPP': '6',
            'ACG_RT_AMORTIZE': '0',
        },
    },
}

_AUTO_PT_BIN = object()


def json_bytes(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _reject_json_constant(token):
    raise ValueError(f'non-standard JSON constant: {token}')


def _is_executable_file(path):
    p = Path(path)
    return p.is_file() and os.access(str(p), os.X_OK)


def discover_pt_bin(explicit=_AUTO_PT_BIN):
    if explicit is None or explicit == '':
        return None
    if explicit is not _AUTO_PT_BIN:
        candidate = Path(explicit).expanduser()
        return str(candidate.resolve()) if _is_executable_file(candidate) else None
    repo_root = Path(__file__).resolve().parent
    candidates = (
        Path.cwd() / 'render_live',
        repo_root / 'render_live',
        Path('/tmp/render_live'),
    )
    for candidate in candidates:
        if _is_executable_file(candidate):
            return str(candidate.resolve())
    return None


def pack_pt_balls(snapshot):
    """Map live_physics (bx, by, bz) with Z-up into scene.h (bx, bz, by) with Y-up."""
    rx, ry, rz = PT_REMOVED_BALL_XYZ
    coords = [rx, ry, rz] * 16
    for row in snapshot.get('balls', ()):
        idx = int(row[0])
        if 0 <= idx < 16:
            base = idx * 3
            coords[base] = float(row[1])
            coords[base + 1] = float(row[3])
            coords[base + 2] = float(row[2])
    return coords


def encode_rgb8_bmp(raw, width, height):
    """Encode top-down RGB8 bytes into a valid uncompressed 24-bit bottom-up BMP."""
    row_bytes = width * 3
    pad = (4 - (row_bytes & 3)) & 3
    stride = row_bytes + pad
    pixel_bytes = stride * height
    file_size = 54 + pixel_bytes
    header = struct.pack(
        '<2sIHHIIiiHHIIiiII',
        b'BM', file_size, 0, 0, 54,
        40, width, height, 1, 24, 0, pixel_bytes, 2835, 2835, 0, 0,
    )
    bgr = bytearray(raw)
    bgr[0::3] = raw[2::3]
    bgr[2::3] = raw[0::3]
    mv = memoryview(bgr)
    if pad == 0:
        rows = [mv[y * row_bytes:(y + 1) * row_bytes] for y in range(height - 1, -1, -1)]
        return header + b''.join(rows)
    pad_bytes = b'\x00' * pad
    parts = [header]
    for y in range(height - 1, -1, -1):
        parts.append(mv[y * row_bytes:(y + 1) * row_bytes])
        parts.append(pad_bytes)
    return b''.join(parts)


def encode_rgb8(raw, width, height, use_pillow=True):
    if use_pillow and _PILImage is not None:
        img = _PILImage.frombytes('RGB', (width, height), raw)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=88, subsampling=0)
        return buf.getvalue(), 'image/jpeg'
    return encode_rgb8_bmp(raw, width, height), 'image/bmp'


def _read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(f'unexpected EOF from path-trace worker ({size - remaining}/{size} bytes)')
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b''.join(chunks)


def _finite_float(value, default=0.0):
    val = float(value)
    return val if math.isfinite(val) else default


def _percentile(sorted_vals, fraction):
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * fraction
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


class PathTraceWorker:
    """Manages a persistent `--live-pipe` C++ path-tracing subprocess with lazy start."""

    def __init__(self, pose_provider, pt_bin=_AUTO_PT_BIN, width=PT_DEFAULT_WIDTH,
                 height=PT_DEFAULT_HEIGHT, spp=PT_DEFAULT_SPP, preset=None, stage=PT_DEFAULT_STAGE):
        self._pose_provider = pose_provider
        self._pt_bin = discover_pt_bin(pt_bin)
        self._width = int(width)
        self._height = int(height)
        self._spp = int(spp)
        if (self._width <= 0 or self._height <= 0 or
                self._width > PT_MAX_DIMENSION or self._height > PT_MAX_DIMENSION):
            raise ValueError(f'width and height must be in [1, {PT_MAX_DIMENSION}]')
        if self._spp <= 0 or self._spp > PT_MAX_SPP:
            raise ValueError(f'spp must be in [1, {PT_MAX_SPP}]')
        if preset is None:
            preset = 'fast' if self._spp == 1 else 'balanced'
        if preset not in PT_PRESETS:
            raise ValueError(f'preset must be one of {list(PT_PRESETS)}')
        self._preset = preset
        self._stage = int(stage)

        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()

        self._proc = None
        self._stderr_thread = None
        self._stderr_tail = deque(maxlen=20)
        self._frame_id = 0
        self._reset_history = True
        self._last_rack = None
        self._closed = False

        self._frames_rendered = 0
        self._window = deque(maxlen=PT_TELEMETRY_WINDOW)
        self._last_error = None

        self._stream_clients = 0
        self._pump_thread = None
        self._latest_frame_seq = 0
        self._latest_frame_bytes = None
        self._latest_frame_ctype = None

    @property
    def available(self):
        return self._pt_bin is not None

    @property
    def preset(self):
        return self._preset

    def _build_env(self):
        # Scrub inherited ACG_* variables so ambient shell settings never contaminate live presets.
        env = {k: v for k, v in os.environ.items() if not k.startswith('ACG_')}
        env.update(PT_COMMON_ENV)
        env.update(PT_PRESETS[self._preset]['env'])
        return env

    def _drain_stderr(self, pipe):
        try:
            for raw_line in iter(pipe.readline, b''):
                line = raw_line.decode('utf-8', errors='replace').strip()
                if line:
                    with self._state_lock:
                        self._stderr_tail.append(line)
        except (OSError, ValueError):
            pass

    def _ensure_proc_locked(self):
        if self._closed:
            raise RuntimeError('path-trace worker closed')
        if not self._pt_bin:
            raise RuntimeError('path-trace binary unavailable')
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if self._proc is not None:
            self._stop_proc_locked()
        cmd = [self._pt_bin, '--live-pipe', str(self._width), str(self._height), str(self._spp)]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._build_env(),
        )
        self._proc = proc
        self._reset_history = True
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(proc.stderr,),
            name='pt-stderr',
            daemon=True,
        )
        self._stderr_thread.start()
        return proc

    def _stop_proc_locked(self):
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait()
        finally:
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        stderr_thread = self._stderr_thread
        self._stderr_thread = None
        if stderr_thread is not None and stderr_thread.is_alive():
            stderr_thread.join(timeout=1.0)

    def ensure_started(self):
        if not self.available or self._closed:
            return False
        with self._io_lock:
            if self._closed:
                return False
            self._ensure_proc_locked()
            return True

    def set_preset(self, preset):
        if preset not in PT_PRESETS:
            raise ValueError(f'preset must be one of {list(PT_PRESETS)}')
        with self._io_lock:
            changed = (preset != self._preset) or (self._spp != PT_PRESETS[preset]['spp'])
            if changed:
                self._stop_proc_locked()
            with self._state_lock:
                self._preset = preset
                self._spp = PT_PRESETS[preset]['spp']
                if changed:
                    self._window.clear()
                self._last_error = None
            self._reset_history = True
            if changed:
                with self._frame_cond:
                    self._latest_frame_bytes = None
                    self._latest_frame_ctype = None
        return self.stats()

    def render_frame(self):
        if not self.available:
            return None, None, 'path-trace binary unavailable'
        with self._io_lock:
            if self._closed:
                return None, None, 'path-trace worker closed'
            try:
                proc = self._ensure_proc_locked()
                snap, pose_ts_ns = self._pose_provider()
                rack = snap.get('racks', 1)
                reset = self._reset_history or (self._last_rack is None) or (rack != self._last_rack)
                flags = PT_FLAG_HAS_3D_XYZ | (PT_FLAG_RESET_HISTORY if reset else 0)
                self._frame_id = (self._frame_id + 1) & 0xFFFFFFFF
                if self._frame_id == 0:
                    self._frame_id = 1
                frame_id = self._frame_id
                balls = pack_pt_balls(snap)
                req = PT_REQ_STRUCT.pack(
                    PT_REQ_MAGIC,
                    frame_id,
                    flags,
                    pose_ts_ns,
                    self._stage,
                    self._spp,
                    *balls,
                )
                proc.stdin.write(req)
                proc.stdin.flush()

                raw_hdr = _read_exact(proc.stdout, PT_RESP_STRUCT.size)
                (
                    resp_magic,
                    resp_frame_id,
                    resp_w,
                    resp_h,
                    resp_pose_ts,
                    render_ms,
                    svgf_ms,
                    cpp_total_ms,
                ) = PT_RESP_STRUCT.unpack(raw_hdr)
                if resp_magic != PT_RESP_MAGIC:
                    raise ValueError(f'invalid response magic: 0x{resp_magic:08x}')
                if resp_frame_id != frame_id:
                    raise ValueError(f'response frame_id mismatch: got {resp_frame_id}, expected {frame_id}')
                if resp_w != self._width or resp_h != self._height or resp_w <= 0 or resp_h <= 0 or resp_w > 8192 or resp_h > 8192:
                    raise ValueError(f'invalid response dimensions: {resp_w}x{resp_h} (expected {self._width}x{self._height})')
                raw_rgb = _read_exact(proc.stdout, resp_w * resp_h * 3)
                self._reset_history = False
                self._last_rack = rack
            except Exception as exc:
                self._stop_proc_locked()
                self._reset_history = True
                with self._state_lock:
                    tail = self._stderr_tail[-1] if self._stderr_tail else ''
                    self._last_error = f'{exc}' + (f' ({tail})' if tail else '')
                    err = self._last_error
                return None, None, err

            try:
                enc_start_ns = time.monotonic_ns()
                encoded, ctype = encode_rgb8(raw_rgb, resp_w, resp_h)
                enc_end_ns = time.monotonic_ns()
            except Exception as exc:
                with self._state_lock:
                    self._last_error = f'encode failed: {exc}'
                    err = self._last_error
                return None, None, err

            encode_ms = (enc_end_ns - enc_start_ns) / 1e6
            pose_ref_ns = resp_pose_ts if resp_pose_ts else pose_ts_ns
            # Server-side pose-to-encode latency (exposed as pose_to_display_ms for UI compatibility).
            e2e_ms = max(0.0, (enc_end_ns - pose_ref_ns) / 1e6)
            sample = (
                time.monotonic(),
                _finite_float(render_ms),
                _finite_float(svgf_ms),
                _finite_float(cpp_total_ms),
                _finite_float(encode_ms),
                _finite_float(e2e_ms),
            )
            with self._state_lock:
                self._frames_rendered += 1
                self._window.append(sample)
                self._last_error = None
            with self._frame_cond:
                self._latest_frame_seq += 1
                self._latest_frame_bytes = encoded
                self._latest_frame_ctype = ctype
                self._frame_cond.notify_all()
            return encoded, ctype, None

    def _pump_loop(self):
        me = threading.current_thread()
        try:
            while True:
                with self._frame_cond:
                    if self._closed or self._stream_clients <= 0:
                        if self._pump_thread is me:
                            self._pump_thread = None
                        self._frame_cond.notify_all()
                        return
                frame_bytes, _, _ = self.render_frame()
                if frame_bytes is None:
                    return
        finally:
            with self._frame_cond:
                if self._pump_thread is me:
                    self._pump_thread = None
                self._frame_cond.notify_all()

    def acquire_stream(self):
        with self._frame_cond:
            if self._closed or not self.available:
                return False
            self._stream_clients += 1
            if self._pump_thread is None or not self._pump_thread.is_alive():
                self._pump_thread = threading.Thread(
                    target=self._pump_loop,
                    name='pt-stream-pump',
                    daemon=True,
                )
                self._pump_thread.start()
            return True

    def release_stream(self):
        with self._frame_cond:
            if self._stream_clients > 0:
                self._stream_clients -= 1
            self._frame_cond.notify_all()

    def next_stream_frame(self, last_seq):
        with self._frame_cond:
            while True:
                if self._closed:
                    return None
                if self._latest_frame_seq != last_seq and self._latest_frame_bytes is not None:
                    return self._latest_frame_seq, self._latest_frame_bytes, self._latest_frame_ctype
                if self._pump_thread is None or not self._pump_thread.is_alive():
                    return None
                self._frame_cond.wait(timeout=0.5)

    def stats(self):
        with self._state_lock:
            window = list(self._window)
            frames_rendered = self._frames_rendered
            last_error = self._last_error
            preset = self._preset
            spp = self._spp
        with self._frame_cond:
            stream_clients = self._stream_clients
        proc = self._proc
        proc_alive = proc is not None and proc.poll() is None

        if window:
            n = len(window)
            render_ms = sum(s[1] for s in window) / n
            svgf_ms = sum(s[2] for s in window) / n
            cpp_total_ms = sum(s[3] for s in window) / n
            encode_ms = sum(s[4] for s in window) / n
            pose_to_display_ms = sum(s[5] for s in window) / n
            e2e_sorted = sorted(s[5] for s in window)
            p50_e2e_ms = _percentile(e2e_sorted, 0.50)
            p95_e2e_ms = _percentile(e2e_sorted, 0.95)
            if n >= 2:
                span = window[-1][0] - window[0][0]
                fps = (n - 1) / span if span > 1e-6 else 0.0
            else:
                fps = 1000.0 / window[0][5] if window[0][5] > 0.01 else 0.0
        else:
            render_ms = svgf_ms = cpp_total_ms = encode_ms = pose_to_display_ms = 0.0
            p50_e2e_ms = p95_e2e_ms = fps = 0.0

        return {
            'available': self.available,
            'active': bool(proc_alive or stream_clients > 0),
            'preset': preset,
            'width': self._width,
            'height': self._height,
            'spp': spp,
            'encoding': 'jpeg' if _PILImage is not None else 'bmp',
            'stream_clients': stream_clients,
            'frames_rendered': frames_rendered,
            'fps': round(_finite_float(fps), 2),
            'render_ms': round(_finite_float(render_ms), 2),
            'svgf_ms': round(_finite_float(svgf_ms), 2),
            'cpp_total_ms': round(_finite_float(cpp_total_ms), 2),
            'encode_ms': round(_finite_float(encode_ms), 2),
            'pose_to_display_ms': round(_finite_float(pose_to_display_ms), 2),
            'p50_e2e_ms': round(_finite_float(p50_e2e_ms), 2),
            'p95_e2e_ms': round(_finite_float(p95_e2e_ms), 2),
            'last_error': last_error,
        }

    def close(self):
        with self._frame_cond:
            self._closed = True
            self._stream_clients = 0
            pump = self._pump_thread
            self._frame_cond.notify_all()
        if pump is not None and pump.is_alive():
            pump.join(timeout=1.0)
        # Acquire _io_lock with bounded waits; if an in-flight /pt/frame or pump read
        # is stalled, signal the subprocess without touching buffered stdin concurrently.
        acquired = self._io_lock.acquire(timeout=0.5)
        if not acquired:
            proc = self._proc
            if proc is not None:
                try:
                    proc.terminate()
                except OSError:
                    pass
            acquired = self._io_lock.acquire(timeout=2.0)
        if not acquired:
            proc = self._proc
            if proc is not None:
                try:
                    proc.kill()
                except OSError:
                    pass
            self._io_lock.acquire()
        try:
            self._stop_proc_locked()
        finally:
            self._io_lock.release()
        if pump is not None and pump.is_alive():
            pump.join(timeout=1.0)


class LiveHandler(BaseHTTPRequestHandler):
    timeout = 3  # Applies both to reading the request and to writing a frame.
    disable_nagle_algorithm = True

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError, socket.timeout):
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

        if path == '/pt/stats':
            self._send_json(200, self.server.pt_stats())
            return

        if path == '/pt/frame':
            worker = self.server.pt_worker
            if worker is None or not worker.available:
                self._send_json(503, {
                    'ok': False,
                    'available': False,
                    'error': 'path-trace binary unavailable',
                })
                return
            frame_bytes, content_type, err = worker.render_frame()
            if frame_bytes is None:
                self._send_json(503, {
                    'ok': False,
                    'available': worker.available,
                    'error': err or 'path-trace render failed',
                })
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(frame_bytes)))
            self.end_headers()
            self.wfile.write(frame_bytes)
            return

        if path == '/pt/stream':
            worker = self.server.pt_worker
            if worker is None or not worker.available or not worker.acquire_stream():
                self._send_json(503, {
                    'ok': False,
                    'available': bool(worker and worker.available),
                    'error': 'path-trace binary unavailable',
                })
                return
            try:
                self.send_response(200)
                self.send_header(
                    'Content-Type',
                    f'multipart/x-mixed-replace; boundary={PT_STREAM_BOUNDARY.decode("ascii")}',
                )
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Pragma', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                last_seq = -1
                while not self.server.closed:
                    item = worker.next_stream_frame(last_seq)
                    if item is None:
                        return
                    last_seq, frame_bytes, content_type = item
                    part = (
                        b'--' + PT_STREAM_BOUNDARY + b'\r\n'
                        b'Content-Type: ' + content_type.encode('ascii') + b'\r\n'
                        b'Content-Length: ' + str(len(frame_bytes)).encode('ascii') + b'\r\n\r\n'
                        + frame_bytes + b'\r\n'
                    )
                    self.wfile.write(part)
                    self.wfile.flush()
            finally:
                worker.release_stream()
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

    def __init__(self, address, initial_snapshot, simulation=None, sim_lock=None,
                 pt_bin=_AUTO_PT_BIN, pt_width=PT_DEFAULT_WIDTH,
                 pt_height=PT_DEFAULT_HEIGHT, pt_spp=PT_DEFAULT_SPP, pt_preset=None):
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
        self._clock_cond = threading.Condition()
        self._clock_epoch = 0
        self.latest_snapshot = None
        self.frame = None
        with self.sim_lock:
            snapshot = dict(initial_snapshot)
            snapshot.setdefault('speed', self.speed)
            self._publish_locked(snapshot)
        self.pt_worker = PathTraceWorker(
            pose_provider=self.snapshot_for_pt,
            pt_bin=pt_bin,
            width=pt_width,
            height=pt_height,
            spp=pt_spp,
            preset=pt_preset,
        )
        super().__init__(address, LiveHandler)

    def snapshot_for_pt(self):
        if self.simulation is not None:
            with self.sim_lock:
                pose_ts_ns = time.monotonic_ns()
                snap = self.simulation.snapshot()
            return snap, pose_ts_ns
        with self.condition:
            pose_ts_ns = time.monotonic_ns()
            snap = dict(self.latest_snapshot) if self.latest_snapshot is not None else {'racks': 1, 'balls': []}
        return snap, pose_ts_ns

    def pt_stats(self):
        return self.pt_worker.stats()

    def notify_clock(self):
        with self._clock_cond:
            self._clock_epoch += 1
            self._clock_cond.notify_all()

    def clock_epoch(self):
        with self._clock_cond:
            return self._clock_epoch

    def wait_clock_wake(self, timeout, stop_event=None, expected_epoch=None):
        deadline = time.monotonic() + timeout
        with self._clock_cond:
            start_epoch = self._clock_epoch if expected_epoch is None else expected_epoch
            while not self.closed:
                if stop_event is not None and stop_event.is_set():
                    return True
                if self._clock_epoch != start_epoch:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                slice_wait = min(remaining, 0.02) if stop_event is not None else remaining
                self._clock_cond.wait(timeout=slice_wait)
            return True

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
        # Handle path-tracer controls outside sim_lock to preserve lock ordering
        # (PathTraceWorker._io_lock -> sim_lock, never the reverse).
        if action == 'set_pt_preset':
            preset = payload.get('preset')
            if not isinstance(preset, str) or preset not in PT_PRESETS:
                return 400, {'ok': False, 'error': f'preset must be one of {list(PT_PRESETS)}'}
            pt_info = self.pt_worker.set_preset(preset)
            return 200, {
                'ok': True,
                'action': action,
                'preset': preset,
                'pt': pt_info,
                'server_id': self.server_id,
            }

        if action == 'set_renderer':
            renderer = payload.get('renderer')
            if renderer not in ('webgl', 'pathtrace'):
                return 400, {'ok': False, 'error': 'renderer must be webgl or pathtrace'}
            if renderer == 'pathtrace':
                if not self.pt_worker.available:
                    return 503, {
                        'ok': False,
                        'error': 'path-trace binary unavailable',
                        'pt': self.pt_worker.stats(),
                    }
                try:
                    if not self.pt_worker.ensure_started():
                        return 503, {
                            'ok': False,
                            'error': 'path-trace worker unavailable or closed',
                            'pt': self.pt_worker.stats(),
                        }
                except Exception as exc:
                    return 503, {'ok': False, 'error': str(exc), 'pt': self.pt_worker.stats()}
            return 200, {
                'ok': True,
                'action': action,
                'renderer': renderer,
                'pt': self.pt_worker.stats(),
                'server_id': self.server_id,
            }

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

        self.notify_clock()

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
        self.notify_clock()
        if getattr(self, 'pt_worker', None) is not None:
            self.pt_worker.close()

    def server_close(self):
        self.close_streams()
        super().server_close()


def run_clock(server, simulation, stop_event=None):
    deadline = time.monotonic() + FRAME_PERIOD
    sim_budget = 0.0
    while (stop_event is None or not stop_event.is_set()) and not server.closed:
        epoch = server.clock_epoch()
        with server.sim_lock:
            if server.closed:
                break
            paused = simulation.paused
        if paused:
            sim_budget = 0.0
            server.wait_clock_wake(PAUSE_POLL_INTERVAL, stop_event=stop_event, expected_epoch=epoch)
            deadline = time.monotonic() + FRAME_PERIOD
            continue

        remaining = deadline - time.monotonic()
        if remaining > 0:
            if stop_event is not None:
                if stop_event.wait(remaining):
                    break
            else:
                time.sleep(remaining)
        due = 1 + int(max(0.0, time.monotonic() - deadline) / FRAME_PERIOD)
        deadline += due * FRAME_PERIOD
        # Recover from scheduler jitter, but bound catch-up work after system sleep.
        frames = min(due, 8)
        with server.sim_lock:
            if server.closed:
                break
            if simulation.paused:
                sim_budget = 0.0
                continue
            speed = server.speed
            sim_budget += frames * FRAME_PERIOD * speed
            sim_budget = min(sim_budget, 8 * FRAME_PERIOD * MAX_SPEED)
            steps = int(sim_budget / PHYSICS_STEP + 1e-9)
            sim_budget -= steps * PHYSICS_STEP
            for _ in range(steps):
                simulation.advance(PHYSICS_STEP)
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
    parser.add_argument('--pt-bin', default=None,
                        help='C++ 实时路径追踪可执行文件路径（默认自动检测 ./render_live 或 /tmp/render_live）')
    parser.add_argument('--pt-width', type=int, default=PT_DEFAULT_WIDTH,
                        help=f'路径追踪输出宽度（默认 {PT_DEFAULT_WIDTH}）')
    parser.add_argument('--pt-height', type=int, default=PT_DEFAULT_HEIGHT,
                        help=f'路径追踪输出高度（默认 {PT_DEFAULT_HEIGHT}）')
    parser.add_argument('--pt-spp', type=int, default=PT_DEFAULT_SPP,
                        help=f'路径追踪默认每像素采样数（默认 {PT_DEFAULT_SPP}）')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('端口必须在 0 到 65535 之间')
    if not math.isfinite(args.shot_interval) or args.shot_interval < PHYSICS_STEP:
        parser.error('击球间隔至少为一个物理步长（1/240 秒）')
    if not math.isfinite(args.replay_duration) or args.replay_duration < PHYSICS_STEP:
        parser.error('循环开球时长至少为一个物理步长（1/240 秒）')
    if args.pt_width <= 0 or args.pt_height <= 0 or args.pt_width > PT_MAX_DIMENSION or args.pt_height > PT_MAX_DIMENSION:
        parser.error(f'路径追踪分辨率宽高必须在 1 到 {PT_MAX_DIMENSION} 之间')
    if args.pt_spp <= 0 or args.pt_spp > PT_MAX_SPP:
        parser.error(f'路径追踪 spp 必须在 1 到 {PT_MAX_SPP} 之间')

    sim_mode = CLI_MODE_MAP[args.mode]
    simulation = Simulation(
        seed=args.seed,
        shot_interval=args.shot_interval,
        mode=sim_mode,
        replay_duration=args.replay_duration,
    )
    pt_bin_arg = _AUTO_PT_BIN if args.pt_bin is None else args.pt_bin
    with LiveServer(
        (args.host, args.port),
        simulation.snapshot(),
        simulation=simulation,
        pt_bin=pt_bin_arg,
        pt_width=args.pt_width,
        pt_height=args.pt_height,
        pt_spp=args.pt_spp,
    ) as server:
        listener = threading.Thread(target=server.serve_forever, name='live-http', daemon=True)
        try:
            listener.start()
            host, port = server.server_address
            pt_status = server.pt_worker._pt_bin or 'unavailable'
            print(f'Serving http://{host}:{port} (mode={args.mode}, pt={pt_status})', flush=True)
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

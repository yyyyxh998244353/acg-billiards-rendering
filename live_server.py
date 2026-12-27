"""实时球台入口：运行 python3 live_server.py 后打开打印出的地址。"""
import argparse
import atexit
from collections import deque
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import uuid

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

try:
    from multiprocessing import shared_memory as _shared_memory
except ImportError:
    _shared_memory = None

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
PT_RESP_SHM_MAGIC = 0x41434753
PT_FLAG_RESET_HISTORY = 1
PT_FLAG_HAS_3D_XYZ = 2
PT_FLAG_HAS_QUATS = 4
PT_REQ_STRUCT = struct.Struct('<IIIQII48f')
PT_QUATS_STRUCT = struct.Struct('<64f')
PT_RESP_STRUCT = struct.Struct('<IIIIQfff')
PT_SHM_SLOT_STRUCT = struct.Struct('<I')
PT_SHM_SLOTS = 3
PT_SHM_DEFAULT_SLOT_BYTES = 1920 * 1080 * 3
PT_REMOVED_BALL_XYZ = (0.0, -0.35, 0.0)
PT_DEFAULT_STAGE = 2
PT_DEFAULT_WIDTH = 960
PT_DEFAULT_HEIGHT = 540
PT_DEFAULT_SPP = 4
PT_MAX_DIMENSION = 8192
PT_MAX_SPP = 256
PT_STREAM_BOUNDARY = b'acgframe'
PT_TELEMETRY_WINDOW = 60
# H100 720p encoding A/B (v1.0-oral): q=88 4:4:4 gives 138.6 KB / sRGB RMSE 0.00036
# (19.5x smaller than 2700.1 KB BMP), whereas 4:2:0 degrades saturated ball edges to RMSE 0.00523.
PT_JPEG_QUALITY = 88
PT_JPEG_SUBSAMPLING = 0
PT_BVH_MODES = ('scan', 'sah')
PT_ENGINE_MODES = ('auto', 'pt', 'webgl')
PT_ENV_KEY_RE = re.compile(r'^ACG_[A-Z0-9_]+\Z')
PT_FORBIDDEN_ENV_KEYS = frozenset({
    # Compile-time macros: setting them at runtime has zero effect and would mislead /pt/stats.
    'ACG_SCENE_LHF',
    'ACG_BALL_RADIUS_SCALE',
    'ACG_EXTRA_GLASS_BALLS',
    'ACG_MAIN_LIGHT_GAIN',
    'ACG_EDGE_LIGHT_GAIN',
    'ACG_FELT_BG_GAIN',
    'ACG_CUDA_MIN_BLOCKS',
    'ACG_CUDA_ARCH_STR',
    'ACG_CUDA_FAST_MATH',
    'ACG_GIT_SHA',
    'ACG_GIT_DIRTY',
    'ACG_GLASS_SHORT_ABSORPTION',
    'ACG_GLASS_CORE_SLOT',
    'ACG_GLASS_CORE_GAIN',
    'ACG_PACKED_ROOM',
    'ACG_FLAT_SURFACES',
    'ACG_NO_REFRACTION',
    'ACG_PBR_FINAL',
    'ACG_PHYS_EDGE_LIGHTS',
    'ACG_FELT_MICRO_WEAVE',
    # Managed exclusively via --pt-denoise and live set_pt_denoise control.
    'ACG_SVGF',
})

PT_RAW_MC_ENV = {
    'ACG_SVGF': '0',
    'ACG_RT_ADAPTIVE': '0',
    'ACG_RT_AMORTIZE': '0',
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
    'ACG_WAVEFRONT': '1',
}

PT_COMMON_ENV = {
    'ACG_SVGF': '2',
    'ACG_SVGF_LEVELS': '3',
    'ACG_SVGF_STEP_BASE': '2',
    'ACG_SVGF_KERNEL': '5',
    'ACG_SVGF_SEPARABLE': '1',
    'ACG_SVGF_FP16': '1',
    'ACG_SVGF_SPEC_DEMOD': '2',
    'ACG_SVGF_DIRECT_SPLIT': '7',
    'ACG_SVGF_STATIC_CAP': '1',
    'ACG_SVGF_STATIC_ALPHA_MIN': '0.05',
    'ACG_SVGF_STATIC_PENUMBRA': '5',
    'ACG_SVGF_ADAPTIVE_LEVELS': '6',
    'ACG_SVGF_GLASS_TEMPORAL': '1',
    'ACG_SVGF_BALL_TEMPORAL': '1',
    'ACG_SVGF_BALL_REPROJ': '9',
    'ACG_SVGF_BALL_RIM_GUARD': '1',
    'ACG_SVGF_OP_FF': '1',
    'ACG_SVGF_BALL_QREPROJ': '1',
    'ACG_SVGF_SHORT_HIST_GUARD': '1',
    'ACG_BALL_MICRO_TIGHT': '1',
    'ACG_RT_ADAPTIVE': '3',
    'ACG_RT_GLASS_HALO': '2',
    'ACG_RT_BALL_ADAPT': '4',
    'ACG_RT_DISOCCLUDE': '2',
    'ACG_RT_WAKE_SPP': '8',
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
    'ACG_RR_MODE': '6',
    'ACG_EDGE_BOUNCE_PN': '1',
    'ACG_OWEN_SOBOL': '1',
    'ACG_BALL_INEE': '1',
    'ACG_BALL_RR_START': '3',
    'ACG_CAUSTICS': '1',
    'ACG_CAUSTIC_PHOTONS': '1048576',
    'ACG_CAUSTIC_SECONDARY': '3',
    'ACG_LED_DIRECT_MODE': '1',
    'ACG_LED_BAKE_MIS': '1',
    'ACG_LED_DOF_BAKE': '32',
    'ACG_LED_SEAM_RELAX': '1',
    'ACG_NEYMAN': '1',
    'ACG_NEYMAN_AMORT_ALIGN': '1',
    'ACG_NEYMAN_KPCN_VAR': '0.25',
    'ACG_KPCN': '2',
    'ACG_KPCN_GUARD': '59',
    'ACG_WAVEFRONT': '1',
    # Frozen cross-platform reference traversal default (H100 + M5 Pro CPU).
    # Pass --pt-bvh sah (default in scripts/run_live_pt.sh h100) for ACG_BVH=auto ACG_BVH_SAH=1.
    'ACG_BVH': 'scan',
}

# Keys in PT_COMMON_ENV / PT_PRESETS that require a CUDA binary and must be stripped
# automatically when live_server.py drives a CPU-compiled render_live binary.
PT_CUDA_ONLY_ENV_KEYS = frozenset({
    'ACG_BALL_INEE',
    'ACG_CAUSTICS',
    'ACG_CAUSTIC_PHOTONS',
    'ACG_CAUSTIC_SECONDARY',
    'ACG_LED_DIRECT_MODE',
    'ACG_LED_BAKE_MIS',
    'ACG_LED_DOF_BAKE',
    'ACG_LED_SEAM_RELAX',
    'ACG_SVGF_WAKE_FF',
    'ACG_NEYMAN',
    'ACG_NEYMAN_AMORT_ALIGN',
    'ACG_NEYMAN_BUDGET',
    'ACG_NEYMAN_KPCN_VAR',
    'ACG_WALR',
    'ACG_BALL_RIDGE',
    'ACG_KPCN',
    'ACG_KPCN_GUARD',
    'ACG_KPCN_WEIGHTS',
    'ACG_KPCN_DUMP_DIR',
    'ACG_KPCN_DUMP_STAGE',
    'ACG_WAVEFRONT',
    'ACG_WF_TIMING',
})

PT_PRESETS = {
    'fast': {
        'spp': 2,
        'env': {
            'ACG_RT_GLASS_SPP': '32',
            'ACG_RT_BALL_SPP': '16',
            'ACG_RT_STATIC_BALL_SPP': '6',
            'ACG_RT_WAKE_SPP': '4',
            'ACG_RT_AMORTIZE': '4',
            'ACG_CAUSTIC_PHOTONS': '524288',
        },
    },
    'balanced': {
        'spp': 4,
        'env': {
            'ACG_RT_GLASS_SPP': '56',
            'ACG_RT_BALL_SPP': '32',
            'ACG_RT_STATIC_BALL_SPP': '16',
            'ACG_RT_AMORTIZE': '3',
        },
    },
    'hq': {
        'spp': 8,
        'env': {
            'ACG_RT_GLASS_SPP': '160',
            'ACG_RT_BALL_SPP': '48',
            'ACG_RT_STATIC_BALL_SPP': '16',
            'ACG_RT_WAKE_SPP': '12',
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


def parse_pt_env_overrides(items):
    """Validate debug `--pt-env KEY=VAL` overrides (keys must match `^ACG_[A-Z0-9_]+$`)."""
    if not items:
        return {}
    if isinstance(items, dict):
        pairs = list(items.items())
    else:
        pairs = []
        for raw in items:
            if not isinstance(raw, str) or '=' not in raw:
                raise ValueError(f'invalid --pt-env entry (expected KEY=VAL): {raw!r}')
            k, v = raw.split('=', 1)
            pairs.append((k, v))
    out = {}
    for k, v in pairs:
        if not isinstance(k, str) or not PT_ENV_KEY_RE.fullmatch(k):
            raise ValueError(f'invalid --pt-env key (must match ^ACG_[A-Z0-9_]+$): {k!r}')
        if k in PT_FORBIDDEN_ENV_KEYS:
            if k == 'ACG_SVGF':
                raise ValueError('ACG_SVGF is controlled via --pt-denoise on|off and live set_pt_denoise')
            raise ValueError(f'{k} is a compile-time macro and has no effect at runtime')
        val = str(v)
        if '\x00' in val or '\n' in val or '\r' in val:
            raise ValueError(f'invalid control character in --pt-env value for {k}')
        out[k] = val
    return out


def probe_pt_build_info(pt_bin):
    """Query `<pt_bin> --print-build-info` once at startup (safe fallback for mock binaries)."""
    if not pt_bin:
        return {}
    try:
        proc = subprocess.run(
            [str(pt_bin), '--print-build-info'],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return {}
        data = json.loads(proc.stdout.decode('utf-8', errors='replace').strip())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def repo_git_sha():
    try:
        root = Path(__file__).resolve().parent
        proc = subprocess.run(
            ['git', '-C', str(root), 'rev-parse', '--short', 'HEAD'],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.decode('utf-8', errors='replace').strip()
            if sha:
                return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return 'unknown'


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


def pack_pt_quats(snapshot):
    """Pack 16 unit (qw, qx, qy, qz) quaternions for PT_FLAG_HAS_QUATS."""
    quats = [1.0, 0.0, 0.0, 0.0] * 16
    for row in snapshot.get('quats') or ():
        if len(row) < 5:
            continue
        idx = int(row[0])
        if 0 <= idx < 16:
            base = idx * 4
            qw, qx, qy, qz = float(row[1]), float(row[2]), float(row[3]), float(row[4])
            if not (math.isfinite(qw) and math.isfinite(qx) and math.isfinite(qy) and math.isfinite(qz)):
                quats[base:base + 4] = (1.0, 0.0, 0.0, 0.0)
                continue
            norm = math.hypot(qw, qx, qy, qz)
            if norm > 1e-12 and math.isfinite(norm):
                inv = 1.0 / norm
                quats[base] = qw * inv
                quats[base + 1] = qx * inv
                quats[base + 2] = qy * inv
                quats[base + 3] = qz * inv
            else:
                quats[base:base + 4] = (1.0, 0.0, 0.0, 0.0)
    return quats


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
    with memoryview(bgr) as mv:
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
        img = _PILImage.frombuffer('RGB', (width, height), raw, 'raw', 'RGB', 0, 1)
        try:
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=PT_JPEG_QUALITY, subsampling=PT_JPEG_SUBSAMPLING)
            return buf.getvalue(), 'image/jpeg'
        finally:
            img.close()
    return encode_rgb8_bmp(raw, width, height), 'image/bmp'


def _build_mjpeg_part(frame_bytes, content_type):
    return (
        b'--' + PT_STREAM_BOUNDARY + b'\r\n'
        b'Content-Type: ' + content_type.encode('ascii') + b'\r\n'
        b'Content-Length: ' + str(len(frame_bytes)).encode('ascii') + b'\r\n\r\n'
        + frame_bytes + b'\r\n'
    )


def _read_exact(stream, size, out=None):
    if size <= 0:
        return b''
    if hasattr(stream, 'readinto'):
        buf = out if (out is not None and len(out) == size) else bytearray(size)
        with memoryview(buf) as mv:
            pos = 0
            while pos < size:
                got = stream.readinto(mv[pos:])
                if got is None:
                    raise BlockingIOError(f'non-blocking read returned None ({pos}/{size} bytes)')
                if got == 0:
                    raise EOFError(f'unexpected EOF from path-trace worker ({pos}/{size} bytes)')
                pos += got
        return buf
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(f'unexpected EOF from path-trace worker ({size - remaining}/{size} bytes)')
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b''.join(chunks)


_SHM_SEQ_LOCK = threading.Lock()
_SHM_SEQ = 0
_ACTIVE_SHM_LOCK = threading.Lock()
_ACTIVE_SHM_RINGS = set()


class _LegacyBufRing:
    """Per-slot refcounted reusable bytearray ring for legacy ACGR pipe responses."""

    def __init__(self, slots, nbytes):
        self.slots = int(slots)
        self.nbytes = int(nbytes)
        self.bufs = [bytearray(self.nbytes) for _ in range(self.slots)]
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._refs = [0] * self.slots
        self._cursor = 0
        self._closed = False

    def acquire_free_buf(self):
        with self._cond:
            for k in range(self.slots):
                slot = (self._cursor + k) % self.slots
                if self._refs[slot] == 0:
                    self._refs[slot] += 1
                    self._cursor = (slot + 1) % self.slots
                    return slot, self.bufs[slot]
            return None, bytearray(self.nbytes)

    def release_view(self, _mv, slot=None):
        with self._cond:
            if slot is not None and 0 <= slot < self.slots and self._refs[slot] > 0:
                self._refs[slot] -= 1
                if self._refs[slot] == 0:
                    self._cond.notify_all()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class _ShmRing:
    """Refcounted POSIX shared-memory ring buffer with deterministic unlink on close/atexit."""

    def __init__(self, slots=PT_SHM_SLOTS, slot_bytes=PT_SHM_DEFAULT_SLOT_BYTES):
        if _shared_memory is None:
            raise RuntimeError('multiprocessing.shared_memory unavailable')
        self.slots = int(slots)
        self.slot_bytes = int(slot_bytes)
        if self.slots <= 0 or self.slot_bytes <= 0:
            raise ValueError('slots and slot_bytes must be positive')
        total_bytes = self.slots * self.slot_bytes
        shm = None
        last_exc = None
        for _ in range(8):
            with _SHM_SEQ_LOCK:
                global _SHM_SEQ
                _SHM_SEQ = (_SHM_SEQ + 1) & 0xFFFF
                tag = ((id(self) ^ _SHM_SEQ) & 0xFFFF)
            posix_name = f'/acg_live_{os.getpid()}_{tag:04x}'
            try:
                shm = _shared_memory.SharedMemory(
                    name=posix_name.lstrip('/'),
                    create=True,
                    size=total_bytes,
                )
                break
            except FileExistsError as exc:
                last_exc = exc
        if shm is None:
            raise RuntimeError(f'failed to allocate unique POSIX shared memory ring: {last_exc}')
        if sys.platform.startswith('linux') and hasattr(os, 'posix_fallocate'):
            shm_fd = getattr(shm, '_fd', None)
            if isinstance(shm_fd, int) and shm_fd >= 0:
                try:
                    os.posix_fallocate(shm_fd, 0, total_bytes)
                except OSError:
                    try:
                        shm.close()
                    except Exception:
                        pass
                    try:
                        shm.unlink()
                    except Exception:
                        pass
                    raise
        self._shm = shm
        self.name = '/' + shm.name.lstrip('/')
        self._lock = threading.Lock()
        self._slot_cond = threading.Condition(self._lock)
        self._slot_refs = [0] * self.slots
        self._refs = 1
        self._owner_closed = False
        self._unlinked = False
        self._finalized = False
        with _ACTIVE_SHM_LOCK:
            _ACTIVE_SHM_RINGS.add(self)

    def _unlink_once(self):
        with self._lock:
            if self._unlinked or self._shm is None:
                return
            shm = self._shm
            self._unlinked = True
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(
                f'[live_server] WARNING: failed to unlink SHM {self.name}: {exc}',
                file=sys.stderr,
                flush=True,
            )

    def wait_slot_free(self, slot, stop_check=None):
        if slot < 0 or slot >= self.slots:
            return False
        with self._slot_cond:
            while self._slot_refs[slot] > 0:
                if self._finalized or self._owner_closed or (stop_check is not None and stop_check()):
                    return False
                self._slot_cond.wait(timeout=0.05)
            return not (self._finalized or self._owner_closed)

    def next_free_frame_id(self, prev_frame_id, stop_check=None, on_wait=None):
        """Return next non-zero frame_id whose (frame_id % slots) has zero active views, or None if cancelled."""
        while True:
            with self._slot_cond:
                if self._finalized or self._owner_closed or (stop_check is not None and stop_check()):
                    return None
                fid = prev_frame_id
                # Scanning 2*slots - 1 consecutive nonzero u32 candidates guarantees at least one
                # uninterrupted span of `slots` values even across the 0xFFFFFFFF -> 1 wraparound.
                for _ in range(2 * self.slots - 1):
                    fid = (fid + 1) & 0xFFFFFFFF
                    if fid == 0:
                        fid = 1
                    if self._slot_refs[fid % self.slots] == 0:
                        return fid
                self._slot_cond.wait(timeout=0.05)
            # Run deferred reclamation callback strictly outside _slot_cond (non-reentrant lock).
            if on_wait is not None:
                on_wait()

    def acquire_slice(self, slot, nbytes):
        if slot < 0 or slot >= self.slots:
            raise ValueError(f'invalid SHM slot: {slot} (slots={self.slots})')
        if nbytes < 0 or nbytes > self.slot_bytes:
            raise ValueError(f'frame size {nbytes} exceeds SHM slot size {self.slot_bytes}')
        with self._lock:
            if self._finalized or self._shm is None:
                raise RuntimeError('shared memory ring already closed')
            if self._slot_refs[slot] != 0:
                raise RuntimeError(
                    f'SHM slot {slot} already has {self._slot_refs[slot]} active view(s)'
                )
            self._refs += 1
            self._slot_refs[slot] += 1
            shm = self._shm
        off = slot * self.slot_bytes
        try:
            return memoryview(shm.buf)[off:off + nbytes]
        except Exception:
            self._dec_ref(slot)
            raise

    def release_view(self, mv, slot=None):
        if mv is not None:
            mv.release()
        self._dec_ref(slot)

    def _dec_ref(self, slot=None):
        do_finalize = False
        with self._lock:
            if slot is not None:
                if not (0 <= slot < self.slots) or self._slot_refs[slot] <= 0:
                    raise RuntimeError(f'duplicate or invalid SHM slot release: slot={slot}')
                self._slot_refs[slot] -= 1
                if self._slot_refs[slot] == 0:
                    self._slot_cond.notify_all()
            if self._refs > 0:
                self._refs -= 1
            if self._refs == 0 and not self._finalized:
                do_finalize = True
        if do_finalize:
            self._finalize(force=False)

    def close(self):
        do_finalize = False
        with self._lock:
            if self._owner_closed:
                return
            self._owner_closed = True
            self._slot_cond.notify_all()
            if self._refs > 0:
                self._refs -= 1
            if self._refs == 0 and not self._finalized:
                do_finalize = True
        # POSIX unlink removes the directory entry immediately while keeping existing mappings valid.
        self._unlink_once()
        if do_finalize:
            self._finalize(force=False)

    def _finalize(self, force=False):
        self._unlink_once()
        with self._lock:
            shm = self._shm
            if shm is None:
                self._finalized = True
                self._slot_cond.notify_all()
                with _ACTIVE_SHM_LOCK:
                    _ACTIVE_SHM_RINGS.discard(self)
                return
        try:
            shm.close()
        except BufferError:
            if not force:
                # Retain handle and registry membership so a later retry or atexit can close it.
                raise
        except OSError:
            if not force:
                with self._lock:
                    self._shm = None
                    self._finalized = True
                    self._slot_cond.notify_all()
                with _ACTIVE_SHM_LOCK:
                    _ACTIVE_SHM_RINGS.discard(self)
                raise
        with self._lock:
            self._shm = None
            self._finalized = True
            self._slot_cond.notify_all()
        with _ACTIVE_SHM_LOCK:
            _ACTIVE_SHM_RINGS.discard(self)


def _cleanup_active_shm_rings():
    with _ACTIVE_SHM_LOCK:
        rings = list(_ACTIVE_SHM_RINGS)
    for ring in rings:
        try:
            ring._finalize(force=True)
        except Exception:
            pass


atexit.register(_cleanup_active_shm_rings)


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
                 height=PT_DEFAULT_HEIGHT, spp=PT_DEFAULT_SPP, preset=None, stage=PT_DEFAULT_STAGE,
                 bvh='scan', denoise=True, extra_env=None, build_info=None,
                 default_engine=None, strict_pt=False, git_sha=None):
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
        if bvh not in PT_BVH_MODES:
            raise ValueError(f'bvh must be one of {list(PT_BVH_MODES)}')
        self._preset = preset
        self._stage = int(stage)
        self._bvh = bvh
        self._denoise = bool(denoise)
        self._extra_env = parse_pt_env_overrides(extra_env)
        self._build_info = dict(build_info) if isinstance(build_info, dict) else probe_pt_build_info(self._pt_bin)
        self._default_engine = default_engine or ('pathtrace' if self._pt_bin else 'webgl')
        self._strict_pt = bool(strict_pt)
        bin_sha = self._build_info.get('git_sha')
        self._git_sha = (
            bin_sha if isinstance(bin_sha, str) and bin_sha and bin_sha != 'unknown'
            else (git_sha or repo_git_sha())
        )
        self._git_dirty = bool(self._build_info.get('git_dirty', False))

        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()

        self._proc = None
        self._proc_running = False
        self._stderr_thread = None
        self._stderr_tail = deque(maxlen=20)
        self._frame_id = 0
        self._reset_history = True
        self._last_rack = None
        self._closed = False

        self._frames_rendered = 0
        self._window = deque(maxlen=PT_TELEMETRY_WINDOW)
        self._delivered_window = deque(maxlen=PT_TELEMETRY_WINDOW)
        self._delivered_last_seq = 0
        self._last_error = None

        self._stream_clients = 0
        self._pump_thread = None
        self._encode_thread = None
        self._encode_inflight = False
        self._encode_failed = False
        self._gen = 1
        self._pipeline_enabled = (os.environ.get('ACG_LIVE_PIPELINE', '1') != '0')
        shm_env = self._extra_env.get('ACG_LIVE_SHM', os.environ.get('ACG_LIVE_SHM', '1'))
        self._shm_enabled = (
            (shm_env != '0')
            and (_shared_memory is not None)
            and (sys.platform.startswith('linux') or sys.platform == 'darwin')
        )
        self._shm_ring = None
        self._shm_used = False
        self._hdr_buf = bytearray(PT_RESP_STRUCT.size)
        self._slot_buf = bytearray(PT_SHM_SLOT_STRUCT.size)
        self._legacy_bufs = None
        self._legacy_buf_bytes = 0
        self._legacy_slot = 0
        self._pending_raw = None
        self._deferred_releases = []
        self._latest_frame_seq = 0
        self._latest_frame_bytes = None
        self._latest_frame_ctype = None
        self._latest_frame_part = None
        self._latest_frame_gen = 0

    @property
    def available(self):
        return self._pt_bin is not None

    @property
    def preset(self):
        return self._preset

    @property
    def denoise(self):
        return self._denoise

    @property
    def build_info(self):
        return dict(self._build_info)

    def _build_env(self, shm_ring=None):
        # Scrub inherited ACG_* variables so ambient shell settings never contaminate live presets.
        env = {k: v for k, v in os.environ.items() if not k.startswith('ACG_')}
        if self._denoise:
            env.update(PT_COMMON_ENV)
            env.update(PT_PRESETS[self._preset]['env'])
        else:
            env.update(PT_RAW_MC_ENV)
        backend = str(self._build_info.get('backend') or '').strip().lower()
        if self._build_info and backend != 'cuda':
            for cuda_key in PT_CUDA_ONLY_ENV_KEYS:
                env.pop(cuda_key, None)
        if self._bvh == 'sah':
            env['ACG_BVH'] = 'auto'
            env['ACG_BVH_SAH'] = '1'
        else:
            env['ACG_BVH'] = 'scan'
            env.pop('ACG_BVH_SAH', None)
        if self._extra_env:
            env.update(self._extra_env)
        if env.get('ACG_PCA_ONLINE', '0') not in ('', '0') and (
            not self._extra_env or 'ACG_NEYMAN' not in self._extra_env
        ):
            env['ACG_NEYMAN'] = '0'
        if env.get('ACG_LED_DIRECT_MODE', '0') in ('', '0') and (
            not self._extra_env or 'ACG_LED_SEAM_RELAX' not in self._extra_env
        ):
            env.pop('ACG_LED_SEAM_RELAX', None)
        if shm_ring is not None:
            env['ACG_LIVE_SHM_NAME'] = shm_ring.name
            env['ACG_LIVE_SHM_SLOTS'] = str(shm_ring.slots)
            env['ACG_LIVE_SHM_SLOT_BYTES'] = str(shm_ring.slot_bytes)
        else:
            env.pop('ACG_LIVE_SHM_NAME', None)
            env.pop('ACG_LIVE_SHM_SLOTS', None)
            env.pop('ACG_LIVE_SHM_SLOT_BYTES', None)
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
        if not (1 <= self._width <= PT_MAX_DIMENSION and 1 <= self._height <= PT_MAX_DIMENSION):
            raise ValueError(f'invalid path-trace dimensions: {self._width}x{self._height}')
        shm_ring = None
        if self._shm_enabled:
            slot_bytes = self._width * self._height * 3
            try:
                shm_ring = _ShmRing(slots=PT_SHM_SLOTS, slot_bytes=slot_bytes)
            except (OSError, MemoryError, RuntimeError):
                shm_ring = None
        cmd = [self._pt_bin, '--live-pipe', str(self._width), str(self._height), str(self._spp)]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=1024 * 1024,
                env=self._build_env(shm_ring=shm_ring),
            )
        except Exception:
            if shm_ring is not None:
                shm_ring.close()
            raise
        self._shm_ring = shm_ring
        if _fcntl is not None and sys.platform.startswith('linux') and proc.stdout is not None:
            f_setpipe_sz = getattr(_fcntl, 'F_SETPIPE_SZ', 1031)
            for pipe_sz in (4 * 1024 * 1024, 1024 * 1024):
                try:
                    _fcntl.fcntl(proc.stdout.fileno(), f_setpipe_sz, pipe_sz)
                    break
                except OSError:
                    continue
        self._proc = proc
        with self._state_lock:
            self._proc_running = True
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
        shm_ring = self._shm_ring
        self._shm_ring = None
        with self._state_lock:
            self._proc_running = False
            self._shm_used = False
        try:
            if proc is not None:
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
        finally:
            if shm_ring is not None:
                shm_ring.close()

    def ensure_started(self):
        if not self.available or self._closed:
            return False
        with self._io_lock:
            if self._closed:
                return False
            self._ensure_proc_locked()
            return True

    @staticmethod
    def _release_payload_raw(payload):
        if payload is None or len(payload) < 9:
            return
        release_box = payload[8]
        if release_box is None:
            return
        ring = release_box[0]
        mv = release_box[1]
        slot = release_box[2] if len(release_box) > 2 else None
        if mv is not None:
            # Release view BEFORE clearing ownership so a direct-export BufferError preserves retry state.
            mv.release()
            release_box[1] = None
        release_box[0] = None
        if len(release_box) > 2:
            release_box[2] = None
        if ring is not None:
            ring.release_view(None, slot)

    def _release_payload(self, payload):
        if payload is None or len(payload) < 9:
            return
        release_box = payload[8]
        ring = release_box[0] if release_box is not None else None
        try:
            self._release_payload_raw(payload)
        except BufferError:
            with self._state_lock:
                self._deferred_releases.append((payload, ring))
            raise

    def _retry_deferred_releases(self):
        with self._state_lock:
            if not self._deferred_releases:
                return
            pending = list(self._deferred_releases)
            self._deferred_releases.clear()
        still_pending = []
        idx = 0
        try:
            while idx < len(pending):
                payload, ring = pending[idx]
                idx += 1
                release_box = payload[8] if (payload is not None and len(payload) >= 9) else None
                try:
                    if release_box is not None and release_box[0] is not None:
                        self._release_payload_raw(payload)
                    elif ring is not None and hasattr(ring, '_finalize'):
                        ring._finalize(force=False)
                except BufferError:
                    still_pending.append((payload, ring))
        finally:
            remainder = still_pending + pending[idx:]
            if remainder:
                with self._state_lock:
                    self._deferred_releases[:0] = remainder

    def _bump_generation_locked(self, clear_encode_failed=False):
        self._gen += 1
        if clear_encode_failed or self._stream_clients <= 0:
            self._encode_failed = False
        self._latest_frame_bytes = None
        self._latest_frame_ctype = None
        self._latest_frame_part = None
        self._latest_frame_gen = self._gen
        dropped = self._pending_raw
        self._pending_raw = None
        self._frame_cond.notify_all()
        return dropped

    def set_preset(self, preset):
        if preset not in PT_PRESETS:
            raise ValueError(f'preset must be one of {list(PT_PRESETS)}')
        with self._io_lock:
            changed = (preset != self._preset) or (self._spp != PT_PRESETS[preset]['spp'])
            if changed:
                with self._frame_cond:
                    dropped = self._bump_generation_locked()
                if dropped is not None:
                    self._release_payload(dropped[1])
                self._stop_proc_locked()
            with self._state_lock:
                self._preset = preset
                self._spp = PT_PRESETS[preset]['spp']
                if changed:
                    self._window.clear()
                    self._delivered_window.clear()
                    self._delivered_last_seq = 0
                self._last_error = None
            self._reset_history = True
        return self.stats()

    def set_denoise(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError('denoise must be a boolean')
        with self._io_lock:
            changed = (enabled != self._denoise)
            if changed:
                with self._frame_cond:
                    dropped = self._bump_generation_locked()
                if dropped is not None:
                    self._release_payload(dropped[1])
                self._stop_proc_locked()
            with self._state_lock:
                self._denoise = enabled
                if changed:
                    self._window.clear()
                    self._delivered_window.clear()
                    self._delivered_last_seq = 0
                self._last_error = None
            self._reset_history = True
        return self.stats()

    def record_stream_delivery(self, seq=None, now=None):
        ts = time.monotonic() if now is None else float(now)
        with self._state_lock:
            if seq is not None:
                if seq <= self._delivered_last_seq:
                    return
                self._delivered_last_seq = seq
            self._delivered_window.append(ts)

    def _render_raw_locked(self):
        self._retry_deferred_releases()
        if self._closed:
            return None, 'path-trace worker closed'
        release_box = None
        try:
            proc = self._ensure_proc_locked()
            snap, pose_ts_ns = self._pose_provider()
            rack = snap.get('racks', 1)
            reset = self._reset_history or (self._last_rack is None) or (rack != self._last_rack)
            has_quats = bool(self._build_info.get('has_quats'))
            flags = PT_FLAG_HAS_3D_XYZ | (PT_FLAG_RESET_HISTORY if reset else 0)
            if has_quats:
                flags |= PT_FLAG_HAS_QUATS
            if self._shm_ring is not None:
                next_fid = self._shm_ring.next_free_frame_id(
                    self._frame_id,
                    stop_check=lambda: self._closed,
                    on_wait=self._retry_deferred_releases,
                )
                if next_fid is None:
                    return None, 'path-trace worker closed'
                self._frame_id = next_fid
            else:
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
            if has_quats:
                req += PT_QUATS_STRUCT.pack(*pack_pt_quats(snap))
            ipc_start_ns = time.monotonic_ns()
            proc.stdin.write(req)
            proc.stdin.flush()

            raw_hdr = _read_exact(proc.stdout, PT_RESP_STRUCT.size, out=self._hdr_buf)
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
            if resp_magic not in (PT_RESP_MAGIC, PT_RESP_SHM_MAGIC):
                raise ValueError(f'invalid response magic: 0x{resp_magic:08x}')
            if resp_frame_id != frame_id:
                raise ValueError(f'response frame_id mismatch: got {resp_frame_id}, expected {frame_id}')
            if resp_w != self._width or resp_h != self._height or resp_w <= 0 or resp_h <= 0 or resp_w > 8192 or resp_h > 8192:
                raise ValueError(f'invalid response dimensions: {resp_w}x{resp_h} (expected {self._width}x{self._height})')
            nbytes = resp_w * resp_h * 3
            used_shm = False
            if resp_magic == PT_RESP_SHM_MAGIC:
                shm_ring = self._shm_ring
                if shm_ring is None:
                    raise ValueError('received SHM response (ACGS) without active SHM ring')
                raw_slot = _read_exact(proc.stdout, PT_SHM_SLOT_STRUCT.size, out=self._slot_buf)
                (shm_slot,) = PT_SHM_SLOT_STRUCT.unpack(raw_slot)
                expected_slot = frame_id % shm_ring.slots
                if shm_slot != expected_slot:
                    raise ValueError(
                        f'invalid SHM slot: got {shm_slot}, expected {expected_slot} for frame {frame_id}'
                    )
                raw_rgb = shm_ring.acquire_slice(shm_slot, nbytes)
                release_box = [shm_ring, raw_rgb, shm_slot]
                used_shm = True
            else:
                if self._legacy_bufs is None or self._legacy_buf_bytes != nbytes:
                    if self._legacy_bufs is not None:
                        self._legacy_bufs.close()
                    self._legacy_bufs = _LegacyBufRing(PT_SHM_SLOTS, nbytes)
                    self._legacy_buf_bytes = nbytes
                    self._legacy_slot = 0
                legacy_ring = self._legacy_bufs
                lslot, buf = legacy_ring.acquire_free_buf()
                release_box = [legacy_ring, None, lslot] if lslot is not None else None
                raw_rgb = _read_exact(proc.stdout, nbytes, out=buf)
            ipc_end_ns = time.monotonic_ns()
            ipc_wait_ms = max(0.0, (ipc_end_ns - ipc_start_ns) / 1e6)
            self._reset_history = False
            self._last_rack = rack
            with self._state_lock:
                self._shm_used = used_shm
            pose_ref_ns = resp_pose_ts if resp_pose_ts else pose_ts_ns
            return (
                raw_rgb, resp_w, resp_h, pose_ref_ns,
                render_ms, svgf_ms, cpp_total_ms, ipc_wait_ms, release_box,
            ), None
        except Exception as exc:
            if release_box is not None:
                ring = release_box[0]
                mv = release_box[1]
                slot = release_box[2] if len(release_box) > 2 else None
                release_box[0] = None
                release_box[1] = None
                if len(release_box) > 2:
                    release_box[2] = None
                if ring is not None:
                    ring.release_view(mv, slot)
            self._stop_proc_locked()
            self._reset_history = True
            with self._state_lock:
                tail = self._stderr_tail[-1] if self._stderr_tail else ''
                self._last_error = f'{exc}' + (f' ({tail})' if tail else '')
                err = self._last_error
            return None, err

    def _encode_and_publish(self, gen, payload, force_return=False):
        raw_rgb, resp_w, resp_h, pose_ref_ns, render_ms, svgf_ms, cpp_total_ms, ipc_wait_ms, _release_box = payload
        try:
            enc_start_ns = time.monotonic_ns()
            try:
                encoded, ctype = encode_rgb8(raw_rgb, resp_w, resp_h)
            finally:
                self._release_payload(payload)
            part = _build_mjpeg_part(encoded, ctype)
            enc_end_ns = time.monotonic_ns()
        except Exception as exc:
            err = f'encode failed: {exc}'
            with self._frame_cond:
                if not self._closed and gen == self._gen:
                    with self._state_lock:
                        self._last_error = err
            return None, None, err

        encode_ms = (enc_end_ns - enc_start_ns) / 1e6
        # Server-side pose-to-encode latency (exposed as pose_to_display_ms for UI compatibility).
        e2e_ms = max(0.0, (enc_end_ns - pose_ref_ns) / 1e6)
        sample = (
            time.monotonic(),
            _finite_float(render_ms),
            _finite_float(svgf_ms),
            _finite_float(cpp_total_ms),
            _finite_float(encode_ms),
            _finite_float(e2e_ms),
            len(encoded),
            _finite_float(ipc_wait_ms),
        )
        with self._frame_cond:
            if self._closed or gen != self._gen:
                if force_return:
                    return encoded, ctype, None
                return None, None, None
            with self._state_lock:
                self._frames_rendered += 1
                self._window.append(sample)
                self._last_error = None
            self._latest_frame_seq += 1
            self._latest_frame_bytes = encoded
            self._latest_frame_ctype = ctype
            self._latest_frame_part = part
            self._latest_frame_gen = gen
            self._frame_cond.notify_all()
        return encoded, ctype, None

    def render_frame(self):
        if not self.available:
            return None, None, 'path-trace binary unavailable'
        with self._io_lock:
            with self._frame_cond:
                gen = self._gen
            payload, err = self._render_raw_locked()
        if payload is None:
            return None, None, err
        return self._encode_and_publish(gen, payload, force_return=True)

    def _encode_loop(self):
        me = threading.current_thread()
        try:
            while True:
                item = None
                skip = False
                with self._frame_cond:
                    while self._pending_raw is None:
                        pump_alive = self._pump_thread is not None and self._pump_thread.is_alive()
                        if self._closed or (self._stream_clients <= 0 and not pump_alive):
                            if self._encode_thread is me:
                                self._encode_thread = None
                            self._frame_cond.notify_all()
                            return
                        self._frame_cond.wait(timeout=0.25)
                    item = self._pending_raw
                    self._pending_raw = None
                    gen, payload = item
                    if self._closed or gen != self._gen:
                        skip = True
                    else:
                        self._encode_inflight = True
                if skip:
                    self._release_payload(payload)
                    continue
                encoded = None
                enc_err = None
                failed_current = False
                try:
                    encoded, _, enc_err = self._encode_and_publish(gen, payload, force_return=False)
                finally:
                    dropped = None
                    with self._frame_cond:
                        self._encode_inflight = False
                        if encoded is None and enc_err is not None and not self._closed and gen == self._gen:
                            self._encode_failed = True
                            failed_current = True
                            dropped = self._pending_raw
                            self._pending_raw = None
                            if self._encode_thread is me:
                                self._encode_thread = None
                        self._frame_cond.notify_all()
                    if dropped is not None:
                        self._release_payload(dropped[1])
                if failed_current:
                    return
        finally:
            with self._frame_cond:
                if self._encode_thread is me:
                    self._encode_thread = None
                self._frame_cond.notify_all()

    def _pump_loop(self):
        me = threading.current_thread()
        try:
            while True:
                with self._frame_cond:
                    if self._closed or self._stream_clients <= 0 or self._encode_failed:
                        if self._pump_thread is me:
                            self._pump_thread = None
                        self._frame_cond.notify_all()
                        return
                    pipeline = self._pipeline_enabled
                if not pipeline:
                    frame_bytes, _, _ = self.render_frame()
                    if frame_bytes is None:
                        return
                    continue
                with self._io_lock:
                    with self._frame_cond:
                        gen = self._gen
                    payload, err = self._render_raw_locked()
                if payload is None:
                    return
                discard = False
                dropped = None
                with self._frame_cond:
                    if self._closed or self._stream_clients <= 0 or self._encode_failed or gen != self._gen:
                        discard = True
                    else:
                        dropped = self._pending_raw
                        self._pending_raw = (gen, payload)
                        self._frame_cond.notify_all()
                if discard:
                    self._release_payload(payload)
                    continue
                if dropped is not None:
                    self._release_payload(dropped[1])
        finally:
            with self._frame_cond:
                if self._pump_thread is me:
                    self._pump_thread = None
                self._frame_cond.notify_all()

    def acquire_stream(self):
        dropped = None
        with self._frame_cond:
            if self._closed or not self.available:
                return False
            first_client = (self._stream_clients == 0)
            self._stream_clients += 1
            pump_alive = self._pump_thread is not None and self._pump_thread.is_alive()
            enc_alive = self._encode_thread is not None and self._encode_thread.is_alive()
            if first_client or self._encode_failed:
                dropped = self._bump_generation_locked(clear_encode_failed=True)
                with self._state_lock:
                    self._delivered_window.clear()
                    self._delivered_last_seq = 0
            if self._pipeline_enabled and not enc_alive:
                self._encode_thread = threading.Thread(
                    target=self._encode_loop,
                    name='pt-stream-encode',
                    daemon=True,
                )
                self._encode_thread.start()
            if not pump_alive:
                self._pump_thread = threading.Thread(
                    target=self._pump_loop,
                    name='pt-stream-pump',
                    daemon=True,
                )
                self._pump_thread.start()
        if dropped is not None:
            self._release_payload(dropped[1])
        return True

    def release_stream(self):
        with self._frame_cond:
            if self._stream_clients > 0:
                self._stream_clients -= 1
            self._frame_cond.notify_all()

    def next_stream_frame(self, last_seq):
        with self._frame_cond:
            while True:
                if self._closed or self._encode_failed:
                    return None
                if (self._latest_frame_seq != last_seq and
                        self._latest_frame_bytes is not None and
                        self._latest_frame_gen == self._gen):
                    return self._latest_frame_seq, self._latest_frame_bytes, self._latest_frame_ctype
                pump_alive = self._pump_thread is not None and self._pump_thread.is_alive()
                enc_alive = self._encode_thread is not None and self._encode_thread.is_alive()
                if not pump_alive and not (enc_alive and (self._encode_inflight or self._pending_raw is not None)):
                    return None
                self._frame_cond.wait(timeout=0.5)

    def next_stream_part(self, last_seq):
        with self._frame_cond:
            while True:
                if self._closed or self._encode_failed:
                    return None
                if (self._latest_frame_seq != last_seq and
                        self._latest_frame_part is not None and
                        self._latest_frame_gen == self._gen):
                    return self._latest_frame_seq, self._latest_frame_part
                pump_alive = self._pump_thread is not None and self._pump_thread.is_alive()
                enc_alive = self._encode_thread is not None and self._encode_thread.is_alive()
                if not pump_alive and not (enc_alive and (self._encode_inflight or self._pending_raw is not None)):
                    return None
                self._frame_cond.wait(timeout=0.5)

    def stats(self):
        with self._state_lock:
            window = list(self._window)
            delivered_window = list(self._delivered_window)
            frames_rendered = self._frames_rendered
            last_error = self._last_error
            preset = self._preset
            spp = self._spp
            denoise = self._denoise
            proc_alive = self._proc_running
            shm_used = self._shm_used
        if proc_alive and self._io_lock.acquire(blocking=False):
            try:
                proc = self._proc
                proc_alive = proc is not None and proc.poll() is None
                if not proc_alive:
                    with self._state_lock:
                        self._proc_running = False
                        self._shm_used = False
                        shm_used = False
            finally:
                self._io_lock.release()
        with self._frame_cond:
            stream_clients = self._stream_clients

        if window:
            n = len(window)
            render_ms = sum(s[1] for s in window) / n
            svgf_ms = sum(s[2] for s in window) / n
            cpp_total_ms = sum(s[3] for s in window) / n
            encode_ms = sum(s[4] for s in window) / n
            pose_to_display_ms = sum(s[5] for s in window) / n
            avg_frame_kb = (sum(s[6] for s in window) / n) / 1024.0
            ipc_wait_ms = sum(s[7] for s in window) / n
            e2e_sorted = sorted(s[5] for s in window)
            enc_sorted = sorted(s[4] for s in window)
            p50_e2e_ms = _percentile(e2e_sorted, 0.50)
            p95_e2e_ms = _percentile(e2e_sorted, 0.95)
            p95_encode_ms = _percentile(enc_sorted, 0.95)
            compute_ms = render_ms + svgf_ms
            if compute_ms <= 0.01:
                compute_ms = cpp_total_ms
            render_fps = (1000.0 / compute_ms) if compute_ms > 0.01 else 0.0
            if n >= 2:
                span = window[-1][0] - window[0][0]
                pump_fps = (n - 1) / span if span > 1e-6 else 0.0
            else:
                pump_fps = 1000.0 / window[0][5] if window[0][5] > 0.01 else 0.0
        else:
            render_ms = svgf_ms = cpp_total_ms = encode_ms = pose_to_display_ms = avg_frame_kb = 0.0
            ipc_wait_ms = p95_encode_ms = 0.0
            p50_e2e_ms = p95_e2e_ms = render_fps = pump_fps = 0.0

        if stream_clients > 0 and len(delivered_window) >= 2:
            d_span = delivered_window[-1] - delivered_window[0]
            delivered_fps = (len(delivered_window) - 1) / d_span if d_span > 1e-6 else pump_fps
        else:
            delivered_fps = pump_fps

        info = self._build_info
        return {
            'available': self.available,
            'active': bool(proc_alive or stream_clients > 0),
            'default_engine': self._default_engine,
            'strict_pt': self._strict_pt,
            'backend': info.get('backend', 'unknown'),
            'openmp': info.get('openmp'),
            'cuda_arch': info.get('cuda_arch', 'unknown'),
            'cuda_min_blocks': info.get('cuda_min_blocks', 0),
            'fast_math': info.get('fast_math'),
            'scene': info.get('scene', 'unknown'),
            'table_mode': info.get('table_mode', 'pocketed' if info.get('ball_scale', 1.0) == 1.0 else 'box'),
            'ball_scale': info.get('ball_scale', 1.0),
            'glass_slots': info.get('glass_slots', [6, 9]),
            'preset': preset,
            'denoise': denoise,
            'bvh': self._bvh,
            'width': self._width,
            'height': self._height,
            'spp': spp,
            'pt_env': dict(self._extra_env),
            'git_sha': self._git_sha,
            'git_dirty': self._git_dirty,
            'encoding': 'jpeg' if _PILImage is not None else 'bmp',
            'avg_frame_kb': round(_finite_float(avg_frame_kb), 1),
            'stream_clients': stream_clients,
            'frames_rendered': frames_rendered,
            'fps': round(_finite_float(delivered_fps), 2),
            'render_fps': round(_finite_float(render_fps), 2),
            'delivered_fps': round(_finite_float(delivered_fps), 2),
            'render_ms': round(_finite_float(render_ms), 2),
            'svgf_ms': round(_finite_float(svgf_ms), 2),
            'cpp_total_ms': round(_finite_float(cpp_total_ms), 2),
            'ipc_wait_ms': round(_finite_float(ipc_wait_ms), 2),
            'encode_ms': round(_finite_float(encode_ms), 2),
            'p95_encode_ms': round(_finite_float(p95_encode_ms), 2),
            'shm_active': bool(shm_used and proc_alive),
            'pose_to_display_ms': round(_finite_float(pose_to_display_ms), 2),
            'p50_e2e_ms': round(_finite_float(p50_e2e_ms), 2),
            'p95_e2e_ms': round(_finite_float(p95_e2e_ms), 2),
            'last_error': last_error,
        }

    def close(self):
        with self._frame_cond:
            self._closed = True
            self._stream_clients = 0
            dropped = self._bump_generation_locked()
            pump = self._pump_thread
            enc = self._encode_thread
            self._frame_cond.notify_all()
        if dropped is not None:
            self._release_payload(dropped[1])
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
        with self._frame_cond:
            self._frame_cond.notify_all()
        if pump is not None and pump.is_alive():
            pump.join(timeout=1.0)
        if enc is not None and enc.is_alive():
            enc.join(timeout=1.0)
        with self._frame_cond:
            residual = self._pending_raw
            self._pending_raw = None
        if residual is not None:
            try:
                self._release_payload(residual[1])
            except BufferError:
                pass
        self._retry_deferred_releases()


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
                    item = worker.next_stream_part(last_seq)
                    if item is None:
                        return
                    last_seq, part = item
                    self.wfile.write(part)
                    self.wfile.flush()
                    worker.record_stream_delivery(last_seq)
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
                 pt_height=PT_DEFAULT_HEIGHT, pt_spp=PT_DEFAULT_SPP, pt_preset=None,
                 pt_bvh='scan', pt_denoise=True, pt_env=None, engine='auto',
                 ball_scale=None, table_mode='auto', build_info=None):
        if engine not in PT_ENGINE_MODES:
            raise ValueError(f'engine must be one of {list(PT_ENGINE_MODES)}')
        resolved_pt = discover_pt_bin(pt_bin)
        if engine == 'pt' and not resolved_pt:
            raise RuntimeError('strict --engine pt requested, but path-trace binary is unavailable')
        probed_info = dict(build_info) if isinstance(build_info, dict) else probe_pt_build_info(resolved_pt)
        if ball_scale is None:
            if simulation is not None and hasattr(simulation, 'ball_scale'):
                ball_scale = simulation.ball_scale
            else:
                raw_scale = probed_info.get('ball_scale', 1.0)
                ball_scale = float(raw_scale) if isinstance(raw_scale, (int, float)) and 0.5 <= float(raw_scale) <= 2.0 else 1.0
        if table_mode == 'auto':
            if simulation is not None and hasattr(simulation, 'table_mode'):
                table_mode = simulation.table_mode
            elif probed_info.get('table_mode') in ('pocketed', 'box'):
                table_mode = probed_info['table_mode']
        default_engine = 'pathtrace' if (engine == 'pt' or (engine == 'auto' and resolved_pt)) else 'webgl'
        root = Path(__file__).resolve().parent
        self.assets = {
            '/': ('text/html; charset=utf-8', (root / 'live.html').read_bytes()),
            '/live.js': ('text/javascript; charset=utf-8', (root / 'live.js').read_bytes()),
            '/geometry': ('application/json', json_bytes(geometry(ball_scale=ball_scale, table_mode=table_mode))),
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
        self.last_physics_error = None
        with self.sim_lock:
            snapshot = dict(initial_snapshot)
            snapshot.setdefault('speed', self.speed)
            self._publish_locked(snapshot)
        self.pt_worker = PathTraceWorker(
            pose_provider=self.snapshot_for_pt,
            pt_bin=resolved_pt if resolved_pt else None,
            width=pt_width,
            height=pt_height,
            spp=pt_spp,
            preset=pt_preset,
            bvh=pt_bvh,
            denoise=pt_denoise,
            extra_env=pt_env,
            build_info=probed_info,
            default_engine=default_engine,
            strict_pt=(engine == 'pt'),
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
                if self.last_physics_error:
                    snap['physics_error'] = self.last_physics_error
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

        if action == 'set_pt_denoise':
            denoise = payload.get('denoise')
            if not isinstance(denoise, bool):
                return 400, {'ok': False, 'error': 'denoise must be a boolean'}
            pt_info = self.pt_worker.set_denoise(denoise)
            return 200, {
                'ok': True,
                'action': action,
                'denoise': denoise,
                'pt': pt_info,
                'server_id': self.server_id,
            }

        if action == 'set_renderer':
            renderer = payload.get('renderer')
            if renderer not in ('webgl', 'pathtrace'):
                return 400, {'ok': False, 'error': 'renderer must be webgl or pathtrace'}
            if renderer == 'webgl' and self.pt_worker._strict_pt:
                return 403, {
                    'ok': False,
                    'error': 'webgl raster preview is disabled under strict --engine pt',
                    'pt': self.pt_worker.stats(),
                }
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
            try:
                for _ in range(steps):
                    simulation.advance(PHYSICS_STEP)
                if steps > 0:
                    server.last_physics_error = None
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                simulation.paused = True
                sim_budget = 0.0
                server.last_physics_error = str(exc)
                snap = simulation.snapshot()
                snap['speed'] = speed
                snap['physics_error'] = str(exc)
                server._publish_locked(snap)
                continue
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
    parser.add_argument('--engine', default='auto', choices=PT_ENGINE_MODES,
                        help='默认渲染引擎：auto（检测到 PT 二进制时默认真路径追踪）、pt（强制真路径追踪，缺失即报错退出）、webgl（光栅混合预览）')
    parser.add_argument('--pt-bin', default=None,
                        help='C++ 实时路径追踪可执行文件路径（默认自动检测 ./render_live 或 /tmp/render_live）')
    parser.add_argument('--pt-preset', default=None, choices=tuple(PT_PRESETS),
                        help='路径追踪默认画质预设：fast / balanced / hq')
    parser.add_argument('--pt-bvh', default='scan', choices=PT_BVH_MODES,
                        help='球体求交遍历方式：scan（默认基准）或 sah（H100 L04 SAH BVH）')
    parser.add_argument('--pt-denoise', default='on', choices=('on', 'off'),
                        help='路径追踪降噪初始状态：on（Wave-10 SVGF）或 off（原始 MC 噪点）')
    parser.add_argument('--pt-pca', default='off', choices=('off', 'on'),
                        help='启用在线局部光源 PCA 稀疏台泥重建主路径加速（默认 off）')
    parser.add_argument('--pt-width', type=int, default=PT_DEFAULT_WIDTH,
                        help=f'路径追踪输出宽度（默认 {PT_DEFAULT_WIDTH}）')
    parser.add_argument('--pt-height', type=int, default=PT_DEFAULT_HEIGHT,
                        help=f'路径追踪输出高度（默认 {PT_DEFAULT_HEIGHT}）')
    parser.add_argument('--pt-spp', type=int, default=None,
                        help=f'路径追踪默认每像素采样数（默认由 --pt-preset 决定或 {PT_DEFAULT_SPP}）')
    parser.add_argument('--pt-env', action='append', default=[], metavar='ACG_KEY=VAL',
                        help='[debug] 覆盖路径追踪子进程 ACG_* 环境变量，可重复传入')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('端口必须在 0 到 65535 之间')
    if not math.isfinite(args.shot_interval) or args.shot_interval < PHYSICS_STEP:
        parser.error('击球间隔至少为一个物理步长（1/240 秒）')
    if not math.isfinite(args.replay_duration) or args.replay_duration < PHYSICS_STEP:
        parser.error('循环开球时长至少为一个物理步长（1/240 秒）')
    if args.pt_width <= 0 or args.pt_height <= 0 or args.pt_width > PT_MAX_DIMENSION or args.pt_height > PT_MAX_DIMENSION:
        parser.error(f'路径追踪分辨率宽高必须在 1 到 {PT_MAX_DIMENSION} 之间')
    pt_spp = args.pt_spp
    if pt_spp is None:
        pt_spp = PT_PRESETS[args.pt_preset]['spp'] if args.pt_preset else PT_DEFAULT_SPP
    if pt_spp <= 0 or pt_spp > PT_MAX_SPP:
        parser.error(f'路径追踪 spp 必须在 1 到 {PT_MAX_SPP} 之间')
    try:
        pt_env = parse_pt_env_overrides(args.pt_env)
    except ValueError as exc:
        parser.error(str(exc))
    if args.pt_pca == 'on' and 'ACG_PCA_ONLINE' not in pt_env:
        pt_env['ACG_PCA_ONLINE'] = '1'
        pt_env.setdefault('ACG_NEYMAN', '0')

    pt_bin_arg = _AUTO_PT_BIN if args.pt_bin is None else args.pt_bin
    resolved_pt_bin = discover_pt_bin(pt_bin_arg)
    if args.engine == 'pt' and not resolved_pt_bin:
        print(
            'ERROR: --engine pt requires an executable C++/CUDA path-tracing binary, but none was found.\n'
            'Hint: run `./scripts/run_live_pt.sh mac` (local 15-core CPU) or pass `--pt-bin <path>`.',
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    build_info = probe_pt_build_info(resolved_pt_bin)
    raw_scale = build_info.get('ball_scale', 1.0)
    ball_scale = float(raw_scale) if isinstance(raw_scale, (int, float)) and 0.5 <= float(raw_scale) <= 2.0 else 1.0
    table_mode = build_info.get('table_mode', 'auto')
    if table_mode not in ('auto', 'pocketed', 'box'):
        table_mode = 'auto'

    sim_mode = CLI_MODE_MAP[args.mode]
    simulation = Simulation(
        seed=args.seed,
        shot_interval=args.shot_interval,
        mode=sim_mode,
        replay_duration=args.replay_duration,
        ball_scale=ball_scale,
        table_mode=table_mode,
    )
    with LiveServer(
        (args.host, args.port),
        simulation.snapshot(),
        simulation=simulation,
        pt_bin=resolved_pt_bin if resolved_pt_bin else None,
        pt_width=args.pt_width,
        pt_height=args.pt_height,
        pt_spp=pt_spp,
        pt_preset=args.pt_preset,
        pt_bvh=args.pt_bvh,
        pt_denoise=(args.pt_denoise == 'on'),
        pt_env=pt_env,
        engine=args.engine,
        ball_scale=ball_scale,
        table_mode=table_mode,
        build_info=build_info,
    ) as server:
        listener = threading.Thread(target=server.serve_forever, name='live-http', daemon=True)
        try:
            listener.start()
            host, port = server.server_address
            pt_status = server.pt_worker._pt_bin or 'unavailable'
            backend = build_info.get('backend', 'unknown')
            scene = build_info.get('scene', 'canonical')
            if resolved_pt_bin and _PILImage is None:
                print(
                    '[live_server] WARNING: Pillow (PIL) is not installed; streaming uncompressed BMP '
                    '(~2.7 MB/frame at 720p). Install pillow or run via ./scripts/run_live_pt.sh for ~140 KB JPEG.',
                    file=sys.stderr,
                    flush=True,
                )
            print(
                f'Serving http://{host}:{port} '
                f'(engine={args.engine}, mode={args.mode}, backend={backend}, scene={scene}, '
                f'ball_scale={ball_scale:.2f}, preset={server.pt_worker.preset}, '
                f'denoise={args.pt_denoise}, bvh={args.pt_bvh}, enc={server.pt_worker.stats()["encoding"]}, '
                f'pt={pt_status})',
                flush=True,
            )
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

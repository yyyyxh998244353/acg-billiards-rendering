#!/usr/bin/env python3
"""H100 (sm_90) trainer, verifier, and binary weight exporter for kpcn_sm90.cuh.

Architecture (exact 1:1 match with acg_kpcn in kpcn_sm90.cuh):
  - Input (C_in = 16):
      [irrad_r, irrad_g, irrad_b, var_luma, prev_r, prev_g, prev_b, hist_len_norm,
       direct_r, direct_g, direct_b, nx, ny, nz, depth_norm, wake_flag]
  - Layer 1: 3x3 depthwise (16, replicate pad, bias=False) + 1x1 pointwise (16 -> 32) + ReLU
  - Layer 2: 3x3 depthwise (32, replicate pad, bias=False) + 1x1 pointwise (32 -> 32) + skip + ReLU
  - Layer 3: 1x1 pointwise (32 -> 16) -> softmax(0..4)=w_h, softmax(5..9)=w_v,
             0.05 + 0.95*sigmoid(10)=alpha (channels 11..15 zero padding)
  - Apply Pass: mesh-masked 5-tap H + mesh-masked 5-tap V (renormalized) + temporal blend
                strictly on active static pixels (!is_glass && 0 <= mesh_id < 100);
                glass, miss/background, and balls bypassed 100% untouched.

Binary format ("KPCN1\\0\\0\\0", 40-byte little-endian header + contiguous payload):
  Header: magic[8], version(u32=1), dtype(u32: 0=fp32, 1=fp16), c_in(16), c_hid(32),
          c_out(16), k_spatial(5), flags(0), checksum(u32 FNV-1a of payload)
  Payload: dw1_w[16,9], pw1_w[32,16], pw1_b[32](f32),
           dw2_w[32,9], pw2_w[32,32], pw2_b[32](f32),
           pw3_w[16,32], pw3_b[16](f32)

Examples:
  # Train on multi-frame .npz dumps (2-spp SVGF + 4096-spp GT) on H100:
  python3 scripts/train_kpcn_h100.py --data-dir /path/to/kpcn_dataset \\
      --out kpcn_weights_sm90.bin --epochs 80 --batch-size 8 --amp

  # Train on paired 2-spp SVGF / 4096-spp GT .pfm/.ppm/.npz directories:
  python3 scripts/train_kpcn_h100.py --input-dir /path/to/2spp_svgf \\
      --gt-dir /path/to/4096spp_gt --out kpcn_weights_sm90.bin

  # Smoke-test training + forward agreement verification on synthetic moving-shadow clips:
  python3 scripts/train_kpcn_h100.py --synthetic --epochs 5 --out /tmp/kpcn_smoke.bin

  # Export or inspect the analytic default/identity binary without PyTorch:
  python3 scripts/train_kpcn_h100.py --export-default /tmp/kpcn_default.bin
  python3 scripts/train_kpcn_h100.py --inspect-bin /tmp/kpcn_default.bin
"""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---- Binary format & architecture constants (must match kpcn_sm90.cuh) ----

MAGIC = b"KPCN1\x00\x00\x00"
MAGIC_V2 = b"KPCN2\x00\x00\x00"
HEADER_FMT = "<8s8I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 40

FORMAT_VERSION = 1
FORMAT_VERSION_V2 = 2
DTYPE_FP32 = 0
DTYPE_FP16 = 1

C_IN = 16
C_HID = 32
C_OUT = 16
K_SPATIAL = 5
K_RADIUS = 2

C_OUT_V2 = 32
K_SPATIAL_V2 = 3
N_SCALES_V2 = 3
V2_STEPS = (1, 2, 4)

DW1_COUNT = C_IN * 9           # 144
PW1_COUNT = C_HID * C_IN       # 512
DW2_COUNT = C_HID * 9          # 288
PW2_COUNT = C_HID * C_HID      # 1024
PW3_COUNT = C_OUT * C_HID      # 512
PW3_COUNT_V2 = C_OUT_V2 * C_HID  # 1024

ALPHA_MIN = 0.05
ALPHA_SPAN = 0.95

# KPCN2 fixed int8 logit scale (1/16, range [-8.0, +7.9375]) and edge-stop scales
V2_LOGIT_SCALE = 1.0 / 16.0
V2_LOGIT_INV_SCALE = 16.0
V2_BETA_N_SCALE = 32.0
V2_BETA_Z_SCALE = 2.0

# KPCN2 apply guard bitmask constants matching kpcn_sm90.cuh
KPCN2_GUARD_GEOM = 1 << 0
KPCN2_GUARD_CROSS_SCENE = 1 << 1
KPCN2_WRITE_FINAL_VAR = 1 << 2
KPCN2_GUARD_SYM_SIG = 1 << 3
KPCN2_GUARD_RIM_BIDIR = 1 << 4
KPCN2_GUARD_CHROMA = 1 << 5

# Native render.cu ACG_KPCN_DUMP_DIR binary dump magic ('KDMP')
KDMP_MAGIC = 0x4B444D50

# Disocclusion bit constants matching svgf.h
DIS_GEO_UNCOVER = 1 << 0
DIS_WAKE_AREA = 1 << 2
DIS_WAKE_FILL = 1 << 3
DIS_WAKE_EDGE_PEN = 1 << 6
DIS_WAKE_STATIC_STRIP = DIS_GEO_UNCOVER | DIS_WAKE_AREA | DIS_WAKE_FILL
DIS_WAKE_ALL = DIS_GEO_UNCOVER | DIS_WAKE_AREA | DIS_WAKE_FILL | DIS_WAKE_EDGE_PEN


def fnv1a_32(data: bytes) -> int:
    """FNV-1a 32-bit checksum matching acg_kpcn::fnv1a_32 bit-for-bit."""
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def _clamp_fp16_scalar(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v < -65504.0:
        return -65504.0
    if v > 65504.0:
        return 65504.0
    return v


def _pack_weights_seq(vals: Sequence[float], as_fp16: bool) -> bytes:
    if as_fp16:
        return struct.pack(f"<{len(vals)}e", *(_clamp_fp16_scalar(float(v)) for v in vals))
    return struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))


def _pack_f32_seq(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))


def build_analytic_weights_dict(identity: bool = False) -> Dict[str, List[float]]:
    """Build exact analytic weights matching acg_kpcn::init_default_weights / init_identity_weights."""
    dw1_w = [0.0] * DW1_COUNT
    pw1_w = [0.0] * PW1_COUNT
    pw1_b = [0.0] * C_HID
    dw2_w = [0.0] * DW2_COUNT
    pw2_w = [0.0] * PW2_COUNT
    pw2_b = [0.0] * C_HID
    pw3_w = [0.0] * PW3_COUNT
    pw3_b = [0.0] * C_OUT

    for c in range(C_IN):
        dw1_w[c * 9 + 4] = 1.0

    if identity:
        id_logits = (-12.0, -12.0, 0.0, -12.0, -12.0)
        for k in range(5):
            pw3_b[k] = id_logits[k]
            pw3_b[5 + k] = id_logits[k]
        pw3_b[10] = 12.0
    else:
        v_k = (0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625)
        for k in range(9):
            dw1_w[3 * 9 + k] = v_k[k]
        pw1_w[0 * C_IN + 3] = 1.0
        pw1_w[1 * C_IN + 15] = 1.0
        pw1_w[2 * C_IN + 7] = 1.0
        base_logits = (-5.0, -3.0, 0.0, -3.0, -5.0)
        for k in range(5):
            pw3_b[k] = base_logits[k]
            pw3_b[5 + k] = base_logits[k]
        for out_ch, val in (
            (0, 1.2), (1, 1.8), (3, 1.8), (4, 1.2),
            (5, 1.2), (6, 1.8), (8, 1.8), (9, 1.2),
        ):
            pw3_w[out_ch * C_HID + 0] = val
        pw3_b[10] = 1.5
        pw3_w[10 * C_HID + 1] = 4.0
        pw3_w[10 * C_HID + 2] = -0.8

    return {
        "dw1_w": dw1_w,
        "pw1_w": pw1_w,
        "pw1_b": pw1_b,
        "dw2_w": dw2_w,
        "pw2_w": pw2_w,
        "pw2_b": pw2_b,
        "pw3_w": pw3_w,
        "pw3_b": pw3_b,
    }


def write_kpcn_bin(weights: Dict[str, Sequence[float]], out_path: Path, as_fp16: bool = True) -> int:
    """Serialize weights dict into exact KPCN1 binary format matching kpcn_sm90.cuh."""
    expected = (
        ("dw1_w", DW1_COUNT),
        ("pw1_w", PW1_COUNT),
        ("pw1_b", C_HID),
        ("dw2_w", DW2_COUNT),
        ("pw2_w", PW2_COUNT),
        ("pw2_b", C_HID),
        ("pw3_w", PW3_COUNT),
        ("pw3_b", C_OUT),
    )
    for name, count in expected:
        if len(weights[name]) != count:
            raise ValueError(f"{name}: expected {count} values, got {len(weights[name])}")

    # Zero padding rows 11..15 of pw3 defensively.
    pw3_w = list(weights["pw3_w"])
    pw3_b = list(weights["pw3_b"])
    for r in range(11, C_OUT):
        pw3_b[r] = 0.0
        for c in range(C_HID):
            pw3_w[r * C_HID + c] = 0.0

    payload = b"".join([
        _pack_weights_seq(weights["dw1_w"], as_fp16),
        _pack_weights_seq(weights["pw1_w"], as_fp16),
        _pack_f32_seq(weights["pw1_b"]),
        _pack_weights_seq(weights["dw2_w"], as_fp16),
        _pack_weights_seq(weights["pw2_w"], as_fp16),
        _pack_f32_seq(weights["pw2_b"]),
        _pack_weights_seq(pw3_w, as_fp16),
        _pack_f32_seq(pw3_b),
    ])
    checksum = fnv1a_32(payload)
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        FORMAT_VERSION,
        DTYPE_FP16 if as_fp16 else DTYPE_FP32,
        C_IN,
        C_HID,
        C_OUT,
        K_SPATIAL,
        0,
        checksum,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)
    return len(header) + len(payload)


def _softplus_inv_scalar(y: float) -> float:
    yc = max(float(y), 1.0e-6)
    if yc > 20.0:
        return yc
    return math.log(math.expm1(yc))


def build_analytic_v2_svgf_weights_dict() -> Dict[str, List[float]]:
    """Build exact epoch-0 SVGF 3-level 3x3 weights matching acg_kpcn::init_kpcn2_svgf_default_weights."""
    dw1_w = [0.0] * DW1_COUNT
    pw1_w = [0.0] * PW1_COUNT
    pw1_b = [0.0] * C_HID
    dw2_w = [0.0] * DW2_COUNT
    pw2_w = [0.0] * PW2_COUNT
    pw2_b = [0.0] * C_HID
    pw3_w = [0.0] * PW3_COUNT_V2
    pw3_b = [0.0] * C_OUT_V2

    for c in range(C_IN):
        dw1_w[c * 9 + 4] = 1.0

    k3x3 = (
        1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0,
        2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0,
        1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0,
    )
    bl_init = _softplus_inv_scalar(0.25)
    for s in range(N_SCALES_V2):
        base = s * 10
        for k in range(9):
            pw3_b[base + k] = math.log(k3x3[k])
        pw3_b[base + 9] = bl_init
    pw3_b[30] = _softplus_inv_scalar(128.0 / V2_BETA_N_SCALE)
    pw3_b[31] = _softplus_inv_scalar(1.0 / V2_BETA_Z_SCALE)

    return {
        "dw1_w": dw1_w,
        "pw1_w": pw1_w,
        "pw1_b": pw1_b,
        "dw2_w": dw2_w,
        "pw2_w": pw2_w,
        "pw2_b": pw2_b,
        "pw3_w": pw3_w,
        "pw3_b": pw3_b,
    }


def write_kpcn2_bin(weights: Dict[str, Sequence[float]], out_path: Path, as_fp16: bool = True) -> int:
    """Serialize KPCN2 weights dict into exact KPCN2 binary format matching kpcn_sm90.cuh."""
    expected = (
        ("dw1_w", DW1_COUNT),
        ("pw1_w", PW1_COUNT),
        ("pw1_b", C_HID),
        ("dw2_w", DW2_COUNT),
        ("pw2_w", PW2_COUNT),
        ("pw2_b", C_HID),
        ("pw3_w", PW3_COUNT_V2),
        ("pw3_b", C_OUT_V2),
    )
    for name, count in expected:
        if len(weights[name]) != count:
            raise ValueError(f"{name}: expected {count} values, got {len(weights[name])}")

    payload = b"".join([
        _pack_weights_seq(weights["dw1_w"], as_fp16),
        _pack_weights_seq(weights["pw1_w"], as_fp16),
        _pack_f32_seq(weights["pw1_b"]),
        _pack_weights_seq(weights["dw2_w"], as_fp16),
        _pack_weights_seq(weights["pw2_w"], as_fp16),
        _pack_f32_seq(weights["pw2_b"]),
        _pack_weights_seq(weights["pw3_w"], as_fp16),
        _pack_f32_seq(weights["pw3_b"]),
    ])
    checksum = fnv1a_32(payload)
    header = struct.pack(
        HEADER_FMT,
        MAGIC_V2,
        FORMAT_VERSION_V2,
        DTYPE_FP16 if as_fp16 else DTYPE_FP32,
        C_IN,
        C_HID,
        C_OUT_V2,
        K_SPATIAL_V2,
        N_SCALES_V2,
        checksum,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)
    return len(header) + len(payload)


def read_kpcn_bin(path: Path) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    """Read & validate a KPCN1 or KPCN2 binary file (pure stdlib, zero external deps)."""
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"truncated KPCN header in {path} ({len(raw)} bytes)")
    magic, ver, dtype, c_in, c_hid, c_out, k_sp, flags, checksum = struct.unpack(
        HEADER_FMT, raw[:HEADER_SIZE]
    )
    if magic == MAGIC:
        arch = "v1"
        if ver != FORMAT_VERSION:
            raise ValueError(f"unsupported KPCN1 version {ver}")
        if (c_in, c_hid, c_out, k_sp) != (C_IN, C_HID, C_OUT, K_SPATIAL):
            raise ValueError(f"KPCN1 shape mismatch: got {(c_in, c_hid, c_out, k_sp)}")
        pw3_count = PW3_COUNT
        c_out_exp = C_OUT
        n_scales = 1
    elif magic == MAGIC_V2:
        arch = "v2"
        if ver != FORMAT_VERSION_V2:
            raise ValueError(f"unsupported KPCN2 version {ver}")
        if (c_in, c_hid, c_out, k_sp) != (C_IN, C_HID, C_OUT_V2, K_SPATIAL_V2) or flags not in (0, N_SCALES_V2):
            raise ValueError(f"KPCN2 shape mismatch: got {(c_in, c_hid, c_out, k_sp, flags)}")
        pw3_count = PW3_COUNT_V2
        c_out_exp = C_OUT_V2
        n_scales = N_SCALES_V2
    else:
        raise ValueError(f"invalid magic {magic!r} (expected {MAGIC!r} or {MAGIC_V2!r})")

    if dtype not in (DTYPE_FP32, DTYPE_FP16):
        raise ValueError(f"unsupported dtype {dtype}")

    payload = raw[HEADER_SIZE:]
    w_elem_bytes = 2 if dtype == DTYPE_FP16 else 4
    expected_payload = (
        (DW1_COUNT + PW1_COUNT + DW2_COUNT + PW2_COUNT + pw3_count) * w_elem_bytes
        + (C_HID + C_HID + c_out_exp) * 4
    )
    if len(payload) != expected_payload:
        raise ValueError(
            f"payload size mismatch: got {len(payload)} bytes, expected {expected_payload}"
        )
    if checksum != 0:
        actual = fnv1a_32(payload)
        if actual != checksum:
            raise ValueError(f"FNV-1a checksum mismatch: header=0x{checksum:08x}, actual=0x{actual:08x}")

    w_code = "e" if dtype == DTYPE_FP16 else "f"
    off = 0

    def take_w(count: int) -> List[float]:
        nonlocal off
        nb = count * w_elem_bytes
        vals = list(struct.unpack(f"<{count}{w_code}", payload[off : off + nb]))
        off += nb
        return vals

    def take_f32(count: int) -> List[float]:
        nonlocal off
        nb = count * 4
        vals = list(struct.unpack(f"<{count}f", payload[off : off + nb]))
        off += nb
        return vals

    weights = {
        "dw1_w": take_w(DW1_COUNT),
        "pw1_w": take_w(PW1_COUNT),
        "pw1_b": take_f32(C_HID),
        "dw2_w": take_w(DW2_COUNT),
        "pw2_w": take_w(PW2_COUNT),
        "pw2_b": take_f32(C_HID),
        "pw3_w": take_w(pw3_count),
        "pw3_b": take_f32(c_out_exp),
    }
    meta = {
        "arch": arch,
        "magic": magic.rstrip(b"\x00").decode("ascii"),
        "version": ver,
        "dtype": "fp16" if dtype == DTYPE_FP16 else "fp32",
        "c_in": c_in,
        "c_hid": c_hid,
        "c_out": c_out,
        "k_spatial": k_sp,
        "n_scales": n_scales,
        "flags": flags,
        "checksum": checksum,
        "file_bytes": len(raw),
    }
    return meta, weights


# ---- Optional NumPy / PyTorch imports (checked cleanly at runtime) ----

def _require_numpy():
    try:
        import numpy as np  # type: ignore
        return np
    except ImportError as exc:
        raise SystemExit(
            "ERROR: numpy is required for dataset loading / training. "
            "Install numpy & PyTorch on the H100 node (or use --export-default / --inspect-bin)."
        ) from exc


def _require_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore
        return torch, nn, F
    except ImportError as exc:
        raise SystemExit(
            "ERROR: PyTorch is required for KPCN training. "
            "Run this script in the H100 PyTorch environment (e.g., module load / venv with torch+cuda)."
        ) from exc


# ---- Zero-dependency PFM & PPM P6 image readers (for raw render.cu dumps) ----

def read_pfm(path: Path):
    np = _require_numpy()
    with path.open("rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"unsupported PFM header {header!r} in {path}")
        dims = f.readline().decode("ascii").strip()
        while dims.startswith("#"):
            dims = f.readline().decode("ascii").strip()
        w, h = map(int, dims.split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        ch = 3 if header == "PF" else 1
        data = np.frombuffer(f.read(), dtype=f"{endian}f4")
        arr = data.reshape(h, w, ch) if ch == 3 else data.reshape(h, w)
        # PFM rows are bottom-to-top.
        return np.ascontiguousarray(arr[::-1], dtype=np.float32)


def read_ppm_srgb_to_linear(path: Path):
    np = _require_numpy()
    with path.open("rb") as f:
        magic = f.readline().strip()
        if magic != b"P6":
            raise ValueError(f"unsupported PPM magic {magic!r} in {path}")
        tokens: List[bytes] = []
        while len(tokens) < 3:
            line = f.readline()
            if not line:
                break
            line = line.split(b"#", 1)[0]
            tokens.extend(line.split())
        w, h, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
        raw = np.frombuffer(f.read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
    s = raw.astype(np.float32) / float(maxval)
    # Invert sRGB -> Reinhard display [0, 1) -> approximate linear HDR.
    t = np.where(s <= 0.04045, s / 12.92, np.power(np.clip((s + 0.055) / 1.055, 0.0, 1.0), 2.4))
    t = np.clip(t, 0.0, 0.999)
    return (t / (1.0 - t)).astype(np.float32)


def load_image_any(path: Path):
    np = _require_numpy()
    suf = path.suffix.lower()
    if suf == ".npy":
        return np.load(path).astype(np.float32)
    if suf == ".pfm":
        return read_pfm(path)
    if suf == ".ppm":
        return read_ppm_srgb_to_linear(path)
    if suf == ".npz":
        z = np.load(path)
        for key in ("irrad", "gt_irrad", "linear_rgb", "rgb", "gt_rgb"):
            if key in z:
                return z[key].astype(np.float32)
        return z[list(z.keys())[0]].astype(np.float32)
    raise ValueError(f"unsupported image format: {path}")


# ---- Dataset containers & synthetic billiard sequence generator ----

def _parse_npz_dict(z: Dict[str, Any], src_label: str, gt_override=None) -> Dict[str, Any]:
    """Normalize an .npz mapping into a canonical frame dict matching kpcn_sm90.cuh."""
    np = _require_numpy()
    irrad = z["irrad"].astype(np.float32)
    h, w, _ = irrad.shape

    def opt(name: str, default):
        return z[name] if name in z else default

    mesh_id = opt("mesh_id", np.zeros((h, w), dtype=np.int16)).astype(np.int16)
    is_glass = opt("is_glass", np.zeros((h, w), dtype=np.uint8)).astype(np.uint8)
    albedo = opt("albedo", np.ones((h, w, 3), dtype=np.float32)).astype(np.float32)
    demodulate = opt("demodulate", np.ones((h, w), dtype=np.uint8)).astype(np.uint8)
    direct_rgb = opt("direct_rgb", np.zeros((h, w, 3), dtype=np.float32)).astype(np.float32)
    additive_rgb = opt("additive_rgb", np.zeros((h, w, 3), dtype=np.float32)).astype(np.float32)
    var_luma = opt("var_luma", np.zeros((h, w), dtype=np.float32)).astype(np.float32)
    hist_len = opt("hist_len", np.full((h, w), 16.0, dtype=np.float32)).astype(np.float32)
    if "normal" in z:
        normal = z["normal"].astype(np.float32)
    else:
        nx = opt("nx", np.zeros((h, w), dtype=np.float32))
        ny = opt("ny", np.ones((h, w), dtype=np.float32))
        nz = opt("nz", np.zeros((h, w), dtype=np.float32))
        normal = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    depth = opt("depth", np.full((h, w), 2.5, dtype=np.float32)).astype(np.float32)
    if "disocclude" in z:
        dis = z["disocclude"].astype(np.uint8)
        wake_flag = ((dis & DIS_WAKE_ALL) != 0).astype(np.float32)
        geo_uncover = ((dis & DIS_GEO_UNCOVER) != 0).astype(np.uint8)
        dis_strip = (dis & DIS_WAKE_STATIC_STRIP) != 0
    else:
        wake_flag = opt("wake_flag", np.zeros((h, w), dtype=np.float32)).astype(np.float32)
        geo_uncover = opt("geo_uncover", np.zeros((h, w), dtype=np.uint8)).astype(np.uint8)
        dis_strip = (geo_uncover != 0) | (wake_flag > 0.5)

    if "static_safe" in z:
        static_safe = ((z["static_safe"].astype(np.uint8) != 0) & (~dis_strip)).astype(np.uint8)
    else:
        static_safe = (
            (~dis_strip) & (is_glass == 0) & (mesh_id >= 0) & (mesh_id < 29) & (hist_len >= 4.0)
        ).astype(np.uint8)

    albedo_eff = np.where(demodulate[..., None] > 0, albedo, np.ones_like(albedo))
    if gt_override is not None:
        gt_irrad = gt_override.astype(np.float32)
        gt_rgb = (gt_irrad * albedo_eff + direct_rgb + additive_rgb).astype(np.float32)
    elif "gt_irrad" in z:
        gt_irrad = z["gt_irrad"].astype(np.float32)
        gt_rgb = (
            z["gt_rgb"].astype(np.float32)
            if "gt_rgb" in z
            else (gt_irrad * albedo_eff + direct_rgb + additive_rgb).astype(np.float32)
        )
    elif "gt_rgb" in z:
        gt_rgb = z["gt_rgb"].astype(np.float32)
        rem = np.maximum(gt_rgb - direct_rgb - additive_rgb, 0.0)
        safe_alb = np.where(albedo > 1e-4, albedo, 1.0)
        gt_irrad = np.where((demodulate[..., None] > 0) & (albedo > 1e-4), rem / safe_alb, rem)
    else:
        raise ValueError(f"{src_label} missing gt_irrad / gt_rgb target")

    return {
        "irrad": irrad,
        "gt_irrad": gt_irrad,
        "gt_rgb": gt_rgb,
        "mesh_id": mesh_id,
        "is_glass": is_glass,
        "albedo": albedo,
        "demodulate": demodulate,
        "direct_rgb": direct_rgb,
        "additive_rgb": additive_rgb,
        "var_luma": var_luma,
        "hist_len": hist_len,
        "normal": normal,
        "depth": depth,
        "wake_flag": wake_flag,
        "geo_uncover": geo_uncover,
        "static_safe": static_safe,
    }


def load_npz_frame(path: Path) -> Dict[str, Any]:
    """Load one frame dict from an .npz dump produced by render.cu / offline exporter."""
    np = _require_numpy()
    with np.load(path) as z:
        return _parse_npz_dict(dict(z), str(path))


def load_kdmp_frame(path: Path, gt_path: Optional[Path] = None) -> Dict[str, Any]:
    """Native loader for render.cu ACG_KPCN_DUMP_DIR binary dumps (magic 0x4B444D50 'KDMP')."""
    np = _require_numpy()
    raw = path.read_bytes()
    if len(raw) < 16:
        raise ValueError(f"truncated KDMP header in {path} ({len(raw)} bytes)")
    magic, w, h, flags = struct.unpack("<4I", raw[:16])
    if magic != KDMP_MAGIC:
        raise ValueError(f"invalid KDMP magic 0x{magic:08x} in {path} (expected 0x{KDMP_MAGIC:08x})")
    npix = int(w) * int(h)
    base_bytes = 16 + npix * 77
    if len(raw) < base_bytes:
        raise ValueError(f"truncated KDMP payload in {path}: got {len(raw)} bytes, need >= {base_bytes}")

    off = 16

    def take_arr(count: int, dtype, shape):
        nonlocal off
        dt = np.dtype(dtype)
        nb = count * dt.itemsize
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=off).reshape(shape).copy()
        off += nb
        return arr

    irrad = take_arr(3 * npix, "<f4", (h, w, 3))
    var_luma = take_arr(npix, "<f4", (h, w))
    hist_len = take_arr(npix, "<f4", (h, w))
    direct_rgb = take_arr(3 * npix, "<f4", (h, w, 3))
    additive_rgb = take_arr(3 * npix, "<f4", (h, w, 3))
    albedo = take_arr(3 * npix, "<f4", (h, w, 3))
    normal = take_arr(3 * npix, "<f4", (h, w, 3))
    depth = take_arr(npix, "<f4", (h, w))
    mesh_id = take_arr(npix, "<i2", (h, w))
    is_glass = take_arr(npix, np.uint8, (h, w))
    demodulate = take_arr(npix, np.uint8, (h, w))
    disocclude = take_arr(npix, np.uint8, (h, w))

    dis_strip = (disocclude & DIS_WAKE_STATIC_STRIP) != 0
    if ((flags & 1) != 0 or (len(raw) - off) >= npix):
        raw_ss = take_arr(npix, np.uint8, (h, w))
        static_safe = ((raw_ss != 0) & (~dis_strip)).astype(np.uint8)
    else:
        static_safe = (
            (~dis_strip) & (is_glass == 0) & (mesh_id >= 0) & (mesh_id < 29) & (hist_len >= 4.0)
        ).astype(np.uint8)

    wake_flag = ((disocclude & DIS_WAKE_ALL) != 0).astype(np.float32)
    geo_uncover = ((disocclude & DIS_GEO_UNCOVER) != 0).astype(np.uint8)

    if gt_path is None:
        raise ValueError(f"KDMP dump {path} requires a paired GT target (--gt-dir)")
    gt_img = load_image_any(gt_path)
    if gt_img.shape != (h, w, 3):
        raise ValueError(f"GT shape {gt_img.shape} != KDMP shape {(h, w, 3)} for {path.name} / {gt_path.name}")
    gt_rgb = gt_img.astype(np.float32)
    rem = np.maximum(gt_rgb - direct_rgb - additive_rgb, 0.0)
    safe_alb = np.where(albedo > 1e-4, albedo, 1.0)
    gt_irrad = np.where((demodulate[..., None] > 0) & (albedo > 1e-4), rem / safe_alb, rem).astype(np.float32)

    return {
        "irrad": irrad,
        "gt_irrad": gt_irrad,
        "gt_rgb": gt_rgb,
        "mesh_id": mesh_id,
        "is_glass": is_glass,
        "albedo": albedo,
        "demodulate": demodulate,
        "direct_rgb": direct_rgb,
        "additive_rgb": additive_rgb,
        "var_luma": var_luma,
        "hist_len": hist_len,
        "normal": normal,
        "depth": depth,
        "wake_flag": wake_flag,
        "geo_uncover": geo_uncover,
        "static_safe": static_safe,
    }


def _extract_trailing_frame_idx(stem: str) -> Optional[int]:
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def _load_paired_sequence_dir(in_dir: Path, gt_dir: Path) -> List[Dict[str, Any]]:
    np = _require_numpy()
    in_files = sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".bin", ".npz", ".npy", ".pfm", ".ppm")
    )
    if not in_files:
        raise FileNotFoundError(f"no supported input files in {in_dir}")

    gt_exts = (".ppm", ".pfm", ".npy", ".npz")
    gt_files = sorted(
        p for p in gt_dir.iterdir()
        if p.is_file() and p.suffix.lower() in gt_exts
    )
    gt_by_idx: Dict[int, Path] = {}
    for gf in gt_files:
        fidx = _extract_trailing_frame_idx(gf.stem)
        if fidx is not None and fidx not in gt_by_idx:
            gt_by_idx[fidx] = gf

    seq: List[Dict[str, Any]] = []
    dn = in_dir.name.lower()
    is_s1 = 1 if any(tok == "s1" for tok in dn.replace("-", "_").split("_")) else 0
    for inf in in_files:
        gt_candidates = [gt_dir / inf.name] + [
            gt_dir / f"{inf.stem}{ext}" for ext in gt_exts
        ]
        gtf = next((c for c in gt_candidates if c.is_file()), None)
        if gtf is None:
            fidx = _extract_trailing_frame_idx(inf.stem)
            if fidx is not None:
                gtf = gt_by_idx.get(fidx)
        if gtf is None:
            raise FileNotFoundError(f"no matching GT file for {inf.name} in {gt_dir}")

        suf = inf.suffix.lower()
        if suf == ".bin":
            fr = load_kdmp_frame(inf, gtf)
            fr["is_s1_canon"] = is_s1
            seq.append(fr)
        elif suf == ".npz":
            with np.load(inf) as z_in:
                z = dict(z_in)
            if "irrad" not in z:
                z["irrad"] = load_image_any(inf)
            gt_ovr = None if ("gt_irrad" in z or "gt_rgb" in z) else load_image_any(gtf)
            fr = _parse_npz_dict(z, str(inf), gt_override=gt_ovr)
            fr["is_s1_canon"] = is_s1
            seq.append(fr)
        else:
            irrad = load_image_any(inf)
            gt_irrad = load_image_any(gtf)
            h, w, _ = irrad.shape
            luma = 0.2126 * irrad[..., 0] + 0.7152 * irrad[..., 1] + 0.0722 * irrad[..., 2]
            pad = np.pad(luma, 1, mode="edge")
            mean3 = (
                pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
                + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
                + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
            ) / 9.0
            var_luma = np.square(luma - mean3).astype(np.float32)
            seq.append({
                "irrad": irrad,
                "gt_irrad": gt_irrad,
                "gt_rgb": gt_irrad.copy(),
                "mesh_id": np.zeros((h, w), dtype=np.int16),
                "is_glass": np.zeros((h, w), dtype=np.uint8),
                "albedo": np.ones((h, w, 3), dtype=np.float32),
                "demodulate": np.ones((h, w), dtype=np.uint8),
                "direct_rgb": np.zeros((h, w, 3), dtype=np.float32),
                "additive_rgb": np.zeros((h, w, 3), dtype=np.float32),
                "var_luma": var_luma,
                "hist_len": np.full((h, w), 16.0, dtype=np.float32),
                "normal": np.broadcast_to(np.array([0.0, 1.0, 0.0], np.float32), (h, w, 3)).copy(),
                "depth": np.full((h, w), 2.5, dtype=np.float32),
                "wake_flag": np.zeros((h, w), dtype=np.float32),
                "is_s1_canon": is_s1,
                "geo_uncover": np.zeros((h, w), dtype=np.uint8),
                "static_safe": np.ones((h, w), dtype=np.uint8),
            })
    return seq


def load_sequences_from_disk(
    data_dir: Optional[Path],
    input_dir: Optional[Path],
    gt_dir: Optional[Path],
) -> List[List[Dict[str, Any]]]:
    """Load one or more temporal sequences of frame dicts (.npz or native KDMP .bin + GT)."""
    sequences: List[List[Dict[str, Any]]] = []
    if data_dir is not None:
        subdirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
        if subdirs:
            for sd in subdirs:
                files = sorted(sd.glob("*.npz"))
                if files:
                    sequences.append([load_npz_frame(f) for f in files])
        if not sequences:
            files = sorted(data_dir.glob("*.npz"))
            if not files:
                raise FileNotFoundError(f"no .npz frames found under {data_dir}")
            sequences.append([load_npz_frame(f) for f in files])
        return sequences

    if input_dir is not None and gt_dir is not None:
        in_subdirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
        matched_subdirs = [(sd, gt_dir / sd.name) for sd in in_subdirs if (gt_dir / sd.name).is_dir()]
        if matched_subdirs:
            for sd_in, sd_gt in matched_subdirs:
                sequences.append(_load_paired_sequence_dir(sd_in, sd_gt))
            return sequences
        sequences.append(_load_paired_sequence_dir(input_dir, gt_dir))
        return sequences

    raise ValueError("must supply --data-dir, (--input-dir and --gt-dir), or --synthetic")


def generate_synthetic_sequences(
    num_seqs: int = 3,
    frames_per_seq: int = 6,
    height: int = 96,
    width: int = 128,
    seed: int = 42,
) -> List[List[Dict[str, Any]]]:
    """Generate realistic synthetic billiard-table moving-shadow clips for testing."""
    np = _require_numpy()
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    sequences: List[List[Dict[str, Any]]] = []

    for s in range(num_seqs):
        seq: List[Dict[str, Any]] = []
        bx0 = 24.0 + 12.0 * s
        by0 = 28.0 + 10.0 * s
        vx = 4.0 + 1.5 * s
        vy = 2.0 - 0.8 * s
        ball_r = 10.0
        prev_ball_mask = np.zeros((height, width), dtype=bool)

        # Static surfaces: Felt (0), Timber rail (2), Cushion (12), Background (-1),
        # plus emissive EdgeLamp (29), Halo (30), and Lamp (31) bypass pixels.
        static_mid = np.zeros((height, width), dtype=np.int16)
        static_mid[:10, :] = 2
        static_mid[-10:, :] = 2
        static_mid[:, :10] = 12
        static_mid[:4, :4] = -1
        if width >= 12 and height >= 4:
            static_mid[0:2, -6:-4] = 29
            static_mid[0:2, -4:-2] = 30
            static_mid[0:2, -2:] = 31

        # High-frequency micro-weave felt albedo (must never be blurred by KPCN!)
        weave = 0.92 + 0.08 * np.sin(xx * 1.7) * np.cos(yy * 1.9)
        albedo_static = np.ones((height, width, 3), dtype=np.float32)
        albedo_static[static_mid == 0] = np.stack(
            [0.08 * weave, 0.36 * weave, 0.16 * weave], axis=-1
        )[static_mid == 0]
        albedo_static[static_mid == 2] = np.array([0.42, 0.24, 0.11], np.float32)
        albedo_static[static_mid == 12] = np.array([0.07, 0.31, 0.14], np.float32)

        for f in range(frames_per_seq):
            bx = bx0 + vx * f
            by = by0 + vy * f
            dist_ball = np.hypot(xx - bx, yy - by)
            ball_mask = dist_ball <= ball_r
            glass_mask = np.hypot(xx - (width - 28.0), yy - (height - 26.0)) <= 9.0

            mesh_id = static_mid.copy()
            mesh_id[ball_mask] = 103
            mesh_id[glass_mask] = 106
            is_glass = glass_mask.astype(np.uint8)

            # Soft moving ball shadow on felt
            sx, sy = bx + 11.0, by + 7.0
            d_shad = np.hypot(xx - sx, yy - sy)
            shadow = np.clip((d_shad - 6.0) / 14.0, 0.25, 1.0)
            prev_d_shad = np.hypot(xx - (sx - vx), yy - (sy - vy))
            prev_shadow = np.clip((prev_d_shad - 6.0) / 14.0, 0.25, 1.0)
            wake_flag = (np.abs(shadow - prev_shadow) > 0.04).astype(np.float32)
            geo_uncover = (prev_ball_mask & (~ball_mask)).astype(np.uint8)
            wake_flag = np.maximum(wake_flag, geo_uncover.astype(np.float32))
            prev_ball_mask = ball_mask

            base_grad = 0.85 + 0.35 * np.exp(-((xx - width * 0.5) ** 2 + (yy - height * 0.5) ** 2) / 2600.0)
            gt_irrad = np.stack([
                base_grad * shadow * 1.05,
                base_grad * shadow * 1.00,
                base_grad * shadow * 0.92,
            ], axis=-1).astype(np.float32)
            gt_irrad[mesh_id == 2] *= np.array([1.25, 1.10, 0.95], np.float32)
            gt_irrad[mesh_id == 29] = np.array([12.0, 12.0, 12.0], np.float32)
            gt_irrad[mesh_id == 30] = np.array([6.0, 6.0, 6.0], np.float32)
            gt_irrad[mesh_id == 31] = np.array([25.0, 24.0, 22.0], np.float32)
            gt_irrad[mesh_id == 103] = np.array([0.9, 0.15, 0.15], np.float32)
            gt_irrad[mesh_id == 106] = np.array([1.4, 1.5, 1.6], np.float32)
            gt_irrad[mesh_id < 0] = 0.02

            # Spatially varying residual noise (higher in moving shadow wakes)
            sigma = np.where(wake_flag > 0.5, 0.20, 0.06).astype(np.float32)
            noise = rng.normal(0.0, 1.0, size=gt_irrad.shape).astype(np.float32) * sigma[..., None]
            irrad = np.maximum(gt_irrad + noise, 0.0).astype(np.float32)
            # Keep bypass pixels identical so tests can verify exact 0.0 bypass error
            bypass = ball_mask | glass_mask | (mesh_id < 0) | (mesh_id >= 29)
            irrad[bypass] = gt_irrad[bypass]

            normal = np.broadcast_to(np.array([0.0, 1.0, 0.0], np.float32), (height, width, 3)).copy()
            normal[mesh_id == 12] = np.array([0.7, 0.714, 0.0], np.float32)
            depth = np.where(mesh_id == 2, 2.1, 2.6 + 0.002 * yy).astype(np.float32)
            hist_len = np.where(wake_flag > 0.5, 2.0, 28.0).astype(np.float32)
            demodulate = ((mesh_id >= 0) & (mesh_id < 29)).astype(np.uint8)
            albedo = albedo_static.copy()
            direct_rgb = (0.35 * gt_irrad * np.where(demodulate[..., None] > 0, albedo, 1.0)).astype(np.float32)
            additive_rgb = np.zeros_like(gt_irrad)
            static_safe = ((wake_flag < 0.5) & (geo_uncover == 0) & (~bypass)).astype(np.uint8)
            gt_rgb = (gt_irrad * np.where(demodulate[..., None] > 0, albedo, 1.0) + direct_rgb + additive_rgb).astype(np.float32)

            seq.append({
                "irrad": irrad,
                "gt_irrad": gt_irrad,
                "gt_rgb": gt_rgb,
                "mesh_id": mesh_id,
                "is_glass": is_glass,
                "albedo": albedo,
                "demodulate": demodulate,
                "direct_rgb": direct_rgb,
                "additive_rgb": additive_rgb,
                "var_luma": (sigma * sigma).astype(np.float32),
                "hist_len": hist_len,
                "normal": normal,
                "depth": depth,
                "wake_flag": wake_flag,
                "geo_uncover": geo_uncover,
                "static_safe": static_safe,
            })
        sequences.append(seq)
    return sequences


# ---- PyTorch 16 -> 32 -> 32 -> 16 Separable KPCN model & losses ----

def build_torch_components():
    torch, nn, F = _require_torch()

    def log1p_safe(x):
        return torch.log1p(torch.nan_to_num(x, nan=0.0, posinf=1000.0, neginf=0.0).clamp(0.0, 1000.0))

    def build_input_features(
        irrad,
        var_luma,
        prev_kpcn,
        hist_len,
        direct_rgb,
        normal,
        depth,
        wake_flag,
        active_mask,
        prev_valid_mask,
    ):
        """Construct exact 16-channel tensor [B, 16, H, W] matching kpcn_sm90.cuh::extract_kpcn_features."""
        use_prev = (active_mask & prev_valid_mask).to(irrad.dtype)
        prev_eff = torch.where(use_prev > 0.5, prev_kpcn, irrad)
        ir_f = log1p_safe(irrad)
        vl_f = log1p_safe(var_luma)
        pr_f = log1p_safe(prev_eff)
        hl_f = torch.nan_to_num(hist_len, nan=0.0, posinf=64.0, neginf=0.0).clamp(0.0, 64.0) * (1.0 / 64.0)
        dr_f = log1p_safe(direct_rgb)
        n_f = torch.nan_to_num(normal, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        d_raw = torch.nan_to_num(depth, nan=0.0, posinf=1000.0, neginf=0.0).clamp(0.0, 1000.0)
        d_f = d_raw / (1.0 + d_raw)
        w_f = (wake_flag > 0.5).to(irrad.dtype)
        return torch.cat([ir_f, vl_f, pr_f, hl_f, dr_f, n_f, d_f, w_f], dim=1)

    class SeparableKpcnNet(nn.Module):
        """Exact 16 -> 32 -> 32 -> 16 depthwise-separable KPCN matching kpcn_sm90.cuh."""

        def __init__(self) -> None:
            super().__init__()
            self.dw1 = nn.Conv2d(C_IN, C_IN, kernel_size=3, padding=1, padding_mode="replicate",
                                 groups=C_IN, bias=False)
            self.pw1 = nn.Conv2d(C_IN, C_HID, kernel_size=1, bias=True)
            self.dw2 = nn.Conv2d(C_HID, C_HID, kernel_size=3, padding=1, padding_mode="replicate",
                                 groups=C_HID, bias=False)
            self.pw2 = nn.Conv2d(C_HID, C_HID, kernel_size=1, bias=True)
            self.pw3 = nn.Conv2d(C_HID, C_OUT, kernel_size=1, bias=True)
            self.init_analytic_default()

        @torch.no_grad()
        def init_analytic_default(self, jitter: float = 0.0) -> None:
            w = build_analytic_weights_dict(identity=False)
            self.load_from_weights_dict(w)
            if jitter > 0.0:
                # Small symmetry-breaking jitter on hidden layers while keeping Layer 3 safe near default.
                self.pw1.weight.add_(torch.randn_like(self.pw1.weight) * jitter)
                self.dw2.weight.add_(torch.randn_like(self.dw2.weight) * jitter)
                self.pw2.weight.add_(torch.randn_like(self.pw2.weight) * jitter)
                self.pw3.weight[:11].add_(torch.randn_like(self.pw3.weight[:11]) * (jitter * 0.2))
                self.pw3.weight[11:].zero_()
                self.pw3.bias[11:].zero_()

        @torch.no_grad()
        def load_from_weights_dict(self, w: Dict[str, Sequence[float]]) -> None:
            dev = self.pw1.weight.device
            dt = self.pw1.weight.dtype
            self.dw1.weight.copy_(torch.tensor(w["dw1_w"], dtype=dt, device=dev).view(C_IN, 1, 3, 3))
            self.pw1.weight.copy_(torch.tensor(w["pw1_w"], dtype=dt, device=dev).view(C_HID, C_IN, 1, 1))
            self.pw1.bias.copy_(torch.tensor(w["pw1_b"], dtype=dt, device=dev).view(C_HID))
            self.dw2.weight.copy_(torch.tensor(w["dw2_w"], dtype=dt, device=dev).view(C_HID, 1, 3, 3))
            self.pw2.weight.copy_(torch.tensor(w["pw2_w"], dtype=dt, device=dev).view(C_HID, C_HID, 1, 1))
            self.pw2.bias.copy_(torch.tensor(w["pw2_b"], dtype=dt, device=dev).view(C_HID))
            self.pw3.weight.copy_(torch.tensor(w["pw3_w"], dtype=dt, device=dev).view(C_OUT, C_HID, 1, 1))
            self.pw3.bias.copy_(torch.tensor(w["pw3_b"], dtype=dt, device=dev).view(C_OUT))
            self.pw3.weight[11:].zero_()
            self.pw3.bias[11:].zero_()

        def to_weights_dict(self) -> Dict[str, List[float]]:
            return {
                "dw1_w": self.dw1.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw1_w": self.pw1.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw1_b": self.pw1.bias.detach().float().cpu().reshape(-1).tolist(),
                "dw2_w": self.dw2.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw2_w": self.pw2.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw2_b": self.pw2.bias.detach().float().cpu().reshape(-1).tolist(),
                "pw3_w": self.pw3.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw3_b": self.pw3.bias.detach().float().cpu().reshape(-1).tolist(),
            }

        def forward_logits(self, x):
            h1 = F.relu(self.pw1(self.dw1(x)))
            h2 = F.relu(self.pw2(self.dw2(h1)) + h1)
            return self.pw3(h2)

        def forward(
            self,
            features,
            irrad,
            mesh_id,
            is_glass,
            prev_kpcn,
            prev_valid_mask,
        ):
            """Predict separable 5+5 weights & alpha, apply mesh-masked H->V + temporal blend."""
            logits = self.forward_logits(features).float()
            wh = F.softmax(logits[:, 0:5, :, :], dim=1)
            wv = F.softmax(logits[:, 5:10, :, :], dim=1)
            alpha = ALPHA_MIN + ALPHA_SPAN * torch.sigmoid(logits[:, 10:11, :, :].clamp(-30.0, 30.0))

            active = (is_glass == 0) & (mesh_id >= 0) & (mesh_id < 29)  # [B, 1, H, W]

            # Pass H: mesh-masked 5-tap horizontal filter (dx = -2..2) with renormalization.
            ir_pad_h = F.pad(irrad.float(), (K_RADIUS, K_RADIUS, 0, 0), mode="constant", value=0.0)
            mid_pad_h = F.pad(mesh_id, (K_RADIUS, K_RADIUS, 0, 0), mode="constant", value=-999)
            gls_pad_h = F.pad(is_glass, (K_RADIUS, K_RADIUS, 0, 0), mode="constant", value=1)
            w_dim = irrad.shape[-1]

            sum_h = torch.zeros_like(irrad, dtype=torch.float32)
            wsum_h = torch.zeros_like(alpha, dtype=torch.float32)
            for k in range(K_SPATIAL):
                ir_k = ir_pad_h[:, :, :, k : k + w_dim]
                if k == K_RADIUS:
                    valid_k = torch.ones_like(alpha)
                else:
                    mid_k = mid_pad_h[:, :, :, k : k + w_dim]
                    gls_k = gls_pad_h[:, :, :, k : k + w_dim]
                    valid_k = ((gls_k == 0) & (mid_k == mesh_id)).to(torch.float32)
                wk = wh[:, k : k + 1, :, :] * valid_k
                sum_h = sum_h + wk * ir_k
                wsum_h = wsum_h + wk
            tmp_h = torch.where(wsum_h > 1e-8, sum_h / wsum_h.clamp_min(1e-8), irrad.float())

            # Pass V: mesh-masked 5-tap vertical filter (dy = -2..2) with renormalization.
            th_pad_v = F.pad(tmp_h, (0, 0, K_RADIUS, K_RADIUS), mode="constant", value=0.0)
            mid_pad_v = F.pad(mesh_id, (0, 0, K_RADIUS, K_RADIUS), mode="constant", value=-999)
            gls_pad_v = F.pad(is_glass, (0, 0, K_RADIUS, K_RADIUS), mode="constant", value=1)
            h_dim = irrad.shape[-2]

            sum_v = torch.zeros_like(irrad, dtype=torch.float32)
            wsum_v = torch.zeros_like(alpha, dtype=torch.float32)
            for k in range(K_SPATIAL):
                th_k = th_pad_v[:, :, k : k + h_dim, :]
                if k == K_RADIUS:
                    valid_k = torch.ones_like(alpha)
                else:
                    mid_k = mid_pad_v[:, :, k : k + h_dim, :]
                    gls_k = gls_pad_v[:, :, k : k + h_dim, :]
                    valid_k = ((gls_k == 0) & (mid_k == mesh_id)).to(torch.float32)
                wk = wv[:, k : k + 1, :, :] * valid_k
                sum_v = sum_v + wk * th_k
                wsum_v = wsum_v + wk
            spatial = torch.where(wsum_v > 1e-8, sum_v / wsum_v.clamp_min(1e-8), tmp_h)

            # Temporal blend (only when prev_valid_mask is true).
            blended = torch.where(
                prev_valid_mask,
                alpha * spatial + (1.0 - alpha) * prev_kpcn.float(),
                spatial,
            )
            # Strict 100% bypass on glass / background / balls.
            out_irrad = torch.where(active, blended, irrad.float())
            return out_irrad, wh, wv, alpha

    def reinhard_srgb_proxy(linear_rgb):
        """Differentiable Reinhard + sRGB curve matching svgf_cuda.cuh::gpu_display_byte."""
        x = linear_rgb.clamp_min(0.0)
        t = x / (1.0 + x)
        return torch.where(
            t <= 0.0031308,
            12.92 * t,
            1.055 * torch.pow(t.clamp_min(1e-6), 1.0 / 2.4) - 0.055,
        )

    def ssim_loss_masked(pred_disp, gt_disp, active_mask):
        """Fast separable 7x7 Gaussian SSIM loss on active pixels."""
        dev = pred_disp.device
        coords = torch.arange(-3, 4, dtype=torch.float32, device=dev)
        g1 = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        g1 = g1 / g1.sum()
        kh = g1.view(1, 1, 1, 7).repeat(3, 1, 1, 1)
        kv = g1.view(1, 1, 7, 1).repeat(3, 1, 1, 1)

        def blur(img):
            x = F.pad(img, (3, 3, 0, 0), mode="replicate")
            x = F.conv2d(x, kh, groups=3)
            x = F.pad(x, (0, 0, 3, 3), mode="replicate")
            return F.conv2d(x, kv, groups=3)

        mu_p = blur(pred_disp)
        mu_g = blur(gt_disp)
        sig_p = (blur(pred_disp * pred_disp) - mu_p * mu_p).clamp_min(0.0)
        sig_g = (blur(gt_disp * gt_disp) - mu_g * mu_g).clamp_min(0.0)
        sig_pg = blur(pred_disp * gt_disp) - mu_p * mu_g
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2.0 * mu_p * mu_g + c1) * (2.0 * sig_pg + c2)) / (
            (mu_p * mu_p + mu_g * mu_g + c1) * (sig_p + sig_g + c2)
        )
        m = active_mask.float()
        return ((1.0 - ssim_map) * m).sum() / (m.sum() * 3.0 + 1e-6)

    def gradient_loss_same_mesh(pred_disp, gt_disp, mesh_id, active_mask):
        """Edge-preserving finite-difference gradient L1 strictly on same-mesh active pairs."""
        mx = active_mask[:, :, :, 1:] & active_mask[:, :, :, :-1] & (mesh_id[:, :, :, 1:] == mesh_id[:, :, :, :-1])
        my = active_mask[:, :, 1:, :] & active_mask[:, :, :-1, :] & (mesh_id[:, :, 1:, :] == mesh_id[:, :, :-1, :])
        dx_p = pred_disp[:, :, :, 1:] - pred_disp[:, :, :, :-1]
        dx_g = gt_disp[:, :, :, 1:] - gt_disp[:, :, :, :-1]
        dy_p = pred_disp[:, :, 1:, :] - pred_disp[:, :, :-1, :]
        dy_g = gt_disp[:, :, 1:, :] - gt_disp[:, :, :-1, :]
        lx = ((dx_p - dx_g).abs() * mx.float()).sum() / (mx.float().sum() * 3.0 + 1e-6)
        ly = ((dy_p - dy_g).abs() * my.float()).sum() / (my.float().sum() * 3.0 + 1e-6)
        return 0.5 * (lx + ly)

    def compute_grad_z_torch(depth, mesh_id):
        """Exact 4-neighbor same-mesh_id max |depth - nb.depth| matching kpcn_sm90.cuh::compute_kpcn2_grad_z."""
        d = torch.nan_to_num(depth.float(), nan=0.0, posinf=1000.0, neginf=0.0)
        gz = torch.zeros_like(d)
        valid_c = mesh_id >= 0
        if d.shape[-1] > 1:
            same_x = mesh_id[:, :, :, 1:] == mesh_id[:, :, :, :-1]
            diff_x = (d[:, :, :, 1:] - d[:, :, :, :-1]).abs()
            mr = valid_c[:, :, :, :-1] & same_x
            ml = valid_c[:, :, :, 1:] & same_x
            gz[:, :, :, :-1] = torch.where(mr, torch.maximum(gz[:, :, :, :-1], diff_x), gz[:, :, :, :-1])
            gz[:, :, :, 1:] = torch.where(ml, torch.maximum(gz[:, :, :, 1:], diff_x), gz[:, :, :, 1:])
        if d.shape[-2] > 1:
            same_y = mesh_id[:, :, 1:, :] == mesh_id[:, :, :-1, :]
            diff_y = (d[:, :, 1:, :] - d[:, :, :-1, :]).abs()
            md = valid_c[:, :, :-1, :] & same_y
            mu = valid_c[:, :, 1:, :] & same_y
            gz[:, :, :-1, :] = torch.where(md, torch.maximum(gz[:, :, :-1, :], diff_y), gz[:, :, :-1, :])
            gz[:, :, 1:, :] = torch.where(mu, torch.maximum(gz[:, :, 1:, :], diff_y), gz[:, :, 1:, :])
        return gz

    def build_input_features_v2(
        irrad,
        var_luma,
        direct_rgb,
        hist_len,
        normal,
        depth,
        grad_z,
        wake_flag,
        albedo,
        demodulate,
        static_safe,
    ):
        """Construct exact 16-channel KPCN2 tensor [B, 16, H, W] matching extract_kpcn2_features."""
        ir_f = log1p_safe(irrad)
        vl_f = log1p_safe(var_luma)
        dr_f = log1p_safe(direct_rgb)
        hl_f = torch.nan_to_num(hist_len, nan=0.0, posinf=64.0, neginf=0.0).clamp(0.0, 64.0) * (1.0 / 64.0)
        n_f = torch.nan_to_num(normal, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
        d_raw = torch.nan_to_num(depth, nan=0.0, posinf=1000.0, neginf=0.0).clamp(0.0, 1000.0)
        d_f = d_raw / (1.0 + d_raw)
        gz_f = (20.0 * torch.nan_to_num(grad_z, nan=0.0, posinf=1000.0, neginf=0.0).clamp_min(0.0)).clamp(0.0, 1.0)
        w_f = (wake_flag > 0.5).to(irrad.dtype)
        alb_clean = torch.nan_to_num(albedo, nan=0.0, posinf=1.0, neginf=0.0).clamp_min(0.0)
        alb_lum_raw = (
            0.2126 * alb_clean[:, 0:1] + 0.7152 * alb_clean[:, 1:2] + 0.0722 * alb_clean[:, 2:3]
        ).clamp(0.0, 1.0)
        alb_f = torch.where(demodulate > 0, alb_lum_raw, torch.ones_like(alb_lum_raw)).to(irrad.dtype)
        ss_f = (static_safe > 0).to(irrad.dtype)
        return torch.cat([ir_f, vl_f, dr_f, hl_f, n_f, d_f, gz_f, w_f, alb_f, ss_f], dim=1)

    class KpcnV2Net(nn.Module):
        """Exact 16 -> 32 -> 32 -> 32 Hopper sm_90 3-scale Neural-Bilateral KPCN2 matching kpcn_sm90.cuh."""

        def __init__(self) -> None:
            super().__init__()
            self.dw1 = nn.Conv2d(C_IN, C_IN, kernel_size=3, padding=1, padding_mode="replicate",
                                 groups=C_IN, bias=False)
            self.pw1 = nn.Conv2d(C_IN, C_HID, kernel_size=1, bias=True)
            self.dw2 = nn.Conv2d(C_HID, C_HID, kernel_size=3, padding=1, padding_mode="replicate",
                                 groups=C_HID, bias=False)
            self.pw2 = nn.Conv2d(C_HID, C_HID, kernel_size=1, bias=True)
            self.pw3 = nn.Conv2d(C_HID, C_OUT_V2, kernel_size=1, bias=True)
            self.init_analytic_default()

        @torch.no_grad()
        def init_analytic_default(self, jitter: float = 0.0) -> None:
            w = build_analytic_v2_svgf_weights_dict()
            self.load_from_weights_dict(w)
            if jitter > 0.0:
                # Tiny symmetry-breaking jitter on hidden layers while keeping epoch-0 right at SVGF.
                self.pw1.weight.add_(torch.randn_like(self.pw1.weight) * jitter)
                self.dw2.weight.add_(torch.randn_like(self.dw2.weight) * jitter)
                self.pw2.weight.add_(torch.randn_like(self.pw2.weight) * jitter)
                self.pw3.weight.add_(torch.randn_like(self.pw3.weight) * (jitter * 0.1))

        @torch.no_grad()
        def load_from_weights_dict(self, w: Dict[str, Sequence[float]]) -> None:
            dev = self.pw1.weight.device
            dt = self.pw1.weight.dtype
            self.dw1.weight.copy_(torch.tensor(w["dw1_w"], dtype=dt, device=dev).view(C_IN, 1, 3, 3))
            self.pw1.weight.copy_(torch.tensor(w["pw1_w"], dtype=dt, device=dev).view(C_HID, C_IN, 1, 1))
            self.pw1.bias.copy_(torch.tensor(w["pw1_b"], dtype=dt, device=dev).view(C_HID))
            self.dw2.weight.copy_(torch.tensor(w["dw2_w"], dtype=dt, device=dev).view(C_HID, 1, 3, 3))
            self.pw2.weight.copy_(torch.tensor(w["pw2_w"], dtype=dt, device=dev).view(C_HID, C_HID, 1, 1))
            self.pw2.bias.copy_(torch.tensor(w["pw2_b"], dtype=dt, device=dev).view(C_HID))
            self.pw3.weight.copy_(torch.tensor(w["pw3_w"], dtype=dt, device=dev).view(C_OUT_V2, C_HID, 1, 1))
            self.pw3.bias.copy_(torch.tensor(w["pw3_b"], dtype=dt, device=dev).view(C_OUT_V2))

        def to_weights_dict(self) -> Dict[str, List[float]]:
            return {
                "dw1_w": self.dw1.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw1_w": self.pw1.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw1_b": self.pw1.bias.detach().float().cpu().reshape(-1).tolist(),
                "dw2_w": self.dw2.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw2_w": self.pw2.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw2_b": self.pw2.bias.detach().float().cpu().reshape(-1).tolist(),
                "pw3_w": self.pw3.weight.detach().float().cpu().reshape(-1).tolist(),
                "pw3_b": self.pw3.bias.detach().float().cpu().reshape(-1).tolist(),
            }

        def forward_logits(self, x):
            h1 = F.relu(self.pw1(self.dw1(x)))
            h2 = F.relu(self.pw2(self.dw2(h1)) + h1)
            return self.pw3(h2)

        @staticmethod
        def quantize_logits_ste(z):
            """Exact int8 fixed-scale (1/16, [-8.0, +7.9375]) quantization with STE gradients."""
            z_f = z.float()
            z_c = z_f.clamp(-8.0, 127.0 * V2_LOGIT_SCALE)
            q = torch.round(z_c * V2_LOGIT_INV_SCALE) * V2_LOGIT_SCALE
            return z_c + (q - z_c).detach()

        def forward(
            self,
            features,
            irrad,
            var_luma,
            normal,
            depth,
            grad_z,
            mesh_id,
            is_glass,
            guard_flags: int = 0,
            direct_rgb=None,
            is_s1_canon=None,
        ):
            """Predict 32 int8-STE logits and apply 3 dilated 3x3 bilateral scales (step=1,2,4)."""
            raw_logits = self.forward_logits(features).float()
            qlogits = self.quantize_logits_ste(raw_logits)

            guard_geom = (guard_flags & KPCN2_GUARD_GEOM) != 0
            guard_cross = (guard_flags & KPCN2_GUARD_CROSS_SCENE) != 0
            guard_sym = (guard_flags & KPCN2_GUARD_SYM_SIG) != 0
            guard_rim_bidir = (guard_flags & KPCN2_GUARD_RIM_BIDIR) != 0
            guard_chroma = (guard_flags & KPCN2_GUARD_CHROMA) != 0

            active = (is_glass == 0) & (mesh_id >= 0) & (mesh_id < 29)  # [B, 1, H, W]
            nb4_ball = None
            if guard_geom or guard_rim_bidir:
                # 4-cardinal (and 8-neighbor under guard_rim_bidir) stationary-ball rim bypass on Felt
                mid_p1 = F.pad(mesh_id, (1, 1, 1, 1), mode="constant", value=-999)
                nb4_ball = (
                    (mid_p1[:, :, 1:-1, :-2] >= 100)
                    | (mid_p1[:, :, 1:-1, 2:] >= 100)
                    | (mid_p1[:, :, :-2, 1:-1] >= 100)
                    | (mid_p1[:, :, 2:, 1:-1] >= 100)
                )
                nb_ball = nb4_ball
                if guard_rim_bidir:
                    nb_ball = (
                        nb_ball
                        | (mid_p1[:, :, :-2, :-2] >= 100)
                        | (mid_p1[:, :, :-2, 2:] >= 100)
                        | (mid_p1[:, :, 2:, :-2] >= 100)
                        | (mid_p1[:, :, 2:, 2:] >= 100)
                    )
                active = active & (~((mesh_id == 0) & nb_ball))
            beta_n = V2_BETA_N_SCALE * F.softplus(qlogits[:, 30:31])
            beta_z = V2_BETA_Z_SCALE * F.softplus(qlogits[:, 31:32])

            cur_irrad = torch.nan_to_num(irrad.float(), nan=0.0, posinf=1.0e4, neginf=0.0).clamp(0.0, 1.0e4)
            cur_var = torch.nan_to_num(var_luma.float(), nan=0.0, posinf=1.0e6, neginf=0.0).clamp(0.0, 1.0e6)
            nrm = torch.nan_to_num(normal.float(), nan=0.0, posinf=1.0, neginf=-1.0)
            dep = torch.nan_to_num(depth.float(), nan=0.0, posinf=1.0e4, neginf=0.0).clamp(0.0, 1.0e4)
            gz = torch.nan_to_num(grad_z.float(), nan=0.0, posinf=1.0e4, neginf=0.0).clamp(0.0, 1.0e4)

            no_ds_mask = None
            if guard_cross:
                if direct_rgb is not None:
                    no_ds_mask = (direct_rgb.float().abs().sum(dim=1, keepdim=True) <= 1.0e-7)
                if is_s1_canon is not None:
                    s1_m = (is_s1_canon > 0).view(-1, 1, 1, 1).expand_as(active)
                    no_ds_mask = s1_m if no_ds_mask is None else (no_ds_mask | s1_m)

            h_dim, w_dim = cur_irrad.shape[-2], cur_irrad.shape[-1]
            scale0_irrad = cur_irrad
            scale_weights = []

            for s_idx, step in enumerate(V2_STEPS):
                off = s_idx * 10
                a_s = qlogits[:, off : off + 9]
                beta_l = F.softplus(qlogits[:, off + 9 : off + 10])
                if no_ds_mask is not None:
                    beta_l = torch.where(no_ds_mask, beta_l.clamp_min(0.22), beta_l)
                inv_sig_l = beta_l / (torch.sqrt(cur_var.clamp_min(0.0)) + 1.0e-4)
                inv_sig_z = beta_z / (gz * float(step) + 1.0e-4)

                cur_lum = (
                    0.2126 * cur_irrad[:, 0:1] + 0.7152 * cur_irrad[:, 1:2] + 0.0722 * cur_irrad[:, 2:3]
                ).clamp_min(0.0)

                ir_pad = F.pad(cur_irrad, (step, step, step, step), mode="constant", value=0.0)
                lum_pad = F.pad(cur_lum, (step, step, step, step), mode="constant", value=0.0)
                var_pad = F.pad(cur_var, (step, step, step, step), mode="constant", value=0.0)
                nrm_pad = F.pad(nrm, (step, step, step, step), mode="constant", value=0.0)
                dep_pad = F.pad(dep, (step, step, step, step), mode="constant", value=0.0)
                mid_pad = F.pad(mesh_id, (step, step, step, step), mode="constant", value=-999)
                gls_pad = F.pad(is_glass, (step, step, step, step), mode="constant", value=1)
                nb4_pad = F.pad(nb4_ball, (step, step, step, step), mode="constant", value=False) if (guard_rim_bidir and nb4_ball is not None) else None

                center_q = a_s[:, 4:5]
                logits_k = []
                nb_ir_list = []
                nb_var_list = []
                for dy in (-1, 0, 1):
                    y0 = (1 + dy) * step
                    y1 = y0 + h_dim
                    for dx in (-1, 0, 1):
                        x0 = (1 + dx) * step
                        x1 = x0 + w_dim
                        k = (dy + 1) * 3 + (dx + 1)
                        nb_ir = ir_pad[:, :, y0:y1, x0:x1]
                        nb_var = var_pad[:, :, y0:y1, x0:x1]
                        nb_ir_list.append(nb_ir)
                        nb_var_list.append(nb_var)
                        if k == 4:
                            logits_k.append(center_q)
                        else:
                            nb_mid = mid_pad[:, :, y0:y1, x0:x1]
                            nb_gls = gls_pad[:, :, y0:y1, x0:x1]
                            valid_k = (nb_gls == 0) & (nb_mid == mesh_id)
                            if nb4_pad is not None:
                                valid_k = valid_k & (~((mesh_id == 0) & nb4_pad[:, :, y0:y1, x0:x1]))
                            nb_lum = lum_pad[:, :, y0:y1, x0:x1]
                            nb_nrm = nrm_pad[:, :, y0:y1, x0:x1]
                            nb_dep = dep_pad[:, :, y0:y1, x0:x1]
                            ndot = (nrm * nb_nrm).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
                            if guard_geom:
                                valid_k = valid_k & (ndot >= 0.80)
                            if guard_sym:
                                max_v = torch.maximum(cur_var, nb_var).clamp_min(0.0)
                                eff_inv_l = beta_l / (torch.sqrt(max_v) + 1.0e-4)
                            else:
                                eff_inv_l = inv_sig_l
                            q_k = a_s[:, k : k + 1]
                            if step >= 2 and no_ds_mask is not None:
                                q_k = torch.where(no_ds_mask, torch.minimum(q_k, center_q + 0.5), q_k)
                            d_lum = (nb_lum - cur_lum).abs()
                            if guard_chroma:
                                d_col = 0.5 * d_lum + 0.5 * (nb_ir - cur_irrad).abs().amax(dim=1, keepdim=True)
                            else:
                                d_col = d_lum
                            pen = (
                                d_col * eff_inv_l
                                + beta_n * (1.0 - ndot)
                                + (nb_dep - dep).abs() * inv_sig_z
                            )
                            lk = q_k - pen
                            logits_k.append(torch.where(valid_k, lk, torch.full_like(lk, -1.0e9)))

                w_k = F.softmax(torch.cat(logits_k, dim=1), dim=1)  # [B, 9, H, W]
                scale_weights.append(w_k)

                next_irrad = torch.zeros_like(cur_irrad)
                next_var = torch.zeros_like(cur_var)
                for k in range(9):
                    wk = w_k[:, k : k + 1]
                    next_irrad = next_irrad + wk * nb_ir_list[k]
                    next_var = next_var + (wk * wk) * nb_var_list[k]

                cur_irrad = torch.where(active, next_irrad, cur_irrad)
                cur_var = torch.where(active, next_var, cur_var)
                if s_idx == 0:
                    scale0_irrad = cur_irrad

            # Preserve untouched input irrad/var strictly on bypassed pixels.
            out_irrad = torch.where(active, cur_irrad, irrad.float())
            out_var = torch.where(active, cur_var, var_luma.float())
            scale0_irrad = torch.where(active, scale0_irrad, irrad.float())
            return out_irrad, out_var, scale0_irrad, qlogits, scale_weights

    return (
        torch,
        nn,
        F,
        build_input_features,
        SeparableKpcnNet,
        reinhard_srgb_proxy,
        ssim_loss_masked,
        gradient_loss_same_mesh,
        compute_grad_z_torch,
        build_input_features_v2,
        KpcnV2Net,
    )


def verify_exported_weights_agreement(model, bin_path: Path, as_fp16: bool) -> Dict[str, float]:
    """Verify exported .bin forward output matches PyTorch + kpcn_sm90.cuh exact weight layout."""
    np = _require_numpy()
    torch, _, F, build_input_features, SeparableKpcnNet, *_ = build_torch_components()

    meta, w_loaded = read_kpcn_bin(bin_path)
    dev = next(model.parameters()).device

    # Deterministic mini-frame with multiple mesh_ids, glass, background, and valid prev_kpcn.
    seq = generate_synthetic_sequences(num_seqs=1, frames_per_seq=2, height=24, width=32, seed=1234)[0]
    f0, f1 = seq[0], seq[1]

    def to_t(arr, channels_last: bool = True, dtype=torch.float32):
        if channels_last:
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        else:
            t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        return t.to(device=dev, dtype=dtype)

    irrad = to_t(f1["irrad"])
    prev_kpcn = to_t(f0["gt_irrad"])
    var_luma = to_t(f1["var_luma"], False)
    hist_len = to_t(f1["hist_len"], False)
    direct_rgb = to_t(f1["direct_rgb"])
    normal = to_t(f1["normal"])
    depth = to_t(f1["depth"], False)
    wake = to_t(f1["wake_flag"], False)
    mid = to_t(f1["mesh_id"], False, torch.int32)
    prev_mid = to_t(f0["mesh_id"], False, torch.int32)
    is_glass = to_t(f1["is_glass"], False, torch.int32)
    geo_unc = to_t(f1["geo_uncover"], False, torch.int32)

    active = (is_glass == 0) & (mid >= 0) & (mid < 29)
    prev_valid = (prev_mid == mid) & (geo_unc == 0)
    feats = build_input_features(
        irrad, var_luma, prev_kpcn, hist_len, direct_rgb, normal, depth, wake, active, prev_valid
    )

    # 1. PyTorch model forward (original weights)
    model.eval()
    with torch.no_grad():
        out_orig, wh_orig, wv_orig, _ = model(feats, irrad, mid, is_glass, prev_kpcn, prev_valid)

    # 2. Independent model loaded strictly from exported .bin file
    reloaded = SeparableKpcnNet().to(dev)
    reloaded.load_from_weights_dict(w_loaded)
    reloaded.eval()
    with torch.no_grad():
        out_bin, wh_bin, wv_bin, alpha_bin = reloaded(
            feats, irrad, mid, is_glass, prev_kpcn, prev_valid
        )

    # 3. Independent pure-NumPy forward directly from raw .bin arrays (exact C++ layout check!)
    x_np = feats[0].detach().cpu().numpy().astype(np.float32)  # [16, H, W]
    if as_fp16:
        x_np = x_np.astype(np.float16).astype(np.float32)
    h, w = x_np.shape[1], x_np.shape[2]

    dw1_w = np.array(w_loaded["dw1_w"], dtype=np.float32).reshape(C_IN, 3, 3)
    pw1_w = np.array(w_loaded["pw1_w"], dtype=np.float32).reshape(C_HID, C_IN)
    pw1_b = np.array(w_loaded["pw1_b"], dtype=np.float32)
    dw2_w = np.array(w_loaded["dw2_w"], dtype=np.float32).reshape(C_HID, 3, 3)
    pw2_w = np.array(w_loaded["pw2_w"], dtype=np.float32).reshape(C_HID, C_HID)
    pw2_b = np.array(w_loaded["pw2_b"], dtype=np.float32)
    pw3_w = np.array(w_loaded["pw3_w"], dtype=np.float32).reshape(C_OUT, C_HID)
    pw3_b = np.array(w_loaded["pw3_b"], dtype=np.float32)

    def dw3x3_np(inp, kernel):
        c, hh, ww = inp.shape
        padded = np.pad(inp, ((0, 0), (1, 1), (1, 1)), mode="edge")
        out = np.zeros_like(inp)
        for dy in range(3):
            for dx in range(3):
                out += padded[:, dy : dy + hh, dx : dx + ww] * kernel[:, dy, dx][:, None, None]
        return out

    u1 = dw3x3_np(x_np, dw1_w)
    if as_fp16:
        u1 = u1.astype(np.float16).astype(np.float32)
    h1 = np.maximum(0.0, np.einsum("oi,ihw->ohw", pw1_w, u1) + pw1_b[:, None, None])
    if as_fp16:
        h1 = h1.astype(np.float16).astype(np.float32)

    u2 = dw3x3_np(h1, dw2_w)
    if as_fp16:
        u2 = u2.astype(np.float16).astype(np.float32)
    h2 = np.maximum(0.0, np.einsum("oi,ihw->ohw", pw2_w, u2) + pw2_b[:, None, None] + h1)
    if as_fp16:
        h2 = h2.astype(np.float16).astype(np.float32)

    z = np.einsum("oi,ihw->ohw", pw3_w, h2) + pw3_b[:, None, None]
    with torch.no_grad():
        z_torch = reloaded.forward_logits(feats)[0].detach().cpu().numpy()

    max_logit_diff = float(np.max(np.abs(z[:11] - z_torch[:11])))
    max_out_diff = float((out_orig - out_bin).abs().max().item())
    rel_out_diff = float(
        ((out_orig - out_bin).abs().max() / (out_orig.abs().max().clamp_min(1e-4))).item()
    )
    bypass_mask = ~active
    bypass_err = float((out_bin - irrad).abs().masked_select(bypass_mask.expand_as(out_bin)).max().item())
    wh_sum_err = float((wh_bin.sum(dim=1) - 1.0).abs().max().item())
    wv_sum_err = float((wv_bin.sum(dim=1) - 1.0).abs().max().item())
    alpha_min_v = float(alpha_bin.min().item())
    alpha_max_v = float(alpha_bin.max().item())

    tol = 2e-3 if as_fp16 else 1e-5
    if rel_out_diff > tol:
        raise AssertionError(
            f"Exported KPCN forward agreement exceeded {tol}: rel_diff={rel_out_diff:.6f}"
        )
    if bypass_err > 1e-7:
        raise AssertionError(f"Bypass pixels modified: max_err={bypass_err:.3e}")
    if wh_sum_err > 1e-5 or wv_sum_err > 1e-5:
        raise AssertionError(f"Softmax sum != 1: wh={wh_sum_err:.3e}, wv={wv_sum_err:.3e}")

    return {
        "file_bytes": float(meta["file_bytes"]),
        "max_logit_diff_np_vs_torch": max_logit_diff,
        "max_out_diff_orig_vs_bin": max_out_diff,
        "rel_out_diff_orig_vs_bin": rel_out_diff,
        "bypass_max_err": bypass_err,
        "wh_sum_err": wh_sum_err,
        "wv_sum_err": wv_sum_err,
        "alpha_min": alpha_min_v,
        "alpha_max": alpha_max_v,
    }


def verify_exported_weights_agreement_v2(model, bin_path: Path, as_fp16: bool) -> Dict[str, float]:
    """Verify exported KPCN2 .bin forward output matches PyTorch + pure NumPy exact 3-scale layout."""
    np = _require_numpy()
    (
        torch, _, _F, _build_v1, _NetV1, _reinhard, _ssim, _grad,
        compute_grad_z_torch, build_input_features_v2, KpcnV2Net,
    ) = build_torch_components()

    meta, w_loaded = read_kpcn_bin(bin_path)
    if meta["arch"] != "v2":
        raise ValueError(f"expected KPCN2 binary in {bin_path}, got {meta['magic']}")
    dev = next(model.parameters()).device

    seq = generate_synthetic_sequences(num_seqs=1, frames_per_seq=2, height=24, width=32, seed=1234)[0]
    f1 = seq[1]

    def to_t(arr, channels_last: bool = True, dtype=torch.float32):
        if channels_last:
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        else:
            t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        return t.to(device=dev, dtype=dtype)

    irrad = to_t(f1["irrad"])
    var_luma = to_t(f1["var_luma"], False)
    hist_len = to_t(f1["hist_len"], False)
    direct_rgb = to_t(f1["direct_rgb"])
    normal = to_t(f1["normal"])
    depth = to_t(f1["depth"], False)
    wake = to_t(f1["wake_flag"], False)
    albedo = to_t(f1["albedo"])
    demod = to_t(f1["demodulate"], False, torch.int32)
    static_safe = to_t(f1["static_safe"], False, torch.int32)
    mid = to_t(f1["mesh_id"], False, torch.int32)
    is_glass = to_t(f1["is_glass"], False, torch.int32)

    active = (is_glass == 0) & (mid >= 0) & (mid < 29)
    grad_z = compute_grad_z_torch(depth, mid)
    feats = build_input_features_v2(
        irrad, var_luma, direct_rgb, hist_len, normal, depth, grad_z, wake, albedo, demod, static_safe
    )

    # 1. Original PyTorch model forward
    model.eval()
    with torch.no_grad():
        out_orig, _, _, _, _ = model(feats, irrad, var_luma, normal, depth, grad_z, mid, is_glass)

    # 2. Independent PyTorch model loaded strictly from exported KPCN2 .bin
    reloaded = KpcnV2Net().to(dev)
    reloaded.load_from_weights_dict(w_loaded)
    reloaded.eval()
    with torch.no_grad():
        z_torch = reloaded.forward_logits(feats)[0].detach().cpu().numpy().astype(np.float32)
        out_bin, var_bin, _, qlog_bin, w_scales = reloaded(
            feats, irrad, var_luma, normal, depth, grad_z, mid, is_glass
        )

    # 3. Independent pure-NumPy forward directly from raw .bin arrays (encoder + int8 + 3-scale apply)
    x_np = feats[0].detach().cpu().numpy().astype(np.float32)
    h, w = x_np.shape[1], x_np.shape[2]
    dw1_w = np.array(w_loaded["dw1_w"], dtype=np.float32).reshape(C_IN, 3, 3)
    pw1_w = np.array(w_loaded["pw1_w"], dtype=np.float32).reshape(C_HID, C_IN)
    pw1_b = np.array(w_loaded["pw1_b"], dtype=np.float32)
    dw2_w = np.array(w_loaded["dw2_w"], dtype=np.float32).reshape(C_HID, 3, 3)
    pw2_w = np.array(w_loaded["pw2_w"], dtype=np.float32).reshape(C_HID, C_HID)
    pw2_b = np.array(w_loaded["pw2_b"], dtype=np.float32)
    pw3_w = np.array(w_loaded["pw3_w"], dtype=np.float32).reshape(C_OUT_V2, C_HID)
    pw3_b = np.array(w_loaded["pw3_b"], dtype=np.float32)

    def dw3x3_np(inp, kernel):
        _, hh, ww = inp.shape
        padded = np.pad(inp, ((0, 0), (1, 1), (1, 1)), mode="edge")
        out = np.zeros_like(inp)
        for dy in range(3):
            for dx in range(3):
                out += padded[:, dy : dy + hh, dx : dx + ww] * kernel[:, dy, dx][:, None, None]
        return out

    u1 = dw3x3_np(x_np, dw1_w)
    h1 = np.maximum(0.0, np.einsum("oi,ihw->ohw", pw1_w, u1) + pw1_b[:, None, None])
    u2 = dw3x3_np(h1, dw2_w)
    h2 = np.maximum(0.0, np.einsum("oi,ihw->ohw", pw2_w, u2) + pw2_b[:, None, None] + h1)
    z_np = np.einsum("oi,ihw->ohw", pw3_w, h2) + pw3_b[:, None, None]

    q_np = np.rint(np.clip(z_np * V2_LOGIT_INV_SCALE, -128.0, 127.0)).astype(np.float32) * V2_LOGIT_SCALE
    q_torch = qlog_bin[0].detach().cpu().numpy().astype(np.float32)

    def softplus_np(a):
        return np.where(a > 20.0, a, np.log1p(np.exp(np.clip(a, -30.0, 20.0))))

    # Run pure-NumPy 3-scale bilateral apply
    cur_ir = np.maximum(f1["irrad"].astype(np.float32), 0.0).copy()       # [H, W, 3]
    cur_v = np.maximum(f1["var_luma"].astype(np.float32), 0.0).copy()     # [H, W]
    nrm_np = f1["normal"].astype(np.float32)                              # [H, W, 3]
    dep_np = f1["depth"].astype(np.float32)                               # [H, W]
    mid_np = f1["mesh_id"].astype(np.int32)                               # [H, W]
    gls_np = f1["is_glass"].astype(np.int32)                              # [H, W]
    gz_np = grad_z[0, 0].detach().cpu().numpy().astype(np.float32)        # [H, W]
    act_np = (gls_np == 0) & (mid_np >= 0) & (mid_np < 29)

    bn_np = V2_BETA_N_SCALE * softplus_np(q_np[30])
    bz_np = V2_BETA_Z_SCALE * softplus_np(q_np[31])

    for s_idx, step in enumerate(V2_STEPS):
        off = s_idx * 10
        bl_np = softplus_np(q_np[off + 9])
        inv_sl = bl_np / (np.sqrt(np.maximum(cur_v, 0.0)) + 1.0e-4)
        inv_sz = bz_np / (gz_np * float(step) + 1.0e-4)
        clum = np.maximum(0.2126 * cur_ir[..., 0] + 0.7152 * cur_ir[..., 1] + 0.0722 * cur_ir[..., 2], 0.0)

        nxt_ir = cur_ir.copy()
        nxt_v = cur_v.copy()
        for y in range(h):
            for x in range(w):
                if not act_np[y, x]:
                    continue
                cmid = mid_np[y, x]
                lks = np.full(9, -1.0e9, dtype=np.float32)
                nirs = np.zeros((9, 3), dtype=np.float32)
                nvs = np.zeros(9, dtype=np.float32)
                for dy in (-1, 0, 1):
                    ny = y + dy * step
                    for dx in (-1, 0, 1):
                        nx = x + dx * step
                        k = (dy + 1) * 3 + (dx + 1)
                        if k == 4:
                            lks[4] = q_np[off + 4, y, x]
                            nirs[4] = cur_ir[y, x]
                            nvs[4] = cur_v[y, x]
                            continue
                        if ny < 0 or ny >= h or nx < 0 or nx >= w:
                            continue
                        if gls_np[ny, nx] != 0 or mid_np[ny, nx] != cmid:
                            continue
                        ndot = float(np.clip(np.dot(nrm_np[y, x], nrm_np[ny, nx]), 0.0, 1.0))
                        pen = (
                            abs(float(clum[ny, nx]) - float(clum[y, x])) * float(inv_sl[y, x])
                            + float(bn_np[y, x]) * (1.0 - ndot)
                            + abs(float(dep_np[ny, nx]) - float(dep_np[y, x])) * float(inv_sz[y, x])
                        )
                        lks[k] = float(q_np[off + k, y, x]) - pen
                        nirs[k] = cur_ir[ny, nx]
                        nvs[k] = cur_v[ny, nx]
                mmax = float(np.max(lks))
                ew = np.exp(np.clip(lks - mmax, -60.0, 0.0))
                ew[lks < -1.0e8] = 0.0
                wk = ew / np.sum(ew)
                nxt_ir[y, x] = np.sum(wk[:, None] * nirs, axis=0)
                nxt_v[y, x] = float(np.sum((wk * wk) * nvs))
        cur_ir = nxt_ir
        cur_v = nxt_v

    out_bin_np = out_bin[0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
    var_bin_np = var_bin[0, 0].detach().cpu().numpy().astype(np.float32)

    max_logit_diff = float(np.max(np.abs(z_np - z_torch)))
    max_qlogit_diff = float(np.max(np.abs(q_np - q_torch)))
    max_np_out_diff = float(np.max(np.abs(cur_ir - out_bin_np)))
    max_np_var_diff = float(np.max(np.abs(cur_v - var_bin_np)))

    max_out_diff = float((out_orig - out_bin).abs().max().item())
    denom_ref = float(out_orig.abs().max().clamp_min(1e-4).item())
    rel_out_diff = max_out_diff / denom_ref
    mean_rel_out_diff = float((out_orig - out_bin).abs().mean().item()) / denom_ref

    bypass_mask = ~active
    bypass_err = float((out_bin - irrad).abs().masked_select(bypass_mask.expand_as(out_bin)).max().item())
    w_sum_err = max(float((ws.sum(dim=1) - 1.0).abs().max().item()) for ws in w_scales)

    if max_logit_diff > 1e-4:
        raise AssertionError(f"KPCN2 NumPy vs PyTorch logit mismatch: {max_logit_diff:.3e}")
    if max_np_out_diff > 1e-4 or max_np_var_diff > 1e-4:
        raise AssertionError(
            f"KPCN2 NumPy vs PyTorch 3-scale output mismatch: out={max_np_out_diff:.3e}, var={max_np_var_diff:.3e}"
        )
    if as_fp16:
        if mean_rel_out_diff > 2e-3 or rel_out_diff > 5e-2:
            raise AssertionError(
                f"Exported KPCN2 FP16 agreement exceeded tol: rel_max={rel_out_diff:.6f}, rel_mean={mean_rel_out_diff:.6f}"
            )
    else:
        if rel_out_diff > 1e-5:
            raise AssertionError(f"Exported KPCN2 FP32 agreement exceeded 1e-5: rel_diff={rel_out_diff:.6f}")
    if bypass_err > 1e-7:
        raise AssertionError(f"KPCN2 bypass pixels modified: max_err={bypass_err:.3e}")
    if w_sum_err > 1e-5:
        raise AssertionError(f"KPCN2 softmax sum != 1: max_err={w_sum_err:.3e}")

    return {
        "file_bytes": float(meta["file_bytes"]),
        "max_logit_diff_np_vs_torch": max_logit_diff,
        "max_qlogit_diff_np_vs_torch": max_qlogit_diff,
        "max_out_diff_np_vs_torch": max_np_out_diff,
        "max_var_diff_np_vs_torch": max_np_var_diff,
        "max_out_diff_orig_vs_bin": max_out_diff,
        "rel_out_diff_orig_vs_bin": rel_out_diff,
        "mean_rel_out_diff_orig_vs_bin": mean_rel_out_diff,
        "bypass_max_err": bypass_err,
        "w_sum_err": w_sum_err,
    }


def train_kpcn(args: argparse.Namespace) -> int:
    np = _require_numpy()
    (
        torch,
        nn,
        F,
        build_input_features,
        SeparableKpcnNet,
        reinhard_srgb_proxy,
        ssim_loss_masked,
        gradient_loss_same_mesh,
        compute_grad_z_torch,
        build_input_features_v2,
        KpcnV2Net,
    ) = build_torch_components()
    is_v2 = (args.arch == "v2")
    if getattr(args, "w_l1", None) is None:
        args.w_l1 = 1.0
    if getattr(args, "w_grad", None) is None:
        args.w_grad = 0.0 if is_v2 else 0.15
    for w_name in ("w_l1", "w_mse", "w_rmse", "w_bias", "w_ssim", "w_grad", "w_temp"):
        w_val = getattr(args, w_name)
        if not math.isfinite(w_val) or w_val < 0.0:
            raise ValueError(f"--{w_name.replace('_', '-')} must be finite and >= 0 (got {w_val})")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(device)
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        print(f"[kpcn] arch={args.arch} CUDA device: {gpu_name} ({vram_gb:.1f} GB)")
    else:
        print(f"[kpcn] arch={args.arch} Running on device: {device}")

    if args.synthetic:
        sequences = generate_synthetic_sequences(
            num_seqs=max(2, args.synthetic_seqs),
            frames_per_seq=max(args.clip_len, 6),
            height=args.patch_size if args.patch_size > 0 else 96,
            width=args.patch_size if args.patch_size > 0 else 128,
            seed=args.seed,
        )
    else:
        sequences = load_sequences_from_disk(
            Path(args.data_dir) if args.data_dir else None,
            Path(args.input_dir) if args.input_dir else None,
            Path(args.gt_dir) if args.gt_dir else None,
        )

    total_frames = sum(len(s) for s in sequences)
    print(f"[kpcn] Loaded {len(sequences)} sequence(s), {total_frames} frame(s) total")

    # Split last val_seqs sequences for validation when enough sequences exist; else evaluate on train sequence.
    n_val = min(max(1, args.val_seqs), max(1, len(sequences) - 1))
    if len(sequences) >= 2:
        train_seqs = sequences[:-n_val]
        val_seqs = sequences[-n_val:]
    else:
        train_seqs = sequences
        val_seqs = sequences

    # Build clip start indices: (seq_idx, start_frame)
    clip_len = max(1, args.clip_len)
    train_clips: List[Tuple[int, int]] = []
    for si, seq in enumerate(train_seqs):
        n_f = len(seq)
        if n_f <= clip_len:
            train_clips.append((si, 0))
        else:
            for st in range(0, n_f - clip_len + 1):
                train_clips.append((si, st))

    model = KpcnV2Net().to(device) if is_v2 else SeparableKpcnNet().to(device)
    if args.resume_bin:
        meta_r, loaded_w = read_kpcn_bin(Path(args.resume_bin))
        if meta_r["arch"] != args.arch:
            raise ValueError(
                f"--resume-bin {args.resume_bin} is {meta_r['magic']} (arch={meta_r['arch']}), "
                f"does not match --arch {args.arch}"
            )
        model.load_from_weights_dict(loaded_w)
        print(f"[kpcn] Resumed {meta_r['magic']} weights from {args.resume_bin}")
    else:
        model.init_analytic_default(jitter=args.init_jitter)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[kpcn] Model parameters ({args.arch}): {n_params} ({n_params * 2 / 1024.0:.2f} KB FP16)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(5, max(1, args.epochs // 10))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        prog = float(epoch - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        def amp_ctx():
            return torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
        def amp_ctx():
            return torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype)

    rng = np.random.default_rng(args.seed + 7)

    def sample_batch_clip(seqs, clip_specs, crop_sz: int, augment: bool):
        frames_t = min(clip_len, min(len(seqs[si]) - st for si, st in clip_specs))
        h0, w0 = seqs[clip_specs[0][0]][0]["irrad"].shape[:2]
        ch = min(crop_sz, h0) if crop_sz > 0 else h0
        cw = min(crop_sz, w0) if crop_sz > 0 else w0

        batch_by_t: List[Dict[str, Any]] = []
        crops = []
        for si, st in clip_specs:
            hh, ww = seqs[si][st]["irrad"].shape[:2]
            y0 = int(rng.integers(0, max(1, hh - ch + 1))) if (augment and hh > ch) else 0
            x0 = int(rng.integers(0, max(1, ww - cw + 1))) if (augment and ww > cw) else 0
            flip_x = bool(augment and rng.random() < 0.5)
            flip_y = bool(augment and rng.random() < 0.5)
            crops.append((si, st, y0, x0, flip_x, flip_y))

        keys = (
            "irrad", "gt_irrad", "gt_rgb", "mesh_id", "is_glass", "albedo", "demodulate",
            "direct_rgb", "additive_rgb", "var_luma", "hist_len", "normal",
            "depth", "wake_flag", "geo_uncover", "static_safe",
        )
        for dt_idx in range(frames_t):
            stacked: Dict[str, List[Any]] = {k: [] for k in keys}
            for si, st, y0, x0, flip_x, flip_y in crops:
                fr = seqs[si][st + dt_idx]
                for k in keys:
                    arr = fr[k][y0 : y0 + ch, x0 : x0 + cw]
                    if flip_x:
                        arr = arr[:, ::-1].copy()
                        if k == "normal":
                            arr[..., 0] = -arr[..., 0]
                    if flip_y:
                        arr = arr[::-1, :].copy()
                        if k == "normal":
                            arr[..., 2] = -arr[..., 2]
                    stacked[k].append(arr)
            t_dict: Dict[str, Any] = {}
            for k in keys:
                np_b = np.stack(stacked[k], axis=0)
                if np_b.ndim == 4:
                    t = torch.from_numpy(np_b).permute(0, 3, 1, 2)
                else:
                    t = torch.from_numpy(np_b).unsqueeze(1)
                if k in ("mesh_id", "is_glass", "demodulate", "geo_uncover", "static_safe"):
                    t_dict[k] = t.to(device=device, dtype=torch.int32)
                else:
                    t_dict[k] = t.to(device=device, dtype=torch.float32)
            t_dict["is_s1_canon"] = torch.tensor(
                [int(seqs[si][st + dt_idx].get("is_s1_canon", 0)) for si, st, *_ in crops],
                device=device, dtype=torch.int32,
            )
            batch_by_t.append(t_dict)
        return batch_by_t

    def eval_clip_loss_v1(batch_by_t):
        total_loss = torch.tensor(0.0, device=device)
        l1_sum = 0.0
        mse_sum = 0.0
        ssim_sum = 0.0
        temp_sum = 0.0
        prev_pred = None
        prev_gt_disp = None
        prev_pred_disp = None
        prev_mid = None

        for fr in batch_by_t:
            irrad = fr["irrad"]
            gt_irrad = fr["gt_irrad"]
            mid = fr["mesh_id"]
            is_glass = fr["is_glass"]
            albedo = fr["albedo"]
            demod = fr["demodulate"]
            direct = fr["direct_rgb"]
            additive = fr["additive_rgb"]

            active = (is_glass == 0) & (mid >= 0) & (mid < 29)
            if prev_pred is None:
                prev_valid = torch.zeros_like(active)
                prev_in = irrad
            else:
                prev_valid = (prev_mid == mid) & (fr["geo_uncover"] == 0)
                prev_in = prev_pred

            feats = build_input_features(
                irrad, fr["var_luma"], prev_in, fr["hist_len"], direct,
                fr["normal"], fr["depth"], fr["wake_flag"], active, prev_valid,
            )

            with amp_ctx():
                pred_irrad, _, _, _ = model(feats, irrad, mid, is_glass, prev_in, prev_valid)

            albedo_eff = torch.where(demod > 0, albedo, torch.ones_like(albedo))
            pred_lin = pred_irrad * albedo_eff + direct + additive
            gt_lin = fr["gt_rgb"]
            pred_disp = reinhard_srgb_proxy(pred_lin)
            gt_disp = reinhard_srgb_proxy(gt_lin)

            m = active.float()
            denom = m.sum() * 3.0 + 1e-6
            loss_l1_disp = ((pred_disp - gt_disp).abs() * m).sum() / denom
            loss_mse_disp = ((pred_disp - gt_disp).square() * m).sum() / denom
            loss_l1_lin = ((pred_irrad - gt_irrad).abs() * m).sum() / denom
            loss_ssim = ssim_loss_masked(pred_disp, gt_disp, active)
            loss_grad = gradient_loss_same_mesh(pred_disp, gt_disp, mid, active)

            step_loss = (
                loss_l1_disp
                + 0.25 * loss_l1_lin
                + args.w_ssim * loss_ssim
                + args.w_grad * loss_grad
            )

            if prev_pred_disp is not None:
                tmask = (active & prev_valid).float()
                t_denom = tmask.sum() * 3.0 + 1e-6
                pred_dt = pred_disp - prev_pred_disp
                gt_dt = gt_disp - prev_gt_disp
                loss_temp = ((pred_dt - gt_dt).abs() * tmask).sum() / t_denom
                step_loss = step_loss + args.w_temp * loss_temp
                temp_sum += float(loss_temp.item())

            total_loss = total_loss + step_loss
            l1_sum += float(loss_l1_disp.item())
            lin_sum += float(loss_l1_lin.item())
            mse_sum += float(loss_mse_disp.item())
            ssim_sum += float(loss_ssim.item())

            prev_pred = pred_irrad
            prev_pred_disp = pred_disp
            prev_gt_disp = gt_disp
            prev_mid = mid

        n_t = float(len(batch_by_t))
        return total_loss / n_t, l1_sum / n_t, mse_sum / n_t, ssim_sum / n_t, temp_sum / max(1.0, n_t - 1.0), None

    def eval_clip_loss_v2(batch_by_t):
        """End-to-end 3-scale KPCN2 temporal unrolling with step=1 next_hist feedback."""
        total_loss = torch.tensor(0.0, device=device)
        l1_sum = 0.0
        mse_sum = 0.0
        ssim_sum = 0.0
        temp_sum = 0.0
        prev_scale0 = None
        prev_irrad_in = None
        prev_static_safe = None
        prev_gt_disp = None
        prev_pred_disp = None
        prev_mid = None

        for fr in batch_by_t:
            irrad = fr["irrad"]
            mid = fr["mesh_id"]
            is_glass = fr["is_glass"]
            albedo = fr["albedo"]
            demod = fr["demodulate"]
            direct = fr["direct_rgb"]
            additive = fr["additive_rgb"]
            static_safe = fr["static_safe"]

            active = (is_glass == 0) & (mid >= 0) & (mid < 29)
            if prev_scale0 is None:
                prev_valid = torch.zeros_like(active)
                eff_irrad = irrad
            else:
                prev_valid = (prev_mid == mid) & (fr["geo_uncover"] == 0)
                # Differentiable step=1 next_hist feedback on !eff_static_safe pixels matching SVGF Pass 2 + L0 writeback.
                fb_mask = active & prev_valid & (prev_static_safe == 0)
                alpha_t = (1.0 / fr["hist_len"].clamp(1.0, 20.0)).clamp(0.05, 1.0)
                fb_irrad = (irrad + (1.0 - alpha_t) * (prev_scale0 - prev_irrad_in)).clamp_min(0.0)
                eff_irrad = torch.where(fb_mask, fb_irrad, irrad)

            grad_z = compute_grad_z_torch(fr["depth"], mid)
            feats = build_input_features_v2(
                eff_irrad, fr["var_luma"], direct, fr["hist_len"], fr["normal"],
                fr["depth"], grad_z, fr["wake_flag"], albedo, demod, static_safe,
            )

            with amp_ctx():
                pred_irrad, _, scale0_irrad, _, _ = model(
                    feats, eff_irrad, fr["var_luma"], fr["normal"], fr["depth"], grad_z, mid, is_glass,
                    guard_flags=args.guard_flags, direct_rgb=direct,
                    is_s1_canon=fr.get("is_s1_canon"),
                )

            albedo_eff = torch.where(demod > 0, albedo, torch.ones_like(albedo))
            pred_lin = pred_irrad * albedo_eff + direct + additive
            gt_lin = fr["gt_rgb"]
            pred_disp = reinhard_srgb_proxy(pred_lin)
            gt_disp = reinhard_srgb_proxy(gt_lin)

            m = active.float()
            denom = m.sum() * 3.0 + 1e-6
            loss_l1_disp = ((pred_disp - gt_disp).abs() * m).sum() / denom
            loss_mse_disp = ((pred_disp - gt_disp).square() * m).sum() / denom
            loss_ssim = ssim_loss_masked(pred_disp, gt_disp, active)

            # Display-space w_l1*L1 + w_mse*MSE + w_rmse*RMSE + w_ssim*(1-SSIM) + w_bias*tile_bias
            # + w_grad*grad_L1 + w_temp*temp_L1 (lowering w_l1 reduces L1 median pull relative to MSE/bias).
            step_loss = args.w_l1 * loss_l1_disp + args.w_mse * loss_mse_disp + args.w_ssim * loss_ssim
            if args.w_rmse > 0.0:
                step_loss = step_loss + args.w_rmse * torch.sqrt(loss_mse_disp + 1.0e-8)
            if args.w_bias > 0.0:
                diff_m = (pred_disp - gt_disp) * m
                tile_diff = F.avg_pool2d(diff_m, kernel_size=16, stride=16)
                tile_cnt = F.avg_pool2d(m, kernel_size=16, stride=16)
                valid_tile = (tile_cnt > 0.25).float()
                tile_bias = (tile_diff / (tile_cnt + 1.0e-4)).abs() * valid_tile
                loss_bias = tile_bias.sum() / (valid_tile.sum() * 3.0 + 1.0e-6)
                step_loss = step_loss + args.w_bias * loss_bias
            if args.w_grad > 0.0:
                loss_grad = gradient_loss_same_mesh(pred_disp, gt_disp, mid, active)
                step_loss = step_loss + args.w_grad * loss_grad

            if prev_pred_disp is not None:
                tmask = (active & prev_valid).float()
                t_denom = tmask.sum() * 3.0 + 1e-6
                pred_dt = pred_disp - prev_pred_disp
                gt_dt = gt_disp - prev_gt_disp
                loss_temp = ((pred_dt - gt_dt).abs() * tmask).sum() / t_denom
                step_loss = step_loss + args.w_temp * loss_temp
                temp_sum += float(loss_temp.item())

            total_loss = total_loss + step_loss
            l1_sum += float(loss_l1_disp.item())
            mse_sum += float(loss_mse_disp.item())
            ssim_sum += float(loss_ssim.item())

            prev_scale0 = scale0_irrad
            prev_irrad_in = eff_irrad.detach()
            prev_static_safe = static_safe
            prev_pred_disp = pred_disp
            prev_gt_disp = gt_disp
            prev_mid = mid

        n_t = float(len(batch_by_t))
        return total_loss / n_t, l1_sum / n_t, mse_sum / n_t, ssim_sum / n_t, temp_sum / max(1.0, n_t - 1.0), None

    eval_clip_loss = eval_clip_loss_v2 if is_v2 else eval_clip_loss_v1

    best_val = float("inf")
    best_weights = model.to_weights_dict()
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for _rep in range(max(1, args.crops_per_epoch)):
            order = rng.permutation(len(train_clips))
            for b0 in range(0, len(order), args.batch_size):
                idxs = order[b0 : b0 + args.batch_size]
                specs = [train_clips[int(i)] for i in idxs]
                batch = sample_batch_clip(train_seqs, specs, args.patch_size, augment=True)

                optimizer.zero_grad(set_to_none=True)
                loss, _, _, _, _, _ = eval_clip_loss(batch)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

                if not is_v2:
                    # Keep KPCN1 padding rows 11..15 exact zero.
                    with torch.no_grad():
                        model.pw3.weight[11:].zero_()
                        model.pw3.bias[11:].zero_()

                ep_loss += float(loss.item())
                n_steps += 1
        scheduler.step()

        do_val = (epoch == 1) or (epoch == args.epochs) or (epoch % max(1, args.val_every) == 0)
        if do_val:
            # Validation across all held-out val_seqs
            model.eval()
            with torch.no_grad():
                v_tot, v_l1, v_mse, v_ssim, v_tmp, v_lin = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                per_seq_psnr: List[float] = []
                for vsi in range(len(val_seqs)):
                    val_batch = sample_batch_clip(val_seqs, [(vsi, 0)], crop_sz=0, augment=False)
                    vl, vl1, vmse, vss, vtm, vln = eval_clip_loss(val_batch)
                    v_tot += float(vl.item()); v_l1 += vl1; v_mse += vmse; v_ssim += vss; v_tmp += vtm
                    if vln is not None:
                        v_lin += vln
                    per_seq_psnr.append(-10.0 * math.log10(max(vmse, 1e-10)))
                    del val_batch
                nv = float(max(1, len(val_seqs)))
                val_v, val_l1, val_mse, val_ssim, val_temp, val_lin = (
                    v_tot / nv, v_l1 / nv, v_mse / nv, v_ssim / nv, v_tmp / nv, v_lin / nv
                )
            if device.type == "mps":
                torch.mps.empty_cache()
            if val_v < best_val:
                best_val = val_v
                best_weights = model.to_weights_dict()

            if epoch == 1 or epoch == args.epochs or (epoch % max(1, args.log_every) == 0):
                lr_now = optimizer.param_groups[0]["lr"]
                val_psnr = -10.0 * math.log10(max(val_mse, 1e-10))
                seq_str = ",".join(f"{p:.2f}" for p in per_seq_psnr)
                lin_str = f", lin={val_lin:.5f}" if (not is_v2) else ""
                print(
                    f"[kpcn:{args.arch}] epoch {epoch:3d}/{args.epochs} | lr={lr_now:.2e} "
                    f"| train={ep_loss / max(1, n_steps):.5f} "
                    f"| val={val_v:.5f} (l1={val_l1:.5f}{lin_str}, mse={val_mse:.5f}, psnr={val_psnr:.2f}dB [{seq_str}], "
                    f"1-ssim={val_ssim:.5f}, temp={val_temp:.5f}) "
                    f"| best={best_val:.5f}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    print(f"[kpcn:{args.arch}] Training done in {elapsed:.2f}s; best val loss = {best_val:.5f}")

    # Load best weights, export .bin, and verify forward numerical agreement.
    model.load_from_weights_dict(best_weights)
    out_path = Path(args.out)
    as_fp16 = not args.export_fp32
    if is_v2:
        nbytes = write_kpcn2_bin(best_weights, out_path, as_fp16=as_fp16)
        print(f"[kpcn:v2] Exported {'FP16' if as_fp16 else 'FP32'} KPCN2 weights to {out_path} ({nbytes} bytes)")
        report = verify_exported_weights_agreement_v2(model, out_path, as_fp16=as_fp16)
        print(
            "[kpcn:v2] Forward agreement verified: "
            f"rel_out_diff={report['rel_out_diff_orig_vs_bin']:.6f} "
            f"(mean={report['mean_rel_out_diff_orig_vs_bin']:.6f}), "
            f"np_vs_torch_logit={report['max_logit_diff_np_vs_torch']:.2e}, "
            f"np_vs_torch_qlogit={report['max_qlogit_diff_np_vs_torch']:.2e}, "
            f"np_vs_torch_out={report['max_out_diff_np_vs_torch']:.2e}, "
            f"np_vs_torch_var={report['max_var_diff_np_vs_torch']:.2e}, "
            f"bypass_err={report['bypass_max_err']:.2e}, "
            f"w_sum_err={report['w_sum_err']:.2e}"
        )
    else:
        nbytes = write_kpcn_bin(best_weights, out_path, as_fp16=as_fp16)
        print(f"[kpcn] Exported {'FP16' if as_fp16 else 'FP32'} weights to {out_path} ({nbytes} bytes)")
        report = verify_exported_weights_agreement(model, out_path, as_fp16=as_fp16)
        print(
            "[kpcn] Forward agreement verified: "
            f"rel_out_diff={report['rel_out_diff_orig_vs_bin']:.6f}, "
            f"np_vs_torch_logit={report['max_logit_diff_np_vs_torch']:.6f}, "
            f"bypass_err={report['bypass_max_err']:.2e}, "
            f"wh_sum_err={report['wh_sum_err']:.2e}, wv_sum_err={report['wv_sum_err']:.2e}, "
            f"alpha=[{report['alpha_min']:.3f}, {report['alpha_max']:.3f}]"
        )
    return 0


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="H100 trainer & KPCN1/KPCN2 binary exporter for kpcn_sm90.cuh")
    p.add_argument("--arch", type=str, default="v1", choices=("v1", "v2"),
                   help="Architecture: v1 (post-SVGF separable 5+5 KPCN1) or v2 (pre-SVGF 3-scale bilateral KPCN2)")
    p.add_argument("--data-dir", type=str, default=None, help="Directory of .npz frame sequences")
    p.add_argument("--input-dir", type=str, default=None, help="Directory of 2-spp SVGF / KDMP .bin input dumps")
    p.add_argument("--gt-dir", type=str, default=None, help="Directory of 4096-spp GT targets (.ppm/.pfm/.npy/.npz)")
    p.add_argument("--synthetic", action="store_true", help="Train/verify on synthetic moving-shadow clips")
    p.add_argument("--synthetic-seqs", type=int, default=3, help="Number of synthetic sequences")
    p.add_argument("--out", type=str, default="kpcn_weights_sm90.bin", help="Output KPCN1/KPCN2 .bin path")
    p.add_argument("--resume-bin", type=str, default=None, help="Optional initial KPCN1/KPCN2 .bin weights")
    p.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=8, help="Clips per batch")
    p.add_argument("--clip-len", type=int, default=4, help="Unrolled temporal clip length")
    p.add_argument("--patch-size", type=int, default=256, help="Random spatial crop size (0=full frame)")
    p.add_argument("--lr", type=float, default=3e-3, help="Peak AdamW learning rate")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--init-jitter", type=float, default=0.02, help="Symmetry-breaking init jitter")
    p.add_argument("--w-ssim", type=float, default=0.20, help="Weight for (1 - SSIM) loss")
    p.add_argument("--w-l1", type=float, default=1.0, help="Weight for display-space L1 loss (v2; lower reduces L1 median influence relative to MSE)")
    p.add_argument("--w-mse", type=float, default=1.0, help="Weight for display-space MSE loss (v2)")
    p.add_argument("--w-rmse", type=float, default=0.0, help="Weight for display-space RMSE loss (v2)")
    p.add_argument("--w-bias", type=float, default=0.0, help="Weight for 16x16 tile-mean energy bias loss (v2)")
    p.add_argument("--guard-flags", type=int, default=0, help="KPCN2 guard bitmask during training (1=geom, 2=cross, 8=sym, 16=rim-bidir, 32=chroma)")
    p.add_argument("--val-seqs", type=int, default=1, help="Number of trailing sequences reserved for validation")
    p.add_argument("--val-every", type=int, default=1, help="Evaluate full-res validation every N epochs")
    p.add_argument("--crops-per-epoch", type=int, default=1, help="Random crop passes over train_clips per epoch")
    p.add_argument("--w-grad", type=float, default=None, help="Weight for same-mesh spatial gradient loss (default: 0.15 for v1, 0.0 for v2)")
    p.add_argument("--w-temp", type=float, default=0.25, help="Weight for temporal consistency loss")
    p.add_argument("--amp", action="store_true", help="Enable CUDA AMP (BF16/FP16) on H100")
    p.add_argument("--export-fp32", action="store_true", help="Export FP32 weights instead of FP16")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "mps", "cpu"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--export-default", type=str, default=None,
                   help="Export analytic default KPCN1/KPCN2 .bin (no PyTorch required) and exit")
    p.add_argument("--export-identity", type=str, default=None,
                   help="Export analytic identity KPCN1 .bin (no PyTorch required) and exit")
    p.add_argument("--inspect-bin", type=str, default=None,
                   help="Inspect & validate a KPCN1 or KPCN2 .bin file (no PyTorch required) and exit")
    p.add_argument("--verify-bin", type=str, default=None,
                   help="Verify forward agreement of an existing KPCN1 or KPCN2 .bin file using PyTorch + NumPy")
    return p.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    if args.export_default:
        out_p = Path(args.export_default)
        if args.arch == "v2":
            n = write_kpcn2_bin(build_analytic_v2_svgf_weights_dict(), out_p, as_fp16=(not args.export_fp32))
        else:
            n = write_kpcn_bin(build_analytic_weights_dict(identity=False), out_p, as_fp16=(not args.export_fp32))
        meta, _ = read_kpcn_bin(out_p)
        print(f"[kpcn] Exported default {meta['magic']} weights to {out_p} ({n} bytes, checksum=0x{meta['checksum']:08x})")
        return 0
    if args.export_identity:
        out_p = Path(args.export_identity)
        n = write_kpcn_bin(build_analytic_weights_dict(identity=True), out_p, as_fp16=(not args.export_fp32))
        meta, _ = read_kpcn_bin(out_p)
        print(f"[kpcn] Exported identity KPCN1 weights to {out_p} ({n} bytes, checksum=0x{meta['checksum']:08x})")
        return 0
    if args.inspect_bin:
        meta, w = read_kpcn_bin(Path(args.inspect_bin))
        print(
            f"[kpcn] Valid {meta['magic']}: bytes={meta['file_bytes']} dtype={meta['dtype']} "
            f"shape={meta['c_in']}->{meta['c_hid']}->{meta['c_hid']}->{meta['c_out']} "
            f"k={meta['k_spatial']} n_scales={meta['n_scales']} checksum=0x{meta['checksum']:08x}"
        )
        for k, vals in w.items():
            mn, mx = min(vals), max(vals)
            print(f"  {k:6s}: n={len(vals):4d} range=[{mn:+.4f}, {mx:+.4f}]")
        return 0
    if args.verify_bin:
        (
            _, _, _, _, SeparableKpcnNet, _, _, _, _, _, KpcnV2Net,
        ) = build_torch_components()
        bin_p = Path(args.verify_bin)
        meta, w = read_kpcn_bin(bin_p)
        if meta["arch"] == "v2":
            model = KpcnV2Net()
            model.load_from_weights_dict(w)
            rep = verify_exported_weights_agreement_v2(model, bin_p, as_fp16=(meta["dtype"] == "fp16"))
        else:
            model = SeparableKpcnNet()
            model.load_from_weights_dict(w)
            rep = verify_exported_weights_agreement(model, bin_p, as_fp16=(meta["dtype"] == "fp16"))
        print(f"[kpcn] Verified {meta['magic']} {bin_p}: {rep}")
        return 0
    return train_kpcn(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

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
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---- Binary format & architecture constants (must match kpcn_sm90.cuh) ----

MAGIC = b"KPCN1\x00\x00\x00"
HEADER_FMT = "<8s8I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 40

FORMAT_VERSION = 1
DTYPE_FP32 = 0
DTYPE_FP16 = 1

C_IN = 16
C_HID = 32
C_OUT = 16
K_SPATIAL = 5
K_RADIUS = 2

DW1_COUNT = C_IN * 9       # 144
PW1_COUNT = C_HID * C_IN   # 512
DW2_COUNT = C_HID * 9      # 288
PW2_COUNT = C_HID * C_HID  # 1024
PW3_COUNT = C_OUT * C_HID  # 512

ALPHA_MIN = 0.05
ALPHA_SPAN = 0.95

# Disocclusion bit constants matching svgf.h
DIS_GEO_UNCOVER = 1 << 0
DIS_WAKE_AREA = 1 << 2
DIS_WAKE_FILL = 1 << 3
DIS_WAKE_EDGE_PEN = 1 << 6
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


def read_kpcn_bin(path: Path) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    """Read & validate a KPCN1 binary file (pure stdlib, zero external deps)."""
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"truncated KPCN header in {path} ({len(raw)} bytes)")
    magic, ver, dtype, c_in, c_hid, c_out, k_sp, flags, checksum = struct.unpack(
        HEADER_FMT, raw[:HEADER_SIZE]
    )
    if magic != MAGIC:
        raise ValueError(f"invalid magic {magic!r} (expected {MAGIC!r})")
    if ver != FORMAT_VERSION:
        raise ValueError(f"unsupported version {ver}")
    if dtype not in (DTYPE_FP32, DTYPE_FP16):
        raise ValueError(f"unsupported dtype {dtype}")
    if (c_in, c_hid, c_out, k_sp) != (C_IN, C_HID, C_OUT, K_SPATIAL):
        raise ValueError(f"shape mismatch: got {(c_in, c_hid, c_out, k_sp)}")

    payload = raw[HEADER_SIZE:]
    w_elem_bytes = 2 if dtype == DTYPE_FP16 else 4
    expected_payload = (
        (DW1_COUNT + PW1_COUNT + DW2_COUNT + PW2_COUNT + PW3_COUNT) * w_elem_bytes
        + (C_HID + C_HID + C_OUT) * 4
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
        "pw3_w": take_w(PW3_COUNT),
        "pw3_b": take_f32(C_OUT),
    }
    meta = {
        "version": ver,
        "dtype": "fp16" if dtype == DTYPE_FP16 else "fp32",
        "c_in": c_in,
        "c_hid": c_hid,
        "c_out": c_out,
        "k_spatial": k_sp,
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
    else:
        wake_flag = opt("wake_flag", np.zeros((h, w), dtype=np.float32)).astype(np.float32)
        geo_uncover = opt("geo_uncover", np.zeros((h, w), dtype=np.uint8)).astype(np.uint8)

    if gt_override is not None:
        gt_irrad = gt_override.astype(np.float32)
    elif "gt_irrad" in z:
        gt_irrad = z["gt_irrad"].astype(np.float32)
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
    }


def load_npz_frame(path: Path) -> Dict[str, Any]:
    """Load one frame dict from an .npz dump produced by render.cu / offline exporter."""
    np = _require_numpy()
    with np.load(path) as z:
        return _parse_npz_dict(dict(z), str(path))


def load_sequences_from_disk(
    data_dir: Optional[Path],
    input_dir: Optional[Path],
    gt_dir: Optional[Path],
) -> List[List[Dict[str, Any]]]:
    """Load one or more temporal sequences of frame dicts."""
    np = _require_numpy()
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
        in_files = sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".npz", ".npy", ".pfm", ".ppm")
        )
        if not in_files:
            raise FileNotFoundError(f"no supported input files in {input_dir}")
        seq: List[Dict[str, Any]] = []
        for inf in in_files:
            gt_candidates = [gt_dir / inf.name] + [
                gt_dir / f"{inf.stem}{ext}" for ext in (".npz", ".npy", ".pfm", ".ppm")
            ]
            gtf = next((c for c in gt_candidates if c.is_file()), None)
            if gtf is None:
                raise FileNotFoundError(f"no matching GT file for {inf.name} in {gt_dir}")
            if inf.suffix.lower() == ".npz":
                with np.load(inf) as z_in:
                    z = dict(z_in)
                if "irrad" not in z:
                    z["irrad"] = load_image_any(inf)
                gt_ovr = None if ("gt_irrad" in z or "gt_rgb" in z) else load_image_any(gtf)
                seq.append(_parse_npz_dict(z, str(inf), gt_override=gt_ovr))
            else:
                irrad = load_image_any(inf)
                gt_irrad = load_image_any(gtf)
                h, w, _ = irrad.shape
                # Estimate local spatial variance proxy when raw images have no SVGF variance dump.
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
                    "geo_uncover": np.zeros((h, w), dtype=np.uint8),
                })
        sequences.append(seq)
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

        # Static surfaces: Felt (0), Timber rail (2), Cushion (12), Background (-1)
        static_mid = np.zeros((height, width), dtype=np.int16)
        static_mid[:10, :] = 2
        static_mid[-10:, :] = 2
        static_mid[:, :10] = 12
        static_mid[:4, :4] = -1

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
            gt_irrad[mesh_id == 103] = np.array([0.9, 0.15, 0.15], np.float32)
            gt_irrad[mesh_id == 106] = np.array([1.4, 1.5, 1.6], np.float32)
            gt_irrad[mesh_id < 0] = 0.02

            # Spatially varying post-SVGF residual noise (higher in moving shadow wakes)
            sigma = np.where(wake_flag > 0.5, 0.20, 0.06).astype(np.float32)
            noise = rng.normal(0.0, 1.0, size=gt_irrad.shape).astype(np.float32) * sigma[..., None]
            irrad = np.maximum(gt_irrad + noise, 0.0).astype(np.float32)
            # Keep bypass pixels identical so tests can verify exact 0.0 bypass error
            irrad[ball_mask | glass_mask | (mesh_id < 0)] = gt_irrad[ball_mask | glass_mask | (mesh_id < 0)]

            normal = np.broadcast_to(np.array([0.0, 1.0, 0.0], np.float32), (height, width, 3)).copy()
            normal[mesh_id == 12] = np.array([0.7, 0.714, 0.0], np.float32)
            depth = np.where(mesh_id == 2, 2.1, 2.6).astype(np.float32)
            hist_len = np.where(wake_flag > 0.5, 2.0, 28.0).astype(np.float32)
            direct_rgb = (0.35 * gt_irrad * albedo_static).astype(np.float32)
            additive_rgb = np.zeros_like(gt_irrad)

            seq.append({
                "irrad": irrad,
                "gt_irrad": gt_irrad,
                "mesh_id": mesh_id,
                "is_glass": is_glass,
                "albedo": albedo_static.copy(),
                "demodulate": (mesh_id >= 0).astype(np.uint8),
                "direct_rgb": direct_rgb,
                "additive_rgb": additive_rgb,
                "var_luma": (sigma * sigma).astype(np.float32),
                "hist_len": hist_len,
                "normal": normal,
                "depth": depth,
                "wake_flag": wake_flag,
                "geo_uncover": geo_uncover,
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

            active = (is_glass == 0) & (mesh_id >= 0) & (mesh_id < 100)  # [B, 1, H, W]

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

    return (
        torch,
        nn,
        F,
        build_input_features,
        SeparableKpcnNet,
        reinhard_srgb_proxy,
        ssim_loss_masked,
        gradient_loss_same_mesh,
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

    active = (is_glass == 0) & (mid >= 0) & (mid < 100)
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
    ) = build_torch_components()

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
        print(f"[kpcn] CUDA device: {gpu_name} ({vram_gb:.1f} GB)")
    else:
        print(f"[kpcn] Running on device: {device}")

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

    # Split last sequence for validation when >= 2 sequences exist; else evaluate on train sequence.
    if len(sequences) >= 2:
        train_seqs = sequences[:-1]
        val_seqs = sequences[-1:]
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

    model = SeparableKpcnNet().to(device)
    if args.resume_bin:
        _, loaded_w = read_kpcn_bin(Path(args.resume_bin))
        model.load_from_weights_dict(loaded_w)
        print(f"[kpcn] Resumed weights from {args.resume_bin}")
    else:
        model.init_analytic_default(jitter=args.init_jitter)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[kpcn] Model parameters: {n_params} ({n_params * 2 / 1024.0:.2f} KB FP16)")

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
        # Determine spatial crop size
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

        for dt_idx in range(frames_t):
            keys = (
                "irrad", "gt_irrad", "mesh_id", "is_glass", "albedo", "demodulate",
                "direct_rgb", "additive_rgb", "var_luma", "hist_len", "normal",
                "depth", "wake_flag", "geo_uncover",
            )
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
                if k in ("mesh_id", "is_glass", "demodulate", "geo_uncover"):
                    t_dict[k] = t.to(device=device, dtype=torch.int32)
                else:
                    t_dict[k] = t.to(device=device, dtype=torch.float32)
            batch_by_t.append(t_dict)
        return batch_by_t

    def eval_clip_loss(batch_by_t):
        total_loss = torch.tensor(0.0, device=device)
        l1_sum = 0.0
        ssim_sum = 0.0
        temp_sum = 0.0
        prev_pred = None
        prev_gt_disp = None
        prev_pred_disp = None
        prev_mid = None

        for t_idx, fr in enumerate(batch_by_t):
            irrad = fr["irrad"]
            gt_irrad = fr["gt_irrad"]
            mid = fr["mesh_id"]
            is_glass = fr["is_glass"]
            albedo = fr["albedo"]
            demod = fr["demodulate"]
            direct = fr["direct_rgb"]
            additive = fr["additive_rgb"]

            active = (is_glass == 0) & (mid >= 0) & (mid < 100)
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

            # Remodulate + add untouched direct & planar caustics for perceptual display loss.
            albedo_eff = torch.where(demod > 0, albedo, torch.ones_like(albedo))
            pred_lin = pred_irrad * albedo_eff + direct + additive
            gt_lin = gt_irrad * albedo_eff + direct + additive
            pred_disp = reinhard_srgb_proxy(pred_lin)
            gt_disp = reinhard_srgb_proxy(gt_lin)

            m = active.float()
            denom = m.sum() * 3.0 + 1e-6
            loss_l1_disp = ((pred_disp - gt_disp).abs() * m).sum() / denom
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
            ssim_sum += float(loss_ssim.item())

            prev_pred = pred_irrad
            prev_pred_disp = pred_disp
            prev_gt_disp = gt_disp
            prev_mid = mid

        n_t = float(len(batch_by_t))
        return total_loss / n_t, l1_sum / n_t, ssim_sum / n_t, temp_sum / max(1.0, n_t - 1.0)

    best_val = float("inf")
    best_weights = model.to_weights_dict()
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train_clips))
        ep_loss = 0.0
        n_steps = 0
        for b0 in range(0, len(order), args.batch_size):
            idxs = order[b0 : b0 + args.batch_size]
            specs = [train_clips[int(i)] for i in idxs]
            batch = sample_batch_clip(train_seqs, specs, args.patch_size, augment=True)

            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _ = eval_clip_loss(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            # Keep padding rows 11..15 exact zero.
            with torch.no_grad():
                model.pw3.weight[11:].zero_()
                model.pw3.bias[11:].zero_()

            ep_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_specs = [(0, 0)]
            val_batch = sample_batch_clip(val_seqs, val_specs, crop_sz=0, augment=False)
            val_loss, val_l1, val_ssim, val_temp = eval_clip_loss(val_batch)
            val_v = float(val_loss.item())
        if val_v < best_val:
            best_val = val_v
            best_weights = model.to_weights_dict()

        if epoch == 1 or epoch == args.epochs or (epoch % max(1, args.log_every) == 0):
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"[kpcn] epoch {epoch:3d}/{args.epochs} | lr={lr_now:.2e} "
                f"| train={ep_loss / max(1, n_steps):.5f} "
                f"| val={val_v:.5f} (l1={val_l1:.5f}, 1-ssim={val_ssim:.5f}, temp={val_temp:.5f}) "
                f"| best={best_val:.5f}"
            )

    elapsed = time.perf_counter() - t0
    print(f"[kpcn] Training done in {elapsed:.2f}s; best val loss = {best_val:.5f}")

    # Load best weights, export .bin, and verify forward numerical agreement.
    model.load_from_weights_dict(best_weights)
    out_path = Path(args.out)
    as_fp16 = not args.export_fp32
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
    p = argparse.ArgumentParser(description="H100 trainer & KPCN1 binary exporter for kpcn_sm90.cuh")
    p.add_argument("--data-dir", type=str, default=None, help="Directory of .npz frame sequences")
    p.add_argument("--input-dir", type=str, default=None, help="Directory of 2-spp SVGF input dumps")
    p.add_argument("--gt-dir", type=str, default=None, help="Directory of 4096-spp GT targets")
    p.add_argument("--synthetic", action="store_true", help="Train/verify on synthetic moving-shadow clips")
    p.add_argument("--synthetic-seqs", type=int, default=3, help="Number of synthetic sequences")
    p.add_argument("--out", type=str, default="kpcn_weights_sm90.bin", help="Output KPCN1 .bin path")
    p.add_argument("--resume-bin", type=str, default=None, help="Optional initial KPCN1 .bin weights")
    p.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=8, help="Clips per batch")
    p.add_argument("--clip-len", type=int, default=4, help="Unrolled temporal clip length")
    p.add_argument("--patch-size", type=int, default=256, help="Random spatial crop size (0=full frame)")
    p.add_argument("--lr", type=float, default=3e-3, help="Peak AdamW learning rate")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--init-jitter", type=float, default=0.02, help="Symmetry-breaking init jitter")
    p.add_argument("--w-ssim", type=float, default=0.20, help="Weight for (1 - SSIM) loss")
    p.add_argument("--w-grad", type=float, default=0.15, help="Weight for same-mesh spatial gradient loss")
    p.add_argument("--w-temp", type=float, default=0.25, help="Weight for temporal consistency loss")
    p.add_argument("--amp", action="store_true", help="Enable CUDA AMP (BF16/FP16) on H100")
    p.add_argument("--export-fp32", action="store_true", help="Export FP32 weights instead of FP16")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "mps", "cpu"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--export-default", type=str, default=None,
                   help="Export analytic default KPCN1 .bin (no PyTorch required) and exit")
    p.add_argument("--export-identity", type=str, default=None,
                   help="Export analytic identity KPCN1 .bin (no PyTorch required) and exit")
    p.add_argument("--inspect-bin", type=str, default=None,
                   help="Inspect & validate a KPCN1 .bin file (no PyTorch required) and exit")
    p.add_argument("--verify-bin", type=str, default=None,
                   help="Verify forward agreement of an existing KPCN1 .bin file using PyTorch + NumPy")
    return p.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    if args.export_default:
        out_p = Path(args.export_default)
        n = write_kpcn_bin(build_analytic_weights_dict(identity=False), out_p, as_fp16=(not args.export_fp32))
        meta, _ = read_kpcn_bin(out_p)
        print(f"[kpcn] Exported default KPCN1 weights to {out_p} ({n} bytes, checksum=0x{meta['checksum']:08x})")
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
            f"[kpcn] Valid KPCN1: bytes={meta['file_bytes']} dtype={meta['dtype']} "
            f"shape={meta['c_in']}->{meta['c_hid']}->{meta['c_hid']}->{meta['c_out']} "
            f"k={meta['k_spatial']} checksum=0x{meta['checksum']:08x}"
        )
        for k, vals in w.items():
            mn, mx = min(vals), max(vals)
            print(f"  {k:6s}: n={len(vals):4d} range=[{mn:+.4f}, {mx:+.4f}]")
        return 0
    if args.verify_bin:
        _, _, _, _, SeparableKpcnNet, *_ = build_torch_components()
        bin_p = Path(args.verify_bin)
        meta, w = read_kpcn_bin(bin_p)
        model = SeparableKpcnNet()
        model.load_from_weights_dict(w)
        rep = verify_exported_weights_agreement(model, bin_p, as_fp16=(meta["dtype"] == "fp16"))
        print(f"[kpcn] Verified {bin_p}: {rep}")
        return 0
    return train_kpcn(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

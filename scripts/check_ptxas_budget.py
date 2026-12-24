#!/usr/bin/env python3
"""Static ptxas -v register, stack, and spill budget checker for sm_90 H100 kernels.

Usage:
    python3 scripts/check_ptxas_budget.py path/to/ptxas_S1.log [path/to/ptxas_S2.log ...]
"""

import re
import sys
from pathlib import Path

# Budgets reflect Hopper sm_90 default launch bounds (Pass1/Hot/Glass=255r, C0_Raw/Pilot=168r,
# PcaSolve=96r, PcaCls=48r) with small headroom to catch accidental register/spill regressions early.
KERNEL_BUDGETS = {
    "Pass1":        ("render_pixels_split_fastILb1ELb0",         255, 1152,  64,  80),
    "Pass1_PCA":    ("render_pixels_split_fastILb1ELb1",         255, 1152,  64,  80),
    "P2_Glass":     ("render_hot_samplesILb1ELb1",               255, 1216,  48,  64),
    "P2_Hot":       ("render_hot_samplesILb1ELb0",               255, 1152,   8,   8),
    "PcaFb":        ("render_pca_fallback_pixelsILb1",           255, 1152,  80,  80),
    "C0_Raw":       ("render_pixelsILb1ELNS_9PixelPassE0ELb0",   168, 1920, 720, 544),
    "Pilot":        ("pilot_pixel_stats",                        168, 1664, 320, 320),
    "CoreDir":      ("eval_glass_core_direct_kernel",            128,  256,   0,   0),
    "Disocc":       ("gpu_disocclude_classify_kernel",            64,   64,   0,   0),
    "PenUpd":       ("update_penumbra_balls_gpu_kernel",          64,    0,   0,   0),
    "BallTile":     ("build_primary_ball_tile_mask_gpu_kernel",   48,    0,   0,   0),
    "PcaCls":       ("gpu_pca_classify_tiles_kernel",             48,    0,   0,   0),
    "PcaSolve":     ("gpu_pca_solve_and_reconstruct_kernel",      96,    0,   0,   0),
    "CausticTr":    ("caustic_photon_trace_kernel",              128,  256,   0,   0),
    "CausticBH":    ("caustic_blur_h_kernel",                     48,    0,   0,   0),
    "CausticBV":    ("caustic_blur_v_kernel",                     48,    0,   0,   0),
    "CausticSh":    ("eval_caustic_felt_kernel",                  64,    0,   0,   0),
}

TARGET_ARCH = "sm_90"


def parse_ptxas_log(path: Path) -> dict[str, tuple[int, int, int, int]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    found: dict[str, tuple[int, int, int, int]] = {}
    for block in text.split("Compiling entry function ")[1:]:
        m_hdr = re.match(r"'([^']+)'(?:\s+for\s+'([^']+)')?", block)
        if not m_hdr:
            continue
        name = m_hdr.group(1)
        arch = m_hdr.group(2)
        if arch is not None and arch != TARGET_ARCH:
            continue
        m_reg = re.search(r"Used (\d+) registers", block)
        m_stk = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            block,
        )
        if not (m_reg and m_stk):
            continue
        entry = (
            int(m_reg.group(1)),
            int(m_stk.group(1)),
            int(m_stk.group(2)),
            int(m_stk.group(3)),
        )
        for label, (substr, *_limits) in KERNEL_BUDGETS.items():
            if substr in name:
                if label in found:
                    prev = found[label]
                    found[label] = (
                        max(prev[0], entry[0]),
                        max(prev[1], entry[1]),
                        max(prev[2], entry[2]),
                        max(prev[3], entry[3]),
                    )
                else:
                    found[label] = entry
    return found


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: check_ptxas_budget.py <ptxas.log> [...]", file=sys.stderr)
        return 2
    failed = 0
    for arg in argv[1:]:
        p = Path(arg)
        if not p.is_file():
            print(f"=== {arg} === MISSING FILE", file=sys.stderr)
            failed += 1
            continue
        found = parse_ptxas_log(p)
        print(f"=== {p.name} ({TARGET_ARCH}) ===")
        for label, (_substr, max_r, max_stk, max_st, max_ld) in KERNEL_BUDGETS.items():
            if label not in found:
                print(f"  {label:10s}: MISSING")
                failed += 1
                continue
            r, stk, st, ld = found[label]
            ok = (r <= max_r and stk <= max_stk and st <= max_st and ld <= max_ld)
            status = "OK" if ok else "FAIL"
            if not ok:
                failed += 1
            print(
                f"  {label:10s}: {r:3d}r/{max_r:3d} | stk={stk:4d}B/{max_stk:4d} "
                f"| spill={st:4d}/{ld:4d} (cap {max_st}/{max_ld}) [{status}]"
            )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

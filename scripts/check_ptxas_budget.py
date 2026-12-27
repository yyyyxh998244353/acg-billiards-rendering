#!/usr/bin/env python3
"""Static ptxas -v register, stack, spill, shared-memory, and cmem budget checker for sm_90 H100 kernels.

Usage:
    python3 scripts/check_ptxas_budget.py [--profiles core[,led_direct,walr,kpcn,neyman,wavefront]]
                                          [--baseline prev.json] [--json-out out.json]
                                          [--strict-unbudgeted]
                                          path/to/ptxas_S1.log [path/to/ptxas_S2.log ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Tuple format: (mangled_substr, max_regs, max_stack_B, max_spill_st_B, max_spill_ld_B, max_smem_B)
# Budgets reflect Hopper sm_90 default launch bounds (Pass1/Hot/Glass=255r, C0_Raw/Pilot=168r,
# PcaSolve=96r, PcaCls=48r) with small headroom to catch accidental register/spill/smem regressions early.
PROFILE_BUDGETS: dict[str, dict[str, tuple[str, int, int, int, int, int]]] = {
    "core": {
        "Pass1":     ("render_pixels_split_fastILb1ELb0",         255, 1152,  64,  80,  4096),
        "Pass1_PCA": ("render_pixels_split_fastILb1ELb1",         255, 1152,  64,  80,  4096),
        "P2_Glass":  ("render_hot_samplesILb1ELb1",               255, 1216,  48,  64,  4096),
        "P2_Hot":    ("render_hot_samplesILb1ELb0",               255, 1152,   8,   8,  4096),
        "PcaFb":     ("render_pca_fallback_pixelsILb1",           255, 1152,  80,  80,  4096),
        "C0_Raw":    ("render_pixelsILb1ELNS_9PixelPassE0ELb0",   168, 1920, 720, 544,  4096),
        "Pilot":     ("pilot_pixel_stats",                        168, 1664, 320, 320,  4096),
        "CoreDir":   ("eval_glass_core_direct_kernel",            128,  256,   0,   0,  4096),
        "Disocc":    ("gpu_disocclude_classify_kernel",            64,   64,   0,   0,  4096),
        "PenUpd":    ("update_penumbra_balls_gpu_kernel",          64,    0,   0,   0,  4096),
        "BallTile":  ("build_primary_ball_tile_mask_gpu_kernel",   48,    0,   0,   0,  4096),
        "PcaCls":    ("gpu_pca_classify_tiles_kernel",             48,    0,   0,   0,  4096),
        "PcaSolve":  ("gpu_pca_solve_and_reconstruct_kernel",      96,    0,   0,   0, 24576),
        "CausticTr": ("caustic_photon_trace_kernel",              128,  256,   0,   0,  4096),
        "CausticBH": ("caustic_blur_h_kernel",                     48,    0,   0,   0,  4096),
        "CausticBV": ("caustic_blur_v_kernel",                     48,    0,   0,   0,  4096),
        "CausticSh": ("eval_caustic_felt_kernel",                  64,    0,   0,   0,  4096),
        "SvgfDemod": ("cuda_svgf_demod_kernel",                    48,    0,   0,   0,  4096),
        "SvgfTemp":  ("cuda_svgf_temporal_kernel",                128,    0,   0,   0,  4096),
    },
    "led_direct": {
        "LedBake":   ("bake_static_led_kernel",                   255,  320,   0,   0,  4096),
        "LedMat":    ("build_static_mat_cache_kernel",            168,  256,   0,   0,  4096),
        "LedAnalyt": ("eval_led_analytic_kernel",                 128,  256,   0,   0,  4096),
        "ReSTIR_R1": ("restir_di_init_temporal_kernel",           168,  256,   0,   0,  4096),
        "ReSTIR_R2": ("restir_di_spatial_shade_kernel",           168,  256,   0,   0,  4096),
        "LedMerge":  ("merge_led_direct_kernel",                   48,    0,   0,   0,  4096),
        "LedOwned":  ("compute_led_owned_kernel",                  48,    0,   0,   0,  4096),
    },
    "walr": {
        "WalrLite":  ("cuda_walr_lite_kernel",                     96,  128,   0,   0,  8192),
        "WalrRemod": ("cuda_walr_remod_kernel",                    96,  128,   0,   0,  4096),
    },
    "kpcn": {
        "KpcnPredH":  ("kpcn_sm90_predict_apply_h_kernel",         96,  128,   0,   0, 32768),
        "KpcnApplyV": ("kpcn_sm90_apply_v_remod_kernel",           64,   64,   0,   0,  4096),
        "Kpcn2Pred":  ("cuda_kpcn2_pred_kernel",                   96,  128,   0,   0, 32768),
        "Kpcn2Apply": ("cuda_kpcn2_apply_kernel",                  64,   64,   0,   0,  4096),
    },
    "neyman": {
        "NeymanPlan": ("cuda_neyman_plan_kernel",                  64,    0,   0,   0,  4096),
        "NeymanDual": ("cuda_neyman_update_dual_kernel",           32,    0,   0,   0,  4096),
    },
    "wavefront": {
        "WfReset":    ("wf_reset_frame_kernel",                    32,    0,   0,   0,  4096),
        "WfPrep":     ("wf_prep_bounce_kernel",                    32,    0,   0,   0,  4096),
        "WfClamp":    ("wf_finalize_clamp_kernel",                 32,    0,   0,   0,  4096),
        "WfGenIsD0":  ("wf_gen_isect_d0_kernel",                  168,  256,   0,   0,  4096),
        "WfGlass":    ("wf_shade_glass_kernel",                   128,   64,   0,   0,  4096),
        "WfShEdge":   ("wf_shadow_edge_kernel",                    96,  128,   0,   0,  4096),
        "WfShOvh":    ("wf_shadow_overhead_kernel",                96,  128,   0,   0,  4096),
        "WfIsBnc":    ("wf_intersect_bnc_kernel",                 168,  256,   0,   0,  4096),
        "WfFastFelt": ("wf_shade_d0_fast_felt_kernel",            128,  128,   0,   0,  4096),
        "WfFastD0":   ("wf_shade_d0_fast_kernel",                 168,  384,   0,   0,  4096),
        "WfPenD0":    ("wf_shade_d0_penumbra_kernel",             168,  576,   0,   0,  4096),
        "WfOpqD0":    ("wf_shade_opaque_d0_kernel",               168,  576,   0,   0,  4096),
        "WfOpqBnc":   ("wf_shade_opaque_bnc_kernel",              128,  320,   0,   0,  4096),
    },
}

# Backward-compatible flat alias for existing callers/imports.
KERNEL_BUDGETS = {
    k: v[:5] for k, v in PROFILE_BUDGETS["core"].items()
}

# Catch-all guardrail for any unbudgeted sm_90 entry kernel (prevents silent new-kernel spill regressions).
UNBUDGETED_CAP = (168, 256, 0, 0, 49152)

TARGET_ARCH = "sm_90"


def parse_ptxas_entries(path: Path) -> list[tuple[str, int, int, int, int, int, int]]:
    """Return list of (mangled_name, regs, stack, spill_st, spill_ld, smem, cmem0) for TARGET_ARCH."""
    text = path.read_text(encoding="utf-8", errors="replace")
    entries: list[tuple[str, int, int, int, int, int, int]] = []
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
            raise ValueError(f"{path}: incomplete sm_90 ptxas record for entry '{name}'")
        m_smem = re.search(r"(\d+)\s+bytes\s+smem", block)
        m_cmem = re.search(r"(\d+)\s+bytes\s+cmem\[0\]", block)
        entries.append((
            name,
            int(m_reg.group(1)),
            int(m_stk.group(1)),
            int(m_stk.group(2)),
            int(m_stk.group(3)),
            int(m_smem.group(1)) if m_smem else 0,
            int(m_cmem.group(1)) if m_cmem else 0,
        ))
    return entries


def parse_ptxas_log(path: Path, budgets: dict[str, tuple[str, int, int, int, int, int]] | None = None):
    active = budgets if budgets is not None else PROFILE_BUDGETS["core"]
    found: dict[str, tuple[int, int, int, int, int, int]] = {}
    unmatched: list[tuple[str, int, int, int, int, int, int]] = []
    for entry in parse_ptxas_entries(path):
        name, r, stk, st, ld, smem, cmem = entry
        hit = False
        for label, (substr, *_limits) in active.items():
            if substr in name:
                hit = True
                if label in found:
                    p = found[label]
                    found[label] = (
                        max(p[0], r), max(p[1], stk), max(p[2], st),
                        max(p[3], ld), max(p[4], smem), max(p[5], cmem),
                    )
                else:
                    found[label] = (r, stk, st, ld, smem, cmem)
        if not hit:
            unmatched.append(entry)
    return found, unmatched


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Static sm_90 ptxas budget gate")
    ap.add_argument("--profiles", default="core,led_direct,walr,kpcn,neyman,wavefront",
                    help="Comma-separated budget profiles (core,led_direct,walr,kpcn,neyman,wavefront)")
    ap.add_argument("--baseline", default=None, help="Optional baseline JSON to report deltas")
    ap.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    ap.add_argument("--strict-unbudgeted", action="store_true",
                    help="Enforce catch-all guardrail on every unmatched entry kernel")
    ap.add_argument("logs", nargs="+", help="ptxas -v log files")
    args = ap.parse_args(argv[1:])

    budgets: dict[str, tuple[str, int, int, int, int, int]] = {}
    for prof in [p.strip() for p in args.profiles.split(",") if p.strip()]:
        if prof not in PROFILE_BUDGETS:
            print(f"ERROR: unknown profile '{prof}' (valid: {list(PROFILE_BUDGETS)})", file=sys.stderr)
            return 2
        budgets.update(PROFILE_BUDGETS[prof])

    baseline = json.loads(Path(args.baseline).read_text()) if args.baseline else {}
    report: dict[str, dict] = {}
    failed = 0
    for arg in args.logs:
        p = Path(arg)
        if not p.is_file():
            print(f"=== {arg} === MISSING FILE", file=sys.stderr)
            failed += 1
            continue
        found, unmatched = parse_ptxas_log(p, budgets)
        print(f"=== {p.name} ({TARGET_ARCH}, profiles={args.profiles}) ===")
        file_rep: dict[str, dict] = {}
        base_file = baseline.get(p.name, {})
        for label, (_substr, max_r, max_stk, max_st, max_ld, max_smem) in budgets.items():
            if label not in found:
                print(f"  {label:10s}: MISSING")
                failed += 1
                continue
            r, stk, st, ld, smem, cmem = found[label]
            ok = (r <= max_r and stk <= max_stk and st <= max_st and ld <= max_ld and smem <= max_smem)
            status = "OK" if ok else "FAIL"
            if not ok:
                failed += 1
            delta = ""
            if label in base_file:
                b = base_file[label]
                dr, dst, dld = r - b["r"], st - b["st"], ld - b["ld"]
                if dr or dst or dld:
                    delta = f" (Δr={dr:+d}, Δsp={dst:+d}/{dld:+d})"
            smem_s = f" | smem={smem:5d}B/{max_smem}" if smem > 0 or max_smem > 4096 else ""
            print(
                f"  {label:10s}: {r:3d}r/{max_r:3d} | stk={stk:4d}B/{max_stk:4d} "
                f"| spill={st:4d}/{ld:4d} (cap {max_st}/{max_ld}){smem_s}{delta} [{status}]"
            )
            file_rep[label] = {"r": r, "stk": stk, "st": st, "ld": ld, "smem": smem, "cmem": cmem, "ok": ok}

        # Check unmatched kernels against catch-all cap (skip known legacy C0/render_pixels variants)
        legacy_ignore = ("render_pixelsILb", "sample_felt_anchors", "coarsen_felt", "blend_felt")
        bad_unmatched = []
        for name, r, stk, st, ld, smem, _cmem in unmatched:
            if any(ig in name for ig in legacy_ignore):
                continue
            if r > UNBUDGETED_CAP[0] or stk > UNBUDGETED_CAP[1] or st > UNBUDGETED_CAP[2] or ld > UNBUDGETED_CAP[3] or smem > UNBUDGETED_CAP[4]:
                bad_unmatched.append((name, r, stk, st, ld, smem))
        if bad_unmatched:
            tag = "FAIL" if args.strict_unbudgeted else "WARN"
            if args.strict_unbudgeted:
                failed += len(bad_unmatched)
            for name, r, stk, st, ld, smem in bad_unmatched:
                print(f"  [UNBUDGETED {tag}] {name[:60]}: {r}r stk={stk}B spill={st}/{ld} smem={smem}B")
        report[p.name] = file_rep

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

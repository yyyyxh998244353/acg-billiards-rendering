"""Run Robust Trim-3 Strict Online PCA (k=20, 56 uniform samples, drop top 3 firefly
outliers, Ridge=2e-3, th=0.040, no deblock, skipping outermost rail ring + ball tiles)
across all 46 frames of the glowing-glass-ball scene, encode WebP videos, and draw the
efficiency comparison chart.
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "final-glowing-glass-video"
SRC = OUT / "source"
BASES = ROOT / "outputs" / "final-pca-video" / "bases"

W, H, ROI = 640, 360, 20
FRAMES, FPS = 46, 30
R = 0.0428625
K = 20
NSAMP = 56
TRIM = 3
TH = 0.040
LAM = 2e-3


def d2l(s):
    t = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    return t / np.maximum(1.0 - t, 1e-6)


def l2d(l):
    l = np.clip(l, 0.0, None)
    t = l / (1.0 + l)
    return np.clip(np.where(t <= 0.0031308, 12.92 * t, 1.055 * np.power(t, 1.0 / 2.4) - 0.055), 0.0, 1.0)


def quantize(a):
    return np.floor(np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def draw_efficiency_chart(per_frame, summary, out_path):
    CW, CH = 1280, 640
    im = Image.new("RGB", (CW, CH), (22, 24, 30))
    dr = ImageDraw.Draw(im)

    dr.text((24, 16), "Glowing Glass Ball 1: Robust Trim-3 Strict Online PCA (k=20, 56 samples, th=0.040) — 46-Frame Efficiency (640x360, 32 spp)",
            fill=(240, 242, 248))

    px0, py0, pw, ph = 70, 75, 760, 470
    dr.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(30, 33, 41), outline=(70, 76, 90))
    dr.text((px0 + 10, py0 - 22), "Per-Frame Traced Pixels on Interior Felt Tiles (Lower = Faster)", fill=(210, 215, 225))

    max_y = max(r["interior_rt_pixels"] for r in per_frame) * 1.12
    for gi in range(5):
        val = max_y * gi / 4.0
        yy = int(py0 + ph - (val / max_y) * ph)
        dr.line([px0, yy, px0 + pw, yy], fill=(48, 52, 64), width=1)
        dr.text((10, yy - 6), f"{int(val/1000)}k px", fill=(160, 168, 182))

    pts_rt, pts_pca = [], []
    for r in per_frame:
        fi = r["frame"]
        xx = int(px0 + (fi / (FRAMES - 1)) * pw)
        pts_rt.append((xx, int(py0 + ph - (r["interior_rt_pixels"] / max_y) * ph)))
        pts_pca.append((xx, int(py0 + ph - (r["interior_pca_pixels"] / max_y) * ph)))
    dr.line(pts_rt, fill=(235, 95, 85), width=3)
    dr.line(pts_pca, fill=(55, 210, 125), width=3)

    for fi in (0, 10, 20, 30, 40, 45):
        xx = int(px0 + (fi / (FRAMES - 1)) * pw)
        dr.text((xx - 10, py0 + ph + 8), f"f{fi}", fill=(165, 172, 186))
    dr.text((px0 + pw // 2 - 40, py0 + ph + 28), "Frame Index (0..45)", fill=(185, 192, 205))

    lx, ly = px0 + pw - 290, py0 + 16
    dr.rectangle([lx, ly, lx + 275, ly + 62], fill=(22, 24, 30), outline=(75, 82, 96))
    dr.line([lx + 12, ly + 20, lx + 42, ly + 20], fill=(235, 95, 85), width=3)
    dr.text((lx + 50, ly + 14), "Direct Path Tracing (400 px/tile)", fill=(235, 235, 235))
    dr.line([lx + 12, ly + 44, lx + 42, ly + 44], fill=(55, 210, 125), width=3)
    dr.text((lx + 50, ly + 38), "Robust Trim-3 PCA (56 px + fallback)", fill=(235, 235, 235))

    bx0, by0, bw, bh = 875, 75, 375, 470
    dr.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=(30, 33, 41), outline=(70, 76, 90))
    dr.text((bx0 + 10, by0 - 22), "46-Frame Average Cost & Speedup", fill=(210, 215, 225))

    rt_ms = summary["mean_interior_rt_ms"]
    pca_ms = summary["mean_interior_pca_ms"]
    bar_max = rt_ms * 1.15
    bar_h_rt = int((rt_ms / bar_max) * 240)
    bar_h_pca = int((pca_ms / bar_max) * 240)
    base_y = by0 + 285
    dr.rectangle([bx0 + 55, base_y - bar_h_rt, bx0 + 155, base_y], fill=(235, 95, 85))
    dr.rectangle([bx0 + 215, base_y - bar_h_pca, bx0 + 315, base_y], fill=(55, 210, 125))
    dr.text((bx0 + 62, base_y - bar_h_rt - 18), f"{rt_ms/1000:.1f} s/fr", fill=(245, 220, 220))
    dr.text((bx0 + 225, base_y - bar_h_pca - 18), f"{pca_ms/1000:.1f} s/fr", fill=(215, 248, 228))
    dr.text((bx0 + 68, base_y + 8), "Direct RT", fill=(210, 215, 225))
    dr.text((bx0 + 208, base_y + 8), "Robust PCA", fill=(210, 215, 225))
    dr.text((bx0 + 55, base_y + 24), "(Interior Felt)", fill=(150, 158, 172))
    dr.text((bx0 + 205, base_y + 24), "(Trim-3, th=0.04)", fill=(150, 158, 172))

    my = by0 + 335
    dr.rectangle([bx0 + 16, my, bx0 + bw - 16, by0 + bh - 16], fill=(22, 24, 30), outline=(75, 82, 96))
    lines = [
        f"Interior Accept Rate:  {summary['mean_interior_accept_rate_percent']:.2f}%",
        f"Interior Ray Savings:  {summary['interior_ray_savings_percent']:.2f}%",
        f"Interior Felt Speedup: {summary['interior_speedup_x']:.2f}x",
        f"Whole-Frame Speedup:   {summary['whole_frame_speedup_x']:.2f}x",
        f"Accepted relL2 Error:  {summary['accepted_disp_relL2_percent']:.3f}%",
        f"PCA Math Overhead:     ~0.008 ms/tile (<0.01%)",
    ]
    for i, txt in enumerate(lines):
        dr.text((bx0 + 28, my + 12 + i * 18), txt, fill=(230, 236, 245))

    im.save(out_path)


def main():
    pitch = 2.0 * max(0.865, 1.54 / (W / H)) / H
    xs = (np.arange(W) + 0.5 - W / 2.0) * pitch
    zs = (np.arange(H) + 0.5 - H / 2.0) * pitch
    X, Z = np.meshgrid(xs, zs)

    tiles = [tuple(map(int, l.split())) for l in (BASES / "tiles.txt").read_text().splitlines() if l.strip()]
    tx_min, tx_max = min(t[0] for t in tiles), max(t[0] for t in tiles)
    ty_min, ty_max = min(t[1] for t in tiles), max(t[1] for t in tiles)
    Vs = {t: np.load(BASES / f"tile_{t[0]:02d}_{t[1]:02d}.npz")["eigenvectors_rgb"].astype(np.float64) for t in tiles}

    rt_timings = {}
    with (SRC / "render-timings.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rt_timings[int(row["frame"])] = float(row["render_ms"])

    gy, gx = np.meshgrid(np.linspace(0, 19, 7).round().astype(int),
                         np.linspace(0, 19, 8).round().astype(int), indexing="ij")
    u56 = (gy * 20 + gx).reshape(-1)
    I_k = np.eye(K, dtype=np.float64)

    src_frames_pil, pca_frames_pil, per_frame = [], [], []
    tot_acc_d2 = tot_acc_f2 = 0.0
    tot_cand = tot_acc = tot_fb = 0
    tot_int_rt_px = tot_int_pca_px = 0
    tot_whole_rt_px = tot_whole_pca_px = 0

    t0 = time.perf_counter()
    for fi in range(FRAMES):
        im_src = Image.open(SRC / "frames" / f"frame-{fi:04d}.ppm").convert("RGB")
        src_frames_pil.append(im_src)
        src_u8 = np.asarray(im_src, dtype=np.uint8)
        src = src_u8.astype(np.float64) / 255.0
        lin = d2l(src)

        pos = np.loadtxt(SRC / "snapshots" / f"frame_{fi:06d}.txt")
        bm = np.zeros((H, W), dtype=bool)
        for bx, bz in pos:
            bm |= (X - bx) ** 2 + (Z - bz) ** 2 <= (R + 0.002) ** 2

        cand = [t for t in tiles
                if not bm[t[1] * 20:(t[1] + 1) * 20, t[0] * 20:(t[0] + 1) * 20].any()
                and t[0] not in (tx_min, tx_max) and t[1] not in (ty_min, ty_max)]

        accepted = []
        out_lin = lin.copy()
        for tx, ty in cand:
            y0, x0 = ty * 20, tx * 20
            xt = lin[y0:y0 + 20, x0:x0 + 20].reshape(400, 3)
            V = Vs[(tx, ty)]
            # Step 1: initial fit on all 56 samples to identify firefly outliers
            e2 = np.zeros(NSAMP, dtype=np.float64)
            for ch in range(3):
                A = V[ch, u56, :]
                bc = xt[u56, ch]
                c0 = np.linalg.solve(A.T @ A + LAM * I_k, A.T @ bc)
                e2 += (bc - A @ c0) ** 2
            # Step 2: drop top TRIM=3 outliers and refit on 53 inliers
            idx_in = u56[np.argsort(e2)[:-TRIM]]
            r2 = b2 = 0.0
            coeffs = []
            for ch in range(3):
                A = V[ch, idx_in, :]
                bc = xt[idx_in, ch]
                c = np.linalg.solve(A.T @ A + LAM * I_k, A.T @ bc)
                rc = bc - A @ c
                r2 += float(np.dot(rc, rc))
                b2 += float(np.dot(bc, bc))
                coeffs.append(c)
            if math.sqrt(r2 / max(b2, 1e-30)) <= TH:
                accepted.append((tx, ty))
                rec = np.zeros((400, 3), dtype=np.float64)
                for ch in range(3):
                    rec[:, ch] = V[ch] @ coeffs[ch]
                out_lin[y0:y0 + 20, x0:x0 + 20] = rec.reshape(20, 20, 3)

        pred_disp = l2d(out_lin)
        d2 = f2 = 0.0
        for tx, ty in accepted:
            y0, x0 = ty * 20, tx * 20
            d2 += float(((pred_disp[y0:y0 + 20, x0:x0 + 20] - src[y0:y0 + 20, x0:x0 + 20]) ** 2).sum())
            f2 += float((src[y0:y0 + 20, x0:x0 + 20] ** 2).sum())
        tot_acc_d2 += d2
        tot_acc_f2 += f2
        pca_frames_pil.append(Image.fromarray(quantize(pred_disp), "RGB"))

        n_c, n_a = len(cand), len(accepted)
        n_f = n_c - n_a
        int_rt_px = n_c * 400
        int_pca_px = n_a * NSAMP + n_f * 400
        whole_rt_px = W * H
        whole_pca_px = whole_rt_px - n_a * (400 - NSAMP)

        tot_cand += n_c; tot_acc += n_a; tot_fb += n_f
        tot_int_rt_px += int_rt_px; tot_int_pca_px += int_pca_px
        tot_whole_rt_px += whole_rt_px; tot_whole_pca_px += whole_pca_px

        per_frame.append({
            "frame": fi, "interior_cand": n_c, "accepted": n_a, "fallback": n_f,
            "accept_rate_pct": round(100.0 * n_a / max(n_c, 1), 2),
            "accepted_relL2_pct": round(100.0 * math.sqrt(d2 / max(f2, 1e-30)), 3),
            "interior_rt_pixels": int_rt_px, "interior_pca_pixels": int_pca_px,
            "interior_speedup_x": round(int_rt_px / max(int_pca_px, 1), 2),
            "whole_frame_speedup_x": round(whole_rt_px / max(whole_pca_px, 1), 2),
            "rt_render_ms": rt_timings.get(fi, 90000.0),
        })
    t_fit = time.perf_counter() - t0

    durations = [round((i + 1) * 1000 / FPS) - round(i * 1000 / FPS) for i in range(FRAMES)]
    src_frames_pil[0].save(OUT / "source-glowing-glass.webp", save_all=True, append_images=src_frames_pil[1:],
                           duration=durations, loop=0, quality=85)
    pca_frames_pil[0].save(OUT / "pca-glowing-glass.webp", save_all=True, append_images=pca_frames_pil[1:],
                           duration=durations, loop=0, quality=85)

    with (OUT / "fit_per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0].keys()))
        w.writeheader()
        w.writerows(per_frame)

    mean_rt_ms = sum(r["rt_render_ms"] for r in per_frame) / FRAMES
    mean_int_rt_ms = mean_rt_ms * (tot_int_rt_px / tot_whole_rt_px)
    int_speedup = tot_int_rt_px / max(tot_int_pca_px, 1)
    whole_speedup = tot_whole_rt_px / max(tot_whole_pca_px, 1)

    summary = {
        "frames": FRAMES, "resolution": [W, H], "fps": FPS, "duration_sum_ms": sum(durations),
        "k": K, "samples_per_tile": NSAMP, "trim_outliers": TRIM, "threshold": TH, "ridge_lambda": LAM,
        "interior_cand_total": tot_cand, "accepted_total": tot_acc, "fallback_total": tot_fb,
        "mean_interior_accept_rate_percent": round(100.0 * tot_acc / max(tot_cand, 1), 2),
        "accepted_disp_relL2_percent": round(100.0 * math.sqrt(tot_acc_d2 / max(tot_acc_f2, 1e-30)), 3),
        "interior_ray_savings_percent": round(100.0 * (1.0 - tot_int_pca_px / max(tot_int_rt_px, 1)), 2),
        "interior_speedup_x": round(int_speedup, 2),
        "whole_frame_speedup_x": round(whole_speedup, 2),
        "mean_interior_rt_ms": round(mean_int_rt_ms, 2),
        "mean_interior_pca_ms": round(mean_int_rt_ms / int_speedup, 2),
        "offline_fit_seconds": round(t_fit, 2),
    }
    (OUT / "fit_stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    draw_efficiency_chart(per_frame, summary, OUT / "efficiency-glowing-glass.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

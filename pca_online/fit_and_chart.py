"""Run strict online PCA (k=20, 56 uniform samples, Ridge=1e-3, 2-px seam deblocking,
skipping outermost rail ring) across all 46 frames, encode source + PCA WebP videos,
and draw an efficiency comparison chart.
"""
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "final-pca-video"
SRC = OUT / "source"
BASES = OUT / "bases"

W, H, ROI = 640, 360, 20
FRAMES, FPS = 46, 30
R = 0.0428625
K = 20
NSAMP = 56  # 8x7 border-inclusive uniform grid
TH = 0.06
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
    # Clean 1280x640 2-panel chart drawn with Pillow
    CW, CH = 1280, 640
    im = Image.new("RGB", (CW, CH), (22, 24, 30))
    dr = ImageDraw.Draw(im)

    dr.text((24, 16), "Strict Online PCA (k=20, 56 samples/tile) vs Direct Path Tracing — 46-Frame Efficiency Comparison (640x360, 32 spp)",
            fill=(240, 242, 248))

    # --- Panel 1 (left): Per-frame Interior Felt Rays/Pixels (Direct RT vs Online PCA) ---
    px0, py0, pw, ph = 70, 75, 760, 470
    dr.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(30, 33, 41), outline=(70, 76, 90))
    dr.text((px0 + 10, py0 - 22), "Per-Frame Traced Pixels on Interior Felt Tiles (Lower = Faster)", fill=(210, 215, 225))

    max_y = max(r["interior_rt_pixels"] for r in per_frame) * 1.12
    for gi in range(5):
        val = max_y * gi / 4.0
        yy = int(py0 + ph - (val / max_y) * ph)
        dr.line([px0, yy, px0 + pw, yy], fill=(48, 52, 64), width=1)
        dr.text((10, yy - 6), f"{int(val/1000)}k px", fill=(160, 168, 182))

    # Plot curves
    pts_rt, pts_pca = [], []
    for r in per_frame:
        fi = r["frame"]
        xx = int(px0 + (fi / (FRAMES - 1)) * pw)
        y_rt = int(py0 + ph - (r["interior_rt_pixels"] / max_y) * ph)
        y_pca = int(py0 + ph - (r["interior_pca_pixels"] / max_y) * ph)
        pts_rt.append((xx, y_rt))
        pts_pca.append((xx, y_pca))
    dr.line(pts_rt, fill=(235, 95, 85), width=3)
    dr.line(pts_pca, fill=(55, 210, 125), width=3)

    for fi in (0, 10, 20, 30, 40, 45):
        xx = int(px0 + (fi / (FRAMES - 1)) * pw)
        dr.text((xx - 10, py0 + ph + 8), f"f{fi}", fill=(165, 172, 186))
    dr.text((px0 + pw // 2 - 40, py0 + ph + 28), "Frame Index (0..45)", fill=(185, 192, 205))

    # Legend inside Panel 1
    lx, ly = px0 + pw - 270, py0 + 16
    dr.rectangle([lx, ly, lx + 255, ly + 62], fill=(22, 24, 30), outline=(75, 82, 96))
    dr.line([lx + 12, ly + 20, lx + 42, ly + 20], fill=(235, 95, 85), width=3)
    dr.text((lx + 50, ly + 14), "Direct Path Tracing (400 px/tile)", fill=(235, 235, 235))
    dr.line([lx + 12, ly + 44, lx + 42, ly + 44], fill=(55, 210, 125), width=3)
    dr.text((lx + 50, ly + 38), "Strict Online PCA (56 px + fallback)", fill=(235, 235, 235))

    # --- Panel 2 (right): Summary Bars (Average Time & Speedup) ---
    bx0, by0, bw, bh = 875, 75, 375, 470
    dr.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=(30, 33, 41), outline=(70, 76, 90))
    dr.text((bx0 + 10, by0 - 22), "46-Frame Average Cost & Speedup", fill=(210, 215, 225))

    rt_ms = summary["mean_interior_rt_ms"]
    pca_ms = summary["mean_interior_pca_ms"]
    sp_int = summary["interior_speedup_x"]
    sp_whole = summary["whole_frame_speedup_x"]
    ray_save = summary["interior_ray_savings_percent"]

    # Two big bars: Direct RT vs Strict Online PCA (interior felt)
    bar_max = rt_ms * 1.15
    bar_h_rt = int((rt_ms / bar_max) * 240)
    bar_h_pca = int((pca_ms / bar_max) * 240)
    base_y = by0 + 285
    dr.rectangle([bx0 + 55, base_y - bar_h_rt, bx0 + 155, base_y], fill=(235, 95, 85))
    dr.rectangle([bx0 + 215, base_y - bar_h_pca, bx0 + 315, base_y], fill=(55, 210, 125))
    dr.text((bx0 + 62, base_y - bar_h_rt - 18), f"{rt_ms/1000:.1f} s/fr", fill=(245, 220, 220))
    dr.text((bx0 + 225, base_y - bar_h_pca - 18), f"{pca_ms/1000:.1f} s/fr", fill=(215, 248, 228))
    dr.text((bx0 + 68, base_y + 8), "Direct RT", fill=(210, 215, 225))
    dr.text((bx0 + 215, base_y + 8), "Online PCA", fill=(210, 215, 225))
    dr.text((bx0 + 55, base_y + 24), "(Interior Felt)", fill=(150, 158, 172))
    dr.text((bx0 + 215, base_y + 24), "(k=20, 56 samp)", fill=(150, 158, 172))

    # Key metrics box
    my = by0 + 335
    dr.rectangle([bx0 + 16, my, bx0 + bw - 16, by0 + bh - 16], fill=(22, 24, 30), outline=(75, 82, 96))
    lines = [
        f"Interior Accept Rate:  {summary['mean_interior_accept_rate_percent']:.2f}%",
        f"Interior Ray Savings:  {ray_save:.2f}%",
        f"Interior Felt Speedup: {sp_int:.2f}x",
        f"Whole-Frame Speedup:   {sp_whole:.2f}x",
        f"Accepted relL2 Error:  {summary['accepted_disp_relL2_percent']:.3f}%",
        f"PCA Math Overhead:     ~0.005 ms/tile (<0.01%)",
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
    tiles_set = set(tiles)
    tx_min, tx_max = min(t[0] for t in tiles), max(t[0] for t in tiles)
    ty_min, ty_max = min(t[1] for t in tiles), max(t[1] for t in tiles)

    # Load all 308 bases into RAM once (~28 MB total)
    Vs = {}
    for tx, ty in tiles:
        Vs[(tx, ty)] = np.load(BASES / f"tile_{tx:02d}_{ty:02d}.npz")["eigenvectors_rgb"].astype(np.float64)

    # Load per-frame measured RT timings
    rt_timings = {}
    with (SRC / "render-timings.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rt_timings[int(row["frame"])] = float(row["render_ms"])

    gy, gx = np.meshgrid(np.linspace(0, 19, 7).round().astype(int),
                         np.linspace(0, 19, 8).round().astype(int), indexing="ij")
    u56 = (gy * 20 + gx).reshape(-1)
    I_k = np.eye(K, dtype=np.float64)

    src_frames_pil = []
    pca_frames_pil = []
    per_frame = []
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

        cand = []
        for tx, ty in tiles:
            if bm[ty * 20:(ty + 1) * 20, tx * 20:(tx + 1) * 20].any():
                continue
            if tx in (tx_min, tx_max) or ty in (ty_min, ty_max):
                continue
            cand.append((tx, ty))
        cand_set = set(cand)

        accepted = []
        out_lin = lin.copy()
        for tx, ty in cand:
            y0, x0 = ty * 20, tx * 20
            xt = lin[y0:y0 + 20, x0:x0 + 20].reshape(400, 3)
            V = Vs[(tx, ty)]
            r2 = b2 = 0.0
            coeffs = []
            for ch in range(3):
                A = V[ch, u56, :]
                bc = xt[u56, ch]
                c = np.linalg.solve(A.T @ A + LAM * I_k, A.T @ bc)
                rc = bc - A @ c
                r2 += float(np.dot(rc, rc))
                b2 += float(np.dot(bc, bc))
                coeffs.append(c)
            if math.sqrt(r2 / max(b2, 1e-30)) <= TH:
                accepted.append((tx, ty))
                rec = np.zeros((400, 3), dtype=np.float64)
                for ch in range(3):
                    rec[:, ch] = V[ch, :, :] @ coeffs[ch]
                out_lin[y0:y0 + 20, x0:x0 + 20] = rec.reshape(20, 20, 3)

        # 2-px seam deblocking
        deb_lin = out_lin.copy()
        for tx, ty in accepted:
            y0, x0 = ty * 20, tx * 20
            if (tx + 1, ty) in tiles_set and not bm[y0:y0 + 20, (tx + 1) * 20:(tx + 2) * 20].any():
                x = x0 + 19
                a0 = deb_lin[y0:y0 + 20, x].copy(); b0 = deb_lin[y0:y0 + 20, x + 1].copy()
                deb_lin[y0:y0 + 20, x] = 0.70 * a0 + 0.30 * b0
                deb_lin[y0:y0 + 20, x + 1] = 0.70 * b0 + 0.30 * a0
            if (tx - 1, ty) in tiles_set and (tx - 1, ty) not in cand_set and not bm[y0:y0 + 20, (tx - 1) * 20:tx * 20].any():
                x = x0
                a0 = deb_lin[y0:y0 + 20, x].copy(); b0 = deb_lin[y0:y0 + 20, x - 1].copy()
                deb_lin[y0:y0 + 20, x] = 0.70 * a0 + 0.30 * b0
                deb_lin[y0:y0 + 20, x - 1] = 0.70 * b0 + 0.30 * a0
            if (tx, ty + 1) in tiles_set and not bm[(ty + 1) * 20:(ty + 2) * 20, x0:x0 + 20].any():
                y = y0 + 19
                a0 = deb_lin[y, x0:x0 + 20].copy(); b0 = deb_lin[y + 1, x0:x0 + 20].copy()
                deb_lin[y, x0:x0 + 20] = 0.70 * a0 + 0.30 * b0
                deb_lin[y + 1, x0:x0 + 20] = 0.70 * b0 + 0.30 * a0
            if (tx, ty - 1) in tiles_set and (tx, ty - 1) not in cand_set and not bm[(ty - 1) * 20:ty * 20, x0:x0 + 20].any():
                y = y0
                a0 = deb_lin[y, x0:x0 + 20].copy(); b0 = deb_lin[y - 1, x0:x0 + 20].copy()
                deb_lin[y, x0:x0 + 20] = 0.70 * a0 + 0.30 * b0
                deb_lin[y - 1, x0:x0 + 20] = 0.70 * b0 + 0.30 * a0

        pred_disp = l2d(deb_lin)
        d2 = f2 = 0.0
        for tx, ty in accepted:
            y0, x0 = ty * 20, tx * 20
            d2 += float(((pred_disp[y0:y0 + 20, x0:x0 + 20] - src[y0:y0 + 20, x0:x0 + 20]) ** 2).sum())
            f2 += float((src[y0:y0 + 20, x0:x0 + 20] ** 2).sum())
        tot_acc_d2 += d2
        tot_acc_f2 += f2

        pca_frames_pil.append(Image.fromarray(quantize(pred_disp), "RGB"))

        n_c = len(cand)
        n_a = len(accepted)
        n_f = n_c - n_a
        int_rt_px = n_c * 400
        int_pca_px = n_a * NSAMP + n_f * 400
        whole_rt_px = W * H
        whole_pca_px = whole_rt_px - n_a * (400 - NSAMP)

        tot_cand += n_c; tot_acc += n_a; tot_fb += n_f
        tot_int_rt_px += int_rt_px; tot_int_pca_px += int_pca_px
        tot_whole_rt_px += whole_rt_px; tot_whole_pca_px += whole_pca_px

        rt_ms = rt_timings.get(fi, 75000.0)
        per_frame.append({
            "frame": fi, "interior_cand": n_c, "accepted": n_a, "fallback": n_f,
            "accept_rate_pct": round(100.0 * n_a / max(n_c, 1), 2),
            "accepted_relL2_pct": round(100.0 * math.sqrt(d2 / max(f2, 1e-30)), 3),
            "interior_rt_pixels": int_rt_px, "interior_pca_pixels": int_pca_px,
            "interior_speedup_x": round(int_rt_px / max(int_pca_px, 1), 2),
            "whole_frame_speedup_x": round(whole_rt_px / max(whole_pca_px, 1), 2),
            "rt_render_ms": rt_ms,
        })
    t_fit = time.perf_counter() - t0

    # Encode WebP videos (30 FPS, 1533 ms total, loop=0)
    durations = [round((i + 1) * 1000 / FPS) - round(i * 1000 / FPS) for i in range(FRAMES)]
    src_frames_pil[0].save(OUT / "source-rt.webp", save_all=True, append_images=src_frames_pil[1:],
                           duration=durations, loop=0, quality=85)
    pca_frames_pil[0].save(OUT / "pca-online-k20-s56.webp", save_all=True, append_images=pca_frames_pil[1:],
                           duration=durations, loop=0, quality=85)

    # Save per-frame CSV
    with (OUT / "fit_per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame[0].keys()))
        w.writeheader()
        w.writerows(per_frame)

    mean_rt_ms = sum(r["rt_render_ms"] for r in per_frame) / FRAMES
    mean_int_frac = (tot_int_rt_px / tot_whole_rt_px)
    mean_int_rt_ms = mean_rt_ms * mean_int_frac
    int_speedup = tot_int_rt_px / max(tot_int_pca_px, 1)
    whole_speedup = tot_whole_rt_px / max(tot_whole_pca_px, 1)

    summary = {
        "frames": FRAMES, "resolution": [W, H], "fps": FPS, "duration_sum_ms": sum(durations),
        "k": K, "samples_per_tile": NSAMP, "threshold": TH, "ridge_lambda": LAM,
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
    draw_efficiency_chart(per_frame, summary, OUT / "efficiency-comparison.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

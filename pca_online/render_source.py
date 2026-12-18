"""Render 46 frames (640x360, 32 spp) with an ACG_SCENE_LHF=1 renderer in parallel chunks."""
import argparse
import csv
import io
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "final-pca-video" / "source"
SPP = 32
WIDTH, HEIGHT = 640, 360


def resolve_render_bin(explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_bin = os.environ.get("ACG_PCA_RENDER_BIN")
    if env_bin:
        return Path(env_bin).expanduser().resolve()
    for candidate in (
        ROOT / "render_lhf",
        ROOT / "render_live",
        Path("/tmp/render_live"),
    ):
        if candidate.is_file() and os.access(str(candidate), os.X_OK):
            return candidate.resolve()
    raise FileNotFoundError(
        "No executable ACG_SCENE_LHF=1 renderer found. Build one with "
        "`./scripts/run_live_pt.sh mac --scene lhf --build-only` or pass --bin <path>."
    )


def run_chunk(args):
    i, start, end, exe, out_dir, width, height, spp = args
    manifest = out_dir / "manifests" / f"chunk-{i}.txt"
    log_csv = out_dir / "logs" / f"chunk-{i}.csv"
    log_txt = out_dir / "logs" / f"chunk-{i}.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ACG_")}
    cmd = [str(exe), "2", str(width), str(height), str(spp), "--sequence", "0", str(manifest)]
    t0 = time.perf_counter()
    with log_csv.open("wb") as out, log_txt.open("wb") as err:
        subprocess.run(cmd, stdout=out, stderr=err, env=env, check=True)
    return i, end - start, time.perf_counter() - t0


def read_rows(path):
    raw = path.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", dest="render_bin", default=None,
                        help="Path to ACG_SCENE_LHF=1 renderer binary (or set ACG_PCA_RENDER_BIN)")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output directory containing chunks.json")
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--spp", type=int, default=SPP)
    args = parser.parse_args()

    exe = resolve_render_bin(args.render_bin)
    out_dir = Path(args.out).expanduser().resolve()
    meta = json.loads((out_dir / "chunks.json").read_text(encoding="utf-8"))
    chunks = [(i, s, e, exe, out_dir, args.width, args.height, args.spp) for i, (s, e) in enumerate(meta["chunks"])]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        for i, count, sec in sorted(pool.map(run_chunk, chunks)):
            print(f"chunk {i}: {count} frames in {sec:.1f}s", flush=True)
    wall = time.perf_counter() - t0

    combined = []
    for i, s, e, *_ in chunks:
        rows = read_rows(out_dir / "logs" / f"chunk-{i}.csv")
        for off, row in enumerate(rows):
            combined.append({
                "frame": s + off, "chunk": i, "spp": int(row["spp"]),
                "render_ms": float(row["render_ms"]), "total_wall_ms": float(row["total_wall_ms"]),
            })
    combined.sort(key=lambda r: r["frame"])
    with (out_dir / "render-timings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "chunk", "spp", "render_ms", "total_wall_ms"])
        w.writeheader()
        w.writerows(combined)
    summary = {
        "frames": len(combined), "spp": args.spp, "resolution": [args.width, args.height],
        "render_wall_seconds": round(wall, 2),
        "mean_render_ms_per_frame": round(sum(r["render_ms"] for r in combined) / len(combined), 2),
        "renderer": str(exe),
        "edge_light_gain": 1.50, "main_light_gain": 0.21, "ball_radius_m": 0.0428625,
        "glass_ball_slots": [1, 6, 9, 14],
    }
    (out_dir / "render-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Sampling layouts over a 20x20 tile used for the strict online PCA fit.

- old56: uniform 8x7 border-inclusive grid (56 points, 26 on tile border).
- new70: 40 perimeter points (11 evenly spaced per side, corners included) + 30 interior
  points (6x5 grid strictly inside). 57% of samples lie on tile edges/corners, which
  strongly constrains per-tile border error and reduces visible 20x20 tile seams.
- new90_24: 90 samples on a 24x24 overlapping window (20x20 core + 2-px halo):
  48 perimeter points (13 per side incl. corners) + 42 interior points (7x6).

Additional 24x24 layouts for comparison (all 90 samples unless noted):
- uniform90_24: uniform 10x9 grid over [0,23]^2 (36 perimeter + 54 interior).
- edge60_24: 60 perimeter (16 per side) + 30 interior (6x5).
- edge72_24: 72 perimeter (19 per side) + 18 interior (6x3).
- halton90_24: 4 corners + Halton(2,3) low-discrepancy points, deduplicated.
- stagger90_24: 48 perimeter + staggered 7x6 interior grid.
- new120_24: 48 perimeter + 8x9 interior grid (120 samples total).
"""
import numpy as np


def old56():
    gy, gx = np.meshgrid(
        np.linspace(0, 19, 7).round().astype(int),
        np.linspace(0, 19, 8).round().astype(int),
        indexing="ij",
    )
    return (gy * 20 + gx).reshape(-1)


def new70():
    side = np.round(np.linspace(0, 19, 11)).astype(int)
    pts = set()
    for t in side:
        pts.add((0, int(t)))
        pts.add((19, int(t)))
        pts.add((int(t), 0))
        pts.add((int(t), 19))
    xi = np.round(np.linspace(2, 17, 6)).astype(int)
    yi = np.round(np.linspace(2, 17, 5)).astype(int)
    for y in yi:
        for x in xi:
            pts.add((int(x), int(y)))
    pts = sorted(pts)
    idx = np.array([y * 20 + x for x, y in pts], dtype=int)
    assert len(idx) == 70 and len(set(idx.tolist())) == 70, len(idx)
    return idx


def new90_24():
    """90 samples on a 24x24 window (20x20 core + 2-px halo): 48 perimeter + 42 interior."""
    side = np.round(np.linspace(0, 23, 13)).astype(int)  # 13 per side incl corners -> 48 unique
    pts = set()
    for t in side:
        pts.add((0, int(t)))
        pts.add((23, int(t)))
        pts.add((int(t), 0))
        pts.add((int(t), 23))
    xi = np.round(np.linspace(2, 21, 7)).astype(int)
    yi = np.round(np.linspace(2, 21, 6)).astype(int)
    for y in yi:
        for x in xi:
            pts.add((int(x), int(y)))
    pts = sorted(pts)
    idx = np.array([y * 24 + x for x, y in pts], dtype=int)
    assert len(idx) == 90 and len(set(idx.tolist())) == 90, len(idx)
    return idx


def _rim_interior(side, xi, yi):
    pts = set()
    for t in side:
        pts.add((0, int(t)))
        pts.add((23, int(t)))
        pts.add((int(t), 0))
        pts.add((int(t), 23))
    for y in yi:
        for x in xi:
            pts.add((int(x), int(y)))
    return sorted(pts)


def _to_idx(pts, expected):
    idx = np.array([y * 24 + x for x, y in pts], dtype=int)
    assert len(idx) == expected and len(set(idx.tolist())) == expected, (len(idx), expected)
    return idx


def uniform90_24():
    xs = np.round(np.linspace(0, 23, 10)).astype(int)
    ys = np.round(np.linspace(0, 23, 9)).astype(int)
    pts = sorted({(int(x), int(y)) for y in ys for x in xs})
    return _to_idx(pts, 90)


def edge60_24():
    side = np.round(np.linspace(0, 23, 16)).astype(int)
    pts = _rim_interior(side, np.round(np.linspace(3, 20, 6)).astype(int),
                        np.round(np.linspace(3, 20, 5)).astype(int))
    return _to_idx(pts, 90)


def edge72_24():
    side = np.round(np.linspace(0, 23, 19)).astype(int)
    pts = _rim_interior(side, np.round(np.linspace(3, 20, 6)).astype(int),
                        np.round(np.linspace(3, 20, 3)).astype(int))
    return _to_idx(pts, 90)


def _halton(i, base):
    f = 1.0
    r = 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def halton90_24():
    pts = {(0, 0), (0, 23), (23, 0), (23, 23)}
    i = 1
    while len(pts) < 90 and i < 100000:
        x = min(23, int(_halton(i, 2) * 24))
        y = min(23, int(_halton(i, 3) * 24))
        pts.add((x, y))
        i += 1
    return _to_idx(sorted(pts), 90)


def stagger90_24():
    side = np.round(np.linspace(0, 23, 13)).astype(int)
    pts = set()
    for t in side:
        pts.add((0, int(t)))
        pts.add((23, int(t)))
        pts.add((int(t), 0))
        pts.add((int(t), 23))
    xi = np.round(np.linspace(2, 21, 7)).astype(int)
    yi = np.round(np.linspace(2, 21, 6)).astype(int)
    for r, y in enumerate(yi):
        xs = np.clip(xi + (1 if r % 2 else 0), 2, 21)
        for x in xs:
            pts.add((int(x), int(y)))
    return _to_idx(sorted(pts), 90)


def new120_24():
    side = np.round(np.linspace(0, 23, 13)).astype(int)
    pts = _rim_interior(side, np.round(np.linspace(2, 21, 8)).astype(int),
                        np.round(np.linspace(2, 21, 9)).astype(int))
    return _to_idx(pts, 120)


LAYOUTS = {
    "old56": old56,
    "new70": new70,
    "new90_24": new90_24,
    "uniform90_24": uniform90_24,
    "edge60_24": edge60_24,
    "edge72_24": edge72_24,
    "halton90_24": halton90_24,
    "stagger90_24": stagger90_24,
    "new120_24": new120_24,
}


def get_layout(name: str):
    if name not in LAYOUTS:
        raise ValueError(f"unknown layout {name!r}; choose from {sorted(LAYOUTS)}")
    return LAYOUTS[name]()

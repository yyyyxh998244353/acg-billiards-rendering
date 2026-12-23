#ifndef ACG_PENUMBRA_GRID_H_INCLUDED
#define ACG_PENUMBRA_GRID_H_INCLUDED

// Coarse 2D raster classifier for penumbra-gated analytic area-light visibility.
// Included inside acg_scene_detail after camera_plane, camera_guide and camera_receiver.
struct PenumbraCell {
    float rx0, rx1, rz0, rz1; // Conservative y=0 felt footprint for primary rays in this cell.
    uint16_t blocker_mask;    // Superset of spheres whose bounds overlap the cell->lamp hull.
    uint16_t contact_mask;    // Superset of spheres within (r_i + 4*eps) of the cell footprint.
    uint8_t static_clear;     // 1 iff cell->lamp hull clears every static room primitive.
    uint8_t valid_rect;       // 1 iff primary cell footprint is bounded on the felt plane.
    uint8_t clipped;          // 1 iff [rx0,rx1]x[rz0,rz1] was clipped inward from the full tile footprint.
    uint8_t edge_ball_clear;  // 1 iff edge tile overlaps table and full tile hull clears all 16 balls.
};

struct PenumbraGridView {
    const PenumbraCell* cells = nullptr;
    int gx = 0, gy = 0, cell_px = 8;
    AnalyticMode mode = AnalyticMode::Off;
};

// Test whether the 3D convex hull of all segments from horizontal rectangle
// [rx0,rx1] x [rz0,rz1] at y=eps to the rectangular emitter at y=lamp.y overlaps `box`.
// Uses the same pad = 0.25*eps as soft_beam_overlaps for exact consistency.
ACG_HD inline bool rect_beam_overlaps(double rx0, double rx1, double rz0, double rz1,
                                      Box box, SoftEmitter lamp = soft_lamp) {
    const double org_y = double(eps);
    const double h = double(lamp.y) - org_y;
    if (!(h > 4.0 * eps)) return true;
    const double pad = 0.25 * double(eps);
    const double y0 = fmax(0.0, double(box.a.y) - pad - org_y);
    const double y1 = fmin(h, double(box.b.y) + pad - org_y);
    if (y0 > y1) return false;
    const double inv_h = 1.0 / h;
    const double t0 = y0 * inv_h, t1 = y1 * inv_h;
    const double lx0 = -double(lamp.hx), lx1 = double(lamp.hx);
    const double lz0 = double(lamp.z) - double(lamp.hz), lz1 = double(lamp.z) + double(lamp.hz);
    const double xlo0 = (1.0 - t0) * rx0 + t0 * lx0;
    const double xlo1 = (1.0 - t1) * rx0 + t1 * lx0;
    const double xhi0 = (1.0 - t0) * rx1 + t0 * lx1;
    const double xhi1 = (1.0 - t1) * rx1 + t1 * lx1;
    if (fmin(xlo0, xlo1) > double(box.b.x) + pad || fmax(xhi0, xhi1) < double(box.a.x) - pad)
        return false;
    const double zlo0 = (1.0 - t0) * rz0 + t0 * lz0;
    const double zlo1 = (1.0 - t1) * rz0 + t1 * lz0;
    const double zhi0 = (1.0 - t0) * rz1 + t0 * lz1;
    const double zhi1 = (1.0 - t1) * rz1 + t1 * lz1;
    return fmin(zlo0, zlo1) <= double(box.b.z) + pad && fmax(zhi0, zhi1) >= double(box.a.z) - pad;
}

inline bool rect_static_clear(double rx0, double rx1, double rz0, double rz1,
                              SoftEmitter lamp = soft_lamp) {
    const StaticScene& r = room();
    for (int i = 0; i < r.nodes;) {
        const Node& node = r.n[i];
        if (!rect_beam_overlaps(rx0, rx1, rz0, rz1, node.box, lamp)) {
            i = node.escape;
            continue;
        }
        for (int j = node.first; j < node.first + node.count; ++j)
            if (rect_beam_overlaps(rx0, rx1, rz0, rz1, r.p[j].box, lamp)) return false;
        ++i;
    }
    return true;
}

struct PenumbraStats {
    int total_cells = 0;
    int static_clear_cells = 0;
    int penumbra_cells = 0;
    int unoccluded_cells = 0;
    int fallback_cells = 0;
};

// Iteratively clip [rx0,rx1]x[rz0,rz1] inward against table nose bounds and any overlapping
// static room primitive's beam half-planes to recover a maximal certified static-clear sub-rect.
inline bool clip_rect_static_clear(float rx0, float rx1, float rz0, float rz1,
                                   float& ox0, float& ox1, float& oz0, float& oz1,
                                   SoftEmitter lamp = soft_lamp) {
    const double org_y = double(eps);
    const double h = double(lamp.y) - org_y;
    if (!(h > 4.0 * double(eps))) return false;
    const double pad = 0.25 * double(eps);
    const double inv_h = 1.0 / h;
    const double lx0 = -double(lamp.hx), lx1 = double(lamp.hx);
    const double lz0 = double(lamp.z) - double(lamp.hz), lz1 = double(lamp.z) + double(lamp.hz);
    const double margin = 2.0 * double(eps) + 1.0e-5;

    double cx0 = fmax(double(rx0), -double(table_nose_x) + 0.001);
    double cx1 = fmin(double(rx1),  double(table_nose_x) - 0.001);
    double cz0 = fmax(double(rz0), -double(table_nose_z) + 0.001);
    double cz1 = fmin(double(rz1),  double(table_nose_z) - 0.001);
    if (!(cx0 < cx1 && cz0 < cz1)) return false;

    const StaticScene& r = room();
    for (int iter = 0; iter < 4; ++iter) {
        int blocker = -1;
        for (int i = 0; i < r.nodes;) {
            const Node& node = r.n[i];
            if (!rect_beam_overlaps(cx0 - double(eps), cx1 + double(eps),
                                    cz0 - double(eps), cz1 + double(eps), node.box, lamp)) {
                i = node.escape;
                continue;
            }
            for (int j = node.first; j < node.first + node.count; ++j) {
                if (rect_beam_overlaps(cx0 - double(eps), cx1 + double(eps),
                                       cz0 - double(eps), cz1 + double(eps), r.p[j].box, lamp)) {
                    blocker = j;
                    break;
                }
            }
            if (blocker >= 0) break;
            ++i;
        }
        if (blocker < 0) break;
        const Box box = r.p[blocker].box;
        const double y0 = fmax(0.0, double(box.a.y) - pad - org_y);
        const double y1 = fmin(h, double(box.b.y) + pad - org_y);
        const double t0 = y0 * inv_h, t1 = y1 * inv_h;
        if (t1 >= 0.999) return false;
        auto cut_hi = [&](double bhi, double llo) {
            const double c0 = (bhi + pad - t0 * llo) / (1.0 - t0);
            const double c1 = (bhi + pad - t1 * llo) / (1.0 - t1);
            return fmax(c0, c1) + margin;
        };
        auto cut_lo = [&](double blo, double lhi) {
            const double c0 = (blo - pad - t0 * lhi) / (1.0 - t0);
            const double c1 = (blo - pad - t1 * lhi) / (1.0 - t1);
            return fmin(c0, c1) - margin;
        };
        const double nx0 = fmax(cx0, cut_hi(double(box.b.x), lx0));
        const double nx1 = fmin(cx1, cut_lo(double(box.a.x), lx1));
        const double nz0 = fmax(cz0, cut_hi(double(box.b.z), lz0));
        const double nz1 = fmin(cz1, cut_lo(double(box.a.z), lz1));
        double best_area = 0.0;
        double bx0 = cx0, bx1 = cx1, bz0 = cz0, bz1 = cz1;
        auto consider = [&](double ax0, double ax1, double az0, double az1) {
            if (ax0 < ax1 && az0 < az1) {
                const double area = (ax1 - ax0) * (az1 - az0);
                if (area > best_area) { best_area = area; bx0 = ax0; bx1 = ax1; bz0 = az0; bz1 = az1; }
            }
        };
        consider(nx0, cx1, cz0, cz1);
        consider(cx0, nx1, cz0, cz1);
        consider(cx0, cx1, nz0, cz1);
        consider(cx0, cx1, cz0, nz1);
        if (!(best_area > 0.0)) return false;
        cx0 = bx0; cx1 = bx1; cz0 = bz0; cz1 = bz1;
    }
    // Round conservatively inward to binary32 so the stored float rect is strictly contained in [cx0,cx1]x[cz0,cz1].
    const float fx0 = nextafterf(float(cx0),  1.0e9f);
    const float fx1 = nextafterf(float(cx1), -1.0e9f);
    const float fz0 = nextafterf(float(cz0),  1.0e9f);
    const float fz1 = nextafterf(float(cz1), -1.0e9f);
    if (!(fx0 < fx1 && fz0 < fz1)) return false;
    if (!rect_static_clear(double(fx0) - double(eps), double(fx1) + double(eps),
                           double(fz0) - double(eps), double(fz1) + double(eps), lamp))
        return false;
    ox0 = fx0; ox1 = fx1; oz0 = fz0; oz1 = fz1;
    return true;
}

// Build static geometry classification once per resolution.
// Uses conservative lens-aperture + subpixel bounds on the y=0 felt plane.
inline void init_penumbra_static(PenumbraCell* cells, int w, int h, int cell_px, float pitch,
                                 SoftEmitter lamp = soft_lamp, bool clip_interior = false) {
    const int gx = (w + cell_px - 1) / cell_px;
    const int gy = (h + cell_px - 1) / cell_px;
    // Conservative aperture margin at y=0 (focus plane is y=radius, camera tilt 12 deg).
    const float aperture_pad = camera_aperture / camera_cos + 0.002f;
#if defined(_OPENMP) && !defined(__CUDACC__)
    #pragma omp parallel for schedule(static) if(gx * gy >= 2048)
#endif
    for (int cy = 0; cy < gy; ++cy) {
        const int y0 = cy * cell_px;
        const int y1 = (cy + 1) * cell_px < h ? (cy + 1) * cell_px : h;
        for (int cx = 0; cx < gx; ++cx) {
            const int x0 = cx * cell_px;
            const int x1 = (cx + 1) * cell_px < w ? (cx + 1) * cell_px : w;
            PenumbraCell& cell = cells[cy * gx + cx];
            cell = {};
            const Vec p00 = camera_receiver(camera_guide(camera_plane(float(x0), float(y0), w, h, pitch), 2));
            const Vec p11 = camera_receiver(camera_guide(camera_plane(float(x1), float(y1), w, h, pitch), 2));
            if (!(isfinite(p00.x) && isfinite(p00.z) && isfinite(p11.x) && isfinite(p11.z))) continue;
            const float rx0 = lo(p00.x, p11.x) - aperture_pad;
            const float rx1 = hi(p00.x, p11.x) + aperture_pad;
            const float rz0 = lo(p00.z, p11.z) - aperture_pad;
            const float rz1 = hi(p00.z, p11.z) + aperture_pad;
            cell.rx0 = rx0;
            cell.rx1 = rx1;
            cell.rz0 = rz0;
            cell.rz1 = rz1;
            cell.valid_rect = 1;
            // Only cells overlapping the felt table bounds can hit y=0 felt.
            if (rx1 < -table_nose_x || rx0 > table_nose_x || rz1 < -table_nose_z || rz0 > table_nose_z) {
                cell.static_clear = 0;
                continue;
            }
            // Extra 1*eps XZ guard covers |p.y| <= 0.25*eps variation in origin.y.
            if (rect_static_clear(double(rx0) - double(eps), double(rx1) + double(eps),
                                  double(rz0) - double(eps), double(rz1) + double(eps), lamp)) {
                cell.static_clear = 1;
            } else if (clip_interior) {
                float crx0, crx1, crz0, crz1;
                if (clip_rect_static_clear(rx0, rx1, rz0, rz1, crx0, crx1, crz0, crz1, lamp)) {
                    cell.rx0 = crx0;
                    cell.rx1 = crx1;
                    cell.rz0 = crz0;
                    cell.rz1 = crz1;
                    cell.static_clear = 1;
                    cell.clipped = 1;
                }
            }
        }
    }
}

// Per-frame 16-ball invariants shared between CPU and GPU penumbra cell classification.
struct PenumbraBallPrep {
    Box box[16];
    Vec c[16];
    double safe2[16];
    double dy[16];
    double dy_plus_safe[16];
    double h;
};

ACG_HD inline void prep_penumbra_ball_slot(PenumbraBallPrep& prep, int i, const Balls& balls,
                                           SoftEmitter lamp = soft_lamp) {
    const double org_y = double(eps);
    const float r_i = hi(radius, ball_surface_radius(i, 2));
    const float pad_i = r_i + 4.f * eps;
    const double safe = double(pad_i);
    const Vec ci = balls.c[i];
    prep.c[i] = ci;
    prep.box[i] = {ci - grey(pad_i), ci + grey(pad_i)};
    prep.safe2[i] = safe * safe;
    prep.dy[i] = double(ci.y) - org_y;
    prep.dy_plus_safe[i] = prep.dy[i] + safe;
    if (i == 0) prep.h = double(lamp.y) - org_y;
}

ACG_HD inline bool rect_clear_of_balls_prep(double rx0, double rx1, double rz0, double rz1,
                                            const PenumbraBallPrep& prep, SoftEmitter lamp = soft_lamp) {
    for (int i = 0; i < 16; ++i) {
        const Vec c = prep.c[i];
        const double dx = c.x < rx0 ? rx0 - double(c.x) : (c.x > rx1 ? double(c.x) - rx1 : 0.0);
        const double dz = c.z < rz0 ? rz0 - double(c.z) : (c.z > rz1 ? double(c.z) - rz1 : 0.0);
        const double dy = prep.dy[i];
        if (dx * dx + dy * dy + dz * dz <= prep.safe2[i] || prep.dy_plus_safe[i] >= prep.h) return false;
        if (rect_beam_overlaps(rx0, rx1, rz0, rz1, prep.box[i], lamp)) return false;
    }
    return true;
}

// Single-cell dynamic ball classification (single source of truth for CPU and CUDA GPU kernels).
ACG_HD inline void update_penumbra_cell_balls(PenumbraCell& cell, int idx, int gx,
                                              const PenumbraBallPrep& prep, SoftEmitter lamp,
                                              bool need_full_mask, bool classify_edge_balls,
                                              int w, int h_px, int cell_px, float pitch) {
    const float aperture_pad = camera_aperture / camera_cos + 0.002f;
    cell.blocker_mask = 0;
    cell.contact_mask = 0;
    cell.edge_ball_clear = 0;
    if (!cell.static_clear) {
        if (classify_edge_balls && cell.valid_rect &&
            !(cell.rx1 < -table_nose_x || cell.rx0 > table_nose_x ||
              cell.rz1 < -table_nose_z || cell.rz0 > table_nose_z)) {
            if (rect_clear_of_balls_prep(double(cell.rx0), double(cell.rx1),
                                         double(cell.rz0), double(cell.rz1), prep, lamp))
                cell.edge_ball_clear = 1;
        }
        return;
    }
    const double rx0 = double(cell.rx0), rx1 = double(cell.rx1);
    const double rz0 = double(cell.rz0), rz1 = double(cell.rz1);
    uint16_t blockers = 0, contacts = 0;
    for (int i = 0; i < 16; ++i) {
        const Vec c = prep.c[i];
        const double dx = c.x < rx0 ? rx0 - double(c.x) : (c.x > rx1 ? double(c.x) - rx1 : 0.0);
        const double dz = c.z < rz0 ? rz0 - double(c.z) : (c.z > rz1 ? double(c.z) - rz1 : 0.0);
        const double dy = prep.dy[i];
        if (dx * dx + dy * dy + dz * dz <= prep.safe2[i] || prep.dy_plus_safe[i] >= prep.h) {
            contacts |= uint16_t(1u << i);
            blockers |= uint16_t(1u << i);
            if (!need_full_mask) break;
            continue;
        }
        if (rect_beam_overlaps(rx0, rx1, rz0, rz1, prep.box[i], lamp)) {
            blockers |= uint16_t(1u << i);
            if (!need_full_mask) break;
        }
    }
    cell.blocker_mask = blockers;
    cell.contact_mask = contacts;
    if (classify_edge_balls && cell.clipped && blockers == 0 && contacts == 0 && cell_px > 0 && w > 0 && h_px > 0) {
        const int cx = idx % gx, cy = idx / gx;
        const int x0 = cx * cell_px, x1 = (cx + 1) * cell_px < w ? (cx + 1) * cell_px : w;
        const int y0 = cy * cell_px, y1 = (cy + 1) * cell_px < h_px ? (cy + 1) * cell_px : h_px;
        const Vec p00 = camera_receiver(camera_guide(camera_plane(float(x0), float(y0), w, h_px, pitch), 2));
        const Vec p11 = camera_receiver(camera_guide(camera_plane(float(x1), float(y1), w, h_px, pitch), 2));
        if (isfinite(p00.x) && isfinite(p00.z) && isfinite(p11.x) && isfinite(p11.z)) {
            const double ux0 = double(lo(p00.x, p11.x) - aperture_pad);
            const double ux1 = double(hi(p00.x, p11.x) + aperture_pad);
            const double uz0 = double(lo(p00.z, p11.z) - aperture_pad);
            const double uz1 = double(hi(p00.z, p11.z) + aperture_pad);
            if (rect_clear_of_balls_prep(ux0, ux1, uz0, uz1, prep, lamp)) cell.edge_ball_clear = 1;
        }
    }
}

// Per-frame ball classification: computes exact conservative blocker_mask & contact_mask per cell.
inline PenumbraStats update_penumbra_balls(PenumbraCell* cells, int gx, int gy,
                                           const Balls& balls, SoftEmitter lamp = soft_lamp,
                                           bool need_full_mask = true,
                                           bool classify_edge_balls = false,
                                           int w = 0, int h_px = 0, int cell_px = 0, float pitch = 0.f) {
    static_assert(BallBVH::slot_count <= 16, "Penumbra masks fit in 16 bits");
    PenumbraStats stats{};
    stats.total_cells = gx * gy;
    PenumbraBallPrep prep{};
    for (int i = 0; i < 16; ++i) prep_penumbra_ball_slot(prep, i, balls, lamp);
    int sc = 0, pc = 0, uc = 0, fc = 0;
#if defined(_OPENMP) && !defined(__CUDA_ARCH__)
    #pragma omp parallel for schedule(static) reduction(+:sc,pc,uc,fc) if(stats.total_cells >= 2048)
#endif
    for (int idx = 0; idx < stats.total_cells; ++idx) {
        PenumbraCell& cell = cells[idx];
        update_penumbra_cell_balls(cell, idx, gx, prep, lamp, need_full_mask, classify_edge_balls,
                                   w, h_px, cell_px, pitch);
        if (!cell.static_clear) {
            ++fc;
        } else {
            ++sc;
            if (cell.blocker_mask) ++pc;
            else ++uc;
        }
    }
    stats.static_clear_cells = sc;
    stats.penumbra_cells = pc;
    stats.unoccluded_cells = uc;
    stats.fallback_cells = fc;
    return stats;
}

ACG_HD inline PenumbraHint lookup_penumbra_hint(const PenumbraGridView& grid, int x, int y) {
    PenumbraHint hint{};
    hint.mode = grid.mode;
    if (!grid.cells || grid.cell_px <= 0) return hint;
    const int cx = x / grid.cell_px, cy = y / grid.cell_px;
    if (cx < 0 || cx >= grid.gx || cy < 0 || cy >= grid.gy) return hint;
    const PenumbraCell& cell = grid.cells[cy * grid.gx + cx];
    if (!cell.valid_rect || !cell.static_clear) return hint;
    hint.certified_cell = true;
    hint.clipped_cell = (cell.clipped != 0);
    hint.blocker_mask = cell.blocker_mask;
    hint.contact_mask = cell.contact_mask;
    hint.rx0 = cell.rx0;
    hint.rx1 = cell.rx1;
    hint.rz0 = cell.rz0;
    hint.rz1 = cell.rz1;
    return hint;
}

// Initialize per-cell felt plane footprints once per resolution for temporal shadow hull culling.
inline void init_temporal_cells(TemporalCellMask* cells, int w, int h, int cell_px, float pitch) {
    const int gx = (w + cell_px - 1) / cell_px;
    const int gy = (h + cell_px - 1) / cell_px;
    const float aperture_pad = camera_aperture / camera_cos + 0.002f;
    for (int cy = 0; cy < gy; ++cy) {
        const int y0 = cy * cell_px;
        const int y1 = (cy + 1) * cell_px < h ? (cy + 1) * cell_px : h;
        for (int cx = 0; cx < gx; ++cx) {
            const int x0 = cx * cell_px;
            const int x1 = (cx + 1) * cell_px < w ? (cx + 1) * cell_px : w;
            TemporalCellMask& cell = cells[cy * gx + cx];
            cell = {};
            const Vec p00 = camera_receiver(camera_guide(camera_plane(float(x0), float(y0), w, h, pitch), 2));
            const Vec p11 = camera_receiver(camera_guide(camera_plane(float(x1), float(y1), w, h, pitch), 2));
            if (!(isfinite(p00.x) && isfinite(p00.z) && isfinite(p11.x) && isfinite(p11.z))) continue;
            cell.rx0 = lo(p00.x, p11.x) - aperture_pad;
            cell.rx1 = hi(p00.x, p11.x) + aperture_pad;
            cell.rz0 = lo(p00.z, p11.z) - aperture_pad;
            cell.rz1 = hi(p00.z, p11.z) + aperture_pad;
            cell.valid_rect = 1;
        }
    }
}

ACG_HD inline const TemporalCellMask* lookup_temporal_cell(const TemporalShadowState& state, int x, int y) {
    if (!state.active || !state.cells || state.cell_px <= 0) return nullptr;
    const int cx = x / state.cell_px, cy = y / state.cell_px;
    if (cx < 0 || cx >= state.gx || cy < 0 || cy >= state.gy) return nullptr;
    return &state.cells[cy * state.gx + cx];
}

#endif // ACG_PENUMBRA_GRID_H_INCLUDED

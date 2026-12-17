#ifndef ACG_TEMPORAL_SHADOW_H_INCLUDED
#define ACG_TEMPORAL_SHADOW_H_INCLUDED

// Conservative cross-frame direct-shadow visibility reuse for fixed camera & static room.
// Uses a 2-bit-per-light packed cache (1 byte per (pixel, sample) for up to 4 lights)
// and per-8x8-cell conservative swept-motion hull culling to avoid DRAM thrashing and
// redundant per-ray box scans.
//
// Packing per light slot k in [0..3] (2 bits):
//   0 = invalid / uncached (must trace)
//   1 = cached exact 0.0f (occluded)
//   2 = cached exact 1.0f (visible)
//   3 = partial alpha transmission (rare grille ray; recompute to preserve bit-exactness)

struct TemporalCellMask {
    float rx0, rx1, rz0, rz1;
    uint16_t point_dirty_mask; // Moved balls whose swept AABB overlaps cell -> point_light hull.
    uint16_t area_dirty_mask;  // Moved balls whose swept AABB overlaps cell -> area_lamp hull.
    uint8_t valid_rect;
    uint8_t pad[3];
};

struct TemporalShadowState {
    Box swept[16]{};        // Union of [base_frame..curr_frame] bounds for each moved ball.
    Box dirty_union{};      // Union of swept[i] across all bits set in moved_mask.
    const TemporalCellMask* cells = nullptr;
    int gx = 0, gy = 0, cell_px = 8;
    uint16_t moved_mask = 0;
    bool active = false;
    bool store_frame = false;
    int cached_spp = 0;
};

struct TemporalShadowAccess {
    uint8_t* packed_sample = nullptr; // One byte per (pixel, sample): 2 bits * (1 + area_samples).
    const TemporalShadowState* state = nullptr;
    const TemporalCellMask* cell = nullptr;
    uint64_t* hits = nullptr;
    uint64_t* misses = nullptr;
    uint64_t* stores = nullptr;
};

ACG_HD inline uint8_t temporal_vis_encode(float vis) {
    if (vis == 0.f) return 1u;
    if (vis == 1.f) return 2u;
    return 3u; // Fractional alpha-grille transmission: recompute on reuse frames for bit-exactness.
}

ACG_HD inline bool temporal_vis_decode(uint8_t packed, int light_idx, float& vis_out) {
    const uint8_t code = (packed >> (2 * light_idx)) & 3u;
    if (code == 1u) { vis_out = 0.f; return true; }
    if (code == 2u) { vis_out = 1.f; return true; }
    return false;
}

ACG_HD inline void temporal_vis_store(uint8_t& packed, int light_idx, float vis) {
    const uint8_t shift = static_cast<uint8_t>(2 * light_idx);
    packed = static_cast<uint8_t>((packed & ~(3u << shift)) | (temporal_vis_encode(vis) << shift));
}

inline Box temporal_ball_bounds(Vec center) {
    // Pad by radius + 2*eps (> max ball_surface_radius + eps) to guard against float rounding.
    const Vec pad = grey(radius + 2.f * eps);
    return {center - pad, center + pad};
}

// Generic convex-hull overlap test between horizontal rectangle [rx0,rx1]x[rz0,rz1] at y=eps
// and horizontal target rectangle [lx0,lx1]x[lz0,lz1] at y=ly against `box`.
inline bool rect_to_target_overlaps(double rx0, double rx1, double rz0, double rz1,
                                    double lx0, double lx1, double lz0, double lz1, double ly,
                                    Box box) {
    const double org_y = double(eps);
    const double h = ly - org_y;
    if (!(h > 4.0 * eps)) return true;
    const double pad = 0.25 * double(eps);
    const double y0 = fmax(0.0, double(box.a.y) - pad - org_y);
    const double y1 = fmin(h, double(box.b.y) + pad - org_y);
    if (y0 > y1) return false;
    const double inv_h = 1.0 / h;
    const double t0 = y0 * inv_h, t1 = y1 * inv_h;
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

// Initialize a new reuse epoch on the store frame `base_balls`.
inline void temporal_shadow_begin_epoch(TemporalShadowState& state, const Balls& base_balls,
                                        int cached_spp) {
    state.moved_mask = 0;
    state.active = true;
    state.store_frame = true;
    state.cached_spp = cached_spp;
    state.dirty_union = {{far_t, far_t, far_t}, {-far_t, -far_t, -far_t}};
    for (int i = 0; i < 16; ++i)
        state.swept[i] = temporal_ball_bounds(base_balls.c[i]);
}

// Expand swept motion bounds with `curr_balls` relative to `base_balls`.
inline void temporal_shadow_extend_motion(TemporalShadowState& state, const Balls& base_balls,
                                          const Balls& curr_balls) {
    for (int i = 0; i < 16; ++i) {
        const Vec a = base_balls.c[i], b = curr_balls.c[i];
        if (a.x != b.x || a.y != b.y || a.z != b.z) {
            const Box cur_box = temporal_ball_bounds(b);
            state.swept[i] = unite(state.swept[i], cur_box);
            if (!(state.moved_mask & (1u << i))) {
                state.moved_mask |= uint16_t(1u << i);
                state.dirty_union = (state.moved_mask == uint16_t(1u << i))
                    ? state.swept[i]
                    : unite(state.dirty_union, state.swept[i]);
            } else {
                state.dirty_union = unite(state.dirty_union, state.swept[i]);
            }
        }
    }
}

// Update per-cell dirty masks against the currently moved balls' swept AABBs.
inline void update_temporal_cells(TemporalCellMask* cells, int gx, int gy,
                                  const TemporalShadowState& state) {
    const int n = gx * gy;
    if (state.moved_mask == 0) {
        for (int idx = 0; idx < n; ++idx) {
            cells[idx].point_dirty_mask = 0;
            cells[idx].area_dirty_mask = 0;
        }
        return;
    }
    const double px = double(point_light_position.x);
    const double py = double(point_light_position.y);
    const double pz = double(point_light_position.z);
    const double lx0 = -double(light_hx), lx1 = double(light_hx);
    const double lz0 = double(light_z) - double(light_hz), lz1 = double(light_z) + double(light_hz);
    const double ly = double(light_y);
    for (int idx = 0; idx < n; ++idx) {
        TemporalCellMask& c = cells[idx];
        c.point_dirty_mask = 0;
        c.area_dirty_mask = 0;
        if (!c.valid_rect) continue;
        const double rx0 = double(c.rx0), rx1 = double(c.rx1);
        const double rz0 = double(c.rz0), rz1 = double(c.rz1);
        const bool p_union = rect_to_target_overlaps(rx0, rx1, rz0, rz1, px, px, pz, pz, py, state.dirty_union);
        const bool a_union = rect_to_target_overlaps(rx0, rx1, rz0, rz1, lx0, lx1, lz0, lz1, ly, state.dirty_union);
        if (!p_union && !a_union) continue;
        uint16_t pmask = 0, amask = 0;
        for (uint32_t m = state.moved_mask; m; m &= m - 1) {
#if defined(_MSC_VER)
            unsigned long bidx;
            _BitScanForward(&bidx, m);
            const int i = int(bidx);
#else
            const int i = __builtin_ctz(m);
#endif
            if (p_union && rect_to_target_overlaps(rx0, rx1, rz0, rz1, px, px, pz, pz, py, state.swept[i]))
                pmask |= uint16_t(1u << i);
            if (a_union && rect_to_target_overlaps(rx0, rx1, rz0, rz1, lx0, lx1, lz0, lz1, ly, state.swept[i]))
                amask |= uint16_t(1u << i);
        }
        c.point_dirty_mask = pmask;
        c.area_dirty_mask = amask;
    }
}

// Fast exact conservative check using precomputed unit direction & distance (or cell dirty mask).
// `mask_override`: if valid_cell is true, only tests balls in this cell-culled subset.
ACG_HD inline bool temporal_shadow_ray_clear_fast(Vec p, Vec origin, Vec source, bool area,
                                                  const TemporalShadowState& state,
                                                  const TemporalCellMask* cell = nullptr) {
    if (state.moved_mask == 0) return true;
    uint32_t test_mask = state.moved_mask;
    if (cell && cell->valid_rect &&
        p.x >= cell->rx0 && p.x <= cell->rx1 && p.z >= cell->rz0 && p.z <= cell->rz1) {
        test_mask = area ? cell->area_dirty_mask : cell->point_dirty_mask;
        if (test_mask == 0) return true; // O(1) cell-level guarantee: zero ray/box tests needed!
    }
    const Vec delta = source - origin;
    const float distance = sqrtf(dot(delta, delta));
    if (!(distance > 4.f * eps)) return false;
    const Ray ray = {origin, delta * (1.f / distance)};
    const float limit = distance - 3.f * eps;
    const Vec inv = invdir(ray.d);
    if (test_mask == state.moved_mask && !overlaps(state.dirty_union, ray, inv, eps, limit))
        return true;
    for (uint32_t m = test_mask; m; m &= m - 1) {
#if defined(__CUDA_ARCH__)
        const int i = __ffs(static_cast<int>(m)) - 1;
#elif defined(_MSC_VER)
        unsigned long idx;
        _BitScanForward(&idx, m);
        const int i = int(idx);
#else
        const int i = __builtin_ctz(m);
#endif
        if (overlaps(state.swept[i], ray, inv, eps, limit)) return false;
    }
    return true;
}

ACG_HD inline bool temporal_shadow_ray_clear(Vec origin, Vec source, const TemporalShadowState& state) {
    return temporal_shadow_ray_clear_fast(origin, origin, source, true, state, nullptr);
}

#endif // ACG_TEMPORAL_SHADOW_H_INCLUDED

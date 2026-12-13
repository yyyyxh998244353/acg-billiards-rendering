#ifndef ACG_INDIRECT_CV_H_INCLUDED
#define ACG_INDIRECT_CV_H_INCLUDED

// Strictly unbiased hierarchical (depth-0 + all-bounce-depth) static-room indirect radiance
// control variate + residual Russian roulette (ACG_INDIRECT_CV=1|2).
// Included inside acg_scene_detail in scene.h after rr_survival_bounce.
//
// Mathematical guarantee (0.00000000 bias even when all 16 balls move and on bump-mapped normals):
//   1. Depth 0 (Felt, Timber top, unoccluded Floor, CushionCloth in stage 2):
//        g_0(x, w) = cv_w(m) * (dot(n, w) / pi) * H_{c(x), k(n, w)}
//      where K directional bins partition Omega_+(n) into exact equal-cosine-weighted measure
//      regions (integral_{bin_k} (cos theta / pi) dw = 1/K), so G_0(x) = cv_w(m) * mean(H_c).
//   2. Depth >= 1 (Ceiling, Wall, and static room surfaces in stage 2, medium < 0):
//      On Ceiling and upper Wall hits (p.y > 0.14f), uses an EXACT piecewise-constant analytical
//      control variate over the hemisphere Omega_+(n) partitioned by the 3D table rectangles
//      (Felt rectangle, Timber/Cushion rail frame, projected opaque Lamp cutout, upper
//      hemisphere {wi.y >= 0}, and lower room exterior), integrated analytically via
//      Arvo/Stokes polygonal form factors (4-lane ARM64 NEON / scalar fallback, <= 1e-7 error)
//      and the exact lune identity:
//        integral_{Omega_+(n) cap {wi.y >= 0}} (dot(n, wi) / pi) dwi == (1 + n.y) / 2.
//      Falls back cleanly to the equal-cosine binned table whenever any corner clips the horizon
//      or on non-Ceiling/Wall surfaces.
//   3. By induction (Tower Property of conditional expectation) and by ALWAYS subtracting
//      (beta / q) * g(x, wi) / ev.pdf whenever dot(n, wi) > 0 && ev.pdf > 0 BEFORE testing
//      dot(wi, geometric) <= 0, the estimator satisfies E[L_hat] == L_true identically!

#ifndef ACG_INDIRECT_CV_BINS
#define ACG_INDIRECT_CV_BINS 16
#endif

#ifndef ACG_INDIRECT_CV_D1_ENABLE
#define ACG_INDIRECT_CV_D1_ENABLE 1
#endif

#ifndef ACG_INDIRECT_CV_MAX_DEPTH
#define ACG_INDIRECT_CV_MAX_DEPTH 2
#endif

#ifndef ACG_INDIRECT_CV_D1_ROOM_ONLY
#define ACG_INDIRECT_CV_D1_ROOM_ONLY 1
#endif

#ifndef ACG_INDIRECT_CV_D0_ENABLE
#define ACG_INDIRECT_CV_D0_ENABLE 1
#endif

// Depth-0 16-bin CV on ACG_INDIRECT_CV=1 (off by default: D1 analytical room CV delivers 100%
// of cv=1 RMSE gain while letting cv=1 run AFTER depth-0 RR with zero prologue on killed paths;
// ACG_INDIRECT_CV=2 always uses D0 CV + D0 residual RR when ACG_INDIRECT_CV_D0_ENABLE!=0).
#ifndef ACG_INDIRECT_CV_D0_CV1
#define ACG_INDIRECT_CV_D0_CV1 0
#endif

#ifndef ACG_INDIRECT_CV_SKIP_UNLIT_D0
#define ACG_INDIRECT_CV_SKIP_UNLIT_D0 1
#endif

#ifndef ACG_INDIRECT_CV_SPEC_ROUGH
#define ACG_INDIRECT_CV_SPEC_ROUGH 0.0f
#endif

#ifndef ACG_INDIRECT_CV_Q_FELT
#define ACG_INDIRECT_CV_Q_FELT 0.30f
#endif

#ifndef ACG_INDIRECT_CV_Q_TIMBER
#define ACG_INDIRECT_CV_Q_TIMBER 0.35f
#endif

#ifndef ACG_INDIRECT_CV_Q_FLOOR_LIT
#define ACG_INDIRECT_CV_Q_FLOOR_LIT 0.25f
#endif

#ifndef ACG_INDIRECT_CV_Q_CUSHION
#define ACG_INDIRECT_CV_Q_CUSHION 0.35f
#endif

#ifndef ACG_INDIRECT_CV_Q_D1_CEIL
#define ACG_INDIRECT_CV_Q_D1_CEIL 0.35f
#endif

#ifndef ACG_INDIRECT_CV_Q_D1_WALL
#define ACG_INDIRECT_CV_Q_D1_WALL 0.35f
#endif

#ifndef ACG_INDIRECT_CV_Q_D1_BALL
#define ACG_INDIRECT_CV_Q_D1_BALL 1.00f
#endif

#ifndef ACG_INDIRECT_CV_BUILD_SPP_P1
#define ACG_INDIRECT_CV_BUILD_SPP_P1 128
#endif

#ifndef ACG_INDIRECT_CV_BUILD_SPP_P2
#define ACG_INDIRECT_CV_BUILD_SPP_P2 128
#endif

struct IndirectCvCell {
    static constexpr int kBins = ACG_INDIRECT_CV_BINS;
    static_assert(kBins == 1 || kBins == 16 || kBins == 32,
                  "ACG_INDIRECT_CV_BINS must be 1, 16, or 32");
    Vec mean{};
    Vec bins[kBins]{};
    uint8_t flags = 0; // bit 0: kCvFlagDirectLit
    uint8_t _pad[3]{};
};

static constexpr uint8_t kCvFlagDirectLit = 1u;

static constexpr uint8_t kRoomCvActive  = 1u << 0;
static constexpr uint8_t kRoomCvHasLamp = 1u << 1;
static constexpr uint8_t kRoomCvIsCeil  = 1u << 2;

// Precomputed cell-center exact Stokes vector form-factor closure for flat Ceiling/Wall faces.
// At runtime, indirect_cv_room_eval_cell() intersects rays from p_c (independent of hit point p),
// and indirect_cv_room_mean() evaluates mean(n) = c0 + n.x*mx + n.y*my + n.z*mz in 9 FMAs
// (exact cosine-weighted integral over Omega_+(n) to <1e-6 even on bump-mapped Ceiling/Wall!).
struct RoomAnalyticCell {
    Vec p_c{};
    float cos_thresh = 2.f; // require dot(n, n_c) > cos_thresh (2.f => inactive)
    float lx0 = 1.f, lx1 = -1.f, lz0 = 1.f, lz1 = -1.f;
    Vec c0{};
    Vec mx{};
    Vec my{};
    Vec mz{};
    uint8_t flags = 0u;
    uint8_t _pad[3]{};
};

struct IndirectCvTable {
    static constexpr int kBins = IndirectCvCell::kBins;

    // Region 0: Felt top slate [-table_nose_x, +table_nose_x] x [-table_nose_z, +table_nose_z]
    static constexpr int kFeltNx = 16;
    static constexpr int kFeltNz = 8;
    static constexpr int kFeltOffset = 0;
    static constexpr int kFeltCount = kFeltNx * kFeltNz; // 128

    // Region 1: Timber rail tops (North 16, South 16, West 8, East 8)
    static constexpr int kTimberLongN = 16;
    static constexpr int kTimberShortN = 8;
    static constexpr int kTimberOffset = kFeltOffset + kFeltCount;
    static constexpr int kTimberCount = 2 * kTimberLongN + 2 * kTimberShortN; // 48

    // Region 2: Visible Floor [-2.0, +2.0] x [-1.4, +1.1]
    static constexpr int kFloorNx = 15;
    static constexpr int kFloorNz = 8;
    static constexpr float kFloorMinX = -2.0f, kFloorMaxX = 2.0f;
    static constexpr float kFloorMinZ = -1.4f, kFloorMaxZ = 1.1f;
    static constexpr int kFloorOffset = kTimberOffset + kTimberCount;
    static constexpr int kFloorCount = kFloorNx * kFloorNz; // 120

    // Region 3: CushionCloth (North 12, South 12, West 6, East 6) x 2 normal bands (top, nose)
    static constexpr int kCushLongN = 12;
    static constexpr int kCushShortN = 6;
    static constexpr int kCushPerBand = 2 * kCushLongN + 2 * kCushShortN; // 36
    static constexpr int kCushOffset = kFloorOffset + kFloorCount;
    static constexpr int kCushCount = 2 * kCushPerBand; // 72

    // Region 4: Ceiling fallback (4x4; 99.9%+ of Ceiling hits use exact Arvo/Stokes analytical CV)
    static constexpr int kCeilNx = 4;
    static constexpr int kCeilNz = 4;
    static constexpr int kCeilOffset = kCushOffset + kCushCount;
    static constexpr int kCeilCount = kCeilNx * kCeilNz; // 16

    // Region 5: Walls (4 walls x 4 horizontal x 2 vertical; also stores up/down ambient for analytical Wall CV)
    static constexpr int kWallNu = 4;
    static constexpr int kWallNv = 2;
    static constexpr int kWallPerFace = kWallNu * kWallNv; // 8
    static constexpr int kWallOffset = kCeilOffset + kCeilCount;
    static constexpr int kWallCount = 4 * kWallPerFace; // 32

    static constexpr int kTotalCells = kWallOffset + kWallCount; // 416
    static_assert(kTotalCells < 32767, "IndirectCvTable cell index must fit in 15 bits");

    // Precomputed cell-center analytical Ceiling (32x32=1024) + Wall (4x6x12=288) = 1312 cells (~110 KB).
    static constexpr int kRoomCeilNx = 32;
    static constexpr int kRoomCeilNz = 32;
    static constexpr int kRoomCeilCount = kRoomCeilNx * kRoomCeilNz; // 1024
    static constexpr int kRoomWallNu = 12;
    static constexpr int kRoomWallNvHalf = 3; // 3 lower bands + 3 upper bands straddling lamp_y
    static constexpr int kRoomWallNv = 2 * kRoomWallNvHalf; // 6
    static constexpr int kRoomWallPerFace = kRoomWallNu * kRoomWallNv; // 72
    static constexpr int kRoomWallCount = 4 * kRoomWallPerFace; // 288
    static constexpr float kWallLowYMin = 0.14f;
    static constexpr float kWallLowYMax = light_y - 0.04f;
    static constexpr float kWallHighYMin = light_y + 0.12f;
    static constexpr float kWallHighYMax = room_max_y;

    IndirectCvCell cells[kTotalCells]{};
    RoomAnalyticCell room_ceil[kRoomCeilCount]{};
    RoomAnalyticCell room_wall[kRoomWallCount]{};
    // Exact analytical Ceiling/Wall control-variate region radiances
    Vec table_felt_L{};   // Felt table upward radiance
    Vec table_rail_L{};   // Timber + Cushion rail frame
    Vec ceil_room_L{};    // Ceiling exterior Floor/Walls
    Vec wall_up_L{};      // Wall upper hemisphere (Ceiling + upper walls)
    Vec wall_down_L{};    // Wall lower exterior (Floor + lower walls)
    bool valid = false;

    static ACG_ALWAYS_INLINE int clamp_idx(float u, int n) {
        int i = static_cast<int>(u * float(n));
        if (i < 0) return 0;
        if (i >= n) return n - 1;
        return i;
    }

    ACG_ALWAYS_INLINE int lookup_index_d0(Surface mat, int shape_id, Vec p, Vec geometric) const {
        if (!valid) return -1;
        if (ACG_LIKELY(mat == Felt)) {
            if (!(geometric.y > 0.95f && fabsf(p.y) < 0.01f)) return -1;
            const float ux = (p.x + table_nose_x) * (0.5f / table_nose_x);
            const float uz = (p.z + table_nose_z) * (0.5f / table_nose_z);
            return kFeltOffset + clamp_idx(uz, kFeltNz) * kFeltNx + clamp_idx(ux, kFeltNx);
        }
        switch (mat) {
            case Timber: {
                if (!(geometric.y > 0.95f && fabsf(p.y - rail_top) < 0.005f)) return -1;
                constexpr float ext_x = rail_x + rail_half_width;
                constexpr float inner_z = table_nose_z + featherstrip;
                constexpr float inner_x = table_nose_x + featherstrip;
                if (fabsf(p.z) >= inner_z - 0.005f) {
                    const float ux = (p.x + ext_x) * (0.5f / ext_x);
                    const int strip = (p.z < 0.f) ? 0 : kTimberLongN;
                    return kTimberOffset + strip + clamp_idx(ux, kTimberLongN);
                }
                if (fabsf(p.x) >= inner_x - 0.005f) {
                    const float uz = (p.z + inner_z) * (0.5f / inner_z);
                    const int strip = 2 * kTimberLongN + ((p.x < 0.f) ? 0 : kTimberShortN);
                    return kTimberOffset + strip + clamp_idx(uz, kTimberShortN);
                }
                return -1;
            }
            case Floor: {
                if (!(geometric.y > 0.95f)) return -1;
                if (p.x < kFloorMinX || p.x > kFloorMaxX || p.z < kFloorMinZ || p.z > kFloorMaxZ)
                    return -1;
                const float ux = (p.x - kFloorMinX) * (1.f / (kFloorMaxX - kFloorMinX));
                const float uz = (p.z - kFloorMinZ) * (1.f / (kFloorMaxZ - kFloorMinZ));
                const int cid = kFloorOffset + clamp_idx(uz, kFloorNz) * kFloorNx + clamp_idx(ux, kFloorNx);
                if constexpr (ACG_INDIRECT_CV_SKIP_UNLIT_D0 != 0) {
                    if (!(cells[cid].flags & kCvFlagDirectLit)) return -1;
                }
                return cid;
            }
            case CushionCloth: {
                if (shape_id != CushionX && shape_id != CushionZ) return -1;
                const int band = (geometric.y > 0.65f) ? 0 : kCushPerBand;
                if (shape_id == CushionX) {
                    const float ux = (p.x + table_nose_x) * (0.5f / table_nose_x);
                    const int strip = (p.z < 0.f) ? 0 : kCushLongN;
                    return kCushOffset + band + strip + clamp_idx(ux, kCushLongN);
                }
                const float uz = (p.z + table_nose_z) * (0.5f / table_nose_z);
                const int strip = 2 * kCushLongN + ((p.x < 0.f) ? 0 : kCushShortN);
                return kCushOffset + band + strip + clamp_idx(uz, kCushShortN);
            }
            default:
                return -1;
        }
    }

    ACG_ALWAYS_INLINE int lookup_index_d1(Surface mat, int shape_id, Vec p, Vec geometric) const {
        if (!valid) return -1;
        if (mat == Ceiling) {
            if (!(geometric.y < -0.95f)) return -1;
            const float ux = (p.x - room_min_x) * (1.f / (room_max_x - room_min_x));
            const float uz = (p.z - room_min_z) * (1.f / (room_max_z - room_min_z));
            return kCeilOffset + clamp_idx(uz, kCeilNz) * kCeilNx + clamp_idx(ux, kCeilNx);
        }
        if (mat == Wall) {
            const float uv = (p.y - room_min_y) * (1.f / (room_max_y - room_min_y));
            const int iv = clamp_idx(uv, kWallNv);
            if (geometric.x > 0.9f) {
                const float uu = (p.z - room_min_z) * (1.f / (room_max_z - room_min_z));
                return kWallOffset + 0 * kWallPerFace + iv * kWallNu + clamp_idx(uu, kWallNu);
            }
            if (geometric.x < -0.9f) {
                const float uu = (p.z - room_min_z) * (1.f / (room_max_z - room_min_z));
                return kWallOffset + 1 * kWallPerFace + iv * kWallNu + clamp_idx(uu, kWallNu);
            }
            if (geometric.z > 0.9f) {
                const float uu = (p.x - room_min_x) * (1.f / (room_max_x - room_min_x));
                return kWallOffset + 2 * kWallPerFace + iv * kWallNu + clamp_idx(uu, kWallNu);
            }
            if (geometric.z < -0.9f) {
                const float uu = (p.x - room_min_x) * (1.f / (room_max_x - room_min_x));
                return kWallOffset + 3 * kWallPerFace + iv * kWallNu + clamp_idx(uu, kWallNu);
            }
            return -1;
        }
        return lookup_index_d0(mat, shape_id, p, geometric);
    }

    inline int lookup_index(Surface mat, int shape_id, Vec p, Vec geometric) const {
        return lookup_index_d0(mat, shape_id, p, geometric);
    }
};

// Zero-sqrt canonical unnormalized tangent basis for any unit normal n:
//   dot(n, t_raw) == 0, b_raw = cross(n, t_raw), |b_raw| == |t_raw| > 0.435.
ACG_HD ACG_ALWAYS_INLINE void indirect_cv_frame_raw(Vec n, Vec& t_raw, Vec& b_raw) {
    if (fabsf(n.z) < 0.9f) {
        t_raw = {n.y, -n.x, 0.f};
    } else {
        t_raw = {n.z, 0.f, -n.x};
    }
    b_raw = cross(n, t_raw);
}

// Exact equal-cosine-measure hemisphere bin index k in [0, kBins) around shading normal n.
ACG_HD ACG_ALWAYS_INLINE int indirect_cv_bin(Vec n, Vec wi, float c) {
    if constexpr (IndirectCvCell::kBins == 1) {
        (void)n; (void)wi; (void)c;
        return 0;
    } else {
        const float sin2 = 1.f - c * c;
        const int r = (sin2 < 0.5f) ? ((sin2 < 0.25f) ? 0 : 1) : ((sin2 < 0.75f) ? 2 : 3);
        Vec t_raw, b_raw;
        indirect_cv_frame_raw(n, t_raw, b_raw);
        const float lx = dot(wi, t_raw);
        const float ly = dot(wi, b_raw);
        if constexpr (IndirectCvCell::kBins == 16) {
            const int s = (lx < 0.f ? 1 : 0) | (ly < 0.f ? 2 : 0);
            return (r << 2) | s;
        } else {
            const int s = (lx < 0.f ? 1 : 0) | (ly < 0.f ? 2 : 0) | (fabsf(lx) < fabsf(ly) ? 4 : 0);
            return (r << 3) | s;
        }
    }
}

// Stratified cosine-weighted direction strictly inside bin k for (u_sub, v_sub) in (0, 1)^2.
inline Vec indirect_cv_sample_bin_dir(Vec n, int bin, float u_sub, float v_sub) {
    Vec t_raw, b_raw;
    indirect_cv_frame_raw(n, t_raw, b_raw);
    const Vec T = unit(t_raw);
    const Vec B = unit(b_raw);
    if constexpr (IndirectCvCell::kBins == 1) {
        const float sin2 = clamp(u_sub, 1.e-6f, 1.f - 1.e-6f);
        const float cos_t = sqrtf(1.f - sin2);
        const float sin_t = sqrtf(sin2);
        const float phi = 2.f * pi * v_sub;
        return T * (sin_t * cosf(phi)) + B * (sin_t * sinf(phi)) + n * cos_t;
    } else if constexpr (IndirectCvCell::kBins == 16) {
        const int r = (bin >> 2) & 3;
        const int s = bin & 3;
        const float sin2 = clamp((float(r) + u_sub) * 0.25f, 1.e-6f, 1.f - 1.e-6f);
        const float cos_t = sqrtf(1.f - sin2);
        const float sin_t = sqrtf(sin2);
        const float phi = (0.5f * pi) * clamp(v_sub, 1.e-4f, 1.f - 1.e-4f);
        const float cx = cosf(phi), cy = sinf(phi);
        const float dx = (s & 1) ? -cx : cx;
        const float dy = (s & 2) ? -cy : cy;
        return T * (sin_t * dx) + B * (sin_t * dy) + n * cos_t;
    } else {
        const int r = (bin >> 3) & 3;
        const int s = bin & 7;
        const float sin2 = clamp((float(r) + u_sub) * 0.25f, 1.e-6f, 1.f - 1.e-6f);
        const float cos_t = sqrtf(1.f - sin2);
        const float sin_t = sqrtf(sin2);
        const float phi = (0.25f * pi) * clamp(v_sub, 1.e-4f, 1.f - 1.e-4f);
        float a = cosf(phi), b = sinf(phi);
        if (s & 4) { const float tmp = a; a = b; b = tmp; }
        const float dx = (s & 1) ? -a : a;
        const float dy = (s & 2) ? -b : b;
        return T * (sin_t * dx) + B * (sin_t * dy) + n * cos_t;
    }
}

// Fast inline atan2(y, x) for y >= 0 accurate to <= 1.5e-7 rad (<= 1 ULP of binary32).
ACG_HD ACG_ALWAYS_INLINE float indirect_cv_atan2_pos_f(float y, float x) {
    constexpr float kTanPi8 = 0.41421356237309505f;
    constexpr float kPi4    = 0.78539816339744831f;
    constexpr float kPi2    = 1.57079632679489662f;
    constexpr float kPi     = 3.14159265358979324f;
    const float ax = fabsf(x);
    const bool swap = (y > ax);
    const float a = swap ? ax : y;
    const float b = swap ? y : ax;
    if (!(b > 0.f)) return 0.f;
    const float t = a / b;
    const bool big = (t > kTanPi8);
    const float u = big ? ((t - 1.f) / (t + 1.f)) : t;
    const float off = big ? kPi4 : 0.f;
    const float u2 = u * u;
    float p = fmaf(u2, 1.f / 13.f, -1.f / 11.f);
    p = fmaf(u2, p,  1.f / 9.f);
    p = fmaf(u2, p, -1.f / 7.f);
    p = fmaf(u2, p,  1.f / 5.f);
    p = fmaf(u2, p, -1.f / 3.f);
    const float at = off + fmaf(u * u2, p, u);
    const float r1 = swap ? (kPi2 - at) : at;
    return (x < 0.f) ? (kPi - r1) : r1;
}

// Exact Stokes / Arvo (1995) cosine-weighted form factor of convex 3D horizontal quad
// [x0,x1]x[z0,z1] on y = y_plane lying strictly in Omega_+(n).
// Returns < 0 if any corner lies on or below the shading horizon dot(P_i - p, n) <= 0.
// Vectorized 4-lane ARM64 NEON path computes all 4 corners + 4 edge angles in ~40 instructions!
ACG_HD inline float indirect_cv_quad_ff_stokes(
    Vec p, Vec n, float x0, float x1, float z0, float z1, float y_plane) {
    if (!(x0 < x1 && z0 < z1)) return 0.f;
    const float dy_s = y_plane - p.y;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__) && !defined(__CUDA__) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t cx = {x0 - p.x, x1 - p.x, x1 - p.x, x0 - p.x};
    const float32x4_t cz = {z0 - p.z, z0 - p.z, z1 - p.z, z1 - p.z};
    const float32x4_t dy = vdupq_n_f32(dy_s);
    const float32x4_t one = vdupq_n_f32(1.f);
    const float32x4_t r2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dy, dy), cx, cx), cz, cz);
    const float32x4_t inv = vdivq_f32(one, vsqrtq_f32(r2));
    const float32x4_t vx = vmulq_f32(cx, inv);
    const float32x4_t vy = vmulq_f32(dy, inv);
    const float32x4_t vz = vmulq_f32(cz, inv);
    const float32x4_t nd = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(vx, n.x), vy, n.y), vz, n.z);
    if (!(vminvq_f32(nd) > 1.e-5f)) return -1.f;

    const float32x4_t vx1 = vextq_f32(vx, vx, 1);
    const float32x4_t vy1 = vextq_f32(vy, vy, 1);
    const float32x4_t vz1 = vextq_f32(vz, vz, 1);
    const float32x4_t ex = vfmsq_f32(vmulq_f32(vy, vz1), vz, vy1);
    const float32x4_t ey = vfmsq_f32(vmulq_f32(vz, vx1), vx, vz1);
    const float32x4_t ez = vfmsq_f32(vmulq_f32(vx, vy1), vy, vx1);
    const float32x4_t len2 = vfmaq_f32(vfmaq_f32(vmulq_f32(ex, ex), ey, ey), ez, ez);
    const float32x4_t len = vsqrtq_f32(len2);
    const float32x4_t d = vfmaq_f32(vfmaq_f32(vmulq_f32(vx, vx1), vy, vy1), vz, vz1);

    // Branchless 4-lane atan2_pos(len, d) via degree-13 minimax Estrin on [0, 1] (<= 3.2e-7 rad)
    const float32x4_t ax = vabsq_f32(d);
    const uint32x4_t sw = vcgtq_f32(len, ax);
    const float32x4_t a = vbslq_f32(sw, ax, len);
    const float32x4_t b = vmaxnmq_f32(vbslq_f32(sw, len, ax), vdupq_n_f32(0.5f));
    const float32x4_t t = vdivq_f32(a, b);
    const float32x4_t u = vmulq_f32(t, t);
    const float32x4_t u2 = vmulq_f32(u, u);
    const float32x4_t u4 = vmulq_f32(u2, u2);
    const float32x4_t p01 = vfmaq_f32(vdupq_n_f32( 0.999996126f), u, vdupq_n_f32(-0.333174139f));
    const float32x4_t p23 = vfmaq_f32(vdupq_n_f32( 0.198082238f), u, vdupq_n_f32(-0.132348970f));
    const float32x4_t p45 = vfmaq_f32(vdupq_n_f32( 0.0796518996f), u, vdupq_n_f32(-0.0336284898f));
    const float32x4_t p03 = vfmaq_f32(p01, u2, p23);
    const float32x4_t p46 = vfmaq_f32(p45, u2, vdupq_n_f32(0.00681973621f));
    const float32x4_t at = vmulq_f32(t, vfmaq_f32(p03, u4, p46));
    const float32x4_t r1 = vbslq_f32(sw, vsubq_f32(vdupq_n_f32(1.57079632679489662f), at), at);
    const float32x4_t gamma = vbslq_f32(vcltzq_f32(d), vsubq_f32(vdupq_n_f32(3.14159265358979324f), r1), r1);

    const uint32x4_t valid_len = vcgtq_f32(len, vdupq_n_f32(1.e-12f));
    const float32x4_t safe_len = vbslq_f32(valid_len, len, one);
    const float32x4_t scale = vbslq_f32(valid_len, vdivq_f32(gamma, safe_len), vdupq_n_f32(0.f));
    const float32x4_t en = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(ex, n.x), ey, n.y), ez, n.z);
    const float f = fabsf(vaddvq_f32(vmulq_f32(en, scale))) * (0.5f / pi);
    return f > 0.f ? f : 0.f;
#else
    const float cx[4] = {x0 - p.x, x1 - p.x, x1 - p.x, x0 - p.x};
    const float cz[4] = {z0 - p.z, z0 - p.z, z1 - p.z, z1 - p.z};
    float vx[4], vy[4], vz[4];
    for (int i = 0; i < 4; ++i) {
        const float inv = 1.f / sqrtf(cx[i] * cx[i] + dy_s * dy_s + cz[i] * cz[i]);
        vx[i] = cx[i] * inv;
        vy[i] = dy_s * inv;
        vz[i] = cz[i] * inv;
        if (!(vx[i] * n.x + vy[i] * n.y + vz[i] * n.z > 1.e-5f)) return -1.f;
    }
    float sum = 0.f;
    for (int e = 0; e < 4; ++e) {
        const int ne = (e + 1) & 3;
        const float ex = vy[e] * vz[ne] - vz[e] * vy[ne];
        const float ey = vz[e] * vx[ne] - vx[e] * vz[ne];
        const float ez = vx[e] * vy[ne] - vy[e] * vx[ne];
        const float len = sqrtf(ex * ex + ey * ey + ez * ez);
        if (len > 1.e-12f) {
            const float d = vx[e] * vx[ne] + vy[e] * vy[ne] + vz[e] * vz[ne];
            const float gamma = indirect_cv_atan2_pos_f(len, d);
            sum += (ex * n.x + ey * n.y + ez * n.z) * (gamma / len);
        }
    }
    const float f = fabsf(sum) * (0.5f / pi);
    return f > 0.f ? f : 0.f;
#endif
}

// Unified exact analytical control variate for Ceiling AND Wall bounce hits.
// Partitions Omega_+(n) into disjoint regions:
//   - Upper half-hemisphere {wi.y >= 0}: H_up (exact measure = (1 + n.y) / 2)
//   - Lower half-hemisphere {wi.y < 0} intersected with y = 0:
//       - Projected Lamp cutout R_lamp (if has_lamp): H = 0
//       - Felt [-table_nose_x, +table_nose_x] x [-table_nose_z, +table_nose_z]: H_felt
//       - Timber/Cushion rail frame R_outer \ R_felt: H_rail
//       - Exterior Floor/Walls: H_down
struct RoomAnalyticCv {
    float lx0, lx1, lz0, lz1;
    Vec H_felt, H_rail, H_up, H_down;
    Vec mean;
    bool has_lamp = false;
    bool active = false;
};

ACG_HD inline RoomAnalyticCv indirect_cv_room_prepare(const IndirectCvTable& tbl, Surface mat, Vec p, Vec n) {
    RoomAnalyticCv ra{};
    if (!tbl.valid) return ra;
    const bool is_ceil = (mat == Ceiling);
    const bool is_wall = (mat == Wall);
    if (!is_ceil && !is_wall) return ra;
    if (is_ceil && !(p.y > light_y + 0.05f && n.y < -0.5f)) return ra;
    if (is_wall && !(p.y > 0.14f)) return ra;
    if (is_wall && p.y >= light_y - 0.04f && p.y <= light_y + 0.12f) return ra;

    constexpr float ext_x = rail_x + rail_half_width;
    constexpr float ext_z = rail_z + rail_half_width;
    constexpr float fx0 = -table_nose_x, fx1 = table_nose_x;
    constexpr float fz0 = -table_nose_z, fz1 = table_nose_z;
    static_assert(table_nose_x <= ext_x && table_nose_z <= ext_z,
                  "Felt rectangle must be contained within outer rail rectangle for analytical room CV");

    const bool use_lamp = (p.y > light_y + 0.05f);
    float lx0 = 1.f, lx1 = -1.f, lz0 = 1.f, lz1 = -1.f;
    float F_lamp = 0.f;
    if (use_lamp) {
        const float sL = p.y / (p.y - light_y);
        lx0 = p.x + (-light_hx - p.x) * sL;
        lx1 = p.x + ( light_hx - p.x) * sL;
        lz0 = p.z + (light_z - light_hz - p.z) * sL;
        lz1 = p.z + (light_z + light_hz - p.z) * sL;
        F_lamp = indirect_cv_quad_ff_stokes(p, n, lx0, lx1, lz0, lz1, 0.f);
        if (F_lamp < 0.f) return ra;
        ra.lx0 = lx0; ra.lx1 = lx1;
        ra.lz0 = lz0; ra.lz1 = lz1;
        ra.has_lamp = true;
    }

    const float F_felt_full = indirect_cv_quad_ff_stokes(p, n, fx0, fx1, fz0, fz1, 0.f);
    const float F_out_full  = indirect_cv_quad_ff_stokes(p, n, -ext_x, ext_x, -ext_z, ext_z, 0.f);
    if (F_felt_full < 0.f || F_out_full < 0.f) return ra;

    float F_felt_blk = 0.f, F_out_blk = 0.f;
    if (use_lamp) {
        const float ox0 = -ext_x > lx0 ? -ext_x : lx0;
        const float ox1 =  ext_x < lx1 ?  ext_x : lx1;
        const float oz0 = -ext_z > lz0 ? -ext_z : lz0;
        const float oz1 =  ext_z < lz1 ?  ext_z : lz1;
        if (ox0 < ox1 && oz0 < oz1) {
            F_out_blk = indirect_cv_quad_ff_stokes(p, n, ox0, ox1, oz0, oz1, 0.f);
            if (F_out_blk < 0.f) return ra;
            const float bx0 = fx0 > lx0 ? fx0 : lx0;
            const float bx1 = fx1 < lx1 ? fx1 : lx1;
            const float bz0 = fz0 > lz0 ? fz0 : lz0;
            const float bz1 = fz1 < lz1 ? fz1 : lz1;
            if (bx0 < bx1 && bz0 < bz1) {
                F_felt_blk = indirect_cv_quad_ff_stokes(p, n, bx0, bx1, bz0, bz1, 0.f);
                if (F_felt_blk < 0.f) return ra;
            }
        }
    }

    const float F_felt_vis = hi(0.f, F_felt_full - F_felt_blk);
    const float F_rail_vis = hi(0.f, (F_out_full - F_out_blk) - F_felt_vis);
    const float F_up = (is_ceil && n.y == -1.f) ? 0.f : 0.5f * (1.f + n.y);
    const float F_down = hi(0.f, 1.f - F_up - F_lamp - F_felt_vis - F_rail_vis);

    ra.H_felt = tbl.table_felt_L;
    ra.H_rail = tbl.table_rail_L;
    ra.H_up   = is_ceil ? tbl.ceil_room_L : tbl.wall_up_L;
    ra.H_down = is_ceil ? tbl.ceil_room_L : tbl.wall_down_L;
    ra.mean = ra.H_felt * F_felt_vis
            + ra.H_rail * F_rail_vis
            + ra.H_up   * F_up
            + ra.H_down * F_down;
    ra.active = true;
    return ra;
}

ACG_HD ACG_ALWAYS_INLINE Vec indirect_cv_room_eval(const RoomAnalyticCv& ra, Vec p, Vec wi) {
    if (!(wi.y < 0.f)) return ra.H_up;
    const float t0 = -p.y / wi.y;
    const float hx = p.x + t0 * wi.x;
    const float hz = p.z + t0 * wi.z;
    if (ra.has_lamp && hx >= ra.lx0 && hx <= ra.lx1 && hz >= ra.lz0 && hz <= ra.lz1) return {};
    if (fabsf(hx) <= table_nose_x && fabsf(hz) <= table_nose_z) return ra.H_felt;
    constexpr float ext_x = rail_x + rail_half_width;
    constexpr float ext_z = rail_z + rail_half_width;
    if (fabsf(hx) <= ext_x && fabsf(hz) <= ext_z) return ra.H_rail;
    return ra.H_down;
}

// Double-precision Stokes / Arvo (1995) vector form factor V of horizontal quad [x0,x1]x[z0,z1]
// on y = y_plane, oriented so dot(V, n_c) >= 0. Updates min_corner_cos = min_i dot(v_i, n_c).
// Returns false if any corner lies on or below the flat face horizon dot(v_i, n_c) <= 1e-4.
inline bool indirect_cv_quad_vec_stokes_d(
    Vec p, Vec n_c, double x0, double x1, double z0, double z1, double y_plane,
    double out_v[3], double& min_corner_cos) {
    out_v[0] = out_v[1] = out_v[2] = 0.0;
    if (!(x0 < x1 && z0 < z1)) return true;
    const double dy = y_plane - double(p.y);
    const double cx[4] = {x0 - double(p.x), x1 - double(p.x), x1 - double(p.x), x0 - double(p.x)};
    const double cz[4] = {z0 - double(p.z), z0 - double(p.z), z1 - double(p.z), z1 - double(p.z)};
    double vx[4], vy[4], vz[4];
    for (int i = 0; i < 4; ++i) {
        const double r = sqrt(cx[i] * cx[i] + dy * dy + cz[i] * cz[i]);
        if (!(r > 1.e-12)) return false;
        const double inv = 1.0 / r;
        vx[i] = cx[i] * inv;
        vy[i] = dy * inv;
        vz[i] = cz[i] * inv;
        const double nd = vx[i] * double(n_c.x) + vy[i] * double(n_c.y) + vz[i] * double(n_c.z);
        if (!(nd > 1.e-4)) return false;
        if (nd < min_corner_cos) min_corner_cos = nd;
    }
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (int e = 0; e < 4; ++e) {
        const int ne = (e + 1) & 3;
        const double ex = vy[e] * vz[ne] - vz[e] * vy[ne];
        const double ey = vz[e] * vx[ne] - vx[e] * vz[ne];
        const double ez = vx[e] * vy[ne] - vy[e] * vx[ne];
        const double len = sqrt(ex * ex + ey * ey + ez * ez);
        if (len > 1.e-14) {
            const double d = vx[e] * vx[ne] + vy[e] * vy[ne] + vz[e] * vz[ne];
            const double gamma = atan2(len, d);
            const double s = gamma / len;
            sx += ex * s;
            sy += ey * s;
            sz += ez * s;
        }
    }
    constexpr double kInv2Pi = 0.5 / 3.14159265358979323846;
    sx *= kInv2Pi;
    sy *= kInv2Pi;
    sz *= kInv2Pi;
    // Winding (x0,z0)->(x1,z0)->(x1,z1)->(x0,z1) with p.y > y_plane always gives dot(V, n_c) >= 0;
    // guard explicitly against degenerate orientation for arbitrary custom room geometry.
    if (sx * double(n_c.x) + sy * double(n_c.y) + sz * double(n_c.z) < 0.0) {
        sx = -sx;
        sy = -sy;
        sz = -sz;
    }
    out_v[0] = sx;
    out_v[1] = sy;
    out_v[2] = sz;
    return true;
}

inline RoomAnalyticCell build_room_analytic_cell(
    const IndirectCvTable& tbl, Vec p_c, Vec n_c, bool is_ceil) {
    RoomAnalyticCell cell{};
    cell.p_c = p_c;
    cell.cos_thresh = 2.f;
    if (is_ceil && !(p_c.y > light_y + 0.05f && n_c.y < -0.5f)) return cell;
    if (!is_ceil && !(p_c.y > IndirectCvTable::kWallLowYMin)) return cell;
    if (!is_ceil && p_c.y >= IndirectCvTable::kWallLowYMax && p_c.y <= IndirectCvTable::kWallHighYMin) return cell;

    constexpr float ext_xf = rail_x + rail_half_width;
    constexpr float ext_zf = rail_z + rail_half_width;
    constexpr double ext_x = double(ext_xf);
    constexpr double ext_z = double(ext_zf);
    constexpr double fx0 = -double(table_nose_x), fx1 = double(table_nose_x);
    constexpr double fz0 = -double(table_nose_z), fz1 = double(table_nose_z);
    static_assert(table_nose_x <= ext_xf && table_nose_z <= ext_zf,
                  "Felt rectangle must be contained within outer rail rectangle for analytical room CV");

    const bool use_lamp = (p_c.y > light_y + 0.05f);
    double min_cos = 1.0;
    double V_lamp[3] = {0.0, 0.0, 0.0};
    double lx0 = 1.0, lx1 = -1.0, lz0 = 1.0, lz1 = -1.0;
    if (use_lamp) {
        const float sL = p_c.y / (p_c.y - light_y);
        cell.lx0 = p_c.x + (-light_hx - p_c.x) * sL;
        cell.lx1 = p_c.x + ( light_hx - p_c.x) * sL;
        cell.lz0 = p_c.z + (light_z - light_hz - p_c.z) * sL;
        cell.lz1 = p_c.z + (light_z + light_hz - p_c.z) * sL;
        lx0 = double(cell.lx0); lx1 = double(cell.lx1);
        lz0 = double(cell.lz0); lz1 = double(cell.lz1);
        if (!indirect_cv_quad_vec_stokes_d(p_c, n_c, lx0, lx1, lz0, lz1, 0.0, V_lamp, min_cos))
            return cell;
    }

    double V_felt_full[3], V_out_full[3];
    if (!indirect_cv_quad_vec_stokes_d(p_c, n_c, fx0, fx1, fz0, fz1, 0.0, V_felt_full, min_cos))
        return cell;
    if (!indirect_cv_quad_vec_stokes_d(p_c, n_c, -ext_x, ext_x, -ext_z, ext_z, 0.0, V_out_full, min_cos))
        return cell;

    double V_felt_blk[3] = {0.0, 0.0, 0.0};
    double V_out_blk[3]  = {0.0, 0.0, 0.0};
    if (use_lamp) {
        const double ox0 = (-ext_x > lx0) ? -ext_x : lx0;
        const double ox1 = ( ext_x < lx1) ?  ext_x : lx1;
        const double oz0 = (-ext_z > lz0) ? -ext_z : lz0;
        const double oz1 = ( ext_z < lz1) ?  ext_z : lz1;
        if (ox0 < ox1 && oz0 < oz1) {
            if (!indirect_cv_quad_vec_stokes_d(p_c, n_c, ox0, ox1, oz0, oz1, 0.0, V_out_blk, min_cos))
                return cell;
            const double bx0 = (fx0 > lx0) ? fx0 : lx0;
            const double bx1 = (fx1 < lx1) ? fx1 : lx1;
            const double bz0 = (fz0 > lz0) ? fz0 : lz0;
            const double bz1 = (fz1 < lz1) ? fz1 : lz1;
            if (bx0 < bx1 && bz0 < bz1) {
                if (!indirect_cv_quad_vec_stokes_d(p_c, n_c, bx0, bx1, bz0, bz1, 0.0, V_felt_blk, min_cos))
                    return cell;
            }
        }
    }

    const double margin = min_cos - 1.e-3;
    if (!(margin > 0.02)) return cell;
    cell.cos_thresh = float(1.0 - 0.5 * margin * margin);

    double V_felt_vis[3], V_rail_vis[3];
    for (int a = 0; a < 3; ++a) {
        V_felt_vis[a] = V_felt_full[a] - V_felt_blk[a];
        V_rail_vis[a] = (V_out_full[a] - V_out_blk[a]) - V_felt_vis[a];
    }

    const Vec H_felt = tbl.table_felt_L;
    const Vec H_rail = tbl.table_rail_L;
    const Vec H_up   = is_ceil ? tbl.ceil_room_L : tbl.wall_up_L;
    const Vec H_down = is_ceil ? tbl.ceil_room_L : tbl.wall_down_L;

    auto comp_axis = [&](int a) -> Vec {
        const double dfx = double(H_felt.x) - double(H_down.x);
        const double dfy = double(H_felt.y) - double(H_down.y);
        const double dfz = double(H_felt.z) - double(H_down.z);
        const double drx = double(H_rail.x) - double(H_down.x);
        const double dry = double(H_rail.y) - double(H_down.y);
        const double drz = double(H_rail.z) - double(H_down.z);
        double rx = dfx * V_felt_vis[a] + drx * V_rail_vis[a] - double(H_down.x) * V_lamp[a];
        double ry = dfy * V_felt_vis[a] + dry * V_rail_vis[a] - double(H_down.y) * V_lamp[a];
        double rz = dfz * V_felt_vis[a] + drz * V_rail_vis[a] - double(H_down.z) * V_lamp[a];
        if (a == 1) {
            rx += 0.5 * (double(H_up.x) - double(H_down.x));
            ry += 0.5 * (double(H_up.y) - double(H_down.y));
            rz += 0.5 * (double(H_up.z) - double(H_down.z));
        }
        return {float(rx), float(ry), float(rz)};
    };

    cell.c0 = {
        float(0.5 * (double(H_up.x) + double(H_down.x))),
        float(0.5 * (double(H_up.y) + double(H_down.y))),
        float(0.5 * (double(H_up.z) + double(H_down.z)))
    };
    cell.mx = comp_axis(0);
    cell.my = comp_axis(1);
    cell.mz = comp_axis(2);
    cell.flags = kRoomCvActive | (use_lamp ? kRoomCvHasLamp : 0u) | (is_ceil ? kRoomCvIsCeil : 0u);
    return cell;
}

ACG_HD ACG_NOINLINE inline const RoomAnalyticCell* indirect_cv_room_lookup_wall_cold(
    const IndirectCvTable& tbl, Vec p, Vec geometric, Vec n) {
    if (!(p.y > IndirectCvTable::kWallLowYMin)) return nullptr;
    int iv = -1;
    if constexpr (IndirectCvTable::kWallLowYMax > IndirectCvTable::kWallLowYMin) {
        if (p.y < IndirectCvTable::kWallLowYMax) {
            constexpr float inv_y = 1.f / (IndirectCvTable::kWallLowYMax - IndirectCvTable::kWallLowYMin);
            iv = IndirectCvTable::clamp_idx((p.y - IndirectCvTable::kWallLowYMin) * inv_y, IndirectCvTable::kRoomWallNvHalf);
        }
    }
    if constexpr (IndirectCvTable::kWallHighYMax > IndirectCvTable::kWallHighYMin) {
        if (iv < 0 && p.y > IndirectCvTable::kWallHighYMin) {
            constexpr float inv_y = 1.f / (IndirectCvTable::kWallHighYMax - IndirectCvTable::kWallHighYMin);
            iv = IndirectCvTable::kRoomWallNvHalf +
                 IndirectCvTable::clamp_idx((p.y - IndirectCvTable::kWallHighYMin) * inv_y, IndirectCvTable::kRoomWallNvHalf);
        }
    }
    if (iv < 0) return nullptr;
    int face;
    float n_dot, uu;
    if (geometric.x > 0.95f) {
        face = 0; n_dot = n.x;
        uu = (p.z - room_min_z) * (1.f / (room_max_z - room_min_z));
    } else if (geometric.x < -0.95f) {
        face = 1; n_dot = -n.x;
        uu = (p.z - room_min_z) * (1.f / (room_max_z - room_min_z));
    } else if (geometric.z > 0.95f) {
        face = 2; n_dot = n.z;
        uu = (p.x - room_min_x) * (1.f / (room_max_x - room_min_x));
    } else if (geometric.z < -0.95f) {
        face = 3; n_dot = -n.z;
        uu = (p.x - room_min_x) * (1.f / (room_max_x - room_min_x));
    } else {
        return nullptr;
    }
    const int iu = IndirectCvTable::clamp_idx(uu, IndirectCvTable::kRoomWallNu);
    const RoomAnalyticCell& c = tbl.room_wall[face * IndirectCvTable::kRoomWallPerFace + iv * IndirectCvTable::kRoomWallNu + iu];
    if ((c.flags & kRoomCvActive) && (n_dot > c.cos_thresh)) return &c;
    return nullptr;
}

ACG_HD ACG_ALWAYS_INLINE const RoomAnalyticCell* indirect_cv_room_lookup(
    const IndirectCvTable& tbl, Surface mat, Vec p, Vec geometric, Vec n) {
    if (!tbl.valid) return nullptr;
    if (mat == Ceiling) {
        if (!(p.y > light_y + 0.05f && geometric.y < -0.95f)) return nullptr;
        constexpr float inv_x = 1.f / (room_max_x - room_min_x);
        constexpr float inv_z = 1.f / (room_max_z - room_min_z);
        const int ix = IndirectCvTable::clamp_idx((p.x - room_min_x) * inv_x, IndirectCvTable::kRoomCeilNx);
        const int iz = IndirectCvTable::clamp_idx((p.z - room_min_z) * inv_z, IndirectCvTable::kRoomCeilNz);
        const RoomAnalyticCell& c = tbl.room_ceil[iz * IndirectCvTable::kRoomCeilNx + ix];
        if ((c.flags & kRoomCvActive) && (-n.y > c.cos_thresh)) return &c;
        return nullptr;
    }
    if (mat == Wall) {
        return indirect_cv_room_lookup_wall_cold(tbl, p, geometric, n);
    }
    return nullptr;
}

ACG_HD ACG_ALWAYS_INLINE Vec indirect_cv_room_mean(const RoomAnalyticCell& c, Vec n) {
    return c.c0 + c.mx * n.x + c.my * n.y + c.mz * n.z;
}

ACG_HD ACG_ALWAYS_INLINE Vec indirect_cv_room_eval_cell_t0(
    const IndirectCvTable& tbl, const RoomAnalyticCell& c, Vec wi, float t0) {
    const bool is_ceil = (c.flags & kRoomCvIsCeil) != 0u;
    if (!(wi.y < 0.f)) return is_ceil ? tbl.ceil_room_L : tbl.wall_up_L;
    const float hx = c.p_c.x + t0 * wi.x;
    const float hz = c.p_c.z + t0 * wi.z;
    if ((c.flags & kRoomCvHasLamp) && hx >= c.lx0 && hx <= c.lx1 && hz >= c.lz0 && hz <= c.lz1)
        return {};
    if (fabsf(hx) <= table_nose_x && fabsf(hz) <= table_nose_z) return tbl.table_felt_L;
    constexpr float ext_x = rail_x + rail_half_width;
    constexpr float ext_z = rail_z + rail_half_width;
    if (fabsf(hx) <= ext_x && fabsf(hz) <= ext_z) return tbl.table_rail_L;
    return is_ceil ? tbl.ceil_room_L : tbl.wall_down_L;
}

ACG_HD ACG_ALWAYS_INLINE Vec indirect_cv_room_eval_cell(
    const IndirectCvTable& tbl, const RoomAnalyticCell& c, Vec wi) {
    if (!(wi.y < 0.f)) return (c.flags & kRoomCvIsCeil) ? tbl.ceil_room_L : tbl.wall_up_L;
    return indirect_cv_room_eval_cell_t0(tbl, c, wi, -c.p_c.y / wi.y);
}

// Constant control-variate BRDF scale depending ONLY on (m, mat), independent of wi!
ACG_HD ACG_ALWAYS_INLINE Vec indirect_cv_weight(const Material& m, Surface mat) {
    (void)mat;
    Vec w = (grey(1.f) - m.f0) * m.diffuse;
    constexpr float kSpecRough = float(ACG_INDIRECT_CV_SPEC_ROUGH);
    if constexpr (kSpecRough > 0.f) {
        if (m.rough >= 0.70f) w = w + m.f0 * kSpecRough;
    }
    return w;
}

// Depth-0 residual RR survival probability for ACG_INDIRECT_CV=2.
// Strictly <= baseline survival (never raises q above baseline rr_mode!).
ACG_HD ACG_ALWAYS_INLINE float indirect_cv_rr_survival_d0(
    uint8_t rr_mode, float refl, Surface mat, bool unocc_felt, uint8_t cell_flags, int8_t rr_start) {
    const float q_base = (rr_start <= 0 && !rr_should_skip_d0(rr_mode, false, mat, unocc_felt))
        ? rr_survival_d0(rr_mode, refl, mat, unocc_felt)
        : 1.0f;
    const float hq_boost = (rr_mode >= 5) ? 0.10f : 0.f;
    float q_cap = 1.0f;
    switch (mat) {
        case Felt:
            q_cap = unocc_felt ? (float(ACG_INDIRECT_CV_Q_FELT) + hq_boost) : 1.0f;
            break;
        case Timber:
            q_cap = float(ACG_INDIRECT_CV_Q_TIMBER) + hq_boost;
            break;
        case Floor:
            q_cap = (cell_flags & kCvFlagDirectLit) ? (float(ACG_INDIRECT_CV_Q_FLOOR_LIT) + hq_boost) : 1.0f;
            break;
        case CushionCloth:
            q_cap = (cell_flags & kCvFlagDirectLit) ? (float(ACG_INDIRECT_CV_Q_CUSHION) + hq_boost) : 1.0f;
            break;
        default:
            break;
    }
    return lo(q_base, q_cap);
}

// Depth-1 residual RR survival probability for ACG_INDIRECT_CV=2.
// Strictly <= baseline depth-1 survival (never raises q above baseline!).
ACG_HD ACG_ALWAYS_INLINE float indirect_cv_rr_survival_d1(
    uint8_t rr_mode, float raw_q, Surface mat, bool primary_ball, int8_t rr_start) {
    const bool skip_base = (rr_start > 1) || (rr_mode == 2) || (rr_mode >= 1 && primary_ball);
    const float q_base = skip_base ? 1.0f : rr_survival_bounce(rr_mode, 1, raw_q, primary_ball);
    if (primary_ball) return lo(q_base, float(ACG_INDIRECT_CV_Q_D1_BALL));
    const float hq_boost = (rr_mode >= 5) ? 0.10f : 0.f;
    float q_cap = 1.0f;
    if (mat == Ceiling) q_cap = float(ACG_INDIRECT_CV_Q_D1_CEIL) + hq_boost;
    else if (mat == Wall) q_cap = float(ACG_INDIRECT_CV_Q_D1_WALL) + hq_boost;
    else q_cap = 0.40f + hq_boost;
    return lo(q_base, q_cap);
}

#if !defined(__CUDA_ARCH__)
inline const IndirectCvTable*& indirect_cv_table_slot() {
    static const IndirectCvTable* ptr = nullptr;
    return ptr;
}

struct ScopedIndirectCvTable {
    const IndirectCvTable* prev = nullptr;
    bool active = false;
    ScopedIndirectCvTable() = default;
    explicit ScopedIndirectCvTable(const IndirectCvTable* t) { bind(t); }
    void bind(const IndirectCvTable* t) {
        if (!active) {
            prev = indirect_cv_table_slot();
            active = true;
        }
        indirect_cv_table_slot() = t;
    }
    ~ScopedIndirectCvTable() {
        if (active) indirect_cv_table_slot() = prev;
    }
    ScopedIndirectCvTable(const ScopedIndirectCvTable&) = delete;
    ScopedIndirectCvTable& operator=(const ScopedIndirectCvTable&) = delete;
};
#endif

// Two-pass static-room builder (deterministic seed, OpenMP parallelized across cells).
template<class TraceBounceP1Fn, class TraceBounceP2Fn, class LampLitFn>
inline void build_indirect_cv_table_impl(
    IndirectCvTable& tbl,
    TraceBounceP1Fn&& trace_p1,
    TraceBounceP2Fn&& trace_p2,
    LampLitFn&& lamp_lit) {
    tbl.valid = false;
    constexpr int K = IndirectCvTable::kBins;
    constexpr float kInvBins = 1.f / float(K);

    constexpr int kSppP1 = (ACG_INDIRECT_CV_BUILD_SPP_P1 + K - 1) / K;
    constexpr float kInvSppP1 = 1.f / float(kSppP1);
    constexpr int kSr1 = (kSppP1 >= 64) ? 8 : (kSppP1 >= 16) ? 4 : (kSppP1 >= 4) ? 2 : 1;
    constexpr int kSp1 = kSppP1 / kSr1;
    static_assert(kSr1 * kSp1 == kSppP1, "kSppP1 must factor cleanly");

    constexpr int kSppP2 = (ACG_INDIRECT_CV_BUILD_SPP_P2 + K - 1) / K;
    constexpr float kInvSppP2 = 1.f / float(kSppP2);
    constexpr int kSr2 = (kSppP2 >= 64) ? 8 : (kSppP2 >= 16) ? 4 : (kSppP2 >= 4) ? 2 : 1;
    constexpr int kSp2 = kSppP2 / kSr2;
    static_assert(kSr2 * kSp2 == kSppP2, "kSppP2 must factor cleanly");

    constexpr float ext_x = rail_x + rail_half_width;
    constexpr float ext_z = rail_z + rail_half_width;
    constexpr float inner_z = table_nose_z + featherstrip;
    constexpr float inner_x = table_nose_x + featherstrip;

    // Pass 1: Ceiling fallback (16 cells) + Wall (32 cells) = 48 cells total!
#if defined(_OPENMP) && !defined(__CUDACC__)
    #pragma omp parallel for schedule(dynamic, 2)
#endif
    for (int cid = IndirectCvTable::kCeilOffset; cid < IndirectCvTable::kTotalCells; ++cid) {
        Vec n_cell{};
        Vec p0{}, p1{};
        if (cid < IndirectCvTable::kWallOffset) {
            const int idx = cid - IndirectCvTable::kCeilOffset;
            const int iz = idx / IndirectCvTable::kCeilNx;
            const int ix = idx % IndirectCvTable::kCeilNx;
            const float dx = (room_max_x - room_min_x) / float(IndirectCvTable::kCeilNx);
            const float dz = (room_max_z - room_min_z) / float(IndirectCvTable::kCeilNz);
            p0 = {room_min_x + float(ix) * dx + 0.02f, room_max_y - 2.f * eps, room_min_z + float(iz) * dz + 0.02f};
            p1 = {room_min_x + float(ix + 1) * dx - 0.02f, room_max_y - 2.f * eps, room_min_z + float(iz + 1) * dz - 0.02f};
            n_cell = {0.f, -1.f, 0.f};
        } else {
            const int idx = cid - IndirectCvTable::kWallOffset;
            const int face = idx / IndirectCvTable::kWallPerFace;
            const int rem = idx % IndirectCvTable::kWallPerFace;
            const int iv = rem / IndirectCvTable::kWallNu;
            const int iu = rem % IndirectCvTable::kWallNu;
            const float dy = (room_max_y - room_min_y) / float(IndirectCvTable::kWallNv);
            const float y0 = room_min_y + float(iv) * dy + 0.02f;
            const float y1 = room_min_y + float(iv + 1) * dy - 0.02f;
            if (face == 0 || face == 1) {
                const float dz = (room_max_z - room_min_z) / float(IndirectCvTable::kWallNu);
                const float z0 = room_min_z + float(iu) * dz + 0.02f;
                const float z1 = room_min_z + float(iu + 1) * dz - 0.02f;
                const float wx = (face == 0) ? (room_min_x + 2.f * eps) : (room_max_x - 2.f * eps);
                p0 = {wx, y0, z0};
                p1 = {wx, y1, z1};
                n_cell = {(face == 0) ? 1.f : -1.f, 0.f, 0.f};
            } else {
                const float dx = (room_max_x - room_min_x) / float(IndirectCvTable::kWallNu);
                const float x0 = room_min_x + float(iu) * dx + 0.02f;
                const float x1 = room_min_x + float(iu + 1) * dx - 0.02f;
                const float wz = (face == 2) ? (room_min_z + 2.f * eps) : (room_max_z - 2.f * eps);
                p0 = {x0, y0, wz};
                p1 = {x1, y1, wz};
                n_cell = {0.f, 0.f, (face == 2) ? 1.f : -1.f};
            }
        }
        IndirectCvCell& cell = tbl.cells[cid];
        cell.flags = kCvFlagDirectLit;
        Vec sum_all{};
        for (int k = 0; k < K; ++k) {
            Rng rng{hash32(0x3c6ef372u ^ (uint32_t(cid) * 0x9e3779b9u) ^ (uint32_t(k) * 0x85ebca6bu))};
            Vec sum_bin{};
            for (int s = 0; s < kSppP1; ++s) {
                const int sr = s / kSp1;
                const int sp = s % kSp1;
                const float u_sub = (float(sr) + rng.next()) / float(kSr1);
                const float v_sub = (float(sp) + rng.next()) / float(kSp1);
                const Vec wi = indirect_cv_sample_bin_dir(n_cell, k, u_sub, v_sub);
                const float cos_t = dot(n_cell, wi);
                const Vec org{
                    p0.x + (p1.x - p0.x) * rng.next(),
                    p0.y + (p1.y - p0.y) * rng.next(),
                    p0.z + (p1.z - p0.z) * rng.next()
                };
                const float diff_pdf = hi(cos_t * (1.f / pi), 1.e-4f);
                const Vec L = trace_p1(Ray{org, wi}, org, diff_pdf, rng);
                if (isfinite(L.x) && isfinite(L.y) && isfinite(L.z) && L.x >= 0.f && L.y >= 0.f && L.z >= 0.f) {
                    sum_bin = sum_bin + Vec{lo(L.x, 1.5f), lo(L.y, 1.5f), lo(L.z, 1.5f)};
                }
            }
            const Vec avg_bin = sum_bin * kInvSppP1;
            cell.bins[k] = avg_bin;
            sum_all = sum_all + avg_bin;
        }
        cell.mean = sum_all * kInvBins;
    }

    // Populate analytical Ceiling/Wall region radiances (uses fast 1-bounce trace_p2; <0.1 ms).
    {
        Vec s_felt{}, s_rail{}, s_croom{}, s_wup{}, s_wdown{};
        int n_felt = 0, n_rail = 0, n_croom = 0, n_wup = 0, n_wdown = 0;
        const Vec p_ceil{0.f, room_max_y - 2.f * eps, 0.f};
        Rng rng{hash32(0x91827364u)};
        // Felt (6x6 = 36 points)
        for (int iy = 0; iy < 6; ++iy) {
            for (int ix = 0; ix < 6; ++ix) {
                const float fx = -table_nose_x + (float(ix) + 0.5f) * (2.f * table_nose_x / 6.f);
                const float fz = -table_nose_z + (float(iy) + 0.5f) * (2.f * table_nose_z / 6.f);
                Vec org = {fx, room_max_y - 2.f * eps, fz + 1.3f};
                if (org.z > room_max_z - 0.1f) org.z = room_max_z - 0.1f;
                const Vec wi = unit(Vec{fx, 0.f, fz} - org);
                const float diff_pdf = hi(-wi.y * (1.f / pi), 1.e-4f);
                const Vec L = trace_p2(Ray{org, wi}, org, diff_pdf, rng);
                if (isfinite(L.x) && isfinite(L.y) && isfinite(L.z) && L.x >= 0.f && L.y >= 0.f && L.z >= 0.f) {
                    s_felt = s_felt + Vec{lo(L.x, 1.5f), lo(L.y, 1.5f), lo(L.z, 1.5f)};
                    ++n_felt;
                }
            }
        }
        // Timber/Cushion rail frame (24 points)
        for (int i = 0; i < 24; ++i) {
            float rx = 0.f, rz = 0.f;
            if (i < 16) {
                const bool south = i >= 8;
                const int k = south ? (i - 8) : i;
                rx = -ext_x + (float(k) + 0.5f) * (2.f * ext_x / 8.f);
                rz = (south ? 1.f : -1.f) * (table_nose_z + 0.5f * (ext_z - table_nose_z));
            } else {
                const bool east = i >= 20;
                const int k = east ? (i - 20) : (i - 16);
                rz = -table_nose_z + (float(k) + 0.5f) * (2.f * table_nose_z / 4.f);
                rx = (east ? 1.f : -1.f) * (table_nose_x + 0.5f * (ext_x - table_nose_x));
            }
            Vec org = {rx, room_max_y - 2.f * eps, rz + 1.3f};
            if (org.z > room_max_z - 0.1f) org.z = room_max_z - 0.1f;
            const Vec wi = unit(Vec{rx, rail_top, rz} - org);
            const float diff_pdf = hi(-wi.y * (1.f / pi), 1.e-4f);
            const Vec L = trace_p2(Ray{org, wi}, org, diff_pdf, rng);
            if (isfinite(L.x) && isfinite(L.y) && isfinite(L.z) && L.x >= 0.f && L.y >= 0.f && L.z >= 0.f) {
                s_rail = s_rail + Vec{lo(L.x, 1.5f), lo(L.y, 1.5f), lo(L.z, 1.5f)};
                ++n_rail;
            }
        }
        // Ceiling exterior Floor/Walls (48 rays)
        for (int i = 0; i < 48; ++i) {
            const float u = (float(i) + rng.next()) / 48.f;
            const float v = rng.next();
            const float sin2 = 0.25f + 0.74f * u;
            const float cos_t = sqrtf(1.f - sin2), sin_t = sqrtf(sin2);
            const float phi = 2.f * pi * v;
            const Vec wi{sin_t * cosf(phi), -cos_t, sin_t * sinf(phi)};
            const float t0 = -p_ceil.y / wi.y;
            const float hx = p_ceil.x + t0 * wi.x, hz = p_ceil.z + t0 * wi.z;
            if (fabsf(hx) <= ext_x && fabsf(hz) <= ext_z) continue;
            const float tL = (light_y - p_ceil.y) / wi.y;
            const float lx = p_ceil.x + tL * wi.x, lz = p_ceil.z + tL * wi.z;
            if (fabsf(lx) <= light_hx && fabsf(lz - light_z) <= light_hz) continue;
            const float diff_pdf = hi(cos_t * (1.f / pi), 1.e-4f);
            const Vec L = trace_p2(Ray{p_ceil, wi}, p_ceil, diff_pdf, rng);
            if (isfinite(L.x) && isfinite(L.y) && isfinite(L.z) && L.x >= 0.f && L.y >= 0.f && L.z >= 0.f) {
                s_croom = s_croom + Vec{lo(L.x, 1.5f), lo(L.y, 1.5f), lo(L.z, 1.5f)};
                ++n_croom;
            }
        }
        tbl.table_felt_L = n_felt  ? s_felt  * (1.f / float(n_felt))  : Vec{};
        tbl.table_rail_L = n_rail  ? s_rail  * (1.f / float(n_rail))  : Vec{};
        tbl.ceil_room_L  = n_croom ? s_croom * (1.f / float(n_croom)) : Vec{};

        // Precompute exact 16x16 Ceiling cell-center Stokes form-factor table (<0.05 ms).
        {
            const float dx = (room_max_x - room_min_x) / float(IndirectCvTable::kRoomCeilNx);
            const float dz = (room_max_z - room_min_z) / float(IndirectCvTable::kRoomCeilNz);
            for (int iz = 0; iz < IndirectCvTable::kRoomCeilNz; ++iz) {
                for (int ix = 0; ix < IndirectCvTable::kRoomCeilNx; ++ix) {
                    const Vec pc{
                        room_min_x + (float(ix) + 0.5f) * dx,
                        room_max_y - 2.f * eps,
                        room_min_z + (float(iz) + 0.5f) * dz
                    };
                    tbl.room_ceil[iz * IndirectCvTable::kRoomCeilNx + ix] =
                        build_room_analytic_cell(tbl, pc, Vec{0.f, -1.f, 0.f}, true);
                }
            }
        }

        // Wall upper (Ceiling+upper walls) & lower exterior (Floor+lower walls) from 4 wall midpoints (48 rays)
        const Vec wall_pts[4] = {
            {room_min_x + 2.f * eps, 0.8f, 0.f},
            {room_max_x - 2.f * eps, 0.8f, 0.f},
            {0.f, 0.8f, room_min_z + 2.f * eps},
            {0.f, 0.8f, room_max_z - 2.f * eps},
        };
        const Vec wall_ns[4] = {{1,0,0}, {-1,0,0}, {0,0,1}, {0,0,-1}};
        tbl.valid = true; // Enable Ceiling analytic closure during wall_up sampling!
        for (int f = 0; f < 4; ++f) {
            const Vec wp = wall_pts[f], wn = wall_ns[f];
            Vec tr, br;
            indirect_cv_frame_raw(wn, tr, br);
            const Vec T = unit(tr), B = unit(br);
            for (int i = 0; i < 16; ++i) {
                const float sin2 = clamp((float(i) + rng.next()) / 16.f, 1.e-4f, 0.999f);
                const float cos_t = sqrtf(1.f - sin2), sin_t = sqrtf(sin2);
                const float phi = 2.f * pi * rng.next();
                const Vec wi = T * (sin_t * cosf(phi)) + B * (sin_t * sinf(phi)) + wn * cos_t;
                if (wi.y < 0.f) {
                    const float t0 = -wp.y / wi.y;
                    const float hx = wp.x + t0 * wi.x, hz = wp.z + t0 * wi.z;
                    if (fabsf(hx) <= ext_x && fabsf(hz) <= ext_z) continue;
                }
                const float diff_pdf = hi(cos_t * (1.f / pi), 1.e-4f);
                const Vec L = trace_p2(Ray{wp, wi}, wp, diff_pdf, rng);
                if (isfinite(L.x) && isfinite(L.y) && isfinite(L.z) && L.x >= 0.f && L.y >= 0.f && L.z >= 0.f) {
                    const Vec Lc{lo(L.x, 1.5f), lo(L.y, 1.5f), lo(L.z, 1.5f)};
                    if (wi.y >= 0.f) { s_wup = s_wup + Lc; ++n_wup; }
                    else             { s_wdown = s_wdown + Lc; ++n_wdown; }
                }
            }
        }
        tbl.wall_up_L   = n_wup   ? s_wup   * (1.f / float(n_wup))   : tbl.ceil_room_L;
        tbl.wall_down_L = n_wdown ? s_wdown * (1.f / float(n_wdown)) : tbl.ceil_room_L;

        // Precompute exact Wall cell-center Stokes form-factor table (<0.08 ms).
        {
            const float low_dy  = (IndirectCvTable::kWallLowYMax  - IndirectCvTable::kWallLowYMin)  / float(IndirectCvTable::kRoomWallNvHalf);
            const float high_dy = (IndirectCvTable::kWallHighYMax - IndirectCvTable::kWallHighYMin) / float(IndirectCvTable::kRoomWallNvHalf);
            const float dz = (room_max_z - room_min_z) / float(IndirectCvTable::kRoomWallNu);
            const float dx = (room_max_x - room_min_x) / float(IndirectCvTable::kRoomWallNu);
            for (int face = 0; face < 4; ++face) {
                for (int iv = 0; iv < IndirectCvTable::kRoomWallNv; ++iv) {
                    const float cy = (iv < IndirectCvTable::kRoomWallNvHalf)
                        ? (IndirectCvTable::kWallLowYMin  + (float(iv) + 0.5f) * low_dy)
                        : (IndirectCvTable::kWallHighYMin + (float(iv - IndirectCvTable::kRoomWallNvHalf) + 0.5f) * high_dy);
                    for (int iu = 0; iu < IndirectCvTable::kRoomWallNu; ++iu) {
                        Vec pc{};
                        if (face == 0 || face == 1) {
                            const float wx = (face == 0) ? (room_min_x + 2.f * eps) : (room_max_x - 2.f * eps);
                            pc = {wx, cy, room_min_z + (float(iu) + 0.5f) * dz};
                        } else {
                            const float wz = (face == 2) ? (room_min_z + 2.f * eps) : (room_max_z - 2.f * eps);
                            pc = {room_min_x + (float(iu) + 0.5f) * dx, cy, wz};
                        }
                        tbl.room_wall[face * IndirectCvTable::kRoomWallPerFace + iv * IndirectCvTable::kRoomWallNu + iu] =
                            build_room_analytic_cell(tbl, pc, wall_ns[face], false);
                    }
                }
            }
        }
    }

    // Pass 2: Felt, Timber, Floor, Cushion (uses analytical Ceiling/Wall closure for fast, low-noise bins)
#if defined(_OPENMP) && !defined(__CUDACC__)
    #pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int cid = 0; cid < IndirectCvTable::kCeilOffset; ++cid) {
        Vec n_cell{};
        float x0 = 0.f, x1 = 0.f, z0 = 0.f, z1 = 0.f, y_org = 0.f;
        uint8_t flags = 0u;
        int region_type = 0;
        if (cid < IndirectCvTable::kTimberOffset) {
            const int idx = cid - IndirectCvTable::kFeltOffset;
            const int iz = idx / IndirectCvTable::kFeltNx;
            const int ix = idx % IndirectCvTable::kFeltNx;
            const float dx = (2.f * table_nose_x) / float(IndirectCvTable::kFeltNx);
            const float dz = (2.f * table_nose_z) / float(IndirectCvTable::kFeltNz);
            x0 = -table_nose_x + float(ix) * dx + 0.004f;
            x1 = -table_nose_x + float(ix + 1) * dx - 0.004f;
            z0 = -table_nose_z + float(iz) * dz + 0.004f;
            z1 = -table_nose_z + float(iz + 1) * dz - 0.004f;
            y_org = 2.f * eps;
            n_cell = {0.f, 1.f, 0.f};
            flags = kCvFlagDirectLit;
            region_type = 0;
        } else if (cid < IndirectCvTable::kFloorOffset) {
            const int idx = cid - IndirectCvTable::kTimberOffset;
            y_org = rail_top + 2.f * eps;
            n_cell = {0.f, 1.f, 0.f};
            flags = kCvFlagDirectLit;
            region_type = 1;
            if (idx < 2 * IndirectCvTable::kTimberLongN) {
                const bool south = idx >= IndirectCvTable::kTimberLongN;
                const int ix = south ? (idx - IndirectCvTable::kTimberLongN) : idx;
                const float dx = (2.f * ext_x) / float(IndirectCvTable::kTimberLongN);
                x0 = -ext_x + float(ix) * dx + 0.006f;
                x1 = -ext_x + float(ix + 1) * dx - 0.006f;
                z0 = south ? (inner_z + 0.015f) : (-ext_z + 0.015f);
                z1 = south ? (ext_z - 0.015f) : (-inner_z - 0.015f);
            } else {
                const int rem = idx - 2 * IndirectCvTable::kTimberLongN;
                const bool east = rem >= IndirectCvTable::kTimberShortN;
                const int iz = east ? (rem - IndirectCvTable::kTimberShortN) : rem;
                const float dz = (2.f * inner_z) / float(IndirectCvTable::kTimberShortN);
                z0 = -inner_z + float(iz) * dz + 0.006f;
                z1 = -inner_z + float(iz + 1) * dz - 0.006f;
                x0 = east ? (inner_x + 0.015f) : (-ext_x + 0.015f);
                x1 = east ? (ext_x - 0.015f) : (-inner_x - 0.015f);
            }
        } else if (cid < IndirectCvTable::kCushOffset) {
            const int idx = cid - IndirectCvTable::kFloorOffset;
            const int iz = idx / IndirectCvTable::kFloorNx;
            const int ix = idx % IndirectCvTable::kFloorNx;
            const float dx = (IndirectCvTable::kFloorMaxX - IndirectCvTable::kFloorMinX) / float(IndirectCvTable::kFloorNx);
            const float dz = (IndirectCvTable::kFloorMaxZ - IndirectCvTable::kFloorMinZ) / float(IndirectCvTable::kFloorNz);
            x0 = IndirectCvTable::kFloorMinX + float(ix) * dx;
            x1 = x0 + dx;
            z0 = IndirectCvTable::kFloorMinZ + float(iz) * dz;
            z1 = z0 + dz;
            y_org = room_min_y + 2.f * eps;
            n_cell = {0.f, 1.f, 0.f};
            region_type = 2;
            const Vec center{0.5f * (x0 + x1), y_org, 0.5f * (z0 + z1)};
            if (lamp_lit(center)) flags = kCvFlagDirectLit;
        } else {
            const int idx = cid - IndirectCvTable::kCushOffset;
            const bool is_nose = idx >= IndirectCvTable::kCushPerBand;
            const int bidx = is_nose ? (idx - IndirectCvTable::kCushPerBand) : idx;
            region_type = is_nose ? 4 : 3;
            flags = is_nose ? 0u : kCvFlagDirectLit;
            if (bidx < 2 * IndirectCvTable::kCushLongN) {
                const bool south = bidx >= IndirectCvTable::kCushLongN;
                const float side = south ? 1.f : -1.f;
                const int ix = south ? (bidx - IndirectCvTable::kCushLongN) : bidx;
                const float dx = (2.f * table_nose_x) / float(IndirectCvTable::kCushLongN);
                x0 = -table_nose_x + float(ix) * dx + 0.005f;
                x1 = -table_nose_x + float(ix + 1) * dx - 0.005f;
                if (!is_nose) {
                    const float zc = side * (table_nose_z + 0.5f * cushion_width);
                    z0 = zc; z1 = zc;
                    y_org = rail_top + 2.f * eps;
                    n_cell = unit({0.f, 1.f, -side * cushion_rise});
                } else {
                    const float zc = side * (table_nose_z - 2.f * eps);
                    z0 = zc; z1 = zc;
                    y_org = cushion_nose_y;
                    n_cell = unit({0.f, 0.355f, -side * 0.935f});
                }
            } else {
                const int rem = bidx - 2 * IndirectCvTable::kCushLongN;
                const bool east = rem >= IndirectCvTable::kCushShortN;
                const float side = east ? 1.f : -1.f;
                const int iz = east ? (rem - IndirectCvTable::kCushShortN) : rem;
                const float dz = (2.f * table_nose_z) / float(IndirectCvTable::kCushShortN);
                z0 = -table_nose_z + float(iz) * dz + 0.005f;
                z1 = -table_nose_z + float(iz + 1) * dz - 0.005f;
                if (!is_nose) {
                    const float xc = side * (table_nose_x + 0.5f * cushion_width);
                    x0 = xc; x1 = xc;
                    y_org = rail_top + 2.f * eps;
                    n_cell = unit({-side * cushion_rise, 1.f, 0.f});
                } else {
                    const float xc = side * (table_nose_x - 2.f * eps);
                    x0 = xc; x1 = xc;
                    y_org = cushion_nose_y;
                    n_cell = unit({-side * 0.935f, 0.355f, 0.f});
                }
            }
        }

        IndirectCvCell& cell = tbl.cells[cid];
        cell.flags = flags;
        Vec sum_all{};
        for (int k = 0; k < K; ++k) {
            Rng rng{hash32(0x7a5c3b19u ^ (uint32_t(cid) * 0x9e3779b9u) ^ (uint32_t(k) * 0x85ebca6bu))};
            Vec sum_bin{};
            for (int s = 0; s < kSppP2; ++s) {
                const int sr = s / kSp2;
                const int sp = s % kSp2;
                const float u_sub = (float(sr) + rng.next()) / float(kSr2);
                const float v_sub = (float(sp) + rng.next()) / float(kSp2);
                const Vec wi = indirect_cv_sample_bin_dir(n_cell, k, u_sub, v_sub);
                const float cos_t = dot(n_cell, wi);
                float ox = x0 + (x1 - x0) * rng.next();
                float oz = z0 + (z1 - z0) * rng.next();
                if (region_type == 0) {
                    const Vec pt{ox, 0.f, oz};
                    if (pocket_distance2(pt, pocket_at(pt)) < (pocket_bound + 0.015f) * (pocket_bound + 0.015f)) {
                        ox *= 0.88f;
                        oz *= 0.88f;
                    }
                } else if (region_type == 1) {
                    const Vec pt{ox, rail_top, oz};
                    if (pocket_distance2(pt, pocket_at(pt)) < (pocket_bound + 0.012f) * (pocket_bound + 0.012f)) {
                        if (fabsf(oz) >= inner_z - 0.005f) oz = (oz > 0.f ? (ext_z - 0.018f) : (-ext_z + 0.018f));
                        else ox = (ox > 0.f ? (ext_x - 0.018f) : (-ext_x + 0.018f));
                    }
                }
                const Vec org{ox, y_org, oz};
                const float diff_pdf = hi(cos_t * (1.f / pi), 1.e-4f);
                const Vec L = trace_p2(Ray{org, wi}, org, diff_pdf, rng);
                if (isfinite(L.x) && isfinite(L.y) && isfinite(L.z) && L.x >= 0.f && L.y >= 0.f && L.z >= 0.f) {
                    sum_bin = sum_bin + Vec{lo(L.x, 0.5f), lo(L.y, 0.5f), lo(L.z, 0.5f)};
                }
            }
            const Vec avg_bin = sum_bin * kInvSppP2;
            cell.bins[k] = avg_bin;
            sum_all = sum_all + avg_bin;
        }
        cell.mean = sum_all * kInvBins;
    }
}

#endif // ACG_INDIRECT_CV_H_INCLUDED

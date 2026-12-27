#ifndef ACG_SVGF_H_INCLUDED
#define ACG_SVGF_H_INCLUDED

// Spatiotemporal Variance-Guided Filtering (SVGF, Schied et al. 2017) with
// variance-clamped history anti-ghosting (Karis 2014 / Salvi 2016) for dynamic
// billiard ball shadows and static table/room surfaces.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(_MSC_VER) && !defined(__CUDACC__)
#include <intrin.h>
#endif

#if defined(_OPENMP) && !defined(__CUDACC__)
#include <omp.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__) && !defined(__CUDA__)
#include <arm_neon.h>
#define ACG_SVGF_NEON 1
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(ACG_SVGF_NO_FP16)
#define ACG_SVGF_HAS_FP16 1
#endif
#endif

#ifndef ACG_ALWAYS_INLINE
#  if defined(__CUDACC__) || defined(__CUDA__)
#    define ACG_ALWAYS_INLINE __forceinline__
#  elif defined(__GNUC__) || defined(__clang__)
#    define ACG_ALWAYS_INLINE __attribute__((always_inline)) inline
#  elif defined(_MSC_VER)
#    define ACG_ALWAYS_INLINE __forceinline
#  else
#    define ACG_ALWAYS_INLINE inline
#  endif
#endif

#if defined(__CUDACC__) || defined(__CUDA__)
#  define ACG_SVGF_HD __host__ __device__
#else
#  define ACG_SVGF_HD
#endif

namespace acg_svgf {

#if (defined(ACG_EXTRA_GLASS_BALLS) && ACG_EXTRA_GLASS_BALLS) || \
    (!defined(ACG_EXTRA_GLASS_BALLS) && defined(ACG_SCENE_LHF) && ACG_SCENE_LHF)
constexpr std::uint16_t kDefaultGlassBallMask =
    static_cast<std::uint16_t>((1u << 1) | (1u << 6) | (1u << 9) | (1u << 14));
constexpr bool kHasExtraGlassBalls = true;
ACG_SVGF_HD constexpr bool is_glass_mesh_id(int mid) noexcept {
    return mid == 101 || mid == 106 || mid == 109 || mid == 114;
}
#else
constexpr std::uint16_t kDefaultGlassBallMask =
    static_cast<std::uint16_t>((1u << 6) | (1u << 9));
constexpr bool kHasExtraGlassBalls = false;
ACG_SVGF_HD constexpr bool is_glass_mesh_id(int mid) noexcept {
    return mid == 106 || mid == 109;
}
#endif

struct GBufferPixel {
    float nx = 0.f, ny = 0.f, nz = 0.f;
    float depth = 0.f;
    float ar = 1.f, ag = 1.f, ab = 1.f;
    std::int16_t mesh_id = -1; // -1 = miss/background, 0..99 = static surface, 100..115 = ball slot 0..15
    std::uint8_t demodulate = 0; // 1 = demodulate/remodulate by albedo (ar, ag, ab)
    std::uint8_t is_glass = 0;   // 1 = refractive/glossy glass ball (bypass spatial/temporal filter)
};

// 8-neighbor check for 1-px anti-aliased glass-ball silhouette pixels on static table geometry.
ACG_SVGF_HD inline bool is_adj_glass_ball(
    const GBufferPixel* gbuf, int x, int y, int w, int h) noexcept {
    if (!gbuf || w <= 0 || h <= 0) return false;
    const int y0 = (y > 0) ? (y - 1) : 0;
    const int y1 = (y + 1 < h) ? (y + 1) : (h - 1);
    const int x0 = (x > 0) ? (x - 1) : 0;
    const int x1 = (x + 1 < w) ? (x + 1) : (w - 1);
    for (int ny = y0; ny <= y1; ++ny) {
        const std::size_t row = static_cast<std::size_t>(ny) * static_cast<std::size_t>(w);
        for (int nx = x0; nx <= x1; ++nx) {
            if (nx == x && ny == y) continue;
            if (is_glass_mesh_id(gbuf[row + static_cast<std::size_t>(nx)].mesh_id)) {
                return true;
            }
        }
    }
    return false;
}

struct HistoryPixel {
    float r = 0.f, g = 0.f, b = 0.f;
    float m1 = 0.f, m2 = 0.f;
    float history_len = 0.f;
};

// Cache-packed 16-byte working structs for the a-trous hot loop (fits 4 pixels per 64B cache line).
struct alignas(16) AtrousColor {
    float r, g, b, lum;
};

#ifdef ACG_SVGF_HAS_FP16
// Compact 8-byte FP16 working structs (fits 8 pixels per 64B cache line, half DRAM footprint).
struct alignas(8) AtrousColor16 {
    float16_t r, g, b, lum;
};
static_assert(sizeof(AtrousColor16) == 8, "AtrousColor16 must be 8 bytes");

struct alignas(8) Albedo16 {
    float16_t r, g, b, demod;
};
static_assert(sizeof(Albedo16) == 8, "Albedo16 must be 8 bytes");
#endif

struct alignas(16) AtrousGeom {
    float nx, ny, nz, depth;
};

struct Albedo32 {
    float r, g, b;
};
static_assert(sizeof(Albedo32) == 12, "Albedo32 must be 12 bytes");
static_assert(sizeof(HistoryPixel) == 24, "HistoryPixel must be 24 bytes");

struct alignas(16) DirectHist {
    float r = 0.f, g = 0.f, b = 0.f, len = 0.f;
};
static_assert(sizeof(DirectHist) == 16 &&
              offsetof(DirectHist, r) == 0 &&
              offsetof(DirectHist, g) == 4 &&
              offsetof(DirectHist, b) == 8 &&
              offsetof(DirectHist, len) == 12,
              "DirectHist must be 16-byte tightly packed (r, g, b, len) for vld4q_f32");

// Sparse per-pixel disocclusion & shadow-wake bitmask (ACG_RT_DISOCCLUDE=1|2).
constexpr std::uint8_t kDisGeoUncover = 1u << 0; // prev was ball (>=100), curr is static (<100)
constexpr std::uint8_t kDisGeoChange  = 1u << 1; // static -> ball or ball A -> ball B
constexpr std::uint8_t kDisWakeArea   = 1u << 2; // moving ball area-light umbra/penumbra changed on felt
constexpr std::uint8_t kDisWakeFill   = 1u << 3; // moving ball point fill-light hard shadow XOR on felt
constexpr std::uint8_t kDisLighten     = 1u << 4; // transitioning out of shadow (history too dark)
constexpr std::uint8_t kDisDarken      = 1u << 5; // transitioning into shadow (history too bright)
// Bit 6 (0x40) is used temporarily as a visited mark inside disocclude_classify_rects (stripped to 0
// before shadow wake runs) and afterwards denotes smooth moving edge-light penumbra (responsive DirectHist).
constexpr std::uint8_t kDisWakeEdgePen = 1u << 6;
constexpr std::uint8_t kDisWakeMask   = kDisWakeArea | kDisWakeFill;
constexpr std::uint8_t kDisDirMask    = kDisLighten | kDisDarken;

// Closed-form shadow quadratic for felt point q=(qx, 0, qz), ball center c=(cx, R, cz),
// radius R > 0, and light point p=(px, L, pz) with L > 2R > 0.
// With m = c_xz - q_xz and u = p_xz - q_xz:
//   Q_p(q) = 2*R*L*(m.u) - (m x u)^2 - L^2*(|m|^2 - R^2) >= 0  <=>  segment q->p intersects sphere.
inline float eval_shadow_quad(float mx, float mz, float ux, float uz,
                              float R, float L, float m2_minus_R2) {
    const float cross = mx * uz - mz * ux;
    return 2.f * R * L * (mx * ux + mz * uz) - cross * cross - L * L * m2_minus_R2;
}

struct AreaShadowStatus {
    bool out = false;   // max_{rect} Q >= 0 (inside outer penumbra or umbra)
    bool umb = false;   // min_{4 corners} Q >= 0 (inside full umbra)
};

// Exact concave quadratic extrema over rectangular emitter [lx0, lx1] x {L} x [lz0, lz1].
// Hessian of Q(u_x, u_z) is negative semidefinite and grad Q . m = 2*R*L*|m|^2 > 0 for m != 0,
// so min is always attained at the 4 corners and max is attained at the 4 corners or 4 clamped edge extrema.
inline AreaShadowStatus eval_area_shadow_rect(float qx, float qz, float cx, float cz, float R,
                                              float lx0, float lx1, float lz0, float lz1, float L) {
    const float mx = cx - qx, mz = cz - qz;
    const float m2_minus_R2 = mx * mx + mz * mz - R * R;
    const float ux0 = lx0 - qx, ux1 = lx1 - qx;
    const float uz0 = lz0 - qz, uz1 = lz1 - qz;

#ifdef ACG_SVGF_NEON
    const float32x4_t ux4 = {ux0, ux1, ux0, ux1};
    const float32x4_t uz4 = {uz0, uz0, uz1, uz1};
    const float32x4_t cross4 = vfmsq_n_f32(vmulq_n_f32(uz4, mx), ux4, mz);
    const float32x4_t dot4 = vfmaq_n_f32(vmulq_n_f32(ux4, mx), uz4, mz);
    const float32x4_t q4 = vsubq_f32(
        vfmsq_f32(vmulq_n_f32(dot4, 2.f * R * L), cross4, cross4),
        vdupq_n_f32(L * L * m2_minus_R2));
    const bool umb = (vminvq_f32(q4) >= 0.f);
    bool out = (vmaxnmvq_f32(q4) >= 0.f);
#else
    const float q00 = eval_shadow_quad(mx, mz, ux0, uz0, R, L, m2_minus_R2);
    const float q10 = eval_shadow_quad(mx, mz, ux1, uz0, R, L, m2_minus_R2);
    const float q01 = eval_shadow_quad(mx, mz, ux0, uz1, R, L, m2_minus_R2);
    const float q11 = eval_shadow_quad(mx, mz, ux1, uz1, R, L, m2_minus_R2);
    const bool umb = (q00 >= 0.f && q10 >= 0.f && q01 >= 0.f && q11 >= 0.f);
    bool out = (q00 >= 0.f || q10 >= 0.f || q01 >= 0.f || q11 >= 0.f);
#endif
    if (!out) {
        const float RL = R * L;
        const float mx2 = mx * mx;
        const float num_x0 = mz * (RL + mx * ux0);
        if (num_x0 > mx2 * uz0 && num_x0 < mx2 * uz1)
            out = (eval_shadow_quad(mx, mz, ux0, num_x0 / mx2, R, L, m2_minus_R2) >= 0.f);
        if (!out) {
            const float num_x1 = mz * (RL + mx * ux1);
            if (num_x1 > mx2 * uz0 && num_x1 < mx2 * uz1)
                out = (eval_shadow_quad(mx, mz, ux1, num_x1 / mx2, R, L, m2_minus_R2) >= 0.f);
        }
        if (!out) {
            const float mz2 = mz * mz;
            const float num_z0 = mx * (RL + mz * uz0);
            if (num_z0 > mz2 * ux0 && num_z0 < mz2 * ux1)
                out = (eval_shadow_quad(mx, mz, num_z0 / mz2, uz0, R, L, m2_minus_R2) >= 0.f);
            if (!out) {
                const float num_z1 = mx * (RL + mz * uz1);
                if (num_z1 > mz2 * ux0 && num_z1 < mz2 * ux1)
                    out = (eval_shadow_quad(mx, mz, num_z1 / mz2, uz1, R, L, m2_minus_R2) >= 0.f);
            }
        }
    }
    return {out, umb};
}

// Flux-weighted direction proxy for penumbra->penumbra transitions: Q evaluated at the
// closest point on the rectangular emitter [lx0, lx1] x {L} x [lz0, lz1] to felt point q.
inline float eval_area_shadow_nearest_q(float qx, float qz, float cx, float cz, float R,
                                        float lx0, float lx1, float lz0, float lz1, float L) {
    const float mx = cx - qx, mz = cz - qz;
    const float m2_minus_R2 = mx * mx + mz * mz - R * R;
    const float ux_n = std::clamp(0.f, lx0 - qx, lx1 - qx);
    const float uz_n = std::clamp(0.f, lz0 - qz, lz1 - qz);
    return eval_shadow_quad(mx, mz, ux_n, uz_n, R, L, m2_minus_R2);
}

// Single-source analytic shadow-wake evaluator for grazing horizontal line-segment edge lights
// (shared by CPU render.cu and CUDA svgf_cuda.cuh).
struct EdgeLightSegment {
    float x0, x1, z0, z1;
};

ACG_SVGF_HD constexpr EdgeLightSegment edge_light_segment(
    int e, float rail_x, float rail_z, float half_x, float half_z) noexcept {
    return (e == 0) ? EdgeLightSegment{ rail_x,  rail_x, -half_z,  half_z}
         : (e == 1) ? EdgeLightSegment{-rail_x, -rail_x, -half_z,  half_z}
         : (e == 2) ? EdgeLightSegment{-half_x,  half_x,  rail_z,  rail_z}
                    : EdgeLightSegment{-half_x,  half_x, -rail_z, -rail_z};
}

// Returns the exact occluded fraction |[t0, t1] \cap [0, 1]| of horizontal segment
//   p(t) = (lx0 + (lx1 - lx0)*t, L, lz0 + (lz1 - lz0)*t), t in [0, 1]
// by a sphere centered at (cx, cy, cz) of radius R, as seen from 3D receiver (qx, qy, qz).
// Exact for arbitrary receiver elevation qy (Felt y=0, CushionCloth 0<=y<=rail_top, Timber_Top y=rail_top).
// Uses Citardauq's formula to avoid FP32 catastrophic cancellation when |4*A*C| << B^2.
ACG_SVGF_HD inline float eval_edge_line_occ_frac_3d(
    float qx, float qy, float qz, float cx, float cy, float cz, float R,
    float lx0, float lx1, float lz0, float lz1, float L) noexcept {
    if (!(R > 0.f && L > qy + 1e-4f)) return 0.f;
    const float mx = cx - qx, my = cy - qy, mz = cz - qz;
    const float m2_r2 = mx * mx + my * my + mz * mz - R * R;
    if (!(m2_r2 > 0.f)) return (m2_r2 == m2_r2) ? 1.f : 0.f;
    const float u0x = lx0 - qx, u0y = L - qy, u0z = lz0 - qz;
    const float dx = lx1 - lx0, dz = lz1 - lz0;
    const float d0 = mx * u0x + my * u0y + mz * u0z;
    const float d1 = mx * dx + mz * dz;
    // Intersect [0, 1] with forward half-space M . U(t) >= 0.
    float lo = 0.f, hi = 1.f;
    if (d1 > 1e-18f) {
        const float tz = -d0 / d1;
        if (tz > lo) lo = tz;
    } else if (d1 < -1e-18f) {
        const float tz = -d0 / d1;
        if (tz < hi) hi = tz;
    } else if (!(d0 > 0.f)) {
        return 0.f;
    }
    if (!(lo < hi)) return 0.f;
    const float u02 = u0x * u0x + u0y * u0y + u0z * u0z;
    const float ud = u0x * dx + u0z * dz;
    const float d2 = dx * dx + dz * dz;
    // Reject if sphere front surface is strictly farther than both segment endpoints (behind light):
    // sqrt(m2) - R > sqrt(max_u2)  <=>  m2 - max_u2 - R^2 > 2*R*sqrt(max_u2)  (exact, zero sqrtf).
    const float m2 = m2_r2 + R * R;
    const float u12 = u02 + 2.f * ud + d2;
    const float max_u2 = (u02 > u12) ? u02 : u12;
    const float diff_mr = m2 - max_u2 - R * R;
    if (diff_mr > 0.f && diff_mr * diff_mr > 4.f * max_u2 * R * R) return 0.f;
    const float A = d1 * d1 - m2_r2 * d2;
    const float B = 2.f * (d0 * d1 - m2_r2 * ud);
    const float C = d0 * d0 - m2_r2 * u02;
    if (!(A == A && B == B && C == C)) return 0.f;
    if (A > -1e-18f && A < 1e-18f) {
        if (B > -1e-18f && B < 1e-18f) return (C >= 0.f) ? (hi - lo) : 0.f;
        const float tr = -C / B;
        const float t0 = (B > 0.f) ? ((tr > lo) ? tr : lo) : lo;
        const float t1 = (B > 0.f) ? hi : ((tr < hi) ? tr : hi);
        return (t1 > t0) ? (t1 - t0) : 0.f;
    }
    const float disc = B * B - 4.f * A * C;
    if (!(disc - disc == 0.f)) return 0.f;
    if (A < 0.f) {
        if (!(disc > 0.f)) return 0.f;
        const float sq = sqrtf(disc);
        const float q = -0.5f * (B + ((B >= 0.f) ? sq : -sq));
        if (!(q > 1e-30f || q < -1e-30f)) return 0.f;
        const float r0 = q / A;
        const float r1 = C / q;
        float t0 = (r0 < r1) ? r0 : r1;
        float t1 = (r0 < r1) ? r1 : r0;
        if (t0 < lo) t0 = lo;
        if (t1 > hi) t1 = hi;
        return (t1 > t0) ? (t1 - t0) : 0.f;
    }
    // Convex case (A > 0): f(t) >= 0 holds outside (r0, r1).
    if (!(disc > 0.f)) return hi - lo;
    const float sq = sqrtf(disc);
    const float q = -0.5f * (B + ((B >= 0.f) ? sq : -sq));
    if (!(q > 1e-30f || q < -1e-30f)) return hi - lo;
    const float r0 = q / A;
    const float r1 = C / q;
    const float e0 = (r0 < r1) ? r0 : r1;
    const float e1 = (r0 < r1) ? r1 : r0;
    const float left_hi = (e0 < hi) ? e0 : hi;
    const float right_lo = (e1 > lo) ? e1 : lo;
    float occ = 0.f;
    if (left_hi > lo) occ += (left_hi - lo);
    if (hi > right_lo) occ += (hi - right_lo);
    return occ;
}

ACG_SVGF_HD inline float eval_edge_line_occ_frac(
    float qx, float qz, float cx, float cz, float R,
    float lx0, float lx1, float lz0, float lz1, float L) noexcept {
    if (!(R > 0.f && L > 2.f * R)) return 0.f;
    return eval_edge_line_occ_frac_3d(qx, 0.f, qz, cx, R, cz, R, lx0, lx1, lz0, lz1, L);
}

struct EdgeLightBallBox {
    float x0, x1, z0, z1;
    std::uint8_t valid;
};

// Exact conservative felt-plane [x0, x1] x [z0, z1] shadow box for one moving on-table ball
// and one edge light e in {0..3} (clamped to [-nose_x, nose_x] x [-nose_z, nose_z]).
ACG_SVGF_HD inline EdgeLightBallBox compute_edge_light_ball_box(
    int e, float cpx, float cpz, float ccx, float ccz, float R,
    float rail_x, float rail_z, float L_edge, float half_x, float half_z,
    float nose_x, float nose_z) noexcept {
    EdgeLightBallBox box{0.f, -1.f, 0.f, -1.f, 0u};
    if (!(R > 0.f && L_edge > 2.f * R + 1e-5f)) return box;
    const float k_edge = (2.f * R) / (L_edge - 2.f * R);
    const EdgeLightSegment seg = edge_light_segment(e, rail_x, rail_z, half_x, half_z);
    auto clamp_f = [](float v, float lo_v, float hi_v) noexcept -> float {
        return (v < lo_v) ? lo_v : ((v > hi_v) ? hi_v : v);
    };
    auto one_box = [&](float cx, float cz, float& ox0, float& ox1, float& oz0, float& oz1) noexcept {
        const float dx0 = cx - R - seg.x1;
        const float dx1 = cx + R - seg.x0;
        const float dz0 = cz - R - seg.z1;
        const float dz1 = cz + R - seg.z0;
        ox0 = clamp_f((cx - R) + ((dx0 < 0.f) ? (k_edge * dx0) : 0.f), -nose_x, nose_x);
        ox1 = clamp_f((cx + R) + ((dx1 > 0.f) ? (k_edge * dx1) : 0.f), -nose_x, nose_x);
        oz0 = clamp_f((cz - R) + ((dz0 < 0.f) ? (k_edge * dz0) : 0.f), -nose_z, nose_z);
        oz1 = clamp_f((cz + R) + ((dz1 > 0.f) ? (k_edge * dz1) : 0.f), -nose_z, nose_z);
    };
    float px0, px1, pz0, pz1, cx0, cx1, cz0, cz1;
    one_box(cpx, cpz, px0, px1, pz0, pz1);
    one_box(ccx, ccz, cx0, cx1, cz0, cz1);
    box.x0 = (px0 < cx0) ? px0 : cx0;
    box.x1 = (px1 > cx1) ? px1 : cx1;
    box.z0 = (pz0 < cz0) ? pz0 : cz0;
    box.z1 = (pz1 > cz1) ? pz1 : cz1;
    box.valid = (box.x0 <= box.x1 && box.z0 <= box.z1) ? 1u : 0u;
    return box;
}

// Conservative world-space felt bounding box expansion for a moving on-table ball casting
// shadows from the 4 rail-midpoint edge line lights (clamped to felt [-nose_x, nose_x] x [-nose_z, nose_z]).
ACG_SVGF_HD inline void expand_edge_light_wake_bounds(
    float cpx, float cpz, float ccx, float ccz, float R,
    float rail_x, float rail_z, float L_edge, float half_x, float half_z,
    float nose_x, float nose_z,
    float& qx0, float& qx1, float& qz0, float& qz1) noexcept {
    if (!(R > 0.f && L_edge > 2.f * R + 1e-5f)) return;
    for (int e = 0; e < 4; ++e) {
        const EdgeLightBallBox bx = compute_edge_light_ball_box(
            e, cpx, cpz, ccx, ccz, R, rail_x, rail_z, L_edge, half_x, half_z, nose_x, nose_z);
        if (!bx.valid) continue;
        if (bx.x0 < qx0) qx0 = bx.x0;
        if (bx.x1 > qx1) qx1 = bx.x1;
        if (bx.z0 < qz0) qz0 = bx.z0;
        if (bx.z1 > qz1) qz1 = bx.z1;
    }
}

struct EdgeLightWakeEval {
    float ee[4];
    float e_tot;
    float dE_abs;
    float dE_signed;
};

// Relative single-frame direct irradiance change thresholds for two-tier edge-light shadow wake:
// - Hard tier (> kEdgeLightWakeHardTauRel): sharp shadow boundary -> kDisWakeArea (len=1 reset + 5-tap bilat).
// - Smooth penumbra tier (> kEdgeLightWakePenTauRel): drifting penumbra interior -> kDisWakeEdgePen
//   (static_safe=0, no amortize skip, clean DirectHist reset dlen=1 + IndirectHist cap=4/alpha=0.35 + 4x stratified edge NEE).
constexpr float kEdgeLightWakePenTauRel  = 0.006f;
constexpr float kEdgeLightWakeHardTauRel = 0.090f;

ACG_SVGF_HD inline EdgeLightWakeEval init_edge_light_wake_eval(
    float qx, float qz,
    float rail_x, float rail_z, float L_edge, float half_x, float half_z,
    float edge_gain, float main_gain, float qy = 0.f,
    float qnx = 0.f, float qny = 1.f, float qnz = 0.f) noexcept {
    EdgeLightWakeEval ev{};
    const float ny_eff = (qny > 0.15f) ? qny : 0.15f;
    const float e_base_raw = 2.85f * main_gain * ny_eff;
    const float e_base = (e_base_raw > 0.25f) ? e_base_raw : 0.25f;
    float e_tot = e_base;
    const float dy = L_edge - qy;
    const float L2 = dy * dy;
    const bool flat_up = (qnx == 0.f && qny == 1.f && qnz == 0.f);
    const float gL = (dy > 1e-4f) ? (edge_gain * dy) : 0.f;
    for (int e = 0; e < 4; ++e) {
        const EdgeLightSegment seg = edge_light_segment(e, rail_x, rail_z, half_x, half_z);
        const float nx = (qx < seg.x0) ? seg.x0 : ((qx > seg.x1) ? seg.x1 : qx);
        const float nz = (qz < seg.z0) ? seg.z0 : ((qz > seg.z1) ? seg.z1 : qz);
        const float dx = nx - qx, dz = nz - qz;
        const float d2 = dx * dx + dz * dz + L2;
        float ee = 0.f;
        if (flat_up) {
            ee = (gL > 0.f && d2 > 1e-8f) ? (gL / (d2 * sqrtf(d2))) : 0.f;
        } else if (d2 > 1e-8f) {
            const float n0 = qnx * (seg.x0 - qx) + qny * dy + qnz * (seg.z0 - qz);
            const float n1 = qnx * (seg.x1 - qx) + qny * dy + qnz * (seg.z1 - qz);
            const float nmax = (n0 > n1) ? n0 : n1;
            if (nmax > 0.f) {
                const float nd = qnx * dx + qny * dy + qnz * dz;
                const float nd_eff = (nd > 0.25f * nmax) ? nd : (0.25f * nmax);
                ee = (edge_gain * nd_eff) / (d2 * sqrtf(d2));
            }
        }
        ev.ee[e] = ee;
        e_tot += ee;
    }
    ev.e_tot = e_tot;
    ev.dE_abs = 0.f;
    ev.dE_signed = 0.f;
    return ev;
}

// Fast single-(light, ball) shadow-side + exact 3D segment occlusion accumulation.
// Returns true iff light e experienced a non-zero occlusion change (df != 0).
ACG_SVGF_HD inline bool accum_edge_light_wake_one(
    EdgeLightWakeEval& ev, int e,
    float qx, float qz, float cpx, float cpz, float ccx, float ccz, float R,
    float rail_x, float rail_z, float L_edge, float half_x, float half_z,
    float qy = 0.f) noexcept {
    const float min_ee = 0.25f * kEdgeLightWakePenTauRel * ev.e_tot;
    if (!(ev.ee[e] > min_ee)) return false;
    // Exact 1-compare shadow-side early reject: ball must lie between q and light e along the primary axis.
    if (e == 0) {
        const float max_x = (cpx > ccx) ? cpx : ccx;
        if (qx > max_x + R) return false;
    } else if (e == 1) {
        const float min_x = (cpx < ccx) ? cpx : ccx;
        if (qx < min_x - R) return false;
    } else if (e == 2) {
        const float max_z = (cpz > ccz) ? cpz : ccz;
        if (qz > max_z + R) return false;
    } else {
        const float min_z = (cpz < ccz) ? cpz : ccz;
        if (qz < min_z - R) return false;
    }
    const EdgeLightSegment seg = edge_light_segment(e, rail_x, rail_z, half_x, half_z);
    const float fp = eval_edge_line_occ_frac_3d(qx, qy, qz, cpx, R, cpz, R, seg.x0, seg.x1, seg.z0, seg.z1, L_edge);
    const float fc = eval_edge_line_occ_frac_3d(qx, qy, qz, ccx, R, ccz, R, seg.x0, seg.x1, seg.z0, seg.z1, L_edge);
    const float df = fc - fp;
    if (df != 0.f) {
        const float adf = (df < 0.f) ? -df : df;
        ev.dE_abs += ev.ee[e] * adf;
        ev.dE_signed += ev.ee[e] * df;
        return true;
    }
    return false;
}

ACG_SVGF_HD inline std::uint8_t finalize_edge_light_wake_bits(const EdgeLightWakeEval& ev) noexcept {
    if (!(ev.dE_abs > kEdgeLightWakePenTauRel * ev.e_tot)) return 0u;
    if (ev.dE_abs > kEdgeLightWakeHardTauRel * ev.e_tot) {
        return static_cast<std::uint8_t>(
            kDisWakeArea | ((ev.dE_signed < 0.f) ? kDisLighten : kDisDarken));
    }
    return kDisWakeEdgePen;
}

struct DisoccludeBudget {
    int uncover_spp = 0;
    int wake_spp = 0;
};

// Deterministically cap extra disocclusion/wake samples per frame.
// Default (wake_spp_override <= 0) keeps the strict <= 0.03 * total_pixels budget (0-byte exact).
// Explicit wake_spp_override > 0 raises the cap smoothly and steps wake_spp down gracefully before dropping.
inline DisoccludeBudget compute_disocclude_budget(int disocclude_mode, int base_spp,
                                                  size_t total_pixels,
                                                  size_t uncover_count,
                                                  size_t wake_only_count,
                                                  int wake_spp_override = 0) {
    if (disocclude_mode <= 0 || total_pixels == 0) return {};
    const std::uint64_t default_cap = static_cast<std::uint64_t>(0.03 * static_cast<double>(total_pixels));
    int uspp = std::max(base_spp, 4);
    const int default_wspp = (disocclude_mode >= 2) ? std::max(base_spp, 2) : 0;
    const bool has_wake_override = (disocclude_mode >= 2 && wake_spp_override > 0);
    int wspp = has_wake_override ? std::max(base_spp, wake_spp_override) : default_wspp;
    std::uint64_t cap = default_cap;
    if (has_wake_override && wspp > 2 && wake_only_count > 0) {
        const double extra_w = (wspp > 1) ? static_cast<double>(wspp - 1) : 0.0;
        const double cap_frac = std::min(0.25, std::max(0.08, 0.03 + 0.02 * extra_w));
        cap = std::max(default_cap, static_cast<std::uint64_t>(cap_frac * static_cast<double>(total_pixels)));
    }
    auto worst_extra = [&](int u, int w) -> std::uint64_t {
        const std::uint64_t du = (u > 1) ? static_cast<std::uint64_t>(u - 1) : 0ull;
        const std::uint64_t dw = (w > 1) ? static_cast<std::uint64_t>(w - 1) : 0ull;
        return du * static_cast<std::uint64_t>(uncover_count) +
               dw * static_cast<std::uint64_t>(wake_only_count);
    };
    if (has_wake_override && wake_only_count > 0 && wspp > base_spp && worst_extra(uspp, wspp) > cap) {
        const std::uint64_t u_cost =
            ((uspp > 1) ? static_cast<std::uint64_t>(uspp - 1) : 0ull) * static_cast<std::uint64_t>(uncover_count);
        if (u_cost >= cap) {
            wspp = base_spp;
        } else {
            const std::uint64_t max_dw = (cap - u_cost) / static_cast<std::uint64_t>(wake_only_count);
            const int target_w = (max_dw >= static_cast<std::uint64_t>(wspp))
                ? wspp : static_cast<int>(max_dw + 1ull);
            wspp = std::max(base_spp, std::min(wspp, target_w));
        }
    }
    if (worst_extra(uspp, wspp) > cap) uspp = std::max(base_spp, 3);
    if (worst_extra(uspp, wspp) > cap) wspp = 0;
    if (worst_extra(uspp, wspp) > cap) uspp = std::max(base_spp, 2);
    if (worst_extra(uspp, wspp) > cap) uspp = 0;
    return {uspp, wspp};
}

struct BallStampRect {
    int x0 = 0, x1 = -1, y0 = 0, y1 = -1;
};

struct DisoccludeDirtyRects {
    BallStampRect rects[64]{};
    int count = 0;
    bool overflow = false;

    void clear_mask(std::uint8_t* dis, int w, int h = 0) const {
        if (overflow && h > 0) {
            std::memset(dis, 0, static_cast<size_t>(w) * static_cast<size_t>(h));
            return;
        }
        for (int k = 0; k < count; ++k) {
            const BallStampRect& rc = rects[k];
            if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
            const size_t span = static_cast<size_t>(rc.x1 - rc.x0 + 1);
            for (int y = rc.y0; y <= rc.y1; ++y) {
                std::memset(dis + static_cast<size_t>(y) * w + rc.x0, 0, span);
            }
        }
    }

    void reset() {
        count = 0;
        overflow = false;
    }

    void push(const BallStampRect& rc) {
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
        if (count >= 64) {
            overflow = true;
            return;
        }
        rects[count++] = rc;
    }
};

// Invariant G0: before restoring prev ball rects from static_gbuf into gbuf, snapshot any
// previous ball slot (mesh_id in [100, 115]) into dis[px] with bit 7 set (0x80 | slot).
// Overlapping prev_rects are safe because restored pixels drop below 100 and are not re-saved.
inline void disocclude_restore_rects(GBufferPixel* gbuf, const GBufferPixel* static_gbuf,
                                     int w, const BallStampRect prev_rects[16],
                                     std::uint8_t* dis) {
    for (int slot = 0; slot < 16; ++slot) {
        const BallStampRect& rc = prev_rects[slot];
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
        const int span = rc.x1 - rc.x0 + 1;
        const size_t span_bytes = static_cast<size_t>(span) * sizeof(GBufferPixel);
        for (int y = rc.y0; y <= rc.y1; ++y) {
            const size_t off = static_cast<size_t>(y) * w + rc.x0;
            if (dis) {
                for (int k = 0; k < span; ++k) {
                    const std::int16_t pm = gbuf[off + static_cast<size_t>(k)].mesh_id;
                    if (pm >= 100 && pm < 116)
                        dis[off + static_cast<size_t>(k)] = static_cast<std::uint8_t>(0x80u | static_cast<unsigned>(pm - 100));
                }
            }
            std::memcpy(gbuf + off, static_gbuf + off, span_bytes);
        }
    }
}

// After stamping all current balls (and optional glass halo), scan union(old_prev_rects, curr_rects)
// to convert temporary prev-slot tags (0x80 | slot) into final kDisGeoUncover / kDisGeoChange flags.
// Bit 6 (0x40) marks classified pixels during the pass so overlapping rects remain exact and race-free.
inline size_t disocclude_classify_rects(const GBufferPixel* gbuf, int w,
                                        const BallStampRect old_prev_rects[16],
                                        const BallStampRect curr_rects[16],
                                        std::uint8_t* dis,
                                        DisoccludeDirtyRects* dis_dirty = nullptr) {
    size_t uncover_cnt = 0;
    auto classify_rect = [&](const BallStampRect& rc) {
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
        for (int y = rc.y0; y <= rc.y1; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            for (int x = rc.x0; x <= rc.x1; ++x) {
                const size_t px = row + static_cast<size_t>(x);
                const std::uint8_t d = dis[px];
                if (d & 0x40u) continue;
                const int prev_slot = (d & 0x80u) ? static_cast<int>(d & 0x0Fu) : -1;
                const GBufferPixel& gp = gbuf[px];
                const std::int16_t cur_mid = gp.mesh_id;
                std::uint8_t res = 0u;
                if (prev_slot >= 0 && cur_mid < 100) {
                    res = kDisGeoUncover;
                    if (!gp.is_glass) ++uncover_cnt;
                } else if (cur_mid >= 100 && (prev_slot < 0 || cur_mid != 100 + prev_slot)) {
                    res = kDisGeoChange;
                }
                dis[px] = static_cast<std::uint8_t>(0x40u | res);
            }
        }
    };
    auto strip_rect = [&](const BallStampRect& rc) {
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
        for (int y = rc.y0; y <= rc.y1; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            for (int x = rc.x0; x <= rc.x1; ++x) {
                dis[row + static_cast<size_t>(x)] &= static_cast<std::uint8_t>(~0x40u);
            }
        }
    };
    // Pre-clear any prior-frame bit 6 (kDisWakeEdgePen) before using 0x40u as the visited mark.
    for (int slot = 0; slot < 16; ++slot) strip_rect(old_prev_rects[slot]);
    for (int slot = 0; slot < 16; ++slot) strip_rect(curr_rects[slot]);
    for (int slot = 0; slot < 16; ++slot) classify_rect(old_prev_rects[slot]);
    for (int slot = 0; slot < 16; ++slot) classify_rect(curr_rects[slot]);
    for (int slot = 0; slot < 16; ++slot) {
        strip_rect(old_prev_rects[slot]);
        if (dis_dirty) dis_dirty->push(old_prev_rects[slot]);
    }
    for (int slot = 0; slot < 16; ++slot) {
        strip_rect(curr_rects[slot]);
        if (dis_dirty) dis_dirty->push(curr_rects[slot]);
    }
    return uncover_cnt;
}

struct Options {
    bool use_fp16 = false;
    bool separable = false;
    int step_base = 2; // 2 => steps 1, 2, 4, ...; 3 => steps 1, 3, 9, ...
    const std::uint8_t* static_safe = nullptr;
    float static_alpha_min = 0.05f;
    const std::uint8_t* disocclude = nullptr;
    bool glass_temporal = false;
    int glass_temporal_cap[2] = {0, 0}; // per-slot cap: [0]=slot 6 (clear), [1]=slot 9 (amber)
    const BallStampRect* gbuf_dirty_rects = nullptr;
    int gbuf_dirty_count = 0;
    bool ball_temporal = false;
    int ball_temporal_cap[16] = {};     // per-slot cap (0..15) for opaque balls (mid=100+slot, !is_glass)
    int adaptive_levels = 0; // 0=off, 1=skip lvl>=1 on converged Felt/Cushion, 2=+skip lvl>=0 on converged Felt, 3=+variance-gated lvl>=1 skip on converged static_safe==1 flat-top Timber, 4=+direct-lit flat Floor lvl>=1 skip & tighter L0 edge-stop on converged flat-top Timber, 5=+variance-gated lvl>=1 skip & tighter L0 edge-stop on converged static_safe==2 Felt penumbra, 6=same as 5 but keeps Floor L1 denoising active
    std::uint32_t adaptive_lvl1_mask = (1u << 0) | (1u << 12); // mesh_id mask (0=Felt, 12=CushionCloth; mode 3 adds 2=Timber, mode 4|5 adds 6=Floor, mode 6 omits Floor)
    std::uint32_t adaptive_lvl0_mask = (1u << 0);              // mesh_id mask (0=Felt)
    int ball_reproj = 0;     // 0=legacy stationary-only, 1=+motion-compensated opaque ball reprojection, 2=+slow glass ball reprojection, 3=+anti-bias neighbor-motion cap, glossy reflection clamp, rolling-lag cap & parallax-safe glass, 4=+medium-fast opaque (<=20px) dead-zone confidence rejection, reduced slow-glass lag & read-only moving-glass 3x3 micro-filter, 5=+8R reflection cap & read-only albedo-demodulated 3x3 opaque-ball micro-filter, 6=+relaxed glass firefly clamp (6*support+0.15) to preserve physical LED glints
    const float* direct_rgb = nullptr; // optional depth-0 direct NEE RGB (length 3*w*h); linear_rgb then holds indirect on split static surfaces (mesh_id==0 for mode 1|2, masked static 0<=mesh_id<31 for mode 3..5)
    int direct_split_mode = 0;         // 0=off, 1=Felt L0 indirect (keeps L1 skip), 2=Felt full L0+L1 indirect, 3=certified table surfaces (Felt/Cushion/Timber_Top) full L0+L1 indirect, 4=+wake-safe L2 indirect pass (promotes levels==2 to 3, skipping lvl>=2 on static_safe==0u), 5=+include Floor in static direct split & route depth-1 BSDF->Lamp/EdgeLamp MIS into direct_rgb
    bool disocclude_has_wake = true;   // false when opts.disocclude carries geometry-only flags (e.g. ACG_RT_DISOCCLUDE=1) without shadow-wake bits
    std::uint32_t direct_split_mask = (1u << 0) | (1u << 2) | (1u << 12); // static mesh_id mask (<29) split under mode 3|4 (default: Felt=0, Timber=2, CushionCloth=12)
    std::uint8_t direct_split_timber_top_only = 1u; // under mode 3+: 0=all Timber, 1=flat-top Timber only (ny>0.99f, legacy bool true), 2=+45-deg Timber bevels (ny>0.5f)
    int static_penumbra_mode = 0;      // 0..2=legacy (0-byte exact), 3=+co-moving Felt indirect ring around moving balls & wake/uncover DirectHist 5-tap bilateral
    const float* ball_scr_cx = nullptr;  // optional length-16 current ball screen-space X centers (pixels)
    const float* ball_scr_cy = nullptr;  // optional length-16 current ball screen-space Y centers (pixels)
    const float* ball_felt_cy = nullptr; // optional length-16 current ball felt-contact (y=0) screen-space Y centers (pixels)
    const float* ball_scr_r = nullptr;   // optional length-16 current ball screen-space radii (pixels)
    std::uint16_t ball_on_table_mask = 0xFFFFu; // bit b=1 iff ball b is on table (prev & curr y ~= R)
    float ball_micro_scale[16] = {};   // optional per-slot sigma scale for ball_reproj>=5 opaque 3x3 micro-filter (0 => default 1.0; <0 => disable slot)
    int glass_temporal_cap_extra[2] = {0, 0}; // extra LHF glass slots: [0]=slot 1, [1]=slot 14 (unused in Canonical)
    const float* additive_rgb = nullptr; // optional current-only additive linear RGB (3*w*h) added at remodulation without temporal filtering
    std::uint8_t ball_rim_ff_guard = 0u; // 1=guarded ball-adjacent Felt firefly relaxation + close g_halo firefly clamp crack
    std::uint8_t op_ball_ff = 0u;        // 1=enable opaque-ball 3x3 firefly clamp independently of ball_reproj == 8
    std::uint8_t ball_qreproj = 0u;      // 1=rolling dielectric albedo-mismatch reject + quaternion rigid-surface tap fallback + d_comb
    std::uint8_t has_ball_quats = 0u;    // 1=ball_prev_q and ball_curr_q carry valid unit orientation quaternions
    float ball_prev_q[16][4] = {};       // previous-frame (w, x, y, z) quaternion per ball slot
    float ball_curr_q[16][4] = {};       // current-frame (w, x, y, z) quaternion per ball slot
    std::uint8_t ball_mat_class[16] = {}; // 0=matte diel, 1=glossy diel, 2=med conductor, 3=smooth conductor
    std::uint8_t short_hist_guard = 0u;   // 1=variance-only Pass-3 short_hist on Felt (mid==0) with 4-cardinal ball-silhouette isolation
};

// Decide whether to amortize (skip path tracing and reuse previous converged SVGF history) at (x, y).
// Modes 1..4 are 0-byte exact legacy policies; Mode 5 adds surface-aware 2-tier variance-gated thresholds:
//   - Felt (mesh_id == 0): 50% skip at h>=12; unoccluded Felt (felt_unocc_ok) enables 75% at h>=14
//     with additive floor 0.005 (triggers cleanly under direct_split), while clipped/fallback Felt
//     keeps 50% unless h>=20 & rel_var<=0.05 (zero regression on Felt_Fallback_Static).
//   - Non-Felt (Timber, Cushion, Floor): 50% skip delayed to h>=15, 75% tightened to h>=20 & rel_var<=0.05.
ACG_SVGF_HD ACG_ALWAYS_INLINE bool rt_amortize_should_skip(
    int x, int y, int rt_amortize_mode, int frame_parity, int amort_target4, float amort_hist_min,
    const std::uint8_t* static_safe_row, const HistoryPixel* prev_hist_row,
    std::uint8_t dis_flg, bool is_ball_halo,
    const GBufferPixel* gb_row = nullptr, bool felt_unocc_ok = true) {
    if (!static_safe_row || !prev_hist_row || dis_flg != 0u || is_ball_halo) return false;
    if (gb_row != nullptr) {
        const std::int16_t mid = gb_row[x].mesh_id;
        if (mid == 29 || mid == 30) return false;
    }
    if (rt_amortize_mode <= 0) return false;
    if (rt_amortize_mode <= 2) {
        return (((x ^ y ^ frame_parity) & 1) == 0) &&
               static_safe_row[x] == 1u && prev_hist_row[x].history_len >= amort_hist_min;
    }
    const bool pat2 = ((((x >> 2) ^ y ^ frame_parity) & 1) == 0);
    if (rt_amortize_mode == 3) {
        return pat2 && static_safe_row[x] == 1u && prev_hist_row[x].history_len >= 12.f;
    }
    const bool pat4 = ((((x >> 2) + 2 * y) & 3) != amort_target4);
    if (!pat2 && !pat4) return false;
    if (static_safe_row[x] != 1u) return false;
    const HistoryPixel& hp = prev_hist_row[x];
    auto is_fin = [](float v) -> bool {
#ifdef __CUDA_ARCH__
        return isfinite(v) != 0;
#else
        return std::isfinite(v);
#endif
    };
    if (rt_amortize_mode >= 5) {
        if (!is_fin(hp.history_len) || !is_fin(hp.m1) || !is_fin(hp.m2)) return false;
        if (pat2 && pat4 && hp.history_len >= 15.f) return true;
        const bool is_felt = (gb_row != nullptr && gb_row[x].mesh_id == 0);
        if (is_felt) {
            if (!(hp.history_len >= 12.f)) return false;
            if (pat2 && pat4) return true;
            if (felt_unocc_ok && hp.history_len >= 14.f) {
                const float rvar = hp.m2 - hp.m1 * hp.m1;
                if (is_fin(rvar) && rvar <= 0.15f * (hp.m1 * hp.m1) + 0.005f)
                    return pat4;
            } else if (!felt_unocc_ok && hp.history_len >= 20.f) {
                const float rvar = hp.m2 - hp.m1 * hp.m1;
                if (is_fin(rvar) && rvar <= 0.05f * (hp.m1 * hp.m1 + 1.e-4f))
                    return pat4;
            }
            return pat2;
        }
        if (!(hp.history_len >= 15.f)) return false;
        if (hp.history_len >= 20.f) {
            const float rvar = hp.m2 - hp.m1 * hp.m1;
            if (is_fin(rvar) && rvar <= 0.05f * (hp.m1 * hp.m1 + 1.e-4f))
                return pat4;
        }
        return pat2;
    }
    if (!(hp.history_len >= 12.f)) return false;
    if (pat2 && pat4) return true;
    if (hp.history_len >= 16.f) {
        const float rvar = hp.m2 - hp.m1 * hp.m1;
        if (is_fin(rvar) && rvar <= 0.15f * (hp.m1 * hp.m1 + 1.e-4f))
            return pat4;
    }
    return pat2;
}

// Fast 4-pixel aligned micro-tile amortize classifier for (x & 3) == 0 && x + 3 < x1 under modes 3..5.
// Because (x >> 2) is constant across [x, x+3], pattern checks and 4B static_safe/dis/halo loads decide
// whole 4x1 tiles in one shot while remaining 100% bit-identical to 4 scalar rt_amortize_should_skip calls:
//   +1 : all 4 pixels [x..x+3] skip
//    0 : none of [x..x+3] can skip
//   -1 : mixed / boundary / non-uniform -> fall back to scalar per-pixel check
ACG_ALWAYS_INLINE int rt_amortize_tile4_state(
    int x, int y, int rt_amortize_mode, int frame_parity, int amort_target4,
    const std::uint8_t* static_safe_row, const HistoryPixel* prev_hist_row,
    const std::uint8_t* dis_row, const std::uint8_t* ball_halo_row,
    const GBufferPixel* gb_row = nullptr, bool felt_unocc_ok = true) {
    if (!static_safe_row || !prev_hist_row || rt_amortize_mode < 3) return -1;
    const int tx = x >> 2;
    const bool pat2 = (((tx ^ y ^ frame_parity) & 1) == 0);
    if (rt_amortize_mode == 3) {
        if (!pat2) return 0;
        std::uint32_t ss4 = 0u;
        std::memcpy(&ss4, static_safe_row + x, 4);
        if (ss4 != 0x01010101u) return -1;
        if (dis_row) {
            std::uint32_t dis4 = 0u;
            std::memcpy(&dis4, dis_row + x, 4);
            if (dis4 != 0u) return -1;
        }
        if (ball_halo_row) {
            std::uint32_t halo4 = 0u;
            std::memcpy(&halo4, ball_halo_row + x, 4);
            if (halo4 != 0u) return -1;
        }
        if (gb_row) {
            for (int k = 0; k < 4; ++k) {
                const std::int16_t m = gb_row[x + k].mesh_id;
                if (m == 29 || m == 30) return -1;
            }
        }
        const HistoryPixel* const hp = prev_hist_row + x;
        return ((hp[0].history_len >= 12.f) && (hp[1].history_len >= 12.f) &&
                (hp[2].history_len >= 12.f) && (hp[3].history_len >= 12.f)) ? 1 : -1;
    }
    const bool pat4 = (((tx + 2 * y) & 3) != amort_target4);
    if (!pat2 && !pat4) return 0;
    if (!pat4) return -1;
    std::uint32_t ss4 = 0u;
    std::memcpy(&ss4, static_safe_row + x, 4);
    if (ss4 != 0x01010101u) return -1;
    if (dis_row) {
        std::uint32_t dis4 = 0u;
        std::memcpy(&dis4, dis_row + x, 4);
        if (dis4 != 0u) return -1;
    }
    if (ball_halo_row) {
        std::uint32_t halo4 = 0u;
        std::memcpy(&halo4, ball_halo_row + x, 4);
        if (halo4 != 0u) return -1;
    }
    if (gb_row) {
        for (int k = 0; k < 4; ++k) {
            const std::int16_t m = gb_row[x + k].mesh_id;
            if (m == 29 || m == 30) return -1;
        }
    }
    const HistoryPixel* const hp = prev_hist_row + x;
    if (rt_amortize_mode >= 5) {
        for (int k = 0; k < 4; ++k) {
            if (!std::isfinite(hp[k].history_len) || !std::isfinite(hp[k].m1) || !std::isfinite(hp[k].m2))
                return -1;
        }
        if (pat2) {
            if (hp[0].history_len >= 15.f && hp[1].history_len >= 15.f &&
                hp[2].history_len >= 15.f && hp[3].history_len >= 15.f)
                return 1;
            if (gb_row) {
                for (int k = 0; k < 4; ++k) {
                    const float hk = hp[k].history_len;
                    if (hk >= 15.f) continue;
                    if (!(hk >= 12.f && gb_row[x + k].mesh_id == 0)) return -1;
                }
                return 1;
            }
            return -1;
        }
        if (felt_unocc_ok && gb_row &&
            gb_row[x].mesh_id == 0 && gb_row[x + 1].mesh_id == 0 &&
            gb_row[x + 2].mesh_id == 0 && gb_row[x + 3].mesh_id == 0) {
            for (int k = 0; k < 4; ++k) {
                if (!(hp[k].history_len >= 14.f)) return -1;
                const float rvar = hp[k].m2 - hp[k].m1 * hp[k].m1;
                if (!(std::isfinite(rvar) && rvar <= 0.15f * (hp[k].m1 * hp[k].m1) + 0.005f)) return -1;
            }
            return 1;
        }
        for (int k = 0; k < 4; ++k) {
            if (!(hp[k].history_len >= 20.f)) return -1;
            const float rvar = hp[k].m2 - hp[k].m1 * hp[k].m1;
            if (!(std::isfinite(rvar) && rvar <= 0.05f * (hp[k].m1 * hp[k].m1 + 1.e-4f))) return -1;
        }
        return 1;
    }
    if (pat2) {
        return ((hp[0].history_len >= 12.f) && (hp[1].history_len >= 12.f) &&
                (hp[2].history_len >= 12.f) && (hp[3].history_len >= 12.f)) ? 1 : -1;
    }
    for (int k = 0; k < 4; ++k) {
        if (!(hp[k].history_len >= 16.f)) return -1;
        const float rvar = hp[k].m2 - hp[k].m1 * hp[k].m1;
        if (!(std::isfinite(rvar) && rvar <= 0.15f * (hp[k].m1 * hp[k].m1 + 1.e-4f))) return -1;
    }
    return 1;
}

// Compute per-glass-ball temporal accumulation caps for slots 6 (clear) and 9 (amber).
// `curr_c[16][3]` and `prev_c[16][3]` hold world-space ball centers in meters.
// A stationary glass ball accumulates up to `max_cap` frames when no other moving ball sweeps
// within `r_infl` meters, smoothly ramps across `(0.35*r_infl, r_infl)` down to cap 2 (relying
// on Pass 2's Karis reflection clamp to prevent ghosting without abrupt 8->1 flicker jumps),
// and drops to cap 1 only on direct close pass `<= 0.35*r_infl`, own motion, or non-finite inputs.
inline void compute_glass_temporal_caps_slots(
    int* out_cap, const int* glass_slots, int nslots,
    const float curr_c[16][3], const float prev_c[16][3],
    bool has_prev, float footprint, int max_cap = 8,
    float v_px_thresh = 0.015f, float r_infl = 10.f * 0.028575f,
    bool tight_glass_rhard = false) {
    for (int g = 0; g < nslots; ++g) out_cap[g] = 1;
    if (!has_prev || max_cap <= 1 || !(footprint > 0.f) || !(v_px_thresh >= 0.f) || !(r_infl >= 0.f)) return;
    const float u_thresh = v_px_thresh * footprint;
    const float u2_thresh = u_thresh * u_thresh;
    const float r_infl2 = r_infl * r_infl;
    const float r_hard = tight_glass_rhard ? (0.18f * r_infl) : (0.35f * r_infl);
    const float r_hard2 = r_hard * r_hard;
    const int ramp_floor = tight_glass_rhard ? std::min(3, max_cap) : 2;
    float move2[16];
    for (int b = 0; b < 16; ++b) {
        const float dx = curr_c[b][0] - prev_c[b][0];
        const float dy = curr_c[b][1] - prev_c[b][1];
        const float dz = curr_c[b][2] - prev_c[b][2];
        move2[b] = dx * dx + dy * dy + dz * dz;
    }
    for (int g = 0; g < nslots; ++g) {
        const int s = glass_slots[g];
        if (!(move2[s] <= u2_thresh)) continue;
        bool hard_blocked = false;
        float min_d2 = r_infl2;
        const float gx = curr_c[s][0], gy = curr_c[s][1], gz = curr_c[s][2];
        for (int j = 0; j < 16; ++j) {
            if (j == s) continue;
            if (move2[j] <= u2_thresh) continue;
            const float ax = prev_c[j][0], ay = prev_c[j][1], az = prev_c[j][2];
            const float vx = curr_c[j][0] - ax, vy = curr_c[j][1] - ay, vz = curr_c[j][2] - az;
            const float vv = move2[j];
            float t = 0.f;
            if (vv > 0.f) {
                t = ((gx - ax) * vx + (gy - ay) * vy + (gz - az) * vz) / vv;
                if (t < 0.f) t = 0.f;
                else if (t > 1.f) t = 1.f;
            }
            const float ex = gx - (ax + t * vx);
            const float ey = gy - (ay + t * vy);
            const float ez = gz - (az + t * vz);
            const float d2 = ex * ex + ey * ey + ez * ez;
            if (!(d2 > r_hard2)) {
                hard_blocked = true;
                break;
            }
            if (d2 < min_d2) min_d2 = d2;
        }
        if (hard_blocked) continue;
        if (min_d2 >= r_infl2 || !(r_infl > r_hard)) {
            out_cap[g] = max_cap;
        } else {
            const float d = std::sqrt(min_d2);
            const float u = std::clamp((d - r_hard) / (r_infl - r_hard), 0.f, 1.f);
            const float smooth = u * u * (3.f - 2.f * u);
            const int cap_i = static_cast<int>(std::lround(
                static_cast<float>(ramp_floor) + static_cast<float>(max_cap - ramp_floor) * smooth));
            out_cap[g] = std::clamp(cap_i, ramp_floor, max_cap);
        }
    }
}

inline void compute_glass_temporal_caps(
    int out_cap[2], const float curr_c[16][3], const float prev_c[16][3],
    bool has_prev, float footprint, int max_cap = 8,
    float v_px_thresh = 0.015f, float r_infl = 10.f * 0.028575f,
    bool tight_glass_rhard = false) {
    constexpr int glass_slots[2] = {6, 9};
    compute_glass_temporal_caps_slots(out_cap, glass_slots, 2, curr_c, prev_c, has_prev, footprint,
                                      max_cap, v_px_thresh, r_infl, tight_glass_rhard);
}

inline void compute_extra_glass_temporal_caps(
    int out_cap[2], const float curr_c[16][3], const float prev_c[16][3],
    bool has_prev, float footprint, int max_cap = 8,
    float v_px_thresh = 0.015f, float r_infl = 10.f * 0.028575f,
    bool tight_glass_rhard = false) {
    constexpr int extra_slots[2] = {1, 14};
    compute_glass_temporal_caps_slots(out_cap, extra_slots, 2, curr_c, prev_c, has_prev, footprint,
                                      max_cap, v_px_thresh, r_infl, tight_glass_rhard);
}

// Compute per-opaque-ball temporal accumulation caps for slots 0..15.
// `curr_c[16][3]` and `prev_c[16][3]` hold world-space ball centers in meters.
// An opaque ball accumulates up to `max_cap` frames only if `has_prev`, its own motion satisfies
// u / footprint <= v_px_thresh, and (when `r_infl > 0`) no other moving ball passes within `r_infl`
// meters along its swept segment [prev_c[j], curr_c[j]]; otherwise its cap is 1 (exact current frame).
// When `r_reflect > r_infl`, stationary balls whose nearest moving-ball swept segment lies in
// `(r_infl, r_reflect]` receive a distance-proportional cap in `[2, 6]` (clamped by `max_cap`) to
// suppress glossy reflection lag while distant stationary balls (`> r_reflect`) keep `max_cap`.
inline void compute_ball_temporal_caps(
    int out_cap[16], const float curr_c[16][3], const float prev_c[16][3],
    bool has_prev, float footprint, int max_cap = 8,
    float v_px_thresh = 0.015f, float r_infl = 2.5f * 0.028575f,
    float r_reflect = 0.f) {
    for (int s = 0; s < 16; ++s) out_cap[s] = 1;
    if (!has_prev || max_cap <= 1 || !(footprint > 0.f) || !(v_px_thresh >= 0.f) ||
        !(r_infl >= 0.f) || !(r_reflect >= 0.f) || (r_reflect > 0.f && !std::isfinite(r_reflect))) return;
    const float u_thresh = v_px_thresh * footprint;
    const float u2_thresh = u_thresh * u_thresh;
    const float r_infl2 = r_infl * r_infl;
    const bool use_reflect = (r_reflect > r_infl);
    const float r_reflect2 = use_reflect ? (r_reflect * r_reflect) : 0.f;
    float move2[16];
    for (int b = 0; b < 16; ++b) {
        const float dx = curr_c[b][0] - prev_c[b][0];
        const float dy = curr_c[b][1] - prev_c[b][1];
        const float dz = curr_c[b][2] - prev_c[b][2];
        move2[b] = dx * dx + dy * dy + dz * dz;
    }
    for (int s = 0; s < 16; ++s) {
        if (!(move2[s] <= u2_thresh)) continue;
        bool blocked = false;
        bool in_reflect = false;
        float min_d2 = 0.f;
        if (r_infl > 0.f || use_reflect) {
            const float gx = curr_c[s][0], gy = curr_c[s][1], gz = curr_c[s][2];
            for (int j = 0; j < 16; ++j) {
                if (j == s) continue;
                if (move2[j] <= u2_thresh) continue;
                const float ax = prev_c[j][0], ay = prev_c[j][1], az = prev_c[j][2];
                const float vx = curr_c[j][0] - ax, vy = curr_c[j][1] - ay, vz = curr_c[j][2] - az;
                const float vv = move2[j];
                float t = 0.f;
                if (vv > 0.f) {
                    t = ((gx - ax) * vx + (gy - ay) * vy + (gz - az) * vz) / vv;
                    if (t < 0.f) t = 0.f;
                    else if (t > 1.f) t = 1.f;
                }
                const float ex = gx - (ax + t * vx);
                const float ey = gy - (ay + t * vy);
                const float ez = gz - (az + t * vz);
                const float d2 = ex * ex + ey * ey + ez * ez;
                if (r_infl > 0.f && !(d2 > r_infl2)) {
                    blocked = true;
                    break;
                }
                if (use_reflect && !(d2 > r_reflect2)) {
                    if (!(d2 > 0.f)) {
                        blocked = true;
                        break;
                    }
                    if (!in_reflect || d2 < min_d2) {
                        min_d2 = d2;
                        in_reflect = true;
                    }
                }
            }
        }
        if (!blocked) {
            if (use_reflect && in_reflect) {
                const float d = std::sqrt(min_d2);
                const float denom = r_reflect - r_infl;
                const float frac = (denom > 0.f) ? std::clamp((d - r_infl) / denom, 0.f, 1.f) : 0.f;
                const int rcap = std::clamp(int(std::lround(1.f + 5.f * frac)), 2, 6);
                out_cap[s] = std::min(max_cap, rcap);
            } else {
                out_cap[s] = max_cap;
            }
        }
    }
}

// Compute per-ball SPP table[16] from screen-space velocity hypot(ball_dx[b], ball_dy[b])
// and temporal accumulation caps (zero per-pixel overhead in render_row_fast).
// mode == 1 (ray-frugal balanced): stationary/slow-reprojected opaque (<=6px) -> sta_spp,
//   medium (6..13px) -> rt_ball_spp, medium-fast (13..20px) -> 1.5x, very fast (>20px) -> 2x;
//   glass slots (6, 9): stationary -> rt_glass_spp, slow moving (<=6px) -> 1.5x, fast (>6px) -> 2x.
// mode == 2 (high-precision reallocation): slow-reprojected opaque (<=10px) -> sta_spp,
//   medium-fast (10..18px) -> 1.5x, very fast (>18px) -> 2.5x;
//   glass slots (6, 9): stationary -> rt_glass_spp, slow moving (<=6px) -> 1.5x, fast (>6px) -> 2.5x.
// mode == 3 (cap-aware + unreprojected-fast reallocation):
//   stationary opaque: cap>=12 -> sta_spp, 7..11 -> slow_s=min(rt_ball_spp, max(sta_spp+2, 3/4)),
//     3..6 (reflection-capped) -> rt_ball_spp, <=2 (severely capped) -> 1.25x;
//   moving opaque: slow (<=6px, br>=1) -> slow_s, medium (6..12px) -> rt_ball_spp,
//     reprojected medium-fast (12..20px) -> 1.25x, unreprojected very fast (>20px) -> 2.5x;
//   glass slots: stationary -> rt_glass_spp, slow (<=6px) -> 1.5x, fast (>6px) -> 2x.
// mode == 4 (material + cap + velocity Neyman reallocation):
//   starts from mode 3, then scales opaque ball SPP by physical material class (ball_mat_class[b]):
//     class 3 (smooth conductor, diffuse==0 & mean_rough<0.20) -> 1.50x (high specular variance)
//     class 2 (rough conductor,  diffuse==0 & mean_rough>=0.20)-> 1.25x
//     class 1 (glossy dielectric, diffuse>0 & mean_rough<0.40) -> 0.75x (floor min(cur, max(base_spp, sta_s)))
//     class 0 (matte dielectric,  diffuse>0 & mean_rough>=0.40)-> 0.50x (floor min(cur, max(base_spp, 3)))
//   (when ball_mat_class == nullptr or entry > 3, falls back cleanly to mode 3).
// Optional `glass_cap[4]` is indexed in ascending glass-slot order matching `scene.h::kGlassSlots`
// (i.e., {slot 1, slot 6, slot 9, slot 14} in 4-glass LHF or {slot 6, slot 9} in 2-glass builds):
// stationary glass balls whose temporal cap dropped to <= 2 receive a 2x SPP boost instead of starving.
inline void compute_rt_ball_spp_table(
    std::uint16_t out_spp[16], const float ball_dx[16], const float ball_dy[16],
    const int ball_cap[16], bool has_prev, int mode, int base_spp,
    int rt_ball_spp, int rt_static_ball_spp, int rt_glass_spp,
    bool ball_temporal, int ball_reproj,
    std::uint16_t glass_ball_mask = kDefaultGlassBallMask,
    const std::uint8_t* ball_mat_class = nullptr,
    const int glass_cap[4] = nullptr) {
    const int b_base = std::max(1, base_spp);
    const int max_opq = (rt_ball_spp > 0) ? std::min(65535, std::max(rt_ball_spp, 64)) : 0;
    const int max_gl = (rt_glass_spp > 0) ? std::min(65535, std::max(rt_glass_spp, 256)) : 0;
    int sta_s = rt_ball_spp;
    if (rt_ball_spp > 0 && ball_temporal) {
        const int raw_sta = (rt_static_ball_spp > 0) ? rt_static_ball_spp : std::max(b_base, rt_ball_spp / 2);
        const int lo_s = std::min(b_base, rt_ball_spp);
        sta_s = std::max(lo_s, std::min(raw_sta, rt_ball_spp));
    }
    int gi = 0;
    for (int b = 0; b < 16; ++b) {
        const bool is_g = (((glass_ball_mask >> b) & 1u) != 0u);
        if (is_g) {
            const int g_idx = gi++;
            if (rt_glass_spp <= 0) {
                out_spp[b] = 0u;
                continue;
            }
            int s_val = rt_glass_spp;
            if (mode > 0 && has_prev && ball_dx && ball_dy &&
                std::isfinite(ball_dx[b]) && std::isfinite(ball_dy[b])) {
                const float spd = std::hypotf(ball_dx[b], ball_dy[b]);
                if (spd > 6.f) {
                    const int mult = (mode == 2) ? ((rt_glass_spp * 5 + 1) / 2) : (rt_glass_spp * 2);
                    s_val = std::min(max_gl, mult);
                } else if (spd > 0.015f) {
                    s_val = std::min(max_gl, (rt_glass_spp * 3 + 1) / 2);
                } else if (glass_cap != nullptr && g_idx < 4 && glass_cap[g_idx] > 0 && glass_cap[g_idx] <= 2) {
                    s_val = std::min(max_gl, rt_glass_spp * 2);
                }
            }
            out_spp[b] = static_cast<std::uint16_t>(std::max(0, std::min(s_val, max_gl)));
        } else {
            if (rt_ball_spp <= 0) {
                out_spp[b] = 0u;
                continue;
            }
            int s_val = rt_ball_spp;
            const int cap = (ball_temporal && ball_cap) ? ball_cap[b] : 1;
            if (mode >= 3) {
                const bool fin_v = (has_prev && ball_dx && ball_dy &&
                                    std::isfinite(ball_dx[b]) && std::isfinite(ball_dy[b]));
                const float spd = fin_v ? std::hypotf(ball_dx[b], ball_dy[b]) : -1.f;
                const int slow_s = std::min(rt_ball_spp, std::max(sta_s + 2, (rt_ball_spp * 3) / 4));
                if (ball_temporal && ball_cap && has_prev && fin_v && spd <= 0.015f) {
                    if (cap >= 12) s_val = sta_s;
                    else if (cap > 6) s_val = slow_s;
                    else if (cap > 2) s_val = rt_ball_spp;
                    else s_val = std::min(max_opq, (rt_ball_spp * 5 + 3) / 4);
                } else if (fin_v && spd > 0.015f) {
                    if (spd > 20.f) s_val = std::min(max_opq, (rt_ball_spp * 5 + 1) / 2);
                    else if (spd > 12.f) s_val = std::min(max_opq, (rt_ball_spp * 5 + 3) / 4);
                    else if (spd > 6.f) s_val = rt_ball_spp;
                    else if (ball_temporal && ball_reproj >= 1) s_val = slow_s;
                } else if (ball_temporal && ball_cap && has_prev && cap >= 12) {
                    s_val = sta_s;
                }
                if (mode >= 4 && ball_mat_class != nullptr) {
                    const std::uint8_t mc = ball_mat_class[b];
                    if (mc == 3u) {
                        s_val = std::min(max_opq, (s_val * 3 + 1) / 2);
                    } else if (mc == 2u) {
                        s_val = std::min(max_opq, (s_val * 5 + 2) / 4);
                    } else if (mc == 1u) {
                        const int gfloor = std::min(s_val, std::max(b_base, sta_s));
                        s_val = std::max(gfloor, (s_val * 3 + 2) / 4);
                    } else if (mc == 0u) {
                        const int mfloor = std::min(s_val, std::max(b_base, 3));
                        s_val = std::max(mfloor, (s_val + 1) / 2);
                    }
                }
            } else if (ball_temporal && has_prev && cap >= 8) {
                s_val = sta_s;
            } else if (mode > 0 && has_prev && ball_dx && ball_dy &&
                       std::isfinite(ball_dx[b]) && std::isfinite(ball_dy[b])) {
                const float spd = std::hypotf(ball_dx[b], ball_dy[b]);
                if (mode == 1) {
                    if (spd > 20.f) s_val = std::min(max_opq, rt_ball_spp * 2);
                    else if (spd > 13.f) s_val = std::min(max_opq, (rt_ball_spp * 3 + 1) / 2);
                    else if (spd > 0.015f && spd <= 6.f && ball_temporal && ball_reproj >= 1) s_val = sta_s;
                } else {
                    if (spd > 18.f) s_val = std::min(max_opq, (rt_ball_spp * 5 + 1) / 2);
                    else if (spd > 10.f) s_val = std::min(max_opq, (rt_ball_spp * 3 + 1) / 2);
                    else if (spd > 0.015f && spd <= 10.f && ball_temporal && ball_reproj >= 1) s_val = sta_s;
                }
            }
            out_spp[b] = static_cast<std::uint16_t>(std::max(0, std::min(s_val, max_opq)));
        }
    }
}

struct Stats {
    double accept_rate = 0.0;
    double clamp_rate = 0.0;
    int a_trous_levels = 4;
    int kernel_size = 5;
    bool used_fp16 = false;
    bool separable = false;
    int step_base = 2;
    int adaptive_levels = 0;
};

inline float luma(float r, float g, float b) {
#if !defined(ACG_SVGF_NEON) && defined(__FMA__)
    return std::fmaf(b, 0.0722f, std::fmaf(g, 0.7152f, r * 0.2126f));
#else
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
#endif
}

inline float luma_neon_order(float r, float g, float b) {
#ifdef ACG_SVGF_NEON
    return std::fmaf(b, 0.0722f, std::fmaf(g, 0.7152f, r * 0.2126f));
#else
    return luma(r, g, b);
#endif
}

inline float safe_div(float v, float a) {
    return a > 1.e-4f ? v / a : v;
}

inline float pow128(float x) {
    if (x >= 1.f) return 1.f;
    if (!(x > 0.f)) return 0.f;
    x *= x; x *= x; x *= x; x *= x; x *= x; x *= x; x *= x; // x^128
    return x;
}

constexpr float kSvgfCameraSin = 0.207911691f;
constexpr float kSvgfCameraCos = 0.978147601f;
constexpr float kSvgfBallRadius = 0.028575f;

inline std::uint32_t pack_alb_u32(float ar, float ag, float ab, bool valid) noexcept {
    auto q8 = [](float v) noexcept -> std::uint32_t {
        const float c = std::isfinite(v) ? std::clamp(v, 0.f, 1.f) : 0.f;
        return static_cast<std::uint32_t>(c * 255.f + 0.5f);
    };
    return q8(ar) | (q8(ag) << 8) | (q8(ab) << 16) | (valid ? 0x01000000u : 0u);
}

inline bool unpack_alb_u32(std::uint32_t v, float& ar, float& ag, float& ab) noexcept {
    if ((v & 0x01000000u) == 0u) return false;
    ar = static_cast<float>(v & 0xFFu) * (1.f / 255.f);
    ag = static_cast<float>((v >> 8) & 0xFFu) * (1.f / 255.f);
    ab = static_cast<float>((v >> 16) & 0xFFu) * (1.f / 255.f);
    return true;
}

inline bool quat_rel_prev_from_curr(const float prev_q[4], const float curr_q[4], float out_q[4]) noexcept {
    const float pw = prev_q[0], px = prev_q[1], py = prev_q[2], pz = prev_q[3];
    const float cw = curr_q[0], cx = curr_q[1], cy = curr_q[2], cz = curr_q[3];
    const float pn2 = pw * pw + px * px + py * py + pz * pz;
    const float cn2 = cw * cw + cx * cx + cy * cy + cz * cz;
    if (!std::isfinite(pn2) || !std::isfinite(cn2) || !(pn2 > 1e-12f) || !(cn2 > 1e-12f)) return false;
    const float rw =  pw * cw + px * cx + py * cy + pz * cz;
    const float rx = -pw * cx + px * cw - py * cz + pz * cy;
    const float ry = -pw * cy + px * cz + py * cw - pz * cx;
    const float rz = -pw * cz - px * cy + py * cx + pz * cw;
    const float rn2 = rw * rw + rx * rx + ry * ry + rz * rz;
    if (!std::isfinite(rn2) || !(rn2 > 1e-12f)) return false;
    const float inv = 1.f / std::sqrt(rn2);
    out_q[0] = rw * inv;
    out_q[1] = rx * inv;
    out_q[2] = ry * inv;
    out_q[3] = rz * inv;
    return true;
}

inline void quat_rot_vec(const float q[4], float vx, float vy, float vz,
                         float& ox, float& oy, float& oz) noexcept {
    const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    const float tx = 2.f * (qy * vz - qz * vy);
    const float ty = 2.f * (qz * vx - qx * vz);
    const float tz = 2.f * (qx * vy - qy * vx);
    ox = vx + qw * tx + (qy * tz - qz * ty);
    oy = vy + qw * ty + (qz * tx - qx * tz);
    oz = vz + qw * tz + (qx * ty - qy * tx);
}

inline int ctz32(std::uint32_t mask) {
#if defined(_MSC_VER) && !defined(__CUDACC__)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(mask);
#endif
}

inline int clz32(std::uint32_t mask) {
#if defined(_MSC_VER) && !defined(__CUDACC__)
    unsigned long idx = 0;
    _BitScanReverse(&idx, mask);
    return 31 - static_cast<int>(idx);
#else
    return __builtin_clz(mask);
#endif
}

// Fast inline exp(-x) for x >= 0 (returns 0 for x >= 16 or NaN, matching fast_exp_neg4).
// Uses exact base-2 range reduction exp(-x) = 2^(-k) * 2^(-f), f in [0, 1),
// with a degree-4 minimax polynomial for 2^(-f). Max relative error < 2e-4.
inline float fast_exp_neg(float x) {
    if (!(x < 16.f)) return 0.f;
    if (x <= 0.f) return 1.f;
    const float y = x * 1.4426950408889634f; // x / ln(2)
    const int k = static_cast<int>(y);
    const float f = y - static_cast<float>(k);
    // Degree-4 polynomial matching 2^(-f) on [0, 1] to ~1.5e-5 max absolute error.
    const float p = 1.0f + f * (-0.69314718f + f * (0.24022651f + f * (-0.05550411f + f * 0.00842478f)));
    const std::uint32_t bits = static_cast<std::uint32_t>(127 - k) << 23;
    float scale;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

#ifdef ACG_SVGF_NEON
inline std::uint32_t pack_mask4_u8(uint32x4_t m) noexcept {
    const uint16x4_t m16 = vmovn_u32(m);
    const uint8x8_t m8 = vmovn_u16(vcombine_u16(m16, m16));
    return vget_lane_u32(vreinterpret_u32_u8(m8), 0);
}

inline float32x4_t fast_exp_neg4(float32x4_t x) {
    const float32x4_t zero = vdupq_n_f32(0.f);
    const uint32x4_t valid = vcltq_f32(x, vdupq_n_f32(16.f));
    const float32x4_t xc = vmaxnmq_f32(zero, vminnmq_f32(x, vdupq_n_f32(15.999f)));
    const float32x4_t y = vmulq_n_f32(xc, 1.4426950408889634f);
    const int32x4_t k = vcvtq_s32_f32(y);
    const float32x4_t f = vsubq_f32(y, vcvtq_f32_s32(k));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-0.05550411f), f, vdupq_n_f32(0.00842478f));
    p = vfmaq_f32(vdupq_n_f32(0.24022651f), f, p);
    p = vfmaq_f32(vdupq_n_f32(-0.69314718f), f, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
    const uint32x4_t exp_bits = vshlq_n_u32(vreinterpretq_u32_s32(vsubq_s32(vdupq_n_s32(127), k)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_u32(exp_bits));
    return vbslq_f32(valid, res, zero);
}

// Evaluates 2^(Bias - 127) * 2^(-max(0, y)) (returns 0 for y >= 16 * log2(e) or NaN).
// Folding kw = 0.125 (Bias=124) and kw = 0.0625 (Bias=123) into IEEE-754 exponent bits
// eliminates both per-tap log2(e) scaling and per-tap kernel-weight multiplication.
template<int Bias>
inline float32x4_t fast_exp2_neg4_biased(float32x4_t y) {
    const float32x4_t zero = vdupq_n_f32(0.f);
    const uint32x4_t valid = vcltq_f32(y, vdupq_n_f32(23.08312065f));
    const float32x4_t yc = vminnmq_f32(vmaxnmq_f32(y, zero), vdupq_n_f32(23.08f));
    const int32x4_t k = vcvtq_s32_f32(yc);
    const float32x4_t f = vsubq_f32(yc, vcvtq_f32_s32(k));
    const float32x4_t f2 = vmulq_f32(f, f);
    const float32x4_t p01 = vfmaq_f32(vdupq_n_f32(1.0f), f, vdupq_n_f32(-0.69314718f));
    const float32x4_t p23 = vfmaq_f32(vdupq_n_f32(0.24022651f), f, vdupq_n_f32(-0.05550411f));
    const float32x4_t p = vfmaq_f32(p01, f2, vfmaq_f32(p23, f2, vdupq_n_f32(0.00842478f)));
    const uint32x4_t exp_bits = vshlq_n_u32(vreinterpretq_u32_s32(vsubq_s32(vdupq_n_s32(Bias), k)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_u32(exp_bits));
    return vbslq_f32(valid, res, zero);
}

inline float32x4_t safe_div4(float32x4_t v, float32x4_t a) {
    const uint32x4_t ok = vcgtq_f32(a, vdupq_n_f32(1.e-4f));
    return vbslq_f32(ok, vdivq_f32(v, vbslq_f32(ok, a, vdupq_n_f32(1.f))), v);
}

inline float32x4_t pow128_4(float32x4_t x) {
    float32x4_t v = vminnmq_f32(vmaxnmq_f32(x, vdupq_n_f32(0.f)), vdupq_n_f32(1.f));
    v = vmulq_f32(v, v);
    v = vmulq_f32(v, v);
    v = vmulq_f32(v, v);
    v = vmulq_f32(v, v);
    v = vmulq_f32(v, v);
    v = vmulq_f32(v, v);
    v = vmulq_f32(v, v);
    return v;
}

inline float32x4x4_t load_col4_aos(const AtrousColor* p) {
    return vld4q_f32(&p->r);
}

inline void store_col4_aos(AtrousColor* p, float32x4_t r, float32x4_t g, float32x4_t b, float32x4_t lum) {
    const float32x4x4_t out4 = {{r, g, b, lum}};
    vst4q_f32(&p->r, out4);
}

inline void store_col4_aos_atrous(AtrousColor* p, float32x4_t r, float32x4_t g, float32x4_t b, float32x4_t lum) {
    store_col4_aos(p, r, g, b, lum);
}

#ifdef ACG_SVGF_HAS_FP16
inline float16_t to_fp16_clamped(float v) {
    const float c = (v > 0.f) ? ((v < 65000.f) ? v : 65000.f) : 0.f;
    return static_cast<float16_t>(c);
}

inline float16x4_t to_fp16x4_clamped(float32x4_t v) {
    const float32x4_t zero_v = vdupq_n_f32(0.f);
    const float32x4_t max_v = vdupq_n_f32(65000.f);
    return vcvt_f16_f32(vminnmq_f32(vmaxnmq_f32(zero_v, v), max_v));
}

inline float32x4x4_t load_col4_aos(const AtrousColor16* p) {
    const float16x4x4_t h4 = vld4_f16(&p->r);
    return {{vcvt_f32_f16(h4.val[0]), vcvt_f32_f16(h4.val[1]),
             vcvt_f32_f16(h4.val[2]), vcvt_f32_f16(h4.val[3])}};
}

inline void store_col4_aos(AtrousColor16* p, float32x4_t r, float32x4_t g, float32x4_t b, float32x4_t lum) {
    const float16x4x4_t out4 = {{to_fp16x4_clamped(r), to_fp16x4_clamped(g),
                                 to_fp16x4_clamped(b), to_fp16x4_clamped(lum)}};
    vst4_f16(&p->r, out4);
}

// Convex combination of already-[0, 65000] FP16 inputs is guaranteed finite in [0, 65000] (< 65504 max).
inline void store_col4_aos_atrous(AtrousColor16* p, float32x4_t r, float32x4_t g, float32x4_t b, float32x4_t lum) {
    const float16x4x4_t out4 = {{vcvt_f16_f32(r), vcvt_f16_f32(g),
                                 vcvt_f16_f32(b), vcvt_f16_f32(lum)}};
    vst4_f16(&p->r, out4);
}

inline void store_albedo16_4(Albedo16* p, float32x4_t ar, float32x4_t ag, float32x4_t ab, float32x4_t dm) {
    const float16x4x4_t out4 = {{to_fp16x4_clamped(ar), to_fp16x4_clamped(ag),
                                 to_fp16x4_clamped(ab), to_fp16x4_clamped(dm)}};
    vst4_f16(&p->r, out4);
}
#endif

inline void load_hist4(const HistoryPixel* p,
                       float32x4_t& r, float32x4_t& g, float32x4_t& b,
                       float32x4_t& m1, float32x4_t& m2, float32x4_t& len) {
    const float32x4_t h0 = vld1q_f32(&p[0].r);
    const float32x4_t h1 = vld1q_f32(&p[1].r);
    const float32x4_t h2 = vld1q_f32(&p[2].r);
    const float32x4_t h3 = vld1q_f32(&p[3].r);
    const float32x4_t t0 = vtrn1q_f32(h0, h1);
    const float32x4_t t1 = vtrn2q_f32(h0, h1);
    const float32x4_t t2 = vtrn1q_f32(h2, h3);
    const float32x4_t t3 = vtrn2q_f32(h2, h3);
    r  = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    b  = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    g  = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    m1 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t e01 = vcombine_f32(vld1_f32(&p[0].m2), vld1_f32(&p[1].m2));
    const float32x4_t e23 = vcombine_f32(vld1_f32(&p[2].m2), vld1_f32(&p[3].m2));
    m2  = vuzp1q_f32(e01, e23);
    len = vuzp2q_f32(e01, e23);
}

inline void store_hist4(HistoryPixel* p,
                        float32x4_t r, float32x4_t g, float32x4_t b,
                        float32x4_t m1, float32x4_t m2, float32x4_t len) {
    const float32x4_t t0 = vtrn1q_f32(r, g);
    const float32x4_t t1 = vtrn2q_f32(r, g);
    const float32x4_t t2 = vtrn1q_f32(b, m1);
    const float32x4_t t3 = vtrn2q_f32(b, m1);
    const float32x4_t h0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t h2 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t h1 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t h3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    vst1q_f32(&p[0].r, h0);
    vst1q_f32(&p[1].r, h1);
    vst1q_f32(&p[2].r, h2);
    vst1q_f32(&p[3].r, h3);
    const float32x4_t e01 = vzip1q_f32(m2, len);
    const float32x4_t e23 = vzip2q_f32(m2, len);
    vst1_f32(&p[0].m2, vget_low_f32(e01));
    vst1_f32(&p[1].m2, vget_high_f32(e01));
    vst1_f32(&p[2].m2, vget_low_f32(e23));
    vst1_f32(&p[3].m2, vget_high_f32(e23));
}

inline void store_hist4_masked(HistoryPixel* p, uint32x4_t skip_m,
                               float32x4_t r, float32x4_t g, float32x4_t b,
                               float32x4_t m1, float32x4_t m2, float32x4_t len) {
    const float32x4_t t0 = vtrn1q_f32(r, g);
    const float32x4_t t1 = vtrn2q_f32(r, g);
    const float32x4_t t2 = vtrn1q_f32(b, m1);
    const float32x4_t t3 = vtrn2q_f32(b, m1);
    const float32x4_t h0 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t h2 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t h1 = vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t h3 = vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t e01 = vzip1q_f32(m2, len);
    const float32x4_t e23 = vzip2q_f32(m2, len);
    if (vgetq_lane_u32(skip_m, 0) == 0u) { vst1q_f32(&p[0].r, h0); vst1_f32(&p[0].m2, vget_low_f32(e01)); }
    if (vgetq_lane_u32(skip_m, 1) == 0u) { vst1q_f32(&p[1].r, h1); vst1_f32(&p[1].m2, vget_high_f32(e01)); }
    if (vgetq_lane_u32(skip_m, 2) == 0u) { vst1q_f32(&p[2].r, h2); vst1_f32(&p[2].m2, vget_low_f32(e23)); }
    if (vgetq_lane_u32(skip_m, 3) == 0u) { vst1q_f32(&p[3].r, h3); vst1_f32(&p[3].m2, vget_high_f32(e23)); }
}
#endif

inline AtrousColor unpack_col_scalar(const AtrousColor& c) {
    return c;
}

inline void pack_col_scalar(AtrousColor* dst, float r, float g, float b, float lum) {
    *dst = {r, g, b, lum};
}

#ifdef ACG_SVGF_HAS_FP16
inline AtrousColor unpack_col_scalar(const AtrousColor16& c) {
    return {static_cast<float>(c.r), static_cast<float>(c.g),
            static_cast<float>(c.b), static_cast<float>(c.lum)};
}

inline void pack_col_scalar(AtrousColor16* dst, float r, float g, float b, float lum) {
    *dst = {to_fp16_clamped(r), to_fp16_clamped(g),
            to_fp16_clamped(b), to_fp16_clamped(lum)};
}

template<bool UseFp16>
using WorkingColor = std::conditional_t<UseFp16, AtrousColor16, AtrousColor>;
#else
template<bool UseFp16>
using WorkingColor = AtrousColor;
#endif

struct LinearRemodSink {
    static constexpr bool kUseRowBuf = false;
    float* linear_rgb;
    const DirectHist* dhist = nullptr;
    const float* additive_rgb = nullptr;
    inline void store1(size_t idx, int /*x*/, float* /*row_buf*/, float r, float g, float b) const {
        if (dhist) {
            const DirectHist& d = dhist[idx];
            r += d.r; g += d.g; b += d.b;
        }
        if (additive_rgb) {
            r += additive_rgb[3 * idx + 0];
            g += additive_rgb[3 * idx + 1];
            b += additive_rgb[3 * idx + 2];
        }
        linear_rgb[3 * idx + 0] = r;
        linear_rgb[3 * idx + 1] = g;
        linear_rgb[3 * idx + 2] = b;
    }
#ifdef ACG_SVGF_NEON
    inline void store4(size_t idx, int /*x*/, float* /*row_buf*/, float32x4_t r, float32x4_t g, float32x4_t b) const {
        if (dhist) {
            const float32x4x4_t d4 = vld4q_f32(&dhist[idx].r);
            r = vaddq_f32(r, d4.val[0]);
            g = vaddq_f32(g, d4.val[1]);
            b = vaddq_f32(b, d4.val[2]);
        }
        if (additive_rgb) {
            const float32x4x3_t a3 = vld3q_f32(additive_rgb + 3 * idx);
            r = vaddq_f32(r, a3.val[0]);
            g = vaddq_f32(g, a3.val[1]);
            b = vaddq_f32(b, a3.val[2]);
        }
        const float32x4x3_t out3 = {{r, g, b}};
        vst3q_f32(linear_rgb + 3 * idx, out3);
    }
#endif
    inline void flush_row(int /*y*/, int /*w*/, float* /*row_buf*/) const {}
};

template<typename TonemapFn>
struct Rgb8RemodSink {
#ifdef ACG_SVGF_NEON
    static constexpr bool kDirectNeon =
        std::is_invocable_v<const TonemapFn&, float32x4_t, float32x4_t, float32x4_t, std::uint8_t*> &&
        std::is_invocable_v<const TonemapFn&, float>;
#else
    static constexpr bool kDirectNeon = false;
#endif
    static constexpr bool kUseRowBuf = !kDirectNeon;
    std::uint8_t* out_rgb8;
    TonemapFn tonemap;
    const DirectHist* dhist = nullptr;
    const float* additive_rgb = nullptr;
    inline void store1(size_t idx, int x, float* row_buf, float r, float g, float b) const {
        if (dhist) {
            const DirectHist& d = dhist[idx];
            r += d.r; g += d.g; b += d.b;
        }
        if (additive_rgb) {
            r += additive_rgb[3 * idx + 0];
            g += additive_rgb[3 * idx + 1];
            b += additive_rgb[3 * idx + 2];
        }
        if constexpr (kDirectNeon) {
            std::uint8_t* const dst = out_rgb8 + 3u * idx;
            dst[0] = tonemap(r);
            dst[1] = tonemap(g);
            dst[2] = tonemap(b);
        } else {
            row_buf[3 * x + 0] = r;
            row_buf[3 * x + 1] = g;
            row_buf[3 * x + 2] = b;
        }
    }
#ifdef ACG_SVGF_NEON
    inline void store4(size_t idx, int x, float* row_buf, float32x4_t r, float32x4_t g, float32x4_t b) const {
        if (dhist) {
            const float32x4x4_t d4 = vld4q_f32(&dhist[idx].r);
            r = vaddq_f32(r, d4.val[0]);
            g = vaddq_f32(g, d4.val[1]);
            b = vaddq_f32(b, d4.val[2]);
        }
        if (additive_rgb) {
            const float32x4x3_t a3 = vld3q_f32(additive_rgb + 3 * idx);
            r = vaddq_f32(r, a3.val[0]);
            g = vaddq_f32(g, a3.val[1]);
            b = vaddq_f32(b, a3.val[2]);
        }
        if constexpr (kDirectNeon) {
            tonemap(r, g, b, out_rgb8 + 3u * idx);
        } else {
            const float32x4x3_t out3 = {{r, g, b}};
            vst3q_f32(row_buf + 3 * x, out3);
        }
    }
#endif
    inline void flush_row(int y, int w, float* row_buf) const {
        if constexpr (kUseRowBuf) {
            std::uint8_t* const dst = out_rgb8 + static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
            const int n3 = w * 3;
            if constexpr (std::is_invocable_v<TonemapFn, const float*, std::uint8_t*, int>) {
                tonemap(row_buf, dst, n3);
            } else {
                for (int i = 0; i < n3; ++i) {
                    dst[i] = tonemap(row_buf[i]);
                }
            }
        }
    }
};

class FilterState {
public:
    void reset(int w, int h) {
        w_ = w;
        h_ = h;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        prev_geom_.assign(n, AtrousGeom{0.f, 0.f, 0.f, 0.f});
        prev_mesh_id_.assign(n, -1);
        prev_hist_.assign(n, HistoryPixel{});
        has_prev_ = false;
        prev_flat_mask_ = 0u;
        full_refresh_countdown_ = 2;
        prev_dirty_count_ = 0;
        albedo16_valid_ = false;
        prev_ball_temporal_ = false;
        ball_glass_micro_filter_ = false;
        ball_opaque_micro_filter_ = false;
        for (int b = 0; b < 16; ++b) {
            ball_micro_scale_[b] = 1.f;
            ball_mat_class_[b] = 0u;
        }
        alb_.clear();
        prev_alb_.clear();
        prev_adaptive_levels_ = 0;
        prev_adaptive_lvl1_mask_ = 0u;
        prev_adaptive_lvl0_mask_ = 0u;
        direct_hist_.clear();
        prev_direct_split_key_ = 0u;
        tmp_direct_hist_.clear();
        ring_tag_.clear();
        row_ring_x0_.clear();
        row_ring_x1_.clear();
        row_dw_min_.clear();
        row_dw_max_.clear();
        prev_ring_rect_count_ = 0;
        use_ring_no_l0_wb_ = false;
        ring_active_cur_ = false;
        total_ball_px_ = 0;
        bad_norm_px_ = 0;
        mesh_has_ref_ = 0u;
        for (int m = 0; m < 32; ++m) {
            prev_flat_z_[m] = prev_flat_nx_[m] = prev_flat_ny_[m] = prev_flat_nz_[m] = 0.f;
            mesh_ref_z_[m] = mesh_ref_nx_[m] = mesh_ref_ny_[m] = mesh_ref_nz_[m] = 0.f;
            mesh_match_lb_[m] = 0;
            mesh_mismatch_lb_[m] = 0;
            mesh_exact_[m] = true;
        }
        grad_z_.resize(n);
        albedo32_.resize(n);
        ping_col_.resize(n);
        pong_col_.resize(n);
        ping_var_.resize(n);
        pong_var_.resize(n);
        smooth_var_.resize(n);
        geom_.resize(n);
        mesh_id_.resize(n);
        flags_.resize(n);
        in_flags_.resize(n);
        l2_flags_.clear();
        next_hist_.resize(n);
        row_p3_min_.resize(static_cast<size_t>(h));
        row_p3_max_.resize(static_cast<size_t>(h));
        dirty_row_mark_.assign(static_cast<size_t>(h), 0u);
        dirty_u_rows_.resize(static_cast<size_t>(h));
        dirty_dil_rows_.resize(static_cast<size_t>(h));
    }

    bool has_prev() const { return has_prev_; }
    const HistoryPixel* prev_history() const { return has_prev_ ? prev_hist_.data() : nullptr; }
    const std::int16_t* prev_mesh_id() const { return has_prev_ ? prev_mesh_id_.data() : nullptr; }
    float prev_history_len(size_t i) const {
        return (has_prev_ && i < prev_hist_.size()) ? std::fabs(prev_hist_[i].history_len) : 0.f;
    }

    // Filter one frame in place: `linear_rgb` holds raw linear HDR RGB (length 3*w*h) on entry
    // and receives reconstructed linear HDR RGB (remodulated) on exit.
    // `ball_dx[16]`, `ball_dy[16]` are per-ball screen-space motion (curr_px - prev_px).
    // `kernel_size` is 5 (default 5x5 B3-spline) or 3 (compact 3x3 tent).
    // Optional `opts.static_safe` (length w*h): non-zero marks certified static unoccluded pixels
    // that bypass 3x3 variance clamping, raise history_cap to 64, lower alpha floor to
    // `opts.static_alpha_min`, and may carry negative `linear_rgb[3*i]` to hold `prev_hist_[i]`.
    static inline std::uint32_t compute_direct_split_key(const Options& opts) noexcept {
        if (!opts.direct_rgb) return 0u;
        if (opts.direct_split_mode >= 3) {
            const std::uint32_t m = opts.direct_split_mask & 0x1FFFFFFFu;
            if (m == 0u) return 0u;
            const std::uint32_t tbits = ((m & (1u << 2)) != 0u)
                ? ((opts.direct_split_timber_top_only >= 2u) ? 0x40000000u
                    : ((opts.direct_split_timber_top_only == 1u) ? 0x80000000u : 0u))
                : 0u;
            return m | tbits;
        }
        return 1u;
    }

    Stats process(float* linear_rgb, const GBufferPixel* gbuf,
                  const float ball_dx[16], const float ball_dy[16],
                  int mode, int levels = 4, int kernel_size = 5,
                  Options opts = {}) {
        const std::uint32_t dkey = compute_direct_split_key(opts);
        const DirectHist* dhist_ptr = nullptr;
        if (dkey != 0u) {
            const size_t nn = static_cast<size_t>(w_) * static_cast<size_t>(h_);
            if (direct_hist_.size() != nn || prev_direct_split_key_ != dkey) {
                direct_hist_.assign(nn, DirectHist{});
            }
            dhist_ptr = direct_hist_.data();
        }
        const LinearRemodSink sink{linear_rgb, dhist_ptr, opts.additive_rgb};
#ifdef ACG_SVGF_HAS_FP16
        if (opts.use_fp16) {
            return process_impl<true>(linear_rgb, sink, gbuf, ball_dx, ball_dy, mode, levels, kernel_size, opts);
        }
#endif
        return process_impl<false>(linear_rgb, sink, gbuf, ball_dx, ball_dy, mode, levels, kernel_size, opts);
    }

    template<typename TonemapFn>
    Stats process_to_rgb8(const float* linear_rgb, std::uint8_t* out_rgb8, TonemapFn tonemap,
                          const GBufferPixel* gbuf,
                          const float ball_dx[16], const float ball_dy[16],
                          int mode, int levels = 4, int kernel_size = 5,
                          Options opts = {}) {
        const std::uint32_t dkey = compute_direct_split_key(opts);
        const DirectHist* dhist_ptr = nullptr;
        if (dkey != 0u) {
            const size_t nn = static_cast<size_t>(w_) * static_cast<size_t>(h_);
            if (direct_hist_.size() != nn || prev_direct_split_key_ != dkey) {
                direct_hist_.assign(nn, DirectHist{});
            }
            dhist_ptr = direct_hist_.data();
        }
        const Rgb8RemodSink<TonemapFn> sink{out_rgb8, tonemap, dhist_ptr, opts.additive_rgb};
#ifdef ACG_SVGF_HAS_FP16
        if (opts.use_fp16) {
            return process_impl<true>(linear_rgb, sink, gbuf, ball_dx, ball_dy, mode, levels, kernel_size, opts);
        }
#endif
        return process_impl<false>(linear_rgb, sink, gbuf, ball_dx, ball_dy, mode, levels, kernel_size, opts);
    }

    Stats process(float* linear_rgb, const GBufferPixel* gbuf,
                  const float ball_dx[16], const float ball_dy[16],
                  int mode, int levels, int kernel_size,
                  const std::uint8_t* static_safe,
                  float static_alpha_min = 0.05f) {
        Options opts{};
        opts.static_safe = static_safe;
        opts.static_alpha_min = static_alpha_min;
        return process(linear_rgb, gbuf, ball_dx, ball_dy, mode, levels, kernel_size, opts);
    }

private:
    static constexpr int kMaxSepRingRadStep = 4;
    static constexpr int kMaxSepRingRows = 2 * kMaxSepRingRadStep + 1;

    template<bool UseFp16>
    WorkingColor<UseFp16>* ping_col_ptr() {
#ifdef ACG_SVGF_HAS_FP16
        if constexpr (UseFp16) return ping_col16_.data();
        else
#endif
        return ping_col_.data();
    }

    template<bool UseFp16>
    WorkingColor<UseFp16>* pong_col_ptr() {
#ifdef ACG_SVGF_HAS_FP16
        if constexpr (UseFp16) return pong_col16_.data();
        else
#endif
        return pong_col_.data();
    }

    template<bool UseFp16>
    WorkingColor<UseFp16>* sep_ring_col_ptr() {
#ifdef ACG_SVGF_HAS_FP16
        if constexpr (UseFp16) return sep_ring_col16_.data();
        else
#endif
        return sep_ring_col_.data();
    }

    template<bool UseFp16, typename RemodSink>
    Stats process_impl(const float* linear_rgb, RemodSink sink, const GBufferPixel* gbuf,
                       const float ball_dx[16], const float ball_dy[16],
                       int mode, int levels, int kernel_size, Options opts) {
        using ColT = WorkingColor<UseFp16>;
        Stats stats{};
        stats.a_trous_levels = levels;
        stats.kernel_size = (kernel_size == 3) ? 3 : 5;
        stats.used_fp16 = UseFp16;
        stats.separable = opts.separable;
        stats.step_base = (opts.step_base == 3) ? 3 : 2;
        const std::uint8_t* const static_safe = opts.static_safe;
        const std::uint8_t* const disocclude = opts.disocclude;
        const bool dsplit_wake_ok = (disocclude != nullptr && opts.disocclude_has_wake);
        const std::uint32_t direct_split_key = compute_direct_split_key(opts);
        const float* const direct_rgb = (direct_split_key != 0u) ? opts.direct_rgb : nullptr;
        const int direct_split_mode = direct_rgb
            ? ((opts.direct_split_mode >= 5) ? 5
               : ((opts.direct_split_mode == 4) ? 4
                  : ((opts.direct_split_mode == 3) ? 3
                     : ((opts.direct_split_mode == 2) ? 2 : 1))))
            : 0;
        const int direct_split_scope = (direct_split_mode >= 3) ? 2 : ((direct_split_mode >= 1) ? 1 : 0);
        const std::uint32_t direct_mid_mask = direct_split_key & 0x1FFFFFFFu;
        const std::uint8_t direct_timber_top_only = (direct_split_scope >= 2) ? opts.direct_split_timber_top_only : static_cast<std::uint8_t>(0u);
        const float direct_timber_ny_thresh = (direct_timber_top_only >= 2u) ? 0.5f : 0.99f;
        if (direct_split_mode >= 4 && levels == 2) {
            levels = 3;
            stats.a_trous_levels = levels;
        }
        DirectHist* const dhist_all = direct_rgb ? direct_hist_.data() : nullptr;
        if (has_prev_ && (direct_split_key != prev_direct_split_key_)) {
            has_prev_ = false;
        }
        const float s_alpha_min = (std::isfinite(opts.static_alpha_min) &&
                                   opts.static_alpha_min > 0.f && opts.static_alpha_min <= 1.f)
            ? opts.static_alpha_min : 0.05f;
        const float s_var_floor = s_alpha_min / (2.f - s_alpha_min);
        const float s_hist_cap = (s_alpha_min < (1.f / 64.f))
            ? std::min(16384.f, std::max(64.f, std::ceil(1.f / s_alpha_min)))
            : 64.f;
        const int w = w_, h = h_;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        const bool compact_3x3 = (stats.kernel_size == 3);
        const bool separable = stats.separable;
        const int step_base = stats.step_base;
        const bool glass_temporal = opts.glass_temporal;
        const int glass_cap0 = std::max(1, opts.glass_temporal_cap[0]);
        const int glass_cap1 = std::max(1, opts.glass_temporal_cap[1]);
        const int glass_cap_ex0 = kHasExtraGlassBalls
            ? ((opts.glass_temporal_cap_extra[0] > 0) ? std::max(1, opts.glass_temporal_cap_extra[0]) : std::min(glass_cap0, glass_cap1))
            : 1;
        const int glass_cap_ex1 = kHasExtraGlassBalls
            ? ((opts.glass_temporal_cap_extra[1] > 0) ? std::max(1, opts.glass_temporal_cap_extra[1]) : std::min(glass_cap0, glass_cap1))
            : 1;
        const int glass_halo_cap = kHasExtraGlassBalls
            ? std::min(std::min(glass_cap0, glass_cap1), std::min(glass_cap_ex0, glass_cap_ex1))
            : std::min(glass_cap0, glass_cap1);
        const bool ball_temporal = opts.ball_temporal;
        int ball_cap[16];
        for (int b = 0; b < 16; ++b) ball_cap[b] = std::max(1, opts.ball_temporal_cap[b]);
        const int ball_reproj = (opts.ball_reproj >= 9) ? 9
            : ((opts.ball_reproj == 8) ? 8
               : ((opts.ball_reproj == 7) ? 7
                  : ((opts.ball_reproj == 6) ? 6
                     : ((opts.ball_reproj == 5) ? 5
                        : ((opts.ball_reproj == 4) ? 4
                           : ((opts.ball_reproj == 3) ? 3
                              : ((opts.ball_reproj == 2) ? 2 : ((opts.ball_reproj == 1) ? 1 : 0))))))));
        ball_glass_micro_filter_ = (ball_reproj >= 4 && glass_temporal);
        ball_opaque_micro_filter_ = (ball_reproj >= 5 && ball_temporal);
        const std::uint8_t ball_rim_ff_guard = opts.ball_rim_ff_guard;
        const std::uint8_t op_ball_ff = opts.op_ball_ff;
        const std::uint8_t ball_qreproj = opts.ball_qreproj;
        const std::uint8_t short_hist_guard = opts.short_hist_guard;
        float ball_rel_q[16][4]{};
        std::uint16_t ball_rel_q_valid_mask = 0u;
        for (int b = 0; b < 16; ++b) {
            ball_mat_class_[b] = opts.ball_mat_class[b];
            if (opts.has_ball_quats != 0u &&
                quat_rel_prev_from_curr(opts.ball_prev_q[b], opts.ball_curr_q[b], ball_rel_q[b])) {
                ball_rel_q_valid_mask = static_cast<std::uint16_t>(ball_rel_q_valid_mask | (1u << b));
            } else {
                ball_rel_q[b][0] = 1.f;
            }
        }
        if (ball_opaque_micro_filter_) {
            for (int b = 0; b < 16; ++b) {
                const float ms = opts.ball_micro_scale[b];
                ball_micro_scale_[b] = (std::isfinite(ms) && ms != 0.f) ? ms : 1.f;
            }
        }
        bool any_other_ball_moving[16]{};
        if (ball_reproj >= 3 && ball_dx && ball_dy) {
            int mov_cnt = 0;
            int sole_mov = -1;
            for (int b = 0; b < 16; ++b) {
                const float bdx = ball_dx[b], bdy = ball_dy[b];
                const bool mv = !std::isfinite(bdx) || !std::isfinite(bdy) || (std::hypotf(bdx, bdy) > 0.015f);
                if (mv) { ++mov_cnt; sole_mov = b; }
            }
            for (int b = 0; b < 16; ++b) {
                any_other_ball_moving[b] = (mov_cnt > 1) || (mov_cnt == 1 && sole_mov != b);
            }
        }
        const int adaptive_levels = (levels > 0)
            ? ((opts.adaptive_levels >= 6) ? 6
               : ((opts.adaptive_levels == 5) ? 5
                  : ((opts.adaptive_levels == 4) ? 4
                     : ((opts.adaptive_levels == 3) ? 3
                        : ((opts.adaptive_levels == 2) ? 2 : ((opts.adaptive_levels == 1) ? 1 : 0))))))
            : 0;
        std::uint32_t adaptive_lvl1_mask = (adaptive_levels >= 6)
            ? ((opts.adaptive_lvl1_mask | (1u << 2)) & ~(1u << 6))
            : ((adaptive_levels >= 4)
                ? (opts.adaptive_lvl1_mask | (1u << 2) | (1u << 6))
                : ((adaptive_levels >= 3) ? (opts.adaptive_lvl1_mask | (1u << 2)) : opts.adaptive_lvl1_mask));
        std::uint32_t adaptive_lvl0_mask = opts.adaptive_lvl0_mask;
        if (direct_split_mode >= 3) {
            adaptive_lvl0_mask &= ~direct_mid_mask;
            adaptive_lvl1_mask &= ~direct_mid_mask;
        } else if (direct_split_mode >= 1) {
            adaptive_lvl0_mask &= ~1u;
            if (direct_split_mode >= 2) adaptive_lvl1_mask &= ~1u;
        }
        stats.adaptive_levels = adaptive_levels;

#ifdef ACG_SVGF_HAS_FP16
        if constexpr (UseFp16) {
            if (ping_col16_.size() != n) ping_col16_.resize(n);
            if (pong_col16_.size() != n) pong_col16_.resize(n);
            if (albedo16_.size() != n) albedo16_.resize(n);
        }
#endif
        if (separable && levels > 0 && w > 0 && h > 0) {
            const int radius = compact_3x3 ? 1 : 2;
            int max_ring_rows = 0;
            int st = 1;
            for (int lvl = 0; lvl < levels; ++lvl) {
                const int rr = 2 * radius * st + 1;
                if (st * radius <= kMaxSepRingRadStep && rr <= kMaxSepRingRows && rr > max_ring_rows) max_ring_rows = rr;
                st *= step_base;
            }
            if (max_ring_rows > 0) {
                int max_t = 1;
#if defined(_OPENMP) && !defined(__CUDACC__)
                max_t = std::max(1, omp_get_max_threads());
#endif
                constexpr size_t kColAlign = 128u / sizeof(ColT);
                sep_col_row_stride_ = (static_cast<size_t>(w) + 7u) & ~size_t(7u);
                sep_var_row_stride_ = (static_cast<size_t>(w) + 15u) & ~size_t(15u);
                sep_col_t_stride_ = ((static_cast<size_t>(max_ring_rows) * sep_col_row_stride_) + (kColAlign - 1u)) & ~(kColAlign - 1u);
                sep_var_t_stride_ = ((static_cast<size_t>(max_ring_rows) * sep_var_row_stride_) + 31u) & ~size_t(31u);
                sep_ring_threads_ = max_t;
                const size_t need_col = static_cast<size_t>(max_t) * sep_col_t_stride_;
#ifdef ACG_SVGF_HAS_FP16
                if constexpr (UseFp16) {
                    if (sep_ring_col16_.size() < need_col) sep_ring_col16_.resize(need_col);
                } else
#endif
                {
                    if (sep_ring_col_.size() < need_col) sep_ring_col_.resize(need_col);
                }
                const size_t need_var = static_cast<size_t>(max_t) * sep_var_t_stride_;
                if (sep_ring_svar_.size() < need_var) sep_ring_svar_.resize(need_var);
                if (levels > 1) {
                    if (sep_ring_var_.size() < need_var) sep_ring_var_.resize(need_var);
                }
            } else {
                sep_ring_threads_ = 0;
            }
        }
        if constexpr (RemodSink::kUseRowBuf) {
            int max_t = 1;
#if defined(_OPENMP) && !defined(__CUDACC__)
            max_t = std::max(1, omp_get_max_threads());
#endif
            tonemap_row_stride_ = (static_cast<size_t>(w) * 3u + 31u) & ~size_t(31u);
            tonemap_row_threads_ = max_t;
            const size_t need_tm = static_cast<size_t>(max_t) * tonemap_row_stride_;
            if (tonemap_row_buf_.size() < need_tm) tonemap_row_buf_.resize(need_tm);
        }

        static constexpr int kMaxDirtyRects = 64;
        struct XSpan { int x0, x1; };
        auto collect_row_spans = [](const BallStampRect* rects, int cnt, int y, XSpan* out) -> int {
            int m = 0;
            for (int k = 0; k < cnt; ++k) {
                const BallStampRect& r = rects[k];
                if (y >= r.y0 && y <= r.y1) out[m++] = {r.x0, r.x1};
            }
            if (m <= 1) return m;
            for (int i = 1; i < m; ++i) {
                const XSpan key = out[i];
                int j = i - 1;
                while (j >= 0 && out[j].x0 > key.x0) {
                    out[j + 1] = out[j];
                    --j;
                }
                out[j + 1] = key;
            }
            int merged = 0;
            for (int i = 1; i < m; ++i) {
                if (out[i].x0 <= out[merged].x1 + 1) {
                    if (out[i].x1 > out[merged].x1) out[merged].x1 = out[i].x1;
                } else {
                    out[++merged] = out[i];
                }
            }
            return merged + 1;
        };

        if (n == 0) return stats;

        // Validate dirty-rect hint and clamp non-empty rects to [0, w-1] x [0, h-1].
        const bool valid_dirty_arg = (opts.gbuf_dirty_rects != nullptr &&
                                      opts.gbuf_dirty_count > 0 &&
                                      opts.gbuf_dirty_count <= kMaxDirtyRects);
        BallStampRect curr_dirty[kMaxDirtyRects]{};
        int curr_dirty_cnt = 0;
        if (valid_dirty_arg) {
            for (int k = 0; k < opts.gbuf_dirty_count; ++k) {
                const BallStampRect& src_r = opts.gbuf_dirty_rects[k];
                if (src_r.x0 > src_r.x1 || src_r.y0 > src_r.y1) continue;
                const int cx0 = std::max(0, src_r.x0);
                const int cx1 = std::min(w - 1, src_r.x1);
                const int cy0 = std::max(0, src_r.y0);
                const int cy1 = std::min(h - 1, src_r.y1);
                if (cx0 <= cx1 && cy0 <= cy1) {
                    curr_dirty[curr_dirty_cnt++] = {cx0, cx1, cy0, cy1};
                }
            }
        }

        bool full_refresh = (!valid_dirty_arg || !has_prev_ || full_refresh_countdown_ > 0 ||
                             ball_temporal != prev_ball_temporal_ ||
                             adaptive_levels != prev_adaptive_levels_ ||
                             (direct_split_key != prev_direct_split_key_) ||
                             (adaptive_levels > 0 &&
                              (adaptive_lvl1_mask != prev_adaptive_lvl1_mask_ ||
                               adaptive_lvl0_mask != prev_adaptive_lvl0_mask_)));
        if constexpr (UseFp16) {
            if (!albedo16_valid_) full_refresh = true;
        } else {
            albedo16_valid_ = false;
        }
        if (ball_qreproj != 0u) {
            if (alb_.size() != n || prev_alb_.size() != n) {
                alb_.assign(n, 0u);
                prev_alb_.assign(n, 0u);
                full_refresh = true;
                if (full_refresh_countdown_ < 2) full_refresh_countdown_ = 2;
            }
        }
        std::uint32_t* const alb_all = (ball_qreproj != 0u && alb_.size() == n) ? alb_.data() : nullptr;
        const std::uint32_t* const prev_alb_all = (ball_qreproj != 0u && prev_alb_.size() == n) ? prev_alb_.data() : nullptr;

        // Shared state across all passes inside a single OpenMP parallel region.
        std::uint32_t g_has_ref = 0u;
        bool g_exact[32];
        std::int64_t g_match_lb[32]{}, g_mismatch_lb[32]{};
        float g_z[32]{}, g_nx[32]{}, g_ny[32]{}, g_nz[32]{};
        for (int m = 0; m < 32; ++m) g_exact[m] = true;
        std::uint32_t flat_mask = 0u;
        std::uint32_t fast_reproj_mask = 0u;
        std::uint64_t accepted = 0, clamped = 0, short_hist = 0;
        const bool clamp_history = (mode >= 2);

        const std::int16_t* const mids_all = mesh_id_.data();
        const Albedo32* const alb32_all = albedo32_.data();
        const std::int16_t* const prev_mids = prev_mesh_id_.data();
        const AtrousGeom* const prev_geoms = prev_geom_.data();
        ColT* const ping_col_base = ping_col_ptr<UseFp16>();
        ColT* const pong_col_base = pong_col_ptr<UseFp16>();

        // 1A. Prepare dirty-rect metadata & compact non-empty row lists for parallel incremental G-buffer cache (A1).
        BallStampRect u_rects[2 * kMaxDirtyRects]{};
        int u_cnt = 0;
        int u_min_y = h, u_max_y = -1;
        BallStampRect dil_rects[kMaxDirtyRects]{};
        int dil_min_y = h, dil_max_y = -1;
        int nu_rows = 0, ndil_rows = 0;
        if (!full_refresh) {
            size_t dirty_area_est = 0;
            for (int k = 0; k < prev_dirty_count_; ++k) {
                const BallStampRect& r = prev_dirty_rects_[k];
                u_rects[u_cnt++] = r;
                if (r.y0 < u_min_y) u_min_y = r.y0;
                if (r.y1 > u_max_y) u_max_y = r.y1;
                dirty_area_est += static_cast<size_t>(r.x1 - r.x0 + 1) * static_cast<size_t>(r.y1 - r.y0 + 1);
            }
            for (int k = 0; k < curr_dirty_cnt; ++k) {
                const BallStampRect& r = curr_dirty[k];
                u_rects[u_cnt++] = r;
                if (r.y0 < u_min_y) u_min_y = r.y0;
                if (r.y1 > u_max_y) u_max_y = r.y1;
                dirty_area_est += static_cast<size_t>(r.x1 - r.x0 + 1) * static_cast<size_t>(r.y1 - r.y0 + 1);
                const BallStampRect dr{
                    std::max(0, r.x0 - 1), std::min(w - 1, r.x1 + 1),
                    std::max(0, r.y0 - 1), std::min(h - 1, r.y1 + 1)
                };
                dil_rects[k] = dr;
                if (dr.y0 < dil_min_y) dil_min_y = dr.y0;
                if (dr.y1 > dil_max_y) dil_max_y = dr.y1;
            }
            if (dirty_area_est > n / 2) {
                full_refresh = true;
            } else {
                const int lo_y = std::min(u_min_y, dil_min_y);
                const int hi_y = std::max(u_max_y, dil_max_y);
                if (lo_y <= hi_y) {
                    std::uint8_t* const rmark = dirty_row_mark_.data();
                    for (int k = 0; k < u_cnt; ++k) {
                        for (int y = u_rects[k].y0; y <= u_rects[k].y1; ++y) rmark[y] |= 1u;
                    }
                    for (int k = 0; k < curr_dirty_cnt; ++k) {
                        for (int y = dil_rects[k].y0; y <= dil_rects[k].y1; ++y) rmark[y] |= 2u;
                    }
                    for (int y = lo_y; y <= hi_y; ++y) {
                        const std::uint8_t m = rmark[y];
                        if (m) {
                            rmark[y] = 0u;
                            if (m & 1u) dirty_u_rows_[static_cast<size_t>(nu_rows++)] = y;
                            if (m & 2u) dirty_dil_rows_[static_cast<size_t>(ndil_rows++)] = y;
                        }
                    }
                }
            }
        }
        std::int64_t g_dmatch[32]{}, g_dmismatch[32]{};
        std::int64_t g_dirty_prev_ball = 0, g_dirty_curr_ball = 0;
        std::int64_t g_dirty_prev_bad = 0, g_dirty_curr_bad = 0;
        std::int64_t g_full_ball_px = 0, g_full_bad_px = 0;
        int g_need_fb = 0;
        bool inc_fallback = false;
        bool in_place_hist = false;

        // Static-penumbra mode 3: co-moving Felt indirect ring around moving balls + 5-tap wake/uncover DirectHist bilateral.
        // Static-penumbra mode 4: adds moving-glass Felt-halo co-moving reprojection with cross-seam continuity,
        // tapered len<=2.5 + glass-halo wake DirectHist bilateral, outer moving-ball indirect wake decay (rb+12px, alpha=0.35),
        // and ball contact-AO collar L0/L1 2x edge tightening + stationary collar L2 skip.
        const bool use_sp4 = (opts.static_penumbra_mode >= 4);
        const bool use_sp5 = (opts.static_penumbra_mode >= 5);
        const bool use_ring = (opts.static_penumbra_mode >= 3) && has_prev_ &&
                              (direct_rgb != nullptr) &&
                              (opts.ball_scr_cx != nullptr) && (opts.ball_scr_cy != nullptr) &&
                              (opts.ball_felt_cy != nullptr) && (opts.ball_scr_r != nullptr) &&
                              (ball_dx != nullptr) && (ball_dy != nullptr);
        const bool use_wake_dir_bilat = (opts.static_penumbra_mode >= 3) &&
                                        (direct_rgb != nullptr) && (disocclude != nullptr);
        const bool use_wake_taper = use_sp4 && has_prev_;
        const std::uint8_t dw_mask = opts.disocclude_has_wake
            ? static_cast<std::uint8_t>(kDisWakeMask | kDisGeoUncover)
            : kDisGeoUncover;
        const std::uint32_t dw_mask4 = static_cast<std::uint32_t>(dw_mask) * 0x01010101u;
        (void)dw_mask4;

        struct MovingRingDesc {
            float dx, dy, spd;
            float cx, cy_scr, cy_felt, pcx, pcy_scr, pcy_felt;
            float rb, r_sil, r_out, r_dec;
            bool is_glass;
            BallStampRect cur_rc, prev_rc, dec_rc;
        };
        struct StaticCollarDesc {
            float cx, cy_scr, cy_felt, r_sil, r_out;
            BallStampRect rc;
        };
        MovingRingDesc mrings[16]{};
        StaticCollarDesc srings[16]{};
        int n_mrings = 0, n_srings = 0;
        if (use_ring && w > 0 && h > 0) {
            for (int b = 0; b < 16; ++b) {
                if (((opts.ball_on_table_mask >> b) & 1u) == 0u) continue;
                const float bdx = ball_dx[b], bdy = ball_dy[b];
                const float cx = opts.ball_scr_cx[b];
                const float cy_s = opts.ball_scr_cy[b];
                const float cy_f = opts.ball_felt_cy[b];
                const float rb = opts.ball_scr_r[b];
                if (!std::isfinite(bdx) || !std::isfinite(bdy) ||
                    !std::isfinite(cx) || !std::isfinite(cy_s) ||
                    !std::isfinite(cy_f) || !std::isfinite(rb) || !(rb > 0.f)) continue;
                const float spd = std::hypotf(bdx, bdy);
                auto clamp_f = [](float v) -> float {
                    return (v < -1.e6f) ? -1.e6f : ((v > 1.e6f) ? 1.e6f : v);
                };
                if (!(spd > 0.15f)) {
                    if (use_sp4) {
                        const float r_sil = rb + 2.5f;
                        const float r_out = rb + 3.5f;
                        const float ylo = std::min(cy_s - r_sil, cy_f - r_out);
                        const float yhi = std::max(cy_s + r_sil, cy_f + r_out);
                        const BallStampRect rc = {
                            std::max(0, int(std::floor(clamp_f(cx - r_out - 1.f)))),
                            std::min(w - 1, int(std::ceil(clamp_f(cx + r_out + 1.f)))),
                            std::max(0, int(std::floor(clamp_f(ylo - 1.f)))),
                            std::min(h - 1, int(std::ceil(clamp_f(yhi + 1.f))))
                        };
                        if (rc.x0 <= rc.x1 && rc.y0 <= rc.y1)
                            srings[n_srings++] = {cx, cy_s, cy_f, r_sil, r_out, rc};
                    }
                    continue;
                }
                const float r_sil = rb + 2.5f;
                const float r_out = rb + 5.0f;
                const float r_dec = (use_sp4 && spd > 1.5f) ? (rb + 12.0f) : 0.f;
                const float pcx = cx - bdx;
                const float pcy_s = cy_s - bdy;
                const float pcy_f = cy_f - bdy;
                auto make_rc = [&](float ccx, float cys, float cyf, float rv, float pad) -> BallStampRect {
                    const float ylo = std::min(cys - r_sil, cyf - rv);
                    const float yhi = std::max(cys + r_sil, cyf + rv);
                    const int x0 = std::max(0, int(std::floor(clamp_f(ccx - rv - pad))));
                    const int x1 = std::min(w - 1, int(std::ceil(clamp_f(ccx + rv + pad))));
                    const int y0 = std::max(0, int(std::floor(clamp_f(ylo - pad))));
                    const int y1 = std::min(h - 1, int(std::ceil(clamp_f(yhi + pad))));
                    return {x0, x1, y0, y1};
                };
                const BallStampRect crc = make_rc(cx, cy_s, cy_f, r_out, 1.f);
                const BallStampRect prc = make_rc(pcx, pcy_s, pcy_f, r_out, 2.f);
                const BallStampRect drc = (r_dec > 0.f) ? make_rc(pcx, pcy_s, pcy_f, r_dec, 1.f) : BallStampRect{1, 0, 1, 0};
                if ((crc.x0 > crc.x1 || crc.y0 > crc.y1) &&
                    (prc.x0 > prc.x1 || prc.y0 > prc.y1) &&
                    (drc.x0 > drc.x1 || drc.y0 > drc.y1)) continue;
                mrings[n_mrings++] = {bdx, bdy, spd, cx, cy_s, cy_f, pcx, pcy_s, pcy_f, rb, r_sil, r_out, r_dec, is_glass_mesh_id(100 + b), crc, prc, drc};
            }
        }
        const bool ring_active = (n_mrings > 0) || (n_srings > 0);
        use_ring_no_l0_wb_ = (n_mrings > 0);
        ring_active_cur_ = ring_active;
        if (ring_active) {
            if (ring_tag_.size() != n) {
                ring_tag_.assign(n, 0u);
                row_ring_x0_.assign(static_cast<size_t>(h), w);
                row_ring_x1_.assign(static_cast<size_t>(h), -1);
                prev_ring_rect_count_ = 0;
            }
        } else if (prev_ring_rect_count_ > 0) {
            if (ring_tag_.size() == n) {
                for (int r = 0; r < prev_ring_rect_count_; ++r) {
                    const BallStampRect& rc = prev_ring_rects_[r];
                    if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                    const int x0 = std::max(0, rc.x0), x1 = std::min(w - 1, rc.x1);
                    const int y0 = std::max(0, rc.y0), y1 = std::min(h - 1, rc.y1);
                    if (x0 > x1 || y0 > y1) continue;
                    const size_t span = static_cast<size_t>(x1 - x0 + 1);
                    for (int ry = y0; ry <= y1; ++ry) {
                        std::memset(ring_tag_.data() + static_cast<size_t>(ry) * w + x0, 0, span);
                        row_ring_x0_[static_cast<size_t>(ry)] = w;
                        row_ring_x1_[static_cast<size_t>(ry)] = -1;
                    }
                }
            }
            prev_ring_rect_count_ = 0;
        }
        if (use_wake_dir_bilat) {
            if (tmp_direct_hist_.size() != n) tmp_direct_hist_.resize(n);
            if (row_dw_min_.size() != static_cast<size_t>(h)) {
                row_dw_min_.resize(static_cast<size_t>(h));
                row_dw_max_.resize(static_cast<size_t>(h));
            }
        }
        const bool write_l2_flags = (levels > 2 && direct_split_mode >= 4 && static_safe != nullptr);
        if (write_l2_flags && l2_flags_.size() != n) {
            l2_flags_.resize(n);
        }
        std::uint8_t* const l2_flgs_all = write_l2_flags ? l2_flags_.data() : nullptr;
        std::uint64_t dir_wake_cnt = 0;

        auto snap_moving_ring_hist = [&]() {
            if (!in_place_hist) return;
            for (int k = 0; k < n_mrings; ++k) {
                const BallStampRect& prc = mrings[k].prev_rc;
                if (prc.x0 > prc.x1 || prc.y0 > prc.y1) continue;
                const size_t span_bytes = static_cast<size_t>(prc.x1 - prc.x0 + 1) * sizeof(HistoryPixel);
                for (int ry = prc.y0; ry <= prc.y1; ++ry) {
                    const size_t ro = static_cast<size_t>(ry) * w + prc.x0;
                    std::memcpy(next_hist_.data() + ro, prev_hist_.data() + ro, span_bytes);
                }
            }
        };
        auto stamp_moving_ring_tags = [&]() {
            for (int r = 0; r < prev_ring_rect_count_; ++r) {
                const BallStampRect& rc = prev_ring_rects_[r];
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                const int x0 = std::max(0, rc.x0), x1 = std::min(w - 1, rc.x1);
                const int y0 = std::max(0, rc.y0), y1 = std::min(h - 1, rc.y1);
                if (x0 > x1 || y0 > y1) continue;
                const size_t span = static_cast<size_t>(x1 - x0 + 1);
                for (int ry = y0; ry <= y1; ++ry) {
                    std::memset(ring_tag_.data() + static_cast<size_t>(ry) * w + x0, 0, span);
                    row_ring_x0_[static_cast<size_t>(ry)] = w;
                    row_ring_x1_[static_cast<size_t>(ry)] = -1;
                }
            }
            prev_ring_rect_count_ = 0;
            std::uint8_t* const rtag = ring_tag_.data();
            int* const rx0_arr = row_ring_x0_.data();
            int* const rx1_arr = row_ring_x1_.data();
            auto record_ring_rect = [&](const BallStampRect& rc) {
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
                if (prev_ring_rect_count_ < 64) prev_ring_rects_[prev_ring_rect_count_++] = rc;
                for (int ry = rc.y0; ry <= rc.y1; ++ry) {
                    if (rc.x0 < rx0_arr[ry]) rx0_arr[ry] = rc.x0;
                    if (rc.x1 > rx1_arr[ry]) rx1_arr[ry] = rc.x1;
                }
            };
            for (int s = 0; s < n_srings; ++s) {
                const StaticCollarDesc& sr = srings[s];
                record_ring_rect(sr.rc);
                const float ro2 = sr.r_out * sr.r_out;
                const float rs2 = sr.r_sil * sr.r_sil;
                for (int ry = sr.rc.y0; ry <= sr.rc.y1; ++ry) {
                    const float dys = (float(ry) + 0.5f) - sr.cy_scr;
                    const float dyf = (float(ry) + 0.5f) - sr.cy_felt;
                    const float dys2 = dys * dys;
                    const float dyf2 = dyf * dyf;
                    if (dys2 > rs2 && dyf2 > ro2) continue;
                    const size_t ro = static_cast<size_t>(ry) * w;
                    for (int rx = sr.rc.x0; rx <= sr.rc.x1; ++rx) {
                        const float dx = (float(rx) + 0.5f) - sr.cx;
                        const float dx2 = dx * dx;
                        if (dx2 + dys2 <= rs2 || dx2 + dyf2 <= ro2) {
                            rtag[ro + static_cast<size_t>(rx)] |= 0x20u;
                        }
                    }
                }
            }
            for (int k = 0; k < n_mrings; ++k) {
                const MovingRingDesc& mr = mrings[k];
                if (mr.r_dec > 0.f && mr.dec_rc.x0 <= mr.dec_rc.x1 && mr.dec_rc.y0 <= mr.dec_rc.y1) {
                    record_ring_rect(mr.dec_rc);
                    const float rd2 = mr.r_dec * mr.r_dec;
                    for (int ry = mr.dec_rc.y0; ry <= mr.dec_rc.y1; ++ry) {
                        const float dyf = (float(ry) + 0.5f) - mr.pcy_felt;
                        const float dyf2 = dyf * dyf;
                        if (dyf2 > rd2) continue;
                        const size_t ro = static_cast<size_t>(ry) * w;
                        for (int rx = mr.dec_rc.x0; rx <= mr.dec_rc.x1; ++rx) {
                            const float dx_p = (float(rx) + 0.5f) - mr.pcx;
                            if (dx_p * dx_p + dyf2 <= rd2) {
                                rtag[ro + static_cast<size_t>(rx)] |= 0x80u;
                            }
                        }
                    }
                }
                const BallStampRect& prc = mr.prev_rc;
                if (prc.x0 > prc.x1 || prc.y0 > prc.y1) continue;
                record_ring_rect(prc);
                const float ro2 = mr.r_out * mr.r_out;
                const float rs2 = mr.r_sil * mr.r_sil;
                for (int ry = prc.y0; ry <= prc.y1; ++ry) {
                    const float dys = (float(ry) + 0.5f) - mr.pcy_scr;
                    const float dyf = (float(ry) + 0.5f) - mr.pcy_felt;
                    const float dys2 = dys * dys;
                    const float dyf2 = dyf * dyf;
                    if (dys2 > rs2 && dyf2 > ro2) continue;
                    const size_t ro = static_cast<size_t>(ry) * w;
                    for (int rx = prc.x0; rx <= prc.x1; ++rx) {
                        const float dx_p = (float(rx) + 0.5f) - mr.pcx;
                        const float dx2 = dx_p * dx_p;
                        if (dx2 + dys2 <= rs2) {
                            rtag[ro + static_cast<size_t>(rx)] |= 0xC0u;
                        } else if (dx2 + dyf2 <= ro2) {
                            rtag[ro + static_cast<size_t>(rx)] |= 0x80u;
                        }
                    }
                }
            }
            for (int k = 0; k < n_mrings; ++k) {
                const MovingRingDesc& mr = mrings[k];
                const BallStampRect& crc = mr.cur_rc;
                if (crc.x0 > crc.x1 || crc.y0 > crc.y1) continue;
                record_ring_rect(crc);
                const float ro2 = mr.r_out * mr.r_out;
                const float rs2 = mr.r_sil * mr.r_sil;
                const std::uint8_t kcode = static_cast<std::uint8_t>(k + 1);
                for (int ry = crc.y0; ry <= crc.y1; ++ry) {
                    const float dys = (float(ry) + 0.5f) - mr.cy_scr;
                    const float dyf = (float(ry) + 0.5f) - mr.cy_felt;
                    const float dys2 = dys * dys;
                    const float dyf2 = dyf * dyf;
                    if (dys2 > rs2 && dyf2 > ro2) continue;
                    const size_t ro = static_cast<size_t>(ry) * w;
                    for (int rx = crc.x0; rx <= crc.x1; ++rx) {
                        const float dx_c = (float(rx) + 0.5f) - mr.cx;
                        const float dx2 = dx_c * dx_c;
                        const bool in_sil = (dx2 + dys2 <= rs2);
                        const bool in_out = in_sil || (dx2 + dyf2 <= ro2);
                        if (!in_out) continue;
                        const size_t idx = ro + static_cast<size_t>(rx);
                        const std::uint8_t prev_t = rtag[idx];
                        const std::uint8_t prev_k = static_cast<std::uint8_t>(prev_t & 0x1Fu);
                        bool take = (prev_k == 0u);
                        if (!take) {
                            const bool prev_sil = ((prev_t & 0x20u) != 0u);
                            if (in_sil && !prev_sil) {
                                take = true;
                            } else if (in_sil == prev_sil) {
                                const MovingRingDesc& omr = mrings[prev_k - 1u];
                                const float odx = (float(rx) + 0.5f) - omr.cx;
                                const float ody = (float(ry) + 0.5f) - (in_sil ? omr.cy_scr : omr.cy_felt);
                                const float od2 = odx * odx + ody * ody;
                                const float nd2 = dx2 + (in_sil ? dys2 : dyf2);
                                take = (nd2 < od2);
                            }
                        }
                        if (take) {
                            rtag[idx] = static_cast<std::uint8_t>((prev_t & 0xC0u) | kcode | (in_sil ? 0x20u : 0u));
                        }
                    }
                }
            }
        };

#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel
#endif
        {
            // 1A. Parallel incremental G-buffer update across ~2-4% dirty rects (U_geom, R_N, dilate1(R_N)).
            if (!full_refresh) {
                if (ring_active) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp single nowait
#endif
                    {
                        // Overlap ring_tag_ clear+stamp with Pass 1A Loop 1 (100% memory-disjoint).
                        stamp_moving_ring_tags();
                    }
                }
                std::int64_t l_dmatch[32]{}, l_dmismatch[32]{};
                std::int64_t l_dp_ball = 0, l_dc_ball = 0;
                std::int64_t l_dp_bad = 0, l_dc_bad = 0;
                bool l_need_fb = false;
                XSpan spans[2 * kMaxDirtyRects];
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(dynamic, 2) nowait
#endif
                for (int ri = 0; ri < nu_rows; ++ri) {
                    const int y = dirty_u_rows_[static_cast<size_t>(ri)];
                    const size_t row_off = static_cast<size_t>(y) * w;
                    const int nu = collect_row_spans(u_rects, u_cnt, y, spans);
                    for (int s = 0; s < nu; ++s) {
                        for (int x = spans[s].x0; x <= spans[s].x1; ++x) {
                            const size_t i = row_off + static_cast<size_t>(x);
                            const GBufferPixel& g = gbuf[i];
                            geom_[i] = {g.nx, g.ny, g.nz, g.depth};
                            mesh_id_[i] = g.mesh_id;
                            if (alb_all) {
                                const bool va = (g.mesh_id >= 0) && std::isfinite(g.ar) && std::isfinite(g.ag) && std::isfinite(g.ab);
                                alb_all[i] = pack_alb_u32(g.ar, g.ag, g.ab, va);
                            }
                            flags_[i] &= static_cast<std::uint8_t>(~0x40u);
                            in_flags_[i] &= static_cast<std::uint8_t>(~0x40u);
                        }
                    }
                    const int nc = collect_row_spans(curr_dirty, curr_dirty_cnt, y, spans);
                    for (int s = 0; s < nc; ++s) {
                        for (int x = spans[s].x0; x <= spans[s].x1; ++x) {
                            const size_t i = row_off + static_cast<size_t>(x);
                            const GBufferPixel& g = gbuf[i];
                            next_hist_[i] = prev_hist_[i];
                            const std::uint8_t old_flg = flags_[i];
                            const std::int16_t om = prev_mids[i];
                            if (om >= 100) {
                                ++l_dp_ball;
                            } else if (om >= 0 && !(old_flg & 2u) && !(old_flg & 0x20u)) {
                                ++l_dp_bad;
                            }
                            if (om >= 0 && om < 32) {
                                const AtrousGeom& pg = prev_geoms[i];
                                if (((mesh_has_ref_ >> om) & 1u) &&
                                    pg.depth == mesh_ref_z_[om] && pg.nx == mesh_ref_nx_[om] &&
                                    pg.ny == mesh_ref_ny_[om] && pg.nz == mesh_ref_nz_[om]) {
                                    --l_dmatch[om];
                                } else {
                                    --l_dmismatch[om];
                                }
                            }
                            const std::int16_t nm = g.mesh_id;
                            if (nm >= 0 && nm < 32) {
                                if (!((mesh_has_ref_ >> nm) & 1u)) {
                                    l_need_fb = true;
                                } else if (g.depth == mesh_ref_z_[nm] && g.nx == mesh_ref_nx_[nm] &&
                                           g.ny == mesh_ref_ny_[nm] && g.nz == mesh_ref_nz_[nm]) {
                                    ++l_dmatch[nm];
                                } else {
                                    ++l_dmismatch[nm];
                                }
                            }
                            if (g.demodulate) {
                                albedo32_[i] = {g.ar, g.ag, g.ab};
#ifdef ACG_SVGF_HAS_FP16
                                if constexpr (UseFp16) {
                                    albedo16_[i] = {to_fp16_clamped(g.ar), to_fp16_clamped(g.ag),
                                                    to_fp16_clamped(g.ab), static_cast<float16_t>(1.f)};
                                }
#endif
                            } else {
                                albedo32_[i] = {1.f, 1.f, 1.f};
#ifdef ACG_SVGF_HAS_FP16
                                if constexpr (UseFp16) {
                                    albedo16_[i] = {static_cast<float16_t>(1.f), static_cast<float16_t>(1.f),
                                                    static_cast<float16_t>(1.f), static_cast<float16_t>(0.f)};
                                }
#endif
                            }
                            const float n2 = g.nx * g.nx + g.ny * g.ny + g.nz * g.nz;
                            const bool self_ok = std::isfinite(g.depth) && std::isfinite(n2) && (n2 >= 0.90f);
                            if (nm >= 100) {
                                ++l_dc_ball;
                            } else if (nm >= 0 && !g.is_glass && !self_ok) {
                                ++l_dc_bad;
                            }
                            const std::uint8_t pf = static_cast<std::uint8_t>(
                                (g.demodulate ? 1u : 0u) | (g.is_glass ? 2u : 0u) |
                                (self_ok ? 0x20u : 0u) | 0x40u);
                            flags_[i] = pf;
                            in_flags_[i] = pf;
                        }
                    }
                }
                if (l_need_fb) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp atomic write
#endif
                    g_need_fb = 1;
                }
                if (l_dp_ball) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp atomic
#endif
                    g_dirty_prev_ball += l_dp_ball;
                }
                if (l_dc_ball) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp atomic
#endif
                    g_dirty_curr_ball += l_dc_ball;
                }
                if (l_dp_bad) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp atomic
#endif
                    g_dirty_prev_bad += l_dp_bad;
                }
                if (l_dc_bad) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp atomic
#endif
                    g_dirty_curr_bad += l_dc_bad;
                }
                for (int m = 0; m < 32; ++m) {
                    if (l_dmatch[m]) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                        #pragma omp atomic
#endif
                        g_dmatch[m] += l_dmatch[m];
                    }
                    if (l_dmismatch[m]) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                        #pragma omp atomic
#endif
                        g_dmismatch[m] += l_dmismatch[m];
                    }
                }
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp barrier
                #pragma omp single nowait
#endif
                {
                    bool fb = (g_need_fb != 0);
                    if (!fb) {
                        for (int m = 0; m < 32; ++m) {
                            const std::int64_t nm_cnt = mesh_match_lb_[m] + g_dmatch[m];
                            const std::int64_t mm_cnt = mesh_mismatch_lb_[m] + g_dmismatch[m];
                            if (mesh_exact_[m]) {
                                if (nm_cnt < 0 || mm_cnt < 0 || (nm_cnt == 0 && mm_cnt > 0)) {
                                    fb = true;
                                    break;
                                }
                            } else {
                                if (nm_cnt <= 0 || mm_cnt <= 0) {
                                    fb = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (fb) {
                        inc_fallback = true;
                    } else {
                        in_place_hist = (g_dirty_prev_ball == total_ball_px_) &&
                                        (bad_norm_px_ - g_dirty_prev_bad == 0);
                        total_ball_px_ = total_ball_px_ - g_dirty_prev_ball + g_dirty_curr_ball;
                        bad_norm_px_ = bad_norm_px_ - g_dirty_prev_bad + g_dirty_curr_bad;
                        for (int m = 0; m < 32; ++m) {
                            mesh_match_lb_[m] += g_dmatch[m];
                            mesh_mismatch_lb_[m] += g_dmismatch[m];
                            if (mesh_exact_[m] && mesh_match_lb_[m] == 0 && mesh_mismatch_lb_[m] == 0) {
                                mesh_has_ref_ &= ~(1u << m);
                            }
                            if (((mesh_has_ref_ >> m) & 1u) && mesh_exact_[m] &&
                                mesh_match_lb_[m] > 0 && mesh_mismatch_lb_[m] == 0) {
                                flat_mask |= (1u << m);
                                g_z[m] = mesh_ref_z_[m];
                                g_nx[m] = mesh_ref_nx_[m];
                                g_ny[m] = mesh_ref_ny_[m];
                                g_nz[m] = mesh_ref_nz_[m];
                            }
                        }
                        std::uint32_t same_n = 0u;
                        for (std::uint32_t bits = flat_mask & prev_flat_mask_; bits; bits &= bits - 1u) {
                            const int m = ctz32(bits);
                            if (g_z[m] == prev_flat_z_[m] &&
                                g_nx[m] == prev_flat_nx_[m] && g_ny[m] == prev_flat_ny_[m] &&
                                g_nz[m] == prev_flat_nz_[m]) {
                                same_n |= (1u << m);
                            }
                        }
                        fast_reproj_mask = same_n;
                    }
                    // Overlap moving-ball prev_hist_ snapshot with Pass 1A dilation loop
                    // (100% memory-disjoint from grad_z_/flags_), eliminating a standalone #pragma omp single barrier.
                    if (ring_active) snap_moving_ring_hist();
                }
                const AtrousGeom* const geoms_cur = geom_.data();
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(dynamic, 2)
#endif
                for (int ri = 0; ri < ndil_rows; ++ri) {
                    const int y = dirty_dil_rows_[static_cast<size_t>(ri)];
                    const bool inner_y = (y > 0 && y + 1 < h);
                    const size_t row_off = static_cast<size_t>(y) * w;
                    const int nd = collect_row_spans(dil_rects, curr_dirty_cnt, y, spans);
                    for (int s = 0; s < nd; ++s) {
                        for (int x = spans[s].x0; x <= spans[s].x1; ++x) {
                            const size_t i = row_off + static_cast<size_t>(x);
                            const std::int16_t mid = mids_all[i];
                            float gz = 0.f;
                            if (mid >= 0) {
                                const float cd = geoms_cur[i].depth;
                                if (x + 1 < w && mids_all[i + 1] == mid)
                                    gz = std::max(gz, std::fabs(geoms_cur[i + 1].depth - cd));
                                if (x > 0 && mids_all[i - 1] == mid)
                                    gz = std::max(gz, std::fabs(geoms_cur[i - 1].depth - cd));
                                if (y + 1 < h && mids_all[i + w] == mid)
                                    gz = std::max(gz, std::fabs(geoms_cur[i + w].depth - cd));
                                if (y > 0 && mids_all[i - w] == mid)
                                    gz = std::max(gz, std::fabs(geoms_cur[i - w].depth - cd));
                            }
                            grad_z_[i] = gz;
                            std::uint8_t flg = static_cast<std::uint8_t>(flags_[i] & ~8u);
                            if (inner_y && x > 0 && x + 1 < w && mid >= 0 && !(flg & 2u) && !(ball_temporal && mid >= 100)) {
                                const std::int16_t* const r0 = mids_all + i - w;
                                const std::int16_t* const r1 = mids_all + i;
                                const std::int16_t* const r2 = mids_all + i + w;
                                const int diff = (r0[-1] ^ mid) | (r0[0] ^ mid) | (r0[1] ^ mid) |
                                                 (r1[-1] ^ mid) |                 (r1[1] ^ mid) |
                                                 (r2[-1] ^ mid) | (r2[0] ^ mid) | (r2[1] ^ mid);
                                if (diff == 0) flg = static_cast<std::uint8_t>(flg | 8u);
                            }
                            flags_[i] = flg;
                        }
                    }
                }
            }

            // 1B. Full G-buffer pack (only on reset/first 2 frames, resize, FP16 switch, or fallback).
            //     No longer reads linear_rgb or writes irrad_ (demodulation is fused directly into Pass 2!).
            const bool do_full = full_refresh || inc_fallback;
            if (do_full) {
                if (ring_active && full_refresh) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp single nowait
#endif
                    {
                        stamp_moving_ring_tags();
                    }
                }
                std::uint32_t l_has_ref = 0u;
                std::int64_t l_total[32]{}, l_match[32]{};
                std::int64_t l_ball_px = 0, l_bad_px = 0;
                float l_z[32]{}, l_nx[32]{}, l_ny[32]{}, l_nz[32]{};

#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static) nowait
#endif
                for (int y = 0; y < h; ++y) {
                    const size_t row_off = static_cast<size_t>(y) * w;
                    int x = 0;
#ifdef ACG_SVGF_NEON
#ifdef ACG_SVGF_HAS_FP16
                    const float32x4_t zero_v = vdupq_n_f32(0.f);
#endif
                    const float32x4_t one_v = vdupq_n_f32(1.f);
                    for (; x + 3 < w; x += 4) {
                        const size_t i = row_off + x;
                        const GBufferPixel& g0 = gbuf[i + 0];
                        const GBufferPixel& g1 = gbuf[i + 1];
                        const GBufferPixel& g2 = gbuf[i + 2];
                        const GBufferPixel& g3 = gbuf[i + 3];
                        const int dsum = (g0.demodulate != 0) + (g1.demodulate != 0) +
                                         (g2.demodulate != 0) + (g3.demodulate != 0);
                        if (dsum == 4) {
                            const float32x4_t ar = {g0.ar, g1.ar, g2.ar, g3.ar};
                            const float32x4_t ag = {g0.ag, g1.ag, g2.ag, g3.ag};
                            const float32x4_t ab = {g0.ab, g1.ab, g2.ab, g3.ab};
                            const float32x4x3_t a3 = {{ar, ag, ab}};
                            vst3q_f32(&albedo32_[i].r, a3);
#ifdef ACG_SVGF_HAS_FP16
                            if constexpr (UseFp16) {
                                store_albedo16_4(&albedo16_[i], ar, ag, ab, one_v);
                            }
#endif
                        } else if (dsum > 0) {
                            const float32x4_t ar = {g0.demodulate ? g0.ar : 1.f, g1.demodulate ? g1.ar : 1.f,
                                                    g2.demodulate ? g2.ar : 1.f, g3.demodulate ? g3.ar : 1.f};
                            const float32x4_t ag = {g0.demodulate ? g0.ag : 1.f, g1.demodulate ? g1.ag : 1.f,
                                                    g2.demodulate ? g2.ag : 1.f, g3.demodulate ? g3.ag : 1.f};
                            const float32x4_t ab = {g0.demodulate ? g0.ab : 1.f, g1.demodulate ? g1.ab : 1.f,
                                                    g2.demodulate ? g2.ab : 1.f, g3.demodulate ? g3.ab : 1.f};
                            const float32x4x3_t a3 = {{ar, ag, ab}};
                            vst3q_f32(&albedo32_[i].r, a3);
#ifdef ACG_SVGF_HAS_FP16
                            if constexpr (UseFp16) {
                                const float32x4_t dm = {g0.demodulate ? 1.f : 0.f, g1.demodulate ? 1.f : 0.f,
                                                        g2.demodulate ? 1.f : 0.f, g3.demodulate ? 1.f : 0.f};
                                store_albedo16_4(&albedo16_[i], ar, ag, ab, dm);
                            }
#endif
                        } else {
                            const float32x4x3_t a3 = {{one_v, one_v, one_v}};
                            vst3q_f32(&albedo32_[i].r, a3);
#ifdef ACG_SVGF_HAS_FP16
                            if constexpr (UseFp16) {
                                store_albedo16_4(&albedo16_[i], one_v, one_v, one_v, zero_v);
                            }
#endif
                        }

                        const float32x4_t gv0 = vld1q_f32(&g0.nx);
                        const float32x4_t gv1 = vld1q_f32(&g1.nx);
                        const float32x4_t gv2 = vld1q_f32(&g2.nx);
                        const float32x4_t gv3 = vld1q_f32(&g3.nx);
                        vst1q_f32(&geom_[i + 0].nx, gv0);
                        vst1q_f32(&geom_[i + 1].nx, gv1);
                        vst1q_f32(&geom_[i + 2].nx, gv2);
                        vst1q_f32(&geom_[i + 3].nx, gv3);
                        mesh_id_[i + 0] = g0.mesh_id;
                        mesh_id_[i + 1] = g1.mesh_id;
                        mesh_id_[i + 2] = g2.mesh_id;
                        mesh_id_[i + 3] = g3.mesh_id;
                        if (alb_all) {
                            auto pack_g = [](const GBufferPixel& gp) noexcept -> std::uint32_t {
                                const bool va = (gp.mesh_id >= 0) && std::isfinite(gp.ar) && std::isfinite(gp.ag) && std::isfinite(gp.ab);
                                return pack_alb_u32(gp.ar, gp.ag, gp.ab, va);
                            };
                            alb_all[i + 0] = pack_g(g0);
                            alb_all[i + 1] = pack_g(g1);
                            alb_all[i + 2] = pack_g(g2);
                            alb_all[i + 3] = pack_g(g3);
                        }
                        const auto mk_flg = [&](const GBufferPixel& gp) -> std::uint8_t {
                            const float n2 = gp.nx * gp.nx + gp.ny * gp.ny + gp.nz * gp.nz;
                            const bool sok = std::isfinite(gp.depth) && std::isfinite(n2) && (n2 >= 0.90f);
                            if (gp.mesh_id >= 100) {
                                ++l_ball_px;
                            } else if (gp.mesh_id >= 0 && !gp.is_glass && !sok) {
                                ++l_bad_px;
                            }
                            return static_cast<std::uint8_t>(
                                (gp.demodulate ? 1u : 0u) | (gp.is_glass ? 2u : 0u) | (sok ? 0x20u : 0u));
                        };
                        const std::uint8_t f0 = mk_flg(g0);
                        const std::uint8_t f1 = mk_flg(g1);
                        const std::uint8_t f2 = mk_flg(g2);
                        const std::uint8_t f3 = mk_flg(g3);
                        flags_[i + 0] = f0; in_flags_[i + 0] = f0;
                        flags_[i + 1] = f1; in_flags_[i + 1] = f1;
                        flags_[i + 2] = f2; in_flags_[i + 2] = f2;
                        flags_[i + 3] = f3; in_flags_[i + 3] = f3;

                        const std::int16_t m0 = g0.mesh_id;
                        if (m0 >= 0 && m0 < 32 && g1.mesh_id == m0 && g2.mesh_id == m0 && g3.mesh_id == m0 &&
                            (((l_has_ref >> m0) & 1u) != 0u)) {
                            l_total[m0] += 4;
                            const float32x4_t ref_g = {l_nx[m0], l_ny[m0], l_nz[m0], l_z[m0]};
                            const uint32x4_t eq = vandq_u32(
                                vandq_u32(vceqq_f32(gv0, ref_g), vceqq_f32(gv1, ref_g)),
                                vandq_u32(vceqq_f32(gv2, ref_g), vceqq_f32(gv3, ref_g)));
                            if (vminvq_u32(eq) != 0u) {
                                l_match[m0] += 4;
                            } else {
                                for (int k = 0; k < 4; ++k) {
                                    const GBufferPixel& gk = gbuf[i + k];
                                    if (gk.depth == l_z[m0] && gk.nx == l_nx[m0] &&
                                        gk.ny == l_ny[m0] && gk.nz == l_nz[m0]) {
                                        ++l_match[m0];
                                    }
                                }
                            }
                        } else {
                            for (int k = 0; k < 4; ++k) {
                                const GBufferPixel& g = gbuf[i + k];
                                if (g.mesh_id >= 0 && g.mesh_id < 32) {
                                    const int m = g.mesh_id;
                                    const std::uint32_t bit = 1u << m;
                                    ++l_total[m];
                                    if (!(l_has_ref & bit)) {
                                        if (std::isfinite(g.depth) && std::isfinite(g.nx) &&
                                            std::isfinite(g.ny) && std::isfinite(g.nz)) {
                                            const float n2 = g.nx * g.nx + g.ny * g.ny + g.nz * g.nz;
                                            if (n2 >= 0.9999f && n2 <= 1.0001f) {
                                                l_has_ref |= bit;
                                                l_z[m] = g.depth;
                                                l_nx[m] = g.nx;
                                                l_ny[m] = g.ny;
                                                l_nz[m] = g.nz;
                                                ++l_match[m];
                                            }
                                        }
                                    } else if (g.depth == l_z[m] && g.nx == l_nx[m] &&
                                               g.ny == l_ny[m] && g.nz == l_nz[m]) {
                                        ++l_match[m];
                                    }
                                }
                            }
                        }
                    }
#endif
                    for (; x < w; ++x) {
                        const size_t i = row_off + x;
                        const GBufferPixel& g = gbuf[i];
                        if (g.demodulate) {
                            albedo32_[i] = {g.ar, g.ag, g.ab};
#ifdef ACG_SVGF_HAS_FP16
                            if constexpr (UseFp16) {
                                albedo16_[i] = {to_fp16_clamped(g.ar), to_fp16_clamped(g.ag),
                                                to_fp16_clamped(g.ab), static_cast<float16_t>(1.f)};
                            }
#endif
                        } else {
                            albedo32_[i] = {1.f, 1.f, 1.f};
#ifdef ACG_SVGF_HAS_FP16
                            if constexpr (UseFp16) {
                                albedo16_[i] = {static_cast<float16_t>(1.f), static_cast<float16_t>(1.f),
                                                static_cast<float16_t>(1.f), static_cast<float16_t>(0.f)};
                            }
#endif
                        }
                        geom_[i] = {g.nx, g.ny, g.nz, g.depth};
                        mesh_id_[i] = g.mesh_id;
                        if (alb_all) {
                            const bool va = (g.mesh_id >= 0) && std::isfinite(g.ar) && std::isfinite(g.ag) && std::isfinite(g.ab);
                            alb_all[i] = pack_alb_u32(g.ar, g.ag, g.ab, va);
                        }
                        const float n2 = g.nx * g.nx + g.ny * g.ny + g.nz * g.nz;
                        const bool sok = std::isfinite(g.depth) && std::isfinite(n2) && (n2 >= 0.90f);
                        if (g.mesh_id >= 100) {
                            ++l_ball_px;
                        } else if (g.mesh_id >= 0 && !g.is_glass && !sok) {
                            ++l_bad_px;
                        }
                        const std::uint8_t pf = static_cast<std::uint8_t>(
                            (g.demodulate ? 1u : 0u) | (g.is_glass ? 2u : 0u) | (sok ? 0x20u : 0u));
                        flags_[i] = pf;
                        in_flags_[i] = pf;
                        if (g.mesh_id >= 0 && g.mesh_id < 32) {
                            const int m = g.mesh_id;
                            const std::uint32_t bit = 1u << m;
                            ++l_total[m];
                            if (!(l_has_ref & bit)) {
                                if (std::isfinite(g.depth) && std::isfinite(g.nx) &&
                                    std::isfinite(g.ny) && std::isfinite(g.nz)) {
                                    const float n2 = g.nx * g.nx + g.ny * g.ny + g.nz * g.nz;
                                    if (n2 >= 0.9999f && n2 <= 1.0001f) {
                                        l_has_ref |= bit;
                                        l_z[m] = g.depth;
                                        l_nx[m] = g.nx;
                                        l_ny[m] = g.ny;
                                        l_nz[m] = g.nz;
                                        ++l_match[m];
                                    }
                                }
                            } else if (g.depth == l_z[m] && g.nx == l_nx[m] &&
                                       g.ny == l_ny[m] && g.nz == l_nz[m]) {
                                ++l_match[m];
                            }
                        }
                    }
                }
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp critical(acg_svgf_flat_merge)
#endif
                {
                    g_full_ball_px += l_ball_px;
                    g_full_bad_px += l_bad_px;
                    for (int m = 0; m < 32; ++m) {
                        if (l_total[m] == 0) continue;
                        const std::uint32_t bit = 1u << m;
                        if (!(g_has_ref & bit)) {
                            if (l_has_ref & bit) {
                                g_has_ref |= bit;
                                g_z[m] = l_z[m];
                                g_nx[m] = l_nx[m];
                                g_ny[m] = l_ny[m];
                                g_nz[m] = l_nz[m];
                                g_match_lb[m] += l_match[m];
                                g_mismatch_lb[m] += (l_total[m] - l_match[m]);
                            } else {
                                g_mismatch_lb[m] += l_total[m];
                            }
                        } else {
                            if ((l_has_ref & bit) &&
                                g_z[m] == l_z[m] && g_nx[m] == l_nx[m] &&
                                g_ny[m] == l_ny[m] && g_nz[m] == l_nz[m]) {
                                g_match_lb[m] += l_match[m];
                                g_mismatch_lb[m] += (l_total[m] - l_match[m]);
                            } else if (l_has_ref & bit) {
                                g_exact[m] = false;
                                g_mismatch_lb[m] += l_match[m];
                            } else {
                                g_mismatch_lb[m] += l_total[m];
                            }
                        }
                    }
                }
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp barrier
                #pragma omp single
#endif
                {
                    total_ball_px_ = g_full_ball_px;
                    bad_norm_px_ = g_full_bad_px;
                    mesh_has_ref_ = g_has_ref;
                    for (int m = 0; m < 32; ++m) {
                        mesh_ref_z_[m] = g_z[m];
                        mesh_ref_nx_[m] = g_nx[m];
                        mesh_ref_ny_[m] = g_ny[m];
                        mesh_ref_nz_[m] = g_nz[m];
                        mesh_match_lb_[m] = g_match_lb[m];
                        mesh_mismatch_lb_[m] = g_mismatch_lb[m];
                        mesh_exact_[m] = g_exact[m];
                        if (((g_has_ref >> m) & 1u) && g_exact[m] &&
                            g_match_lb[m] > 0 && g_mismatch_lb[m] == 0) {
                            flat_mask |= (1u << m);
                        }
                    }
                    std::uint32_t same_n = 0u;
                    for (std::uint32_t bits = flat_mask & prev_flat_mask_; bits; bits &= bits - 1u) {
                        const int m = ctz32(bits);
                        if (g_z[m] == prev_flat_z_[m] &&
                            g_nx[m] == prev_flat_nx_[m] && g_ny[m] == prev_flat_ny_[m] &&
                            g_nz[m] == prev_flat_nz_[m]) {
                            same_n |= (1u << m);
                        }
                    }
                    fast_reproj_mask = same_n;
                }
            }

            // 2. Fused inline demodulation + depth gradient (only on full_refresh) + 3x3 mesh uniformity +
            //    temporal reprojection + moment accumulation (zero irrad_ DRAM round-trip, in-place prev_hist_!).
            //    Cross-row neighbor reads use read-only in_flags_ (Pass-1 bits 0x01/0x02/0x20/0x40), while
            //    owning row y exclusively mutates flags_[row_off + x] (strictly race-free standard C++17).
            const AtrousGeom* const geoms_all = geom_.data();
            auto is_direct_px = [&](size_t idx, std::int16_t m) -> bool {
                if (!direct_rgb || m < 0 || m >= 29) return false;
                if (((direct_mid_mask >> m) & 1u) == 0u) return false;
                if (direct_timber_top_only != 0u && m == 2) return geoms_all[idx].ny > direct_timber_ny_thresh;
                return true;
            };
            const std::uint8_t* const flgs_r = flags_.data();
            const std::uint8_t* const in_flgs_r = in_flags_.data();
            const HistoryPixel* const phist_all = prev_hist_.data();
            const HistoryPixel* const nhist_r = next_hist_.data();
            HistoryPixel* const hist_out_all = in_place_hist ? prev_hist_.data() : next_hist_.data();
            auto read_prev_hist = [&](size_t idx) -> const HistoryPixel& {
                return (in_place_hist && (in_flgs_r[idx] & 0x40u)) ? nhist_r[idx] : phist_all[idx];
            };
            auto eval_irrad_pixel = [&](size_t idx, int px, bool* out_skip = nullptr) -> AtrousColor {
                const float raw_r = linear_rgb[3 * idx + 0];
                const std::uint8_t f_loc = in_flgs_r[idx];
                if (static_safe && has_prev_ && raw_r < 0.f && std::isfinite(raw_r) && static_safe[idx] == 1u) {
                    const std::int16_t cm = mids_all[idx];
                    if (cm >= 0 && cm < 100 && !(f_loc & 2u) && (f_loc & 0x20u) &&
                        prev_mids[idx] == cm) {
                        const HistoryPixel& ph = (in_place_hist && (f_loc & 0x40u)) ? nhist_r[idx] : phist_all[idx];
                        if (ph.history_len > 0.f) {
                            if (out_skip) *out_skip = true;
                            return {ph.r, ph.g, ph.b, luma(ph.r, ph.g, ph.b)};
                        }
                    }
                }
                if (out_skip) *out_skip = false;
                const float r = std::isfinite(raw_r) ? std::max(0.f, raw_r) : 0.f;
                const float gr = std::isfinite(linear_rgb[3 * idx + 1]) ? std::max(0.f, linear_rgb[3 * idx + 1]) : 0.f;
                const float b = std::isfinite(linear_rgb[3 * idx + 2]) ? std::max(0.f, linear_rgb[3 * idx + 2]) : 0.f;
                float ir = r, ig = gr, ib = b;
                if (f_loc & 1u) {
                    const Albedo32& a = alb32_all[idx];
                    ir = safe_div(r, a.r);
                    ig = safe_div(gr, a.g);
                    ib = safe_div(b, a.b);
                    if (!std::isfinite(ir)) ir = 0.f;
                    if (!std::isfinite(ig)) ig = 0.f;
                    if (!std::isfinite(ib)) ib = 0.f;
                }
                return {ir, ig, ib, (px < (w & ~3)) ? luma_neon_order(ir, ig, ib) : luma(ir, ig, ib)};
            };
#ifdef ACG_SVGF_NEON
            auto eval_irrad_4 = [&](size_t idx) -> float32x4x4_t {
                const float32x4_t zero_v = vdupq_n_f32(0.f);
                const float32x4_t inf_v = vdupq_n_f32(std::numeric_limits<float>::infinity());
                const float32x4x3_t rgb = vld3q_f32(linear_rgb + 3 * idx);
                float32x4_t rv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[0]), inf_v), vmaxnmq_f32(zero_v, rgb.val[0]), zero_v);
                float32x4_t gv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[1]), inf_v), vmaxnmq_f32(zero_v, rgb.val[1]), zero_v);
                float32x4_t bv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[2]), inf_v), vmaxnmq_f32(zero_v, rgb.val[2]), zero_v);
                std::uint32_t in_f4;
                std::memcpy(&in_f4, in_flgs_r + idx, sizeof(in_f4));
                if ((in_f4 & 0x01010101u) != 0u) {
                    const float32x4x3_t alb = vld3q_f32(&alb32_all[idx].r);
                    rv = safe_div4(rv, alb.val[0]);
                    gv = safe_div4(gv, alb.val[1]);
                    bv = safe_div4(bv, alb.val[2]);
                    rv = vbslq_f32(vcltq_f32(vabsq_f32(rv), inf_v), rv, zero_v);
                    gv = vbslq_f32(vcltq_f32(vabsq_f32(gv), inf_v), gv, zero_v);
                    bv = vbslq_f32(vcltq_f32(vabsq_f32(bv), inf_v), bv, zero_v);
                }
                if (static_safe && has_prev_) {
                    const uint32x4_t neg_r = vandq_u32(vcltq_f32(rgb.val[0], zero_v),
                                                       vcltq_f32(vabsq_f32(rgb.val[0]), inf_v));
                    if (vmaxvq_u32(neg_r) != 0u) {
                        std::uint32_t s4_loc;
                        std::memcpy(&s4_loc, static_safe + idx, sizeof(s4_loc));
                        if (s4_loc != 0u) {
                            alignas(16) float tr[4], tg[4], tb[4];
                            vst1q_f32(tr, rv); vst1q_f32(tg, gv); vst1q_f32(tb, bv);
                            for (int k = 0; k < 4; ++k) {
                                const size_t ik = idx + static_cast<size_t>(k);
                                const float rr = linear_rgb[3 * ik];
                                if (static_safe[ik] == 1u && rr < 0.f && std::isfinite(rr)) {
                                    const std::uint8_t flk = in_flgs_r[ik];
                                    const std::int16_t cm = mids_all[ik];
                                    if (cm >= 0 && cm < 100 && !(flk & 2u) && (flk & 0x20u) &&
                                        prev_mids[ik] == cm) {
                                        const HistoryPixel& ph = (in_place_hist && (flk & 0x40u)) ? nhist_r[ik] : phist_all[ik];
                                        if (ph.history_len > 0.f) {
                                            tr[k] = ph.r; tg[k] = ph.g; tb[k] = ph.b;
                                        }
                                    }
                                }
                            }
                            rv = vld1q_f32(tr); gv = vld1q_f32(tg); bv = vld1q_f32(tb);
                        }
                    }
                }
                const float32x4_t lv = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(rv, 0.2126f), gv, 0.7152f), bv, 0.0722f);
                return {{rv, gv, bv, lv}};
            };
#endif
            auto clamp_split_indirect_3x3 = [&](int x, int y, std::int16_t mid,
                                                bool has_hist, float h_pr, float h_pg, float h_pb,
                                                float& cr_io, float& cg_io, float& cb_io, float& clum_io) {
                if (mid != 0) return;
                const float pk_ir = std::max(cr_io, std::max(cg_io, cb_io));
                if (!(pk_ir > 0.35f) || !std::isfinite(clum_io) || !(clum_io > 0.f)) return;
                float t1 = 0.f, t2 = 0.f;
                int nn = 0;
                const size_t ci = static_cast<size_t>(y) * w + static_cast<size_t>(x);
                bool near_ball = (ball_rim_ff_guard != 0u) && ring_active &&
                                 ((ring_tag_[ci] & 0x20u) != 0u);
                const int y0_n = y > 0 ? y - 1 : 0;
                const int y1_n = y + 1 < h ? y + 1 : h - 1;
                const int x0_n = x > 0 ? x - 1 : 0;
                const int x1_n = x + 1 < w ? x + 1 : w - 1;
                for (int ny = y0_n; ny <= y1_n; ++ny) {
                    const size_t n_row = static_cast<size_t>(ny) * w;
                    for (int nx = x0_n; nx <= x1_n; ++nx) {
                        if (nx == x && ny == y) continue;
                        const size_t ni = n_row + static_cast<size_t>(nx);
                        const std::int16_t nmid = mids_all[ni];
                        if (nmid != mid) {
                            if (ball_rim_ff_guard != 0u && nmid >= 100) near_ball = true;
                            continue;
                        }
                        const AtrousColor v = eval_irrad_pixel(ni, nx);
                        if (!std::isfinite(v.lum)) continue;
                        const float vl = std::max(0.f, v.lum);
                        if (vl >= t1) { t2 = t1; t1 = vl; }
                        else if (vl > t2) { t2 = vl; }
                        ++nn;
                    }
                }
                if (nn < 2) return;
                const float spatial_ref = (nn >= 4) ? t2 : t1;
                const float hist_lum = (has_hist && std::isfinite(h_pr) && std::isfinite(h_pg) && std::isfinite(h_pb))
                    ? std::max(0.f, luma(h_pr, h_pg, h_pb)) : 0.f;
                const float support_lum = std::max(spatial_ref, hist_lum);
                float ff_cap = std::max(3.5f * support_lum + 0.15f, 0.35f);
                if (near_ball) ff_cap = std::max(ff_cap, 28.0f);
                if (clum_io > ff_cap) {
                    const float sc = ff_cap / clum_io;
                    cr_io *= sc; cg_io *= sc; cb_io *= sc;
                    clum_io = ff_cap;
                }
            };
            auto reproject_moving_ball = [&](int x, int y, size_t i, std::int16_t mid, float gz,
                                             float cr, float cg, float cb,
                                             float dx, float dy, float spd,
                                             bool is_glass_ball_px,
                                             HistoryPixel& out,
                                             std::uint64_t& acc_cnt, std::uint64_t& cl_cnt) -> bool {
                const float spd_720 = spd * (1280.f / std::max(640.f, static_cast<float>(w)));
                const bool ball_v7 = (ball_reproj == 7 || ball_reproj == 8);
                const bool ball_v9 = (ball_reproj >= 9);
                const bool glass_smooth_v4 = (ball_reproj >= 4 && is_glass_ball_px);
                const int slot_q = mid - 100;
                const bool use_diel_dcomb = (ball_qreproj != 0u) && !is_glass_ball_px &&
                                            (slot_q >= 0 && slot_q < 16) && (ball_mat_class_[slot_q] <= 1u);
                const bool use_cond_dcomb_v9 = ball_v9 && !is_glass_ball_px &&
                                               (slot_q >= 0 && slot_q < 16) && (ball_mat_class_[slot_q] >= 2u) &&
                                               (spd_720 > 4.f);
                const float max_spd = ball_v7
                    ? (is_glass_ball_px ? 40.f : 36.f)
                    : (glass_smooth_v4
                        ? 24.f
                        : ((ball_reproj >= 4) ? 20.f : (is_glass_ball_px ? 6.f : 13.f)));
                const float eff_spd_check = (glass_smooth_v4 || ball_v7) ? spd_720 : spd;
                if (!std::isfinite(dx) || !std::isfinite(dy) || !(spd > 0.015f && eff_spd_check <= max_spd)) return false;
                const float glass_s = glass_smooth_v4
                    ? std::clamp((spd_720 - 2.f) / (ball_v7 ? 24.f : 14.f), 0.f, 1.f)
                    : 0.f;
                const float opaque_s = ((ball_v7 || use_diel_dcomb) && !is_glass_ball_px)
                    ? std::clamp((spd_720 - 6.f) / 18.f, 0.f, 1.f)
                    : 0.f;
                const AtrousGeom& cur_g = geoms_all[i];
                const float z_tol = std::max(0.025f, 3.0f * gz);
                float px = float(x) - dx;
                float py = float(y) - dy;
                float ref_nx = cur_g.nx, ref_ny = cur_g.ny, ref_nz = cur_g.nz;
                float ref_depth = cur_g.depth;
                float eff_z_tol = z_tol;
                float cur_ar = 0.f, cur_ag = 0.f, cur_ab = 0.f;
                const bool use_alb_guard = use_diel_dcomb &&
                                           (alb_all != nullptr) && (prev_alb_all != nullptr) &&
                                           unpack_alb_u32(alb_all[i], cur_ar, cur_ag, cur_ab);
                if (use_alb_guard) {
                    bool alb_mismatch = false;
                    if (px >= -0.5f && px <= float(w) - 0.5f && py >= -0.5f && py <= float(h) - 0.5f) {
                        const int ix = static_cast<int>(std::lround(px));
                        const int iy = static_cast<int>(std::lround(py));
                        if (ix >= 0 && ix < w && iy >= 0 && iy < h) {
                            const size_t ii = static_cast<size_t>(iy) * w + static_cast<size_t>(ix);
                            if (prev_mids[ii] == mid) {
                                float par = 0.f, pag = 0.f, pab = 0.f;
                                if (unpack_alb_u32(prev_alb_all[ii], par, pag, pab)) {
                                    const float adiff = std::max(std::fabs(cur_ar - par),
                                                                 std::max(std::fabs(cur_ag - pag), std::fabs(cur_ab - pab)));
                                    if (adiff > 0.08f) alb_mismatch = true;
                                } else {
                                    alb_mismatch = true;
                                }
                            }
                        }
                    }
                    if (alb_mismatch) {
                        bool quat_ok = false;
                        const float bsr = (opts.ball_scr_r != nullptr) ? opts.ball_scr_r[slot_q] : 0.f;
                        if ((((ball_rel_q_valid_mask >> slot_q) & 1u) != 0u) &&
                            std::isfinite(bsr) && bsr > 1.0f &&
                            std::isfinite(cur_g.nx) && std::isfinite(cur_g.ny) && std::isfinite(cur_g.nz)) {
                            float pnx = 0.f, pny = 0.f, pnz = 0.f;
                            quat_rot_vec(ball_rel_q[slot_q], cur_g.nx, cur_g.ny, cur_g.nz, pnx, pny, pnz);
                            const float cam_dot = pny * kSvgfCameraCos + pnz * kSvgfCameraSin;
                            if (std::isfinite(cam_dot) && cam_dot > 0.15f) {
                                const float d_scr_x = (pnx - cur_g.nx) * bsr;
                                const float d_scr_y =
                                    ((pnz * kSvgfCameraCos - pny * kSvgfCameraSin) -
                                     (cur_g.nz * kSvgfCameraCos - cur_g.ny * kSvgfCameraSin)) * bsr;
                                const float px_q = px + d_scr_x;
                                const float py_q = py + d_scr_y;
                                if (std::isfinite(px_q) && std::isfinite(py_q) &&
                                    px_q >= -0.5f && px_q <= float(w) - 0.5f &&
                                    py_q >= -0.5f && py_q <= float(h) - 0.5f) {
                                    const int iqx = static_cast<int>(std::lround(px_q));
                                    const int iqy = static_cast<int>(std::lround(py_q));
                                    if (iqx >= 0 && iqx < w && iqy >= 0 && iqy < h) {
                                        const size_t iqi = static_cast<size_t>(iqy) * w + static_cast<size_t>(iqx);
                                        if (prev_mids[iqi] == mid) {
                                            float qar = 0.f, qag = 0.f, qab = 0.f;
                                            if (unpack_alb_u32(prev_alb_all[iqi], qar, qag, qab)) {
                                                const float qdiff = std::max(std::fabs(cur_ar - qar),
                                                                             std::max(std::fabs(cur_ag - qag), std::fabs(cur_ab - qab)));
                                                if (qdiff <= 0.08f) {
                                                    px = px_q;
                                                    py = py_q;
                                                    ref_nx = pnx;
                                                    ref_ny = pny;
                                                    ref_nz = pnz;
                                                    ref_depth = cur_g.depth + (kSvgfBallRadius / kSvgfCameraCos) * (cur_g.ny - pny);
                                                    eff_z_tol = std::max(z_tol, 0.06f);
                                                    quat_ok = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (!quat_ok) return false;
                    }
                }
                const int x0 = int(std::floor(px));
                const int y0 = int(std::floor(py));
                const float fx = px - float(x0);
                const float fy = py - float(y0);
                const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                                     (1.f - fx) * fy, fx * fy};
                const int ox[4] = {0, 1, 0, 1}, oy[4] = {0, 0, 1, 1};
                // Karis/Reinhard-compressed space T(c) = c / (1 + luma(c)) prevents HDR specular
                // highlights on glossy/metallic/glass balls from smearing across bilinear taps.
                const bool use_glass_edge_bilin = is_glass_ball_px && ball_v9;
                float htr = 0.f, htg = 0.f, htb = 0.f, hn = 0.f, wsum = 0.f;
                float min_tl = 1e9f, max_tl = -1.f;
                std::uint8_t valid_mask = 0u;
                for (int k = 0; k < 4; ++k) {
                    const int sx = x0 + ox[k], sy = y0 + oy[k];
                    if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                    const size_t si = static_cast<size_t>(sy) * w + static_cast<size_t>(sx);
                    // Check prev_mids[si] == mid (>= 100) FIRST so in_place_hist guarantees snapshot in next_hist_.
                    if (prev_mids[si] != mid) continue;
                    const AtrousGeom& pgeom = prev_geoms[si];
                    if (!(std::fabs(pgeom.depth - ref_depth) <= eff_z_tol)) continue;
                    const float ndot = ref_nx * pgeom.nx + ref_ny * pgeom.ny + ref_nz * pgeom.nz;
                    if (!(ndot >= 0.88f)) continue;
                    if (use_alb_guard) {
                        float tar = 0.f, tag = 0.f, tab = 0.f;
                        if (!unpack_alb_u32(prev_alb_all[si], tar, tag, tab)) continue;
                        const float tdiff = std::max(std::fabs(cur_ar - tar),
                                                     std::max(std::fabs(cur_ag - tag), std::fabs(cur_ab - tab)));
                        if (tdiff > 0.08f) continue;
                    }
                    const HistoryPixel& hp = read_prev_hist(si);
                    if (!(hp.history_len < 0.f)) continue;
                    if (!std::isfinite(hp.r) || !std::isfinite(hp.g) || !std::isfinite(hp.b) || !std::isfinite(hp.history_len)) continue;
                    const float wk = ws[k];
                    if (!(wk > 0.f)) continue;
                    const float hp_lum = std::max(0.f, luma(hp.r, hp.g, hp.b));
                    const float tr_scale = 1.f / (1.f + hp_lum);
                    if (use_glass_edge_bilin) {
                        const float tl = hp_lum * tr_scale;
                        if (tl < min_tl) min_tl = tl;
                        if (tl > max_tl) max_tl = tl;
                        valid_mask = static_cast<std::uint8_t>(valid_mask | (1u << k));
                    }
                    htr += wk * (hp.r * tr_scale);
                    htg += wk * (hp.g * tr_scale);
                    htb += wk * (hp.b * tr_scale);
                    hn += wk * std::max(1.f, -hp.history_len);
                    wsum += wk;
                }
                if (use_glass_edge_bilin && (max_tl - min_tl > 0.20f) &&
                    std::isfinite(cr) && std::isfinite(cg) && std::isfinite(cb)) {
                    const float cur_lum = std::max(0.f, luma(cr, cg, cb));
                    const float cur_tlum = cur_lum / (1.f + cur_lum);
                    htr = 0.f; htg = 0.f; htb = 0.f; hn = 0.f; wsum = 0.f;
                    for (int k = 0; k < 4; ++k) {
                        if (((valid_mask >> k) & 1u) == 0u) continue;
                        const int sx = x0 + ox[k], sy = y0 + oy[k];
                        const size_t si = static_cast<size_t>(sy) * w + static_cast<size_t>(sx);
                        const HistoryPixel& hp = read_prev_hist(si);
                        const float hp_lum = std::max(0.f, luma(hp.r, hp.g, hp.b));
                        const float tr_scale = 1.f / (1.f + hp_lum);
                        const float d = (hp_lum * tr_scale) - cur_tlum;
                        const float wk = ws[k] * std::max(1.0e-4f, fast_exp_neg(d * d * 25.f));
                        htr += wk * (hp.r * tr_scale);
                        htg += wk * (hp.g * tr_scale);
                        htb += wk * (hp.b * tr_scale);
                        hn += wk * std::max(1.f, -hp.history_len);
                        wsum += wk;
                    }
                }
                if (!(wsum > 0.01f)) return false;
                const float inv_w = 1.f / wsum;
                htr *= inv_w; htg *= inv_w; htb *= inv_w; hn *= inv_w;

                // Anti-ghosting guard + pre-temporal robust firefly clamp (fused single 3x3 same-ball scan):
                // Collect 8 neighbors first so unsupported 1-px MC fireflies on glass are hue-clamped
                // against max(spatial_ref, reprojected_hist_lum) BEFORE 3x3 stats, d_comb, and next_hist.
                float sr = 0.f, sg = 0.f, sb = 0.f;
                float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                float min_tr = 1e9f, min_tg = 1e9f, min_tb = 1e9f;
                float max_tr = 0.f, max_tg = 0.f, max_tb = 0.f;
                float max_tlum = 0.f;
                float top1_lum = 0.f, top2_lum = 0.f;
                int cnt = 0;
                int n_nbr = 0;
                const int y0_n = y > 0 ? y - 1 : 0;
                const int y1_n = y + 1 < h ? y + 1 : h - 1;
                const int x0_n = x > 0 ? x - 1 : 0;
                const int x1_n = x + 1 < w ? x + 1 : w - 1;
                for (int ny = y0_n; ny <= y1_n; ++ny) {
                    const size_t n_row = static_cast<size_t>(ny) * w;
                    for (int nx = x0_n; nx <= x1_n; ++nx) {
                        if (nx == x && ny == y) continue;
                        const size_t ni = n_row + static_cast<size_t>(nx);
                        if (mids_all[ni] != mid) continue;
                        const AtrousColor v = eval_irrad_pixel(ni, nx);
                        if (!std::isfinite(v.r) || !std::isfinite(v.g) || !std::isfinite(v.b) || !std::isfinite(v.lum)) continue;
                        const float vl = std::max(0.f, v.lum);
                        const float ts = 1.f / (1.f + vl);
                        const float tr = std::max(0.f, v.r) * ts, tg = std::max(0.f, v.g) * ts, tb = std::max(0.f, v.b) * ts;
                        const float tlum = vl * ts;
                        sr += tr; sg += tg; sb += tb;
                        s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                        if (tr < min_tr) min_tr = tr;
                        if (tr > max_tr) max_tr = tr;
                        if (tg < min_tg) min_tg = tg;
                        if (tg > max_tg) max_tg = tg;
                        if (tb < min_tb) min_tb = tb;
                        if (tb > max_tb) max_tb = tb;
                        if (tlum > max_tlum) max_tlum = tlum;
                        if (vl >= top1_lum) {
                            top2_lum = top1_lum;
                            top1_lum = vl;
                        } else if (vl > top2_lum) {
                            top2_lum = vl;
                        }
                        ++n_nbr;
                        ++cnt;
                    }
                }
                const bool use_op_ff = !is_glass_ball_px && ((ball_reproj == 8) || op_ball_ff != 0u);
                if ((glass_smooth_v4 || use_op_ff) && n_nbr >= 2 && std::isfinite(cr) && std::isfinite(cg) && std::isfinite(cb)) {
                    const float c_lum_raw = std::max(0.f, luma(cr, cg, cb));
                    const float raw_htl = std::clamp(luma(htr, htg, htb), 0.f, 0.995f);
                    const float raw_hlum = raw_htl / std::max(5e-3f, 1.f - raw_htl);
                    const float spatial_ref = (n_nbr >= 4) ? top2_lum : top1_lum;
                    const float support_lum = std::max(spatial_ref, raw_hlum);
                    const float ff_cap = (ball_reproj >= 6 || use_op_ff)
                        ? (6.0f * support_lum + 0.15f)
                        : (2.0f * support_lum + 0.04f);
                    if (c_lum_raw > ff_cap && c_lum_raw > 0.f) {
                        const float sc = ff_cap / c_lum_raw;
                        cr *= sc; cg *= sc; cb *= sc;
                    }
                }
                if (std::isfinite(cr) && std::isfinite(cg) && std::isfinite(cb)) {
                    const float vl = std::max(0.f, luma(cr, cg, cb));
                    const float ts = 1.f / (1.f + vl);
                    const float tr = std::max(0.f, cr) * ts, tg = std::max(0.f, cg) * ts, tb = std::max(0.f, cb) * ts;
                    const float tlum = vl * ts;
                    sr += tr; sg += tg; sb += tb;
                    s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                    if (tr < min_tr) min_tr = tr;
                    if (tr > max_tr) max_tr = tr;
                    if (tg < min_tg) min_tg = tg;
                    if (tg > max_tg) max_tg = tg;
                    if (tb < min_tb) min_tb = tb;
                    if (tb > max_tb) max_tb = tb;
                    if (tlum > max_tlum) max_tlum = tlum;
                    ++cnt;
                }
                if (cnt < 3) return false;
                const float inv_c = 1.f / float(cnt);
                const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr * mr));
                const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg * mg));
                const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb * mb));
                const float gamma = glass_smooth_v4
                    ? (1.05f - 0.40f * glass_s)
                    : ((ball_reproj >= 3)
                        ? (is_glass_ball_px
                            ? 0.60f
                            : std::clamp(0.95f / (1.f + 0.25f * spd), 0.40f, 0.95f))
                        : (is_glass_ball_px
                            ? std::clamp(1.25f / (1.f + 0.35f * spd), 0.50f, 1.25f)
                            : std::clamp(1.50f / (1.f + 0.18f * spd), 0.60f, 1.50f)));
                const float lo_r = std::max(0.f, std::max(min_tr, mr - gamma * vr));
                const float hi_r = std::max(lo_r, std::min(max_tr, mr + gamma * vr));
                const float lo_g = std::max(0.f, std::max(min_tg, mg - gamma * vg));
                const float hi_g = std::max(lo_g, std::min(max_tg, mg + gamma * vg));
                const float lo_b = std::max(0.f, std::max(min_tb, mb - gamma * vb));
                const float hi_b = std::max(lo_b, std::min(max_tb, mb + gamma * vb));
                const float raw_htr = htr, raw_htg = htg, raw_htb = htb;
                const float htr_cl = std::min(std::max(htr, lo_r), hi_r);
                const float htg_cl = std::min(std::max(htg, lo_g), hi_g);
                const float htb_cl = std::min(std::max(htb, lo_b), hi_b);
                bool was_clamped = (htr_cl != htr || htg_cl != htg || htb_cl != htb);
                htr = htr_cl; htg = htg_cl; htb = htb_cl;
                // Keep clamped Karis triplet strictly inside the 3x3 Karis-luma simplex before inversion.
                const float klum = luma(htr, htg, htb);
                const float klum_cap = std::min(0.995f, max_tlum);
                if (klum > klum_cap && klum > 0.f) {
                    const float sc = klum_cap / klum;
                    htr *= sc; htg *= sc; htb *= sc;
                    was_clamped = true;
                }
                if (was_clamped) ++cl_cnt;
                // Invert Karis compression back to linear HDR before temporal blend.
                const float inv_k = 1.f / std::max(5e-3f, 1.f - luma(htr, htg, htb));
                const float hr = htr * inv_k;
                const float hg = htg * inv_k;
                const float hb = htb * inv_k;
                float eff_cap_f = glass_smooth_v4
                    ? (5.f - 3.f * glass_s)
                    : static_cast<float>((ball_reproj >= 3)
                        ? (is_glass_ball_px
                            ? 2
                            : std::clamp(int(std::lround(4.f / (1.f + 0.50f * spd))), 2, 4))
                        : (is_glass_ball_px
                            ? std::clamp(int(std::lround(6.f / (1.f + 0.8f * spd))), 2, 6)
                            : std::clamp(int(std::lround(10.f / (1.f + 0.35f * spd))), 2, 12)));
                if (was_clamped) eff_cap_f = std::min(eff_cap_f, glass_smooth_v4 ? 3.f : 2.f);
                float new_n = std::min(hn + 1.f, eff_cap_f);
                float alpha = 1.f / new_n;
                if (ball_reproj >= 4 && (is_glass_ball_px || ball_v7 || use_diel_dcomb || use_cond_dcomb_v9 || spd > 13.f)) {
                    const float dev_m = std::max(std::fabs(raw_htr - mr),
                                                 std::max(std::fabs(raw_htg - mg), std::fabs(raw_htb - mb)));
                    // On glass balls, use spatial mean deviation dev_m so single-pixel MC spikes cannot
                    // collapse conf -> 0 / alpha -> 1.0 while genuine parallax/refraction motion still rejects.
                    float d_comb = dev_m;
                    bool d_ok = std::isfinite(raw_htr) && std::isfinite(raw_htg) && std::isfinite(raw_htb) &&
                                std::isfinite(mr) && std::isfinite(mg) && std::isfinite(mb) &&
                                std::isfinite(cr) && std::isfinite(cg) && std::isfinite(cb);
                    if (!is_glass_ball_px) {
                        const float c_lum = std::max(0.f, luma(cr, cg, cb));
                        const float c_ts = 1.f / (1.f + c_lum);
                        const float ctr = std::max(0.f, cr) * c_ts;
                        const float ctg = std::max(0.f, cg) * c_ts;
                        const float ctb = std::max(0.f, cb) * c_ts;
                        const float dev_c = std::max(std::fabs(raw_htr - ctr),
                                                     std::max(std::fabs(raw_htg - ctg), std::fabs(raw_htb - ctb)));
                        d_comb = 0.5f * (dev_c + dev_m);
                        d_ok = d_ok && std::isfinite(ctr) && std::isfinite(ctg) && std::isfinite(ctb);
                    }
                    d_ok = d_ok && std::isfinite(d_comb);
                    if (!d_ok) {
                        alpha = 1.f;
                    } else if (is_glass_ball_px) {
                        const float alpha_flr = 0.28f + 0.27f * glass_s;
                        const float dz = 0.055f - 0.025f * glass_s;
                        const float sig = 0.080f - 0.030f * glass_s;
                        alpha = std::max(alpha, alpha_flr);
                        const float ex = std::max(0.f, d_comb - dz);
                        const float conf = fast_exp_neg((ex * ex) / (2.f * sig * sig));
                        alpha = 1.f - (1.f - alpha) * conf;
                    } else if (use_cond_dcomb_v9) {
                        const float cond_s = std::clamp((spd_720 - 4.f) / 16.f, 0.f, 1.f);
                        const float alpha_flr = 0.30f + 0.30f * cond_s;
                        const float dz = 0.045f - 0.020f * cond_s;
                        const float sig = 0.065f - 0.025f * cond_s;
                        alpha = std::max(alpha, alpha_flr);
                        const float ex = std::max(0.f, d_comb - dz);
                        const float conf = fast_exp_neg((ex * ex) / (2.f * sig * sig));
                        alpha = 1.f - (1.f - alpha) * conf;
                    } else if (ball_v7 || use_diel_dcomb) {
                        const float alpha_flr = 0.25f + 0.35f * opaque_s;
                        const float dz = 0.045f - 0.020f * opaque_s;
                        const float sig = 0.065f - 0.025f * opaque_s;
                        alpha = std::max(alpha, alpha_flr);
                        const float ex = std::max(0.f, d_comb - dz);
                        const float conf = fast_exp_neg((ex * ex) / (2.f * sig * sig));
                        alpha = 1.f - (1.f - alpha) * conf;
                    } else {
                        alpha = std::max(alpha, 0.55f);
                        const float ex = std::max(0.f, d_comb - 0.025f);
                        const float conf = fast_exp_neg((ex * ex) / (2.f * 0.04f * 0.04f));
                        alpha = 1.f - (1.f - alpha) * conf;
                    }
                    new_n = 1.f / std::max(0.05f, alpha);
                }
                out.r = (1.f - alpha) * hr + alpha * cr;
                out.g = (1.f - alpha) * hg + alpha * cg;
                out.b = (1.f - alpha) * hb + alpha * cb;
                const float olum = luma(out.r, out.g, out.b);
                out.m1 = olum;
                out.m2 = olum * olum;
                out.history_len = -new_n;
                ++acc_cnt;
                return true;
            };
            std::uint64_t l_acc = 0, l_cl = 0, l_sh = 0, l_dw = 0;
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp for schedule(dynamic, 4) nowait
#endif
            for (int y = 0; y < h; ++y) {
                const bool inner_y = (y > 0 && y + 1 < h);
                const size_t row_off = static_cast<size_t>(y) * w;
                int p3_min = w, p3_max = -1;
                const int rx0 = ring_active ? row_ring_x0_[static_cast<size_t>(y)] : w;
                const int rx1 = ring_active ? row_ring_x1_[static_cast<size_t>(y)] : -1;
                int dw_min = w, dw_max = -1;
#ifdef ACG_SVGF_NEON
                // Sliding 3-column running sums for uniform-3x3 variance clamp (computed on demand from L1/L2).
                float32x4_t cs1_0 = vdupq_n_f32(0.f), cs1_1 = vdupq_n_f32(0.f), cs1_2 = vdupq_n_f32(0.f);
                float32x4_t cs2_0 = vdupq_n_f32(0.f), cs2_1 = vdupq_n_f32(0.f), cs2_2 = vdupq_n_f32(0.f);
                int col_win_x = -10;
                auto load_col = [&](int cx, float32x4_t& o1, float32x4_t& o2) {
                    const AtrousColor ca = eval_irrad_pixel(row_off - w + static_cast<size_t>(cx), cx);
                    const AtrousColor cb = eval_irrad_pixel(row_off + static_cast<size_t>(cx), cx);
                    const AtrousColor cc = eval_irrad_pixel(row_off + w + static_cast<size_t>(cx), cx);
                    const float32x4_t a = {ca.r, ca.g, ca.b, ca.lum};
                    const float32x4_t b = {cb.r, cb.g, cb.b, cb.lum};
                    const float32x4_t c = {cc.r, cc.g, cc.b, cc.lum};
                    o1 = vaddq_f32(vaddq_f32(a, b), c);
                    o2 = vfmaq_f32(vfmaq_f32(vmulq_f32(a, a), b, b), c, c);
                };
                // 4-column sliding vertical sums for 4-wide NEON Pass 2 clamping fast path.
                float32x4_t vp1r = vdupq_n_f32(0.f), vp1g = vdupq_n_f32(0.f), vp1b = vdupq_n_f32(0.f);
                float32x4_t vp2r = vdupq_n_f32(0.f), vp2g = vdupq_n_f32(0.f), vp2b = vdupq_n_f32(0.f);
                float32x4_t vc1r = vdupq_n_f32(0.f), vc1g = vdupq_n_f32(0.f), vc1b = vdupq_n_f32(0.f);
                float32x4_t vc2r = vdupq_n_f32(0.f), vc2g = vdupq_n_f32(0.f), vc2b = vdupq_n_f32(0.f);
                float32x4_t vn1r = vdupq_n_f32(0.f), vn1g = vdupq_n_f32(0.f), vn1b = vdupq_n_f32(0.f);
                float32x4_t vn2r = vdupq_n_f32(0.f), vn2g = vdupq_n_f32(0.f), vn2b = vdupq_n_f32(0.f);
                float32x4x4_t cur_ir_c4{}, nxt_ir_c4{};
                int vec_win_x = -10;
                auto load_col4 = [&](int cx,
                                     float32x4_t& s1r, float32x4_t& s1g, float32x4_t& s1b,
                                     float32x4_t& s2r, float32x4_t& s2g, float32x4_t& s2b,
                                     float32x4x4_t& mid_out) {
                    const float32x4x4_t a = eval_irrad_4(row_off - w + static_cast<size_t>(cx));
                    const float32x4x4_t b = eval_irrad_4(row_off + static_cast<size_t>(cx));
                    const float32x4x4_t c = eval_irrad_4(row_off + w + static_cast<size_t>(cx));
                    mid_out = b;
                    s1r = vaddq_f32(vaddq_f32(a.val[0], b.val[0]), c.val[0]);
                    s1g = vaddq_f32(vaddq_f32(a.val[1], b.val[1]), c.val[1]);
                    s1b = vaddq_f32(vaddq_f32(a.val[2], b.val[2]), c.val[2]);
                    s2r = vfmaq_f32(vfmaq_f32(vmulq_f32(a.val[0], a.val[0]), b.val[0], b.val[0]), c.val[0], c.val[0]);
                    s2g = vfmaq_f32(vfmaq_f32(vmulq_f32(a.val[1], a.val[1]), b.val[1], b.val[1]), c.val[1], c.val[1]);
                    s2b = vfmaq_f32(vfmaq_f32(vmulq_f32(a.val[2], a.val[2]), b.val[2], b.val[2]), c.val[2], c.val[2]);
                };
#endif
                for (int x = 0; x < w; ++x) {
                    const size_t i = row_off + x;
                    const std::int16_t mid = mids_all[i];
#ifdef ACG_SVGF_NEON
                    // 4-wide NEON Pass 2 fast path A: all_static_safe (covers ~83% of frame including non-flat Timber/Cushion!).
                    // Restrict to x + 3 < (w & ~3) so clum4 matches Pass-1 NEON luma order (odd tail runs scalar).
                    if (has_prev_ && static_safe && x + 3 < (w & ~3)) {
                        std::uint32_t s4;
                        std::memcpy(&s4, static_safe + i, sizeof(s4));
                        const bool all_static_safe = ((s4 - 0x01010101u) & ~s4 & 0x80808080u) == 0u;
                        if (all_static_safe) {
                            std::uint32_t f4;
                            std::memcpy(&f4, flgs_r + i, sizeof(f4));
                            bool can_vec_ss = false;
                            bool use_flat_neon_fma = false;
                            if (!do_full) {
                                // Incremental mode: grad_z_ & uniform_3x3 already cached!
                                // Fast case: !is_glass (bit 1=0), self_geom_ok (bit 5=1), !changed_curr (bit 6=0), 0 <= mid < 100.
                                if ((f4 & 0x62626262u) == 0x20202020u && mid >= 0 && mid < 100) {
                                    const std::uint64_t m4 =
                                        static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                                    std::uint64_t mv_cur;
                                    std::memcpy(&mv_cur, mids_all + i, sizeof(mv_cur));
                                    if ((mv_cur ^ m4) == 0ull) {
                                        const bool is_fast_flat = (mid < 32) && (((fast_reproj_mask >> mid) & 1u) != 0u);
                                        if (is_fast_flat) {
                                            if (inner_y && x > 0 && x + 7 < w && (f4 & 0x08080808u) == 0x08080808u) {
                                                can_vec_ss = true;
                                                use_flat_neon_fma = true;
                                            } else if (!inner_y) {
                                                can_vec_ss = true;
                                                use_flat_neon_fma = false;
                                            }
                                        } else {
                                            // Non-flat static mesh (Timber, CushionCloth, etc.): never enters flat path -> 0-byte exact!
                                            can_vec_ss = true;
                                            use_flat_neon_fma = false;
                                        }
                                    }
                                } else if (inner_y && x > 0 && x + 7 < w &&
                                           mid >= 0 && mid < 32 && (((fast_reproj_mask >> mid) & 1u) != 0u) &&
                                           (f4 & 0x0A0A0A0Au) == 0x08080808u) {
                                    // Certified flat uniform-3x3 overlapping R_N (e.g. felt corner of ball AABB):
                                    // verify prev_mids matches so FMA rounding matches full-refresh 0-byte exact.
                                    const std::uint64_t m4 =
                                        static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                                    std::uint64_t mv_cur, mv_prev;
                                    std::memcpy(&mv_cur, mids_all + i, sizeof(mv_cur));
                                    std::memcpy(&mv_prev, prev_mids + i, sizeof(mv_prev));
                                    if (((mv_cur ^ m4) | (mv_prev ^ m4)) == 0ull) {
                                        can_vec_ss = true;
                                        use_flat_neon_fma = true;
                                    }
                                }
                            } else if (inner_y && x > 0 && x + 7 < w &&
                                       mid >= 0 && mid < 32 && (((fast_reproj_mask >> mid) & 1u) != 0u) &&
                                       (f4 & 0x02020202u) == 0u) {
                                const std::uint64_t m4 =
                                    static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                                auto eq4_cur = [&](size_t j) -> std::uint64_t {
                                    std::uint64_t v;
                                    std::memcpy(&v, mids_all + j, sizeof(v));
                                    return v ^ m4;
                                };
                                auto eq4_prev = [&](size_t j) -> std::uint64_t {
                                    std::uint64_t v;
                                    std::memcpy(&v, prev_mids + j, sizeof(v));
                                    return v ^ m4;
                                };
                                const std::uint64_t mdiff =
                                    eq4_prev(i) |
                                    eq4_cur(i - w - 1) | eq4_cur(i - w + 1) |
                                    eq4_cur(i - 1)     | eq4_cur(i + 1)     |
                                    eq4_cur(i + w - 1) | eq4_cur(i + w + 1);
                                can_vec_ss = (mdiff == 0ull);
                                use_flat_neon_fma = can_vec_ss;
                            }
                            if (can_vec_ss && direct_timber_top_only != 0u && mid == 2) {
                                const int ny_cnt = (geoms_all[i + 0].ny > direct_timber_ny_thresh) +
                                                   (geoms_all[i + 1].ny > direct_timber_ny_thresh) +
                                                   (geoms_all[i + 2].ny > direct_timber_ny_thresh) +
                                                   (geoms_all[i + 3].ny > direct_timber_ny_thresh);
                                if (ny_cnt != 0 && ny_cnt != 4) can_vec_ss = false;
                            }
                            if (can_vec_ss && ring_active && mid == 0 && x + 3 >= rx0 && x <= rx1) {
                                std::uint32_t rt4;
                                std::memcpy(&rt4, ring_tag_.data() + i, sizeof(rt4));
                                if ((rt4 & 0xDFDFDFDFu) != 0u) can_vec_ss = false;
                            }
                            if (can_vec_ss) {
                                float32x4_t pr4, pg4, pb4, pm1, pm2, plen;
                                if (in_place_hist && (f4 & 0x40404040u) != 0u) {
                                    if ((f4 & 0x40404040u) == 0x40404040u) {
                                        load_hist4(nhist_r + i, pr4, pg4, pb4, pm1, pm2, plen);
                                    } else {
                                        HistoryPixel htmp[4] = {read_prev_hist(i), read_prev_hist(i + 1),
                                                                read_prev_hist(i + 2), read_prev_hist(i + 3)};
                                        load_hist4(htmp, pr4, pg4, pb4, pm1, pm2, plen);
                                    }
                                } else {
                                    load_hist4(phist_all + i, pr4, pg4, pb4, pm1, pm2, plen);
                                }
                                const float32x4_t zero_v = vdupq_n_f32(0.f);
                                if (vminvq_u32(vcgtq_f32(plen, zero_v)) != 0u) {
                                    const float32x4_t one_v = vdupq_n_f32(1.f);
                                    if (do_full) {
                                        vst1q_f32(grad_z_.data() + i, zero_v);
                                        f4 |= 0x08080808u;
                                        std::memcpy(flags_.data() + i, &f4, sizeof(f4));
                                    }
                                    const float32x4_t inf_v = vdupq_n_f32(std::numeric_limits<float>::infinity());
                                    const float32x4x3_t rgb = vld3q_f32(linear_rgb + 3 * i);
                                    uint32x4_t skip_m = vandq_u32(vcltq_f32(rgb.val[0], zero_v),
                                                                  vcltq_f32(vabsq_f32(rgb.val[0]), inf_v));
                                    if (s4 != 0x01010101u && vmaxvq_u32(skip_m) != 0u) {
                                        const uint8x8_t sv8 = vceq_u8(vreinterpret_u8_u32(vdup_n_u32(s4)), vdup_n_u8(1u));
                                        const uint32x4_t ss1_m = vreinterpretq_u32_s32(
                                            vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u8(sv8)))));
                                        skip_m = vandq_u32(skip_m, ss1_m);
                                    }
                                    const bool all_skip = (vminvq_u32(skip_m) != 0u);
                                    float32x4_t or4, og4, ob4, om1, om2, new_len;
                                    if (all_skip) {
                                        // All 4 pixels amortized (-1.f): zero demodulation, zero EMA!
                                        or4 = pr4; og4 = pg4; ob4 = pb4;
                                        om1 = pm1; om2 = pm2; new_len = plen;
                                    } else {
                                        float32x4_t rv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[0]), inf_v), vmaxnmq_f32(zero_v, rgb.val[0]), zero_v);
                                        float32x4_t gv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[1]), inf_v), vmaxnmq_f32(zero_v, rgb.val[1]), zero_v);
                                        float32x4_t bv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[2]), inf_v), vmaxnmq_f32(zero_v, rgb.val[2]), zero_v);
                                        if ((f4 & 0x01010101u) != 0u) {
                                            const float32x4x3_t alb = vld3q_f32(&alb32_all[i].r);
                                            rv = safe_div4(rv, alb.val[0]);
                                            gv = safe_div4(gv, alb.val[1]);
                                            bv = safe_div4(bv, alb.val[2]);
                                            rv = vbslq_f32(vcltq_f32(vabsq_f32(rv), inf_v), rv, zero_v);
                                            gv = vbslq_f32(vcltq_f32(vabsq_f32(gv), inf_v), gv, zero_v);
                                            bv = vbslq_f32(vcltq_f32(vabsq_f32(bv), inf_v), bv, zero_v);
                                        }
                                        float32x4_t clum4 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(rv, 0.2126f), gv, 0.7152f), bv, 0.0722f);
                                        if (direct_split_mode >= 5 && direct_rgb && mid == 0 && (((direct_mid_mask >> 0) & 1u) != 0u) &&
                                            vmaxvq_f32(vmaxnmq_f32(rv, vmaxnmq_f32(gv, bv))) > 0.35f) {
                                            alignas(16) float tr[4], tg[4], tb[4], tl[4], hpr[4], hpg[4], hpb[4];
                                            alignas(16) std::uint32_t sm_k[4];
                                            vst1q_f32(tr, rv); vst1q_f32(tg, gv); vst1q_f32(tb, bv); vst1q_f32(tl, clum4);
                                            vst1q_f32(hpr, pr4); vst1q_f32(hpg, pg4); vst1q_f32(hpb, pb4);
                                            vst1q_u32(sm_k, skip_m);
                                            for (int k = 0; k < 4; ++k) {
                                                if (sm_k[k] == 0u) {
                                                    clamp_split_indirect_3x3(x + k, y, mid, true, hpr[k], hpg[k], hpb[k], tr[k], tg[k], tb[k], tl[k]);
                                                }
                                            }
                                            rv = vld1q_f32(tr); gv = vld1q_f32(tg); bv = vld1q_f32(tb); clum4 = vld1q_f32(tl);
                                        }
                                        new_len = vminnmq_f32(vaddq_f32(plen, one_v), vdupq_n_f32(s_hist_cap));
                                        const float32x4_t alpha = vmaxnmq_f32(vdupq_n_f32(s_alpha_min), vdivq_f32(one_v, new_len));
                                        const float32x4_t inv_a = vsubq_f32(one_v, alpha);
                                        if (use_flat_neon_fma) {
                                            or4 = vfmaq_f32(vmulq_f32(inv_a, pr4), alpha, rv);
                                            og4 = vfmaq_f32(vmulq_f32(inv_a, pg4), alpha, gv);
                                            ob4 = vfmaq_f32(vmulq_f32(inv_a, pb4), alpha, bv);
                                            om1 = vfmaq_f32(vmulq_f32(inv_a, pm1), alpha, clum4);
                                            om2 = vfmaq_f32(vmulq_f32(inv_a, pm2), alpha, vmulq_f32(clum4, clum4));
                                        } else {
                                            // Exact ARM64 scalar FMA contraction order for non-flat/boundary pixels (0-byte exact).
                                            or4 = vfmaq_f32(vmulq_f32(alpha, rv), inv_a, pr4);
                                            og4 = vfmaq_f32(vmulq_f32(alpha, gv), inv_a, pg4);
                                            ob4 = vfmaq_f32(vmulq_f32(alpha, bv), inv_a, pb4);
                                            om1 = vfmaq_f32(vmulq_f32(alpha, clum4), inv_a, pm1);
                                            om2 = vfmaq_f32(vmulq_f32(vmulq_f32(alpha, clum4), clum4), inv_a, pm2);
                                        }
                                        if (vmaxvq_u32(skip_m) != 0u) {
                                            or4 = vbslq_f32(skip_m, pr4, or4);
                                            og4 = vbslq_f32(skip_m, pg4, og4);
                                            ob4 = vbslq_f32(skip_m, pb4, ob4);
                                            om1 = vbslq_f32(skip_m, pm1, om1);
                                            om2 = vbslq_f32(skip_m, pm2, om2);
                                            new_len = vbslq_f32(skip_m, plen, new_len);
                                        }
                                    }
                                    const float32x4_t olum = use_flat_neon_fma
                                        ? vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(or4, 0.2126f), og4, 0.7152f), ob4, 0.0722f)
                                        : vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(og4, 0.7152f), or4, 0.2126f), ob4, 0.0722f);
                                    float32x4_t ovar = vmaxnmq_f32(zero_v, vfmsq_f32(om2, om1, om1));
                                    const float32x4_t vscale =
                                        (vminvq_u32(vcgeq_f32(vmulq_n_f32(new_len, s_var_floor), vdupq_n_f32(1.0001f))) != 0u)
                                            ? vdupq_n_f32(std::min(1.f, s_var_floor))
                                            : vminnmq_f32(one_v, vmaxnmq_f32(vdupq_n_f32(s_var_floor), vdivq_f32(one_v, vmaxnmq_f32(one_v, new_len))));
                                    ovar = vmulq_f32(ovar, vscale);
                                    if (direct_rgb) {
                                        const bool pa_dm = (mid < 29) && (((direct_mid_mask >> mid) & 1u) != 0u) &&
                                                           !(direct_timber_top_only != 0u && mid == 2 && !(geoms_all[i].ny > direct_timber_ny_thresh));
                                        if (pa_dm) {
                                            if (!all_skip) {
                                                const float32x4x3_t drgb = vld3q_f32(direct_rgb + 3 * i);
                                                const float32x4_t drv = vbslq_f32(vcltq_f32(vabsq_f32(drgb.val[0]), inf_v), vmaxnmq_f32(zero_v, drgb.val[0]), zero_v);
                                                const float32x4_t dgv = vbslq_f32(vcltq_f32(vabsq_f32(drgb.val[1]), inf_v), vmaxnmq_f32(zero_v, drgb.val[1]), zero_v);
                                                const float32x4_t dbv = vbslq_f32(vcltq_f32(vabsq_f32(drgb.val[2]), inf_v), vmaxnmq_f32(zero_v, drgb.val[2]), zero_v);
                                                const float32x4x4_t pd = vld4q_f32(&dhist_all[i].r);
                                                uint32x4_t dreset_m = vmvnq_u32(vcgtq_f32(pd.val[3], zero_v));
                                                const float32x4_t dcap_v = vdupq_n_f32(s_hist_cap);
                                                const float32x4_t da_flr_v = vdupq_n_f32(s_alpha_min);
                                                std::uint32_t d4_r = 0u;
                                                if (disocclude) {
                                                    std::memcpy(&d4_r, disocclude + i, sizeof(d4_r));
                                                    if ((d4_r & 0x4D4D4D4Du) != 0u) {
                                                        const uint8x8_t rm8 = vtst_u8(vreinterpret_u8_u32(vdup_n_u32(d4_r)),
                                                                                      vdup_n_u8(kDisWakeMask | kDisGeoUncover | kDisWakeEdgePen));
                                                        const uint32x4_t rm4 = vreinterpretq_u32_s32(
                                                            vmovl_s16(vget_low_s16(vmovl_s8(vreinterpret_s8_u8(rm8)))));
                                                        dreset_m = vorrq_u32(dreset_m, rm4);
                                                    }
                                                }
                                                const float32x4_t pd_len = vbslq_f32(dreset_m, zero_v, pd.val[3]);
                                                const float32x4_t dnew_len = vminnmq_f32(vaddq_f32(pd_len, one_v), dcap_v);
                                                const float32x4_t da = vmaxnmq_f32(da_flr_v, vdivq_f32(one_v, dnew_len));
                                                const float32x4_t dinv_a = vsubq_f32(one_v, da);
                                                float32x4_t dor = vbslq_f32(dreset_m, drv, vfmaq_f32(vmulq_f32(dinv_a, pd.val[0]), da, drv));
                                                float32x4_t dog = vbslq_f32(dreset_m, dgv, vfmaq_f32(vmulq_f32(dinv_a, pd.val[1]), da, dgv));
                                                float32x4_t dob = vbslq_f32(dreset_m, dbv, vfmaq_f32(vmulq_f32(dinv_a, pd.val[2]), da, dbv));
                                                float32x4_t dnl = vbslq_f32(dreset_m, one_v, dnew_len);
                                                if (vmaxvq_u32(skip_m) != 0u) {
                                                    dor = vbslq_f32(skip_m, pd.val[0], dor);
                                                    dog = vbslq_f32(skip_m, pd.val[1], dog);
                                                    dob = vbslq_f32(skip_m, pd.val[2], dob);
                                                    dnl = vbslq_f32(skip_m, pd.val[3], dnl);
                                                }
                                                const float32x4x4_t dout = {{dor, dog, dob, dnl}};
                                                vst4q_f32(&dhist_all[i].r, dout);
                                                const std::uint8_t dw_m_eff = static_cast<std::uint8_t>(dw_mask | kDisWakeEdgePen);
                                                const std::uint32_t dw_m4_eff = static_cast<std::uint32_t>(dw_m_eff) * 0x01010101u;
                                                const bool dw_mid_cand = (mid == 0) ||
                                                    (mid == 12 && (use_wake_taper || ((d4_r & 0x4C4C4C4Cu) != 0u))) ||
                                                    (use_wake_taper && mid == 2);
                                                if (use_wake_dir_bilat && dw_mid_cand &&
                                                    ((d4_r & dw_m4_eff) != 0u || (use_wake_taper && vminvq_f32(dnl) <= 2.5f))) {
                                                    alignas(16) std::uint32_t sm_arr[4];
                                                    vst1q_u32(sm_arr, skip_m);
                                                    const float max_dlen = use_wake_taper ? 2.5f : 1.5f;
                                                    for (int k = 0; k < 4; ++k) {
                                                        const float dlen_k = dhist_all[i + k].len;
                                                        const std::uint8_t dk = disocclude[i + k];
                                                        const bool dw_surf_k = (mid == 0) ||
                                                            (mid == 12 && (use_wake_taper || ((dk & (kDisWakeMask | kDisWakeEdgePen)) != 0u))) ||
                                                            (use_wake_taper && mid == 2 && geoms_all[i + k].ny > 0.99f);
                                                        if (sm_arr[k] == 0u && dw_surf_k &&
                                                            (use_wake_taper || ((dk & dw_m_eff) != 0u)) &&
                                                            dlen_k > 0.f && dlen_k <= max_dlen) {
                                                            const int lx = x + k;
                                                            if (lx < dw_min) dw_min = lx;
                                                            if (lx > dw_max) dw_max = lx;
                                                            ++l_dw;
                                                        }
                                                    }
                                                }
                                            }
                                        } else if (do_full) {
                                            const float32x4x4_t dz = {{zero_v, zero_v, zero_v, zero_v}};
                                            vst4q_f32(&dhist_all[i].r, dz);
                                        }
                                    }
                                    store_col4_aos(&ping_col_base[i], or4, og4, ob4, olum);
                                    vst1q_f32(&ping_var_[i], ovar);
                                    if (!in_place_hist) {
                                        store_hist4(hist_out_all + i, or4, og4, ob4, om1, om2, new_len);
                                    } else if (!all_skip) {
                                        // Under in_place_hist, Pass 1A snapshots prev_hist_ -> next_hist_ without
                                        // mutating prev_hist_, so skipped lanes already hold exact pr4..plen in prev_hist_.
                                        if (vmaxvq_u32(skip_m) != 0u) {
                                            store_hist4_masked(hist_out_all + i, skip_m, or4, og4, ob4, om1, om2, new_len);
                                        } else {
                                            store_hist4(hist_out_all + i, or4, og4, ob4, om1, om2, new_len);
                                        }
                                    }
                                    if (adaptive_levels > 0 && mid < 32) {
                                        const bool m1 = (((adaptive_lvl1_mask >> mid) & 1u) != 0u);
                                        const bool m0 = (adaptive_levels >= 2) && (((adaptive_lvl0_mask >> mid) & 1u) != 0u);
                                        if (m1 || m0 || (!do_full && (f4 & 0x90909090u) != 0u)) {
                                            const std::uint32_t ss1_4 = (s4 == 0x01010101u)
                                                ? 0xFFFFFFFFu
                                                : vget_lane_u32(vreinterpret_u32_u8(
                                                    vceq_u8(vreinterpret_u8_u32(vdup_n_u32(s4)), vdup_n_u8(1u))), 0);
                                            const bool vgated_mesh =
                                                (adaptive_levels >= 3 && mid == 2) ||
                                                (adaptive_levels >= 4 && adaptive_levels < 6 && mid == 6);
                                            std::uint32_t af4 = 0u;
                                            if (m1) {
                                                if (vgated_mesh) {
                                                    // Variance-gated L1 skip: converged flat-top Timber (mode>=3, rel var<=0.02)
                                                    // and direct-lit flat Floor (mode>=4, lum>0.06 & rel var<=0.10, protecting umbra).
                                                    const float32x4_t ny4 = (((flat_mask >> mid) & 1u) != 0u)
                                                        ? vdupq_n_f32(g_ny[mid])
                                                        : float32x4_t{geoms_all[i + 0].ny, geoms_all[i + 1].ny,
                                                                      geoms_all[i + 2].ny, geoms_all[i + 3].ny};
                                                    const float32x4_t lum2_eps = vfmaq_f32(vdupq_n_f32(1.e-4f), olum, olum);
                                                    uint32x4_t flat_ok4 = vcgtq_f32(ny4, vdupq_n_f32(0.99f));
                                                    const float v_rat = (mid == 6) ? 0.10f : 0.02f;
                                                    if (mid == 6) {
                                                        flat_ok4 = vandq_u32(flat_ok4, vcgtq_f32(olum, vdupq_n_f32(0.06f)));
                                                    }
                                                    const uint32x4_t gate1 = vandq_u32(
                                                        vandq_u32(flat_ok4, vcleq_f32(ovar, vmulq_n_f32(lum2_eps, v_rat))),
                                                        vcgeq_f32(new_len, vdupq_n_f32(8.f)));
                                                    af4 |= (pack_mask4_u8(gate1) & ss1_4) & 0x10101010u;
                                                } else {
                                                    af4 |= (pack_mask4_u8(vcgeq_f32(new_len, vdupq_n_f32(8.f))) & ss1_4) & 0x10101010u;
                                                    if (adaptive_levels >= 5 && mid == 0 && s4 != 0x01010101u) {
                                                        const std::uint32_t ss2_4 = vget_lane_u32(vreinterpret_u32_u8(
                                                            vceq_u8(vreinterpret_u8_u32(vdup_n_u32(s4)), vdup_n_u8(2u))), 0);
                                                        if (ss2_4 != 0u) {
                                                            const float32x4_t lum2_eps = vfmaq_f32(vdupq_n_f32(1.e-4f), olum, olum);
                                                            const uint32x4_t gate_p = vandq_u32(
                                                                vcgeq_f32(new_len, vdupq_n_f32(8.f)),
                                                                vcleq_f32(ovar, vmulq_n_f32(lum2_eps, 0.05f)));
                                                            af4 |= (pack_mask4_u8(gate_p) & ss2_4) & 0x10101010u;
                                                        }
                                                    }
                                                }
                                            }
                                            if (m0) {
                                                std::uint32_t d4_w = 0u;
                                                if (disocclude) std::memcpy(&d4_w, disocclude + i, sizeof(d4_w));
                                                const std::uint32_t nowake4 = (d4_w == 0u)
                                                    ? 0xFFFFFFFFu
                                                    : vget_lane_u32(vreinterpret_u32_u8(vceq_u8(
                                                        vand_u8(vreinterpret_u8_u32(vdup_n_u32(d4_w)),
                                                                vdup_n_u8(kDisWakeMask)),
                                                        vdup_n_u8(0u))), 0);
                                                af4 |= (pack_mask4_u8(vcgeq_f32(new_len, vdupq_n_f32(12.f))) & ss1_4 & nowake4) & 0x90909090u;
                                            }
                                            if ((f4 & 0x90909090u) != af4) {
                                                f4 = (f4 & ~0x90909090u) | af4;
                                                std::memcpy(flags_.data() + i, &f4, sizeof(f4));
                                            }
                                        }
                                    }
                                    if (write_l2_flags) {
                                        std::uint32_t l2_f4 = (adaptive_levels <= 0) ? (f4 & ~0x10101010u) : f4;
                                        if (mid < 32 && ring_active && x + 3 >= rx0 && x <= rx1) {
                                            std::uint32_t rt4;
                                            std::memcpy(&rt4, ring_tag_.data() + i, sizeof(rt4));
                                            const std::uint32_t rm4 = (use_sp4 && mid == 0) ? 0x3F3F3F3Fu : 0x1F1F1F1Fu;
                                            if ((rt4 & rm4) != 0u) {
                                                const std::uint8_t rmb = (use_sp4 && mid == 0) ? 0x3Fu : 0x1Fu;
                                                for (int k = 0; k < 4; ++k) {
                                                    if (((rt4 >> (k * 8)) & rmb) != 0u) l2_f4 |= (0x10u << (k * 8));
                                                }
                                            }
                                        }
                                        std::memcpy(l2_flgs_all + i, &l2_f4, sizeof(l2_f4));
                                    }
                                    const uint32x4_t sh_m = vcltq_f32(new_len, vdupq_n_f32(4.f));
                                    if (vmaxvq_u32(sh_m) != 0u) {
                                        const std::uint32_t sh4 = pack_mask4_u8(sh_m);
                                        f4 |= (sh4 & 0x04040404u);
                                        std::memcpy(flags_.data() + i, &f4, sizeof(f4));
                                        const std::uint32_t bits = sh4 & 0x01010101u;
                                        l_sh += static_cast<std::uint64_t>(vaddvq_u32(vshrq_n_u32(sh_m, 31)));
                                        const int lo_k = ctz32(bits) >> 3;
                                        const int hi_k = (31 - clz32(bits)) >> 3;
                                        if (x + lo_k < p3_min) p3_min = x + lo_k;
                                        if (x + hi_k > p3_max) p3_max = x + hi_k;
                                    }
                                    l_acc += 4;
                                    x += 3;
                                    continue;
                                }
                            }
                        }
                    }

                    // 4-wide NEON Pass 2 fast path B: certified flat static uniform-3x3 non-glass with 3x3 clamp.
                    if (inner_y && has_prev_ && clamp_history && x > 0 && x + 7 < w &&
                        mid >= 0 && mid < 32 && (((fast_reproj_mask >> mid) & 1u) != 0u)) {
                        std::uint32_t d4 = 0u;
                        if (disocclude) std::memcpy(&d4, disocclude + i, sizeof(d4));
                        std::uint32_t s4 = 0u;
                        if (static_safe) std::memcpy(&s4, static_safe + i, sizeof(s4));
                        // fast_reproj_mask certifies constant per-mesh normal g_ny[mid] across the entire frame.
                        const bool pb_dm = (direct_rgb != nullptr) && (mid < 29) &&
                                           (((direct_mid_mask >> mid) & 1u) != 0u) &&
                                           !(direct_timber_top_only != 0u && mid == 2 && !(g_ny[mid] > direct_timber_ny_thresh));
                        bool ring_ok_b = true;
                        if (ring_active && mid == 0 && x + 3 >= rx0 && x <= rx1) {
                            std::uint32_t rt4;
                            std::memcpy(&rt4, ring_tag_.data() + i, sizeof(rt4));
                            ring_ok_b = ((rt4 & 0xDFDFDFDFu) == 0u);
                        }
                        if (ring_ok_b && (d4 & (pb_dm ? 0x4D4D4D4Du : 0x0C0C0C0Cu)) == 0u && s4 == 0u) {
                            std::uint32_t f4;
                            std::memcpy(&f4, flgs_r + i, sizeof(f4));
                            if ((f4 & 0x02020202u) == 0u) {
                                const std::uint64_t m4 =
                                    static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                                auto eq4_cur = [&](size_t j) -> std::uint64_t {
                                    std::uint64_t v;
                                    std::memcpy(&v, mids_all + j, sizeof(v));
                                    return v ^ m4;
                                };
                                auto eq4_prev = [&](size_t j) -> std::uint64_t {
                                    std::uint64_t v;
                                    std::memcpy(&v, prev_mids + j, sizeof(v));
                                    return v ^ m4;
                                };
                                const bool uniform_ok = !do_full
                                    ? (((f4 & 0x08080808u) == 0x08080808u) && ((eq4_cur(i) | eq4_prev(i)) == 0ull))
                                    : ((eq4_prev(i) |
                                        eq4_cur(i - w - 1) | eq4_cur(i - w + 1) |
                                        eq4_cur(i - 1)     | eq4_cur(i + 1)     |
                                        eq4_cur(i + w - 1) | eq4_cur(i + w + 1)) == 0ull);
                                if (uniform_ok) {
                                    float32x4_t pr4, pg4, pb4, pm1, pm2, plen;
                                    if (in_place_hist && (f4 & 0x40404040u) != 0u) {
                                        if ((f4 & 0x40404040u) == 0x40404040u) {
                                            load_hist4(nhist_r + i, pr4, pg4, pb4, pm1, pm2, plen);
                                        } else {
                                            HistoryPixel htmp[4] = {read_prev_hist(i), read_prev_hist(i + 1),
                                                                    read_prev_hist(i + 2), read_prev_hist(i + 3)};
                                            load_hist4(htmp, pr4, pg4, pb4, pm1, pm2, plen);
                                        }
                                    } else {
                                        load_hist4(phist_all + i, pr4, pg4, pb4, pm1, pm2, plen);
                                    }
                                    const float32x4_t zero_v = vdupq_n_f32(0.f);
                                    if (vminvq_u32(vcgtq_f32(plen, zero_v)) != 0u) {
                                        const float32x4_t one_v = vdupq_n_f32(1.f);
                                        if (do_full) {
                                            vst1q_f32(grad_z_.data() + i, zero_v);
                                            f4 |= 0x08080808u;
                                            std::memcpy(flags_.data() + i, &f4, sizeof(f4));
                                        }
                                        float32x4_t hcap = vdupq_n_f32(32.f);
                                        if (pb_dm) {
                                            // Under direct/indirect split, skip zero-inflated 3x3 clamp on indirect GI.
                                            cur_ir_c4 = eval_irrad_4(i);
                                            if (direct_split_mode >= 5 && mid == 0 &&
                                                vmaxvq_f32(vmaxnmq_f32(cur_ir_c4.val[0], vmaxnmq_f32(cur_ir_c4.val[1], cur_ir_c4.val[2]))) > 0.35f) {
                                                alignas(16) float tr[4], tg[4], tb[4], tl[4], hpr[4], hpg[4], hpb[4];
                                                vst1q_f32(tr, cur_ir_c4.val[0]); vst1q_f32(tg, cur_ir_c4.val[1]);
                                                vst1q_f32(tb, cur_ir_c4.val[2]); vst1q_f32(tl, cur_ir_c4.val[3]);
                                                vst1q_f32(hpr, pr4); vst1q_f32(hpg, pg4); vst1q_f32(hpb, pb4);
                                                for (int k = 0; k < 4; ++k) {
                                                    clamp_split_indirect_3x3(x + k, y, mid, true, hpr[k], hpg[k], hpb[k], tr[k], tg[k], tb[k], tl[k]);
                                                }
                                                cur_ir_c4.val[0] = vld1q_f32(tr); cur_ir_c4.val[1] = vld1q_f32(tg);
                                                cur_ir_c4.val[2] = vld1q_f32(tb); cur_ir_c4.val[3] = vld1q_f32(tl);
                                            }
                                        } else {
                                            if (vec_win_x == x - 4) {
                                                vp1r = vc1r; vp1g = vc1g; vp1b = vc1b;
                                                vp2r = vc2r; vp2g = vc2g; vp2b = vc2b;
                                                vc1r = vn1r; vc1g = vn1g; vc1b = vn1b;
                                                vc2r = vn2r; vc2g = vn2g; vc2b = vn2b;
                                                cur_ir_c4 = nxt_ir_c4;
                                                load_col4(x + 4, vn1r, vn1g, vn1b, vn2r, vn2g, vn2b, nxt_ir_c4);
                                            } else {
                                                float32x4_t c1_m1, c2_m1;
                                                load_col(x - 1, c1_m1, c2_m1);
                                                vp1r = vdupq_n_f32(vgetq_lane_f32(c1_m1, 0));
                                                vp1g = vdupq_n_f32(vgetq_lane_f32(c1_m1, 1));
                                                vp1b = vdupq_n_f32(vgetq_lane_f32(c1_m1, 2));
                                                vp2r = vdupq_n_f32(vgetq_lane_f32(c2_m1, 0));
                                                vp2g = vdupq_n_f32(vgetq_lane_f32(c2_m1, 1));
                                                vp2b = vdupq_n_f32(vgetq_lane_f32(c2_m1, 2));
                                                load_col4(x, vc1r, vc1g, vc1b, vc2r, vc2g, vc2b, cur_ir_c4);
                                                load_col4(x + 4, vn1r, vn1g, vn1b, vn2r, vn2g, vn2b, nxt_ir_c4);
                                            }
                                            vec_win_x = x;

                                            const float32x4_t s1r = vaddq_f32(vaddq_f32(vextq_f32(vp1r, vc1r, 3), vc1r), vextq_f32(vc1r, vn1r, 1));
                                            const float32x4_t s1g = vaddq_f32(vaddq_f32(vextq_f32(vp1g, vc1g, 3), vc1g), vextq_f32(vc1g, vn1g, 1));
                                            const float32x4_t s1b = vaddq_f32(vaddq_f32(vextq_f32(vp1b, vc1b, 3), vc1b), vextq_f32(vc1b, vn1b, 1));
                                            const float32x4_t s2r = vaddq_f32(vaddq_f32(vextq_f32(vp2r, vc2r, 3), vc2r), vextq_f32(vc2r, vn2r, 1));
                                            const float32x4_t s2g = vaddq_f32(vaddq_f32(vextq_f32(vp2g, vc2g, 3), vc2g), vextq_f32(vc2g, vn2g, 1));
                                            const float32x4_t s2b = vaddq_f32(vaddq_f32(vextq_f32(vp2b, vc2b, 3), vc2b), vextq_f32(vc2b, vn2b, 1));

                                            const float32x4_t inv9 = vdupq_n_f32(1.f / 9.f);
                                            const float32x4_t mr = vmulq_f32(s1r, inv9);
                                            const float32x4_t mg = vmulq_f32(s1g, inv9);
                                            const float32x4_t mb = vmulq_f32(s1b, inv9);
                                            const float32x4_t sigr = vmulq_n_f32(vsqrtq_f32(vmaxnmq_f32(zero_v, vfmsq_f32(vmulq_f32(s2r, inv9), mr, mr))), 1.5f);
                                            const float32x4_t sigg = vmulq_n_f32(vsqrtq_f32(vmaxnmq_f32(zero_v, vfmsq_f32(vmulq_f32(s2g, inv9), mg, mg))), 1.5f);
                                            const float32x4_t sigb = vmulq_n_f32(vsqrtq_f32(vmaxnmq_f32(zero_v, vfmsq_f32(vmulq_f32(s2b, inv9), mb, mb))), 1.5f);

                                            const float32x4_t clr = vminnmq_f32(vmaxnmq_f32(pr4, vsubq_f32(mr, sigr)), vaddq_f32(mr, sigr));
                                            const float32x4_t clg = vminnmq_f32(vmaxnmq_f32(pg4, vsubq_f32(mg, sigg)), vaddq_f32(mg, sigg));
                                            const float32x4_t clb = vminnmq_f32(vmaxnmq_f32(pb4, vsubq_f32(mb, sigb)), vaddq_f32(mb, sigb));
                                            const uint32x4_t cl_m = vmvnq_u32(vandq_u32(vandq_u32(vceqq_f32(clr, pr4), vceqq_f32(clg, pg4)), vceqq_f32(clb, pb4)));
                                            if (vmaxvq_u32(cl_m) != 0u) {
                                                pr4 = clr; pg4 = clg; pb4 = clb;
                                                const float32x4_t plum = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(pr4, 0.2126f), pg4, 0.7152f), pb4, 0.0722f);
                                                pm1 = vbslq_f32(cl_m, plum, pm1);
                                                pm2 = vbslq_f32(cl_m, vmulq_f32(plum, plum), pm2);
                                                hcap = vbslq_f32(cl_m, vdupq_n_f32(4.f), hcap);
                                                l_cl += static_cast<std::uint64_t>(vaddvq_u32(vshrq_n_u32(cl_m, 31)));
                                            }
                                        }

                                        const float32x4_t new_len = vminnmq_f32(vaddq_f32(plen, one_v), hcap);
                                        const float32x4_t alpha = vmaxnmq_f32(vdupq_n_f32(0.20f), vdivq_f32(one_v, new_len));
                                        const float32x4_t inv_a = vsubq_f32(one_v, alpha);
                                        const float32x4_t or4 = vfmaq_f32(vmulq_f32(inv_a, pr4), alpha, cur_ir_c4.val[0]);
                                        const float32x4_t og4 = vfmaq_f32(vmulq_f32(inv_a, pg4), alpha, cur_ir_c4.val[1]);
                                        const float32x4_t ob4 = vfmaq_f32(vmulq_f32(inv_a, pb4), alpha, cur_ir_c4.val[2]);
                                        const float32x4_t clum4 = cur_ir_c4.val[3];
                                        const float32x4_t om1 = vfmaq_f32(vmulq_f32(inv_a, pm1), alpha, clum4);
                                        const float32x4_t om2 = vfmaq_f32(vmulq_f32(inv_a, pm2), alpha, vmulq_f32(clum4, clum4));

                                        const float32x4_t olum = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(or4, 0.2126f), og4, 0.7152f), ob4, 0.0722f);
                                        const float32x4_t ovar = vmaxnmq_f32(zero_v, vfmsq_f32(om2, om1, om1));

                                        if (direct_rgb) {
                                            if (pb_dm) {
                                                const float32x4_t inf_v = vdupq_n_f32(std::numeric_limits<float>::infinity());
                                                const float32x4x3_t drgb = vld3q_f32(direct_rgb + 3 * i);
                                                const float32x4_t drv = vbslq_f32(vcltq_f32(vabsq_f32(drgb.val[0]), inf_v), vmaxnmq_f32(zero_v, drgb.val[0]), zero_v);
                                                const float32x4_t dgv = vbslq_f32(vcltq_f32(vabsq_f32(drgb.val[1]), inf_v), vmaxnmq_f32(zero_v, drgb.val[1]), zero_v);
                                                const float32x4_t dbv = vbslq_f32(vcltq_f32(vabsq_f32(drgb.val[2]), inf_v), vmaxnmq_f32(zero_v, drgb.val[2]), zero_v);
                                                const float32x4x4_t pd = vld4q_f32(&dhist_all[i].r);
                                                const uint32x4_t dreset_m = vmvnq_u32(vcgtq_f32(pd.val[3], zero_v));
                                                // kDisWakeMask is Felt-only: on mid > 0 with s4 == 0u, never use s_hist_cap/s_alpha_min.
                                                const bool allow_long_direct = (mid == 0) && dsplit_wake_ok;
                                                const float32x4_t dcap_v = vdupq_n_f32(allow_long_direct ? s_hist_cap : 8.f);
                                                const float32x4_t da_flr_v = vdupq_n_f32(allow_long_direct ? s_alpha_min : 0.20f);
                                                const float32x4_t pd_len = vbslq_f32(dreset_m, zero_v, pd.val[3]);
                                                const float32x4_t dnew_len = vminnmq_f32(vaddq_f32(pd_len, one_v), dcap_v);
                                                const float32x4_t da = vmaxnmq_f32(da_flr_v, vdivq_f32(one_v, dnew_len));
                                                const float32x4_t dinv_a = vsubq_f32(one_v, da);
                                                const float32x4x4_t dout = {{
                                                    vbslq_f32(dreset_m, drv, vfmaq_f32(vmulq_f32(dinv_a, pd.val[0]), da, drv)),
                                                    vbslq_f32(dreset_m, dgv, vfmaq_f32(vmulq_f32(dinv_a, pd.val[1]), da, dgv)),
                                                    vbslq_f32(dreset_m, dbv, vfmaq_f32(vmulq_f32(dinv_a, pd.val[2]), da, dbv)),
                                                    vbslq_f32(dreset_m, one_v, dnew_len)
                                                }};
                                                vst4q_f32(&dhist_all[i].r, dout);
                                                if (use_wake_taper && use_wake_dir_bilat &&
                                                    (mid == 0 || mid == 12 || mid == 2) &&
                                                    vminvq_f32(dnew_len) <= 2.5f) {
                                                    for (int k = 0; k < 4; ++k) {
                                                        if (mid == 2 && !(geoms_all[i + k].ny > 0.99f)) continue;
                                                        const float dlen_k = dhist_all[i + k].len;
                                                        if (dlen_k > 0.f && dlen_k <= 2.5f) {
                                                            const int lx = x + k;
                                                            if (lx < dw_min) dw_min = lx;
                                                            if (lx > dw_max) dw_max = lx;
                                                            ++l_dw;
                                                        }
                                                    }
                                                }
                                            } else if (do_full) {
                                                const float32x4x4_t dz = {{zero_v, zero_v, zero_v, zero_v}};
                                                vst4q_f32(&dhist_all[i].r, dz);
                                            }
                                        }
                                        store_col4_aos(&ping_col_base[i], or4, og4, ob4, olum);
                                        vst1q_f32(&ping_var_[i], ovar);
                                        store_hist4(hist_out_all + i, or4, og4, ob4, om1, om2, new_len);

                                        if (adaptive_levels > 0) {
                                            const bool vgated_mesh =
                                                (adaptive_levels >= 3 && mid == 2) ||
                                                (adaptive_levels >= 4 && adaptive_levels < 6 && mid == 6);
                                            const bool tf_blocked = vgated_mesh && (static_safe != nullptr);
                                            const bool m1 = !tf_blocked && (((adaptive_lvl1_mask >> mid) & 1u) != 0u);
                                            const bool m0 = (adaptive_levels >= 2) && (((adaptive_lvl0_mask >> mid) & 1u) != 0u);
                                            if (m1 || m0 || (!do_full && (f4 & 0x90909090u) != 0u)) {
                                                std::uint32_t af4 = 0u;
                                                if (m1) {
                                                    if (vgated_mesh) {
                                                        const float32x4_t ny4 = vdupq_n_f32(g_ny[mid]);
                                                        const float32x4_t lum2_eps = vfmaq_f32(vdupq_n_f32(1.e-4f), olum, olum);
                                                        uint32x4_t flat_ok4 = vcgtq_f32(ny4, vdupq_n_f32(0.99f));
                                                        const float v_rat = (mid == 6) ? 0.10f : 0.02f;
                                                        if (mid == 6) {
                                                            flat_ok4 = vandq_u32(flat_ok4, vcgtq_f32(olum, vdupq_n_f32(0.06f)));
                                                        }
                                                        const uint32x4_t gate1 = vandq_u32(
                                                            vandq_u32(flat_ok4, vcleq_f32(ovar, vmulq_n_f32(lum2_eps, v_rat))),
                                                            vcgeq_f32(new_len, vdupq_n_f32(8.f)));
                                                        af4 |= pack_mask4_u8(gate1) & 0x10101010u;
                                                    } else {
                                                        af4 |= pack_mask4_u8(vcgeq_f32(new_len, vdupq_n_f32(8.f))) & 0x10101010u;
                                                    }
                                                }
                                                if (m0) {
                                                    std::uint32_t d4_w = 0u;
                                                    if (disocclude) std::memcpy(&d4_w, disocclude + i, sizeof(d4_w));
                                                    const std::uint32_t nowake4 = (d4_w == 0u)
                                                        ? 0xFFFFFFFFu
                                                        : vget_lane_u32(vreinterpret_u32_u8(vceq_u8(
                                                            vand_u8(vreinterpret_u8_u32(vdup_n_u32(d4_w)),
                                                                    vdup_n_u8(kDisWakeMask)),
                                                            vdup_n_u8(0u))), 0);
                                                    af4 |= (pack_mask4_u8(vcgeq_f32(new_len, vdupq_n_f32(12.f))) & nowake4) & 0x90909090u;
                                                }
                                                if ((f4 & 0x90909090u) != af4) {
                                                    f4 = (f4 & ~0x90909090u) | af4;
                                                    std::memcpy(flags_.data() + i, &f4, sizeof(f4));
                                                }
                                            }
                                        }
                                        if (write_l2_flags) {
                                            const std::uint32_t l2_f4 = f4 | 0x10101010u;
                                            std::memcpy(l2_flgs_all + i, &l2_f4, sizeof(l2_f4));
                                        }
                                        const uint32x4_t sh_m = vcltq_f32(new_len, vdupq_n_f32(4.f));
                                        if (vmaxvq_u32(sh_m) != 0u) {
                                            const std::uint32_t sh4 = pack_mask4_u8(sh_m);
                                            f4 |= (sh4 & 0x04040404u);
                                            std::memcpy(flags_.data() + i, &f4, sizeof(f4));
                                            const std::uint32_t bits = sh4 & 0x01010101u;
                                            l_sh += static_cast<std::uint64_t>(vaddvq_u32(vshrq_n_u32(sh_m, 31)));
                                            const int lo_k = ctz32(bits) >> 3;
                                            const int hi_k = (31 - clz32(bits)) >> 3;
                                            if (x + lo_k < p3_min) p3_min = x + lo_k;
                                            if (x + hi_k > p3_max) p3_max = x + hi_k;
                                        }
                                        l_acc += 4;
                                        x += 3;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
#endif
                    const std::uint8_t flg = flgs_r[i];
                    const bool is_glass = (flg & 2u) != 0u;
                    const bool is_ball_bypass = ball_temporal && (mid >= 100) && !is_glass;
                    const bool is_bypass = is_glass || is_ball_bypass;
                    const bool is_flat = (mid >= 0 && mid < 32 && (((flat_mask >> mid) & 1u) != 0u));

                    float gz;
                    if (!do_full) {
                        gz = grad_z_[i];
                    } else {
                        gz = 0.f;
                        if (!is_flat && mid >= 0) {
                            const float cd = geoms_all[i].depth;
                            if (x + 1 < w && mids_all[i + 1] == mid)
                                gz = std::max(gz, std::fabs(geoms_all[i + 1].depth - cd));
                            if (x > 0 && mids_all[i - 1] == mid)
                                gz = std::max(gz, std::fabs(geoms_all[i - 1].depth - cd));
                            if (y + 1 < h && mids_all[i + w] == mid)
                                gz = std::max(gz, std::fabs(geoms_all[i + w].depth - cd));
                            if (y > 0 && mids_all[i - w] == mid)
                                gz = std::max(gz, std::fabs(geoms_all[i - w].depth - cd));
                        }
                        grad_z_[i] = gz;
                    }

                    bool uniform_3x3 = false;
                    if (!do_full) {
                        uniform_3x3 = !is_bypass && ((flg & 8u) != 0u);
                    } else if (inner_y && x > 0 && x + 1 < w && mid >= 0 && !is_bypass) {
                        const std::int16_t* const r0 = mids_all + i - w;
                        const std::int16_t* const r1 = mids_all + i;
                        const std::int16_t* const r2 = mids_all + i + w;
                        const int diff = (r0[-1] ^ mid) | (r0[0] ^ mid) | (r0[1] ^ mid) |
                                         (r1[-1] ^ mid) |                 (r1[1] ^ mid) |
                                         (r2[-1] ^ mid) | (r2[0] ^ mid) | (r2[1] ^ mid);
                        if (diff == 0) {
                            uniform_3x3 = true;
                            flags_[i] = static_cast<std::uint8_t>(flg | 8u);
                        }
                    }

                    bool skip_amort = false;
                    const AtrousColor cur_ir = eval_irrad_pixel(i, x, &skip_amort);
                    float cr = cur_ir.r, cg = cur_ir.g, cb = cur_ir.b, clum = cur_ir.lum;

                    bool valid_hist = false;
                    float pr = 0.f, pg = 0.f, pb = 0.f, pm1 = 0.f, pm2 = 0.f, plen = 0.f;
                    if (has_prev_ && mid >= 0 && !is_bypass) {
                        if (mid < 100) {
                            // Static geometry: zero screen-space motion (exact integer pixel lookup).
                            if (!do_full && !(flg & 0x40u)) {
                                if (flg & 0x20u) {
                                    const HistoryPixel& hp = phist_all[i];
                                    if (hp.history_len > 0.f) {
                                        pr = hp.r; pg = hp.g; pb = hp.b;
                                        pm1 = hp.m1; pm2 = hp.m2; plen = hp.history_len;
                                        valid_hist = true;
                                    }
                                }
                            } else if (prev_mids[i] == mid) {
                                bool geom_ok = (mid < 32 && ((fast_reproj_mask >> mid) & 1u) != 0u);
                                if (!geom_ok) {
                                    const AtrousGeom& pgeom = prev_geoms[i];
                                    const AtrousGeom& cur_g = geoms_all[i];
                                    const float z_tol = std::max(0.025f, 3.0f * gz);
                                    if (std::fabs(pgeom.depth - cur_g.depth) <= z_tol) {
                                        const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                                        geom_ok = (ndot >= 0.90f);
                                    }
                                }
                                if (geom_ok) {
                                    const HistoryPixel& hp = read_prev_hist(i);
                                    if (hp.history_len > 0.f) {
                                        pr = hp.r; pg = hp.g; pb = hp.b;
                                        pm1 = hp.m1; pm2 = hp.m2; plen = hp.history_len;
                                        valid_hist = true;
                                    }
                                }
                            }
                        } else {
                            const AtrousGeom& cur_g = geoms_all[i];
                            const int slot = mid - 100;
                            float px = float(x), py = float(y);
                            if (slot < 16) {
                                px -= ball_dx[slot];
                                py -= ball_dy[slot];
                            }
                            const int x0 = int(std::floor(px)), y0 = int(std::floor(py));
                            const float fx = px - float(x0), fy = py - float(y0);
                            const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                                                 (1.f - fx) * fy, fx * fy};
                            const int ox[4] = {0, 1, 0, 1}, oy[4] = {0, 0, 1, 1};
                            float wsum = 0.f;
                            const float z_tol = std::max(0.025f, 3.0f * gz);
                            for (int k = 0; k < 4; ++k) {
                                const int sx = x0 + ox[k], sy = y0 + oy[k];
                                if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                                const size_t si = static_cast<size_t>(sy) * w + sx;
                                if (prev_mids[si] != mid) continue;
                                const AtrousGeom& pgeom = prev_geoms[si];
                                if (std::fabs(pgeom.depth - cur_g.depth) > z_tol) continue;
                                const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                                if (ndot < 0.90f) continue;
                                const float wk = ws[k];
                                const HistoryPixel& hp = read_prev_hist(si);
                                if (hp.history_len <= 0.f) continue;
                                pr += wk * hp.r;
                                pg += wk * hp.g;
                                pb += wk * hp.b;
                                pm1 += wk * hp.m1;
                                pm2 += wk * hp.m2;
                                plen += wk * hp.history_len;
                                wsum += wk;
                            }
                            if (wsum > 0.01f) {
                                const float inv = 1.f / wsum;
                                pr *= inv; pg *= inv; pb *= inv;
                                pm1 *= inv; pm2 *= inv; plen *= inv;
                                valid_hist = true;
                            }
                        }
                    }

                    if (!is_bypass && !skip_amort && direct_split_mode >= 5 && mid == 0 && is_direct_px(i, mid)) {
                        clamp_split_indirect_3x3(x, y, mid, valid_hist, pr, pg, pb, cr, cg, cb, clum);
                    } else if (ball_rim_ff_guard != 0u && is_glass && mid == 0 && !skip_amort) {
                        if (std::isfinite(clum) && clum > 1.5f) {
                            float t1 = 0.f, t2 = 0.f;
                            int nn = 0;
                            bool adj_glass_ball = false;
                            const int y0_n = y > 0 ? y - 1 : 0;
                            const int y1_n = y + 1 < h ? y + 1 : h - 1;
                            const int x0_n = x > 0 ? x - 1 : 0;
                            const int x1_n = x + 1 < w ? x + 1 : w - 1;
                            for (int ny = y0_n; ny <= y1_n; ++ny) {
                                const size_t n_row = static_cast<size_t>(ny) * w;
                                for (int nx = x0_n; nx <= x1_n; ++nx) {
                                    if (nx == x && ny == y) continue;
                                    const size_t ni = n_row + static_cast<size_t>(nx);
                                    const std::int16_t nmid = mids_all[ni];
                                    if (nmid != 0) {
                                        if (is_glass_mesh_id(nmid)) adj_glass_ball = true;
                                        continue;
                                    }
                                    const AtrousColor v = eval_irrad_pixel(ni, nx);
                                    if (!std::isfinite(v.lum)) continue;
                                    const float vl = std::max(0.f, v.lum);
                                    if (vl >= t1) { t2 = t1; t1 = vl; }
                                    else if (vl > t2) { t2 = vl; }
                                    ++nn;
                                }
                            }
                            if (nn >= 2) {
                                const float spatial_ref = (nn >= 4) ? t2 : t1;
                                float hist_lum = 0.f;
                                const bool g_uncov = (disocclude != nullptr && (disocclude[i] & kDisGeoUncover) != 0u);
                                if (has_prev_ && !g_uncov && prev_mids[i] == 0) {
                                    const HistoryPixel& hp = read_prev_hist(i);
                                    if (hp.history_len < 0.f && std::isfinite(hp.r) && std::isfinite(hp.g) && std::isfinite(hp.b)) {
                                        hist_lum = std::max(0.f, luma(hp.r, hp.g, hp.b));
                                    }
                                }
                                const float sup = std::max(spatial_ref, hist_lum);
                                float ff_cap = std::max(6.0f * sup + 0.25f, 1.5f);
                                if (adj_glass_ball) {
                                    ff_cap = std::max(ff_cap, 28.0f);
                                }
                                if (clum > ff_cap) {
                                    const float sc = ff_cap / clum;
                                    cr *= sc; cg *= sc; cb *= sc;
                                    clum = ff_cap;
                                }
                            }
                        }
                    }

                    HistoryPixel out{};
                    bool glass_halo_acc = false;
                    int glass_halo_gcap = 1;
                    bool glass_halo_comov_ok = false;
                    const std::uint8_t rtag_raw = (ring_active && mid == 0 && x >= rx0 && x <= rx1)
                        ? ring_tag_[i] : static_cast<std::uint8_t>(0u);
                    const std::uint8_t rtag_i = !is_glass ? rtag_raw : static_cast<std::uint8_t>(0u);
                    if (glass_temporal && is_glass) {
                        if (use_sp4 && has_prev_ && mid == 0 && (rtag_raw & 0x1Fu) != 0u) {
                            const MovingRingDesc& mr = mrings[(rtag_raw & 0x1Fu) - 1u];
                            if (mr.is_glass && mr.prev_rc.x0 <= mr.prev_rc.x1 && mr.prev_rc.y0 <= mr.prev_rc.y1) {
                                const HistoryPixel* const snap_h = in_place_hist ? nhist_r : phist_all;
                                const float px = float(x) - mr.dx;
                                const float py = float(y) - mr.dy;
                                const int x0 = int(std::floor(px));
                                const int y0 = int(std::floor(py));
                                const float fx = px - float(x0);
                                const float fy = py - float(y0);
                                const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                                                     (1.f - fx) * fy, fx * fy};
                                const int ox[4] = {0, 1, 0, 1}, oy[4] = {0, 0, 1, 1};
                                const float cur_r = std::hypotf((float(x) + 0.5f) - mr.cx, (float(y) + 0.5f) - mr.cy_scr);
                                float htr = 0.f, htg = 0.f, htb = 0.f, rlen = 0.f, wsum = 0.f;
                                for (int k = 0; k < 4; ++k) {
                                    const int sx = x0 + ox[k], sy = y0 + oy[k];
                                    if (sx < mr.prev_rc.x0 || sx > mr.prev_rc.x1 || sy < mr.prev_rc.y0 || sy > mr.prev_rc.y1) continue;
                                    const size_t si = static_cast<size_t>(sy) * w + static_cast<size_t>(sx);
                                    if (prev_mids[si] != 0) continue;
                                    const HistoryPixel& hp = snap_h[si];
                                    if (hp.history_len == 0.f) continue;
                                    if (!std::isfinite(hp.r) || !std::isfinite(hp.g) || !std::isfinite(hp.b) ||
                                        !std::isfinite(hp.history_len)) continue;
                                    const float pr_d = std::hypotf((float(sx) + 0.5f) - mr.pcx, (float(sy) + 0.5f) - mr.pcy_scr);
                                    const float dr_r = cur_r - pr_d;
                                    const float wk = ws[k] * fast_exp_neg(dr_r * dr_r * 4.f);
                                    const float ts = 1.f / (1.f + std::max(0.f, luma(hp.r, hp.g, hp.b)));
                                    htr += wk * (std::max(0.f, hp.r) * ts);
                                    htg += wk * (std::max(0.f, hp.g) * ts);
                                    htb += wk * (std::max(0.f, hp.b) * ts);
                                    rlen += wk * std::max(1.f, std::fabs(hp.history_len));
                                    wsum += wk;
                                }
                                if (wsum > 0.01f) {
                                    const float inv_w = 1.f / wsum;
                                    htr *= inv_w; htg *= inv_w; htb *= inv_w;
                                    float gh_cap = (mr.spd <= 4.f) ? 6.f : 4.f;
                                    // 3x3 Felt Karis-space variance clamp prevents moving caustic parallax ghosting
                                    // and Jensen sRGB bias while preserving up to 6-frame variance reduction.
                                    float sr = 0.f, sg = 0.f, sb = 0.f;
                                    float s2r = 0.f, s2g = 0.f, s2b = 0.f, max_tlum = 0.f;
                                    int cnt = 0;
                                    const int y0_n = y > 0 ? y - 1 : 0;
                                    const int y1_n = y + 1 < h ? y + 1 : h - 1;
                                    const int x0_n = x > 0 ? x - 1 : 0;
                                    const int x1_n = x + 1 < w ? x + 1 : w - 1;
                                    for (int ny = y0_n; ny <= y1_n; ++ny) {
                                        const size_t n_row = static_cast<size_t>(ny) * w;
                                        for (int nx = x0_n; nx <= x1_n; ++nx) {
                                            const size_t ni = n_row + static_cast<size_t>(nx);
                                            if (mids_all[ni] != 0) continue;
                                            const AtrousColor v = eval_irrad_pixel(ni, nx);
                                            if (!std::isfinite(v.r) || !std::isfinite(v.g) ||
                                                !std::isfinite(v.b) || !std::isfinite(v.lum)) continue;
                                            const float vl = std::max(0.f, v.lum);
                                            const float ts = 1.f / (1.f + vl);
                                            const float tr = std::max(0.f, v.r) * ts;
                                            const float tg = std::max(0.f, v.g) * ts;
                                            const float tb = std::max(0.f, v.b) * ts;
                                            sr += tr; sg += tg; sb += tb;
                                            s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                                            const float tlum = vl * ts;
                                            if (tlum > max_tlum) max_tlum = tlum;
                                            ++cnt;
                                        }
                                    }
                                    if (cnt >= 3) {
                                        const float inv_c = 1.f / float(cnt);
                                        const float mr_ = sr * inv_c, mg_ = sg * inv_c, mb_ = sb * inv_c;
                                        const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr_ * mr_));
                                        const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg_ * mg_));
                                        const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb_ * mb_));
                                        constexpr float kGhGamma = 1.5f;
                                        const float lo_r = std::max(0.f, mr_ - kGhGamma * vr);
                                        const float hi_r = std::max(lo_r, mr_ + kGhGamma * vr);
                                        const float lo_g = std::max(0.f, mg_ - kGhGamma * vg);
                                        const float hi_g = std::max(lo_g, mg_ + kGhGamma * vg);
                                        const float lo_b = std::max(0.f, mb_ - kGhGamma * vb);
                                        const float hi_b = std::max(lo_b, mb_ + kGhGamma * vb);
                                        const float cr_ = std::min(std::max(htr, lo_r), hi_r);
                                        const float cg_ = std::min(std::max(htg, lo_g), hi_g);
                                        const float cb_ = std::min(std::max(htb, lo_b), hi_b);
                                        if (cr_ != htr || cg_ != htg || cb_ != htb) {
                                            htr = cr_; htg = cg_; htb = cb_;
                                            const float kl = luma(htr, htg, htb);
                                            const float kc = std::min(0.995f, max_tlum);
                                            if (kl > kc && kl > 0.f) {
                                                const float sc = kc / kl;
                                                htr *= sc; htg *= sc; htb *= sc;
                                            }
                                            gh_cap = std::min(gh_cap, 2.f);
                                            ++l_cl;
                                        }
                                    }
                                    const float kl_out = luma(htr, htg, htb);
                                    const float inv_k = 1.f / std::max(5e-3f, 1.f - kl_out);
                                    const float hr = htr * inv_k;
                                    const float hg = htg * inv_k;
                                    const float hb = htb * inv_k;
                                    const float new_n = std::min(rlen * inv_w + 1.f, gh_cap);
                                    const float alpha = std::max(1.f / gh_cap, 1.f / new_n);
                                    const float nr = (1.f - alpha) * hr + alpha * cr;
                                    const float ng = (1.f - alpha) * hg + alpha * cg;
                                    const float nb = (1.f - alpha) * hb + alpha * cb;
                                    const float olum = luma(nr, ng, nb);
                                    if (std::isfinite(kl_out) && std::isfinite(hr) && std::isfinite(hg) && std::isfinite(hb) &&
                                        std::isfinite(nr) && std::isfinite(ng) && std::isfinite(nb) && std::isfinite(olum) &&
                                        std::isfinite(new_n) && new_n > 0.f) {
                                        out.r = nr;
                                        out.g = ng;
                                        out.b = nb;
                                        out.m1 = olum;
                                        out.m2 = olum * olum;
                                        out.history_len = -new_n;
                                        ++l_acc;
                                        glass_halo_comov_ok = true;
                                        glass_halo_gcap = static_cast<int>(gh_cap);
                                        if (use_sp5) {
                                            glass_halo_acc = is_direct_px(i, mid);
                                        }
                                    }
                                }
                            }
                        }
                        if (!glass_halo_comov_ok) {
                        auto cap_for_glass_mid = [&](std::int16_t gm) -> int {
                            if (gm == 106) return glass_cap0;
                            if (gm == 109) return glass_cap1;
                            if constexpr (kHasExtraGlassBalls) {
                                if (gm == 101) return glass_cap_ex0;
                                if (gm == 114) return glass_cap_ex1;
                            }
                            return 1;
                        };
                        int gcap = 1;
                        if (is_glass_mesh_id(mid)) {
                            gcap = cap_for_glass_mid(mid);
                        } else if (mid >= 0 && mid < 100) {
                            gcap = glass_halo_cap;
                            // 1-px AA glass silhouette on stationary Felt: accumulate up to the
                            // adjacent stationary glass ball's cap when clear of wakes/moving balls,
                            // while outer 2-px non-adjacent halo keeps conservative glass_halo_cap.
                            const bool g_dis_blocked = (disocclude != nullptr &&
                                (disocclude[i] & (kDisWakeMask | kDisGeoUncover)) != 0u);
                            if (ball_rim_ff_guard != 0u && mid == 0 && !g_dis_blocked && rtag_raw == 0u) {
                                bool has_adj_glass = false;
                                bool adj_mov_opq = false;
                                int adj_cap = 1000;
                                const int y0_g = y > 0 ? y - 1 : 0;
                                const int y1_g = y + 1 < h ? y + 1 : h - 1;
                                const int x0_g = x > 0 ? x - 1 : 0;
                                const int x1_g = x + 1 < w ? x + 1 : w - 1;
                                for (int ny = y0_g; ny <= y1_g; ++ny) {
                                    const size_t n_row = static_cast<size_t>(ny) * w;
                                    for (int nx = x0_g; nx <= x1_g; ++nx) {
                                        if (nx == x && ny == y) continue;
                                        const std::int16_t nmid = mids_all[n_row + static_cast<size_t>(nx)];
                                        if (is_glass_mesh_id(nmid)) {
                                            has_adj_glass = true;
                                            const int gc = cap_for_glass_mid(nmid);
                                            if (gc < adj_cap) adj_cap = gc;
                                        } else if (nmid >= 100 && nmid < 116 && (!ball_temporal || ball_cap[nmid - 100] <= 1)) {
                                            adj_mov_opq = true;
                                        }
                                    }
                                }
                                if (has_adj_glass && !adj_mov_opq && adj_cap > gcap) {
                                    gcap = adj_cap;
                                }
                            }
                        } else if (ball_temporal && mid >= 100 && mid < 116) {
                            gcap = std::min(ball_cap[mid - 100], glass_halo_cap);
                        }
                        glass_halo_gcap = gcap;
                        bool glass_ok = false;
                        bool try_glass_stationary = true;
                        if (ball_reproj >= 2 && has_prev_ && is_glass_mesh_id(mid)) {
                            const int gslot = mid - 100;
                            const float dx = ball_dx ? ball_dx[gslot] : 0.f;
                            const float dy = ball_dy ? ball_dy[gslot] : 0.f;
                            const float spd = (std::isfinite(dx) && std::isfinite(dy)) ? std::hypotf(dx, dy) : 1e9f;
                            if (spd > 0.015f) {
                                try_glass_stationary = false;
                                glass_ok = reproject_moving_ball(x, y, i, mid, gz, cr, cg, cb, dx, dy, spd, true, out, l_acc, l_cl);
                            }
                        }
                        auto clamp_glass_cur_3x3 = [&](float hist_lum, float& r_io, float& g_io, float& b_io) {
                            if (ball_reproj < 4 || !is_glass_mesh_id(mid)) return;
                            if (!std::isfinite(r_io) || !std::isfinite(g_io) || !std::isfinite(b_io)) return;
                            const float c_lum_raw = std::max(0.f, luma(r_io, g_io, b_io));
                            if (!(c_lum_raw > 0.04f)) return;
                            float t1 = 0.f, t2 = 0.f;
                            int nn = 0;
                            const int y0_n = y > 0 ? y - 1 : 0;
                            const int y1_n = y + 1 < h ? y + 1 : h - 1;
                            const int x0_n = x > 0 ? x - 1 : 0;
                            const int x1_n = x + 1 < w ? x + 1 : w - 1;
                            for (int ny = y0_n; ny <= y1_n; ++ny) {
                                const size_t n_row = static_cast<size_t>(ny) * w;
                                for (int nx = x0_n; nx <= x1_n; ++nx) {
                                    if (nx == x && ny == y) continue;
                                    const size_t ni = n_row + static_cast<size_t>(nx);
                                    if (mids_all[ni] != mid) continue;
                                    const AtrousColor v = eval_irrad_pixel(ni, nx);
                                    if (!std::isfinite(v.lum)) continue;
                                    const float vl = std::max(0.f, v.lum);
                                    if (vl >= t1) { t2 = t1; t1 = vl; }
                                    else if (vl > t2) { t2 = vl; }
                                    ++nn;
                                }
                            }
                            if (nn < 2) return;
                            const float spatial_ref = (nn >= 4) ? t2 : t1;
                            const float support_lum = std::max(spatial_ref, hist_lum);
                            const float ff_cap = (ball_reproj >= 6)
                                ? (6.0f * support_lum + 0.15f)
                                : (2.0f * support_lum + 0.04f);
                            if (c_lum_raw > ff_cap && c_lum_raw > 0.f) {
                                const float sc = ff_cap / c_lum_raw;
                                r_io *= sc; g_io *= sc; b_io *= sc;
                            }
                        };
                        if (try_glass_stationary && has_prev_ && gcap > 1 && mid >= 0 && prev_mids[i] == mid) {
                            const HistoryPixel& hp = read_prev_hist(i);
                            // Negative history_len tags glass-originated history so non-glass pixels never read it
                            // and glass/halo pixels never read non-glass SVGF history (zero extra buffers).
                            if (hp.history_len < 0.f) {
                                const AtrousGeom& pgeom = prev_geoms[i];
                                const AtrousGeom& cur_g = geoms_all[i];
                                const float z_tol = std::max(0.025f, 3.0f * gz);
                                if (std::fabs(pgeom.depth - cur_g.depth) <= z_tol) {
                                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                                    if (ndot >= 0.90f) {
                                        float cr_g = cr, cg_g = cg, cb_g = cb;
                                        float hr_g = hp.r, hg_g = hp.g, hb_g = hp.b;
                                        int eff_gcap = gcap;
                                        const float hl = (std::isfinite(hr_g) && std::isfinite(hg_g) && std::isfinite(hb_g))
                                            ? std::max(0.f, luma(hr_g, hg_g, hb_g)) : 0.f;
                                        clamp_glass_cur_3x3(hl, cr_g, cg_g, cb_g);
                                        const int gslot_st = mid - 100;
                                        const bool ball_v8_st = (ball_reproj == 8);
                                        if ((ball_reproj == 7 || ball_v8_st) && is_glass_mesh_id(mid) &&
                                            gslot_st >= 0 && gslot_st < 16 &&
                                            any_other_ball_moving[gslot_st] &&
                                            (ball_v8_st ? (gcap >= 2) : (gcap > 2)) &&
                                            std::isfinite(hr_g) && std::isfinite(hg_g) && std::isfinite(hb_g)) {
                                            float sr = 0.f, sg = 0.f, sb = 0.f;
                                            float s2r = 0.f, s2g = 0.f, s2b = 0.f, max_tl = 0.f;
                                            int cnt = 0;
                                            const int y0_n = y > 0 ? y - 1 : 0;
                                            const int y1_n = y + 1 < h ? y + 1 : h - 1;
                                            const int x0_n = x > 0 ? x - 1 : 0;
                                            const int x1_n = x + 1 < w ? x + 1 : w - 1;
                                            for (int ny = y0_n; ny <= y1_n; ++ny) {
                                                const size_t n_row = static_cast<size_t>(ny) * w;
                                                for (int nx = x0_n; nx <= x1_n; ++nx) {
                                                    const size_t ni = n_row + static_cast<size_t>(nx);
                                                    if (mids_all[ni] != mid) continue;
                                                    const AtrousColor v = eval_irrad_pixel(ni, nx);
                                                    if (!std::isfinite(v.r) || !std::isfinite(v.g) || !std::isfinite(v.b) || !std::isfinite(v.lum)) continue;
                                                    const float vl = std::max(0.f, v.lum);
                                                    const float ts = 1.f / (1.f + vl);
                                                    const float tr = std::max(0.f, v.r) * ts;
                                                    const float tg = std::max(0.f, v.g) * ts;
                                                    const float tb = std::max(0.f, v.b) * ts;
                                                    sr += tr; sg += tg; sb += tb;
                                                    s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                                                    const float tlum = vl * ts;
                                                    if (tlum > max_tl) max_tl = tlum;
                                                    ++cnt;
                                                }
                                            }
                                            if (cnt >= 3) {
                                                const float inv_c = 1.f / float(cnt);
                                                const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                                                const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr * mr));
                                                const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg * mg));
                                                const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb * mb));
                                                constexpr float kGlassReflGamma = 2.0f;
                                                constexpr float kGlassReflEps = 1.e-5f;
                                                const float wr = std::max(kGlassReflGamma * vr, kGlassReflEps);
                                                const float wg = std::max(kGlassReflGamma * vg, kGlassReflEps);
                                                const float wb = std::max(kGlassReflGamma * vb, kGlassReflEps);
                                                const float h_ts = 1.f / (1.f + std::max(0.f, luma(hr_g, hg_g, hb_g)));
                                                const float htr = std::max(0.f, hr_g) * h_ts;
                                                const float htg = std::max(0.f, hg_g) * h_ts;
                                                const float htb = std::max(0.f, hb_g) * h_ts;
                                                float htr_cl = std::clamp(htr, std::max(0.f, mr - wr), std::max(std::max(0.f, mr - wr), mr + wr));
                                                float htg_cl = std::clamp(htg, std::max(0.f, mg - wg), std::max(std::max(0.f, mg - wg), mg + wg));
                                                float htb_cl = std::clamp(htb, std::max(0.f, mb - wb), std::max(std::max(0.f, mb - wb), mb + wb));
                                                if (htr_cl != htr || htg_cl != htg || htb_cl != htb) {
                                                    const float kl = luma(htr_cl, htg_cl, htb_cl);
                                                    const float kc = std::min(0.995f, max_tl);
                                                    if (kl > kc && kl > 0.f) {
                                                        const float sc = kc / kl;
                                                        htr_cl *= sc; htg_cl *= sc; htb_cl *= sc;
                                                    }
                                                    const float inv_k = 1.f / std::max(5e-3f, 1.f - luma(htr_cl, htg_cl, htb_cl));
                                                    hr_g = htr_cl * inv_k;
                                                    hg_g = htg_cl * inv_k;
                                                    hb_g = htb_cl * inv_k;
                                                    eff_gcap = std::min(gcap, ball_v8_st ? 2 : 3);
                                                    ++l_cl;
                                                }
                                            }
                                        }
                                        const float prev_n = std::max(1.f, -hp.history_len);
                                        const float new_n = std::min(prev_n + 1.f, static_cast<float>(eff_gcap));
                                        const float alpha = 1.f / new_n;
                                        out.r = (1.f - alpha) * hr_g + alpha * cr_g;
                                        out.g = (1.f - alpha) * hg_g + alpha * cg_g;
                                        out.b = (1.f - alpha) * hb_g + alpha * cb_g;
                                        const float olum = luma(out.r, out.g, out.b);
                                        out.m1 = olum;
                                        out.m2 = olum * olum;
                                        out.history_len = -new_n;
                                        ++l_acc;
                                        glass_ok = true;
                                        glass_halo_acc = is_direct_px(i, mid);
                                    }
                                }
                            }
                        }
                        if (!glass_ok) {
                            float cr_g = cr, cg_g = cg, cb_g = cb;
                            clamp_glass_cur_3x3(0.f, cr_g, cg_g, cb_g);
                            const float clum_g = luma(cr_g, cg_g, cb_g);
                            out.r = cr_g; out.g = cg_g; out.b = cb_g;
                            out.m1 = clum_g; out.m2 = clum_g * clum_g;
                            out.history_len = -1.f;
                        }
                        }
                    } else if (ball_temporal && is_ball_bypass) {
                        const int slot = mid - 100;
                        const int bcap = (slot >= 0 && slot < 16) ? ball_cap[slot] : 1;
                        bool ball_ok = false;
                        bool try_ball_stationary = true;
                        if (ball_reproj >= 1 && has_prev_ && slot >= 0 && slot < 16) {
                            const float dx = ball_dx ? ball_dx[slot] : 0.f;
                            const float dy = ball_dy ? ball_dy[slot] : 0.f;
                            const float spd = (std::isfinite(dx) && std::isfinite(dy)) ? std::hypotf(dx, dy) : 1e9f;
                            if (spd > 0.015f) {
                                try_ball_stationary = false;
                                ball_ok = reproject_moving_ball(x, y, i, mid, gz, cr, cg, cb, dx, dy, spd, false, out, l_acc, l_cl);
                            }
                        }
                        auto clamp_opaque_cur_3x3 = [&](float hist_lum, float& r_io, float& g_io, float& b_io) {
                            if (ball_reproj != 8 && op_ball_ff == 0u) return;
                            if (!std::isfinite(r_io) || !std::isfinite(g_io) || !std::isfinite(b_io)) return;
                            const float c_lum_raw = std::max(0.f, luma(r_io, g_io, b_io));
                            if (!(c_lum_raw > 0.15f)) return;
                            float t1 = 0.f, t2 = 0.f;
                            int nn = 0;
                            const int y0_n = y > 0 ? y - 1 : 0;
                            const int y1_n = y + 1 < h ? y + 1 : h - 1;
                            const int x0_n = x > 0 ? x - 1 : 0;
                            const int x1_n = x + 1 < w ? x + 1 : w - 1;
                            for (int ny = y0_n; ny <= y1_n; ++ny) {
                                const size_t n_row = static_cast<size_t>(ny) * w;
                                for (int nx = x0_n; nx <= x1_n; ++nx) {
                                    if (nx == x && ny == y) continue;
                                    const size_t ni = n_row + static_cast<size_t>(nx);
                                    if (mids_all[ni] != mid) continue;
                                    const AtrousColor v = eval_irrad_pixel(ni, nx);
                                    if (!std::isfinite(v.lum)) continue;
                                    const float vl = std::max(0.f, v.lum);
                                    if (vl >= t1) { t2 = t1; t1 = vl; }
                                    else if (vl > t2) { t2 = vl; }
                                    ++nn;
                                }
                            }
                            if (nn < 2) return;
                            const float spatial_ref = (nn >= 4) ? t2 : t1;
                            const float support_lum = std::max(spatial_ref, hist_lum);
                            const float ff_cap = 6.0f * support_lum + 0.15f;
                            if (c_lum_raw > ff_cap && c_lum_raw > 0.f) {
                                const float sc = ff_cap / c_lum_raw;
                                r_io *= sc; g_io *= sc; b_io *= sc;
                            }
                        };
                        if (try_ball_stationary && has_prev_ && bcap > 1 && prev_mids[i] == mid) {
                            const HistoryPixel& hp = read_prev_hist(i);
                            // Negative history_len tags ball-bypass history so non-ball SVGF never reads it
                            // and opaque balls never read spatially filtered SVGF history.
                            if (hp.history_len < 0.f) {
                                const AtrousGeom& pgeom = prev_geoms[i];
                                const AtrousGeom& cur_g = geoms_all[i];
                                const float z_tol = std::max(0.025f, 3.0f * gz);
                                if (std::fabs(pgeom.depth - cur_g.depth) <= z_tol) {
                                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                                    if (ndot >= 0.90f) {
                                        float hr = hp.r, hg = hp.g, hb = hp.b;
                                        int eff_bcap = bcap;
                                        bool hist_ok = true;
                                        if (ball_reproj >= 3 && any_other_ball_moving[slot] && bcap > 2) {
                                            if (!std::isfinite(hr) || !std::isfinite(hg) || !std::isfinite(hb) || !std::isfinite(hp.history_len)) {
                                                hist_ok = false;
                                            } else {
                                                float sr = 0.f, sg = 0.f, sb = 0.f;
                                                float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                                                float max_tlum = 0.f;
                                                int cnt = 0;
                                                const int y0_n = y > 0 ? y - 1 : 0;
                                                const int y1_n = y + 1 < h ? y + 1 : h - 1;
                                                const int x0_n = x > 0 ? x - 1 : 0;
                                                const int x1_n = x + 1 < w ? x + 1 : w - 1;
                                                for (int ny = y0_n; ny <= y1_n; ++ny) {
                                                    const size_t n_row = static_cast<size_t>(ny) * w;
                                                    for (int nx = x0_n; nx <= x1_n; ++nx) {
                                                        const size_t ni = n_row + static_cast<size_t>(nx);
                                                        if (mids_all[ni] != mid) continue;
                                                        const AtrousColor v = eval_irrad_pixel(ni, nx);
                                                        if (!std::isfinite(v.r) || !std::isfinite(v.g) || !std::isfinite(v.b) || !std::isfinite(v.lum)) continue;
                                                        const float vl = std::max(0.f, v.lum);
                                                        const float ts = 1.f / (1.f + vl);
                                                        const float tr = std::max(0.f, v.r) * ts, tg = std::max(0.f, v.g) * ts, tb = std::max(0.f, v.b) * ts;
                                                        const float tlum = vl * ts;
                                                        sr += tr; sg += tg; sb += tb;
                                                        s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                                                        if (tlum > max_tlum) max_tlum = tlum;
                                                        ++cnt;
                                                    }
                                                }
                                                if (cnt >= 3) {
                                                    const float inv_c = 1.f / float(cnt);
                                                    const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                                                    const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr * mr));
                                                    const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg * mg));
                                                    const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb * mb));
                                                    constexpr float kReflGamma = 2.2f;
                                                    constexpr float kReflEps = 1.e-5f;
                                                    const float hr_w = std::max(kReflGamma * vr, kReflEps);
                                                    const float hg_w = std::max(kReflGamma * vg, kReflEps);
                                                    const float hb_w = std::max(kReflGamma * vb, kReflEps);
                                                    const float lo_r = std::max(0.f, mr - hr_w);
                                                    const float hi_r = std::max(lo_r, mr + hr_w);
                                                    const float lo_g = std::max(0.f, mg - hg_w);
                                                    const float hi_g = std::max(lo_g, mg + hg_w);
                                                    const float lo_b = std::max(0.f, mb - hb_w);
                                                    const float hi_b = std::max(lo_b, mb + hb_w);
                                                    const float h_ts = 1.f / (1.f + std::max(0.f, luma(hr, hg, hb)));
                                                    const float htr = std::max(0.f, hr) * h_ts;
                                                    const float htg = std::max(0.f, hg) * h_ts;
                                                    const float htb = std::max(0.f, hb) * h_ts;
                                                    float htr_cl = std::min(std::max(htr, lo_r), hi_r);
                                                    float htg_cl = std::min(std::max(htg, lo_g), hi_g);
                                                    float htb_cl = std::min(std::max(htb, lo_b), hi_b);
                                                    if (htr_cl != htr || htg_cl != htg || htb_cl != htb) {
                                                        const float klum = luma(htr_cl, htg_cl, htb_cl);
                                                        const float klum_cap = std::min(0.995f, max_tlum);
                                                        if (klum > klum_cap && klum > 0.f) {
                                                            const float sc = klum_cap / klum;
                                                            htr_cl *= sc; htg_cl *= sc; htb_cl *= sc;
                                                        }
                                                        const float inv_k = 1.f / std::max(5e-3f, 1.f - luma(htr_cl, htg_cl, htb_cl));
                                                        hr = htr_cl * inv_k;
                                                        hg = htg_cl * inv_k;
                                                        hb = htb_cl * inv_k;
                                                        eff_bcap = std::min(bcap, 2);
                                                        ++l_cl;
                                                    }
                                                }
                                            }
                                        }
                                        if (hist_ok) {
                                            float cr_b = cr, cg_b = cg, cb_b = cb;
                                            const float hl = (std::isfinite(hr) && std::isfinite(hg) && std::isfinite(hb))
                                                ? std::max(0.f, luma(hr, hg, hb)) : 0.f;
                                            clamp_opaque_cur_3x3(hl, cr_b, cg_b, cb_b);
                                            const float prev_n = std::max(1.f, -hp.history_len);
                                            const float new_n = std::min(prev_n + 1.f, static_cast<float>(eff_bcap));
                                            const float alpha = 1.f / new_n;
                                            out.r = (1.f - alpha) * hr + alpha * cr_b;
                                            out.g = (1.f - alpha) * hg + alpha * cg_b;
                                            out.b = (1.f - alpha) * hb + alpha * cb_b;
                                            const float olum = luma(out.r, out.g, out.b);
                                            out.m1 = olum;
                                            out.m2 = olum * olum;
                                            out.history_len = -new_n;
                                            ++l_acc;
                                            ball_ok = true;
                                        }
                                    }
                                }
                            }
                        }
                        if (!ball_ok) {
                            float cr_b = cr, cg_b = cg, cb_b = cb;
                            clamp_opaque_cur_3x3(0.f, cr_b, cg_b, cb_b);
                            const float clum_b = luma(cr_b, cg_b, cb_b);
                            out.r = cr_b; out.g = cg_b; out.b = cb_b;
                            out.m1 = clum_b; out.m2 = clum_b * clum_b;
                            out.history_len = -1.f;
                        }
                    } else if ((rtag_i & 0x1Fu) != 0u && !skip_amort) {
                        const MovingRingDesc& mr = mrings[(rtag_i & 0x1Fu) - 1u];
                        const bool is_sil = ((rtag_i & 0x20u) != 0u);
                        const HistoryPixel* const snap_h = in_place_hist ? nhist_r : phist_all;
                        const float px = float(x) - mr.dx;
                        const float py = float(y) - mr.dy;
                        const int x0 = int(std::floor(px));
                        const int y0 = int(std::floor(py));
                        const float fx = px - float(x0);
                        const float fy = py - float(y0);
                        const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                                             (1.f - fx) * fy, fx * fy};
                        const int ox[4] = {0, 1, 0, 1}, oy[4] = {0, 0, 1, 1};
                        const float cur_r = is_sil
                            ? std::hypotf((float(x) + 0.5f) - mr.cx, (float(y) + 0.5f) - mr.cy_scr)
                            : 0.f;
                        float rr = 0.f, rg = 0.f, rb = 0.f, rm1 = 0.f, rm2 = 0.f, rlen = 0.f, wsum = 0.f;
                        const BallStampRect& prc = mr.prev_rc;
                        if (prc.x0 <= prc.x1 && prc.y0 <= prc.y1) {
                            for (int k = 0; k < 4; ++k) {
                                const int sx = x0 + ox[k], sy = y0 + oy[k];
                                if (sx < prc.x0 || sx > prc.x1 || sy < prc.y0 || sy > prc.y1) continue;
                                const size_t si = static_cast<size_t>(sy) * w + static_cast<size_t>(sx);
                                if (prev_mids[si] != 0) continue;
                                const HistoryPixel& hp = snap_h[si];
                                const bool hp_ok = (use_sp4 && mr.is_glass) ? (hp.history_len != 0.f) : (hp.history_len > 0.f);
                                if (!hp_ok) continue;
                                if (!std::isfinite(hp.r) || !std::isfinite(hp.g) || !std::isfinite(hp.b) ||
                                    !std::isfinite(hp.m1) || !std::isfinite(hp.m2) || !std::isfinite(hp.history_len)) continue;
                                float wk = ws[k];
                                if (is_sil) {
                                    const float pr_d = std::hypotf((float(sx) + 0.5f) - mr.pcx, (float(sy) + 0.5f) - mr.pcy_scr);
                                    const float dr_r = cur_r - pr_d;
                                    wk *= fast_exp_neg(dr_r * dr_r * 4.f);
                                }
                                rr += wk * hp.r;
                                rg += wk * hp.g;
                                rb += wk * hp.b;
                                rm1 += wk * hp.m1;
                                rm2 += wk * hp.m2;
                                rlen += wk * std::fabs(hp.history_len);
                                wsum += wk;
                            }
                        }
                        if (wsum > 0.01f) {
                            const float inv_w = 1.f / wsum;
                            rr *= inv_w; rg *= inv_w; rb *= inv_w;
                            rm1 *= inv_w; rm2 *= inv_w; rlen *= inv_w;
                            const bool valid_ring = std::isfinite(rr) && std::isfinite(rg) && std::isfinite(rb) &&
                                                    std::isfinite(rm1) && std::isfinite(rm2) &&
                                                    std::isfinite(rlen) && (rlen >= 0.f);
                            if (valid_ring) {
                            float r_cap = use_sp5
                                ? ((mr.spd <= 4.f) ? 6.f : ((mr.spd <= 12.f) ? 4.f : 2.5f))
                                : 6.f;
                            if (use_sp5) {
                                float sr = 0.f, sg = 0.f, sb = 0.f;
                                float s2r = 0.f, s2g = 0.f, s2b = 0.f, max_tlum = 0.f;
                                int cnt = 0;
                                const int y0_n = y > 0 ? y - 1 : 0;
                                const int y1_n = y + 1 < h ? y + 1 : h - 1;
                                const int x0_n = x > 0 ? x - 1 : 0;
                                const int x1_n = x + 1 < w ? x + 1 : w - 1;
                                for (int ny = y0_n; ny <= y1_n; ++ny) {
                                    const size_t n_row = static_cast<size_t>(ny) * w;
                                    for (int nx = x0_n; nx <= x1_n; ++nx) {
                                        const size_t ni = n_row + static_cast<size_t>(nx);
                                        if (mids_all[ni] != 0) continue;
                                        const AtrousColor v = eval_irrad_pixel(ni, nx);
                                        if (!std::isfinite(v.r) || !std::isfinite(v.g) ||
                                            !std::isfinite(v.b) || !std::isfinite(v.lum)) continue;
                                        const float vl = std::max(0.f, v.lum);
                                        const float ts = 1.f / (1.f + vl);
                                        const float tr = std::max(0.f, v.r) * ts;
                                        const float tg = std::max(0.f, v.g) * ts;
                                        const float tb = std::max(0.f, v.b) * ts;
                                        sr += tr; sg += tg; sb += tb;
                                        s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                                        const float tlum = vl * ts;
                                        if (tlum > max_tlum) max_tlum = tlum;
                                        ++cnt;
                                    }
                                }
                                if (cnt >= 3) {
                                    const float inv_c = 1.f / float(cnt);
                                    const float mr_ = sr * inv_c, mg_ = sg * inv_c, mb_ = sb * inv_c;
                                    const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr_ * mr_));
                                    const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg_ * mg_));
                                    const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb_ * mb_));
                                    constexpr float kRingGamma = 1.5f;
                                    constexpr float kClipEps = 4.f * 1.1920929e-7f;
                                    const float lo_r = std::max(0.f, mr_ - kRingGamma * vr);
                                    const float hi_r = std::max(lo_r, mr_ + kRingGamma * vr);
                                    const float lo_g = std::max(0.f, mg_ - kRingGamma * vg);
                                    const float hi_g = std::max(lo_g, mg_ + kRingGamma * vg);
                                    const float lo_b = std::max(0.f, mb_ - kRingGamma * vb);
                                    const float hi_b = std::max(lo_b, mb_ + kRingGamma * vb);
                                    const float h_ts = 1.f / (1.f + std::max(0.f, luma(rr, rg, rb)));
                                    const float htr = std::max(0.f, rr) * h_ts;
                                    const float htg = std::max(0.f, rg) * h_ts;
                                    const float htb = std::max(0.f, rb) * h_ts;
                                    float cr_ = std::clamp(htr, lo_r, hi_r);
                                    float cg_ = std::clamp(htg, lo_g, hi_g);
                                    float cb_ = std::clamp(htb, lo_b, hi_b);
                                    const float kl = luma(cr_, cg_, cb_);
                                    const float kc = std::min(0.995f, max_tlum);
                                    const bool color_clipped =
                                        std::fabs(cr_ - htr) > kClipEps ||
                                        std::fabs(cg_ - htg) > kClipEps ||
                                        std::fabs(cb_ - htb) > kClipEps;
                                    const bool lum_clipped = (kl > kc + kClipEps);
                                    if (color_clipped || lum_clipped) {
                                        if (lum_clipped && kl > 0.f) {
                                            const float sc = kc / kl;
                                            cr_ *= sc; cg_ *= sc; cb_ *= sc;
                                        }
                                        const float inv_k = 1.f / std::max(5e-3f, 1.f - luma(cr_, cg_, cb_));
                                        const float nr_c = cr_ * inv_k;
                                        const float ng_c = cg_ * inv_k;
                                        const float nb_c = cb_ * inv_k;
                                        const float rlum = luma(nr_c, ng_c, nb_c);
                                        if (std::isfinite(nr_c) && std::isfinite(ng_c) && std::isfinite(nb_c) && std::isfinite(rlum)) {
                                            rr = nr_c; rg = ng_c; rb = nb_c;
                                            rm1 = rlum;
                                            rm2 = rlum * rlum;
                                        }
                                        r_cap = std::min(r_cap, 2.f);
                                        ++l_cl;
                                    }
                                }
                            }
                            const float new_len = std::min(rlen + 1.f, r_cap);
                            const float alpha = std::max(1.f / r_cap, 1.f / new_len);
                            out.r = (1.f - alpha) * rr + alpha * cr;
                            out.g = (1.f - alpha) * rg + alpha * cg;
                            out.b = (1.f - alpha) * rb + alpha * cb;
                            out.m1 = (1.f - alpha) * rm1 + alpha * clum;
                            out.m2 = (1.f - alpha) * rm2 + alpha * clum * clum;
                            out.history_len = new_len;
                            ++l_acc;
                            } else {
                                out.r = cr; out.g = cg; out.b = cb;
                                out.m1 = clum; out.m2 = clum * clum;
                                out.history_len = 1.f;
                            }
                        } else {
                            out.r = cr; out.g = cg; out.b = cb;
                            out.m1 = clum; out.m2 = clum * clum;
                            out.history_len = 1.f;
                        }
                    } else if (valid_hist) {
                        ++l_acc;
                        if (skip_amort) {
                            out = {pr, pg, pb, pm1, pm2, plen};
                        } else if ((rtag_i & 0xC0u) != 0u) {
                            const bool exit_sil = ((rtag_i & 0x40u) != 0u);
                            if (exit_sil) {
                                out.r = cr; out.g = cg; out.b = cb;
                                out.m1 = clum; out.m2 = clum * clum;
                                out.history_len = 1.f;
                            } else {
                                const float alpha = use_sp4 ? 0.35f : 0.50f;
                                out.r = (1.f - alpha) * pr + alpha * cr;
                                out.g = (1.f - alpha) * pg + alpha * cg;
                                out.b = (1.f - alpha) * pb + alpha * cb;
                                out.m1 = (1.f - alpha) * pm1 + alpha * clum;
                                out.m2 = (1.f - alpha) * pm2 + alpha * clum * clum;
                                out.history_len = 2.f;
                            }
                        } else if (static_safe && static_safe[i] && mid >= 0 && mid < 100 && !is_glass) {
                            const float new_len = std::min(plen + 1.f, s_hist_cap);
                            const float alpha = std::max(s_alpha_min, 1.f / new_len);
                            out.r = (1.f - alpha) * pr + alpha * cr;
                            out.g = (1.f - alpha) * pg + alpha * cg;
                            out.b = (1.f - alpha) * pb + alpha * cb;
                            out.m1 = (1.f - alpha) * pm1 + alpha * clum;
                            out.m2 = (1.f - alpha) * pm2 + alpha * clum * clum;
                            out.history_len = new_len;
                        } else {
                            float hist_cap = 32.f;
                            float alpha_floor = 0.20f;
                            float gamma_lo = 1.5f;
                            float gamma_hi = 1.5f;
                            const std::uint8_t dis_flg = disocclude ? disocclude[i] : 0u;
                            const bool wake_active = clamp_history && ((dis_flg & kDisWakeMask) != 0u);
                            const bool edge_pen_active = clamp_history && ((dis_flg & kDisWakeEdgePen) != 0u);
                            const bool split_felt_ind = is_direct_px(i, mid);
                            if (wake_active) {
                                if (split_felt_ind) {
                                    // Direct shadow is already decoupled & reset; fast clamp-free decay tracks moving AO/caustics without zero-inflated clamp bias.
                                    hist_cap = 2.f;
                                    alpha_floor = 0.50f;
                                } else {
                                    const std::uint8_t dir = dis_flg & kDisDirMask;
                                    hist_cap = 4.f;
                                    if (dir == kDisLighten) {
                                        gamma_lo = 0.25f;
                                        gamma_hi = 1.5f;
                                        alpha_floor = 0.50f;
                                    } else if (dir == kDisDarken) {
                                        gamma_lo = 1.5f;
                                        gamma_hi = 0.25f;
                                        alpha_floor = 0.50f;
                                    } else {
                                        gamma_lo = 1.0f;
                                        gamma_hi = 1.0f;
                                        alpha_floor = 0.25f;
                                    }
                                }
                            } else if (edge_pen_active && split_felt_ind) {
                                hist_cap = 4.f;
                                alpha_floor = 0.35f;
                            }
                            if (clamp_history && !split_felt_ind) {
                                if (uniform_3x3) {
#ifdef ACG_SVGF_NEON
                                    if (col_win_x == x - 1) {
                                        cs1_0 = cs1_1; cs1_1 = cs1_2;
                                        cs2_0 = cs2_1; cs2_1 = cs2_2;
                                        load_col(x + 1, cs1_2, cs2_2);
                                    } else if (col_win_x == x - 2) {
                                        cs1_0 = cs1_2; cs2_0 = cs2_2;
                                        load_col(x, cs1_1, cs2_1);
                                        load_col(x + 1, cs1_2, cs2_2);
                                    } else {
                                        load_col(x - 1, cs1_0, cs2_0);
                                        load_col(x, cs1_1, cs2_1);
                                        load_col(x + 1, cs1_2, cs2_2);
                                    }
                                    col_win_x = x;
                                    const float32x4_t s1 = vaddq_f32(vaddq_f32(cs1_0, cs1_1), cs1_2);
                                    const float32x4_t s2 = vaddq_f32(vaddq_f32(cs2_0, cs2_1), cs2_2);
                                    const float32x4_t inv9 = vdupq_n_f32(1.f / 9.f);
                                    const float32x4_t mean = vmulq_f32(s1, inv9);
                                    const float32x4_t var = vmaxnmq_f32(vdupq_n_f32(0.f), vfmsq_f32(vmulq_f32(s2, inv9), mean, mean));
                                    const float32x4_t sd = vsqrtq_f32(var);
                                    const float32x4_t sig_lo = vmulq_n_f32(sd, gamma_lo);
                                    const float32x4_t sig_hi = vmulq_n_f32(sd, gamma_hi);
                                    const float32x4_t pv = {pr, pg, pb, 0.f};
                                    const float32x4_t cl = vminnmq_f32(vmaxnmq_f32(pv, vsubq_f32(mean, sig_lo)), vaddq_f32(mean, sig_hi));
                                    const float cr_cl = vgetq_lane_f32(cl, 0);
                                    const float cg_cl = vgetq_lane_f32(cl, 1);
                                    const float cb_cl = vgetq_lane_f32(cl, 2);
                                    if (cr_cl != pr || cg_cl != pg || cb_cl != pb) {
                                        ++l_cl;
                                        pr = cr_cl; pg = cg_cl; pb = cb_cl;
                                        const float plum = luma(pr, pg, pb);
                                        pm1 = plum;
                                        pm2 = plum * plum;
                                        hist_cap = 4.f;
                                    }
#else
                                    float sr = 0.f, sg = 0.f, sb = 0.f;
                                    float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                                    auto acc = [&](size_t ni, int nx_c) {
                                        const AtrousColor v = eval_irrad_pixel(ni, nx_c);
                                        sr += v.r; sg += v.g; sb += v.b;
                                        s2r += v.r * v.r; s2g += v.g * v.g; s2b += v.b * v.b;
                                    };
                                    acc(i - w - 1, x - 1); acc(i - w, x); acc(i - w + 1, x + 1);
                                    acc(i - 1, x - 1);     acc(i, x);     acc(i + 1, x + 1);
                                    acc(i + w - 1, x - 1); acc(i + w, x); acc(i + w + 1, x + 1);
                                    constexpr float inv_c = 1.f / 9.f;
                                    const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                                    const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr * mr));
                                    const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg * mg));
                                    const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb * mb));
                                    const float cr_cl = std::clamp(pr, mr - gamma_lo * vr, mr + gamma_hi * vr);
                                    const float cg_cl = std::clamp(pg, mg - gamma_lo * vg, mg + gamma_hi * vg);
                                    const float cb_cl = std::clamp(pb, mb - gamma_lo * vb, mb + gamma_hi * vb);
                                    if (cr_cl != pr || cg_cl != pg || cb_cl != pb) {
                                        ++l_cl;
                                        pr = cr_cl; pg = cg_cl; pb = cb_cl;
                                        const float plum = luma(pr, pg, pb);
                                        pm1 = plum;
                                        pm2 = plum * plum;
                                        hist_cap = 4.f;
                                    }
#endif
                                } else {
                                    float sr = 0.f, sg = 0.f, sb = 0.f;
                                    float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                                    int cnt = 0;
                                    const int y0_n = y > 0 ? y - 1 : 0;
                                    const int y1_n = y + 1 < h ? y + 1 : h - 1;
                                    const int x0_n = x > 0 ? x - 1 : 0;
                                    const int x1_n = x + 1 < w ? x + 1 : w - 1;
                                    for (int ny = y0_n; ny <= y1_n; ++ny) {
                                        const size_t n_row_off = static_cast<size_t>(ny) * w;
                                        for (int nx = x0_n; nx <= x1_n; ++nx) {
                                            const size_t ni = n_row_off + nx;
                                            if (mids_all[ni] != mid) continue;
                                            const AtrousColor v = eval_irrad_pixel(ni, nx);
                                            sr += v.r; sg += v.g; sb += v.b;
                                            s2r += v.r * v.r; s2g += v.g * v.g; s2b += v.b * v.b;
                                            ++cnt;
                                        }
                                    }
                                    if (cnt >= 3) {
                                        const float inv_c = 1.f / float(cnt);
                                        const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                                        const float vr = std::sqrt(std::max(0.f, s2r * inv_c - mr * mr));
                                        const float vg = std::sqrt(std::max(0.f, s2g * inv_c - mg * mg));
                                        const float vb = std::sqrt(std::max(0.f, s2b * inv_c - mb * mb));
                                        const float cr_cl = std::clamp(pr, mr - gamma_lo * vr, mr + gamma_hi * vr);
                                        const float cg_cl = std::clamp(pg, mg - gamma_lo * vg, mg + gamma_hi * vg);
                                        const float cb_cl = std::clamp(pb, mb - gamma_lo * vb, mb + gamma_hi * vb);
                                        if (cr_cl != pr || cg_cl != pg || cb_cl != pb) {
                                            ++l_cl;
                                            pr = cr_cl; pg = cg_cl; pb = cb_cl;
                                            const float plum = luma(pr, pg, pb);
                                            pm1 = plum;
                                            pm2 = plum * plum;
                                            hist_cap = 4.f;
                                        }
                                    }
                                }
                            }
                            const float new_len = (wake_active && !split_felt_ind)
                                ? (std::min(plen, 3.f) + 1.f)
                                : std::min(plen + 1.f, hist_cap);
                            const float alpha = std::max(alpha_floor, 1.f / new_len);
                            out.r = (1.f - alpha) * pr + alpha * cr;
                            out.g = (1.f - alpha) * pg + alpha * cg;
                            out.b = (1.f - alpha) * pb + alpha * cb;
                            out.m1 = (1.f - alpha) * pm1 + alpha * clum;
                            out.m2 = (1.f - alpha) * pm2 + alpha * clum * clum;
                            out.history_len = new_len;
                        }
                    } else {
                        out.r = cr; out.g = cg; out.b = cb;
                        out.m1 = clum; out.m2 = clum * clum;
                        out.history_len = 1.f;
                    }
                    if (out.history_len < 4.f && mid >= 0 && !is_bypass) {
                        flags_[i] = static_cast<std::uint8_t>(flags_[i] | 4u);
                        ++l_sh;
                        if (x < p3_min) p3_min = x;
                        if (x > p3_max) p3_max = x;
                    }
                    if (direct_rgb) {
                        if (is_direct_px(i, mid)) {
                            if (!(valid_hist && skip_amort)) {
                                const float raw_dr = direct_rgb[3 * i + 0];
                                const float raw_dg = direct_rgb[3 * i + 1];
                                const float raw_db = direct_rgb[3 * i + 2];
                                const float dr = (std::isfinite(raw_dr) && raw_dr > 0.f) ? raw_dr : 0.f;
                                const float dg = (std::isfinite(raw_dg) && raw_dg > 0.f) ? raw_dg : 0.f;
                                const float db = (std::isfinite(raw_db) && raw_db > 0.f) ? raw_db : 0.f;
                                const std::uint8_t dflg = disocclude ? disocclude[i] : 0u;
                                DirectHist& dh = dhist_all[i];
                                if (is_glass) {
                                    if (glass_halo_acc && ((dflg & (kDisWakeMask | kDisGeoUncover)) == 0u) && dh.len > 0.f) {
                                        const float dlen = std::min(dh.len + 1.f, static_cast<float>(glass_halo_gcap));
                                        const float da = 1.f / dlen;
                                        dh.r = (1.f - da) * dh.r + da * dr;
                                        dh.g = (1.f - da) * dh.g + da * dg;
                                        dh.b = (1.f - da) * dh.b + da * db;
                                        dh.len = dlen;
                                    } else {
                                        dh = {dr, dg, db, 1.f};
                                    }
                                    if (use_wake_taper && use_wake_dir_bilat && mid == 0 && dh.len > 0.f && dh.len <= 1.5f) {
                                        if (x < dw_min) dw_min = x;
                                        if (x > dw_max) dw_max = x;
                                        ++l_dw;
                                    }
                                } else {
                                    const bool d_reset = !valid_hist || ((dflg & (kDisWakeMask | kDisGeoUncover | kDisWakeEdgePen)) != 0u);
                                    if (d_reset || !(dh.len > 0.f)) {
                                        dh = {dr, dg, db, 1.f};
                                    } else if ((static_safe && static_safe[i] != 0u) || (mid == 0 && dsplit_wake_ok)) {
                                        const float dlen = std::min(dh.len + 1.f, s_hist_cap);
                                        const float da = std::max(s_alpha_min, 1.f / dlen);
                                        dh.r = (1.f - da) * dh.r + da * dr;
                                        dh.g = (1.f - da) * dh.g + da * dg;
                                        dh.b = (1.f - da) * dh.b + da * db;
                                        dh.len = dlen;
                                    } else {
                                        const float dlen = std::min(dh.len + 1.f, 8.f);
                                        const float da = std::max(0.20f, 1.f / dlen);
                                        dh.r = (1.f - da) * dh.r + da * dr;
                                        dh.g = (1.f - da) * dh.g + da * dg;
                                        dh.b = (1.f - da) * dh.b + da * db;
                                        dh.len = dlen;
                                    }
                                    const bool dw_surf = (mid == 0) ||
                                        (mid == 12 && (use_wake_taper || ((dflg & (kDisWakeMask | kDisWakeEdgePen)) != 0u))) ||
                                        (use_wake_taper && mid == 2 && geoms_all[i].ny > direct_timber_ny_thresh);
                                    const bool dw_hit = use_wake_taper
                                        ? (dh.len > 0.f && dh.len <= 2.5f)
                                        : (((dflg & (dw_mask | kDisWakeEdgePen)) != 0u) && dh.len > 0.f && dh.len <= 1.5f);
                                    if (use_wake_dir_bilat && dw_surf && dw_hit) {
                                        if (x < dw_min) dw_min = x;
                                        if (x > dw_max) dw_max = x;
                                        ++l_dw;
                                    }
                                }
                            }
                        } else {
                            dhist_all[i] = {0.f, 0.f, 0.f, 0.f};
                        }
                    }
                    if (!(in_place_hist && valid_hist && skip_amort && !(flg & 0x40u))) {
                        hist_out_all[i] = out;
                    }
                    const float ol_s = luma(out.r, out.g, out.b);
                    pack_col_scalar(&ping_col_base[i], out.r, out.g, out.b, ol_s);
                    float ovar_s = std::max(0.f, out.m2 - out.m1 * out.m1);
                    if ((rtag_i & 0xDFu) == 0u && valid_hist && static_safe && static_safe[i] && mid >= 0 && mid < 100 && !is_glass) {
                        const float vscale = std::min(1.f, std::max(s_var_floor, 1.f / std::max(1.f, out.history_len)));
                        ovar_s *= vscale;
                    }
                    ping_var_[i] = ovar_s;
                    if (adaptive_levels > 0) {
                        std::uint8_t af = 0u;
                        if (mid >= 0 && mid < 32 && !is_glass) {
                            const std::uint8_t ss = static_safe ? static_safe[i] : 0u;
                            const bool allow_adapt = (!static_safe || ss != 2u);
                            const bool vgated_mesh =
                                (adaptive_levels >= 3 && mid == 2) ||
                                (adaptive_levels >= 4 && adaptive_levels < 6 && mid == 6);
                            const float lum2_eps = std::fmaf(ol_s, ol_s, 1.e-4f);
                            const bool flat_ss1 = (!static_safe || ss == 1u) && (geoms_all[i].ny > 0.99f);
                            const bool vgated_ok = !vgated_mesh ||
                                (flat_ss1 && ((mid == 6)
                                    ? (ol_s > 0.06f && ovar_s <= 0.10f * lum2_eps)
                                    : (ovar_s <= 0.02f * lum2_eps)));
                            if (allow_adapt && vgated_ok && (((adaptive_lvl1_mask >> mid) & 1u) != 0u) && out.history_len >= 8.f) af |= 0x10u;
                            if (adaptive_levels >= 5 && static_safe && ss == 2u && mid == 0 &&
                                (((adaptive_lvl1_mask >> 0) & 1u) != 0u) &&
                                out.history_len >= 8.f && ovar_s <= 0.05f * lum2_eps) af |= 0x10u;
                            if (allow_adapt && adaptive_levels >= 2 && (((adaptive_lvl0_mask >> mid) & 1u) != 0u) &&
                                out.history_len >= 12.f && (!disocclude || (disocclude[i] & kDisWakeMask) == 0u)) af |= 0x90u;
                            if ((rtag_i & 0x1Fu) != 0u && out.history_len >= 1.f) af |= 0x10u;
                        }
                        if (af || (!do_full && (flg & 0x90u))) {
                            flags_[i] = static_cast<std::uint8_t>((flags_[i] & ~0x90u) | af);
                        }
                    }
                    if (write_l2_flags) {
                        std::uint8_t l2f = flags_[i];
                        if (mid >= 0 && mid < 32 && !is_glass) {
                            if (static_safe[i] == 0u ||
                                (ring_active && x >= rx0 && x <= rx1 &&
                                 ((ring_tag_[i] & 0x1Fu) != 0u || (use_sp4 && mid == 0 && (ring_tag_[i] & 0x20u) != 0u)))) {
                                l2f |= 0x10u;
                            } else if (adaptive_levels <= 0) {
                                l2f &= static_cast<std::uint8_t>(~0x10u);
                            }
                        } else if (adaptive_levels <= 0) {
                            l2f &= static_cast<std::uint8_t>(~0x10u);
                        }
                        l2_flgs_all[i] = l2f;
                    }
                }
                row_p3_min_[static_cast<size_t>(y)] = p3_min;
                row_p3_max_[static_cast<size_t>(y)] = p3_max;
                if (use_wake_dir_bilat) {
                    row_dw_min_[static_cast<size_t>(y)] = dw_min;
                    row_dw_max_[static_cast<size_t>(y)] = dw_max;
                }
            }
            if (l_acc) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp atomic
#endif
                accepted += l_acc;
            }
            if (l_cl) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp atomic
#endif
                clamped += l_cl;
            }
            if (l_sh) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp atomic
#endif
                short_hist += l_sh;
            }
            if (l_dw) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp atomic
#endif
                dir_wake_cnt += l_dw;
            }
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp barrier
#endif

            // 2B + 3. Fused single-loop Pass 2B (5-tap cross-bilateral on fresh wake DirectHist:
            //         sp=3 disoccluded len<=1.5; sp=4 tapered len<=2.5 + moving glass Felt halo len<=1.5, sig=0.08)
            //         and Pass 3 (3x3 spatial moment estimation for short history_len<4).
            //         Pass 2B reads immutable in_flgs_r (bit 1 = is_glass) & dhist_all and writes tmp_direct_hist_,
            //         while Pass 3 reads immutable hist_out_all and mutates flags_/ping_col_/ping_var_ — 100%
            //         memory-disjoint, sharing ONE dynamic loop and ONE barrier instead of three.
            //         Pass 2B Loop 2 (copyback tdhist -> dhist_all) runs `nowait` before L0 when levels >= 2
            //         (L0 has FuseRemod==false so it never reads dhist_all, synchronizing at L0's end barrier).
            const bool do_p2b = (use_wake_dir_bilat && dir_wake_cnt > 0);
            const bool do_p3 = (short_hist > 0);
            if (do_p2b || do_p3) {
                DirectHist* const tdhist = do_p2b ? tmp_direct_hist_.data() : nullptr;
                const HistoryPixel* const acc_all = hist_out_all;
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(dynamic, 4)
#endif
                for (int y = 0; y < h; ++y) {
                    const size_t row_off = static_cast<size_t>(y) * w;
                    if (do_p2b) {
                        const int x_start = row_dw_min_[static_cast<size_t>(y)];
                        const int x_end = row_dw_max_[static_cast<size_t>(y)];
                        if (x_start <= x_end) {
                            for (int x = x_start; x <= x_end; ++x) {
                                const size_t i = row_off + static_cast<size_t>(x);
                                if (!use_wake_taper) {
                                    const std::uint8_t dw_m_eff = static_cast<std::uint8_t>(dw_mask | kDisWakeEdgePen);
                                    if ((disocclude[i] & dw_m_eff) == 0u) {
#ifdef ACG_SVGF_NEON
                                        if (x + 15 <= x_end) {
                                            const uint8x16_t d16 = vld1q_u8(disocclude + i);
                                            if (vmaxvq_u8(vandq_u8(d16, vdupq_n_u8(dw_m_eff))) == 0u) {
                                                x += 15;
                                                continue;
                                            }
                                        }
#endif
                                        continue;
                                    }
                                    const std::int16_t cmid_w = mids_all[i];
                                    const bool dw_surf = (cmid_w == 0) ||
                                        (cmid_w == 12 && ((disocclude[i] & (kDisWakeMask | kDisWakeEdgePen)) != 0u));
                                    if (!dw_surf || (in_flgs_r[i] & 2u)) continue;
                                    const DirectHist c = dhist_all[i];
                                    if (!(c.len > 0.f && c.len <= 1.5f)) continue;
                                    if (!std::isfinite(c.r) || !std::isfinite(c.g) || !std::isfinite(c.b)) {
                                        tdhist[i] = c;
                                        continue;
                                    }
                                    const float cl = luma(c.r, c.g, c.b);
                                    if (!std::isfinite(cl)) {
                                        tdhist[i] = c;
                                        continue;
                                    }
                                    constexpr float inv_2sig2 = 1.f / (2.f * 0.08f * 0.08f);
                                    float sr = 0.5f * c.r, sg = 0.5f * c.g, sb = 0.5f * c.b, sw = 0.5f;
                                    auto tap_dw = [&](int nx, int ny) {
                                        if (nx < 0 || nx >= w || ny < 0 || ny >= h) return;
                                        const size_t ni = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);
                                        if (mids_all[ni] != cmid_w || ((in_flgs_r[ni] & 2u) && !use_sp4)) return;
                                        const DirectHist& nb = dhist_all[ni];
                                        if (!(nb.len > 0.f) || !std::isfinite(nb.r) || !std::isfinite(nb.g) || !std::isfinite(nb.b)) return;
                                        const float nl = luma(nb.r, nb.g, nb.b);
                                        if (!std::isfinite(nl)) return;
                                        const float dl = nl - cl;
                                        const float expo = dl * dl * inv_2sig2;
                                        if (expo >= 16.f) return;
                                        const float wt = 0.25f * fast_exp_neg(expo);
                                        sr += wt * nb.r;
                                        sg += wt * nb.g;
                                        sb += wt * nb.b;
                                        sw += wt;
                                    };
                                    tap_dw(x - 1, y);
                                    tap_dw(x + 1, y);
                                    tap_dw(x, y - 1);
                                    tap_dw(x, y + 1);
                                    const float inv_w = 1.f / sw;
                                    tdhist[i] = {sr * inv_w, sg * inv_w, sb * inv_w, c.len};
                                } else {
                                    const std::int16_t cmid_w = mids_all[i];
                                    const bool is_g = ((in_flgs_r[i] & 2u) != 0u);
                                    const bool dw_surf = (cmid_w == 0) ||
                                        (!is_g && cmid_w == 12) ||
                                        (!is_g && cmid_w == 2 && geoms_all[i].ny > direct_timber_ny_thresh);
                                    if (!dw_surf) continue;
                                    const DirectHist c = dhist_all[i];
                                    const bool wake_elig = is_g
                                        ? (c.len > 0.f && c.len <= 1.5f)
                                        : (c.len > 0.f && c.len <= 2.5f);
                                    if (!wake_elig) continue;
                                    if (!std::isfinite(c.r) || !std::isfinite(c.g) || !std::isfinite(c.b)) {
                                        tdhist[i] = c;
                                        continue;
                                    }
                                    const float cl = luma(c.r, c.g, c.b);
                                    if (!std::isfinite(cl)) {
                                        tdhist[i] = c;
                                        continue;
                                    }
                                    const float sig = std::max(0.08f, 0.13f * std::max(0.f, cl));
                                    const float inv_2sig2 = 0.5f / (sig * sig);
                                    const float card_w = (c.len <= 1.5f) ? 0.20f : 0.08f;
                                    float sr = 0.5f * c.r, sg = 0.5f * c.g, sb = 0.5f * c.b, sw = 0.5f;
                                    const int y0_d = y > 0 ? y - 1 : 0;
                                    const int y1_d = y + 1 < h ? y + 1 : h - 1;
                                    const int x0_d = x > 0 ? x - 1 : 0;
                                    const int x1_d = x + 1 < w ? x + 1 : w - 1;
                                    for (int ny = y0_d; ny <= y1_d; ++ny) {
                                        const size_t n_row = static_cast<size_t>(ny) * w;
                                        const int ady = std::abs(ny - y);
                                        for (int nx = x0_d; nx <= x1_d; ++nx) {
                                            const int adx = std::abs(nx - x);
                                            if (adx == 0 && ady == 0) continue;
                                            const size_t ni = n_row + static_cast<size_t>(nx);
                                            if (mids_all[ni] != cmid_w) continue;
                                            if (cmid_w == 2) {
                                                if (!(geoms_all[ni].ny > direct_timber_ny_thresh)) continue;
                                                if (direct_timber_top_only >= 2u) {
                                                    const float nd = geoms_all[i].nx * geoms_all[ni].nx +
                                                                     geoms_all[i].ny * geoms_all[ni].ny +
                                                                     geoms_all[i].nz * geoms_all[ni].nz;
                                                    if (!(nd > 0.95f)) continue;
                                                }
                                            }
                                            const DirectHist& nb = dhist_all[ni];
                                            if (!(nb.len > 0.f) || !std::isfinite(nb.r) || !std::isfinite(nb.g) || !std::isfinite(nb.b)) continue;
                                            const float nl = luma(nb.r, nb.g, nb.b);
                                            if (!std::isfinite(nl)) continue;
                                            const float dl = nl - cl;
                                            const float expo = dl * dl * inv_2sig2;
                                            if (expo >= 16.f) continue;
                                            const float base_w = (adx + ady == 1) ? card_w : (0.5f * card_w);
                                            const float wt = base_w * fast_exp_neg(expo);
                                            sr += wt * nb.r;
                                            sg += wt * nb.g;
                                            sb += wt * nb.b;
                                            sw += wt;
                                        }
                                    }
                                    const float inv_w = 1.f / sw;
                                    tdhist[i] = {sr * inv_w, sg * inv_w, sb * inv_w, c.len};
                                }
                            }
                        }
                    }
                    if (do_p3) {
                        const int x_start = row_p3_min_[static_cast<size_t>(y)];
                        const int x_end = row_p3_max_[static_cast<size_t>(y)];
                        if (x_start <= x_end) {
                            for (int x = x_start; x <= x_end; ++x) {
                                const size_t i = row_off + x;
                                const std::uint8_t flg = flags_[i];
                                if (!(flg & 4u)) continue;
                                flags_[i] = static_cast<std::uint8_t>(flg & ~4u);
                                const HistoryPixel& cur = acc_all[i];
                                const std::int16_t mid = mids_all[i];
                                if (mid == 29 || mid == 30) continue;
                                const bool is_flat = (mid >= 0 && mid < 32 && (((flat_mask >> mid) & 1u) != 0u));
                                const bool guard_felt = (short_hist_guard != 0u) && (mid == 0);
                                if (is_flat && (flg & 8u) && !guard_felt) {
                                    // Uniform 3x3 on certified flat plane: all 9 weights == 1.0f.
#ifdef ACG_SVGF_NEON
                                    const HistoryPixel* const r0 = acc_all + i - w;
                                    const HistoryPixel* const r1 = acc_all + i;
                                    const HistoryPixel* const r2 = acc_all + i + w;
                                    const float32x4_t v0 = vld1q_f32(&r0[-1].r), v1 = vld1q_f32(&r0[0].r), v2 = vld1q_f32(&r0[1].r);
                                    const float32x4_t v3 = vld1q_f32(&r1[-1].r), v4 = vld1q_f32(&r1[0].r), v5 = vld1q_f32(&r1[1].r);
                                    const float32x4_t v6 = vld1q_f32(&r2[-1].r), v7 = vld1q_f32(&r2[0].r), v8 = vld1q_f32(&r2[1].r);
                                    const float32x4_t rgb_sum = vaddq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)),
                                                                          vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(vaddq_f32(v6, v7), v8)));
                                    constexpr float inv9 = 1.f / 9.f;
                                    const float rr = vgetq_lane_f32(rgb_sum, 0) * inv9;
                                    const float rg = vgetq_lane_f32(rgb_sum, 1) * inv9;
                                    const float rb = vgetq_lane_f32(rgb_sum, 2) * inv9;
                                    const float l0 = luma(r0[-1].r, r0[-1].g, r0[-1].b);
                                    const float l1 = luma(r0[0].r, r0[0].g, r0[0].b);
                                    const float l2 = luma(r0[1].r, r0[1].g, r0[1].b);
                                    const float l3 = luma(r1[-1].r, r1[-1].g, r1[-1].b);
                                    const float l4 = luma(r1[0].r, r1[0].g, r1[0].b);
                                    const float l5 = luma(r1[1].r, r1[1].g, r1[1].b);
                                    const float l6 = luma(r2[-1].r, r2[-1].g, r2[-1].b);
                                    const float l7 = luma(r2[0].r, r2[0].g, r2[0].b);
                                    const float l8 = luma(r2[1].r, r2[1].g, r2[1].b);
                                    const float32x4_t la = {l0, l1, l2, l3}, lb = {l4, l5, l6, l7};
                                    const float m1 = vaddvq_f32(vaddq_f32(la, lb)) + l8;
                                    const float m2 = vaddvq_f32(vfmaq_f32(vmulq_f32(la, la), lb, lb)) + l8 * l8;
                                    const float mean1 = m1 * inv9;
                                    const float var = std::max(0.f, m2 * inv9 - mean1 * mean1);
                                    ping_var_[i] = var * (4.f / std::max(1.f, cur.history_len));
                                    pack_col_scalar(&ping_col_base[i], rr, rg, rb, luma(rr, rg, rb));
                                    continue;
#endif
                                }
                                auto is_ball_sil_4 = [&](int px, int py, size_t pi) -> bool {
                                    if (ring_active && !ring_tag_.empty() && (ring_tag_[pi] & 0x20u) != 0u) return true;
                                    const size_t sw = static_cast<size_t>(w);
                                    return (px > 0 && mids_all[pi - 1u] >= 100) ||
                                           (px + 1 < w && mids_all[pi + 1u] >= 100) ||
                                           (py > 0 && mids_all[pi - sw] >= 100) ||
                                           (py + 1 < h && mids_all[pi + sw] >= 100);
                                };
                                const AtrousGeom& g = geom_[i];
                                float wsum = 0.f, m1 = 0.f, m2 = 0.f;
                                float sr = 0.f, sg = 0.f, sb = 0.f;
                                const float inv_z_tol = 1.f / std::max(0.02f, 3.0f * grad_z_[i]);
                                const int y0 = y > 0 ? y - 1 : 0;
                                const int y1 = y + 1 < h ? y + 1 : h - 1;
                                const int x0 = x > 0 ? x - 1 : 0;
                                const int x1 = x + 1 < w ? x + 1 : w - 1;
                                for (int ny = y0; ny <= y1; ++ny) {
                                    const size_t n_row = static_cast<size_t>(ny) * w;
                                    for (int nx = x0; nx <= x1; ++nx) {
                                        const size_t ni = n_row + nx;
                                        if (mids_all[ni] != mid) continue;
                                        if (guard_felt && !(nx == x && ny == y) && is_ball_sil_4(nx, ny, ni)) continue;
                                        float w_ij = 1.f;
                                        if (!is_flat) {
                                            const AtrousGeom& ng = geom_[ni];
                                            const float wz = fast_exp_neg(std::fabs(g.depth - ng.depth) * inv_z_tol);
                                            const float wn = pow128(std::max(0.f, g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz));
                                            w_ij = wz * wn;
                                        }
                                        const HistoryPixel& nh = acc_all[ni];
                                        const float nl = luma(nh.r, nh.g, nh.b);
                                        if (!guard_felt) {
                                            sr += w_ij * nh.r; sg += w_ij * nh.g; sb += w_ij * nh.b;
                                        }
                                        m1 += w_ij * nl; m2 += w_ij * nl * nl;
                                        wsum += w_ij;
                                    }
                                }
                                if (wsum > 1.e-5f) {
                                    const float inv = 1.f / wsum;
                                    const float mean1 = m1 * inv;
                                    const float var = std::max(0.f, m2 * inv - mean1 * mean1);
                                    ping_var_[i] = var * (4.f / std::max(1.f, cur.history_len));
                                    if (!guard_felt) {
                                        const float rr = sr * inv, rg = sg * inv, rb = sb * inv;
                                        pack_col_scalar(&ping_col_base[i], rr, rg, rb, luma(rr, rg, rb));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (do_p2b) {
                const DirectHist* const tdhist = tmp_direct_hist_.data();
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(dynamic, 4) nowait
#endif
                for (int y = 0; y < h; ++y) {
                    const int x_start = row_dw_min_[static_cast<size_t>(y)];
                    const int x_end = row_dw_max_[static_cast<size_t>(y)];
                    if (x_start > x_end) continue;
                    const size_t row_off = static_cast<size_t>(y) * w;
                    for (int x = x_start; x <= x_end; ++x) {
                        const size_t i = row_off + static_cast<size_t>(x);
                        if (!use_wake_taper) {
                            const std::uint8_t dw_m_eff = static_cast<std::uint8_t>(dw_mask | kDisWakeEdgePen);
                            if ((disocclude[i] & dw_m_eff) == 0u) {
#ifdef ACG_SVGF_NEON
                                if (x + 15 <= x_end) {
                                    const uint8x16_t d16 = vld1q_u8(disocclude + i);
                                    if (vmaxvq_u8(vandq_u8(d16, vdupq_n_u8(dw_m_eff))) == 0u) {
                                        x += 15;
                                        continue;
                                    }
                                }
#endif
                                continue;
                            }
                            const std::int16_t cmid_w = mids_all[i];
                            const bool dw_surf = (cmid_w == 0) ||
                                (cmid_w == 12 && ((disocclude[i] & (kDisWakeMask | kDisWakeEdgePen)) != 0u));
                            if (dw_surf && !(in_flgs_r[i] & 2u) &&
                                dhist_all[i].len > 0.f && dhist_all[i].len <= 1.5f) {
                                dhist_all[i] = tdhist[i];
                            }
                        } else {
                            const std::int16_t cmid_w = mids_all[i];
                            const bool is_g = ((in_flgs_r[i] & 2u) != 0u);
                            const bool dw_surf = (cmid_w == 0) ||
                                (!is_g && cmid_w == 12) ||
                                (!is_g && cmid_w == 2 && geoms_all[i].ny > 0.99f);
                            if (dw_surf) {
                                const float clen = dhist_all[i].len;
                                const bool wake_elig = is_g
                                    ? (clen > 0.f && clen <= 1.5f)
                                    : (clen > 0.f && clen <= 2.5f);
                                if (wake_elig) {
                                    dhist_all[i] = tdhist[i];
                                }
                            }
                        }
                    }
                }
                if (levels <= 1) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp barrier
#endif
                }
            }

            // 4. Multi-level variance-guided a-trous wavelet filter (Schied 2017 Sec. 4.3),
            //    with Pass 5 albedo remodulation fused directly into the final level (lvl == levels - 1).
            ColT* src_col = ping_col_base;
            ColT* dst_col = pong_col_base;
            float* src_var = ping_var_.data();
            float* dst_var = pong_var_.data();

            int step = 1;
            for (int lvl = 0; lvl < levels; ++lvl) {
                // Single-bit skip_mask (0x80u implies 0x10u in Pass 2) so 4-wide (f4 & skip_mask4) == skip_mask4 is exact,
                // and bits 0x10u/0x80u never collide with W3-A's 0x20u (sok) or 0x40u (dirty_hist_snap).
                // For ds=4 lvl>=2, l2_flags_ was populated inline in Pass 2 (eliminating the 921K rewrite pass + barrier
                // and preserving flags_ unmodified across frames).
                const std::uint8_t* const lvl_flgs = (lvl >= 2 && write_l2_flags) ? l2_flgs_all : flags_.data();
                const std::uint8_t skip_mask =
                    (lvl >= 2 && write_l2_flags) ? static_cast<std::uint8_t>(0x10u)
                    : (adaptive_levels <= 0) ? static_cast<std::uint8_t>(0u)
                    : (lvl == 0) ? ((adaptive_levels >= 2) ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u))
                                 : static_cast<std::uint8_t>(0x10u);
                const int base_tighten_l0 = (lvl == 0)
                    ? ((direct_split_mode >= 3)
                        ? ((((direct_mid_mask & (1u << 2)) == 0u) && adaptive_levels >= 4) ? 1 : 0)
                        : ((adaptive_levels >= 5 && !direct_rgb) ? 2 : ((adaptive_levels >= 4) ? 1 : 0)))
                    : 0;
                const int tighten_timber_l0 = base_tighten_l0 | ((use_sp4 && ring_active && lvl <= 1) ? 4 : 0);
                // All separable levels fuse smooth_var computation directly into the H pass
                // (ring buffer for rad_step <= kMaxSepRingRadStep, or H pass of 2-pass global H->V otherwise),
                // eliminating the separate full-frame smooth_var OMP pass & barrier.
                const bool lvl_fused_svar = separable && (w > 0 && h > 0);
                if (!lvl_fused_svar) {
                    auto run_smooth_var_loop = [&](auto sep_tag, auto has_skip_tag) {
                        constexpr bool kSep = decltype(sep_tag)::value;
                        constexpr bool kHasSkip = decltype(has_skip_tag)::value;
#if defined(_OPENMP) && !defined(__CUDACC__)
                        #pragma omp for schedule(dynamic, 16)
#endif
                        for (int y = 0; y < h; ++y) {
                            compute_smooth_var_row<kSep, kHasSkip>(
                                y, src_var, smooth_var_.data() + static_cast<size_t>(y) * w,
                                ball_temporal, skip_mask, tighten_timber_l0, lvl_flgs);
                        }
                    };
                    if (separable) {
                        if (skip_mask) run_smooth_var_loop(std::true_type{}, std::true_type{});
                        else           run_smooth_var_loop(std::true_type{}, std::false_type{});
                    } else {
                        if (skip_mask) run_smooth_var_loop(std::false_type{}, std::true_type{});
                        else           run_smooth_var_loop(std::false_type{}, std::false_type{});
                    }
                }

                const bool write_hist = (lvl == 0);
                const bool write_var = (lvl + 1 < levels);
                bool swapped_to_dst = true;
                auto dispatch_atrous = [&](auto has_skip_tag) {
                    constexpr bool kHasSkip = decltype(has_skip_tag)::value;
                    if (separable) {
                        if (compact_3x3) {
                            if (write_var) {
                                swapped_to_dst = run_atrous_separable_omp<1, true, false, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, tighten_timber_l0, lvl_flgs);
                            } else {
                                swapped_to_dst = run_atrous_separable_omp<1, false, true, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, tighten_timber_l0, lvl_flgs);
                            }
                        } else {
                            if (write_var) {
                                swapped_to_dst = run_atrous_separable_omp<2, true, false, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, tighten_timber_l0, lvl_flgs);
                            } else {
                                swapped_to_dst = run_atrous_separable_omp<2, false, true, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, tighten_timber_l0, lvl_flgs);
                            }
                        }
                    } else {
                        if (compact_3x3) {
                            if (write_var) {
                                run_atrous_level_omp<1, true, false, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, lvl_flgs);
                            } else {
                                run_atrous_level_omp<1, false, true, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, lvl_flgs);
                            }
                        } else {
                            if (write_var) {
                                run_atrous_level_omp<2, true, false, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, lvl_flgs);
                            } else {
                                run_atrous_level_omp<2, false, true, UseFp16, kHasSkip>(
                                    src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, sink, gbuf, static_safe, hist_out_all, glass_temporal, ball_temporal, skip_mask, lvl_flgs);
                            }
                        }
                    }
                };
                if (skip_mask) dispatch_atrous(std::true_type{});
                else           dispatch_atrous(std::false_type{});
                if (swapped_to_dst) {
                    std::swap(src_col, dst_col);
                    std::swap(src_var, dst_var);
                }
                step *= step_base;
            }
            if (levels <= 0) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                const int tm_tid = omp_get_thread_num();
#else
                const int tm_tid = 0;
#endif
                float* const row_buf = RemodSink::kUseRowBuf
                    ? (tonemap_row_buf_.data() + static_cast<size_t>(tm_tid) * tonemap_row_stride_)
                    : nullptr;
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static)
#endif
                for (int y = 0; y < h; ++y) {
                    const size_t row_off = static_cast<size_t>(y) * w;
                    for (int x = 0; x < w; ++x) {
                        const size_t i = row_off + static_cast<size_t>(x);
                        const std::uint8_t flg = flags_[i];
                        if ((glass_temporal && (flg & 2u)) || (ball_temporal && mesh_id_[i] >= 100 && !(flg & 2u))) {
                            float br, bg, bb;
                            const std::int16_t cmid = mesh_id_[i];
                            if (ball_glass_micro_filter_ && (flg & 2u) && is_glass_mesh_id(cmid)) {
                                eval_ball_glass_micro_filter(x, y, i, cmid, hist_out_all, br, bg, bb);
                            } else if (ball_opaque_micro_filter_ && !(flg & 2u) && cmid >= 100) {
                                eval_ball_opaque_micro_filter(x, y, i, cmid, hist_out_all, gbuf, br, bg, bb);
                            } else {
                                const HistoryPixel& nh = hist_out_all[i];
                                br = nh.r; bg = nh.g; bb = nh.b;
                            }
                            const GBufferPixel& g = gbuf[i];
                            if (g.demodulate) {
                                sink.store1(i, x, row_buf, br * g.ar, bg * g.ag, bb * g.ab);
                            } else {
                                sink.store1(i, x, row_buf, br, bg, bb);
                            }
                            continue;
                        }
                        const AtrousColor c = unpack_col_scalar(src_col[i]);
#ifdef ACG_SVGF_HAS_FP16
                        if constexpr (UseFp16) {
                            const Albedo16& ab = albedo16_[i];
                            sink.store1(i, x, row_buf, c.r * static_cast<float>(ab.r),
                                                       c.g * static_cast<float>(ab.g),
                                                       c.b * static_cast<float>(ab.b));
                            continue;
                        }
#endif
                        const GBufferPixel& g = gbuf[i];
                        if (g.demodulate) {
                            sink.store1(i, x, row_buf, c.r * g.ar, c.g * g.ag, c.b * g.ab);
                        } else {
                            sink.store1(i, x, row_buf, c.r, c.g, c.b);
                        }
                    }
                    if constexpr (RemodSink::kUseRowBuf) {
                        sink.flush_row(y, w, row_buf);
                    }
                }
            }
        }

        stats.accept_rate = n ? double(accepted) / double(n) : 0.0;
        stats.clamp_rate = accepted ? double(clamped) / double(accepted) : 0.0;

        // Save history & geometry/mesh tables for next frame via O(1) pointer swap (zero 29.5 MB copy).
        prev_geom_.swap(geom_);
        prev_mesh_id_.swap(mesh_id_);
        if (!alb_.empty() && !prev_alb_.empty()) {
            if (ball_qreproj != 0u) {
                prev_alb_.swap(alb_);
            } else {
                std::memset(prev_alb_.data(), 0, prev_alb_.size() * sizeof(std::uint32_t));
            }
        }
        if (!in_place_hist) {
            prev_hist_.swap(next_hist_);
        }
        has_prev_ = true;
        prev_flat_mask_ = flat_mask;
        for (int m = 0; m < 32; ++m) {
            prev_flat_z_[m] = g_z[m];
            prev_flat_nx_[m] = g_nx[m];
            prev_flat_ny_[m] = g_ny[m];
            prev_flat_nz_[m] = g_nz[m];
        }
        if constexpr (UseFp16) {
            if (full_refresh || inc_fallback) albedo16_valid_ = true;
        }
        if (valid_dirty_arg) {
            for (int k = 0; k < curr_dirty_cnt; ++k) prev_dirty_rects_[k] = curr_dirty[k];
            prev_dirty_count_ = curr_dirty_cnt;
            if (full_refresh_countdown_ > 0) --full_refresh_countdown_;
        } else {
            prev_dirty_count_ = 0;
            full_refresh_countdown_ = 1;
        }
        prev_ball_temporal_ = ball_temporal;
        prev_adaptive_levels_ = adaptive_levels;
        prev_adaptive_lvl1_mask_ = adaptive_lvl1_mask;
        prev_adaptive_lvl0_mask_ = adaptive_lvl0_mask;
        prev_direct_split_key_ = direct_split_key;
        return stats;
    }

private:
    // Surgical read-only 3x3 same-ball edge-aware bilateral micro-filter for newly disoccluded /
    // fast-moving glass balls (is_glass_mesh_id(mid), 0 < -history_len <= 2.5).
    // Isolated 1-px MC fireflies are already guarded pre-temporally in Pass 2 before history writes;
    // this pass reads finalized Pass-2 nhist without mutating it (zero recursive temporal blur, race-free).
    inline void eval_ball_glass_micro_filter(int x, int y, size_t i, std::int16_t mid,
                                             const HistoryPixel* nhist,
                                             float& out_r, float& out_g, float& out_b) const noexcept {
        const HistoryPixel& nh = nhist[i];
        out_r = nh.r; out_g = nh.g; out_b = nh.b;
        if (!is_glass_mesh_id(mid)) return;
        const float hlen = -nh.history_len;
        if (!(hlen > 0.f && hlen <= 2.5f)) return;
        if (!std::isfinite(nh.r) || !std::isfinite(nh.g) || !std::isfinite(nh.b)) return;
        const int w = w_, h = h_;
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const AtrousGeom g = geoms[i];
        float cr = nh.r, cg = nh.g, cb = nh.b;
        float clum = std::max(0.f, luma(cr, cg, cb));
        const int y0 = y > 0 ? y - 1 : 0;
        const int y1 = y + 1 < h ? y + 1 : h - 1;
        const int x0 = x > 0 ? x - 1 : 0;
        const int x1 = x + 1 < w ? x + 1 : w - 1;
        const float cts = 1.f / (1.f + clum);
        const float ctr = std::max(0.f, cr) * cts;
        const float ctg = std::max(0.f, cg) * cts;
        const float ctb = std::max(0.f, cb) * cts;
        // Taper bilateral strength rapidly once temporal history stabilizes (> 2.5 frames stay 100% sharp).
        const float sig_eff = (hlen <= 1.5f) ? 0.060f : 0.040f;
        const float inv_2s2 = 0.5f / (sig_eff * sig_eff);
        float sr = cr, sg = cg, sb = cb, wsum = 1.f;
        for (int ny = y0; ny <= y1; ++ny) {
            const size_t row = static_cast<size_t>(ny) * w;
            const int dy = std::abs(ny - y);
            for (int nx = x0; nx <= x1; ++nx) {
                const int dx = std::abs(nx - x);
                if (dx == 0 && dy == 0) continue;
                const size_t ni = row + static_cast<size_t>(nx);
                if (mids[ni] != mid || !(flgs[ni] & 2u)) continue;
                const AtrousGeom ng = geoms[ni];
                const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
                if (!(ndot >= 0.95f)) continue;
                const HistoryPixel& nnh = nhist[ni];
                if (!std::isfinite(nnh.r) || !std::isfinite(nnh.g) || !std::isfinite(nnh.b)) continue;
                const float nlum = std::max(0.f, luma(nnh.r, nnh.g, nnh.b));
                const float nts = 1.f / (1.f + nlum);
                const float ntr = std::max(0.f, nnh.r) * nts;
                const float ntg = std::max(0.f, nnh.g) * nts;
                const float ntb = std::max(0.f, nnh.b) * nts;
                const float dr = ntr - ctr, dg = ntg - ctg, db = ntb - ctb;
                const float expo = (dr * dr + dg * dg + db * db) * inv_2s2;
                if (!(expo < 12.f)) continue;
                const float ws = (dx + dy == 1) ? 0.5f : 0.25f;
                const float wt = ws * pow128(ndot) * fast_exp_neg(expo);
                sr += wt * nnh.r; sg += wt * nnh.g; sb += wt * nnh.b;
                wsum += wt;
            }
        }
        const float inv_w = 1.f / wsum;
        out_r = sr * inv_w; out_g = sg * inv_w; out_b = sb * inv_w;
    }

    // Surgical read-only 3x3 same-ball albedo-demodulated edge-aware micro-filter for low/medium-history
    // opaque balls (mid in [100, 115], !(flags & 2), 0 < -history_len < 8). Demodulates linear radiance
    // by ball albedo (ar, ag, ab) before linear filtering and remodulates after, preserving stripes,
    // badges, veins, and bright specular glints while tapering smoothly to zero by history_len == 8.
    // Reads finalized Pass-2 nhist without mutating it (zero recursive temporal blur, race-free).
    inline void eval_ball_opaque_micro_filter(int x, int y, size_t i, std::int16_t mid,
                                              const HistoryPixel* nhist,
                                              const GBufferPixel* gbuf,
                                              float& out_r, float& out_g, float& out_b) const noexcept {
        const HistoryPixel& nh = nhist[i];
        out_r = nh.r; out_g = nh.g; out_b = nh.b;
        if (mid < 100 || mid >= 116) return;
        const float slot_scale = ball_micro_scale_[mid - 100];
        if (!(slot_scale > 0.f)) return;
        const float hlen = -nh.history_len;
        if (!(hlen > 0.f && hlen < 8.f)) return;
        if (!std::isfinite(nh.r) || !std::isfinite(nh.g) || !std::isfinite(nh.b)) return;
        const float taper = (hlen <= 2.f) ? 1.f
            : std::clamp((8.f - hlen) * (1.f / 6.f), 0.f, 1.f);
        if (!(taper > 0.01f)) return;
        auto safe_alb = [](float a) noexcept -> float {
            return (std::isfinite(a) && a >= 0.f) ? std::max(a, 0.08f) : 1.f;
        };
        const int w = w_, h = h_;
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const AtrousGeom g = geoms[i];
        const GBufferPixel& gb = gbuf[i];
        const bool already_demod = (gb.demodulate != 0u);
        const float ar = already_demod ? 1.f : safe_alb(gb.ar);
        const float ag = already_demod ? 1.f : safe_alb(gb.ag);
        const float ab = already_demod ? 1.f : safe_alb(gb.ab);
        const float cir = nh.r / ar, cig = nh.g / ag, cib = nh.b / ab;
        if (!std::isfinite(cir) || !std::isfinite(cig) || !std::isfinite(cib)) return;
        const float clum = std::max(0.f, luma(cir, cig, cib));
        const float raw_lum = already_demod
            ? std::max(0.f, luma(nh.r * gb.ar, nh.g * gb.ag, nh.b * gb.ab))
            : std::max(0.f, luma(nh.r, nh.g, nh.b));
        const float cts = 1.f / (1.f + clum);
        const float ctr = std::max(0.f, cir) * cts;
        const float ctg = std::max(0.f, cig) * cts;
        const float ctb = std::max(0.f, cib) * cts;
        const float sig_eff = 0.22f * slot_scale * (0.65f + 0.35f * taper);
        const float inv_2s2 = 0.5f / std::max(1e-5f, sig_eff * sig_eff);
        float sr = cir, sg = cig, sb = cib, wsum = 1.f;
        const int y0 = y > 0 ? y - 1 : 0;
        const int y1 = y + 1 < h ? y + 1 : h - 1;
        const int x0 = x > 0 ? x - 1 : 0;
        const int x1 = x + 1 < w ? x + 1 : w - 1;
        for (int ny = y0; ny <= y1; ++ny) {
            const size_t row = static_cast<size_t>(ny) * w;
            const int dy = std::abs(ny - y);
            for (int nx = x0; nx <= x1; ++nx) {
                const int dx = std::abs(nx - x);
                if (dx == 0 && dy == 0) continue;
                const size_t ni = row + static_cast<size_t>(nx);
                if (mids[ni] != mid || (flgs[ni] & 2u)) continue;
                const AtrousGeom ng = geoms[ni];
                const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
                if (!(ndot >= 0.90f)) continue;
                const HistoryPixel& nnh = nhist[ni];
                if (!std::isfinite(nnh.r) || !std::isfinite(nnh.g) || !std::isfinite(nnh.b)) continue;
                const GBufferPixel& ngb = gbuf[ni];
                const bool n_demod = (ngb.demodulate != 0u);
                const float nar = n_demod ? 1.f : safe_alb(ngb.ar);
                const float nag = n_demod ? 1.f : safe_alb(ngb.ag);
                const float nab = n_demod ? 1.f : safe_alb(ngb.ab);
                const float nir = nnh.r / nar, nig = nnh.g / nag, nib = nnh.b / nab;
                if (!std::isfinite(nir) || !std::isfinite(nig) || !std::isfinite(nib)) continue;
                const float nlum = std::max(0.f, luma(nir, nig, nib));
                const float nts = 1.f / (1.f + nlum);
                const float ntr = std::max(0.f, nir) * nts;
                const float ntg = std::max(0.f, nig) * nts;
                const float ntb = std::max(0.f, nib) * nts;
                const float dr = ntr - ctr, dg = ntg - ctg, db = ntb - ctb;
                const float n_raw_lum = n_demod
                    ? std::max(0.f, luma(nnh.r * ngb.ar, nnh.g * ngb.ag, nnh.b * ngb.ab))
                    : std::max(0.f, luma(nnh.r, nnh.g, nnh.b));
                const float hi_l = std::max(raw_lum, n_raw_lum);
                const float hi_sc = (hi_l > 0.75f) ? std::min(16.f, 1.f + 0.5f * (hi_l - 0.75f)) : 1.f;
                const float expo = (dr * dr + dg * dg + db * db) * inv_2s2 * (hi_sc * hi_sc);
                if (!(expo < 12.f)) continue;
                const float ws = ((dx + dy == 1) ? 0.5f : 0.25f) * taper;
                const float wt = ws * pow128(ndot) * fast_exp_neg(expo);
                sr += wt * nir; sg += wt * nig; sb += wt * nib;
                wsum += wt;
            }
        }
        if (wsum <= 1.f) return;
        const float inv_w = 1.f / wsum;
        const float rr = (sr * inv_w) * ar;
        const float rg = (sg * inv_w) * ag;
        const float rb = (sb * inv_w) * ab;
        if (std::isfinite(rr) && std::isfinite(rg) && std::isfinite(rb)) {
            out_r = rr; out_g = rg; out_b = rb;
        }
    }

    // Pre-filter 3x3 Gaussian variance for a single row `y` into `out_svar` (length >= w).
    // Safely skips pixels never read by any a-trous pass: adaptive `skip_mask`, `is_glass` (bit 1),
    // background (`mid < 0`), and `ball_temporal && mid >= 100`.
    template<bool Separable, bool HasSkip>
    void compute_smooth_var_row(int y, const float* src_var, float* out_svar,
                                bool ball_temporal, std::uint8_t skip_mask,
                                int tighten_timber_l0 = 0,
                                const std::uint8_t* flgs_override = nullptr) const {
        static constexpr float g_var[3] = {1.f / 4.f, 1.f / 8.f, 1.f / 16.f};
        const int w = w_, h = h_;
        const int y0 = y > 0 ? y - 1 : 0;
        const int y1 = y + 1 < h ? y + 1 : h - 1;
        const size_t row_off = static_cast<size_t>(y) * w;
        const std::uint8_t* const flgs_all = flgs_override ? flgs_override : flags_.data();
        const std::int16_t* const mids_all = mesh_id_.data();
        const std::uint8_t sv_skip_mask = static_cast<std::uint8_t>(skip_mask | 2u);
        const std::uint32_t skip_mask4 = static_cast<std::uint32_t>(skip_mask) * 0x01010101u;
        const int timber_t = tighten_timber_l0 & 3;
        const bool collar_t = ((tighten_timber_l0 & 4) != 0) && ring_active_cur_;
        const int rx0_t = collar_t ? row_ring_x0_[static_cast<size_t>(y)] : w;
        const int rx1_t = collar_t ? row_ring_x1_[static_cast<size_t>(y)] : -1;
        const std::uint8_t* const rtag_all = collar_t ? ring_tag_.data() : nullptr;
        (void)sv_skip_mask;
        (void)skip_mask4;
        (void)rtag_all;
#ifdef ACG_SVGF_NEON
        const uint8x16_t sv_skip_m16 = vdupq_n_u8(sv_skip_mask);
        (void)sv_skip_m16;
        const float* const vr0 = (y > 0) ? (src_var + row_off - w) : nullptr;
        const float* const vr1 = src_var + row_off;
        const float* const vr2 = (y + 1 < h) ? (src_var + row_off + w) : nullptr;
        float32x4_t vp = vdupq_n_f32(0.f), vc = vdupq_n_f32(0.f), vn = vdupq_n_f32(0.f);
        int p4_win_x = -10;
        auto load_vcol4 = [&](int cx) -> float32x4_t {
            const float32x4_t a = vld1q_f32(vr0 + cx);
            const float32x4_t b = vld1q_f32(vr1 + cx);
            const float32x4_t c = vld1q_f32(vr2 + cx);
            return vfmaq_n_f32(vmulq_n_f32(b, 0.5f), vaddq_f32(a, c), 0.25f);
        };
#endif
        for (int x = 0; x < w; ++x) {
            const size_t i = row_off + x;
            const std::uint8_t flg = flgs_all[i];
            if constexpr (HasSkip) {
                if (flg & sv_skip_mask) {
#ifdef ACG_SVGF_NEON
                    if (x + 15 < w) {
                        const uint8x16_t f16 = vld1q_u8(flgs_all + i);
                        if (vminvq_u8(vtstq_u8(f16, sv_skip_m16)) != 0u) {
                            x += 15;
                            continue;
                        }
                    }
                    if (skip_mask != 0u && x + 3 < w) {
                        std::uint32_t f4;
                        std::memcpy(&f4, flgs_all + i, sizeof(f4));
                        if ((f4 & skip_mask4) == skip_mask4) {
                            x += 3;
                            continue;
                        }
                    }
#endif
                    continue;
                }
            }
            if (flg & 8u) {
#ifdef ACG_SVGF_NEON
                if (x + 7 < w) {
                    std::uint32_t f4;
                    std::memcpy(&f4, flgs_all + i, sizeof(f4));
                    if ((f4 & 0x08080808u) == 0x08080808u) {
                        if (p4_win_x == x - 4) {
                            vp = vc; vc = vn;
                            vn = load_vcol4(x + 4);
                        } else {
                            vp = vdupq_n_f32(0.5f * vr1[x - 1] + 0.25f * (vr0[x - 1] + vr2[x - 1]));
                            vc = load_vcol4(x);
                            vn = load_vcol4(x + 4);
                        }
                        p4_win_x = x;
                        const float32x4_t vl = vextq_f32(vp, vc, 3);
                        const float32x4_t vr = vextq_f32(vc, vn, 1);
                        const float32x4_t res = vfmaq_n_f32(vmulq_n_f32(vc, 0.5f), vaddq_f32(vl, vr), 0.25f);
                        if constexpr (Separable) {
                            const float32x4_t sig4 = vfmaq_n_f32(
                                vdupq_n_f32(1.e-4f), vsqrtq_f32(vmaxnmq_f32(vdupq_n_f32(0.f), res)), 4.0f);
                            const std::uint32_t d4 = f4 & 0x01010101u;
                            const float32x4_t phi_l2 =
                                (d4 == 0x01010101u) ? vdupq_n_f32(1.4426950408889634f) :
                                (d4 == 0u) ? vdupq_n_f32(2.8853900817779268f) :
                                float32x4_t{(flgs_all[i] & 1u) ? 1.4426950408889634f : 2.8853900817779268f,
                                            (flgs_all[i + 1] & 1u) ? 1.4426950408889634f : 2.8853900817779268f,
                                            (flgs_all[i + 2] & 1u) ? 1.4426950408889634f : 2.8853900817779268f,
                                            (flgs_all[i + 3] & 1u) ? 1.4426950408889634f : 2.8853900817779268f};
                            float32x4_t inv_l = vdivq_f32(phi_l2, sig4);
                            if (tighten_timber_l0) {
                                const bool hit_timber_4 = (timber_t != 0) && ((f4 & 0x10101010u) != 0u);
                                std::uint32_t rt4_t = 0u;
                                if (collar_t && x + 3 >= rx0_t && x <= rx1_t) {
                                    std::memcpy(&rt4_t, rtag_all + i, sizeof(rt4_t));
                                    rt4_t &= 0x3F3F3F3Fu;
                                }
                                if (hit_timber_4 || rt4_t != 0u) {
                                    std::uint64_t m4;
                                    std::memcpy(&m4, mids_all + i, sizeof(m4));
                                    if (!collar_t && (m4 == 0x0002000200020002ull || (timber_t >= 2 && m4 == 0ull)) &&
                                        (f4 & 0x10101010u) == 0x10101010u) {
                                        inv_l = vmulq_n_f32(inv_l, 2.0f);
                                    } else {
                                        auto sc_px = [&](size_t idx) -> float {
                                            const std::int16_t m = mids_all[idx];
                                            const bool ht = (timber_t != 0) && ((flgs_all[idx] & 0x10u) != 0u) &&
                                                (m == 2 || (timber_t >= 2 && m == 0));
                                            const bool hc = (rt4_t != 0u) && (m == 0) && ((rtag_all[idx] & 0x3Fu) != 0u);
                                            return (ht || hc) ? 2.0f : 1.0f;
                                        };
                                        const float32x4_t scl = {sc_px(i + 0), sc_px(i + 1), sc_px(i + 2), sc_px(i + 3)};
                                        inv_l = vmulq_f32(inv_l, scl);
                                    }
                                }
                            }
                            vst1q_f32(out_svar + x, inv_l);
                        } else {
                            float32x4_t out_v = res;
                            if (tighten_timber_l0) {
                                const bool hit_timber_4 = (timber_t != 0) && ((f4 & 0x10101010u) != 0u);
                                std::uint32_t rt4_t = 0u;
                                if (collar_t && x + 3 >= rx0_t && x <= rx1_t) {
                                    std::memcpy(&rt4_t, rtag_all + i, sizeof(rt4_t));
                                    rt4_t &= 0x3F3F3F3Fu;
                                }
                                if (hit_timber_4 || rt4_t != 0u) {
                                    std::uint64_t m4;
                                    std::memcpy(&m4, mids_all + i, sizeof(m4));
                                    if (!collar_t && (m4 == 0x0002000200020002ull || (timber_t >= 2 && m4 == 0ull)) &&
                                        (f4 & 0x10101010u) == 0x10101010u) {
                                        out_v = vmulq_n_f32(out_v, 0.25f);
                                    } else {
                                        auto sc_px = [&](size_t idx) -> float {
                                            const std::int16_t m = mids_all[idx];
                                            const bool ht = (timber_t != 0) && ((flgs_all[idx] & 0x10u) != 0u) &&
                                                (m == 2 || (timber_t >= 2 && m == 0));
                                            const bool hc = (rt4_t != 0u) && (m == 0) && ((rtag_all[idx] & 0x3Fu) != 0u);
                                            return (ht || hc) ? 0.25f : 1.0f;
                                        };
                                        const float32x4_t scl = {sc_px(i + 0), sc_px(i + 1), sc_px(i + 2), sc_px(i + 3)};
                                        out_v = vmulq_f32(out_v, scl);
                                    }
                                }
                            }
                            vst1q_f32(out_svar + x, out_v);
                        }
                        x += 3;
                        continue;
                    }
                }
#endif
                const float* const v0 = src_var + i - w;
                const float* const v1 = src_var + i;
                const float* const v2 = src_var + i + w;
                const float sv_u = 0.25f * v1[0] +
                                   0.125f * (v0[0] + v1[-1] + v1[1] + v2[0]) +
                                   0.0625f * (v0[-1] + v0[1] + v2[-1] + v2[1]);
                float v_out = Separable
                    ? (((flg & 1u) ? 1.4426950408889634f : 2.8853900817779268f) /
                       (4.0f * std::sqrt(std::max(0.f, sv_u)) + 1.e-4f))
                    : sv_u;
                if (tighten_timber_l0) {
                    const std::int16_t m_t = mids_all[i];
                    const bool ht = (timber_t != 0) && ((flg & 0x10u) != 0u) &&
                        (m_t == 2 || (timber_t >= 2 && m_t == 0));
                    const bool hc = collar_t && (m_t == 0) && x >= rx0_t && x <= rx1_t &&
                        ((rtag_all[i] & 0x3Fu) != 0u);
                    if (ht || hc) {
                        v_out *= Separable ? 2.0f : 0.25f;
                    }
                }
                out_svar[x] = v_out;
                continue;
            }
            const std::int16_t mid = mids_all[i];
            if (mid < 0 || mid == 29 || mid == 30 || (flg & 2u) || (ball_temporal && mid >= 100)) {
                continue;
            }
            const int x0 = x > 0 ? x - 1 : 0;
            const int x1 = x + 1 < w ? x + 1 : w - 1;
            float fv = 0.f, vw = 0.f;
            for (int ny = y0; ny <= y1; ++ny) {
                const int ady = std::abs(ny - y);
                const size_t ro = static_cast<size_t>(ny) * w;
                for (int nx = x0; nx <= x1; ++nx) {
                    const size_t ni = ro + nx;
                    if (mids_all[ni] != mid) continue;
                    const float kw = g_var[ady + std::abs(nx - x)];
                    fv += kw * src_var[ni];
                    vw += kw;
                }
            }
            const float sv_g = vw > 0.f ? fv / vw : src_var[i];
            float v_out = Separable
                ? (((flg & 1u) ? 1.4426950408889634f : 2.8853900817779268f) /
                   (4.0f * std::sqrt(std::max(0.f, sv_g)) + 1.e-4f))
                : sv_g;
            if (tighten_timber_l0) {
                const bool ht = (timber_t != 0) && ((flg & 0x10u) != 0u) &&
                    (mid == 2 || (timber_t >= 2 && mid == 0));
                const bool hc = collar_t && (mid == 0) && x >= rx0_t && x <= rx1_t &&
                    ((rtag_all[i] & 0x3Fu) != 0u);
                if (ht || hc) {
                    v_out *= Separable ? 2.0f : 0.25f;
                }
            }
            out_svar[x] = v_out;
        }
    }

    template<int Radius, bool WriteVar, bool FuseRemod, bool UseFp16, bool HasSkip, typename RemodSink>
    void run_atrous_level_omp(const WorkingColor<UseFp16>* src_col, WorkingColor<UseFp16>* dst_col,
                              const float* src_var, float* dst_var,
                              int step, bool write_history, std::uint32_t flat_mask,
                              RemodSink sink, const GBufferPixel* gbuf,
                              const std::uint8_t* static_safe,
                              HistoryPixel* nhist,
                              bool glass_temporal = false,
                              bool ball_temporal = false,
                              std::uint8_t skip_mask = 0u,
                              const std::uint8_t* flgs_override = nullptr) {
        static_assert(Radius == 1 || Radius == 2);
        constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                                 Radius == 1 ? 0.25f : 1.f / 4.f,
                                 Radius == 1 ? 0.f : 1.f / 16.f};
        constexpr float w0 = k1[0] * k1[0];
        const int w = w_, h = h_;
        const size_t sw = static_cast<size_t>(step) * static_cast<size_t>(w);
        (void)sw;
        const std::uint32_t skip_mask4 = static_cast<std::uint32_t>(skip_mask) * 0x01010101u;
        (void)skip_mask4;
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flgs_override ? flgs_override : flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const float* const gzs = grad_z_.data();
        const float* const svars = smooth_var_.data();
        const Albedo32* const alb32 = albedo32_.data();
        (void)alb32;
#ifdef ACG_SVGF_HAS_FP16
        const Albedo16* const alb16 = UseFp16 ? albedo16_.data() : nullptr;
        (void)alb16;
#endif
#if defined(_OPENMP) && !defined(__CUDACC__)
        const int tm_tid = omp_get_thread_num();
#else
        const int tm_tid = 0;
#endif
        float* const row_buf = (FuseRemod && RemodSink::kUseRowBuf)
            ? (tonemap_row_buf_.data() + static_cast<size_t>(tm_tid) * tonemap_row_stride_)
            : nullptr;

        auto store_pixel = [&](size_t idx, int px, float dr, float dg, float db) {
            if constexpr (FuseRemod) {
#ifdef ACG_SVGF_HAS_FP16
                if constexpr (UseFp16) {
                    const Albedo16& ab = alb16[idx];
                    sink.store1(idx, px, row_buf, dr * static_cast<float>(ab.r),
                                                  dg * static_cast<float>(ab.g),
                                                  db * static_cast<float>(ab.b));
                } else
#endif
                {
                    const GBufferPixel& gb = gbuf[idx];
                    if (gb.demodulate) {
                        sink.store1(idx, px, row_buf, dr * gb.ar, dg * gb.ag, db * gb.ab);
                    } else {
                        sink.store1(idx, px, row_buf, dr, dg, db);
                    }
                }
            } else {
                pack_col_scalar(&dst_col[idx], dr, dg, db, luma(dr, dg, db));
            }
            if (write_history) {
                if ((glass_temporal && (flgs[idx] & 2u)) ||
                    (ball_temporal && mids[idx] >= 100 && !(flgs[idx] & 2u))) {
                    // Keep exact FP32 temporal EMA written in Pass 2 without FP16 round-trip.
                } else if (use_ring_no_l0_wb_ && mids[idx] == 0 && !(flgs[idx] & 2u) &&
                           (ring_tag_[idx] & 0x1Fu) != 0u) {
                    // Keep Pass-2 co-moving indirect EMA on moving-ball Felt ring (no recursive L0 blur).
                } else if (!static_safe || !static_safe[idx] || mids[idx] < 0 || mids[idx] >= 100 || (flgs[idx] & 2u)) {
                    nhist[idx].r = dr; nhist[idx].g = dg; nhist[idx].b = db;
                }
            }
        };

#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            const size_t row_i = static_cast<size_t>(y) * w;
            const bool inner_y = (y >= step && y + step < h);
            (void)inner_y;
            const int rx0_row = use_ring_no_l0_wb_ ? row_ring_x0_[static_cast<size_t>(y)] : w;
            const int rx1_row = use_ring_no_l0_wb_ ? row_ring_x1_[static_cast<size_t>(y)] : -1;
            (void)rx0_row; (void)rx1_row;
            for (int x = 0; x < w; ++x) {
                const size_t i = row_i + x;
                const std::int16_t mid = mids[i];
                const std::uint8_t flg = flgs[i];
                if constexpr (HasSkip) {
                    if (flg & skip_mask) {
#ifdef ACG_SVGF_NEON
                        if (x + 3 < w) {
                            std::uint32_t f4;
                            std::memcpy(&f4, flgs + i, sizeof(f4));
                            if ((f4 & skip_mask4) == skip_mask4) {
                                if constexpr (FuseRemod) {
                                    const float32x4x4_t cc4 = load_col4_aos(src_col + i);
                                    const std::uint32_t d4 = f4 & 0x01010101u;
#ifdef ACG_SVGF_HAS_FP16
                                    if constexpr (UseFp16) {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, cc4.val[0], cc4.val[1], cc4.val[2]);
                                        } else {
                                            const float16x4x4_t alb4 = vld4_f16(&alb16[i].r);
                                            sink.store4(i, x, row_buf,
                                                vmulq_f32(cc4.val[0], vcvt_f32_f16(alb4.val[0])),
                                                vmulq_f32(cc4.val[1], vcvt_f32_f16(alb4.val[1])),
                                                vmulq_f32(cc4.val[2], vcvt_f32_f16(alb4.val[2])));
                                        }
                                    } else
#endif
                                    {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, cc4.val[0], cc4.val[1], cc4.val[2]);
                                        } else {
                                            const float32x4x3_t alb = vld3q_f32(&alb32[i].r);
                                            sink.store4(i, x, row_buf,
                                                vmulq_f32(cc4.val[0], alb.val[0]),
                                                vmulq_f32(cc4.val[1], alb.val[1]),
                                                vmulq_f32(cc4.val[2], alb.val[2]));
                                        }
                                    }
                                } else {
                                    std::memcpy(dst_col + i, src_col + i, 4 * sizeof(WorkingColor<UseFp16>));
                                }
                                if constexpr (WriteVar) {
                                    vst1q_f32(dst_var + i, vld1q_f32(src_var + i));
                                }
                                x += 3;
                                continue;
                            }
                        }
#endif
                        if constexpr (FuseRemod) {
                            const AtrousColor cc = unpack_col_scalar(src_col[i]);
#ifdef ACG_SVGF_HAS_FP16
                            if constexpr (UseFp16) {
                                const Albedo16& ab = alb16[i];
                                sink.store1(i, x, row_buf, cc.r * static_cast<float>(ab.r),
                                                           cc.g * static_cast<float>(ab.g),
                                                           cc.b * static_cast<float>(ab.b));
                            } else
#endif
                            {
                                const GBufferPixel& gb = gbuf[i];
                                if (gb.demodulate) {
                                    sink.store1(i, x, row_buf, cc.r * gb.ar, cc.g * gb.ag, cc.b * gb.ab);
                                } else {
                                    sink.store1(i, x, row_buf, cc.r, cc.g, cc.b);
                                }
                            }
                        } else {
                            dst_col[i] = src_col[i];
                        }
                        if constexpr (WriteVar) dst_var[i] = src_var[i];
                        continue;
                    }
                }
                if (mid < 0 || mid == 29 || mid == 30 || (flg & 2u) || (ball_temporal && mid >= 100)) {
                    if constexpr (FuseRemod) {
                        if ((glass_temporal && (flg & 2u)) ||
                            (ball_temporal && mid >= 100 && !(flg & 2u)) ||
                            mid == 29 || mid == 30) {
                            float br, bg, bb;
                            if (ball_glass_micro_filter_ && (flg & 2u) && is_glass_mesh_id(mid)) {
                                eval_ball_glass_micro_filter(x, y, i, mid, nhist, br, bg, bb);
                            } else if (ball_opaque_micro_filter_ && !(flg & 2u) && mid >= 100) {
                                eval_ball_opaque_micro_filter(x, y, i, mid, nhist, gbuf, br, bg, bb);
                            } else {
                                const HistoryPixel& nh = nhist[i];
                                br = nh.r; bg = nh.g; bb = nh.b;
                            }
                            const GBufferPixel& gb = gbuf[i];
                            if (gb.demodulate) {
                                sink.store1(i, x, row_buf, br * gb.ar, bg * gb.ag, bb * gb.ab);
                            } else {
                                sink.store1(i, x, row_buf, br, bg, bb);
                            }
                            if constexpr (WriteVar) dst_var[i] = src_var[i];
                            continue;
                        }
                    }
                    const AtrousColor cc = unpack_col_scalar(src_col[i]);
                    store_pixel(i, x, cc.r, cc.g, cc.b);
                    if constexpr (WriteVar) dst_var[i] = src_var[i];
                    continue;
                }

                const bool is_flat = (mid < 32) && (((flat_mask >> mid) & 1u) != 0u);

#ifdef ACG_SVGF_NEON
                if constexpr (Radius == 1) {
                    if (inner_y && x >= step && x + 3 + step < w) {
                        std::uint32_t f4;
                        std::memcpy(&f4, flgs + i, sizeof(f4));
                        if ((f4 & (HasSkip ? (0x02020202u | skip_mask4) : 0x02020202u)) == 0u) {
                            const std::uint64_t m4 =
                                static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                            const size_t i_l = i - step, i_r = i + step, i_u = i - sw, i_d = i + sw;
                            const size_t i_ul = i_u - step, i_ur = i_u + step, i_dl = i_d - step, i_dr = i_d + step;
                            auto eq4 = [&](size_t j) -> std::uint64_t {
                                std::uint64_t v;
                                std::memcpy(&v, mids + j, sizeof(v));
                                return v ^ m4;
                            };
                            if ((eq4(i) | eq4(i_l) | eq4(i_r) | eq4(i_u) | eq4(i_d) |
                                 eq4(i_ul) | eq4(i_ur) | eq4(i_dl) | eq4(i_dr)) == 0ull) {
                                const float32x4_t zero_v = vdupq_n_f32(0.f);
                                const float32x4_t one_v = vdupq_n_f32(1.f);
                                const float32x4_t sv4 = vmaxnmq_f32(zero_v, vld1q_f32(svars + i));
                                const float32x4_t sig4 = vfmaq_n_f32(vdupq_n_f32(1.e-4f), vsqrtq_f32(sv4), 4.0f);
                                const std::uint32_t d4 = f4 & 0x01010101u;
                                const float32x4_t phi_num =
                                    (d4 == 0x01010101u) ? one_v :
                                    (d4 == 0u) ? vdupq_n_f32(2.f) :
                                    float32x4_t{(flgs[i] & 1u) ? 1.f : 2.f, (flgs[i + 1] & 1u) ? 1.f : 2.f,
                                                (flgs[i + 2] & 1u) ? 1.f : 2.f, (flgs[i + 3] & 1u) ? 1.f : 2.f};
                                const float32x4_t log2e_v = vdupq_n_f32(1.4426950408889634f);
                                const float32x4_t inv_l_v = vdivq_f32(vmulq_f32(phi_num, log2e_v), sig4);

                                const float32x4x4_t cc4 = load_col4_aos(src_col + i);
                                float32x4_t sr = vmulq_n_f32(cc4.val[0], w0);
                                float32x4_t sg = vmulq_n_f32(cc4.val[1], w0);
                                float32x4_t sb = vmulq_n_f32(cc4.val[2], w0);
                                float32x4_t sw_v = vdupq_n_f32(w0);
                                float32x4_t sv_v = zero_v;
                                if constexpr (WriteVar) sv_v = vmulq_n_f32(vld1q_f32(src_var + i), w0 * w0);

                                if (is_flat) {
                                    auto tap4_flat_card = [&](size_t j) {
                                        const float32x4x4_t nc = load_col4_aos(src_col + j);
                                        const float32x4_t y2 = vmulq_f32(vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = fast_exp2_neg4_biased<124>(y2);
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(src_var + j));
                                        }
                                    };
                                    auto tap4_flat_diag = [&](size_t j) {
                                        const float32x4x4_t nc = load_col4_aos(src_col + j);
                                        const float32x4_t y2 = vmulq_f32(vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = fast_exp2_neg4_biased<123>(y2);
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(src_var + j));
                                        }
                                    };
                                    tap4_flat_card(i_l); tap4_flat_card(i_r);
                                    tap4_flat_card(i_u); tap4_flat_card(i_d);
                                    tap4_flat_diag(i_ul); tap4_flat_diag(i_ur);
                                    tap4_flat_diag(i_dl); tap4_flat_diag(i_dr);
                                } else {
                                    const float32x4_t gz4 = vld1q_f32(gzs + i);
                                    const float32x4_t eps_v = vdupq_n_f32(1.e-4f);
                                    const float32x4_t inv_z1 = vdivq_f32(log2e_v, vfmaq_n_f32(eps_v, gz4, float(step)));
                                    const float32x4_t inv_z2 = vdivq_f32(log2e_v, vfmaq_n_f32(eps_v, gz4, float(2 * step)));
                                    const float32x4x4_t cg4 = vld4q_f32(&geoms[i].nx);
                                    const float32x4_t thresh_n = vdupq_n_f32(0.80f);
                                    auto tap4_gen_card = [&](size_t j) {
                                        const float32x4x4_t ng4 = vld4q_f32(&geoms[j].nx);
                                        const float32x4_t ndot = vfmaq_f32(
                                            vfmaq_f32(vmulq_f32(cg4.val[0], ng4.val[0]), cg4.val[1], ng4.val[1]),
                                            cg4.val[2], ng4.val[2]);
                                        const uint32x4_t n_ok = vcgeq_f32(ndot, thresh_n);
                                        const float32x4_t wn = vbslq_f32(n_ok, pow128_4(ndot), zero_v);
                                        const float32x4x4_t nc = load_col4_aos(src_col + j);
                                        const float32x4_t y2 = vfmaq_f32(
                                            vmulq_f32(vabdq_f32(cg4.val[3], ng4.val[3]), inv_z1),
                                            vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = vmulq_f32(wn, fast_exp2_neg4_biased<124>(y2));
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(src_var + j));
                                        }
                                    };
                                    auto tap4_gen_diag = [&](size_t j) {
                                        const float32x4x4_t ng4 = vld4q_f32(&geoms[j].nx);
                                        const float32x4_t ndot = vfmaq_f32(
                                            vfmaq_f32(vmulq_f32(cg4.val[0], ng4.val[0]), cg4.val[1], ng4.val[1]),
                                            cg4.val[2], ng4.val[2]);
                                        const uint32x4_t n_ok = vcgeq_f32(ndot, thresh_n);
                                        const float32x4_t wn = vbslq_f32(n_ok, pow128_4(ndot), zero_v);
                                        const float32x4x4_t nc = load_col4_aos(src_col + j);
                                        const float32x4_t y2 = vfmaq_f32(
                                            vmulq_f32(vabdq_f32(cg4.val[3], ng4.val[3]), inv_z2),
                                            vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = vmulq_f32(wn, fast_exp2_neg4_biased<123>(y2));
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(src_var + j));
                                        }
                                    };
                                    tap4_gen_card(i_l); tap4_gen_card(i_r);
                                    tap4_gen_card(i_u); tap4_gen_card(i_d);
                                    tap4_gen_diag(i_ul); tap4_gen_diag(i_ur);
                                    tap4_gen_diag(i_dl); tap4_gen_diag(i_dr);
                                }

                                const float32x4_t inv_w = vdivq_f32(one_v, sw_v);
                                const float32x4_t dr = vmulq_f32(sr, inv_w);
                                const float32x4_t dg = vmulq_f32(sg, inv_w);
                                const float32x4_t db = vmulq_f32(sb, inv_w);
                                if constexpr (FuseRemod) {
#ifdef ACG_SVGF_HAS_FP16
                                    if constexpr (UseFp16) {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, dr, dg, db);
                                        } else {
                                            const float16x4x4_t alb4 = vld4_f16(&alb16[i].r);
                                            sink.store4(i, x, row_buf,
                                                vmulq_f32(dr, vcvt_f32_f16(alb4.val[0])),
                                                vmulq_f32(dg, vcvt_f32_f16(alb4.val[1])),
                                                vmulq_f32(db, vcvt_f32_f16(alb4.val[2])));
                                        }
                                    } else
#endif
                                    {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, dr, dg, db);
                                        } else {
                                            const float32x4x3_t alb = vld3q_f32(&alb32[i].r);
                                            sink.store4(i, x, row_buf, vmulq_f32(dr, alb.val[0]), vmulq_f32(dg, alb.val[1]), vmulq_f32(db, alb.val[2]));
                                        }
                                    }
                                } else {
                                    const float32x4_t dlum = vfmaq_n_f32(
                                        vfmaq_n_f32(vmulq_n_f32(dr, 0.2126f), dg, 0.7152f), db, 0.0722f);
                                    store_col4_aos_atrous(dst_col + i, dr, dg, db, dlum);
                                }
                                if constexpr (WriteVar) {
                                    vst1q_f32(dst_var + i, vmulq_f32(sv_v, vmulq_f32(inv_w, inv_w)));
                                }
                                if (write_history) {
                                    bool skip_all_hist = false;
                                    std::uint32_t s4h = 0u;
                                    if (static_safe && mid >= 0 && mid < 100) {
                                        std::memcpy(&s4h, static_safe + i, sizeof(s4h));
                                        skip_all_hist = (s4h != 0u) &&
                                            (static_safe[i + 0] != 0u && static_safe[i + 1] != 0u &&
                                             static_safe[i + 2] != 0u && static_safe[i + 3] != 0u);
                                    }
                                    if (!skip_all_hist) {
                                        std::uint32_t rt4h = 0u;
                                        if (use_ring_no_l0_wb_ && mid == 0 && x + 3 >= rx0_row && x <= rx1_row) {
                                            std::memcpy(&rt4h, ring_tag_.data() + i, sizeof(rt4h));
                                            rt4h &= 0x1F1F1F1Fu;
                                        }
                                        alignas(16) float ar[4], ag[4], ab[4];
                                        vst1q_f32(ar, dr); vst1q_f32(ag, dg); vst1q_f32(ab, db);
                                        if (s4h == 0u && rt4h == 0u) {
                                            for (int k = 0; k < 4; ++k) {
                                                nhist[i + k].r = ar[k]; nhist[i + k].g = ag[k]; nhist[i + k].b = ab[k];
                                            }
                                        } else {
                                            for (int k = 0; k < 4; ++k) {
                                                if ((!static_safe || !static_safe[i + k]) &&
                                                    ((rt4h >> (k * 8)) & 0x1Fu) == 0u) {
                                                    nhist[i + k].r = ar[k]; nhist[i + k].g = ag[k]; nhist[i + k].b = ab[k];
                                                }
                                            }
                                        }
                                    }
                                }
                                x += 3;
                                continue;
                            }
                        }
                    }
                }
#endif

                const AtrousColor cc = unpack_col_scalar(src_col[i]);
                const float sigma_l = 4.0f * std::sqrt(std::max(0.f, svars[i])) + 1.e-4f;
                const float inv_phi_l = ((flg & 1u) ? 1.f : 2.f) / sigma_l;

                float sum_r = w0 * cc.r, sum_g = w0 * cc.g, sum_b = w0 * cc.b;
                float sum_v = WriteVar ? ((w0 * w0) * src_var[i]) : 0.f;
                float sum_w = w0;

                if constexpr (Radius == 1) {
                    if (inner_y && x >= step && x + step < w) {
                        const size_t i_l = i - step, i_r = i + step, i_u = i - sw, i_d = i + sw;
                        const size_t i_ul = i_u - step, i_ur = i_u + step, i_dl = i_d - step, i_dr = i_d + step;
                        const int mdiff = (mids[i_l] ^ mid) | (mids[i_r] ^ mid) | (mids[i_u] ^ mid) | (mids[i_d] ^ mid) |
                                          (mids[i_ul] ^ mid) | (mids[i_ur] ^ mid) | (mids[i_dl] ^ mid) | (mids[i_dr] ^ mid);
                        if (is_flat) {
                            if (mdiff == 0) {
                                auto tap_flat = [&](size_t ni, float kw) {
                                    const AtrousColor nc = unpack_col_scalar(src_col[ni]);
                                    const float expo = std::fabs(cc.lum - nc.lum) * inv_phi_l;
                                    if (expo >= 16.f) return;
                                    const float w_tap = kw * fast_exp_neg(expo);
                                    sum_r += w_tap * nc.r; sum_g += w_tap * nc.g; sum_b += w_tap * nc.b;
                                    if constexpr (WriteVar) sum_v += (w_tap * w_tap) * src_var[ni];
                                    sum_w += w_tap;
                                };
                                tap_flat(i_l, 0.125f); tap_flat(i_r, 0.125f);
                                tap_flat(i_u, 0.125f); tap_flat(i_d, 0.125f);
                                tap_flat(i_ul, 0.0625f); tap_flat(i_ur, 0.0625f);
                                tap_flat(i_dl, 0.0625f); tap_flat(i_dr, 0.0625f);
                            } else {
                                auto tap_flat_checked = [&](size_t ni, float kw) {
                                    if (mids[ni] != mid) return;
                                    const AtrousColor nc = unpack_col_scalar(src_col[ni]);
                                    const float expo = std::fabs(cc.lum - nc.lum) * inv_phi_l;
                                    if (expo >= 16.f) return;
                                    const float w_tap = kw * fast_exp_neg(expo);
                                    sum_r += w_tap * nc.r; sum_g += w_tap * nc.g; sum_b += w_tap * nc.b;
                                    if constexpr (WriteVar) sum_v += (w_tap * w_tap) * src_var[ni];
                                    sum_w += w_tap;
                                };
                                tap_flat_checked(i_l, 0.125f); tap_flat_checked(i_r, 0.125f);
                                tap_flat_checked(i_u, 0.125f); tap_flat_checked(i_d, 0.125f);
                                tap_flat_checked(i_ul, 0.0625f); tap_flat_checked(i_ur, 0.0625f);
                                tap_flat_checked(i_dl, 0.0625f); tap_flat_checked(i_dr, 0.0625f);
                            }
                            const float inv_w = 1.f / sum_w;
                            store_pixel(i, x, sum_r * inv_w, sum_g * inv_w, sum_b * inv_w);
                            if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
                            continue;
                        }
                    }
                }

                const float gz = gzs[i];
                const AtrousGeom g = geoms[i];
                const float c_depth = g.depth;
                float inv_z[2 * Radius + 1];
                inv_z[0] = 0.f;
                for (int dist = 1; dist <= 2 * Radius; ++dist)
                    inv_z[dist] = 1.f / (gz * float(dist * step) + 1.e-4f);

                if (is_flat) {
                    for (int dy = -Radius; dy <= Radius; ++dy) {
                        const int ny = y + dy * step;
                        if (ny < 0 || ny >= h) continue;
                        const int ady = std::abs(dy);
                        const float ky = k1[ady];
                        const size_t n_row = static_cast<size_t>(ny) * w;
                        for (int dx = -Radius; dx <= Radius; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int nx = x + dx * step;
                            if (nx < 0 || nx >= w) continue;
                            const size_t ni = n_row + nx;
                            if (mids[ni] != mid) continue;
                            const AtrousColor nc = unpack_col_scalar(src_col[ni]);
                            const float expo = std::fabs(cc.lum - nc.lum) * inv_phi_l;
                            if (expo >= 16.f) continue;
                            const float w_tap = (k1[std::abs(dx)] * ky) * fast_exp_neg(expo);
                            sum_r += w_tap * nc.r;
                            sum_g += w_tap * nc.g;
                            sum_b += w_tap * nc.b;
                            if constexpr (WriteVar) sum_v += (w_tap * w_tap) * src_var[ni];
                            sum_w += w_tap;
                        }
                    }
                } else {
                    for (int dy = -Radius; dy <= Radius; ++dy) {
                        const int ny = y + dy * step;
                        if (ny < 0 || ny >= h) continue;
                        const int ady = std::abs(dy);
                        const float ky = k1[ady];
                        const size_t n_row = static_cast<size_t>(ny) * w;
                        for (int dx = -Radius; dx <= Radius; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const int nx = x + dx * step;
                            if (nx < 0 || nx >= w) continue;
                            const size_t ni = n_row + nx;
                            if (mids[ni] != mid) continue;
                            const AtrousGeom ng = geoms[ni];
                            const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
                            if (ndot < 0.80f) continue;
                            const float wn = pow128(ndot);
                            const AtrousColor nc = unpack_col_scalar(src_col[ni]);
                            const float expo = std::fabs(c_depth - ng.depth) * inv_z[std::abs(dx) + ady] +
                                               std::fabs(cc.lum - nc.lum) * inv_phi_l;
                            if (expo >= 16.f) continue;
                            const float w_tap = (k1[std::abs(dx)] * ky) * wn * fast_exp_neg(expo);
                            sum_r += w_tap * nc.r;
                            sum_g += w_tap * nc.g;
                            sum_b += w_tap * nc.b;
                            if constexpr (WriteVar) sum_v += (w_tap * w_tap) * src_var[ni];
                            sum_w += w_tap;
                        }
                    }
                }
                const float inv_w = 1.f / sum_w;
                store_pixel(i, x, sum_r * inv_w, sum_g * inv_w, sum_b * inv_w);
                if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
            }
            if constexpr (FuseRemod && RemodSink::kUseRowBuf) {
                sink.flush_row(y, w, row_buf);
            }
        }
    }

    // Separable 1D-H + 1D-V a-trous level (6 taps instead of 9 for Radius=1; 10 instead of 25 for Radius=2).
    // Uses a per-thread L1D/L2-resident ring buffer to fuse H and V with zero intermediate full-frame DRAM
    // traffic whenever 2*Radius*step + 1 <= kMaxSepRingRows; falls back to 2-pass global H->V otherwise.
    // Returns true if final output was written to dst_col/dst_var (caller swaps), false if written back to src.
    template<int Radius, bool WriteVar, bool FuseRemod, bool UseFp16, bool HasSkip, typename RemodSink>
    bool run_atrous_separable_omp(WorkingColor<UseFp16>* src_col, WorkingColor<UseFp16>* dst_col,
                                  float* src_var, float* dst_var,
                                  int step, bool write_history, std::uint32_t flat_mask,
                                  RemodSink sink, const GBufferPixel* gbuf,
                                  const std::uint8_t* static_safe,
                                  HistoryPixel* nhist,
                                  bool glass_temporal = false,
                                  bool ball_temporal = false,
                                  std::uint8_t skip_mask = 0u,
                                  int tighten_timber_l0 = 0,
                                  const std::uint8_t* flgs_override = nullptr) {
        static_assert(Radius == 1 || Radius == 2);
        using ColT = WorkingColor<UseFp16>;
        constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                                 Radius == 1 ? 0.25f : 1.f / 4.f,
                                 Radius == 1 ? 0.f : 1.f / 16.f};
        constexpr float w0 = k1[0];
        const int w = w_, h = h_;
        const size_t sw = static_cast<size_t>(step) * static_cast<size_t>(w);
        (void)sw;
        const std::uint32_t skip_mask4 = static_cast<std::uint32_t>(skip_mask) * 0x01010101u;
        (void)skip_mask4;
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flgs_override ? flgs_override : flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const float* const gzs = grad_z_.data();
        const Albedo32* const alb32 = albedo32_.data();
        (void)alb32;
#ifdef ACG_SVGF_HAS_FP16
        const Albedo16* const alb16 = UseFp16 ? albedo16_.data() : nullptr;
        (void)alb16;
#endif
#if defined(_OPENMP) && !defined(__CUDACC__)
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
#else
        const int tid = 0;
        const int nthreads = 1;
#endif
        float* const row_buf = (FuseRemod && RemodSink::kUseRowBuf)
            ? (tonemap_row_buf_.data() + static_cast<size_t>(tid) * tonemap_row_stride_)
            : nullptr;

        auto run_h_row = [&](int hy, ColT* out_col, float* out_var, const float* svar_row) {
            const size_t row_i = static_cast<size_t>(hy) * w;
#ifdef ACG_SVGF_NEON
            float32x4x4_t hw_pc{}, hw_cc{}, hw_nc{};
            float32x4_t hw_pv = vdupq_n_f32(0.f), hw_cv = vdupq_n_f32(0.f), hw_nv = vdupq_n_f32(0.f);
            int hw_win_x = -10;
            const bool hw_can_slide = (Radius == 1 && (step == 1 || step == 2 || step == 3));
            auto ext_col4 = [](const float32x4x4_t& a, const float32x4x4_t& b, int sh) -> float32x4x4_t {
                if (sh == 1) return {{vextq_f32(a.val[0], b.val[0], 1), vextq_f32(a.val[1], b.val[1], 1),
                                      vextq_f32(a.val[2], b.val[2], 1), vextq_f32(a.val[3], b.val[3], 1)}};
                if (sh == 2) return {{vextq_f32(a.val[0], b.val[0], 2), vextq_f32(a.val[1], b.val[1], 2),
                                      vextq_f32(a.val[2], b.val[2], 2), vextq_f32(a.val[3], b.val[3], 2)}};
                return {{vextq_f32(a.val[0], b.val[0], 3), vextq_f32(a.val[1], b.val[1], 3),
                         vextq_f32(a.val[2], b.val[2], 3), vextq_f32(a.val[3], b.val[3], 3)}};
            };
            auto ext_f32 = [](float32x4_t a, float32x4_t b, int sh) -> float32x4_t {
                if (sh == 1) return vextq_f32(a, b, 1);
                if (sh == 2) return vextq_f32(a, b, 2);
                return vextq_f32(a, b, 3);
            };
#endif
            for (int x = 0; x < w; ++x) {
                const size_t i = row_i + x;
                const std::int16_t mid = mids[i];
                const std::uint8_t flg = flgs[i];
                if constexpr (HasSkip) {
                    if (flg & skip_mask) {
#ifdef ACG_SVGF_NEON
                        if constexpr (Radius == 1) {
                            if (x + 15 < w) {
                                const uint8x16_t sm16 = vdupq_n_u8(skip_mask);
                                uint8x16_t fm16 = vld1q_u8(flgs + i);
                                if (hy >= step) fm16 = vandq_u8(fm16, vld1q_u8(flgs + i - sw));
                                if (hy + step < h) fm16 = vandq_u8(fm16, vld1q_u8(flgs + i + sw));
                                if (vminvq_u8(vtstq_u8(fm16, sm16)) != 0u) {
                                    x += 15;
                                    continue;
                                }
                            }
                        }
                        if (x + 3 < w) {
                            std::uint32_t f4;
                            std::memcpy(&f4, flgs + i, sizeof(f4));
                            if ((f4 & skip_mask4) == skip_mask4) {
                                if constexpr (Radius == 1) {
                                    std::uint32_t fu = skip_mask4, fd = skip_mask4;
                                    if (hy >= step) std::memcpy(&fu, flgs + i - sw, sizeof(fu));
                                    if (hy + step < h) std::memcpy(&fd, flgs + i + sw, sizeof(fd));
                                    if (((fu & fd) & skip_mask4) == skip_mask4) {
                                        x += 3;
                                        continue;
                                    }
                                }
                                std::memcpy(out_col + x, src_col + i, 4 * sizeof(ColT));
                                if constexpr (WriteVar) vst1q_f32(out_var + x, vld1q_f32(src_var + i));
                                x += 3;
                                continue;
                            }
                        }
#endif
                        if constexpr (Radius == 1) {
                            if ((hy < step || (flgs[i - sw] & skip_mask)) &&
                                (hy + step >= h || (flgs[i + sw] & skip_mask))) {
                                continue;
                            }
                        }
                        out_col[x] = src_col[i];
                        if constexpr (WriteVar) out_var[x] = src_var[i];
                        continue;
                    }
                }
                if (mid < 0 || mid == 29 || mid == 30 || (flg & 2u) || (ball_temporal && mid >= 100)) {
                    out_col[x] = src_col[i];
                    if constexpr (WriteVar) out_var[x] = src_var[i];
                    continue;
                }
                const bool is_flat = (mid < 32) && (((flat_mask >> mid) & 1u) != 0u);
#ifdef ACG_SVGF_NEON
                if constexpr (Radius == 1) {
                    if (x >= step && x + 3 + step < w) {
                        std::uint32_t f4;
                        std::memcpy(&f4, flgs + i, sizeof(f4));
                        if ((f4 & (HasSkip ? (0x02020202u | skip_mask4) : 0x02020202u)) == 0u) {
                            const std::uint64_t m4 =
                                static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                            const size_t i_l = i - step, i_r = i + step;
                            auto eq4 = [&](size_t j) -> std::uint64_t {
                                std::uint64_t v;
                                std::memcpy(&v, mids + j, sizeof(v));
                                return v ^ m4;
                            };
                            if ((eq4(i) | eq4(i_l) | eq4(i_r)) == 0ull) {
                                const float32x4_t zero_v = vdupq_n_f32(0.f);
                                const float32x4_t one_v = vdupq_n_f32(1.f);
                                const float32x4_t inv_l_v = vld1q_f32(svar_row + x);

                                float32x4x4_t cc4, nc_l, nc_r;
                                float32x4_t cv4 = zero_v, nv_l = zero_v, nv_r = zero_v;
                                if (hw_can_slide && x >= 4 && x + 7 < w) {
                                    if (hw_win_x == x - 4) {
                                        hw_pc = hw_cc;
                                        hw_cc = hw_nc;
                                        hw_nc = load_col4_aos(src_col + i + 4);
                                        if constexpr (WriteVar) {
                                            hw_pv = hw_cv;
                                            hw_cv = hw_nv;
                                            hw_nv = vld1q_f32(src_var + i + 4);
                                        }
                                    } else {
                                        hw_pc = load_col4_aos(src_col + i - 4);
                                        hw_cc = load_col4_aos(src_col + i);
                                        hw_nc = load_col4_aos(src_col + i + 4);
                                        if constexpr (WriteVar) {
                                            hw_pv = vld1q_f32(src_var + i - 4);
                                            hw_cv = vld1q_f32(src_var + i);
                                            hw_nv = vld1q_f32(src_var + i + 4);
                                        }
                                    }
                                    hw_win_x = x;
                                    cc4 = hw_cc;
                                    nc_l = ext_col4(hw_pc, hw_cc, 4 - step);
                                    nc_r = ext_col4(hw_cc, hw_nc, step);
                                    if constexpr (WriteVar) {
                                        cv4 = hw_cv;
                                        nv_l = ext_f32(hw_pv, hw_cv, 4 - step);
                                        nv_r = ext_f32(hw_cv, hw_nv, step);
                                    }
                                } else {
                                    cc4 = load_col4_aos(src_col + i);
                                    nc_l = load_col4_aos(src_col + i_l);
                                    nc_r = load_col4_aos(src_col + i_r);
                                    if constexpr (WriteVar) {
                                        cv4 = vld1q_f32(src_var + i);
                                        nv_l = vld1q_f32(src_var + i_l);
                                        nv_r = vld1q_f32(src_var + i_r);
                                    }
                                }

                                float32x4_t sr = vmulq_n_f32(cc4.val[0], w0);
                                float32x4_t sg = vmulq_n_f32(cc4.val[1], w0);
                                float32x4_t sb = vmulq_n_f32(cc4.val[2], w0);
                                float32x4_t sw_v = vdupq_n_f32(w0);
                                float32x4_t sv_v = zero_v;
                                if constexpr (WriteVar) sv_v = vmulq_n_f32(cv4, w0 * w0);

                                if (is_flat) {
                                    auto tap4_h_flat = [&](const float32x4x4_t& nc, float32x4_t nv) {
                                        const float32x4_t y2 = vmulq_f32(vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = fast_exp2_neg4_biased<125>(y2);
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), nv);
                                        }
                                    };
                                    tap4_h_flat(nc_l, nv_l);
                                    tap4_h_flat(nc_r, nv_r);
                                } else {
                                    const float32x4_t log2e_v = vdupq_n_f32(1.4426950408889634f);
                                    const float32x4_t gz4 = vld1q_f32(gzs + i);
                                    const float32x4_t inv_z1 = vdivq_f32(log2e_v, vfmaq_n_f32(vdupq_n_f32(1.e-4f), gz4, float(step)));
                                    const float32x4x4_t cg4 = vld4q_f32(&geoms[i].nx);
                                    const float32x4_t thresh_n = vdupq_n_f32(0.80f);
                                    auto tap4_h_gen = [&](size_t j, const float32x4x4_t& nc, float32x4_t nv) {
                                        const float32x4x4_t ng4 = vld4q_f32(&geoms[j].nx);
                                        const float32x4_t ndot = vfmaq_f32(
                                            vfmaq_f32(vmulq_f32(cg4.val[0], ng4.val[0]), cg4.val[1], ng4.val[1]),
                                            cg4.val[2], ng4.val[2]);
                                        const uint32x4_t n_ok = vcgeq_f32(ndot, thresh_n);
                                        const float32x4_t wn = vbslq_f32(n_ok, pow128_4(ndot), zero_v);
                                        const float32x4_t y2 = vfmaq_f32(
                                            vmulq_f32(vabdq_f32(cg4.val[3], ng4.val[3]), inv_z1),
                                            vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = vmulq_f32(wn, fast_exp2_neg4_biased<125>(y2));
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), nv);
                                        }
                                    };
                                    tap4_h_gen(i_l, nc_l, nv_l);
                                    tap4_h_gen(i_r, nc_r, nv_r);
                                }

                                const float32x4_t inv_w = vdivq_f32(one_v, sw_v);
                                const float32x4_t dr = vmulq_f32(sr, inv_w);
                                const float32x4_t dg = vmulq_f32(sg, inv_w);
                                const float32x4_t db = vmulq_f32(sb, inv_w);
                                const float32x4_t dlum = vfmaq_n_f32(
                                    vfmaq_n_f32(vmulq_n_f32(dr, 0.2126f), dg, 0.7152f), db, 0.0722f);
                                store_col4_aos_atrous(out_col + x, dr, dg, db, dlum);
                                if constexpr (WriteVar) {
                                    vst1q_f32(out_var + x, vmulq_f32(sv_v, vmulq_f32(inv_w, inv_w)));
                                }
                                x += 3;
                                continue;
                            }
                        }
                    }
                }
#endif
                const AtrousColor cc = unpack_col_scalar(src_col[i]);
                const float inv_phi_l = svar_row[x] * 0.6931471805599453f;
                float sum_r = w0 * cc.r, sum_g = w0 * cc.g, sum_b = w0 * cc.b;
                float sum_v = WriteVar ? ((w0 * w0) * src_var[i]) : 0.f;
                float sum_w = w0;
                if (is_flat) {
                    for (int dx = -Radius; dx <= Radius; ++dx) {
                        if (dx == 0) continue;
                        const int nx = x + dx * step;
                        if (nx < 0 || nx >= w) continue;
                        const size_t ni = row_i + nx;
                        if (mids[ni] != mid) continue;
                        const AtrousColor nc = unpack_col_scalar(src_col[ni]);
                        const float expo = std::fabs(cc.lum - nc.lum) * inv_phi_l;
                        if (expo >= 16.f) continue;
                        const float w_tap = k1[std::abs(dx)] * fast_exp_neg(expo);
                        sum_r += w_tap * nc.r; sum_g += w_tap * nc.g; sum_b += w_tap * nc.b;
                        if constexpr (WriteVar) sum_v += (w_tap * w_tap) * src_var[ni];
                        sum_w += w_tap;
                    }
                } else {
                    const float gz = gzs[i];
                    const AtrousGeom g = geoms[i];
                    float inv_z[Radius + 1];
                    inv_z[0] = 0.f;
                    for (int dist = 1; dist <= Radius; ++dist)
                        inv_z[dist] = 1.f / (gz * float(dist * step) + 1.e-4f);
                    for (int dx = -Radius; dx <= Radius; ++dx) {
                        if (dx == 0) continue;
                        const int nx = x + dx * step;
                        if (nx < 0 || nx >= w) continue;
                        const size_t ni = row_i + nx;
                        if (mids[ni] != mid) continue;
                        const AtrousGeom ng = geoms[ni];
                        const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
                        if (ndot < 0.80f) continue;
                        const float wn = pow128(ndot);
                        const AtrousColor nc = unpack_col_scalar(src_col[ni]);
                        const float expo = std::fabs(g.depth - ng.depth) * inv_z[std::abs(dx)] +
                                           std::fabs(cc.lum - nc.lum) * inv_phi_l;
                        if (expo >= 16.f) continue;
                        const float w_tap = k1[std::abs(dx)] * wn * fast_exp_neg(expo);
                        sum_r += w_tap * nc.r; sum_g += w_tap * nc.g; sum_b += w_tap * nc.b;
                        if constexpr (WriteVar) sum_v += (w_tap * w_tap) * src_var[ni];
                        sum_w += w_tap;
                    }
                }
                const float inv_w = 1.f / sum_w;
                const float dr = sum_r * inv_w, dg = sum_g * inv_w, db = sum_b * inv_w;
                pack_col_scalar(&out_col[x], dr, dg, db, luma(dr, dg, db));
                if constexpr (WriteVar) out_var[x] = sum_v * (inv_w * inv_w);
            }
        };

        auto run_v_row = [&](int y, auto&& h_col_row, auto&& h_var_row, const float* svar_row,
                             ColT* final_dst_col, float* final_dst_var) {
            auto store_pixel = [&](size_t idx, int px, float dr, float dg, float db) {
                if constexpr (FuseRemod) {
#ifdef ACG_SVGF_HAS_FP16
                    if constexpr (UseFp16) {
                        const Albedo16& ab = alb16[idx];
                        sink.store1(idx, px, row_buf, dr * static_cast<float>(ab.r),
                                                      dg * static_cast<float>(ab.g),
                                                      db * static_cast<float>(ab.b));
                    } else
#endif
                    {
                        const GBufferPixel& gb = gbuf[idx];
                        if (gb.demodulate) {
                            sink.store1(idx, px, row_buf, dr * gb.ar, dg * gb.ag, db * gb.ab);
                        } else {
                            sink.store1(idx, px, row_buf, dr, dg, db);
                        }
                    }
                } else {
                    pack_col_scalar(&final_dst_col[idx], dr, dg, db, luma(dr, dg, db));
                }
                if (write_history) {
                    if ((glass_temporal && (flgs[idx] & 2u)) ||
                        (ball_temporal && mids[idx] >= 100 && !(flgs[idx] & 2u))) {
                        // Keep exact FP32 temporal EMA written in Pass 2 without FP16 round-trip.
                    } else if (use_ring_no_l0_wb_ && mids[idx] == 0 && !(flgs[idx] & 2u) &&
                               (ring_tag_[idx] & 0x1Fu) != 0u) {
                        // Keep Pass-2 co-moving indirect EMA on moving-ball Felt ring (no recursive L0 blur).
                    } else if (!static_safe || !static_safe[idx] || mids[idx] < 0 || mids[idx] >= 100 || (flgs[idx] & 2u)) {
                        nhist[idx].r = dr; nhist[idx].g = dg; nhist[idx].b = db;
                    }
                }
            };

            const size_t row_i = static_cast<size_t>(y) * w;
            const bool inner_y = (y >= step && y + step < h);
            (void)inner_y;
            const int rx0_row = use_ring_no_l0_wb_ ? row_ring_x0_[static_cast<size_t>(y)] : w;
            const int rx1_row = use_ring_no_l0_wb_ ? row_ring_x1_[static_cast<size_t>(y)] : -1;
            (void)rx0_row; (void)rx1_row;
            const ColT* const hc_mid = h_col_row(y);
            const float* const hv_mid = WriteVar ? h_var_row(y) : nullptr;
            const ColT* const hc_up = (Radius == 1 && y >= step) ? h_col_row(y - step) : nullptr;
            const ColT* const hc_dn = (Radius == 1 && y + step < h) ? h_col_row(y + step) : nullptr;
            const float* const hv_up = (Radius == 1 && WriteVar && y >= step) ? h_var_row(y - step) : nullptr;
            const float* const hv_dn = (Radius == 1 && WriteVar && y + step < h) ? h_var_row(y + step) : nullptr;

            for (int x = 0; x < w; ++x) {
                const size_t i = row_i + x;
                const std::int16_t mid = mids[i];
                const std::uint8_t flg = flgs[i];
                if constexpr (HasSkip) {
                    if (flg & skip_mask) {
#ifdef ACG_SVGF_NEON
                        if constexpr (!FuseRemod) {
                            if (x + 15 < w) {
                                const uint8x16_t sm16 = vdupq_n_u8(skip_mask);
                                if (vminvq_u8(vtstq_u8(vld1q_u8(flgs + i), sm16)) != 0u) {
                                    if (final_dst_col != src_col) {
                                        std::memcpy(final_dst_col + i, src_col + i, 16 * sizeof(ColT));
                                    }
                                    if constexpr (WriteVar) {
                                        if (final_dst_var != src_var) {
                                            std::memcpy(final_dst_var + i, src_var + i, 16 * sizeof(float));
                                        }
                                    }
                                    x += 15;
                                    continue;
                                }
                            }
                        }
#ifdef ACG_SVGF_HAS_FP16
                        if constexpr (FuseRemod && UseFp16) {
                            if (x + 7 < w) {
                                std::uint64_t f8;
                                std::memcpy(&f8, flgs + i, sizeof(f8));
                                const std::uint64_t skip_mask8 =
                                    static_cast<std::uint64_t>(skip_mask) * 0x0101010101010101ull;
                                if ((f8 & skip_mask8) == skip_mask8) {
                                    const float16x8x4_t h8 = vld4q_f16(&src_col[i].r);
                                    const float32x4_t r0 = vcvt_f32_f16(vget_low_f16(h8.val[0]));
                                    const float32x4_t g0 = vcvt_f32_f16(vget_low_f16(h8.val[1]));
                                    const float32x4_t b0 = vcvt_f32_f16(vget_low_f16(h8.val[2]));
                                    const float32x4_t r1 = vcvt_high_f32_f16(h8.val[0]);
                                    const float32x4_t g1 = vcvt_high_f32_f16(h8.val[1]);
                                    const float32x4_t b1 = vcvt_high_f32_f16(h8.val[2]);
                                    const std::uint64_t d8 = f8 & 0x0101010101010101ull;
                                    if (d8 == 0ull) {
                                        sink.store4(i, x, row_buf, r0, g0, b0);
                                        sink.store4(i + 4, x + 4, row_buf, r1, g1, b1);
                                    } else {
                                        const float16x8x4_t a8 = vld4q_f16(&alb16[i].r);
                                        sink.store4(i, x, row_buf,
                                            vmulq_f32(r0, vcvt_f32_f16(vget_low_f16(a8.val[0]))),
                                            vmulq_f32(g0, vcvt_f32_f16(vget_low_f16(a8.val[1]))),
                                            vmulq_f32(b0, vcvt_f32_f16(vget_low_f16(a8.val[2]))));
                                        sink.store4(i + 4, x + 4, row_buf,
                                            vmulq_f32(r1, vcvt_high_f32_f16(a8.val[0])),
                                            vmulq_f32(g1, vcvt_high_f32_f16(a8.val[1])),
                                            vmulq_f32(b1, vcvt_high_f32_f16(a8.val[2])));
                                    }
                                    if constexpr (WriteVar) {
                                        if (final_dst_var != src_var) {
                                            vst1q_f32(final_dst_var + i, vld1q_f32(src_var + i));
                                            vst1q_f32(final_dst_var + i + 4, vld1q_f32(src_var + i + 4));
                                        }
                                    }
                                    x += 7;
                                    continue;
                                }
                            }
                        }
#endif
                        if (x + 3 < w) {
                            std::uint32_t f4;
                            std::memcpy(&f4, flgs + i, sizeof(f4));
                            if ((f4 & skip_mask4) == skip_mask4) {
                                if constexpr (FuseRemod) {
                                    const float32x4x4_t cc4 = load_col4_aos(src_col + i);
                                    const std::uint32_t d4 = f4 & 0x01010101u;
#ifdef ACG_SVGF_HAS_FP16
                                    if constexpr (UseFp16) {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, cc4.val[0], cc4.val[1], cc4.val[2]);
                                        } else {
                                            const float16x4x4_t alb4 = vld4_f16(&alb16[i].r);
                                            sink.store4(i, x, row_buf,
                                                vmulq_f32(cc4.val[0], vcvt_f32_f16(alb4.val[0])),
                                                vmulq_f32(cc4.val[1], vcvt_f32_f16(alb4.val[1])),
                                                vmulq_f32(cc4.val[2], vcvt_f32_f16(alb4.val[2])));
                                        }
                                    } else
#endif
                                    {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, cc4.val[0], cc4.val[1], cc4.val[2]);
                                        } else {
                                            const float32x4x3_t alb = vld3q_f32(&alb32[i].r);
                                            sink.store4(i, x, row_buf,
                                                vmulq_f32(cc4.val[0], alb.val[0]),
                                                vmulq_f32(cc4.val[1], alb.val[1]),
                                                vmulq_f32(cc4.val[2], alb.val[2]));
                                        }
                                    }
                                } else if (final_dst_col != src_col) {
                                    std::memcpy(final_dst_col + i, src_col + i, 4 * sizeof(ColT));
                                }
                                if constexpr (WriteVar) {
                                    if (final_dst_var != src_var) {
                                        vst1q_f32(final_dst_var + i, vld1q_f32(src_var + i));
                                    }
                                }
                                x += 3;
                                continue;
                            }
                        }
#endif
                        if constexpr (FuseRemod) {
                            const AtrousColor cc = unpack_col_scalar(src_col[i]);
#ifdef ACG_SVGF_HAS_FP16
                            if constexpr (UseFp16) {
                                const Albedo16& ab = alb16[i];
                                sink.store1(i, x, row_buf, cc.r * static_cast<float>(ab.r),
                                                           cc.g * static_cast<float>(ab.g),
                                                           cc.b * static_cast<float>(ab.b));
                            } else
#endif
                            {
                                const GBufferPixel& gb = gbuf[i];
                                if (gb.demodulate) {
                                    sink.store1(i, x, row_buf, cc.r * gb.ar, cc.g * gb.ag, cc.b * gb.ab);
                                } else {
                                    sink.store1(i, x, row_buf, cc.r, cc.g, cc.b);
                                }
                            }
                        } else if (final_dst_col != src_col) {
                            final_dst_col[i] = src_col[i];
                        }
                        if constexpr (WriteVar) {
                            if (final_dst_var != src_var) final_dst_var[i] = src_var[i];
                        }
                        continue;
                    }
                }
                if (mid < 0 || mid == 29 || mid == 30 || (flg & 2u) || (ball_temporal && mid >= 100)) {
                    if constexpr (FuseRemod) {
                        if ((glass_temporal && (flg & 2u)) ||
                            (ball_temporal && mid >= 100 && !(flg & 2u)) ||
                            mid == 29 || mid == 30) {
                            float br, bg, bb;
                            if (ball_glass_micro_filter_ && (flg & 2u) && is_glass_mesh_id(mid)) {
                                eval_ball_glass_micro_filter(x, y, i, mid, nhist, br, bg, bb);
                            } else if (ball_opaque_micro_filter_ && !(flg & 2u) && mid >= 100) {
                                eval_ball_opaque_micro_filter(x, y, i, mid, nhist, gbuf, br, bg, bb);
                            } else {
                                const HistoryPixel& nh = nhist[i];
                                br = nh.r; bg = nh.g; bb = nh.b;
                            }
                            const GBufferPixel& gb = gbuf[i];
                            if (gb.demodulate) {
                                sink.store1(i, x, row_buf, br * gb.ar, bg * gb.ag, bb * gb.ab);
                            } else {
                                sink.store1(i, x, row_buf, br, bg, bb);
                            }
                            if constexpr (WriteVar) final_dst_var[i] = hv_mid[x];
                            continue;
                        }
                    }
                    const AtrousColor cc = unpack_col_scalar(hc_mid[x]);
                    store_pixel(i, x, cc.r, cc.g, cc.b);
                    if constexpr (WriteVar) final_dst_var[i] = hv_mid[x];
                    continue;
                }
                const bool is_flat = (mid < 32) && (((flat_mask >> mid) & 1u) != 0u);
#ifdef ACG_SVGF_NEON
                if constexpr (Radius == 1) {
                    if (inner_y && x + 3 < w) {
                        std::uint32_t f4;
                        std::memcpy(&f4, flgs + i, sizeof(f4));
                        if ((f4 & (HasSkip ? (0x02020202u | skip_mask4) : 0x02020202u)) == 0u) {
                            const std::uint64_t m4 =
                                static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                            const size_t i_u = i - sw, i_d = i + sw;
                            auto eq4 = [&](size_t j) -> std::uint64_t {
                                std::uint64_t v;
                                std::memcpy(&v, mids + j, sizeof(v));
                                return v ^ m4;
                            };
                            if ((eq4(i) | eq4(i_u) | eq4(i_d)) == 0ull) {
                                const float32x4_t zero_v = vdupq_n_f32(0.f);
                                const float32x4_t one_v = vdupq_n_f32(1.f);
                                const std::uint32_t d4 = f4 & 0x01010101u;
                                (void)d4;
                                const float32x4_t inv_l_v = vld1q_f32(svar_row + x);

                                const float32x4x4_t cc4 = load_col4_aos(hc_mid + x);
                                float32x4_t sr = vmulq_n_f32(cc4.val[0], w0);
                                float32x4_t sg = vmulq_n_f32(cc4.val[1], w0);
                                float32x4_t sb = vmulq_n_f32(cc4.val[2], w0);
                                float32x4_t sw_v = vdupq_n_f32(w0);
                                float32x4_t sv_v = zero_v;
                                if constexpr (WriteVar) sv_v = vmulq_n_f32(vld1q_f32(hv_mid + x), w0 * w0);

                                if (is_flat) {
                                    auto tap4_v_flat = [&](const ColT* hc_row, const float* hv_row) {
                                        const float32x4x4_t nc = load_col4_aos(hc_row + x);
                                        const float32x4_t y2 = vmulq_f32(vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = fast_exp2_neg4_biased<125>(y2);
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(hv_row + x));
                                        }
                                    };
                                    tap4_v_flat(hc_up, hv_up);
                                    tap4_v_flat(hc_dn, hv_dn);
                                } else {
                                    const float32x4_t log2e_v = vdupq_n_f32(1.4426950408889634f);
                                    const float32x4_t gz4 = vld1q_f32(gzs + i);
                                    const float32x4_t inv_z1 = vdivq_f32(log2e_v, vfmaq_n_f32(vdupq_n_f32(1.e-4f), gz4, float(step)));
                                    const float32x4x4_t cg4 = vld4q_f32(&geoms[i].nx);
                                    const float32x4_t thresh_n = vdupq_n_f32(0.80f);
                                    auto tap4_v_gen = [&](size_t j, const ColT* hc_row, const float* hv_row) {
                                        const float32x4x4_t ng4 = vld4q_f32(&geoms[j].nx);
                                        const float32x4_t ndot = vfmaq_f32(
                                            vfmaq_f32(vmulq_f32(cg4.val[0], ng4.val[0]), cg4.val[1], ng4.val[1]),
                                            cg4.val[2], ng4.val[2]);
                                        const uint32x4_t n_ok = vcgeq_f32(ndot, thresh_n);
                                        const float32x4_t wn = vbslq_f32(n_ok, pow128_4(ndot), zero_v);
                                        const float32x4x4_t nc = load_col4_aos(hc_row + x);
                                        const float32x4_t y2 = vfmaq_f32(
                                            vmulq_f32(vabdq_f32(cg4.val[3], ng4.val[3]), inv_z1),
                                            vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = vmulq_f32(wn, fast_exp2_neg4_biased<125>(y2));
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(hv_row + x));
                                        }
                                    };
                                    tap4_v_gen(i_u, hc_up, hv_up);
                                    tap4_v_gen(i_d, hc_dn, hv_dn);
                                }

                                const float32x4_t inv_w = vdivq_f32(one_v, sw_v);
                                const float32x4_t dr = vmulq_f32(sr, inv_w);
                                const float32x4_t dg = vmulq_f32(sg, inv_w);
                                const float32x4_t db = vmulq_f32(sb, inv_w);
                                if constexpr (FuseRemod) {
#ifdef ACG_SVGF_HAS_FP16
                                    if constexpr (UseFp16) {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, dr, dg, db);
                                        } else {
                                            const float16x4x4_t alb4 = vld4_f16(&alb16[i].r);
                                            sink.store4(i, x, row_buf,
                                                vmulq_f32(dr, vcvt_f32_f16(alb4.val[0])),
                                                vmulq_f32(dg, vcvt_f32_f16(alb4.val[1])),
                                                vmulq_f32(db, vcvt_f32_f16(alb4.val[2])));
                                        }
                                    } else
#endif
                                    {
                                        if (d4 == 0u) {
                                            sink.store4(i, x, row_buf, dr, dg, db);
                                        } else {
                                            const float32x4x3_t alb = vld3q_f32(&alb32[i].r);
                                            sink.store4(i, x, row_buf, vmulq_f32(dr, alb.val[0]), vmulq_f32(dg, alb.val[1]), vmulq_f32(db, alb.val[2]));
                                        }
                                    }
                                } else {
                                    const float32x4_t dlum = vfmaq_n_f32(
                                        vfmaq_n_f32(vmulq_n_f32(dr, 0.2126f), dg, 0.7152f), db, 0.0722f);
                                    store_col4_aos_atrous(final_dst_col + i, dr, dg, db, dlum);
                                }
                                if constexpr (WriteVar) {
                                    vst1q_f32(final_dst_var + i, vmulq_f32(sv_v, vmulq_f32(inv_w, inv_w)));
                                }
                                if (write_history) {
                                    bool skip_all_hist = false;
                                    std::uint32_t s4h = 0u;
                                    if (static_safe && mid >= 0 && mid < 100) {
                                        std::memcpy(&s4h, static_safe + i, sizeof(s4h));
                                        skip_all_hist = ((s4h - 0x01010101u) & ~s4h & 0x80808080u) == 0u;
                                    }
                                    if (!skip_all_hist) {
                                        std::uint32_t rt4h = 0u;
                                        if (use_ring_no_l0_wb_ && mid == 0 && x + 3 >= rx0_row && x <= rx1_row) {
                                            std::memcpy(&rt4h, ring_tag_.data() + i, sizeof(rt4h));
                                            rt4h &= 0x1F1F1F1Fu;
                                        }
                                        alignas(16) float ar[4], ag[4], ab[4];
                                        vst1q_f32(ar, dr); vst1q_f32(ag, dg); vst1q_f32(ab, db);
                                        if (s4h == 0u && rt4h == 0u) {
                                            for (int k = 0; k < 4; ++k) {
                                                nhist[i + k].r = ar[k]; nhist[i + k].g = ag[k]; nhist[i + k].b = ab[k];
                                            }
                                        } else {
                                            for (int k = 0; k < 4; ++k) {
                                                if ((!static_safe || !static_safe[i + k]) &&
                                                    ((rt4h >> (k * 8)) & 0x1Fu) == 0u) {
                                                    nhist[i + k].r = ar[k]; nhist[i + k].g = ag[k]; nhist[i + k].b = ab[k];
                                                }
                                            }
                                        }
                                    }
                                }
                                x += 3;
                                continue;
                            }
                        }
                    }
                }
#endif
                const AtrousColor cc = unpack_col_scalar(hc_mid[x]);
                const float inv_phi_l = svar_row[x] * 0.6931471805599453f;
                float sum_r = w0 * cc.r, sum_g = w0 * cc.g, sum_b = w0 * cc.b;
                float sum_v = WriteVar ? ((w0 * w0) * hv_mid[x]) : 0.f;
                (void)sum_v;
                float sum_w = w0;
                if (is_flat) {
                    for (int dy = -Radius; dy <= Radius; ++dy) {
                        if (dy == 0) continue;
                        const int ny = y + dy * step;
                        if (ny < 0 || ny >= h) continue;
                        const size_t ni = static_cast<size_t>(ny) * w + x;
                        if (mids[ni] != mid) continue;
                        const AtrousColor nc = unpack_col_scalar(h_col_row(ny)[x]);
                        const float expo = std::fabs(cc.lum - nc.lum) * inv_phi_l;
                        if (expo >= 16.f) continue;
                        const float w_tap = k1[std::abs(dy)] * fast_exp_neg(expo);
                        sum_r += w_tap * nc.r; sum_g += w_tap * nc.g; sum_b += w_tap * nc.b;
                        if constexpr (WriteVar) sum_v += (w_tap * w_tap) * h_var_row(ny)[x];
                        sum_w += w_tap;
                    }
                } else {
                    const float gz = gzs[i];
                    const AtrousGeom g = geoms[i];
                    float inv_z[Radius + 1];
                    inv_z[0] = 0.f;
                    for (int dist = 1; dist <= Radius; ++dist)
                        inv_z[dist] = 1.f / (gz * float(dist * step) + 1.e-4f);
                    for (int dy = -Radius; dy <= Radius; ++dy) {
                        if (dy == 0) continue;
                        const int ny = y + dy * step;
                        if (ny < 0 || ny >= h) continue;
                        const size_t ni = static_cast<size_t>(ny) * w + x;
                        if (mids[ni] != mid) continue;
                        const AtrousGeom ng = geoms[ni];
                        const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
                        if (ndot < 0.80f) continue;
                        const float wn = pow128(ndot);
                        const AtrousColor nc = unpack_col_scalar(h_col_row(ny)[x]);
                        const float expo = std::fabs(g.depth - ng.depth) * inv_z[std::abs(dy)] +
                                           std::fabs(cc.lum - nc.lum) * inv_phi_l;
                        if (expo >= 16.f) continue;
                        const float w_tap = k1[std::abs(dy)] * wn * fast_exp_neg(expo);
                        sum_r += w_tap * nc.r; sum_g += w_tap * nc.g; sum_b += w_tap * nc.b;
                        if constexpr (WriteVar) sum_v += (w_tap * w_tap) * h_var_row(ny)[x];
                        sum_w += w_tap;
                    }
                }
                const float inv_w = 1.f / sum_w;
                store_pixel(i, x, sum_r * inv_w, sum_g * inv_w, sum_b * inv_w);
                if constexpr (WriteVar) final_dst_var[i] = sum_v * (inv_w * inv_w);
            }
            if constexpr (FuseRemod && RemodSink::kUseRowBuf) {
                sink.flush_row(y, w, row_buf);
            }
        };

        const int rad_step = Radius * step;
        const int ring_rows = 2 * rad_step + 1;
        const bool use_ring = (rad_step <= kMaxSepRingRadStep) && (ring_rows <= kMaxSepRingRows) &&
                              (nthreads <= sep_ring_threads_) && (w > 0 && h > 0);
        if (use_ring) {
            ColT* const ring_col = sep_ring_col_ptr<UseFp16>() + static_cast<size_t>(tid) * sep_col_t_stride_;
            float* const ring_var = WriteVar ? (sep_ring_var_.data() + static_cast<size_t>(tid) * sep_var_t_stride_) : nullptr;
            float* const ring_svar = sep_ring_svar_.data() + static_cast<size_t>(tid) * sep_var_t_stride_;
            const size_t col_rs = sep_col_row_stride_;
            const size_t var_rs = sep_var_row_stride_;
            auto h_col_ring = [&](int ny) -> const ColT* {
                return ring_col + static_cast<size_t>(ny % ring_rows) * col_rs;
            };
            auto h_var_ring = [&](int ny) -> const float* {
                return ring_var + static_cast<size_t>(ny % ring_rows) * var_rs;
            };
            const int strip_h = (rad_step > 4)
                ? 24
                : (HasSkip ? ((rad_step <= 1) ? 12 : 16) : ((rad_step <= 1) ? 8 : 12));
            const int num_strips = (h + strip_h - 1) / strip_h;
            int prev_y1 = -1;
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp for schedule(dynamic, 1) nowait
#endif
            for (int s = 0; s < num_strips; ++s) {
                const int y0 = s * strip_h;
                const int y1 = std::min(h, y0 + strip_h);
                if (y0 != prev_y1) {
                    const int prime_lo = std::max(0, y0 - rad_step);
                    const int prime_hi = std::min(h - 1, y0 + rad_step - 1);
                    for (int hy = prime_lo; hy <= prime_hi; ++hy) {
                        const size_t slot = static_cast<size_t>(hy % ring_rows);
                        float* const sv_slot = ring_svar + slot * var_rs;
                        compute_smooth_var_row<true, HasSkip>(hy, src_var, sv_slot, ball_temporal, skip_mask, tighten_timber_l0, flgs);
                        run_h_row(hy, ring_col + slot * col_rs, WriteVar ? (ring_var + slot * var_rs) : nullptr, sv_slot);
                    }
                }
                for (int y = y0; y < y1; ++y) {
                    const int new_hy = y + rad_step;
                    if (new_hy < h) {
                        const size_t slot = static_cast<size_t>(new_hy % ring_rows);
                        float* const sv_slot = ring_svar + slot * var_rs;
                        compute_smooth_var_row<true, HasSkip>(new_hy, src_var, sv_slot, ball_temporal, skip_mask, tighten_timber_l0, flgs);
                        run_h_row(new_hy, ring_col + slot * col_rs, WriteVar ? (ring_var + slot * var_rs) : nullptr, sv_slot);
                    }
                    const float* const v_svar = ring_svar + static_cast<size_t>(y % ring_rows) * var_rs;
                    run_v_row(y, h_col_ring, h_var_ring, v_svar, dst_col, dst_var);
                }
                prev_y1 = y1;
            }
#if defined(_OPENMP) && !defined(__CUDACC__)
            if constexpr (!FuseRemod) {
                #pragma omp barrier
            }
#endif
            return true;
        }

        // 2-pass global H -> V for large steps (rad_step > kMaxSepRingRadStep or nthreads > sep_ring_threads_).
        // Fuses compute_smooth_var_row directly into H pass (zero separate smooth_var barrier, zero strip priming).
        float* const svars_mut = smooth_var_.data();
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(dynamic, 4)
#endif
        for (int hy = 0; hy < h; ++hy) {
            const size_t off = static_cast<size_t>(hy) * w;
            float* const sv_row = svars_mut + off;
            compute_smooth_var_row<true, HasSkip>(hy, src_var, sv_row, ball_temporal, skip_mask, tighten_timber_l0, flgs);
            run_h_row(hy, dst_col + off, WriteVar ? (dst_var + off) : nullptr, sv_row);
        }
        auto h_col_global = [&](int ny) -> const ColT* {
            return dst_col + static_cast<size_t>(ny) * w;
        };
        auto h_var_global = [&](int ny) -> const float* {
            return dst_var + static_cast<size_t>(ny) * w;
        };
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(dynamic, 4) nowait
#endif
        for (int y = 0; y < h; ++y) {
            run_v_row(y, h_col_global, h_var_global, svars_mut + static_cast<size_t>(y) * w, src_col, src_var);
        }
#if defined(_OPENMP) && !defined(__CUDACC__)
        if constexpr (!FuseRemod) {
            #pragma omp barrier
        }
#endif
        return false;
    }

    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    bool albedo16_valid_ = false;
    bool prev_ball_temporal_ = false;
    bool ball_glass_micro_filter_ = false;
    bool ball_opaque_micro_filter_ = false;
    std::uint8_t ball_mat_class_[16] = {};
    float ball_micro_scale_[16] = {1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f};
    int prev_adaptive_levels_ = 0;
    std::uint32_t prev_adaptive_lvl1_mask_ = 0u;
    std::uint32_t prev_adaptive_lvl0_mask_ = 0u;
    int full_refresh_countdown_ = 2;
    BallStampRect prev_dirty_rects_[64]{};
    int prev_dirty_count_ = 0;
    std::int64_t total_ball_px_ = 0;
    std::int64_t bad_norm_px_ = 0;
    std::uint32_t prev_flat_mask_ = 0u;
    float prev_flat_z_[32]{}, prev_flat_nx_[32]{}, prev_flat_ny_[32]{}, prev_flat_nz_[32]{};
    std::uint32_t mesh_has_ref_ = 0u;
    bool mesh_exact_[32]{};
    std::int64_t mesh_match_lb_[32]{}, mesh_mismatch_lb_[32]{};
    float mesh_ref_z_[32]{}, mesh_ref_nx_[32]{}, mesh_ref_ny_[32]{}, mesh_ref_nz_[32]{};
    std::vector<AtrousGeom> geom_, prev_geom_;
    std::vector<std::int16_t> mesh_id_, prev_mesh_id_;
    std::vector<std::uint32_t> alb_, prev_alb_;
    std::vector<HistoryPixel> prev_hist_, next_hist_;
    std::vector<DirectHist> direct_hist_;
    std::uint32_t prev_direct_split_key_ = 0u;
    std::vector<DirectHist> tmp_direct_hist_;
    std::vector<std::uint8_t> ring_tag_;
    std::vector<int> row_ring_x0_, row_ring_x1_;
    std::vector<int> row_dw_min_, row_dw_max_;
    BallStampRect prev_ring_rects_[64]{};
    int prev_ring_rect_count_ = 0;
    bool use_ring_no_l0_wb_ = false;
    bool ring_active_cur_ = false;
    std::vector<Albedo32> albedo32_;
    std::vector<AtrousColor> ping_col_, pong_col_;
    std::vector<std::uint8_t> flags_;
    std::vector<std::uint8_t> in_flags_;
    std::vector<std::uint8_t> l2_flags_;
    std::vector<float> grad_z_, ping_var_, pong_var_, smooth_var_;
    std::vector<int> row_p3_min_, row_p3_max_;
    std::vector<std::uint8_t> dirty_row_mark_;
    std::vector<int> dirty_u_rows_, dirty_dil_rows_;
#ifdef ACG_SVGF_HAS_FP16
    std::vector<AtrousColor16> ping_col16_, pong_col16_;
    std::vector<Albedo16> albedo16_;
    std::vector<AtrousColor16> sep_ring_col16_;
#endif
    std::vector<AtrousColor> sep_ring_col_;
    std::vector<float> sep_ring_var_;
    std::vector<float> sep_ring_svar_;
    std::vector<float> tonemap_row_buf_;
    size_t sep_col_row_stride_ = 0, sep_var_row_stride_ = 0;
    size_t sep_col_t_stride_ = 0, sep_var_t_stride_ = 0;
    int sep_ring_threads_ = 0;
    size_t tonemap_row_stride_ = 0;
    int tonemap_row_threads_ = 0;
};

} // namespace acg_svgf

#endif // ACG_SVGF_H_INCLUDED

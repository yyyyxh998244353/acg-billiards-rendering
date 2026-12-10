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
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define ACG_SVGF_HAS_FP16 1
#endif
#endif

namespace acg_svgf {

struct GBufferPixel {
    float nx = 0.f, ny = 0.f, nz = 0.f;
    float depth = 0.f;
    float ar = 1.f, ag = 1.f, ab = 1.f;
    std::int16_t mesh_id = -1; // -1 = miss/background, 0..99 = static surface, 100..115 = ball slot 0..15
    std::uint8_t demodulate = 0; // 1 = demodulate/remodulate by albedo (ar, ag, ab)
    std::uint8_t is_glass = 0;   // 1 = refractive/glossy glass ball (bypass spatial/temporal filter)
};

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

// Sparse per-pixel disocclusion & shadow-wake bitmask (ACG_RT_DISOCCLUDE=1|2).
constexpr std::uint8_t kDisGeoUncover = 1u << 0; // prev was ball (>=100), curr is static (<100)
constexpr std::uint8_t kDisGeoChange  = 1u << 1; // static -> ball or ball A -> ball B
constexpr std::uint8_t kDisWakeArea   = 1u << 2; // moving ball area-light umbra/penumbra changed on felt
constexpr std::uint8_t kDisWakeFill   = 1u << 3; // moving ball point fill-light hard shadow XOR on felt
constexpr std::uint8_t kDisLighten    = 1u << 4; // transitioning out of shadow (history too dark)
constexpr std::uint8_t kDisDarken     = 1u << 5; // transitioning into shadow (history too bright)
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

    const float q00 = eval_shadow_quad(mx, mz, ux0, uz0, R, L, m2_minus_R2);
    const float q10 = eval_shadow_quad(mx, mz, ux1, uz0, R, L, m2_minus_R2);
    const float q01 = eval_shadow_quad(mx, mz, ux0, uz1, R, L, m2_minus_R2);
    const float q11 = eval_shadow_quad(mx, mz, ux1, uz1, R, L, m2_minus_R2);
    const bool umb = (std::min(std::min(q00, q10), std::min(q01, q11)) >= 0.f);
    bool out = (std::max(std::max(q00, q10), std::max(q01, q11)) >= 0.f);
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

struct DisoccludeBudget {
    int uncover_spp = 0;
    int wake_spp = 0;
};

// Deterministically cap extra disocclusion/wake samples per frame to <= 0.03 * total_pixels.
inline DisoccludeBudget compute_disocclude_budget(int disocclude_mode, int base_spp,
                                                  size_t total_pixels,
                                                  size_t uncover_count,
                                                  size_t wake_only_count) {
    if (disocclude_mode <= 0 || total_pixels == 0) return {};
    const std::uint64_t cap = static_cast<std::uint64_t>(0.03 * static_cast<double>(total_pixels));
    int uspp = std::max(base_spp, 4);
    int wspp = (disocclude_mode >= 2) ? std::max(base_spp, 2) : 0;
    auto worst_extra = [&](int u, int w) -> std::uint64_t {
        const std::uint64_t du = (u > 1) ? static_cast<std::uint64_t>(u - 1) : 0ull;
        const std::uint64_t dw = (w > 1) ? static_cast<std::uint64_t>(w - 1) : 0ull;
        return du * static_cast<std::uint64_t>(uncover_count) +
               dw * static_cast<std::uint64_t>(wake_only_count);
    };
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
};

// Compute per-glass-ball temporal accumulation caps for slots 6 (clear) and 9 (amber).
// `curr_c[16][3]` and `prev_c[16][3]` hold world-space ball centers in meters.
// A glass ball accumulates up to `max_cap` frames only if `has_prev`, its own motion satisfies
// u / footprint <= v_px_thresh, and no other moving ball passes within `r_infl` meters along
// its swept segment [prev_c[j], curr_c[j]]; otherwise its cap is 1 (exact current frame).
inline void compute_glass_temporal_caps(
    int out_cap[2], const float curr_c[16][3], const float prev_c[16][3],
    bool has_prev, float footprint, int max_cap = 8,
    float v_px_thresh = 0.015f, float r_infl = 10.f * 0.028575f) {
    out_cap[0] = 1;
    out_cap[1] = 1;
    if (!has_prev || max_cap <= 1 || !(footprint > 0.f) || !(v_px_thresh >= 0.f) || !(r_infl >= 0.f)) return;
    const float u_thresh = v_px_thresh * footprint;
    const float u2_thresh = u_thresh * u_thresh;
    const float r_infl2 = r_infl * r_infl;
    float move2[16];
    for (int b = 0; b < 16; ++b) {
        const float dx = curr_c[b][0] - prev_c[b][0];
        const float dy = curr_c[b][1] - prev_c[b][1];
        const float dz = curr_c[b][2] - prev_c[b][2];
        move2[b] = dx * dx + dy * dy + dz * dz;
    }
    constexpr int glass_slots[2] = {6, 9};
    for (int g = 0; g < 2; ++g) {
        const int s = glass_slots[g];
        if (!(move2[s] <= u2_thresh)) continue;
        bool blocked = false;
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
            if (!(ex * ex + ey * ey + ez * ez > r_infl2)) {
                blocked = true;
                break;
            }
        }
        if (!blocked) out_cap[g] = max_cap;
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
};

inline float luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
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

inline int ctz32(std::uint32_t mask) {
#if defined(_MSC_VER) && !defined(__CUDACC__)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<int>(idx);
#else
    return __builtin_ctz(mask);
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
        for (int m = 0; m < 32; ++m) {
            prev_flat_z_[m] = prev_flat_nx_[m] = prev_flat_ny_[m] = prev_flat_nz_[m] = 0.f;
        }
        grad_z_.resize(n);
        irrad_.resize(n);
        ping_col_.resize(n);
        pong_col_.resize(n);
        ping_var_.resize(n);
        pong_var_.resize(n);
        smooth_var_.resize(n);
        geom_.resize(n);
        mesh_id_.resize(n);
        flags_.resize(n);
        next_hist_.resize(n);
        row_p3_min_.resize(static_cast<size_t>(h));
        row_p3_max_.resize(static_cast<size_t>(h));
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
    Stats process(float* linear_rgb, const GBufferPixel* gbuf,
                  const float ball_dx[16], const float ball_dy[16],
                  int mode, int levels = 4, int kernel_size = 5,
                  Options opts = {}) {
#ifdef ACG_SVGF_HAS_FP16
        if (opts.use_fp16) {
            return process_impl<true>(linear_rgb, gbuf, ball_dx, ball_dy, mode, levels, kernel_size, opts);
        }
#endif
        return process_impl<false>(linear_rgb, gbuf, ball_dx, ball_dy, mode, levels, kernel_size, opts);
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
    static constexpr int kMaxSepRingRows = 17;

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

    template<bool UseFp16>
    Stats process_impl(float* linear_rgb, const GBufferPixel* gbuf,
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
        const float s_alpha_min = (std::isfinite(opts.static_alpha_min) &&
                                   opts.static_alpha_min > 0.f && opts.static_alpha_min <= 1.f)
            ? opts.static_alpha_min : 0.05f;
        const float s_var_floor = s_alpha_min / (2.f - s_alpha_min);
        const int w = w_, h = h_;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        const bool compact_3x3 = (stats.kernel_size == 3);
        const bool separable = stats.separable;
        const int step_base = stats.step_base;
        const bool glass_temporal = opts.glass_temporal;
        const int glass_cap0 = std::max(1, opts.glass_temporal_cap[0]);
        const int glass_cap1 = std::max(1, opts.glass_temporal_cap[1]);
        const int glass_halo_cap = std::min(glass_cap0, glass_cap1);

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
                if (rr <= kMaxSepRingRows && rr > max_ring_rows) max_ring_rows = rr;
                st *= step_base;
            }
            if (max_ring_rows > 0) {
                int max_t = 1;
#if defined(_OPENMP) && !defined(__CUDACC__)
                max_t = std::max(1, omp_get_max_threads());
#endif
                sep_col_row_stride_ = (static_cast<size_t>(w) + 7u) & ~size_t(7u);
                sep_var_row_stride_ = (static_cast<size_t>(w) + 15u) & ~size_t(15u);
                sep_col_t_stride_ = static_cast<size_t>(max_ring_rows) * sep_col_row_stride_;
                sep_var_t_stride_ = static_cast<size_t>(max_ring_rows) * sep_var_row_stride_;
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
                if (levels > 1) {
                    const size_t need_var = static_cast<size_t>(max_t) * sep_var_t_stride_;
                    if (sep_ring_var_.size() < need_var) sep_ring_var_.resize(need_var);
                }
            } else {
                sep_ring_threads_ = 0;
            }
        }

        // Shared state across all passes inside a single OpenMP parallel region.
        std::uint32_t g_seen = 0u, g_invalid = 0u;
        float g_z[32]{}, g_nx[32]{}, g_ny[32]{}, g_nz[32]{};
        std::uint32_t flat_mask = 0u;
        std::uint32_t fast_reproj_mask = 0u;
        std::uint64_t accepted = 0, clamped = 0, short_hist = 0;
        const bool clamp_history = (mode >= 2);

        const std::int16_t* const mids_all = mesh_id_.data();
        const AtrousColor* const irrad_all = irrad_.data();
        const std::int16_t* const prev_mids = prev_mesh_id_.data();
        const AtrousGeom* const prev_geoms = prev_geom_.data();
        ColT* const ping_col_base = ping_col_ptr<UseFp16>();
        ColT* const pong_col_base = pong_col_ptr<UseFp16>();

#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel
#endif
        {
            // 1. Demodulate linear radiance, pack compact geometry/mesh tables, compute depth gradient,
            //    and certify every static mesh_id in [0, 31] with constant finite depth and unit normal.
            std::uint32_t l_seen = 0u, l_invalid = 0u;
            float l_z[32]{}, l_nx[32]{}, l_ny[32]{}, l_nz[32]{};

#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp for schedule(static) nowait
#endif
            for (int y = 0; y < h; ++y) {
                const size_t row_off = static_cast<size_t>(y) * w;
                int x = 0;
#ifdef ACG_SVGF_NEON
                const float32x4_t zero_v = vdupq_n_f32(0.f);
                const float32x4_t inf_v = vdupq_n_f32(std::numeric_limits<float>::infinity());
                for (; x + 3 < w; x += 4) {
                    const size_t i = row_off + x;
                    const GBufferPixel& g0 = gbuf[i + 0];
                    const GBufferPixel& g1 = gbuf[i + 1];
                    const GBufferPixel& g2 = gbuf[i + 2];
                    const GBufferPixel& g3 = gbuf[i + 3];
                    const float32x4x3_t rgb = vld3q_f32(linear_rgb + 3 * i);
                    float32x4_t rv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[0]), inf_v), vmaxnmq_f32(zero_v, rgb.val[0]), zero_v);
                    float32x4_t gv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[1]), inf_v), vmaxnmq_f32(zero_v, rgb.val[1]), zero_v);
                    float32x4_t bv = vbslq_f32(vcltq_f32(vabsq_f32(rgb.val[2]), inf_v), vmaxnmq_f32(zero_v, rgb.val[2]), zero_v);
                    const int dsum = (g0.demodulate != 0) + (g1.demodulate != 0) +
                                     (g2.demodulate != 0) + (g3.demodulate != 0);
                    if (dsum == 4) {
                        const float32x4_t ar = {g0.ar, g1.ar, g2.ar, g3.ar};
                        const float32x4_t ag = {g0.ag, g1.ag, g2.ag, g3.ag};
                        const float32x4_t ab = {g0.ab, g1.ab, g2.ab, g3.ab};
                        rv = safe_div4(rv, ar);
                        gv = safe_div4(gv, ag);
                        bv = safe_div4(bv, ab);
#ifdef ACG_SVGF_HAS_FP16
                        if constexpr (UseFp16) {
                            store_albedo16_4(&albedo16_[i], ar, ag, ab, vdupq_n_f32(1.f));
                        }
#endif
                    } else if (dsum > 0) {
                        const float32x4_t ar = {g0.demodulate ? g0.ar : 1.f, g1.demodulate ? g1.ar : 1.f,
                                                g2.demodulate ? g2.ar : 1.f, g3.demodulate ? g3.ar : 1.f};
                        const float32x4_t ag = {g0.demodulate ? g0.ag : 1.f, g1.demodulate ? g1.ag : 1.f,
                                                g2.demodulate ? g2.ag : 1.f, g3.demodulate ? g3.ag : 1.f};
                        const float32x4_t ab = {g0.demodulate ? g0.ab : 1.f, g1.demodulate ? g1.ab : 1.f,
                                                g2.demodulate ? g2.ab : 1.f, g3.demodulate ? g3.ab : 1.f};
                        rv = safe_div4(rv, ar);
                        gv = safe_div4(gv, ag);
                        bv = safe_div4(bv, ab);
#ifdef ACG_SVGF_HAS_FP16
                        if constexpr (UseFp16) {
                            const float32x4_t dm = {g0.demodulate ? 1.f : 0.f, g1.demodulate ? 1.f : 0.f,
                                                    g2.demodulate ? 1.f : 0.f, g3.demodulate ? 1.f : 0.f};
                            store_albedo16_4(&albedo16_[i], ar, ag, ab, dm);
                        }
#endif
                    }
#ifdef ACG_SVGF_HAS_FP16
                    else if constexpr (UseFp16) {
                        const float32x4_t one_v = vdupq_n_f32(1.f);
                        store_albedo16_4(&albedo16_[i], one_v, one_v, one_v, zero_v);
                    }
#endif
                    const float32x4_t lv = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(rv, 0.2126f), gv, 0.7152f), bv, 0.0722f);
                    const float32x4x4_t ir4 = {{rv, gv, bv, lv}};
                    vst4q_f32(&irrad_[i].r, ir4);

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
                    flags_[i + 0] = static_cast<std::uint8_t>((g0.demodulate ? 1u : 0u) | (g0.is_glass ? 2u : 0u));
                    flags_[i + 1] = static_cast<std::uint8_t>((g1.demodulate ? 1u : 0u) | (g1.is_glass ? 2u : 0u));
                    flags_[i + 2] = static_cast<std::uint8_t>((g2.demodulate ? 1u : 0u) | (g2.is_glass ? 2u : 0u));
                    flags_[i + 3] = static_cast<std::uint8_t>((g3.demodulate ? 1u : 0u) | (g3.is_glass ? 2u : 0u));
                    if (static_safe && has_prev_) {
                        const uint32x4_t neg_r = vandq_u32(vcltq_f32(rgb.val[0], zero_v),
                                                           vcltq_f32(vabsq_f32(rgb.val[0]), inf_v));
                        if (vmaxvq_u32(neg_r) != 0u) {
                            for (int k = 0; k < 4; ++k) {
                                const size_t ik = i + static_cast<size_t>(k);
                                const float raw_r = linear_rgb[3 * ik];
                                if (static_safe[ik] && raw_r < 0.f && std::isfinite(raw_r)) {
                                    const GBufferPixel& gk = gbuf[ik];
                                    if (gk.mesh_id >= 0 && gk.mesh_id < 100 && !gk.is_glass &&
                                        prev_mids[ik] == gk.mesh_id && prev_hist_[ik].history_len > 0.f) {
                                        const HistoryPixel& ph = prev_hist_[ik];
                                        irrad_[ik] = {ph.r, ph.g, ph.b, luma(ph.r, ph.g, ph.b)};
                                        flags_[ik] |= 0x10u;
                                    }
                                }
                            }
                        }
                    }

                    const std::int16_t m0 = g0.mesh_id;
                    if (m0 >= 0 && m0 < 32 && g1.mesh_id == m0 && g2.mesh_id == m0 && g3.mesh_id == m0 &&
                        (((l_seen & ~l_invalid) >> m0) & 1u) != 0u) {
                        const float32x4_t ref_g = {l_nx[m0], l_ny[m0], l_nz[m0], l_z[m0]};
                        const uint32x4_t eq = vandq_u32(
                            vandq_u32(vceqq_f32(gv0, ref_g), vceqq_f32(gv1, ref_g)),
                            vandq_u32(vceqq_f32(gv2, ref_g), vceqq_f32(gv3, ref_g)));
                        if (vminvq_u32(eq) == 0u) l_invalid |= (1u << m0);
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            const GBufferPixel& g = gbuf[i + k];
                            if (g.mesh_id >= 0 && g.mesh_id < 32) {
                                const int m = g.mesh_id;
                                const std::uint32_t bit = 1u << m;
                                if (!(l_invalid & bit)) {
                                    if (!std::isfinite(g.depth) || !std::isfinite(g.nx) ||
                                        !std::isfinite(g.ny) || !std::isfinite(g.nz)) {
                                        l_invalid |= bit;
                                    } else if (!(l_seen & bit)) {
                                        const float n2 = g.nx * g.nx + g.ny * g.ny + g.nz * g.nz;
                                        if (n2 < 0.9999f || n2 > 1.0001f) {
                                            l_invalid |= bit;
                                        } else {
                                            l_seen |= bit;
                                            l_z[m] = g.depth;
                                            l_nx[m] = g.nx;
                                            l_ny[m] = g.ny;
                                            l_nz[m] = g.nz;
                                        }
                                    } else if (g.depth != l_z[m] || g.nx != l_nx[m] ||
                                               g.ny != l_ny[m] || g.nz != l_nz[m]) {
                                        l_invalid |= bit;
                                    }
                                }
                            }
                        }
                    }
                }
#endif
                for (; x < w; ++x) {
                    const size_t i = row_off + x;
                    const GBufferPixel& g = gbuf[i];
#ifdef ACG_SVGF_HAS_FP16
                    if constexpr (UseFp16) {
                        if (g.demodulate) {
                            albedo16_[i] = {to_fp16_clamped(g.ar), to_fp16_clamped(g.ag),
                                            to_fp16_clamped(g.ab), static_cast<float16_t>(1.f)};
                        } else {
                            albedo16_[i] = {static_cast<float16_t>(1.f), static_cast<float16_t>(1.f),
                                            static_cast<float16_t>(1.f), static_cast<float16_t>(0.f)};
                        }
                    }
#endif
                    const float raw_r = linear_rgb[3 * i + 0];
                    std::uint8_t flg = static_cast<std::uint8_t>((g.demodulate ? 1u : 0u) | (g.is_glass ? 2u : 0u));
                    if (static_safe && has_prev_ && static_safe[i] && raw_r < 0.f && std::isfinite(raw_r) &&
                        g.mesh_id >= 0 && g.mesh_id < 100 && !g.is_glass &&
                        prev_mids[i] == g.mesh_id && prev_hist_[i].history_len > 0.f) {
                        const HistoryPixel& ph = prev_hist_[i];
                        irrad_[i] = {ph.r, ph.g, ph.b, luma(ph.r, ph.g, ph.b)};
                        flg |= 0x10u;
                    } else {
                        const float r = std::isfinite(raw_r) ? std::max(0.f, raw_r) : 0.f;
                        const float gr = std::isfinite(linear_rgb[3 * i + 1]) ? std::max(0.f, linear_rgb[3 * i + 1]) : 0.f;
                        const float b = std::isfinite(linear_rgb[3 * i + 2]) ? std::max(0.f, linear_rgb[3 * i + 2]) : 0.f;
                        float ir = r, ig = gr, ib = b;
                        if (g.demodulate) {
                            ir = safe_div(r, g.ar);
                            ig = safe_div(gr, g.ag);
                            ib = safe_div(b, g.ab);
                        }
                        irrad_[i] = {ir, ig, ib, luma(ir, ig, ib)};
                    }
                    geom_[i] = {g.nx, g.ny, g.nz, g.depth};
                    mesh_id_[i] = g.mesh_id;
                    flags_[i] = flg;
                    if (g.mesh_id >= 0 && g.mesh_id < 32) {
                        const int m = g.mesh_id;
                        const std::uint32_t bit = 1u << m;
                        if (!(l_invalid & bit)) {
                            if (!std::isfinite(g.depth) || !std::isfinite(g.nx) ||
                                !std::isfinite(g.ny) || !std::isfinite(g.nz)) {
                                l_invalid |= bit;
                            } else if (!(l_seen & bit)) {
                                const float n2 = g.nx * g.nx + g.ny * g.ny + g.nz * g.nz;
                                if (n2 < 0.9999f || n2 > 1.0001f) {
                                    l_invalid |= bit;
                                } else {
                                    l_seen |= bit;
                                    l_z[m] = g.depth;
                                    l_nx[m] = g.nx;
                                    l_ny[m] = g.ny;
                                    l_nz[m] = g.nz;
                                }
                            } else if (g.depth != l_z[m] || g.nx != l_nx[m] ||
                                       g.ny != l_ny[m] || g.nz != l_nz[m]) {
                                l_invalid |= bit;
                            }
                        }
                    }
                }
            }
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp critical(acg_svgf_flat_merge)
#endif
            {
                g_invalid |= l_invalid;
                for (std::uint32_t bits = l_seen & ~g_invalid; bits; bits &= bits - 1u) {
                    const int m = ctz32(bits);
                    const std::uint32_t bit = 1u << m;
                    if (!(g_seen & bit)) {
                        g_seen |= bit;
                        g_z[m] = l_z[m];
                        g_nx[m] = l_nx[m];
                        g_ny[m] = l_ny[m];
                        g_nz[m] = l_nz[m];
                    } else if (g_z[m] != l_z[m] || g_nx[m] != l_nx[m] ||
                               g_ny[m] != l_ny[m] || g_nz[m] != l_nz[m]) {
                        g_invalid |= bit;
                    }
                }
            }
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp barrier
            #pragma omp single
#endif
            {
                flat_mask = g_seen & ~g_invalid;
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

            // 2. Depth gradient (exact 0 for certified flat meshes), 3x3 mesh uniformity flag (bit 3),
            //    temporal reprojection, and moment accumulation (reads packed geom_/mids_all instead of gbuf).
            const AtrousGeom* const geoms_all = geom_.data();
            std::uint64_t l_acc = 0, l_cl = 0, l_sh = 0;
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp for schedule(static) nowait
#endif
            for (int y = 0; y < h; ++y) {
                const bool inner_y = (y > 0 && y + 1 < h);
                const size_t row_off = static_cast<size_t>(y) * w;
                int p3_min = w, p3_max = -1;
#ifdef ACG_SVGF_NEON
                // Sliding 3-column running sums for uniform-3x3 variance clamp (3 loads/px instead of 9).
                float32x4_t cs1_0 = vdupq_n_f32(0.f), cs1_1 = vdupq_n_f32(0.f), cs1_2 = vdupq_n_f32(0.f);
                float32x4_t cs2_0 = vdupq_n_f32(0.f), cs2_1 = vdupq_n_f32(0.f), cs2_2 = vdupq_n_f32(0.f);
                int col_win_x = -10;
                const AtrousColor* const ir_r0 = inner_y ? (irrad_all + row_off - w) : nullptr;
                const AtrousColor* const ir_r1 = irrad_all + row_off;
                const AtrousColor* const ir_r2 = inner_y ? (irrad_all + row_off + w) : nullptr;
                auto load_col = [&](int cx, float32x4_t& o1, float32x4_t& o2) {
                    const float32x4_t a = vld1q_f32(&ir_r0[cx].r);
                    const float32x4_t b = vld1q_f32(&ir_r1[cx].r);
                    const float32x4_t c = vld1q_f32(&ir_r2[cx].r);
                    o1 = vaddq_f32(vaddq_f32(a, b), c);
                    o2 = vfmaq_f32(vfmaq_f32(vmulq_f32(a, a), b, b), c, c);
                };
                // 4-column sliding vertical sums for 4-wide NEON Pass 2 fast path (0.75 vld4q/px).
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
                    const float32x4x4_t a = vld4q_f32(&ir_r0[cx].r);
                    const float32x4x4_t b = vld4q_f32(&ir_r1[cx].r);
                    const float32x4x4_t c = vld4q_f32(&ir_r2[cx].r);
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
                    // 4-wide NEON Pass 2 fast path: certified flat static uniform-3x3 non-glass with valid history.
                    // Because fast_reproj_mask certifies constant depth+normal across both frames, prev_geoms is unread.
                    if (inner_y && has_prev_ && (clamp_history || static_safe) && x > 0 && x + 7 < w &&
                        mid >= 0 && mid < 32 && (((fast_reproj_mask >> mid) & 1u) != 0u)) {
                        std::uint32_t d4 = 0u;
                        if (disocclude) {
                            std::memcpy(&d4, disocclude + i, sizeof(d4));
                        }
                        std::uint32_t s4 = 0u;
                        bool all_static_safe = false;
                        if (static_safe) {
                            std::memcpy(&s4, static_safe + i, sizeof(s4));
                            all_static_safe = (s4 != 0u) &&
                                (static_safe[i + 0] != 0u && static_safe[i + 1] != 0u &&
                                 static_safe[i + 2] != 0u && static_safe[i + 3] != 0u);
                        }
                        if (((d4 & 0x0C0C0C0Cu) == 0u || all_static_safe) &&
                            ((clamp_history && s4 == 0u) || all_static_safe)) {
                            std::uint32_t f4;
                            std::memcpy(&f4, flags_.data() + i, sizeof(f4));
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
                                const std::uint64_t mdiff =
                                    eq4_prev(i) |
                                    eq4_cur(i - w - 1) | eq4_cur(i - w + 1) |
                                    eq4_cur(i - 1)     | eq4_cur(i + 1)     |
                                    eq4_cur(i + w - 1) | eq4_cur(i + w + 1);
                                if (mdiff == 0ull) {
                                    const HistoryPixel& h0 = prev_hist_[i + 0];
                                    const HistoryPixel& h1 = prev_hist_[i + 1];
                                    const HistoryPixel& h2 = prev_hist_[i + 2];
                                    const HistoryPixel& h3 = prev_hist_[i + 3];
                                    if (h0.history_len > 0.f && h1.history_len > 0.f &&
                                        h2.history_len > 0.f && h3.history_len > 0.f) {
                                        const float32x4_t zero_v = vdupq_n_f32(0.f);
                                        const float32x4_t one_v = vdupq_n_f32(1.f);
                                        vst1q_f32(grad_z_.data() + i, zero_v);
                                        const std::uint32_t f4_u = f4 | 0x08080808u;
                                        std::memcpy(flags_.data() + i, &f4_u, sizeof(f4_u));

                                        float32x4_t pr4 = {h0.r, h1.r, h2.r, h3.r};
                                        float32x4_t pg4 = {h0.g, h1.g, h2.g, h3.g};
                                        float32x4_t pb4 = {h0.b, h1.b, h2.b, h3.b};
                                        float32x4_t pm1 = {h0.m1, h1.m1, h2.m1, h3.m1};
                                        float32x4_t pm2 = {h0.m2, h1.m2, h2.m2, h3.m2};
                                        const float32x4_t plen = {h0.history_len, h1.history_len, h2.history_len, h3.history_len};

                                        float32x4_t or4, og4, ob4, om1, om2, new_len;
                                        if (all_static_safe) {
                                            const float32x4x4_t ir4 = vld4q_f32(&ir_r1[x].r);
                                            new_len = vminnmq_f32(vaddq_f32(plen, one_v), vdupq_n_f32(64.f));
                                            const float32x4_t alpha = vmaxnmq_f32(vdupq_n_f32(s_alpha_min), vdivq_f32(one_v, new_len));
                                            const float32x4_t inv_a = vsubq_f32(one_v, alpha);
                                            or4 = vfmaq_f32(vmulq_f32(inv_a, pr4), alpha, ir4.val[0]);
                                            og4 = vfmaq_f32(vmulq_f32(inv_a, pg4), alpha, ir4.val[1]);
                                            ob4 = vfmaq_f32(vmulq_f32(inv_a, pb4), alpha, ir4.val[2]);
                                            const float32x4_t clum4 = ir4.val[3];
                                            om1 = vfmaq_f32(vmulq_f32(inv_a, pm1), alpha, clum4);
                                            om2 = vfmaq_f32(vmulq_f32(inv_a, pm2), alpha, vmulq_f32(clum4, clum4));
                                            if ((f4 & 0x10101010u) != 0u) {
                                                const uint32x4_t skip_m = {
                                                    (flags_[i + 0] & 0x10u) ? ~0u : 0u,
                                                    (flags_[i + 1] & 0x10u) ? ~0u : 0u,
                                                    (flags_[i + 2] & 0x10u) ? ~0u : 0u,
                                                    (flags_[i + 3] & 0x10u) ? ~0u : 0u
                                                };
                                                or4 = vbslq_f32(skip_m, pr4, or4);
                                                og4 = vbslq_f32(skip_m, pg4, og4);
                                                ob4 = vbslq_f32(skip_m, pb4, ob4);
                                                om1 = vbslq_f32(skip_m, pm1, om1);
                                                om2 = vbslq_f32(skip_m, pm2, om2);
                                                new_len = vbslq_f32(skip_m, plen, new_len);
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
                                            float32x4_t hcap = vdupq_n_f32(32.f);
                                            if (vmaxvq_u32(cl_m) != 0u) {
                                                pr4 = clr; pg4 = clg; pb4 = clb;
                                                const float32x4_t plum = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(pr4, 0.2126f), pg4, 0.7152f), pb4, 0.0722f);
                                                pm1 = vbslq_f32(cl_m, plum, pm1);
                                                pm2 = vbslq_f32(cl_m, vmulq_f32(plum, plum), pm2);
                                                hcap = vbslq_f32(cl_m, vdupq_n_f32(4.f), hcap);
                                                l_cl += static_cast<std::uint64_t>(vaddvq_u32(vshrq_n_u32(cl_m, 31)));
                                            }

                                            new_len = vminnmq_f32(vaddq_f32(plen, one_v), hcap);
                                            const float32x4_t alpha = vmaxnmq_f32(vdupq_n_f32(0.20f), vdivq_f32(one_v, new_len));
                                            const float32x4_t inv_a = vsubq_f32(one_v, alpha);
                                            or4 = vfmaq_f32(vmulq_f32(inv_a, pr4), alpha, cur_ir_c4.val[0]);
                                            og4 = vfmaq_f32(vmulq_f32(inv_a, pg4), alpha, cur_ir_c4.val[1]);
                                            ob4 = vfmaq_f32(vmulq_f32(inv_a, pb4), alpha, cur_ir_c4.val[2]);
                                            const float32x4_t clum4 = cur_ir_c4.val[3];
                                            om1 = vfmaq_f32(vmulq_f32(inv_a, pm1), alpha, clum4);
                                            om2 = vfmaq_f32(vmulq_f32(inv_a, pm2), alpha, vmulq_f32(clum4, clum4));
                                        }
                                        const float32x4_t olum = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(or4, 0.2126f), og4, 0.7152f), ob4, 0.0722f);
                                        float32x4_t ovar = vmaxnmq_f32(zero_v, vfmsq_f32(om2, om1, om1));
                                        if (all_static_safe) {
                                            const float32x4_t vscale = vminnmq_f32(
                                                one_v, vmaxnmq_f32(vdupq_n_f32(s_var_floor), vdivq_f32(one_v, new_len)));
                                            ovar = vmulq_f32(ovar, vscale);
                                        }

                                        store_col4_aos(&ping_col_base[i], or4, og4, ob4, olum);
                                        vst1q_f32(&ping_var_[i], ovar);

                                        alignas(16) float ar[4], ag[4], ab[4], am1[4], am2[4], alen[4];
                                        vst1q_f32(ar, or4); vst1q_f32(ag, og4); vst1q_f32(ab, ob4);
                                        vst1q_f32(am1, om1); vst1q_f32(am2, om2); vst1q_f32(alen, new_len);
                                        for (int k = 0; k < 4; ++k) {
                                            next_hist_[i + k] = {ar[k], ag[k], ab[k], am1[k], am2[k], alen[k]};
                                        }
                                        const uint32x4_t sh_m = vcltq_f32(new_len, vdupq_n_f32(4.f));
                                        if (vmaxvq_u32(sh_m) != 0u) {
                                            for (int k = 0; k < 4; ++k) {
                                                if (alen[k] < 4.f) {
                                                    flags_[i + k] |= 4u;
                                                    ++l_sh;
                                                    if (x + k < p3_min) p3_min = x + k;
                                                    if (x + k > p3_max) p3_max = x + k;
                                                }
                                            }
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
                    const std::uint8_t flg = flags_[i];
                    const bool is_glass = (flg & 2u) != 0u;
                    const bool is_flat = (mid >= 0 && mid < 32 && (((flat_mask >> mid) & 1u) != 0u));

                    float gz = 0.f;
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

                    bool uniform_3x3 = false;
                    if (inner_y && x > 0 && x + 1 < w && mid >= 0 && !is_glass) {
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

                    const AtrousColor cur_ir = irrad_all[i];
                    const float cr = cur_ir.r, cg = cur_ir.g, cb = cur_ir.b, clum = cur_ir.lum;

                    bool valid_hist = false;
                    float pr = 0.f, pg = 0.f, pb = 0.f, pm1 = 0.f, pm2 = 0.f, plen = 0.f;
                    if (has_prev_ && mid >= 0 && !is_glass) {
                        if (mid < 100) {
                            // Static geometry: zero screen-space motion (exact integer pixel lookup).
                            if (prev_mids[i] == mid) {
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
                                    const HistoryPixel& hp = prev_hist_[i];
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
                                const HistoryPixel& hp = prev_hist_[si];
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

                    HistoryPixel out{};
                    if (glass_temporal && is_glass) {
                        int gcap = 1;
                        if (mid == 106) gcap = glass_cap0;
                        else if (mid == 109) gcap = glass_cap1;
                        else if (mid >= 0 && mid < 100) gcap = glass_halo_cap;
                        bool glass_ok = false;
                        if (has_prev_ && gcap > 1 && mid >= 0 && prev_mids[i] == mid) {
                            const HistoryPixel& hp = prev_hist_[i];
                            // Negative history_len tags glass-originated history so non-glass pixels never read it
                            // and glass/halo pixels never read non-glass SVGF history (zero extra buffers).
                            if (hp.history_len < 0.f) {
                                const AtrousGeom& pgeom = prev_geoms[i];
                                const AtrousGeom& cur_g = geoms_all[i];
                                const float z_tol = std::max(0.025f, 3.0f * gz);
                                if (std::fabs(pgeom.depth - cur_g.depth) <= z_tol) {
                                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                                    if (ndot >= 0.90f) {
                                        const float prev_n = std::max(1.f, -hp.history_len);
                                        const float new_n = std::min(prev_n + 1.f, static_cast<float>(gcap));
                                        const float alpha = 1.f / new_n;
                                        out.r = (1.f - alpha) * hp.r + alpha * cr;
                                        out.g = (1.f - alpha) * hp.g + alpha * cg;
                                        out.b = (1.f - alpha) * hp.b + alpha * cb;
                                        const float olum = luma(out.r, out.g, out.b);
                                        out.m1 = olum;
                                        out.m2 = olum * olum;
                                        out.history_len = -new_n;
                                        ++l_acc;
                                        glass_ok = true;
                                    }
                                }
                            }
                        }
                        if (!glass_ok) {
                            out.r = cr; out.g = cg; out.b = cb;
                            out.m1 = clum; out.m2 = clum * clum;
                            out.history_len = -1.f;
                        }
                    } else if (valid_hist) {
                        ++l_acc;
                        if (flg & 0x10u) {
                            out = {pr, pg, pb, pm1, pm2, plen};
                        } else if (static_safe && static_safe[i] && mid >= 0 && mid < 100 && !is_glass) {
                            const float new_len = std::min(plen + 1.f, 64.f);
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
                            if (wake_active) {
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
                            if (clamp_history) {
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
                                    const AtrousColor* const c0 = irrad_all + i - w;
                                    const AtrousColor* const c1 = irrad_all + i;
                                    const AtrousColor* const c2 = irrad_all + i + w;
                                    float sr = 0.f, sg = 0.f, sb = 0.f;
                                    float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                                    auto acc = [&](const AtrousColor& v) {
                                        sr += v.r; sg += v.g; sb += v.b;
                                        s2r += v.r * v.r; s2g += v.g * v.g; s2b += v.b * v.b;
                                    };
                                    acc(c0[-1]); acc(c0[0]); acc(c0[1]);
                                    acc(c1[-1]); acc(c1[0]); acc(c1[1]);
                                    acc(c2[-1]); acc(c2[0]); acc(c2[1]);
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
                                            const AtrousColor& v = irrad_all[ni];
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
                            const float new_len = wake_active ? (std::min(plen, 3.f) + 1.f)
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
                    if (out.history_len < 4.f && mid >= 0 && !is_glass) {
                        flags_[i] |= 4u;
                        ++l_sh;
                        if (x < p3_min) p3_min = x;
                        if (x > p3_max) p3_max = x;
                    }
                    next_hist_[i] = out;
                    pack_col_scalar(&ping_col_base[i], out.r, out.g, out.b, luma(out.r, out.g, out.b));
                    float ovar_s = std::max(0.f, out.m2 - out.m1 * out.m1);
                    if (valid_hist && static_safe && static_safe[i] && mid >= 0 && mid < 100 && !is_glass) {
                        const float vscale = std::min(1.f, std::max(s_var_floor, 1.f / std::max(1.f, out.history_len)));
                        ovar_s *= vscale;
                    }
                    ping_var_[i] = ovar_s;
                }
                row_p3_min_[static_cast<size_t>(y)] = p3_min;
                row_p3_max_[static_cast<size_t>(y)] = p3_max;
            }
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp critical(acg_svgf_stats_merge)
#endif
            {
                accepted += l_acc;
                clamped += l_cl;
                short_hist += l_sh;
            }
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp barrier
#endif

            // 3. Spatial 3x3 moment estimation for short history (history_len < 4, Schied 2017 Sec. 4.2).
            if (short_hist > 0) {
                const HistoryPixel* const acc_all = next_hist_.data();
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static)
#endif
                for (int y = 0; y < h; ++y) {
                    const int x_start = row_p3_min_[static_cast<size_t>(y)];
                    const int x_end = row_p3_max_[static_cast<size_t>(y)];
                    if (x_start > x_end) continue;
                    const size_t row_off = static_cast<size_t>(y) * w;
                    for (int x = x_start; x <= x_end; ++x) {
                        const size_t i = row_off + x;
                        const std::uint8_t flg = flags_[i];
                        if (!(flg & 4u)) continue;
                        const HistoryPixel& cur = acc_all[i];
                        const std::int16_t mid = mids_all[i];
                        const bool is_flat = (mid >= 0 && mid < 32 && (((flat_mask >> mid) & 1u) != 0u));
                        if (is_flat && (flg & 8u)) {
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
                                float w_ij = 1.f;
                                if (!is_flat) {
                                    const AtrousGeom& ng = geom_[ni];
                                    const float wz = fast_exp_neg(std::fabs(g.depth - ng.depth) * inv_z_tol);
                                    const float wn = pow128(std::max(0.f, g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz));
                                    w_ij = wz * wn;
                                }
                                const HistoryPixel& nh = acc_all[ni];
                                const float nl = luma(nh.r, nh.g, nh.b);
                                sr += w_ij * nh.r; sg += w_ij * nh.g; sb += w_ij * nh.b;
                                m1 += w_ij * nl; m2 += w_ij * nl * nl;
                                wsum += w_ij;
                            }
                        }
                        if (wsum > 1.e-5f) {
                            const float inv = 1.f / wsum;
                            const float mean1 = m1 * inv;
                            const float var = std::max(0.f, m2 * inv - mean1 * mean1);
                            ping_var_[i] = var * (4.f / std::max(1.f, cur.history_len));
                            const float rr = sr * inv, rg = sg * inv, rb = sb * inv;
                            pack_col_scalar(&ping_col_base[i], rr, rg, rb, luma(rr, rg, rb));
                        }
                    }
                }
            }

            // 4. Multi-level variance-guided a-trous wavelet filter (Schied 2017 Sec. 4.3),
            //    with Pass 5 albedo remodulation fused directly into the final level (lvl == levels - 1).
            static constexpr float g_var[3] = {1.f / 4.f, 1.f / 8.f, 1.f / 16.f};
            ColT* src_col = ping_col_base;
            ColT* dst_col = pong_col_base;
            float* src_var = ping_var_.data();
            float* dst_var = pong_var_.data();
            const std::uint8_t* const flgs_all = flags_.data();

            int step = 1;
            for (int lvl = 0; lvl < levels; ++lvl) {
                // Pre-filter 3x3 Gaussian variance using the precomputed uniform-3x3 flag bit (0x08u).
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static)
#endif
                for (int y = 0; y < h; ++y) {
                    const int y0 = y > 0 ? y - 1 : 0;
                    const int y1 = y + 1 < h ? y + 1 : h - 1;
                    const size_t row_off = static_cast<size_t>(y) * w;
#ifdef ACG_SVGF_NEON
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
                                    if (separable) {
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
                                        vst1q_f32(smooth_var_.data() + i, vdivq_f32(phi_l2, sig4));
                                    } else {
                                        vst1q_f32(smooth_var_.data() + i, res);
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
                            smooth_var_[i] = separable
                                ? (((flg & 1u) ? 1.4426950408889634f : 2.8853900817779268f) /
                                   (4.0f * std::sqrt(std::max(0.f, sv_u)) + 1.e-4f))
                                : sv_u;
                            continue;
                        }
                        const std::int16_t mid = mids_all[i];
                        if (mid < 0 || (flg & 2u)) {
                            smooth_var_[i] = separable
                                ? (((flg & 1u) ? 1.4426950408889634f : 2.8853900817779268f) /
                                   (4.0f * std::sqrt(std::max(0.f, src_var[i])) + 1.e-4f))
                                : src_var[i];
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
                        smooth_var_[i] = separable
                            ? (((flg & 1u) ? 1.4426950408889634f : 2.8853900817779268f) /
                               (4.0f * std::sqrt(std::max(0.f, sv_g)) + 1.e-4f))
                            : sv_g;
                    }
                }

                const bool write_hist = (lvl == 0);
                const bool write_var = (lvl + 1 < levels);
                bool swapped_to_dst = true;
                if (separable) {
                    if (compact_3x3) {
                        if (write_var) {
                            swapped_to_dst = run_atrous_separable_omp<1, true, false, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        } else {
                            swapped_to_dst = run_atrous_separable_omp<1, false, true, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        }
                    } else {
                        if (write_var) {
                            swapped_to_dst = run_atrous_separable_omp<2, true, false, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        } else {
                            swapped_to_dst = run_atrous_separable_omp<2, false, true, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        }
                    }
                } else {
                    if (compact_3x3) {
                        if (write_var) {
                            run_atrous_level_omp<1, true, false, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        } else {
                            run_atrous_level_omp<1, false, true, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        }
                    } else {
                        if (write_var) {
                            run_atrous_level_omp<2, true, false, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        } else {
                            run_atrous_level_omp<2, false, true, UseFp16>(
                                src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask, linear_rgb, gbuf, static_safe, glass_temporal);
                        }
                    }
                }
                if (swapped_to_dst) {
                    std::swap(src_col, dst_col);
                    std::swap(src_var, dst_var);
                }
                step *= step_base;
            }
            if (levels <= 0) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static)
#endif
                for (size_t i = 0; i < n; ++i) {
                    if (glass_temporal && (flags_[i] & 2u)) {
                        const HistoryPixel& nh = next_hist_[i];
                        const GBufferPixel& g = gbuf[i];
                        if (g.demodulate) {
                            linear_rgb[3 * i + 0] = nh.r * g.ar;
                            linear_rgb[3 * i + 1] = nh.g * g.ag;
                            linear_rgb[3 * i + 2] = nh.b * g.ab;
                        } else {
                            linear_rgb[3 * i + 0] = nh.r;
                            linear_rgb[3 * i + 1] = nh.g;
                            linear_rgb[3 * i + 2] = nh.b;
                        }
                        continue;
                    }
                    const AtrousColor c = unpack_col_scalar(src_col[i]);
#ifdef ACG_SVGF_HAS_FP16
                    if constexpr (UseFp16) {
                        const Albedo16& ab = albedo16_[i];
                        linear_rgb[3 * i + 0] = c.r * static_cast<float>(ab.r);
                        linear_rgb[3 * i + 1] = c.g * static_cast<float>(ab.g);
                        linear_rgb[3 * i + 2] = c.b * static_cast<float>(ab.b);
                        continue;
                    }
#endif
                    const GBufferPixel& g = gbuf[i];
                    if (g.demodulate) {
                        linear_rgb[3 * i + 0] = c.r * g.ar;
                        linear_rgb[3 * i + 1] = c.g * g.ag;
                        linear_rgb[3 * i + 2] = c.b * g.ab;
                    } else {
                        linear_rgb[3 * i + 0] = c.r;
                        linear_rgb[3 * i + 1] = c.g;
                        linear_rgb[3 * i + 2] = c.b;
                    }
                }
            }
        }

        stats.accept_rate = n ? double(accepted) / double(n) : 0.0;
        stats.clamp_rate = accepted ? double(clamped) / double(accepted) : 0.0;

        // Save history & geometry/mesh tables for next frame via O(1) pointer swap (zero 29.5 MB copy).
        prev_geom_.swap(geom_);
        prev_mesh_id_.swap(mesh_id_);
        prev_hist_.swap(next_hist_);
        has_prev_ = true;
        prev_flat_mask_ = flat_mask;
        for (int m = 0; m < 32; ++m) {
            prev_flat_z_[m] = g_z[m];
            prev_flat_nx_[m] = g_nx[m];
            prev_flat_ny_[m] = g_ny[m];
            prev_flat_nz_[m] = g_nz[m];
        }
        return stats;
    }

private:
    template<int Radius, bool WriteVar, bool FuseRemod, bool UseFp16>
    void run_atrous_level_omp(const WorkingColor<UseFp16>* src_col, WorkingColor<UseFp16>* dst_col,
                              const float* src_var, float* dst_var,
                              int step, bool write_history, std::uint32_t flat_mask,
                              float* linear_rgb, const GBufferPixel* gbuf,
                              const std::uint8_t* static_safe,
                              bool glass_temporal = false) {
        static_assert(Radius == 1 || Radius == 2);
        constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                                 Radius == 1 ? 0.25f : 1.f / 4.f,
                                 Radius == 1 ? 0.f : 1.f / 16.f};
        constexpr float w0 = k1[0] * k1[0];
        const int w = w_, h = h_;
        const size_t sw = static_cast<size_t>(step) * static_cast<size_t>(w);
        (void)sw;
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const float* const gzs = grad_z_.data();
        const float* const svars = smooth_var_.data();
        HistoryPixel* const nhist = next_hist_.data();
#ifdef ACG_SVGF_HAS_FP16
        const Albedo16* const alb16 = UseFp16 ? albedo16_.data() : nullptr;
        (void)alb16;
#endif

        auto store_pixel = [&](size_t idx, float dr, float dg, float db) {
            if constexpr (FuseRemod) {
#ifdef ACG_SVGF_HAS_FP16
                if constexpr (UseFp16) {
                    const Albedo16& ab = alb16[idx];
                    linear_rgb[3 * idx + 0] = dr * static_cast<float>(ab.r);
                    linear_rgb[3 * idx + 1] = dg * static_cast<float>(ab.g);
                    linear_rgb[3 * idx + 2] = db * static_cast<float>(ab.b);
                } else
#endif
                {
                    const GBufferPixel& gb = gbuf[idx];
                    if (gb.demodulate) {
                        linear_rgb[3 * idx + 0] = dr * gb.ar;
                        linear_rgb[3 * idx + 1] = dg * gb.ag;
                        linear_rgb[3 * idx + 2] = db * gb.ab;
                    } else {
                        linear_rgb[3 * idx + 0] = dr;
                        linear_rgb[3 * idx + 1] = dg;
                        linear_rgb[3 * idx + 2] = db;
                    }
                }
            } else {
                pack_col_scalar(&dst_col[idx], dr, dg, db, luma(dr, dg, db));
            }
            if (write_history) {
                if (glass_temporal && (flgs[idx] & 2u)) {
                    // Keep exact FP32 temporal EMA written in Pass 2 without FP16 round-trip.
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
            for (int x = 0; x < w; ++x) {
                const size_t i = row_i + x;
                const std::int16_t mid = mids[i];
                const std::uint8_t flg = flgs[i];
                if (mid < 0 || (flg & 2u)) {
                    if constexpr (FuseRemod) {
                        if (glass_temporal && (flg & 2u)) {
                            const HistoryPixel& nh = nhist[i];
                            const GBufferPixel& gb = gbuf[i];
                            if (gb.demodulate) {
                                linear_rgb[3 * i + 0] = nh.r * gb.ar;
                                linear_rgb[3 * i + 1] = nh.g * gb.ag;
                                linear_rgb[3 * i + 2] = nh.b * gb.ab;
                            } else {
                                linear_rgb[3 * i + 0] = nh.r;
                                linear_rgb[3 * i + 1] = nh.g;
                                linear_rgb[3 * i + 2] = nh.b;
                            }
                            if constexpr (WriteVar) dst_var[i] = src_var[i];
                            continue;
                        }
                    }
                    const AtrousColor cc = unpack_col_scalar(src_col[i]);
                    store_pixel(i, cc.r, cc.g, cc.b);
                    if constexpr (WriteVar) dst_var[i] = src_var[i];
                    continue;
                }

                const bool is_flat = (mid < 32) && (((flat_mask >> mid) & 1u) != 0u);

#ifdef ACG_SVGF_NEON
                if constexpr (Radius == 1) {
                    if (inner_y && x >= step && x + 3 + step < w) {
                        std::uint32_t f4;
                        std::memcpy(&f4, flgs + i, sizeof(f4));
                        if ((f4 & 0x02020202u) == 0u) {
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
                                            const float32x4x3_t out3 = {{dr, dg, db}};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        } else {
                                            const float16x4x4_t alb4 = vld4_f16(&alb16[i].r);
                                            const float32x4x3_t out3 = {{
                                                vmulq_f32(dr, vcvt_f32_f16(alb4.val[0])),
                                                vmulq_f32(dg, vcvt_f32_f16(alb4.val[1])),
                                                vmulq_f32(db, vcvt_f32_f16(alb4.val[2]))
                                            }};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        }
                                    } else
#endif
                                    {
                                        if (d4 == 0x01010101u) {
                                            const float32x4_t ar_v = {gbuf[i].ar, gbuf[i + 1].ar, gbuf[i + 2].ar, gbuf[i + 3].ar};
                                            const float32x4_t ag_v = {gbuf[i].ag, gbuf[i + 1].ag, gbuf[i + 2].ag, gbuf[i + 3].ag};
                                            const float32x4_t ab_v = {gbuf[i].ab, gbuf[i + 1].ab, gbuf[i + 2].ab, gbuf[i + 3].ab};
                                            const float32x4x3_t out3 = {{vmulq_f32(dr, ar_v), vmulq_f32(dg, ag_v), vmulq_f32(db, ab_v)}};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        } else if (d4 == 0u) {
                                            const float32x4x3_t out3 = {{dr, dg, db}};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        } else {
                                            alignas(16) float ar[4], ag[4], ab[4];
                                            vst1q_f32(ar, dr); vst1q_f32(ag, dg); vst1q_f32(ab, db);
                                            for (int k = 0; k < 4; ++k) {
                                                const GBufferPixel& gb = gbuf[i + k];
                                                if (gb.demodulate) {
                                                    linear_rgb[3 * (i + k) + 0] = ar[k] * gb.ar;
                                                    linear_rgb[3 * (i + k) + 1] = ag[k] * gb.ag;
                                                    linear_rgb[3 * (i + k) + 2] = ab[k] * gb.ab;
                                                } else {
                                                    linear_rgb[3 * (i + k) + 0] = ar[k];
                                                    linear_rgb[3 * (i + k) + 1] = ag[k];
                                                    linear_rgb[3 * (i + k) + 2] = ab[k];
                                                }
                                            }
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
                                        alignas(16) float ar[4], ag[4], ab[4];
                                        vst1q_f32(ar, dr); vst1q_f32(ag, dg); vst1q_f32(ab, db);
                                        if (s4h == 0u) {
                                            for (int k = 0; k < 4; ++k) {
                                                nhist[i + k].r = ar[k]; nhist[i + k].g = ag[k]; nhist[i + k].b = ab[k];
                                            }
                                        } else {
                                            for (int k = 0; k < 4; ++k) {
                                                if (!static_safe[i + k]) {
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
                            store_pixel(i, sum_r * inv_w, sum_g * inv_w, sum_b * inv_w);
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
                store_pixel(i, sum_r * inv_w, sum_g * inv_w, sum_b * inv_w);
                if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
            }
        }
    }

    // Separable 1D-H + 1D-V a-trous level (6 taps instead of 9 for Radius=1; 10 instead of 25 for Radius=2).
    // Uses a per-thread L1D/L2-resident ring buffer to fuse H and V with zero intermediate full-frame DRAM
    // traffic whenever 2*Radius*step + 1 <= kMaxSepRingRows; falls back to 2-pass global H->V otherwise.
    // Returns true if final output was written to dst_col/dst_var (caller swaps), false if written back to src.
    template<int Radius, bool WriteVar, bool FuseRemod, bool UseFp16>
    bool run_atrous_separable_omp(WorkingColor<UseFp16>* src_col, WorkingColor<UseFp16>* dst_col,
                                  float* src_var, float* dst_var,
                                  int step, bool write_history, std::uint32_t flat_mask,
                                  float* linear_rgb, const GBufferPixel* gbuf,
                                  const std::uint8_t* static_safe,
                                  bool glass_temporal = false) {
        static_assert(Radius == 1 || Radius == 2);
        using ColT = WorkingColor<UseFp16>;
        constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                                 Radius == 1 ? 0.25f : 1.f / 4.f,
                                 Radius == 1 ? 0.f : 1.f / 16.f};
        constexpr float w0 = k1[0];
        const int w = w_, h = h_;
        const size_t sw = static_cast<size_t>(step) * static_cast<size_t>(w);
        (void)sw;
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const float* const gzs = grad_z_.data();
        const float* const svars = smooth_var_.data();
        HistoryPixel* const nhist = next_hist_.data();
#ifdef ACG_SVGF_HAS_FP16
        const Albedo16* const alb16 = UseFp16 ? albedo16_.data() : nullptr;
        (void)alb16;
#endif

        auto run_h_row = [&](int hy, ColT* out_col, float* out_var) {
            const size_t row_i = static_cast<size_t>(hy) * w;
            for (int x = 0; x < w; ++x) {
                const size_t i = row_i + x;
                const std::int16_t mid = mids[i];
                const std::uint8_t flg = flgs[i];
                if (mid < 0 || (flg & 2u)) {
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
                        if ((f4 & 0x02020202u) == 0u) {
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
                                const float32x4_t inv_l_v = vld1q_f32(svars + i);

                                const float32x4x4_t cc4 = load_col4_aos(src_col + i);
                                float32x4_t sr = vmulq_n_f32(cc4.val[0], w0);
                                float32x4_t sg = vmulq_n_f32(cc4.val[1], w0);
                                float32x4_t sb = vmulq_n_f32(cc4.val[2], w0);
                                float32x4_t sw_v = vdupq_n_f32(w0);
                                float32x4_t sv_v = zero_v;
                                if constexpr (WriteVar) sv_v = vmulq_n_f32(vld1q_f32(src_var + i), w0 * w0);

                                if (is_flat) {
                                    auto tap4_h_flat = [&](size_t j) {
                                        const float32x4x4_t nc = load_col4_aos(src_col + j);
                                        const float32x4_t y2 = vmulq_f32(vabdq_f32(cc4.val[3], nc.val[3]), inv_l_v);
                                        const float32x4_t wt = fast_exp2_neg4_biased<125>(y2);
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(src_var + j));
                                        }
                                    };
                                    tap4_h_flat(i_l);
                                    tap4_h_flat(i_r);
                                } else {
                                    const float32x4_t log2e_v = vdupq_n_f32(1.4426950408889634f);
                                    const float32x4_t gz4 = vld1q_f32(gzs + i);
                                    const float32x4_t inv_z1 = vdivq_f32(log2e_v, vfmaq_n_f32(vdupq_n_f32(1.e-4f), gz4, float(step)));
                                    const float32x4x4_t cg4 = vld4q_f32(&geoms[i].nx);
                                    const float32x4_t thresh_n = vdupq_n_f32(0.80f);
                                    auto tap4_h_gen = [&](size_t j) {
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
                                        const float32x4_t wt = vmulq_f32(wn, fast_exp2_neg4_biased<125>(y2));
                                        sr = vfmaq_f32(sr, wt, nc.val[0]);
                                        sg = vfmaq_f32(sg, wt, nc.val[1]);
                                        sb = vfmaq_f32(sb, wt, nc.val[2]);
                                        sw_v = vaddq_f32(sw_v, wt);
                                        if constexpr (WriteVar) {
                                            sv_v = vfmaq_f32(sv_v, vmulq_f32(wt, wt), vld1q_f32(src_var + j));
                                        }
                                    };
                                    tap4_h_gen(i_l);
                                    tap4_h_gen(i_r);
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
                const float inv_phi_l = svars[i] * 0.6931471805599453f;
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

        auto run_v_row = [&](int y, auto&& h_col_row, auto&& h_var_row,
                             ColT* final_dst_col, float* final_dst_var) {
            auto store_pixel = [&](size_t idx, float dr, float dg, float db) {
                if constexpr (FuseRemod) {
#ifdef ACG_SVGF_HAS_FP16
                    if constexpr (UseFp16) {
                        const Albedo16& ab = alb16[idx];
                        linear_rgb[3 * idx + 0] = dr * static_cast<float>(ab.r);
                        linear_rgb[3 * idx + 1] = dg * static_cast<float>(ab.g);
                        linear_rgb[3 * idx + 2] = db * static_cast<float>(ab.b);
                    } else
#endif
                    {
                        const GBufferPixel& gb = gbuf[idx];
                        if (gb.demodulate) {
                            linear_rgb[3 * idx + 0] = dr * gb.ar;
                            linear_rgb[3 * idx + 1] = dg * gb.ag;
                            linear_rgb[3 * idx + 2] = db * gb.ab;
                        } else {
                            linear_rgb[3 * idx + 0] = dr;
                            linear_rgb[3 * idx + 1] = dg;
                            linear_rgb[3 * idx + 2] = db;
                        }
                    }
                } else {
                    pack_col_scalar(&final_dst_col[idx], dr, dg, db, luma(dr, dg, db));
                }
                if (write_history) {
                    if (glass_temporal && (flgs[idx] & 2u)) {
                        // Keep exact FP32 temporal EMA written in Pass 2 without FP16 round-trip.
                    } else if (!static_safe || !static_safe[idx] || mids[idx] < 0 || mids[idx] >= 100 || (flgs[idx] & 2u)) {
                        nhist[idx].r = dr; nhist[idx].g = dg; nhist[idx].b = db;
                    }
                }
            };

            const size_t row_i = static_cast<size_t>(y) * w;
            const bool inner_y = (y >= step && y + step < h);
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
                if (mid < 0 || (flg & 2u)) {
                    if constexpr (FuseRemod) {
                        if (glass_temporal && (flg & 2u)) {
                            const HistoryPixel& nh = nhist[i];
                            const GBufferPixel& gb = gbuf[i];
                            if (gb.demodulate) {
                                linear_rgb[3 * i + 0] = nh.r * gb.ar;
                                linear_rgb[3 * i + 1] = nh.g * gb.ag;
                                linear_rgb[3 * i + 2] = nh.b * gb.ab;
                            } else {
                                linear_rgb[3 * i + 0] = nh.r;
                                linear_rgb[3 * i + 1] = nh.g;
                                linear_rgb[3 * i + 2] = nh.b;
                            }
                            if constexpr (WriteVar) final_dst_var[i] = hv_mid[x];
                            continue;
                        }
                    }
                    const AtrousColor cc = unpack_col_scalar(hc_mid[x]);
                    store_pixel(i, cc.r, cc.g, cc.b);
                    if constexpr (WriteVar) final_dst_var[i] = hv_mid[x];
                    continue;
                }
                const bool is_flat = (mid < 32) && (((flat_mask >> mid) & 1u) != 0u);
#ifdef ACG_SVGF_NEON
                if constexpr (Radius == 1) {
                    if (inner_y && x + 3 < w) {
                        std::uint32_t f4;
                        std::memcpy(&f4, flgs + i, sizeof(f4));
                        if ((f4 & 0x02020202u) == 0u) {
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
                                const float32x4_t inv_l_v = vld1q_f32(svars + i);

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
                                            const float32x4x3_t out3 = {{dr, dg, db}};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        } else {
                                            const float16x4x4_t alb4 = vld4_f16(&alb16[i].r);
                                            const float32x4x3_t out3 = {{
                                                vmulq_f32(dr, vcvt_f32_f16(alb4.val[0])),
                                                vmulq_f32(dg, vcvt_f32_f16(alb4.val[1])),
                                                vmulq_f32(db, vcvt_f32_f16(alb4.val[2]))
                                            }};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        }
                                    } else
#endif
                                    {
                                        if (d4 == 0x01010101u) {
                                            const float32x4_t ar_v = {gbuf[i].ar, gbuf[i + 1].ar, gbuf[i + 2].ar, gbuf[i + 3].ar};
                                            const float32x4_t ag_v = {gbuf[i].ag, gbuf[i + 1].ag, gbuf[i + 2].ag, gbuf[i + 3].ag};
                                            const float32x4_t ab_v = {gbuf[i].ab, gbuf[i + 1].ab, gbuf[i + 2].ab, gbuf[i + 3].ab};
                                            const float32x4x3_t out3 = {{vmulq_f32(dr, ar_v), vmulq_f32(dg, ag_v), vmulq_f32(db, ab_v)}};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        } else if (d4 == 0u) {
                                            const float32x4x3_t out3 = {{dr, dg, db}};
                                            vst3q_f32(linear_rgb + 3 * i, out3);
                                        } else {
                                            alignas(16) float ar[4], ag[4], ab[4];
                                            vst1q_f32(ar, dr); vst1q_f32(ag, dg); vst1q_f32(ab, db);
                                            for (int k = 0; k < 4; ++k) {
                                                const GBufferPixel& gb = gbuf[i + k];
                                                if (gb.demodulate) {
                                                    linear_rgb[3 * (i + k) + 0] = ar[k] * gb.ar;
                                                    linear_rgb[3 * (i + k) + 1] = ag[k] * gb.ag;
                                                    linear_rgb[3 * (i + k) + 2] = ab[k] * gb.ab;
                                                } else {
                                                    linear_rgb[3 * (i + k) + 0] = ar[k];
                                                    linear_rgb[3 * (i + k) + 1] = ag[k];
                                                    linear_rgb[3 * (i + k) + 2] = ab[k];
                                                }
                                            }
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
                                        skip_all_hist = (s4h != 0u) &&
                                            (static_safe[i + 0] != 0u && static_safe[i + 1] != 0u &&
                                             static_safe[i + 2] != 0u && static_safe[i + 3] != 0u);
                                    }
                                    if (!skip_all_hist) {
                                        alignas(16) float ar[4], ag[4], ab[4];
                                        vst1q_f32(ar, dr); vst1q_f32(ag, dg); vst1q_f32(ab, db);
                                        if (s4h == 0u) {
                                            for (int k = 0; k < 4; ++k) {
                                                nhist[i + k].r = ar[k]; nhist[i + k].g = ag[k]; nhist[i + k].b = ab[k];
                                            }
                                        } else {
                                            for (int k = 0; k < 4; ++k) {
                                                if (!static_safe[i + k]) {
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
                const float inv_phi_l = svars[i] * 0.6931471805599453f;
                float sum_r = w0 * cc.r, sum_g = w0 * cc.g, sum_b = w0 * cc.b;
                float sum_v = WriteVar ? ((w0 * w0) * hv_mid[x]) : 0.f;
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
                store_pixel(i, sum_r * inv_w, sum_g * inv_w, sum_b * inv_w);
                if constexpr (WriteVar) final_dst_var[i] = sum_v * (inv_w * inv_w);
            }
        };

#if defined(_OPENMP) && !defined(__CUDACC__)
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
#else
        const int tid = 0;
        const int nthreads = 1;
#endif
        const int rad_step = Radius * step;
        const int ring_rows = 2 * rad_step + 1;
        const bool use_ring = (ring_rows <= kMaxSepRingRows) && (nthreads <= sep_ring_threads_) && (w > 0 && h > 0);
        if (use_ring) {
            const int y0 = (h * tid) / nthreads;
            const int y1 = (h * (tid + 1)) / nthreads;
            if (y0 < y1) {
                ColT* const ring_col = sep_ring_col_ptr<UseFp16>() + static_cast<size_t>(tid) * sep_col_t_stride_;
                float* const ring_var = WriteVar ? (sep_ring_var_.data() + static_cast<size_t>(tid) * sep_var_t_stride_) : nullptr;
                const size_t col_rs = sep_col_row_stride_;
                const size_t var_rs = sep_var_row_stride_;
                auto h_col_ring = [&](int ny) -> const ColT* {
                    return ring_col + static_cast<size_t>(ny % ring_rows) * col_rs;
                };
                auto h_var_ring = [&](int ny) -> const float* {
                    return ring_var + static_cast<size_t>(ny % ring_rows) * var_rs;
                };
                const int prime_lo = std::max(0, y0 - rad_step);
                const int prime_hi = std::min(h - 1, y0 + rad_step - 1);
                for (int hy = prime_lo; hy <= prime_hi; ++hy) {
                    const size_t slot = static_cast<size_t>(hy % ring_rows);
                    run_h_row(hy, ring_col + slot * col_rs, WriteVar ? (ring_var + slot * var_rs) : nullptr);
                }
                for (int y = y0; y < y1; ++y) {
                    const int new_hy = y + rad_step;
                    if (new_hy < h) {
                        const size_t slot = static_cast<size_t>(new_hy % ring_rows);
                        run_h_row(new_hy, ring_col + slot * col_rs, WriteVar ? (ring_var + slot * var_rs) : nullptr);
                    }
                    run_v_row(y, h_col_ring, h_var_ring, dst_col, dst_var);
                }
            }
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp barrier
#endif
            return true;
        }

        // 2-pass global H -> V fallback for large steps (ring_rows > kMaxSepRingRows).
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(static)
#endif
        for (int hy = 0; hy < h; ++hy) {
            const size_t off = static_cast<size_t>(hy) * w;
            run_h_row(hy, dst_col + off, WriteVar ? (dst_var + off) : nullptr);
        }
        auto h_col_global = [&](int ny) -> const ColT* {
            return dst_col + static_cast<size_t>(ny) * w;
        };
        auto h_var_global = [&](int ny) -> const float* {
            return dst_var + static_cast<size_t>(ny) * w;
        };
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            run_v_row(y, h_col_global, h_var_global, src_col, src_var);
        }
        return false;
    }

    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    std::uint32_t prev_flat_mask_ = 0u;
    float prev_flat_z_[32]{}, prev_flat_nx_[32]{}, prev_flat_ny_[32]{}, prev_flat_nz_[32]{};
    std::vector<AtrousGeom> geom_, prev_geom_;
    std::vector<std::int16_t> mesh_id_, prev_mesh_id_;
    std::vector<HistoryPixel> prev_hist_, next_hist_;
    std::vector<AtrousColor> irrad_, ping_col_, pong_col_;
    std::vector<std::uint8_t> flags_;
    std::vector<float> grad_z_, ping_var_, pong_var_, smooth_var_;
    std::vector<int> row_p3_min_, row_p3_max_;
#ifdef ACG_SVGF_HAS_FP16
    std::vector<AtrousColor16> ping_col16_, pong_col16_;
    std::vector<Albedo16> albedo16_;
    std::vector<AtrousColor16> sep_ring_col16_;
#endif
    std::vector<AtrousColor> sep_ring_col_;
    std::vector<float> sep_ring_var_;
    size_t sep_col_row_stride_ = 0, sep_var_row_stride_ = 0;
    size_t sep_col_t_stride_ = 0, sep_var_t_stride_ = 0;
    int sep_ring_threads_ = 0;
};

} // namespace acg_svgf

#endif // ACG_SVGF_H_INCLUDED

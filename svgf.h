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

struct alignas(16) AtrousGeom {
    float nx, ny, nz, depth;
};

struct Stats {
    double accept_rate = 0.0;
    double clamp_rate = 0.0;
    int a_trous_levels = 4;
    int kernel_size = 5;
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
        accum_.resize(n);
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

    // Filter one frame in place: `linear_rgb` holds raw linear HDR RGB (length 3*w*h) on entry
    // and receives reconstructed linear HDR RGB (remodulated) on exit.
    // `ball_dx[16]`, `ball_dy[16]` are per-ball screen-space motion (curr_px - prev_px).
    // `kernel_size` is 5 (default 5x5 B3-spline) or 3 (compact 3x3 tent).
    Stats process(float* linear_rgb, const GBufferPixel* gbuf,
                  const float ball_dx[16], const float ball_dy[16],
                  int mode, int levels = 4, int kernel_size = 5) {
        Stats stats{};
        stats.a_trous_levels = levels;
        stats.kernel_size = (kernel_size == 3) ? 3 : 5;
        const int w = w_, h = h_;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);

        // Shared state across all passes inside a single OpenMP parallel region.
        std::uint32_t g_seen = 0u, g_invalid = 0u;
        float g_z[32]{}, g_nx[32]{}, g_ny[32]{}, g_nz[32]{};
        std::uint32_t flat_mask = 0u;
        std::uint32_t fast_reproj_mask = 0u;
        std::uint64_t accepted = 0, clamped = 0, short_hist = 0;
        const bool clamp_history = (mode >= 2);
        const bool compact_3x3 = (stats.kernel_size == 3);

        const std::int16_t* const mids_all = mesh_id_.data();
        const AtrousColor* const irrad_all = irrad_.data();
        const std::int16_t* const prev_mids = prev_mesh_id_.data();
        const AtrousGeom* const prev_geoms = prev_geom_.data();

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
                    }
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
                    const float r = std::isfinite(linear_rgb[3 * i + 0]) ? std::max(0.f, linear_rgb[3 * i + 0]) : 0.f;
                    const float gr = std::isfinite(linear_rgb[3 * i + 1]) ? std::max(0.f, linear_rgb[3 * i + 1]) : 0.f;
                    const float b = std::isfinite(linear_rgb[3 * i + 2]) ? std::max(0.f, linear_rgb[3 * i + 2]) : 0.f;
                    float ir = r, ig = gr, ib = b;
                    if (g.demodulate) {
                        ir = safe_div(r, g.ar);
                        ig = safe_div(gr, g.ag);
                        ib = safe_div(b, g.ab);
                    }
                    irrad_[i] = {ir, ig, ib, luma(ir, ig, ib)};
                    geom_[i] = {g.nx, g.ny, g.nz, g.depth};
                    mesh_id_[i] = g.mesh_id;
                    flags_[i] = static_cast<std::uint8_t>((g.demodulate ? 1u : 0u) | (g.is_glass ? 2u : 0u));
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
                    if (inner_y && has_prev_ && clamp_history && x > 0 && x + 7 < w &&
                        mid >= 0 && mid < 32 && (((fast_reproj_mask >> mid) & 1u) != 0u)) {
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

                                    float32x4_t pr4 = {h0.r, h1.r, h2.r, h3.r};
                                    float32x4_t pg4 = {h0.g, h1.g, h2.g, h3.g};
                                    float32x4_t pb4 = {h0.b, h1.b, h2.b, h3.b};
                                    float32x4_t pm1 = {h0.m1, h1.m1, h2.m1, h3.m1};
                                    float32x4_t pm2 = {h0.m2, h1.m2, h2.m2, h3.m2};
                                    const float32x4_t plen = {h0.history_len, h1.history_len, h2.history_len, h3.history_len};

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

                                    const float32x4x4_t pcol = {{or4, og4, ob4, olum}};
                                    vst4q_f32(&ping_col_[i].r, pcol);
                                    vst1q_f32(&ping_var_[i], ovar);

                                    alignas(16) float ar[4], ag[4], ab[4], am1[4], am2[4], alen[4];
                                    vst1q_f32(ar, or4); vst1q_f32(ag, og4); vst1q_f32(ab, ob4);
                                    vst1q_f32(am1, om1); vst1q_f32(am2, om2); vst1q_f32(alen, new_len);
                                    for (int k = 0; k < 4; ++k) {
                                        accum_[i + k] = {ar[k], ag[k], ab[k], am1[k], am2[k], alen[k]};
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
                    if (valid_hist) {
                        ++l_acc;
                        float hist_cap = 32.f;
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
                                const float32x4_t sig = vmulq_n_f32(vsqrtq_f32(var), 1.5f);
                                const float32x4_t pv = {pr, pg, pb, 0.f};
                                const float32x4_t cl = vminnmq_f32(vmaxnmq_f32(pv, vsubq_f32(mean, sig)), vaddq_f32(mean, sig));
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
                                constexpr float gamma = 1.5f;
                                const float cr_cl = std::clamp(pr, mr - gamma * vr, mr + gamma * vr);
                                const float cg_cl = std::clamp(pg, mg - gamma * vg, mg + gamma * vg);
                                const float cb_cl = std::clamp(pb, mb - gamma * vb, mb + gamma * vb);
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
                                    constexpr float gamma = 1.5f;
                                    const float cr_cl = std::clamp(pr, mr - gamma * vr, mr + gamma * vr);
                                    const float cg_cl = std::clamp(pg, mg - gamma * vg, mg + gamma * vg);
                                    const float cb_cl = std::clamp(pb, mb - gamma * vb, mb + gamma * vb);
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
                        const float new_len = std::min(plen + 1.f, hist_cap);
                        const float alpha = std::max(0.20f, 1.f / new_len);
                        out.r = (1.f - alpha) * pr + alpha * cr;
                        out.g = (1.f - alpha) * pg + alpha * cg;
                        out.b = (1.f - alpha) * pb + alpha * cb;
                        out.m1 = (1.f - alpha) * pm1 + alpha * clum;
                        out.m2 = (1.f - alpha) * pm2 + alpha * clum * clum;
                        out.history_len = new_len;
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
                    accum_[i] = out;
                    ping_col_[i] = {out.r, out.g, out.b, luma(out.r, out.g, out.b)};
                    ping_var_[i] = std::max(0.f, out.m2 - out.m1 * out.m1);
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
                const HistoryPixel* const acc_all = accum_.data();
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
                            ping_col_[i] = {rr, rg, rb, luma(rr, rg, rb)};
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
                            ping_col_[i] = {rr, rg, rb, luma(rr, rg, rb)};
                        }
                    }
                }
            }

            // 4. Multi-level variance-guided a-trous wavelet filter (Schied 2017 Sec. 4.3),
            //    with Pass 5 albedo remodulation fused directly into the final level (lvl == levels - 1).
            static constexpr float g_var[3] = {1.f / 4.f, 1.f / 8.f, 1.f / 16.f};
            AtrousColor* src_col = ping_col_.data();
            AtrousColor* dst_col = pong_col_.data();
            float* src_var = ping_var_.data();
            float* dst_var = pong_var_.data();
            const std::uint8_t* const flgs_all = flags_.data();

            for (int lvl = 0; lvl < levels; ++lvl) {
                const int step = 1 << lvl;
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
                                    vst1q_f32(smooth_var_.data() + i, res);
                                    x += 3;
                                    continue;
                                }
                            }
#endif
                            const float* const v0 = src_var + i - w;
                            const float* const v1 = src_var + i;
                            const float* const v2 = src_var + i + w;
                            smooth_var_[i] = 0.25f * v1[0] +
                                             0.125f * (v0[0] + v1[-1] + v1[1] + v2[0]) +
                                             0.0625f * (v0[-1] + v0[1] + v2[-1] + v2[1]);
                            continue;
                        }
                        const std::int16_t mid = mids_all[i];
                        if (mid < 0 || (flg & 2u)) {
                            smooth_var_[i] = src_var[i];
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
                        smooth_var_[i] = vw > 0.f ? fv / vw : src_var[i];
                    }
                }

                const bool write_hist = (lvl == 0);
                const bool write_var = (lvl + 1 < levels);
                if (compact_3x3) {
                    if (write_var) {
                        run_atrous_level_omp<1, true, false>(src_col, dst_col, src_var, dst_var, step, write_hist,
                                                             flat_mask, linear_rgb, gbuf);
                    } else {
                        run_atrous_level_omp<1, false, true>(src_col, dst_col, src_var, dst_var, step, write_hist,
                                                             flat_mask, linear_rgb, gbuf);
                    }
                } else {
                    if (write_var) {
                        run_atrous_level_omp<2, true, false>(src_col, dst_col, src_var, dst_var, step, write_hist,
                                                             flat_mask, linear_rgb, gbuf);
                    } else {
                        run_atrous_level_omp<2, false, true>(src_col, dst_col, src_var, dst_var, step, write_hist,
                                                             flat_mask, linear_rgb, gbuf);
                    }
                }
                std::swap(src_col, dst_col);
                std::swap(src_var, dst_var);
            }
            if (levels <= 0) {
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static)
#endif
                for (size_t i = 0; i < n; ++i) {
                    next_hist_[i] = accum_[i];
                    const GBufferPixel& g = gbuf[i];
                    const AtrousColor& c = src_col[i];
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
    template<int Radius, bool WriteVar, bool FuseRemod>
    void run_atrous_level_omp(const AtrousColor* src_col, AtrousColor* dst_col,
                              const float* src_var, float* dst_var,
                              int step, bool write_history, std::uint32_t flat_mask,
                              float* linear_rgb, const GBufferPixel* gbuf) {
        static_assert(Radius == 1 || Radius == 2);
        constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                                 Radius == 1 ? 0.25f : 1.f / 4.f,
                                 Radius == 1 ? 0.f : 1.f / 16.f};
        constexpr float w0 = k1[0] * k1[0];
        const int w = w_, h = h_;
        const size_t sw = static_cast<size_t>(step) * static_cast<size_t>(w);
        const std::int16_t* const mids = mesh_id_.data();
        const std::uint8_t* const flgs = flags_.data();
        const AtrousGeom* const geoms = geom_.data();
        const float* const gzs = grad_z_.data();
        const float* const svars = smooth_var_.data();
        const HistoryPixel* const acc = accum_.data();
        HistoryPixel* const nhist = next_hist_.data();

        auto store_pixel = [&](size_t idx, float dr, float dg, float db) {
            if constexpr (FuseRemod) {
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
            } else {
                dst_col[idx] = {dr, dg, db, luma(dr, dg, db)};
            }
            if (write_history) {
                HistoryPixel hp = acc[idx];
                hp.r = dr; hp.g = dg; hp.b = db;
                nhist[idx] = hp;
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
                    const AtrousColor cc = src_col[i];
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

                                const float32x4x4_t cc4 = vld4q_f32(&src_col[i].r);
                                float32x4_t sr = vmulq_n_f32(cc4.val[0], w0);
                                float32x4_t sg = vmulq_n_f32(cc4.val[1], w0);
                                float32x4_t sb = vmulq_n_f32(cc4.val[2], w0);
                                float32x4_t sw_v = vdupq_n_f32(w0);
                                float32x4_t sv_v = zero_v;
                                if constexpr (WriteVar) sv_v = vmulq_n_f32(vld1q_f32(src_var + i), w0 * w0);

                                if (is_flat) {
                                    auto tap4_flat_card = [&](size_t j) {
                                        const float32x4x4_t nc = vld4q_f32(&src_col[j].r);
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
                                        const float32x4x4_t nc = vld4q_f32(&src_col[j].r);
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
                                        const float32x4x4_t nc = vld4q_f32(&src_col[j].r);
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
                                        const float32x4x4_t nc = vld4q_f32(&src_col[j].r);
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
                                } else {
                                    const float32x4_t dlum = vfmaq_n_f32(
                                        vfmaq_n_f32(vmulq_n_f32(dr, 0.2126f), dg, 0.7152f), db, 0.0722f);
                                    const float32x4x4_t out4 = {{dr, dg, db, dlum}};
                                    vst4q_f32(&dst_col[i].r, out4);
                                }
                                if constexpr (WriteVar) {
                                    vst1q_f32(dst_var + i, vmulq_f32(sv_v, vmulq_f32(inv_w, inv_w)));
                                }
                                if (write_history) {
                                    alignas(16) float ar[4], ag[4], ab[4];
                                    vst1q_f32(ar, dr); vst1q_f32(ag, dg); vst1q_f32(ab, db);
                                    for (int k = 0; k < 4; ++k) {
                                        HistoryPixel hp = acc[i + k];
                                        hp.r = ar[k]; hp.g = ag[k]; hp.b = ab[k];
                                        nhist[i + k] = hp;
                                    }
                                }
                                x += 3;
                                continue;
                            }
                        }
                    }
                }
#endif

                const AtrousColor cc = src_col[i];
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
                                    const AtrousColor nc = src_col[ni];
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
                                    const AtrousColor nc = src_col[ni];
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
                            const AtrousColor nc = src_col[ni];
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
                            const AtrousColor nc = src_col[ni];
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

    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    std::uint32_t prev_flat_mask_ = 0u;
    float prev_flat_z_[32]{}, prev_flat_nx_[32]{}, prev_flat_ny_[32]{}, prev_flat_nz_[32]{};
    std::vector<AtrousGeom> geom_, prev_geom_;
    std::vector<std::int16_t> mesh_id_, prev_mesh_id_;
    std::vector<HistoryPixel> prev_hist_, next_hist_, accum_;
    std::vector<AtrousColor> irrad_, ping_col_, pong_col_;
    std::vector<std::uint8_t> flags_;
    std::vector<float> grad_z_, ping_var_, pong_var_, smooth_var_;
    std::vector<int> row_p3_min_, row_p3_max_;
};

} // namespace acg_svgf

#endif // ACG_SVGF_H_INCLUDED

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
            prev_flat_nx_[m] = prev_flat_ny_[m] = prev_flat_nz_[m] = 0.f;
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
                for (int x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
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
                    float gz = 0.f;
                    if (x + 1 < w && gbuf[i + 1].mesh_id == g.mesh_id)
                        gz = std::max(gz, std::fabs(gbuf[i + 1].depth - g.depth));
                    if (x > 0 && gbuf[i - 1].mesh_id == g.mesh_id)
                        gz = std::max(gz, std::fabs(gbuf[i - 1].depth - g.depth));
                    if (y + 1 < h && gbuf[i + w].mesh_id == g.mesh_id)
                        gz = std::max(gz, std::fabs(gbuf[i + w].depth - g.depth));
                    if (y > 0 && gbuf[i - w].mesh_id == g.mesh_id)
                        gz = std::max(gz, std::fabs(gbuf[i - w].depth - g.depth));
                    grad_z_[i] = gz;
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
                    if (g_nx[m] == prev_flat_nx_[m] && g_ny[m] == prev_flat_ny_[m] &&
                        g_nz[m] == prev_flat_nz_[m]) {
                        same_n |= (1u << m);
                    }
                }
                fast_reproj_mask = same_n;
            }

            // 2. Temporal reprojection and moment accumulation.
            std::uint64_t l_acc = 0, l_cl = 0, l_sh = 0;
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp for schedule(static) nowait
#endif
            for (int y = 0; y < h; ++y) {
                const bool inner_y = (y > 0 && y + 1 < h);
                for (int x = 0; x < w; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const GBufferPixel& g = gbuf[i];
                    const AtrousColor cur_ir = irrad_all[i];
                    const float cr = cur_ir.r, cg = cur_ir.g, cb = cur_ir.b, clum = cur_ir.lum;

                    bool valid_hist = false;
                    float pr = 0.f, pg = 0.f, pb = 0.f, pm1 = 0.f, pm2 = 0.f, plen = 0.f;
                    if (has_prev_ && g.mesh_id >= 0 && !g.is_glass) {
                        if (g.mesh_id < 100) {
                            // Static geometry: zero screen-space motion (exact integer pixel lookup).
                            if (prev_mids[i] == g.mesh_id) {
                                const AtrousGeom& pgeom = prev_geoms[i];
                                const bool fast_flat_ok = (g.mesh_id < 32 &&
                                                           ((fast_reproj_mask >> g.mesh_id) & 1u) != 0u &&
                                                           pgeom.depth == g.depth);
                                bool geom_ok = fast_flat_ok;
                                if (!geom_ok) {
                                    const float z_tol = std::max(0.025f, 3.0f * grad_z_[i]);
                                    if (std::fabs(pgeom.depth - g.depth) <= z_tol) {
                                        const float ndot = g.nx * pgeom.nx + g.ny * pgeom.ny + g.nz * pgeom.nz;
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
                            const int slot = g.mesh_id - 100;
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
                            const float z_tol = std::max(0.025f, 3.0f * grad_z_[i]);
                            for (int k = 0; k < 4; ++k) {
                                const int sx = x0 + ox[k], sy = y0 + oy[k];
                                if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                                const size_t si = static_cast<size_t>(sy) * w + sx;
                                if (prev_mids[si] != g.mesh_id) continue;
                                const AtrousGeom& pgeom = prev_geoms[si];
                                if (std::fabs(pgeom.depth - g.depth) > z_tol) continue;
                                const float ndot = g.nx * pgeom.nx + g.ny * pgeom.ny + g.nz * pgeom.nz;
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
                            const std::int16_t mid = g.mesh_id;
                            bool uniform_3x3 = false;
                            if (inner_y && x > 0 && x + 1 < w) {
                                const std::int16_t* const r0 = mids_all + i - w;
                                const std::int16_t* const r1 = mids_all + i;
                                const std::int16_t* const r2 = mids_all + i + w;
                                const int diff = (r0[-1] ^ mid) | (r0[0] ^ mid) | (r0[1] ^ mid) |
                                                 (r1[-1] ^ mid) |                 (r1[1] ^ mid) |
                                                 (r2[-1] ^ mid) | (r2[0] ^ mid) | (r2[1] ^ mid);
                                if (diff == 0) {
                                    uniform_3x3 = true;
                                    const AtrousColor* const c0 = irrad_all + i - w;
                                    const AtrousColor* const c1 = irrad_all + i;
                                    const AtrousColor* const c2 = irrad_all + i + w;
#ifdef ACG_SVGF_NEON
                                    const float32x4_t v0 = vld1q_f32(&c0[-1].r), v1 = vld1q_f32(&c0[0].r), v2 = vld1q_f32(&c0[1].r);
                                    const float32x4_t v3 = vld1q_f32(&c1[-1].r), v4 = vld1q_f32(&c1[0].r), v5 = vld1q_f32(&c1[1].r);
                                    const float32x4_t v6 = vld1q_f32(&c2[-1].r), v7 = vld1q_f32(&c2[0].r), v8 = vld1q_f32(&c2[1].r);
                                    const float32x4_t s1 = vaddq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)),
                                                                     vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(vaddq_f32(v6, v7), v8)));
                                    float32x4_t s2 = vmulq_f32(v0, v0);
                                    s2 = vfmaq_f32(s2, v1, v1); s2 = vfmaq_f32(s2, v2, v2);
                                    s2 = vfmaq_f32(s2, v3, v3); s2 = vfmaq_f32(s2, v4, v4);
                                    s2 = vfmaq_f32(s2, v5, v5); s2 = vfmaq_f32(s2, v6, v6);
                                    s2 = vfmaq_f32(s2, v7, v7); s2 = vfmaq_f32(s2, v8, v8);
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
                                }
                            }
                            if (!uniform_3x3) {
                                float sr = 0.f, sg = 0.f, sb = 0.f;
                                float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                                int cnt = 0;
                                const int y0_n = y > 0 ? y - 1 : 0;
                                const int y1_n = y + 1 < h ? y + 1 : h - 1;
                                const int x0_n = x > 0 ? x - 1 : 0;
                                const int x1_n = x + 1 < w ? x + 1 : w - 1;
                                for (int ny = y0_n; ny <= y1_n; ++ny) {
                                    const size_t row_off = static_cast<size_t>(ny) * w;
                                    for (int nx = x0_n; nx <= x1_n; ++nx) {
                                        const size_t ni = row_off + nx;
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
                    if (out.history_len < 4.f && g.mesh_id >= 0 && !g.is_glass) {
                        flags_[i] |= 4u;
                        ++l_sh;
                    }
                    accum_[i] = out;
                    ping_col_[i] = {out.r, out.g, out.b, luma(out.r, out.g, out.b)};
                    ping_var_[i] = std::max(0.f, out.m2 - out.m1 * out.m1);
                }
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
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static)
#endif
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const size_t i = static_cast<size_t>(y) * w + x;
                        if (!(flags_[i] & 4u)) continue;
                        const HistoryPixel& cur = accum_[i];
                        const std::int16_t mid = mids_all[i];
                        const AtrousGeom& g = geom_[i];
                        const bool is_flat = (mid >= 0 && mid < 32 && (((flat_mask >> mid) & 1u) != 0u));
                        float wsum = 0.f, m1 = 0.f, m2 = 0.f;
                        float sr = 0.f, sg = 0.f, sb = 0.f;
                        const float inv_z_tol = 1.f / std::max(0.02f, 3.0f * grad_z_[i]);
                        const int y0 = y > 0 ? y - 1 : 0;
                        const int y1 = y + 1 < h ? y + 1 : h - 1;
                        const int x0 = x > 0 ? x - 1 : 0;
                        const int x1 = x + 1 < w ? x + 1 : w - 1;
                        for (int ny = y0; ny <= y1; ++ny) {
                            const size_t row_off = static_cast<size_t>(ny) * w;
                            for (int nx = x0; nx <= x1; ++nx) {
                                const size_t ni = row_off + nx;
                                if (mids_all[ni] != mid) continue;
                                float w_ij = 1.f;
                                if (!is_flat) {
                                    const AtrousGeom& ng = geom_[ni];
                                    const float wz = fast_exp_neg(std::fabs(g.depth - ng.depth) * inv_z_tol);
                                    const float wn = pow128(std::max(0.f, g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz));
                                    w_ij = wz * wn;
                                }
                                const HistoryPixel& nh = accum_[ni];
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

            // 4. Multi-level variance-guided a-trous wavelet filter (Schied 2017 Sec. 4.3).
            static constexpr float g_var[3] = {1.f / 4.f, 1.f / 8.f, 1.f / 16.f};
            AtrousColor* src_col = ping_col_.data();
            AtrousColor* dst_col = pong_col_.data();
            float* src_var = ping_var_.data();
            float* dst_var = pong_var_.data();

            for (int lvl = 0; lvl < levels; ++lvl) {
                const int step = 1 << lvl;
                // Pre-filter 3x3 Gaussian variance in one cache-coherent sequential pass.
#if defined(_OPENMP) && !defined(__CUDACC__)
                #pragma omp for schedule(static)
#endif
                for (int y = 0; y < h; ++y) {
                    const bool inner_y = (y > 0 && y + 1 < h);
                    const int y0 = y > 0 ? y - 1 : 0;
                    const int y1 = y + 1 < h ? y + 1 : h - 1;
                    const size_t row_off = static_cast<size_t>(y) * w;
                    for (int x = 0; x < w; ++x) {
                        const size_t i = row_off + x;
                        const std::int16_t mid = mids_all[i];
                        if (mid < 0 || (flags_[i] & 2u)) {
                            smooth_var_[i] = src_var[i];
                            continue;
                        }
                        if (inner_y && x > 0) {
#ifdef ACG_SVGF_NEON
                            if (x + 4 < w && ((flags_[i] | flags_[i + 1] | flags_[i + 2] | flags_[i + 3]) & 2u) == 0u) {
                                const std::uint64_t m4 =
                                    static_cast<std::uint64_t>(static_cast<std::uint16_t>(mid)) * 0x0001000100010001ull;
                                const std::uint32_t m2 = static_cast<std::uint32_t>(m4);
                                auto row_same6 = [&](const std::int16_t* p) -> std::uint64_t {
                                    std::uint64_t a;
                                    std::uint32_t b;
                                    std::memcpy(&a, p, sizeof(a));
                                    std::memcpy(&b, p + 4, sizeof(b));
                                    return (a ^ m4) | static_cast<std::uint64_t>(b ^ m2);
                                };
                                if ((row_same6(mids_all + i - w - 1) |
                                     row_same6(mids_all + i - 1) |
                                     row_same6(mids_all + i + w - 1)) == 0ull) {
                                    const float* const v0 = src_var + i - w;
                                    const float* const v1 = src_var + i;
                                    const float* const v2 = src_var + i + w;
                                    const float32x4_t c0 = vld1q_f32(v0 - 1), c1 = vld1q_f32(v0), c2 = vld1q_f32(v0 + 1);
                                    const float32x4_t m0 = vld1q_f32(v1 - 1), m1 = vld1q_f32(v1), m2v = vld1q_f32(v1 + 1);
                                    const float32x4_t b0 = vld1q_f32(v2 - 1), b1 = vld1q_f32(v2), b2 = vld1q_f32(v2 + 1);
                                    const float32x4_t card = vaddq_f32(vaddq_f32(c1, b1), vaddq_f32(m0, m2v));
                                    const float32x4_t diag = vaddq_f32(vaddq_f32(c0, c2), vaddq_f32(b0, b2));
                                    float32x4_t res = vmulq_n_f32(m1, 0.25f);
                                    res = vfmaq_n_f32(res, card, 0.125f);
                                    res = vfmaq_n_f32(res, diag, 0.0625f);
                                    vst1q_f32(smooth_var_.data() + i, res);
                                    x += 3;
                                    continue;
                                }
                            }
#endif
                            if (x + 1 < w) {
                                const std::int16_t* const r0 = mids_all + i - w;
                                const std::int16_t* const r1 = mids_all + i;
                                const std::int16_t* const r2 = mids_all + i + w;
                                const int diff = (r0[-1] ^ mid) | (r0[0] ^ mid) | (r0[1] ^ mid) |
                                                 (r1[-1] ^ mid) |                 (r1[1] ^ mid) |
                                                 (r2[-1] ^ mid) | (r2[0] ^ mid) | (r2[1] ^ mid);
                                if (diff == 0) {
                                    const float* const v0 = src_var + i - w;
                                    const float* const v1 = src_var + i;
                                    const float* const v2 = src_var + i + w;
                                    smooth_var_[i] = 0.25f * v1[0] +
                                                     0.125f * (v0[0] + v1[-1] + v1[1] + v2[0]) +
                                                     0.0625f * (v0[-1] + v0[1] + v2[-1] + v2[1]);
                                    continue;
                                }
                            }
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
                        run_atrous_level_omp<1, true>(src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask);
                    } else {
                        run_atrous_level_omp<1, false>(src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask);
                    }
                } else {
                    if (write_var) {
                        run_atrous_level_omp<2, true>(src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask);
                    } else {
                        run_atrous_level_omp<2, false>(src_col, dst_col, src_var, dst_var, step, write_hist, flat_mask);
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
                }
            }

            // 5. Remodulate by albedo back into `linear_rgb`.
#if defined(_OPENMP) && !defined(__CUDACC__)
            #pragma omp for schedule(static)
#endif
            for (size_t i = 0; i < n; ++i) {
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

        stats.accept_rate = n ? double(accepted) / double(n) : 0.0;
        stats.clamp_rate = accepted ? double(clamped) / double(accepted) : 0.0;

        // Save history & geometry/mesh tables for next frame via O(1) pointer swap (zero 29.5 MB copy).
        prev_geom_.swap(geom_);
        prev_mesh_id_.swap(mesh_id_);
        prev_hist_.swap(next_hist_);
        has_prev_ = true;
        prev_flat_mask_ = flat_mask;
        for (int m = 0; m < 32; ++m) {
            prev_flat_nx_[m] = g_nx[m];
            prev_flat_ny_[m] = g_ny[m];
            prev_flat_nz_[m] = g_nz[m];
        }
        return stats;
    }

private:
    template<int Radius, bool WriteVar>
    void run_atrous_level_omp(const AtrousColor* src_col, AtrousColor* dst_col,
                              const float* src_var, float* dst_var,
                              int step, bool write_history, std::uint32_t flat_mask) {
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

#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            const size_t row_i = static_cast<size_t>(y) * w;
            const bool inner_y = (y >= step && y + step < h);
            for (int x = 0; x < w; ++x) {
                const size_t i = row_i + x;
                const std::int16_t mid = mids[i];
                const AtrousColor cc = src_col[i];
                if (mid < 0 || (flgs[i] & 2u)) {
                    dst_col[i] = cc;
                    if constexpr (WriteVar) dst_var[i] = src_var[i];
                    if (write_history) {
                        HistoryPixel hp = acc[i];
                        hp.r = cc.r; hp.g = cc.g; hp.b = cc.b;
                        nhist[i] = hp;
                    }
                    continue;
                }
                const float sigma_l = 4.0f * std::sqrt(std::max(0.f, svars[i])) + 1.e-4f;
                const float inv_phi_l = ((flgs[i] & 1u) ? 1.f : 2.f) / sigma_l;
                const bool is_flat = (mid < 32) && (((flat_mask >> mid) & 1u) != 0u);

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
#ifdef ACG_SVGF_NEON
                                const float32x4_t c_col = vld1q_f32(&cc.r);
                                const float32x4_t c0 = vld1q_f32(&src_col[i_l].r);
                                const float32x4_t c1 = vld1q_f32(&src_col[i_r].r);
                                const float32x4_t c2 = vld1q_f32(&src_col[i_u].r);
                                const float32x4_t c3 = vld1q_f32(&src_col[i_d].r);
                                const float32x4_t clum_v = vdupq_n_f32(cc.lum);
                                const float32x4_t inv_l_v = vdupq_n_f32(inv_phi_l);
                                const float32x4_t nlum_c = {src_col[i_l].lum, src_col[i_r].lum,
                                                            src_col[i_u].lum, src_col[i_d].lum};
                                const float32x4_t wc = vmulq_n_f32(
                                    fast_exp_neg4(vmulq_f32(vabdq_f32(clum_v, nlum_c), inv_l_v)), 0.125f);
                                const float32x4_t d0 = vld1q_f32(&src_col[i_ul].r);
                                const float32x4_t d1 = vld1q_f32(&src_col[i_ur].r);
                                const float32x4_t d2 = vld1q_f32(&src_col[i_dl].r);
                                const float32x4_t d3 = vld1q_f32(&src_col[i_dr].r);
                                const float32x4_t nlum_d = {src_col[i_ul].lum, src_col[i_ur].lum,
                                                            src_col[i_dl].lum, src_col[i_dr].lum};
                                const float32x4_t wd = vmulq_n_f32(
                                    fast_exp_neg4(vmulq_f32(vabdq_f32(clum_v, nlum_d), inv_l_v)), 0.0625f);

                                float32x4_t acc_col = vmulq_n_f32(c_col, w0);
                                acc_col = vfmaq_laneq_f32(acc_col, c0, wc, 0);
                                acc_col = vfmaq_laneq_f32(acc_col, c1, wc, 1);
                                acc_col = vfmaq_laneq_f32(acc_col, c2, wc, 2);
                                acc_col = vfmaq_laneq_f32(acc_col, c3, wc, 3);
                                acc_col = vfmaq_laneq_f32(acc_col, d0, wd, 0);
                                acc_col = vfmaq_laneq_f32(acc_col, d1, wd, 1);
                                acc_col = vfmaq_laneq_f32(acc_col, d2, wd, 2);
                                acc_col = vfmaq_laneq_f32(acc_col, d3, wd, 3);

                                if constexpr (WriteVar) {
                                    const float32x4_t vc = {src_var[i_l], src_var[i_r], src_var[i_u], src_var[i_d]};
                                    const float32x4_t vd = {src_var[i_ul], src_var[i_ur], src_var[i_dl], src_var[i_dr]};
                                    const float32x4_t sv_v = vfmaq_f32(vmulq_f32(vmulq_f32(wc, wc), vc),
                                                                       vmulq_f32(wd, wd), vd);
                                    sum_v += vaddvq_f32(sv_v);
                                }
                                sum_w += vaddvq_f32(vaddq_f32(wc, wd));
                                const float inv_w = 1.f / sum_w;
                                const float dr = vgetq_lane_f32(acc_col, 0) * inv_w;
                                const float dg = vgetq_lane_f32(acc_col, 1) * inv_w;
                                const float db = vgetq_lane_f32(acc_col, 2) * inv_w;
                                dst_col[i] = {dr, dg, db, luma(dr, dg, db)};
                                if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
                                if (write_history) {
                                    HistoryPixel hp = acc[i];
                                    hp.r = dr; hp.g = dg; hp.b = db;
                                    nhist[i] = hp;
                                }
                                continue;
#else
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
#endif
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
                            const float dr = sum_r * inv_w, dg = sum_g * inv_w, db = sum_b * inv_w;
                            dst_col[i] = {dr, dg, db, luma(dr, dg, db)};
                            if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
                            if (write_history) {
                                HistoryPixel hp = acc[i];
                                hp.r = dr; hp.g = dg; hp.b = db;
                                nhist[i] = hp;
                            }
                            continue;
                        }
#ifdef ACG_SVGF_NEON
                        else if (mdiff == 0) {
                            // 4-wide NEON general 3x3 a-trous for interior uniform-mesh surfaces
                            // (rails, cushions, balls): zero bounds checks, SIMD normal+depth+luma weights.
                            const float gz = gzs[i];
                            const AtrousGeom g = geoms[i];
                            const float inv_z1 = 1.f / (gz * float(step) + 1.e-4f);
                            const float inv_z2 = 1.f / (gz * float(2 * step) + 1.e-4f);
                            const float32x4_t gnx_v = vdupq_n_f32(g.nx);
                            const float32x4_t gny_v = vdupq_n_f32(g.ny);
                            const float32x4_t gnz_v = vdupq_n_f32(g.nz);
                            const float32x4_t gd_v = vdupq_n_f32(g.depth);
                            const float32x4_t clum_v = vdupq_n_f32(cc.lum);
                            const float32x4_t inv_l_v = vdupq_n_f32(inv_phi_l);
                            const float32x4_t thresh_n = vdupq_n_f32(0.80f);
                            const float32x4_t zero_v = vdupq_n_f32(0.f);

                            auto eval4 = [&](size_t j0, size_t j1, size_t j2, size_t j3,
                                             float kw, float inv_zd,
                                             float32x4_t& o0, float32x4_t& o1,
                                             float32x4_t& o2, float32x4_t& o3) -> float32x4_t {
                                const float32x4_t g0 = vld1q_f32(&geoms[j0].nx);
                                const float32x4_t g1 = vld1q_f32(&geoms[j1].nx);
                                const float32x4_t g2 = vld1q_f32(&geoms[j2].nx);
                                const float32x4_t g3 = vld1q_f32(&geoms[j3].nx);
                                const float32x4_t t0 = vtrn1q_f32(g0, g1);
                                const float32x4_t t1 = vtrn2q_f32(g0, g1);
                                const float32x4_t t2 = vtrn1q_f32(g2, g3);
                                const float32x4_t t3 = vtrn2q_f32(g2, g3);
                                const float32x4_t ngx = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
                                const float32x4_t ngy = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
                                const float32x4_t ngz = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
                                const float32x4_t ngd = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
                                const float32x4_t ndot = vfmaq_f32(vfmaq_f32(vmulq_f32(gnx_v, ngx), gny_v, ngy), gnz_v, ngz);
                                const uint32x4_t n_ok = vcgeq_f32(ndot, thresh_n);
                                const float32x4_t wn = vbslq_f32(n_ok, pow128_4(ndot), zero_v);
                                o0 = vld1q_f32(&src_col[j0].r);
                                o1 = vld1q_f32(&src_col[j1].r);
                                o2 = vld1q_f32(&src_col[j2].r);
                                o3 = vld1q_f32(&src_col[j3].r);
                                const float32x4_t nlum = {src_col[j0].lum, src_col[j1].lum,
                                                          src_col[j2].lum, src_col[j3].lum};
                                const float32x4_t expo = vfmaq_f32(
                                    vmulq_n_f32(vabdq_f32(gd_v, ngd), inv_zd),
                                    vabdq_f32(clum_v, nlum), inv_l_v);
                                return vmulq_f32(vmulq_n_f32(wn, kw), fast_exp_neg4(expo));
                            };

                            float32x4_t c0, c1, c2, c3, d0, d1, d2, d3;
                            const float32x4_t wc = eval4(i_l, i_r, i_u, i_d, 0.125f, inv_z1, c0, c1, c2, c3);
                            const float32x4_t wd = eval4(i_ul, i_ur, i_dl, i_dr, 0.0625f, inv_z2, d0, d1, d2, d3);

                            float32x4_t acc_col = vmulq_n_f32(vld1q_f32(&cc.r), w0);
                            acc_col = vfmaq_laneq_f32(acc_col, c0, wc, 0);
                            acc_col = vfmaq_laneq_f32(acc_col, c1, wc, 1);
                            acc_col = vfmaq_laneq_f32(acc_col, c2, wc, 2);
                            acc_col = vfmaq_laneq_f32(acc_col, c3, wc, 3);
                            acc_col = vfmaq_laneq_f32(acc_col, d0, wd, 0);
                            acc_col = vfmaq_laneq_f32(acc_col, d1, wd, 1);
                            acc_col = vfmaq_laneq_f32(acc_col, d2, wd, 2);
                            acc_col = vfmaq_laneq_f32(acc_col, d3, wd, 3);

                            if constexpr (WriteVar) {
                                const float32x4_t vc = {src_var[i_l], src_var[i_r], src_var[i_u], src_var[i_d]};
                                const float32x4_t vd = {src_var[i_ul], src_var[i_ur], src_var[i_dl], src_var[i_dr]};
                                const float32x4_t sv_v = vfmaq_f32(vmulq_f32(vmulq_f32(wc, wc), vc),
                                                                   vmulq_f32(wd, wd), vd);
                                sum_v += vaddvq_f32(sv_v);
                            }
                            sum_w += vaddvq_f32(vaddq_f32(wc, wd));
                            const float inv_w = 1.f / sum_w;
                            const float dr = vgetq_lane_f32(acc_col, 0) * inv_w;
                            const float dg = vgetq_lane_f32(acc_col, 1) * inv_w;
                            const float db = vgetq_lane_f32(acc_col, 2) * inv_w;
                            dst_col[i] = {dr, dg, db, luma(dr, dg, db)};
                            if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
                            if (write_history) {
                                HistoryPixel hp = acc[i];
                                hp.r = dr; hp.g = dg; hp.b = db;
                                nhist[i] = hp;
                            }
                            continue;
                        }
#endif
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
                    // Fast path for constant-depth constant-normal planes (wn == 1, dz == 0).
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
                const float dr = sum_r * inv_w, dg = sum_g * inv_w, db = sum_b * inv_w;
                dst_col[i] = {dr, dg, db, luma(dr, dg, db)};
                if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
                if (write_history) {
                    HistoryPixel hp = acc[i];
                    hp.r = dr; hp.g = dg; hp.b = db;
                    nhist[i] = hp;
                }
            }
        }
    }

    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    std::uint32_t prev_flat_mask_ = 0u;
    float prev_flat_nx_[32]{}, prev_flat_ny_[32]{}, prev_flat_nz_[32]{};
    std::vector<AtrousGeom> geom_, prev_geom_;
    std::vector<std::int16_t> mesh_id_, prev_mesh_id_;
    std::vector<HistoryPixel> prev_hist_, next_hist_, accum_;
    std::vector<AtrousColor> irrad_, ping_col_, pong_col_;
    std::vector<std::uint8_t> flags_;
    std::vector<float> grad_z_, ping_var_, pong_var_, smooth_var_;
};

} // namespace acg_svgf

#endif // ACG_SVGF_H_INCLUDED

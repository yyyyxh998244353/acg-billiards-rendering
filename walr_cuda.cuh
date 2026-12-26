#ifndef ACG_WALR_CUDA_CUH_INCLUDED
#define ACG_WALR_CUDA_CUH_INCLUDED

#include "launch_map.h"
#include "scene.h"
#include "svgf.h"
#include "svgf_cuda.cuh"

// Zero-extra-VRAM, 0-LSB CPU / ACG_CUDA_EMU / CUDA parity online feature-space
// statistical regression filters (Wave-19):
//
//   1. WALR-Lite (d = 4 / d = 3 Per-Pixel Edge-Aware Weighted Local Linear Ridge
//      Regression + Huber/IRLS outlier suppression):
//      - Centered feature vector at center pixel i (so prediction at i is beta_0):
//          phi_4(j) = [1, (x_j - x_i)/(2s), (y_j - y_i)/(2s),
//                      (E_LED(j) - E_LED(i)) / max(E_LED(i), 0.1f)]
//        where E_LED(p, n) is evaluated analytically on the fly (0 memory fetches,
//        0 rays) via the exact closed-form 4-bar inverse-cubic irradiance matching
//        svgf.h::init_edge_light_wake_eval, reconstructing 3D world (qx, qy, qz)
//        from (x, y, depth) with scene.h's orthographic camera constants.
//      - Toggle include_led_feature = false reduces cleanly to d = 3 ([1, dx, dy])
//        when direct LED illumination was already separated upstream.
//      - In-register scalar FP32 4x4 / 3x3 SPD Cholesky + 3-RHS solve with adaptive
//        relative-trace ridge added strictly to slope diagonals (never to intercept
//        G_00 -> exact 0% DC darkening bias and guaranteed SPD whenever G_00 > 0).
//      - Two-pass dilated execution (step = 1 then step = 3, 5x5 25-tap kernel,
//        skipping step > 1 on static_safe == 0 wakes & ring_tag pixels) reusing
//        SVGF's existing ping/pong GpuWorkingColor<UseFp16> buffers (0 MB VRAM).
//
//   2. Opaque-Ball Roughness-Scaled Reflection-Vector (R-Tangent) d = 3 Local
//      Linear Ridge Micro-Filter (eval_ball_ridge_micro_filter):
//      - Pure ACG_HD drop-in upgrade of gpu_eval_ball_opaque_micro_filter for
//        opaque balls (mid in [100, 115], !is_glass), shared by CPU svgf.h,
//        ACG_CUDA_EMU, and CUDA.
//      - Computes analytical reflection vector R = reflect(-V, N) and branchless
//        Duff et al. 2017 orthonormal tangent frame (T_u, T_v) around R.
//      - Weights 3x3 same-ball taps by roughness-scaled reflection alignment
//        exp(-(1 - dot(R_i, R_j)) / (k * max(alpha^2, 0.002f))) * w_luma
//        (alpha = r_ball^2 matching scene.h GGX) and solves an in-register 3x3
//        SPD ridge system L(q) = a + b_u * dot(R_j - R_i, T_u) + b_v * dot(R_j - R_i, T_v)
//        with safe [min_nb, max_nb] clamping.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math.h>
#include <type_traits>

#ifdef __CUDACC__
#  include <cuda_runtime.h>
#endif

namespace acg_walr {

// ---- Ball roughness lookup table matching ball_finishes.h & scene.h::material_ball ----

// Mean GGX perceptual roughness by pool ball number (0..15) in stage 2.
inline constexpr float kBallRoughnessByNum[16] = {
    0.145f, //  0: Cue ball (enamel varnish)
    0.520f, //  1: Matte pitted ivory porcelain (glass in LHF)
    0.140f, //  2: Polished copper (conductor)
    0.270f, //  3: Brushed steel (conductor)
    0.410f, //  4: Veined lavender marble (varnish)
    0.240f, //  5: Lacquered walnut (varnish)
    0.135f, //  6: Glass ball in stage 2 (ceramic glaze in stage < 2)
    0.740f, //  7: Pebbled burgundy leather (varnish)
    0.145f, //  8: 8-ball (enamel varnish)
    0.120f, //  9: Amber glass ball in stage 2
    0.240f, // 10: Machined blue anodized aluminum (conductor)
    0.310f, // 11: Satin brass (conductor)
    0.180f, // 12: Dimpled cobalt glaze (varnish)
    0.780f, // 13: Rough gray volcanic stone (varnish)
    0.250f, // 14: Polished pale green stone (glass in LHF)
    0.120f, // 15: Polished circumferentially grooved chrome (conductor)
};

// Mean GGX perceptual roughness indexed by G-buffer ball slot (mid - 100 in 0..15)
// under standard sequence layout (scene.h::number_for: 2<->11, 4<->13, 5<->8).
inline constexpr float kBallRoughnessBySlot[16] = {
    0.145f, // slot  0 -> num  0 (Cue)
    0.520f, // slot  1 -> num  1 (Porcelain / LHF glass)
    0.310f, // slot  2 -> num 11 (Satin brass)
    0.270f, // slot  3 -> num  3 (Brushed steel)
    0.780f, // slot  4 -> num 13 (Volcanic stone)
    0.145f, // slot  5 -> num  8 (8-ball)
    0.135f, // slot  6 -> num  6 (Glass)
    0.740f, // slot  7 -> num  7 (Burgundy leather)
    0.240f, // slot  8 -> num  5 (Lacquered walnut)
    0.120f, // slot  9 -> num  9 (Amber glass)
    0.240f, // slot 10 -> num 10 (Blue aluminum)
    0.140f, // slot 11 -> num  2 (Polished copper)
    0.180f, // slot 12 -> num 12 (Cobalt glaze)
    0.410f, // slot 13 -> num  4 (Lavender marble)
    0.250f, // slot 14 -> num 14 (Green stone / LHF glass)
    0.120f, // slot 15 -> num 15 (Grooved chrome)
};

ACG_HD constexpr int ball_number_for_slot(int slot) noexcept {
    switch (slot) {
        case 2:  return 11;
        case 11: return 2;
        case 5:  return 8;
        case 8:  return 5;
        case 4:  return 13;
        case 13: return 4;
        default: return slot;
    }
}

// Switch-encoded scalar lookup compiles to pure immediates on CUDA (0 stack, 0 local-mem).
ACG_HD constexpr float ball_roughness_by_num(int num) noexcept {
    switch (num) {
        case 0:  return 0.145f;
        case 1:  return 0.520f;
        case 2:  return 0.140f;
        case 3:  return 0.270f;
        case 4:  return 0.410f;
        case 5:  return 0.240f;
        case 6:  return 0.135f;
        case 7:  return 0.740f;
        case 8:  return 0.145f;
        case 9:  return 0.120f;
        case 10: return 0.240f;
        case 11: return 0.310f;
        case 12: return 0.180f;
        case 13: return 0.780f;
        case 14: return 0.250f;
        default: return 0.120f;
    }
}

ACG_HD constexpr float ball_roughness_for_slot(int slot, bool from_snapshot = false) noexcept {
    const int s = (slot < 0) ? 0 : ((slot > 15) ? 15 : slot);
    const int num = from_snapshot ? s : ball_number_for_slot(s);
    return ball_roughness_by_num(num);
}

// ---- Analytical world position reconstruction & 4-bar LED irradiance (0 fetches, 0 rays) ----

// Reconstructs exact 3D world point (qx, qy, qz) at pixel center (x+0.5, y+0.5)
// along scene.h::camera_guide(camera_plane(...), stage) at ray parameter `depth`.
ACG_HD inline void reconstruct_world_pos(
    int x, int y, float depth,
    float pitch, float half_w, float half_h,
    int stage,
    float& qx, float& qy, float& qz) noexcept {
    const float rx = (static_cast<float>(x) + 0.5f - half_w) * pitch;
    const float rz = (static_cast<float>(y) + 0.5f - half_h) * pitch;
    qx = rx;
    if (stage == 2) {
        constexpr float kCamY   = acg_scene_detail::camera_height;
        constexpr float kCamSin = acg_scene_detail::camera_sin;
        constexpr float kCamCos = acg_scene_detail::camera_cos;
        constexpr float kInvCos = 1.f / kCamCos;
        constexpr float kZOff   = kCamSin * (kCamY - acg_scene_detail::radius);
        qy = kCamY - kCamCos * depth;
        qz = (rz + kZOff) * kInvCos - kCamSin * depth;
    } else {
        qy = acg_scene_detail::camera_height - depth;
        qz = rz;
    }
}

// Exact closed-form 4-bar inverse-cubic LED irradiance matching the 4-bar sum
// ev.ee[0] + ev.ee[1] + ev.ee[2] + ev.ee[3] of svgf.h::init_edge_light_wake_eval,
// scalarized without any local float[4] array (guaranteed 0 B stack on NVCC).
ACG_HD inline float eval_led_irradiance(
    float qx, float qy, float qz,
    float qnx, float qny, float qnz) noexcept {
    if constexpr (acg_scene_detail::edge_light_gain <= 0.f) {
        (void)qx; (void)qy; (void)qz; (void)qnx; (void)qny; (void)qnz;
        return 0.f;
    } else {
        constexpr float kRailX = acg_scene_detail::rail_x;
        constexpr float kRailZ = acg_scene_detail::rail_z;
        constexpr float kLedge = acg_scene_detail::edge_light_y;
        constexpr float kHalfX = acg_scene_detail::edge_line_half_x;
        constexpr float kHalfZ = acg_scene_detail::edge_line_half_z;
        constexpr float kGain  = acg_scene_detail::edge_light_gain;
        const float dy = kLedge - qy;
        const float L2 = dy * dy;
        const bool flat_up = (qnx == 0.f && qny == 1.f && qnz == 0.f);
        const float gL = (dy > 1e-4f) ? (kGain * dy) : 0.f;
        float sum = 0.f;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int e = 0; e < 4; ++e) {
            const acg_svgf::EdgeLightSegment seg =
                acg_svgf::edge_light_segment(e, kRailX, kRailZ, kHalfX, kHalfZ);
            const float nx = (qx < seg.x0) ? seg.x0 : ((qx > seg.x1) ? seg.x1 : qx);
            const float nz = (qz < seg.z0) ? seg.z0 : ((qz > seg.z1) ? seg.z1 : qz);
            const float dx = nx - qx;
            const float dz = nz - qz;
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
                    ee = (kGain * nd_eff) / (d2 * sqrtf(d2));
                }
            }
            sum += ee;
        }
        return sum;
    }
}

// ---- In-register FP32 SPD Cholesky + 3-RHS solvers (0 stack, 0 arrays) ----

// Solves A * x_c = b_c for 3 symmetric-positive-definite 3x3 systems sharing A
// (lower triangle a00, a10, a11, a20, a21, a22) and returns x_c[0] (the centered
// intercept prediction beta_0) for c in {R, G, B}. Returns false if non-SPD/NaN.
ACG_HD inline bool solve_spd3_3rhs(
    float a00,
    float a10, float a11,
    float a20, float a21, float a22,
    float r0, float r1, float r2,
    float g0, float g1, float g2,
    float b0, float b1, float b2,
    float& out_r, float& out_g, float& out_b) noexcept {
    if (!(a00 > 1.e-12f)) return false;
    const float l00  = sqrtf(a00);
    const float inv0 = 1.f / l00;
    const float l10  = a10 * inv0;
    const float d1   = a11 - l10 * l10;
    if (!(d1 > 1.e-12f)) return false;
    const float l11  = sqrtf(d1);
    const float inv1 = 1.f / l11;
    const float l20  = a20 * inv0;
    const float l21  = (a21 - l20 * l10) * inv1;
    const float d2   = a22 - l20 * l20 - l21 * l21;
    if (!(d2 > 1.e-12f)) return false;
    const float l22  = sqrtf(d2);
    const float inv2 = 1.f / l22;

    auto solve_one = [&](float c0, float c1, float c2) noexcept -> float {
        const float y0 = c0 * inv0;
        const float y1 = (c1 - l10 * y0) * inv1;
        const float y2 = (c2 - l20 * y0 - l21 * y1) * inv2;
        const float x2 = y2 * inv2;
        const float x1 = (y1 - l21 * x2) * inv1;
        return (y0 - l10 * x1 - l20 * x2) * inv0;
    };

    const float sr = solve_one(r0, r1, r2);
    const float sg = solve_one(g0, g1, g2);
    const float sb = solve_one(b0, b1, b2);
    if (!acg_svgf_cuda::gpu_isfinite(sr) ||
        !acg_svgf_cuda::gpu_isfinite(sg) ||
        !acg_svgf_cuda::gpu_isfinite(sb)) {
        return false;
    }
    out_r = sr;
    out_g = sg;
    out_b = sb;
    return true;
}

// Solves A * x_c = b_c for 3 symmetric-positive-definite 4x4 systems sharing A
// (10 lower-triangle scalars) and returns x_c[0] (centered intercept beta_0) for
// c in {R, G, B}. Returns false if non-SPD or non-finite.
ACG_HD inline bool solve_spd4_3rhs(
    float a00,
    float a10, float a11,
    float a20, float a21, float a22,
    float a30, float a31, float a32, float a33,
    float r0, float r1, float r2, float r3,
    float g0, float g1, float g2, float g3,
    float b0, float b1, float b2, float b3,
    float& out_r, float& out_g, float& out_b) noexcept {
    if (!(a00 > 1.e-12f)) return false;
    const float l00  = sqrtf(a00);
    const float inv0 = 1.f / l00;
    const float l10  = a10 * inv0;
    const float d1   = a11 - l10 * l10;
    if (!(d1 > 1.e-12f)) return false;
    const float l11  = sqrtf(d1);
    const float inv1 = 1.f / l11;
    const float l20  = a20 * inv0;
    const float l21  = (a21 - l20 * l10) * inv1;
    const float d2   = a22 - l20 * l20 - l21 * l21;
    if (!(d2 > 1.e-12f)) return false;
    const float l22  = sqrtf(d2);
    const float inv2 = 1.f / l22;
    const float l30  = a30 * inv0;
    const float l31  = (a31 - l30 * l10) * inv1;
    const float l32  = (a32 - l30 * l20 - l31 * l21) * inv2;
    const float d3   = a33 - l30 * l30 - l31 * l31 - l32 * l32;
    if (!(d3 > 1.e-12f)) return false;
    const float l33  = sqrtf(d3);
    const float inv3 = 1.f / l33;

    auto solve_one = [&](float c0, float c1, float c2, float c3) noexcept -> float {
        const float y0 = c0 * inv0;
        const float y1 = (c1 - l10 * y0) * inv1;
        const float y2 = (c2 - l20 * y0 - l21 * y1) * inv2;
        const float y3 = (c3 - l30 * y0 - l31 * y1 - l32 * y2) * inv3;
        const float x3 = y3 * inv3;
        const float x2 = (y2 - l32 * x3) * inv2;
        const float x1 = (y1 - l21 * x2 - l31 * x3) * inv1;
        return (y0 - l10 * x1 - l20 * x2 - l30 * x3) * inv0;
    };

    const float sr = solve_one(r0, r1, r2, r3);
    const float sg = solve_one(g0, g1, g2, g3);
    const float sb = solve_one(b0, b1, b2, b3);
    if (!acg_svgf_cuda::gpu_isfinite(sr) ||
        !acg_svgf_cuda::gpu_isfinite(sg) ||
        !acg_svgf_cuda::gpu_isfinite(sb)) {
        return false;
    }
    out_r = sr;
    out_g = sg;
    out_b = sb;
    return true;
}

// ---- 2. Opaque-Ball Roughness-Scaled R-Tangent d=3 Local Linear Ridge Micro-Filter ----

// Pure ACG_HD drop-in upgrade of gpu_eval_ball_opaque_micro_filter for opaque balls
// (mid in [100, 115], !(flags & 2), 0 < -history_len < 8).
// Uses exact sphere G-buffer normal N, orthographic view vector V, reflection vector
// R = reflect(-V, N) = 2*(N.V)*N - V, and Duff et al. 2017 orthonormal tangent frame
// (T_u, T_v) around R. Weights 3x3 same-ball neighbors by roughness-scaled reflection
// alignment exp(-(1 - dot(R_i, R_j)) / (k_refl * max(alpha^2, 0.002f))) * w_luma
// (where alpha = r_ball^2 matches scene.h GGX) and solves an in-register 3x3 SPD ridge
// regression system in albedo-demodulated space with safe [min_nb, max_nb] clamping.
ACG_HD inline void eval_ball_ridge_micro_filter(
    int x, int y, int w, int h, std::size_t i, std::int16_t mid,
    const acg_svgf::HistoryPixel* nhist,
    const acg_svgf::AtrousGeom* geoms,
    const std::int16_t* mids,
    const std::uint8_t* flgs,
    const acg_svgf::GBufferPixel* gbuf,
    const float* ball_micro_scale,
    float& out_r, float& out_g, float& out_b,
    int stage = 2,
    bool from_snapshot = false,
    float k_refl = 3.0f) noexcept {
    using acg_svgf_cuda::gpu_clamp;
    using acg_svgf_cuda::gpu_fast_exp_neg;
    using acg_svgf_cuda::gpu_iabs;
    using acg_svgf_cuda::gpu_isfinite;
    using acg_svgf_cuda::gpu_luma;
    using acg_svgf_cuda::gpu_max;
    using acg_svgf_cuda::gpu_max0;
    using acg_svgf_cuda::gpu_min;
    using acg_svgf_cuda::gpu_safe_ball_albedo;

    const acg_svgf::HistoryPixel nh = nhist[i];
    out_r = nh.r;
    out_g = nh.g;
    out_b = nh.b;
    if (mid < 100 || mid >= 116 || !gbuf || !geoms || !mids || !flgs) return;
    if ((flgs[i] & 2u) != 0u) return;

    const int slot = static_cast<int>(mid) - 100;
    const float slot_scale = ball_micro_scale ? ball_micro_scale[slot] : 1.f;
    if (!(slot_scale > 0.f)) return;
    const float hlen = -nh.history_len;
    if (!(hlen > 0.f && hlen < 8.f)) return;
    if (!gpu_isfinite(nh.r) || !gpu_isfinite(nh.g) || !gpu_isfinite(nh.b)) return;
    const float taper = (hlen <= 2.f) ? 1.f
        : gpu_clamp((8.f - hlen) * (1.f / 6.f), 0.f, 1.f);
    if (!(taper > 0.01f)) return;

    const acg_svgf::AtrousGeom g = geoms[i];
    const float n2 = g.nx * g.nx + g.ny * g.ny + g.nz * g.nz;
    if (!(n2 > 0.25f) || !gpu_isfinite(n2)) return;

    const acg_svgf::GBufferPixel gb = gbuf[i];
    const bool already_demod = (gb.demodulate != 0u);
    const float ar = already_demod ? 1.f : gpu_safe_ball_albedo(gb.ar);
    const float ag = already_demod ? 1.f : gpu_safe_ball_albedo(gb.ag);
    const float ab = already_demod ? 1.f : gpu_safe_ball_albedo(gb.ab);
    const float cir = nh.r / ar;
    const float cig = nh.g / ag;
    const float cib = nh.b / ab;
    if (!gpu_isfinite(cir) || !gpu_isfinite(cig) || !gpu_isfinite(cib)) return;

    // Orthographic camera view vector V = -ray.d (unit length).
    const float vy = (stage == 2) ? acg_scene_detail::camera_cos : 1.f;
    const float vz = (stage == 2) ? acg_scene_detail::camera_sin : 0.f;

    // Analytical reflection vector R_i = reflect(-V, N_i) = 2*(N_i . V)*N_i - V.
    const float inv_nlen = 1.f / sqrtf(n2);
    const float cnx = g.nx * inv_nlen;
    const float cny = g.ny * inv_nlen;
    const float cnz = g.nz * inv_nlen;
    const float cnv = cny * vy + cnz * vz;
    float rx = 2.f * cnv * cnx;
    float ry = 2.f * cnv * cny - vy;
    float rz = 2.f * cnv * cnz - vz;
    const float rlen2 = rx * rx + ry * ry + rz * rz;
    if (!(rlen2 > 0.25f)) return;
    const float inv_rlen = 1.f / sqrtf(rlen2);
    rx *= inv_rlen;
    ry *= inv_rlen;
    rz *= inv_rlen;

    // Branchless Duff et al. (2017) orthonormal tangent frame (T_u, T_v) around R_i.
    const float sgn = (rz >= 0.f) ? 1.f : -1.f;
    const float onb_a = -1.f / (sgn + rz);
    const float onb_b = rx * ry * onb_a;
    const float tux = 1.f + sgn * rx * rx * onb_a;
    const float tuy = sgn * onb_b;
    const float tuz = -sgn * rx;
    const float tvx = onb_b;
    const float tvy = sgn + ry * ry * onb_a;
    const float tvz = -ry;

    // Per-ball GGX roughness -> reflection alignment bandwidth k * max(alpha^2, 0.002).
    const float r_ball = ball_roughness_for_slot(slot, from_snapshot);
    const float alpha = r_ball * r_ball;
    const float k_eff = (k_refl > 1.e-4f) ? k_refl : 3.0f;
    const float inv_refl_denom = 1.f / (k_eff * gpu_max(alpha * alpha, 0.002f));

    const float clum = gpu_max0(gpu_luma(cir, cig, cib));
    const float raw_lum = already_demod
        ? gpu_max0(gpu_luma(nh.r * gb.ar, nh.g * gb.ag, nh.b * gb.ab))
        : gpu_max0(gpu_luma(nh.r, nh.g, nh.b));
    const float cts = 1.f / (1.f + clum);
    const float ctr = gpu_max0(cir) * cts;
    const float ctg = gpu_max0(cig) * cts;
    const float ctb = gpu_max0(cib) * cts;
    const float sig_eff = 0.22f * slot_scale * (0.65f + 0.35f * taper);
    const float inv_2s2 = 0.5f / gpu_max(1.e-5f, sig_eff * sig_eff);

    // 3x3 SPD normal equations for L(q) = a + b_u * du + b_v * dv centered at R_i.
    // Center pixel has du = dv = 0, w = 1.0f.
    float g00 = 1.f, g10 = 0.f, g11 = 0.f, g20 = 0.f, g21 = 0.f, g22 = 0.f;
    float br0 = cir, br1 = 0.f, br2 = 0.f;
    float bg0 = cig, bg1 = 0.f, bg2 = 0.f;
    float bb0 = cib, bb1 = 0.f, bb2 = 0.f;
    float min_r = gpu_max0(cir), max_r = min_r;
    float min_g = gpu_max0(cig), max_g = min_g;
    float min_b = gpu_max0(cib), max_b = min_b;

    const int y0 = y > 0 ? y - 1 : 0;
    const int y1 = y + 1 < h ? y + 1 : h - 1;
    const int x0 = x > 0 ? x - 1 : 0;
    const int x1 = x + 1 < w ? x + 1 : w - 1;
    const std::size_t sw = static_cast<std::size_t>(w);

    for (int ny = y0; ny <= y1; ++ny) {
        const std::size_t row = static_cast<std::size_t>(ny) * sw;
        const int ady = gpu_iabs(ny - y);
        for (int nx = x0; nx <= x1; ++nx) {
            const int adx = gpu_iabs(nx - x);
            if (adx == 0 && ady == 0) continue;
            const std::size_t ni = row + static_cast<std::size_t>(nx);
            if (mids[ni] != mid || (flgs[ni] & 2u) != 0u) continue;

            const acg_svgf::AtrousGeom ng = geoms[ni];
            const float nn2 = ng.nx * ng.nx + ng.ny * ng.ny + ng.nz * ng.nz;
            if (!(nn2 > 0.25f) || !gpu_isfinite(nn2)) continue;
            const float inv_nn = 1.f / sqrtf(nn2);
            const float nnx = ng.nx * inv_nn;
            const float nny = ng.ny * inv_nn;
            const float nnz = ng.nz * inv_nn;
            const float ndot = cnx * nnx + cny * nny + cnz * nnz;
            if (!(ndot >= 0.50f)) continue;

            const float nnv = nny * vy + nnz * vz;
            const float nrx = 2.f * nnv * nnx;
            const float nry = 2.f * nnv * nny - vy;
            const float nrz = 2.f * nnv * nnz - vz;
            const float rdot = rx * nrx + ry * nry + rz * nrz;
            const float refl_expo = gpu_max0(1.f - rdot) * inv_refl_denom;
            if (!(refl_expo < 14.f)) continue;

            const acg_svgf::HistoryPixel nnh = nhist[ni];
            if (!gpu_isfinite(nnh.r) || !gpu_isfinite(nnh.g) || !gpu_isfinite(nnh.b)) continue;
            const acg_svgf::GBufferPixel ngb = gbuf[ni];
            const bool n_demod = (ngb.demodulate != 0u);
            const float nar = n_demod ? 1.f : gpu_safe_ball_albedo(ngb.ar);
            const float nag = n_demod ? 1.f : gpu_safe_ball_albedo(ngb.ag);
            const float nab = n_demod ? 1.f : gpu_safe_ball_albedo(ngb.ab);
            const float nir = nnh.r / nar;
            const float nig = nnh.g / nag;
            const float nib = nnh.b / nab;
            if (!gpu_isfinite(nir) || !gpu_isfinite(nig) || !gpu_isfinite(nib)) continue;

            const float nlum = gpu_max0(gpu_luma(nir, nig, nib));
            const float nts = 1.f / (1.f + nlum);
            const float ntr = gpu_max0(nir) * nts;
            const float ntg = gpu_max0(nig) * nts;
            const float ntb = gpu_max0(nib) * nts;
            const float dr = ntr - ctr;
            const float dg = ntg - ctg;
            const float db = ntb - ctb;
            const float n_raw_lum = n_demod
                ? gpu_max0(gpu_luma(nnh.r * ngb.ar, nnh.g * ngb.ag, nnh.b * ngb.ab))
                : gpu_max0(gpu_luma(nnh.r, nnh.g, nnh.b));
            const float hi_l = gpu_max(raw_lum, n_raw_lum);
            // Slightly gentler than 0th-order hi_sc because the linear R-tangent slope tracks
            // curved highlight gradients while still rejecting glint-vs-body jumps cleanly.
            const float hi_sc = (hi_l > 0.75f) ? gpu_min(8.f, 1.f + 0.25f * (hi_l - 0.75f)) : 1.f;
            const float luma_expo = (dr * dr + dg * dg + db * db) * inv_2s2 * (hi_sc * hi_sc);
            if (!(luma_expo < 12.f)) continue;

            const float total_expo = refl_expo + luma_expo;
            if (!(total_expo < 16.f)) continue;
            const float ws = ((adx + ady == 1) ? 0.5f : 0.25f) * taper;
            const float wt = ws * gpu_fast_exp_neg(total_expo);
            if (!(wt > 1.e-6f)) continue;

            const float drx = nrx - rx;
            const float dry = nry - ry;
            const float drz = nrz - rz;
            const float du = drx * tux + dry * tuy + drz * tuz;
            const float dv = drx * tvx + dry * tvy + drz * tvz;

            const float w_du = wt * du;
            const float w_dv = wt * dv;
            g00 += wt;
            g10 += w_du;
            g11 += w_du * du;
            g20 += w_dv;
            g21 += w_du * dv;
            g22 += w_dv * dv;

            br0 += wt * nir;   br1 += w_du * nir;   br2 += w_dv * nir;
            bg0 += wt * nig;   bg1 += w_du * nig;   bg2 += w_dv * nig;
            bb0 += wt * nib;   bb1 += w_du * nib;   bb2 += w_dv * nib;

            if (wt > 1.e-3f) {
                const float pr = gpu_max0(nir);
                const float pg = gpu_max0(nig);
                const float pb = gpu_max0(nib);
                min_r = gpu_min(min_r, pr); max_r = gpu_max(max_r, pr);
                min_g = gpu_min(min_g, pg); max_g = gpu_max(max_g, pg);
                min_b = gpu_min(min_b, pb); max_b = gpu_max(max_b, pb);
            }
        }
    }

    if (g00 <= 1.0001f) return;

    // Scale-invariant slope-trace ridge on slopes ONLY (never penalize intercept g00 -> 0% DC bias,
    // invariant to ball screen radius from 720p to 4K, and strictly SPD even on rank-1 rim tangents).
    const float lam = gpu_max(1.e-2f * ((g11 + g22) * 0.5f), 1.e-5f);
    float sol_r = 0.f, sol_g = 0.f, sol_b = 0.f;
    if (!solve_spd3_3rhs(g00, g10, g11 + lam, g20, g21, g22 + lam,
                         br0, br1, br2, bg0, bg1, bg2, bb0, bb1, bb2,
                         sol_r, sol_g, sol_b)) {
        const float inv_w = 1.f / g00;
        sol_r = br0 * inv_w;
        sol_g = bg0 * inv_w;
        sol_b = bb0 * inv_w;
    }

    // Safe [min_nb, max_nb] clamping prevents linear overshoot at curved ball silhouettes.
    sol_r = gpu_clamp(sol_r, min_r, max_r);
    sol_g = gpu_clamp(sol_g, min_g, max_g);
    sol_b = gpu_clamp(sol_b, min_b, max_b);

    const float rr = sol_r * ar;
    const float rg = sol_g * ag;
    const float rb = sol_b * ab;
    if (gpu_isfinite(rr) && gpu_isfinite(rg) && gpu_isfinite(rb)) {
        out_r = rr;
        out_g = rg;
        out_b = rb;
    }
}

// ---- 1. WALR-Lite (d = 4 / d = 3 Edge-Aware Local Linear Ridge + Huber/IRLS) ----

// Trivially-copyable, 16-byte aligned __grid_constant__ parameter block reusing
// SVGF's existing ping/pong GpuWorkingColor<UseFp16> and G-buffer allocations (0 MB extra VRAM).
struct alignas(16) WalrLiteParams {
    const void* src_col = nullptr;              // GpuWorkingColor<UseFp16>* input color
    void* dst_col = nullptr;                    // GpuWorkingColor<UseFp16>* output color (unused if FuseRemod)
    const float* src_var = nullptr;             // input variance buffer
    float* dst_var = nullptr;                   // output variance buffer (used if WriteVar)
    const float* smooth_var = nullptr;          // optional precomputed SVGF inv_phi_l buffer
    const acg_svgf::AtrousGeom* geom = nullptr;
    const std::int16_t* mesh_id = nullptr;
    const std::uint8_t* flags = nullptr;
    const float* grad_z = nullptr;
    const std::uint8_t* static_safe = nullptr;
    const std::uint8_t* disocclude = nullptr;
    const std::uint8_t* ring_tag = nullptr;
    acg_svgf::HistoryPixel* next_hist = nullptr;
    float* linear_rgb = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    unsigned char* out_rgb8 = nullptr;
    const acg_svgf::DirectHist* direct_hist = nullptr;
    const float* additive_rgb = nullptr;

    int w = 0;
    int h = 0;
    int step = 1;                               // dilated stride: 1 (pass 1) or 3 (pass 2)
    int stage = 2;                              // camera stage for world pos & ball reflection V
    float footprint = 0.f;                      // <=0 auto-computes camera_pixel_width(w, h)
    float phi_l = 4.0f;                         // luminance edge-stop scale when smooth_var == nullptr
    float huber_k = 2.5f;                       // Huber/IRLS outlier threshold multiplier
    float ridge_rel = 1.e-3f;                   // relative-trace ridge weight
    float ridge_min = 1.e-5f;                   // minimum ridge floor
    float ball_k_refl = 3.0f;                   // R-tangent roughness reflection alignment scale

    int glass_temporal = 0;
    int ball_temporal = 0;
    int ball_reproj = 0;
    std::uint32_t direct_mid_mask = 1u;
    float ball_micro_scale[16] = {
        1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
        1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f
    };

    std::uint8_t include_led_feature = 1u;      // 1 -> d=4 [1, dx, dy, dE_LED]; 0 -> d=3 [1, dx, dy]
    std::uint8_t write_history = 0u;
    std::uint8_t skip_mask = 0u;
    std::uint8_t direct_timber_top_only = 0u;
    std::uint8_t use_ring_no_l0_wb = 0u;
    std::uint8_t use_ball_ridge = 1u;           // 1 -> eval_ball_ridge_micro_filter; 0 -> legacy micro-filter
    std::uint8_t from_snapshot = 0u;
    std::uint8_t pad0 = 0u;
};

static_assert(std::is_trivially_copyable_v<WalrLiteParams> &&
              sizeof(WalrLiteParams) % 16 == 0 &&
              sizeof(WalrLiteParams) <= 4096,
              "WalrLiteParams must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

// Convenience builder populating WalrLiteParams from an existing SVGF CudaSvgfParams
// with zero extra VRAM allocations.
inline WalrLiteParams make_walr_lite_params_from_svgf(
    const acg_svgf_cuda::CudaSvgfParams& sp,
    int step = 1,
    bool include_led_feature = true,
    int stage = 2,
    float footprint = 0.f,
    bool use_ball_ridge = true,
    bool from_snapshot = false) noexcept {
    WalrLiteParams wp{};
    wp.src_col = sp.src_col;
    wp.dst_col = sp.dst_col;
    wp.src_var = sp.src_var;
    wp.dst_var = sp.dst_var;
    wp.smooth_var = sp.smooth_var;
    wp.geom = sp.geom;
    wp.mesh_id = sp.mesh_id;
    wp.flags = sp.flags;
    wp.grad_z = sp.grad_z;
    wp.static_safe = sp.static_safe;
    wp.disocclude = sp.disocclude;
    wp.ring_tag = sp.ring_tag;
    wp.next_hist = sp.next_hist;
    wp.linear_rgb = sp.linear_rgb;
    wp.gbuf = sp.gbuf;
    wp.out_rgb8 = sp.out_rgb8;
    wp.direct_hist = sp.direct_hist;
    wp.additive_rgb = sp.additive_rgb;

    wp.w = sp.w;
    wp.h = sp.h;
    wp.step = (step > 0) ? step : 1;
    wp.stage = stage;
    wp.footprint = (footprint > 0.f)
        ? footprint
        : ((sp.w > 0 && sp.h > 0) ? acg_scene_detail::camera_pixel_width(sp.w, sp.h) : 0.f);
    wp.glass_temporal = sp.glass_temporal;
    wp.ball_temporal = sp.ball_temporal;
    wp.ball_reproj = sp.ball_reproj;
    wp.direct_mid_mask = sp.direct_mid_mask;
    for (int b = 0; b < 16; ++b) {
        wp.ball_micro_scale[b] = sp.ball_micro_scale[b];
    }
    wp.include_led_feature = include_led_feature ? 1u : 0u;
    wp.write_history = sp.write_history;
    wp.skip_mask = sp.skip_mask;
    wp.direct_timber_top_only = sp.direct_timber_top_only;
    wp.use_ring_no_l0_wb = sp.use_ring_no_l0_wb;
    wp.use_ball_ridge = use_ball_ridge ? 1u : 0u;
    wp.from_snapshot = from_snapshot ? 1u : 0u;
    return wp;
}

namespace detail {

template<bool FuseRemod, bool UseFp16>
ACG_HD inline void store_walr_pixel(
    std::size_t i,
    std::int16_t mid,
    std::uint8_t flg,
    float dr, float dg, float db,
    const WalrLiteParams& p,
    bool allow_write_history) noexcept {
    if constexpr (FuseRemod) {
        float out_r = dr, out_g = dg, out_b = db;
        if (p.gbuf) {
            const acg_svgf::GBufferPixel gb = p.gbuf[i];
            if (gb.demodulate) {
                if constexpr (UseFp16) {
                    out_r = dr * acg_svgf_cuda::gpu_round_fp16_clamped(gb.ar);
                    out_g = dg * acg_svgf_cuda::gpu_round_fp16_clamped(gb.ag);
                    out_b = db * acg_svgf_cuda::gpu_round_fp16_clamped(gb.ab);
                } else {
                    out_r = dr * gb.ar;
                    out_g = dg * gb.ag;
                    out_b = db * gb.ab;
                }
            }
            const bool add_ball_spec = (p.ball_reproj >= 8) && (p.ball_temporal != 0) &&
                (p.direct_hist != nullptr) && (mid >= 100) && ((flg & 2u) == 0u) && (gb.demodulate != 0u);
            if (add_ball_spec ||
                acg_svgf_cuda::gpu_is_direct_px(
                    mid, gb.ny, p.direct_hist, p.direct_mid_mask, p.direct_timber_top_only)) {
                const acg_svgf::DirectHist d = p.direct_hist[i];
                out_r += d.r;
                out_g += d.g;
                out_b += d.b;
            }
        }
        if (p.additive_rgb) {
            out_r += p.additive_rgb[3 * i + 0];
            out_g += p.additive_rgb[3 * i + 1];
            out_b += p.additive_rgb[3 * i + 2];
        }
        if (p.out_rgb8) {
            p.out_rgb8[3 * i + 0] = acg_svgf_cuda::gpu_display_byte(out_r);
            p.out_rgb8[3 * i + 1] = acg_svgf_cuda::gpu_display_byte(out_g);
            p.out_rgb8[3 * i + 2] = acg_svgf_cuda::gpu_display_byte(out_b);
        } else if (p.linear_rgb) {
            p.linear_rgb[3 * i + 0] = out_r;
            p.linear_rgb[3 * i + 1] = out_g;
            p.linear_rgb[3 * i + 2] = out_b;
        }
    } else {
        auto* const dst = static_cast<acg_svgf_cuda::GpuWorkingColor<UseFp16>*>(p.dst_col);
        if (dst) {
            acg_svgf_cuda::pack_gpu_color(dst + i, dr, dg, db, acg_svgf_cuda::gpu_luma(dr, dg, db));
        }
    }
    if (allow_write_history && p.write_history != 0u && p.next_hist != nullptr) {
        const bool eff_static_safe = (p.static_safe != nullptr && p.static_safe[i] != 0u &&
            (!p.disocclude || (p.disocclude[i] & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)) == 0u));
        if (mid == 29 || mid == 30 ||
            (p.glass_temporal && (flg & 2u) != 0u) ||
            (p.ball_temporal && mid >= 100 && (flg & 2u) == 0u)) {
            // Preserve exact FP32 temporal EMA written in Pass 2 without FP16 round-trip.
        } else if (p.use_ring_no_l0_wb != 0u && p.ring_tag != nullptr && mid == 0 && (flg & 2u) == 0u &&
                   (p.ring_tag[i] & 0x1Fu) != 0u) {
            // Preserve Pass-2 co-moving indirect EMA on moving-ball Felt ring.
        } else if (!eff_static_safe || mid < 0 || mid >= 100 || (flg & 2u) != 0u) {
            p.next_hist[i].r = dr;
            p.next_hist[i].g = dg;
            p.next_hist[i].b = db;
        }
    }
}

} // namespace detail

// Pure ACG_HD per-pixel WALR-Lite 5x5 dilated weighted local linear ridge regression
// (shared by CPU, ACG_CUDA_EMU, and CUDA for 0-LSB parity).
template<bool UseFp16 = false, bool WriteVar = true, bool FuseRemod = false>
ACG_HD inline void walr_lite_pixel(int x, int y, const WalrLiteParams& p) noexcept {
    using acg_svgf_cuda::GpuWorkingColor;
    using acg_svgf_cuda::gpu_clamp;
    using acg_svgf_cuda::gpu_display_byte;
    using acg_svgf_cuda::gpu_fast_exp_neg;
    using acg_svgf_cuda::gpu_iabs;
    using acg_svgf_cuda::gpu_is_direct_px;
    using acg_svgf_cuda::gpu_isfinite;
    using acg_svgf_cuda::gpu_luma;
    using acg_svgf_cuda::gpu_max;
    using acg_svgf_cuda::gpu_max0;
    using acg_svgf_cuda::gpu_min;
    using acg_svgf_cuda::gpu_pow128;
    using acg_svgf_cuda::unpack_gpu_color;

    if (x < 0 || x >= p.w || y < 0 || y >= p.h) return;

    const std::size_t sw = static_cast<std::size_t>(p.w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const auto* const src_col = static_cast<const GpuWorkingColor<UseFp16>*>(p.src_col);
    const std::int16_t cmid = p.mesh_id[i];
    const std::uint8_t flg = p.flags[i];
    const int step = (p.step > 0) ? p.step : 1;

    // 1. Adaptive skip or wake/ring_tag/non-Felt step > 1 skip: pass through src_col unchanged
    //    (keeps narrow Timber/Cushion rail bevels crisp instead of smearing across 13x13 step=3).
    const bool wake_ring_skip = (step > 1) && (
        cmid != 0 ||
        (p.static_safe != nullptr && p.static_safe[i] == 0u) ||
        (p.ring_tag != nullptr && (p.ring_tag[i] & 0x1Fu) != 0u));
    const bool adapt_skip = (p.skip_mask != 0u) && ((flg & p.skip_mask) != 0u);
    if (adapt_skip || wake_ring_skip) {
        if constexpr (FuseRemod) {
            const acg_svgf::AtrousColor cc = unpack_gpu_color(src_col[i]);
            detail::store_walr_pixel<true, UseFp16>(i, cmid, flg, cc.r, cc.g, cc.b, p, false);
        } else {
            auto* const dst_col = static_cast<GpuWorkingColor<UseFp16>*>(p.dst_col);
            if (dst_col) dst_col[i] = src_col[i];
        }
        if constexpr (WriteVar) {
            if (p.dst_var && p.src_var) p.dst_var[i] = p.src_var[i];
        }
        return;
    }

    // 2. Strict bypass on glass, miss/background (mid < 0), emissive EdgeLamp/Halo/Lamp (29, 30, 31), and all balls (mid >= 100).
    if ((flg & 2u) != 0u || cmid < 0 || cmid == 29 || cmid == 30 || cmid == 31 || cmid >= 100) {
        if constexpr (FuseRemod) {
            if (p.next_hist && (cmid == 29 || cmid == 30 ||
                                (p.glass_temporal && (flg & 2u) != 0u) ||
                                (p.ball_temporal && cmid >= 100 && (flg & 2u) == 0u))) {
                float out_r = 0.f, out_g = 0.f, out_b = 0.f;
                if (p.ball_reproj >= 4 && p.glass_temporal && (flg & 2u) != 0u &&
                    acg_scene_detail::is_glass_mesh_id(cmid) && p.geom != nullptr) {
                    acg_svgf_cuda::gpu_eval_ball_glass_micro_filter(
                        x, y, p.w, p.h, i, cmid, p.next_hist, p.geom, p.mesh_id, p.flags,
                        out_r, out_g, out_b);
                } else if (p.ball_reproj >= 5 && p.ball_temporal && (flg & 2u) == 0u &&
                           cmid >= 100 && p.geom != nullptr) {
                    if (p.use_ball_ridge != 0u) {
                        eval_ball_ridge_micro_filter(
                            x, y, p.w, p.h, i, cmid, p.next_hist, p.geom, p.mesh_id, p.flags,
                            p.gbuf, p.ball_micro_scale, out_r, out_g, out_b,
                            p.stage, p.from_snapshot != 0u, p.ball_k_refl);
                    } else {
                        acg_svgf_cuda::gpu_eval_ball_opaque_micro_filter(
                            x, y, p.w, p.h, i, cmid, p.next_hist, p.geom, p.mesh_id, p.flags,
                            p.gbuf, p.ball_micro_scale, out_r, out_g, out_b, p.ball_reproj);
                    }
                } else {
                    const acg_svgf::HistoryPixel nh = p.next_hist[i];
                    out_r = nh.r;
                    out_g = nh.g;
                    out_b = nh.b;
                }
                if (p.gbuf) {
                    const acg_svgf::GBufferPixel gb = p.gbuf[i];
                    if (gb.demodulate) {
                        out_r *= gb.ar;
                        out_g *= gb.ag;
                        out_b *= gb.ab;
                    }
                    const bool add_ball_spec = (p.ball_reproj >= 8) && (p.ball_temporal != 0) &&
                        (p.direct_hist != nullptr) && (cmid >= 100) && ((flg & 2u) == 0u) && (gb.demodulate != 0u);
                    if (add_ball_spec ||
                        gpu_is_direct_px(cmid, gb.ny, p.direct_hist, p.direct_mid_mask,
                                         p.direct_timber_top_only)) {
                        const acg_svgf::DirectHist d = p.direct_hist[i];
                        out_r += d.r;
                        out_g += d.g;
                        out_b += d.b;
                    }
                }
                if (p.additive_rgb) {
                    out_r += p.additive_rgb[3 * i + 0];
                    out_g += p.additive_rgb[3 * i + 1];
                    out_b += p.additive_rgb[3 * i + 2];
                }
                if (p.out_rgb8) {
                    p.out_rgb8[3 * i + 0] = gpu_display_byte(out_r);
                    p.out_rgb8[3 * i + 1] = gpu_display_byte(out_g);
                    p.out_rgb8[3 * i + 2] = gpu_display_byte(out_b);
                } else if (p.linear_rgb) {
                    p.linear_rgb[3 * i + 0] = out_r;
                    p.linear_rgb[3 * i + 1] = out_g;
                    p.linear_rgb[3 * i + 2] = out_b;
                }
                if constexpr (WriteVar) {
                    if (p.dst_var && p.src_var) p.dst_var[i] = p.src_var[i];
                }
                return;
            }
        }
        const acg_svgf::AtrousColor cc = unpack_gpu_color(src_col[i]);
        detail::store_walr_pixel<FuseRemod, UseFp16>(i, cmid, flg, cc.r, cc.g, cc.b, p, true);
        if constexpr (WriteVar) {
            if (p.dst_var && p.src_var) p.dst_var[i] = p.src_var[i];
        }
        return;
    }

    // 3. Center pixel color, geometry, and quick 3x3 same-mesh robust luminance reference.
    const acg_svgf::AtrousColor cc_raw = unpack_gpu_color(src_col[i]);
    const float cr = gpu_isfinite(cc_raw.r) ? gpu_max0(cc_raw.r) : 0.f;
    const float cg = gpu_isfinite(cc_raw.g) ? gpu_max0(cc_raw.g) : 0.f;
    const float cb = gpu_isfinite(cc_raw.b) ? gpu_max0(cc_raw.b) : 0.f;
    const float clum = gpu_isfinite(cc_raw.lum) ? gpu_max0(cc_raw.lum) : gpu_luma(cr, cg, cb);

    // 3x3 trimmed-mean reference (drops top-1 and bottom-1; tracks 2nd-max for robust spread)
    // so a single 10-40x reflective-caustic firefly cannot bias l_ref or inflate tau.
    // Simultaneously evaluates 3x3 Gaussian variance when p.smooth_var == nullptr (0 extra pass).
    float ref_sum = clum;
    float ref_max1 = clum;
    float ref_max2 = -1.f;
    float ref_min = clum;
    int ref_cnt = 1;
    const float center_var = (p.src_var && gpu_isfinite(p.src_var[i])) ? gpu_max0(p.src_var[i]) : 0.f;
    float var_sum = (p.smooth_var == nullptr) ? (0.25f * center_var) : 0.f;
    float var_wsum = (p.smooth_var == nullptr) ? 0.25f : 0.f;

    const int ry0 = y > 0 ? y - 1 : 0;
    const int ry1 = y + 1 < p.h ? y + 1 : p.h - 1;
    const int rx0 = x > 0 ? x - 1 : 0;
    const int rx1 = x + 1 < p.w ? x + 1 : p.w - 1;
    for (int ny = ry0; ny <= ry1; ++ny) {
        const std::size_t r_off = static_cast<std::size_t>(ny) * sw;
        const int ady = gpu_iabs(ny - y);
        for (int nx = rx0; nx <= rx1; ++nx) {
            const int adx = gpu_iabs(nx - x);
            if (adx == 0 && ady == 0) continue;
            const std::size_t ni = r_off + static_cast<std::size_t>(nx);
            if (p.mesh_id[ni] != cmid || (p.flags[ni] & 2u) != 0u) continue;
            const acg_svgf::AtrousColor nc = unpack_gpu_color(src_col[ni]);
            if (!gpu_isfinite(nc.lum)) continue;
            const float nl = gpu_max0(nc.lum);
            ref_sum += nl;
            ++ref_cnt;
            if (nl >= ref_max1) {
                ref_max2 = ref_max1;
                ref_max1 = nl;
            } else if (nl > ref_max2) {
                ref_max2 = nl;
            }
            if (nl < ref_min) ref_min = nl;
            if (p.smooth_var == nullptr && p.src_var != nullptr) {
                const float nv = gpu_isfinite(p.src_var[ni]) ? gpu_max0(p.src_var[ni]) : 0.f;
                const float gw = (adx + ady == 1) ? 0.125f : 0.0625f;
                var_sum += gw * nv;
                var_wsum += gw;
            }
        }
    }

    float l_ref = clum;
    float robust_spread = 0.f;
    if (ref_cnt >= 4) {
        l_ref = (ref_sum - ref_max1 - ref_min) / static_cast<float>(ref_cnt - 2);
        robust_spread = gpu_max0(ref_max2 - ref_min);
    } else if (ref_cnt >= 2) {
        l_ref = (ref_sum - ref_max1) / static_cast<float>(ref_cnt - 1);
        robust_spread = gpu_max0(ref_max1 - ref_min);
    }
    const float huber_k = (p.huber_k > 0.f) ? p.huber_k : 2.5f;
    const float tau = huber_k * gpu_max(gpu_max(robust_spread, 0.35f * l_ref), 0.04f);

    float inv_phi_l = 0.f;
    if (p.smooth_var != nullptr) {
        const float sv_inv = p.smooth_var[i];
        inv_phi_l = gpu_isfinite(sv_inv) ? gpu_max0(sv_inv) : 0.f;
    } else {
        const float sv = (var_wsum > 0.f) ? (var_sum / var_wsum) : center_var;
        const float phi_l = (p.phi_l > 0.f) ? p.phi_l : 4.0f;
        const float demod_num = ((flg & 1u) != 0u) ? 1.f : 2.f;
        inv_phi_l = demod_num / (phi_l * sqrtf(gpu_max0(sv)) + 1.e-4f);
    }

    const acg_svgf::AtrousGeom g = p.geom[i];
    const float gz = (p.grad_z && gpu_isfinite(p.grad_z[i])) ? gpu_max0(p.grad_z[i]) : 0.f;

    // Analytical 4-bar LED feature setup (disabled at compile time when edge_light_gain <= 0,
    // or at runtime when include_led_feature == 0).
    const bool use_led = (acg_scene_detail::edge_light_gain > 0.f) && (p.include_led_feature != 0u);
    const float pitch = (p.footprint > 0.f)
        ? p.footprint
        : acg_scene_detail::camera_pixel_width(p.w, p.h);
    const float half_w = 0.5f * static_cast<float>(p.w);
    const float half_h = 0.5f * static_cast<float>(p.h);
    float c_eled = 0.f;
    float inv_c_eled = 0.f;
    if (use_led) {
        float cqx = 0.f, cqy = 0.f, cqz = 0.f;
        reconstruct_world_pos(x, y, g.depth, pitch, half_w, half_h, p.stage, cqx, cqy, cqz);
        c_eled = eval_led_irradiance(cqx, cqy, cqz, g.nx, g.ny, g.nz);
        inv_c_eled = 1.f / gpu_max(c_eled, 0.1f);
    }

    // 4. Accumulate 5x5 dilated weighted Gram matrix G (10 lower-tri scalars) & 3 RHS (12 scalars).
    // Center pixel i has phi = [1, 0, 0, 0] and Huber weight w_0 (1.0 for normal pixels and real
    // edges; attenuated down to >=0.01 only for isolated 1-pixel fireflies far above 3x3 l_ref).
    const float dl_center = fabsf(clum - l_ref);
    const float w_0 = (dl_center > tau) ? gpu_max(0.01f, tau / dl_center) : 1.f;
    const float l_anchor = (w_0 < 0.5f) ? l_ref : clum;

    float g00 = w_0;
    float g10 = 0.f, g11 = 0.f;
    float g20 = 0.f, g21 = 0.f, g22 = 0.f;
    float g30 = 0.f, g31 = 0.f, g32 = 0.f, g33 = 0.f;

    float br0 = w_0 * cr, br1 = 0.f, br2 = 0.f, br3 = 0.f;
    float bg0 = w_0 * cg, bg1 = 0.f, bg2 = 0.f, bg3 = 0.f;
    float bb0 = w_0 * cb, bb1 = 0.f, bb2 = 0.f, bb3 = 0.f;

    bool has_clean_box = (w_0 >= 0.5f);
    float min_r = cr, max_r = cr;
    float min_g = cg, max_g = cg;
    float min_b = cb, max_b = cb;
    float sum_v = 0.f;
    if constexpr (WriteVar) sum_v = (w_0 * w_0) * center_var;

    for (int dy = -2; dy <= 2; ++dy) {
        const int ny = y + dy * step;
        if (ny < 0 || ny >= p.h) continue;
        const std::size_t row_off = static_cast<std::size_t>(ny) * sw;
        const int ady = gpu_iabs(dy);
        const float ky = (ady == 0) ? 1.f : ((ady == 1) ? (2.f / 3.f) : (1.f / 6.f));
        const float phi2 = 0.5f * static_cast<float>(dy); // (y_j - y_i) / (2 * step)

        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx * step;
            if (nx < 0 || nx >= p.w) continue;
            const std::size_t ni = row_off + static_cast<std::size_t>(nx);
            if (p.mesh_id[ni] != cmid || (p.flags[ni] & 2u) != 0u) continue;

            const acg_svgf::AtrousGeom ng = p.geom[ni];
            const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
            if (!(ndot >= 0.80f)) continue;
            const float wn = (g.nx == ng.nx && g.ny == ng.ny && g.nz == ng.nz && ndot >= 0.9999f)
                ? 1.f : gpu_pow128(ndot);

            const acg_svgf::AtrousColor nc = unpack_gpu_color(src_col[ni]);
            if (!gpu_isfinite(nc.r) || !gpu_isfinite(nc.g) ||
                !gpu_isfinite(nc.b) || !gpu_isfinite(nc.lum)) continue;
            const float nr = gpu_max0(nc.r);
            const float ngc = gpu_max0(nc.g);
            const float nb = gpu_max0(nc.b);
            const float nl = gpu_max0(nc.lum);

            const int adx = gpu_iabs(dx);
            const float z_term = (g.depth == ng.depth)
                ? 0.f
                : (fabsf(g.depth - ng.depth) / (gz * static_cast<float>((adx + ady) * step) + 1.e-4f));
            const float l_term = fabsf(nl - l_anchor) * inv_phi_l;
            const float expo = z_term + l_term;
            if (!(expo < 16.f)) continue;

            const float kx = (adx == 0) ? 1.f : ((adx == 1) ? (2.f / 3.f) : (1.f / 6.f));
            const float dl_ref = fabsf(nl - l_ref);
            const float w_huber = (dl_ref > tau) ? (tau / dl_ref) : 1.f;
            const float w_tap = (kx * ky) * wn * gpu_fast_exp_neg(expo) * w_huber;
            if (!(w_tap > 1.e-6f)) continue;

            const float phi1 = 0.5f * static_cast<float>(dx); // (x_j - x_i) / (2 * step)
            const float w_p1 = w_tap * phi1;
            const float w_p2 = w_tap * phi2;

            g00 += w_tap;
            g10 += w_p1;
            g11 += w_p1 * phi1;
            g20 += w_p2;
            g21 += w_p1 * phi2;
            g22 += w_p2 * phi2;

            br0 += w_tap * nr;   br1 += w_p1 * nr;   br2 += w_p2 * nr;
            bg0 += w_tap * ngc;  bg1 += w_p1 * ngc;  bg2 += w_p2 * ngc;
            bb0 += w_tap * nb;   bb1 += w_p1 * nb;   bb2 += w_p2 * nb;

            if (use_led) {
                float nqx = 0.f, nqy = 0.f, nqz = 0.f;
                reconstruct_world_pos(nx, ny, ng.depth, pitch, half_w, half_h, p.stage, nqx, nqy, nqz);
                const float n_eled = eval_led_irradiance(nqx, nqy, nqz, ng.nx, ng.ny, ng.nz);
                const float phi3 = gpu_clamp((n_eled - c_eled) * inv_c_eled, -8.f, 8.f);
                const float w_p3 = w_tap * phi3;
                g30 += w_p3;
                g31 += w_p3 * phi1;
                g32 += w_p3 * phi2;
                g33 += w_p3 * phi3;
                br3 += w_p3 * nr;
                bg3 += w_p3 * ngc;
                bb3 += w_p3 * nb;
            }

            if constexpr (WriteVar) {
                if (p.src_var != nullptr) {
                    const float nv = gpu_isfinite(p.src_var[ni]) ? gpu_max0(p.src_var[ni]) : 0.f;
                    sum_v += (w_tap * w_tap) * nv;
                }
            }

            // Exclude attenuated outlier spikes from the neighborhood safety bounding box.
            if (w_huber >= 0.5f && w_tap > 1.e-3f) {
                if (!has_clean_box) {
                    min_r = max_r = nr;
                    min_g = max_g = ngc;
                    min_b = max_b = nb;
                    has_clean_box = true;
                } else {
                    min_r = gpu_min(min_r, nr);  max_r = gpu_max(max_r, nr);
                    min_g = gpu_min(min_g, ngc); max_g = gpu_max(max_g, ngc);
                    min_b = gpu_min(min_b, nb);  max_b = gpu_max(max_b, nb);
                }
            }
        }
    }

    // 5. Solve in-register SPD ridge system for beta_0 (intercept prediction at center i).
    // Ridge is applied strictly to slope diagonals (never intercept g00), so:
    //   - constant signals reconstruct with 0% DC darkening bias,
    //   - 1-pixel support degrades unconditionally to center color without NaN/Inf/ringing.
    float out_r = 0.f, out_g = 0.f, out_b = 0.f;
    bool solved = false;
    const float ridge_rel = (p.ridge_rel > 0.f) ? p.ridge_rel : 1.e-3f;
    const float ridge_min = (p.ridge_min > 0.f) ? p.ridge_min : 1.e-5f;

    if (use_led) {
        const float lam = gpu_max(ridge_rel * ((g00 + g11 + g22 + g33) * 0.25f), ridge_min);
        solved = solve_spd4_3rhs(
            g00,
            g10, g11 + lam,
            g20, g21, g22 + lam,
            g30, g31, g32, g33 + lam,
            br0, br1, br2, br3,
            bg0, bg1, bg2, bg3,
            bb0, bb1, bb2, bb3,
            out_r, out_g, out_b);
    } else {
        const float lam = gpu_max(ridge_rel * ((g00 + g11 + g22) * (1.f / 3.f)), ridge_min);
        solved = solve_spd3_3rhs(
            g00,
            g10, g11 + lam,
            g20, g21, g22 + lam,
            br0, br1, br2,
            bg0, bg1, bg2,
            bb0, bb1, bb2,
            out_r, out_g, out_b);
    }

    if (!solved) {
        const float inv_w = 1.f / g00;
        out_r = br0 * inv_w;
        out_g = bg0 * inv_w;
        out_b = bb0 * inv_w;
    }

    // Guard against negative overshoot, ringing halos, or non-finite values.
    out_r = gpu_isfinite(out_r) ? gpu_clamp(out_r, gpu_max0(min_r * 0.9f), max_r * 1.1f) : cr;
    out_g = gpu_isfinite(out_g) ? gpu_clamp(out_g, gpu_max0(min_g * 0.9f), max_g * 1.1f) : cg;
    out_b = gpu_isfinite(out_b) ? gpu_clamp(out_b, gpu_max0(min_b * 0.9f), max_b * 1.1f) : cb;

    detail::store_walr_pixel<FuseRemod, UseFp16>(i, cmid, flg, out_r, out_g, out_b, p, true);
    if constexpr (WriteVar) {
        if (p.dst_var != nullptr) {
            const float inv_w = 1.f / g00;
            p.dst_var[i] = sum_v * (inv_w * inv_w);
        }
    }
}

// ---- Tile-mapped kernel body shared by CUDA __global__ and CPU/ACG_CUDA_EMU ----

namespace detail {

template<bool UseFp16 = false, bool WriteVar = true, bool FuseRemod = false>
ACG_HD inline void kernel_body_walr_lite(
    int bx, int by, int tid, const WalrLiteParams& p) noexcept {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x < p.w && y < p.h) {
        walr_lite_pixel<UseFp16, WriteVar, FuseRemod>(x, y, p);
    }
}

} // namespace detail

// Host tile-mapped emulator for 0-LSB CPU / ACG_CUDA_EMU testing against CUDA.
template<bool UseFp16 = false, bool WriteVar = true, bool FuseRemod = false>
inline void run_walr_lite_emu(const WalrLiteParams& p) noexcept {
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(p.w, p.h);
    for (int by = 0; by < tg.gy; ++by) {
        for (int bx = 0; bx < tg.gx; ++bx) {
            for (int tid = 0; tid < acg_launch::kTileBlockThreads; ++tid) {
                detail::kernel_body_walr_lite<UseFp16, WriteVar, FuseRemod>(bx, by, tid, p);
            }
        }
    }
}

// Two-pass dilated CPU/EMU runner (step = 1 ping->pong, then step = 3 pong->output),
// reusing SVGF's existing ping/pong buffers (0 MB extra RAM/VRAM).
template<bool UseFp16 = false>
inline void run_walr_lite_two_pass_emu(
    WalrLiteParams pass1_params,
    std::uint8_t step3_skip_mask = 0u) noexcept {
    WalrLiteParams p1 = pass1_params;
    p1.step = 1;
    p1.write_history = 1u;
    run_walr_lite_emu<UseFp16, true, false>(p1);

    WalrLiteParams p2 = pass1_params;
    p2.src_col = pass1_params.dst_col;
    p2.dst_col = const_cast<void*>(pass1_params.src_col);
    p2.src_var = pass1_params.dst_var;
    p2.dst_var = const_cast<float*>(pass1_params.src_var);
    p2.smooth_var = nullptr; // recompute fresh 3x3 Gaussian variance from post-step1 pong_var
    p2.step = 3;
    p2.write_history = 0u;
    if (step3_skip_mask != 0u) p2.skip_mask = step3_skip_mask;
    run_walr_lite_emu<UseFp16, false, true>(p2);
}

#ifdef __CUDACC__

// Thin __global__ CUDA kernel (128 threads/block = 4 warps of 8x4 tiles, 48-64 regs, 0B stack).
template<bool UseFp16 = false, bool WriteVar = true, bool FuseRemod = false>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_walr_lite_kernel(const ACG_GRID_CONSTANT WalrLiteParams p) {
    detail::kernel_body_walr_lite<UseFp16, WriteVar, FuseRemod>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), p);
}

// Standalone remodulation + ball-ridge micro-filter kernel for running ACG_BALL_RIDGE=1
// after standard SVGF a-trous or after KPCN refinement.
template<bool UseFp16 = false>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_walr_remod_kernel(const ACG_GRID_CONSTANT WalrLiteParams p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), x, y);
    if (x >= p.w || y >= p.h) return;
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(p.w) + static_cast<std::size_t>(x);
    const std::int16_t cmid = p.mesh_id[i];
    const std::uint8_t flg = p.flags[i];
    if (p.next_hist && (cmid == 29 || cmid == 30 ||
                        (p.glass_temporal && (flg & 2u) != 0u) ||
                        (p.ball_temporal && cmid >= 100 && (flg & 2u) == 0u))) {
        float out_r = 0.f, out_g = 0.f, out_b = 0.f;
        if (p.ball_reproj >= 4 && p.glass_temporal && (flg & 2u) != 0u &&
            acg_scene_detail::is_glass_mesh_id(cmid) && p.geom != nullptr) {
            acg_svgf_cuda::gpu_eval_ball_glass_micro_filter(
                x, y, p.w, p.h, i, cmid, p.next_hist, p.geom, p.mesh_id, p.flags,
                out_r, out_g, out_b);
        } else if (p.ball_reproj >= 5 && p.ball_temporal && (flg & 2u) == 0u &&
                   cmid >= 100 && p.geom != nullptr) {
            if (p.use_ball_ridge != 0u) {
                eval_ball_ridge_micro_filter(
                    x, y, p.w, p.h, i, cmid, p.next_hist, p.geom, p.mesh_id, p.flags,
                    p.gbuf, p.ball_micro_scale, out_r, out_g, out_b,
                    p.stage, p.from_snapshot != 0u, p.ball_k_refl);
            } else {
                acg_svgf_cuda::gpu_eval_ball_opaque_micro_filter(
                    x, y, p.w, p.h, i, cmid, p.next_hist, p.geom, p.mesh_id, p.flags,
                    p.gbuf, p.ball_micro_scale, out_r, out_g, out_b, p.ball_reproj);
            }
        } else {
            const acg_svgf::HistoryPixel nh = p.next_hist[i];
            out_r = nh.r; out_g = nh.g; out_b = nh.b;
        }
        detail::store_walr_pixel<true, UseFp16>(i, cmid, flg, out_r, out_g, out_b, p, false);
        return;
    }
    const auto* const src_col = static_cast<const acg_svgf_cuda::GpuWorkingColor<UseFp16>*>(p.src_col);
    const acg_svgf::AtrousColor cc = acg_svgf_cuda::unpack_gpu_color(src_col[i]);
    detail::store_walr_pixel<true, UseFp16>(i, cmid, flg, cc.r, cc.g, cc.b, p, false);
}

template<bool UseFp16 = false>
inline cudaError_t launch_walr_remod_cuda(
    const WalrLiteParams& params,
    cudaStream_t stream = 0) noexcept {
    if (params.w <= 0 || params.h <= 0) return cudaSuccess;
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(params.w, params.h);
    const dim3 block(acg_launch::kTileBlockThreads);
    const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy));
    cuda_walr_remod_kernel<UseFp16><<<grid, block, 0, stream>>>(params);
    return cudaGetLastError();
}

// Two-pass dilated CUDA launcher (step = 1 ping->pong with history writeback,
// then step = 3 pong->remodulated output or pong->ping when fuse_remod == false,
// skipping step=3 on static_safe==0 wakes & ring_tag pixels). Uses 0 MB extra VRAM.
template<bool UseFp16 = false>
inline cudaError_t launch_walr_lite_two_pass_cuda(
    const WalrLiteParams& pass1_params,
    cudaStream_t stream = 0,
    std::uint8_t step3_skip_mask = 0u,
    bool fuse_remod = true) noexcept {
    if (pass1_params.w <= 0 || pass1_params.h <= 0) return cudaSuccess;
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(pass1_params.w, pass1_params.h);
    const dim3 block(acg_launch::kTileBlockThreads);
    const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy));

    WalrLiteParams p1 = pass1_params;
    p1.step = 1;
    p1.write_history = 1u;
    cuda_walr_lite_kernel<UseFp16, true, false><<<grid, block, 0, stream>>>(p1);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    WalrLiteParams p2 = pass1_params;
    p2.src_col = pass1_params.dst_col;
    p2.dst_col = const_cast<void*>(pass1_params.src_col);
    p2.src_var = pass1_params.dst_var;
    p2.dst_var = const_cast<float*>(pass1_params.src_var);
    p2.smooth_var = nullptr; // recompute fresh 3x3 Gaussian variance from post-step1 pong_var
    p2.step = 3;
    p2.write_history = 0u;
    if (step3_skip_mask != 0u) p2.skip_mask = step3_skip_mask;
    if (fuse_remod) {
        cuda_walr_lite_kernel<UseFp16, false, true><<<grid, block, 0, stream>>>(p2);
    } else {
        cuda_walr_lite_kernel<UseFp16, true, false><<<grid, block, 0, stream>>>(p2);
    }
    return cudaGetLastError();
}

#endif // __CUDACC__

} // namespace acg_walr

#endif // ACG_WALR_CUDA_CUH_INCLUDED

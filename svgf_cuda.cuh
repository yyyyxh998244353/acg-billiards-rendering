#ifndef ACG_SVGF_CUDA_CUH_INCLUDED
#define ACG_SVGF_CUDA_CUH_INCLUDED

// GPU-resident Spatiotemporal Variance-Guided Filtering (SVGF) math building blocks
// in pure ACG_HD helpers, thin __global__ CUDA wrappers with __launch_bounds__(128, 4)
// and __grid_constant__ parameter passing, and CPU-testable ACG_CUDA_EMU emulation.
//
// Features matched against CPU acg_svgf::FilterState:
//   - Albedo demodulation / remodulation
//   - Analytic ball motion reprojection + static zero-motion reprojection
//   - 3x3 same-mesh variance clamping (mode >= 2)
//   - Static-certified clamp bypass & 64-frame history cap (static_safe)
//   - Amortized checkerboard skip sentinel (linear_rgb[3*i] < 0.f -> exact history hold)
//   - Short-history 3x3 spatial moment estimation (history_len < 4)
//   - Glass & miss strict bypass (is_glass != 0 || mesh_id < 0)
//   - Velocity-adaptive glass & opaque-ball temporal EMA bypass (negative history_len isolation)
//   - Adaptive a-trous level bypass (flags 0x10u / 0x90u skip_mask)
//   - Separable 1D-H + 1D-V a-trous wavelet filter (k=3 Radius=1 and k=5 Radius=2)
//   - Optional IEEE-754 binary16 (FP16) working buffers (8 B/pixel) & rounding helper
//   - Optional fused Reinhard + sRGB tonemap directly to packed RGB8 (3 B/pixel)
//   - Dirty-rect G-buffer H2D upload planner covering prev_rects U curr_rects
//   - Per-pixel GPU RT-adaptive SPP / Sobol / PathControl helper matching CPU render_row_fast

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "launch_map.h"
#include "svgf.h"

#ifdef __CUDACC__
#  include <cuda_fp16.h>
#  include <cuda_runtime.h>
#elif defined(ACG_CUDA_EMU)
#  include <vector>
#endif

namespace acg_svgf_cuda {

// ---- Pure ACG_HD scalar & FP16 helpers (zero host-only std::algorithm/cmath calls) ----

ACG_HD inline float gpu_min(float a, float b) { return a < b ? a : b; }
ACG_HD inline float gpu_max(float a, float b) { return a > b ? a : b; }
ACG_HD inline float gpu_max0(float x) { return x > 0.f ? x : 0.f; }
ACG_HD inline float gpu_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
ACG_HD inline int gpu_iabs(int v) { return v < 0 ? -v : v; }

ACG_HD inline std::uint32_t gpu_float_to_bits(float v) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(v);
#else
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

ACG_HD inline float gpu_bits_to_float(std::uint32_t bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float v = 0.f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

ACG_HD inline bool gpu_isfinite(float v) {
    return (gpu_float_to_bits(v) & 0x7f800000u) != 0x7f800000u;
}

ACG_HD inline float gpu_luma(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

ACG_HD inline float gpu_safe_div(float v, float a) {
    return a > 1.e-4f ? v / a : v;
}

ACG_HD inline float gpu_pow128(float x) {
    if (x >= 1.f) return 1.f;
    if (!(x > 0.f)) return 0.f;
    x *= x; x *= x; x *= x; x *= x; x *= x; x *= x; x *= x;
    return x;
}

// Fast exp(-x) for x >= 0 matching acg_svgf::fast_exp_neg (0 for x >= 16 or NaN).
ACG_HD inline float gpu_fast_exp_neg(float x) {
    if (!(x < 16.f)) return 0.f;
    if (x <= 0.f) return 1.f;
    const float y = x * 1.4426950408889634f;
    const int k = static_cast<int>(y);
    const float f = y - static_cast<float>(k);
    const float p = 1.0f + f * (-0.69314718f + f * (0.24022651f + f * (-0.05550411f + f * 0.00842478f)));
    const std::uint32_t bits = static_cast<std::uint32_t>(127 - k) << 23;
    return p * gpu_bits_to_float(bits);
}

// Clamp v to [0, 65000] (NaN / -Inf -> 0, +Inf -> 65000) and convert to IEEE-754 binary16
// with round-to-nearest-even. Matches acg_svgf::to_fp16_clamped bit-for-bit on host & GPU.
ACG_HD inline std::uint16_t gpu_float_to_fp16_clamped(float v) {
    const float c = (v > 0.f) ? ((v < 65000.f) ? v : 65000.f) : 0.f;
#ifdef __CUDA_ARCH__
    return static_cast<std::uint16_t>(__half_as_ushort(__float2half_rn(c)));
#else
    if (c == 0.f) return 0u;
    const std::uint32_t bits = gpu_float_to_bits(c);
    const std::uint32_t exp32 = (bits >> 23) & 0xffu;
    const std::uint32_t mant = bits & 0x7fffffu;
    if (exp32 >= 113u) {
        std::uint32_t h_exp = exp32 - 112u;
        const std::uint32_t round_add = 0x0fffu + ((mant >> 13) & 1u);
        std::uint32_t h_mant = (mant + round_add) >> 13;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            ++h_exp;
        }
        return static_cast<std::uint16_t>((h_exp << 10) | h_mant);
    }
    const std::uint32_t rshift = (113u - exp32) + 13u;
    if (rshift > 24u) return 0u;
    const std::uint32_t sig = 0x800000u | mant;
    std::uint32_t q = sig >> rshift;
    const std::uint32_t half_ulp = 1u << (rshift - 1u);
    const std::uint32_t rem = sig & ((1u << rshift) - 1u);
    if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) ++q;
    return static_cast<std::uint16_t>(q);
#endif
}

ACG_HD inline float gpu_fp16_to_float(std::uint16_t h) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#else
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
    const std::uint32_t h_exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1fu;
    const std::uint32_t h_mant = static_cast<std::uint32_t>(h) & 0x3ffu;
    if (h_exp == 0u) {
        if (h_mant == 0u) return gpu_bits_to_float(sign);
        const float mag = static_cast<float>(h_mant) * 0x1p-24f;
        return sign ? -mag : mag;
    }
    if (h_exp == 31u) {
        return gpu_bits_to_float(sign | 0x7f800000u | (h_mant << 13));
    }
    return gpu_bits_to_float(sign | ((h_exp + 112u) << 23) | (h_mant << 13));
#endif
}

ACG_HD inline float gpu_round_fp16_clamped(float v) {
    return gpu_fp16_to_float(gpu_float_to_fp16_clamped(v));
}

// Per-channel Reinhard + piecewise sRGB transfer matching render.cu::display_reference()
// bit-for-bit on host and GPU (handles negative, NaN, and +Inf safely).
ACG_HD inline unsigned char gpu_display_byte(float linear) {
    if (!(linear > 0.0f)) return 0u;
    const float t = linear > 1.0f ? 1.0f - 1.0f / (1.0f + linear)
                                  : linear / (1.0f + linear);
    const float s = t <= 0.0031308f ? 12.92f * t : 1.055f * powf(t, 1.0f / 2.4f) - 0.055f;
    return static_cast<unsigned char>(255.0f * s + 0.5f);
}

// ---- Dirty-rect G-buffer upload planner (covers old_prev_rects U curr_rects) ----

struct DirtyRectPlan {
    acg_svgf::BallStampRect rects[32]{};
    int count = 0;
    bool full_frame = false;
    std::size_t total_pixels = 0;
};

inline DirtyRectPlan build_dirty_gbuffer_rects(
    int w, int h,
    const acg_svgf::BallStampRect* prev_rects,
    const acg_svgf::BallStampRect* curr_rects,
    int num_rects = 16,
    bool force_full = false) {
    DirtyRectPlan plan{};
    if (w <= 0 || h <= 0) return plan;
    const std::size_t frame_px = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (force_full || !prev_rects || !curr_rects || num_rects <= 0 || num_rects > 16) {
        plan.rects[0] = {0, w - 1, 0, h - 1};
        plan.count = 1;
        plan.full_frame = true;
        plan.total_pixels = frame_px;
        return plan;
    }

    auto push_clamped = [&](const acg_svgf::BallStampRect& rc) {
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
        const int x0 = (rc.x0 < 0) ? 0 : rc.x0;
        const int y0 = (rc.y0 < 0) ? 0 : rc.y0;
        const int x1 = (rc.x1 >= w) ? (w - 1) : rc.x1;
        const int y1 = (rc.y1 >= h) ? (h - 1) : rc.y1;
        if (x0 > x1 || y0 > y1) return;
        plan.rects[plan.count++] = {x0, x1, y0, y1};
    };

    for (int i = 0; i < num_rects; ++i) {
        push_clamped(prev_rects[i]);
        push_clamped(curr_rects[i]);
    }

    // Greedily merge pairs whose bounding union saves duplicate pixels or H2D call overhead.
    const std::size_t merge_slack_px = (frame_px / 256u < 256u) ? (frame_px / 256u) : 256u;
    auto rect_area = [](const acg_svgf::BallStampRect& r) -> std::size_t {
        return static_cast<std::size_t>(r.x1 - r.x0 + 1) *
               static_cast<std::size_t>(r.y1 - r.y0 + 1);
    };
    bool merged = true;
    while (merged && plan.count > 1) {
        merged = false;
        for (int i = 0; i < plan.count && !merged; ++i) {
            for (int j = i + 1; j < plan.count; ++j) {
                const acg_svgf::BallStampRect& a = plan.rects[i];
                const acg_svgf::BallStampRect& b = plan.rects[j];
                const acg_svgf::BallStampRect u{
                    (a.x0 < b.x0) ? a.x0 : b.x0,
                    (a.x1 > b.x1) ? a.x1 : b.x1,
                    (a.y0 < b.y0) ? a.y0 : b.y0,
                    (a.y1 > b.y1) ? a.y1 : b.y1
                };
                if (rect_area(u) <= rect_area(a) + rect_area(b) + merge_slack_px) {
                    plan.rects[i] = u;
                    plan.rects[j] = plan.rects[--plan.count];
                    merged = true;
                    break;
                }
            }
        }
    }

    std::size_t total_px = 0;
    for (int i = 0; i < plan.count; ++i) total_px += rect_area(plan.rects[i]);
    if (total_px * 4u >= frame_px * 3u) {
        plan.rects[0] = {0, w - 1, 0, h - 1};
        plan.count = 1;
        plan.full_frame = true;
        plan.total_pixels = frame_px;
        return plan;
    }
    plan.total_pixels = total_px;
    return plan;
}

inline void copy_dirty_gbuffer_host(
    acg_svgf::GBufferPixel* dst,
    const acg_svgf::GBufferPixel* src,
    int w, int h,
    const DirtyRectPlan& plan) {
    if (!dst || !src || w <= 0 || h <= 0 || plan.count <= 0) return;
    const std::size_t sw = static_cast<std::size_t>(w);
    if (plan.full_frame) {
        std::memcpy(dst, src, sw * static_cast<std::size_t>(h) * sizeof(acg_svgf::GBufferPixel));
        return;
    }
    for (int k = 0; k < plan.count; ++k) {
        const acg_svgf::BallStampRect& rc = plan.rects[k];
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
        const std::size_t row_bytes =
            static_cast<std::size_t>(rc.x1 - rc.x0 + 1) * sizeof(acg_svgf::GBufferPixel);
        for (int y = rc.y0; y <= rc.y1; ++y) {
            const std::size_t off = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(rc.x0);
            std::memcpy(dst + off, src + off, row_bytes);
        }
    }
}

inline void copy_dirty_mesh_ids_host(
    std::int16_t* dst_mesh_id,
    const acg_svgf::GBufferPixel* src_gbuf,
    int w, int h,
    const DirtyRectPlan& plan) {
    if (!dst_mesh_id || !src_gbuf || w <= 0 || h <= 0 || plan.count <= 0) return;
    const std::size_t sw = static_cast<std::size_t>(w);
    if (plan.full_frame) {
        const std::size_t n = sw * static_cast<std::size_t>(h);
        for (std::size_t i = 0; i < n; ++i) dst_mesh_id[i] = src_gbuf[i].mesh_id;
        return;
    }
    for (int k = 0; k < plan.count; ++k) {
        const acg_svgf::BallStampRect& rc = plan.rects[k];
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
        for (int y = rc.y0; y <= rc.y1; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * sw;
            for (int x = rc.x0; x <= rc.x1; ++x) {
                const std::size_t idx = row + static_cast<std::size_t>(x);
                dst_mesh_id[idx] = src_gbuf[idx].mesh_id;
            }
        }
    }
}

#ifdef __CUDACC__
inline cudaError_t upload_dirty_gbuffer_cuda(
    acg_svgf::GBufferPixel* d_dst,
    const acg_svgf::GBufferPixel* h_src,
    int w, int h,
    const DirtyRectPlan& plan,
    cudaStream_t stream = 0) {
    if (!d_dst || !h_src || w <= 0 || h <= 0 || plan.count <= 0) return cudaSuccess;
    const std::size_t pitch = static_cast<std::size_t>(w) * sizeof(acg_svgf::GBufferPixel);
    if (plan.full_frame) {
        return cudaMemcpyAsync(d_dst, h_src,
                               static_cast<std::size_t>(h) * pitch,
                               cudaMemcpyHostToDevice, stream);
    }
    for (int k = 0; k < plan.count; ++k) {
        const acg_svgf::BallStampRect& rc = plan.rects[k];
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
        const std::size_t off = static_cast<std::size_t>(rc.y0) * static_cast<std::size_t>(w) +
                                static_cast<std::size_t>(rc.x0);
        const std::size_t width_bytes =
            static_cast<std::size_t>(rc.x1 - rc.x0 + 1) * sizeof(acg_svgf::GBufferPixel);
        const std::size_t height_rows = static_cast<std::size_t>(rc.y1 - rc.y0 + 1);
        cudaError_t err = cudaSuccess;
        if (rc.x0 == 0 && rc.x1 == w - 1) {
            err = cudaMemcpyAsync(d_dst + off, h_src + off,
                                  height_rows * pitch, cudaMemcpyHostToDevice, stream);
        } else if (height_rows == 1u) {
            err = cudaMemcpyAsync(d_dst + off, h_src + off,
                                  width_bytes, cudaMemcpyHostToDevice, stream);
        } else {
            err = cudaMemcpy2DAsync(d_dst + off, pitch,
                                    h_src + off, pitch,
                                    width_bytes, height_rows,
                                    cudaMemcpyHostToDevice, stream);
        }
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}
#endif

// Compact 8-byte FP16 working color struct for half-bandwidth GPU a-trous ping-pong buffers.
struct alignas(8) GpuColor16 {
    std::uint16_t r, g, b, lum;
};
static_assert(std::is_trivially_copyable_v<GpuColor16> && sizeof(GpuColor16) == 8,
              "GpuColor16 must be trivially copyable and 8 bytes");

template<bool UseFp16>
using GpuWorkingColor = std::conditional_t<UseFp16, GpuColor16, acg_svgf::AtrousColor>;

ACG_HD inline acg_svgf::AtrousColor unpack_gpu_color(const acg_svgf::AtrousColor& c) {
    return c;
}

ACG_HD inline acg_svgf::AtrousColor unpack_gpu_color(const GpuColor16& c) {
    return {gpu_fp16_to_float(c.r), gpu_fp16_to_float(c.g),
            gpu_fp16_to_float(c.b), gpu_fp16_to_float(c.lum)};
}

ACG_HD inline void pack_gpu_color(acg_svgf::AtrousColor* dst, float r, float g, float b, float lum) {
    *dst = {r, g, b, lum};
}

ACG_HD inline void pack_gpu_color(GpuColor16* dst, float r, float g, float b, float lum) {
    *dst = {gpu_float_to_fp16_clamped(r), gpu_float_to_fp16_clamped(g),
            gpu_float_to_fp16_clamped(b), gpu_float_to_fp16_clamped(lum)};
}

// Optional Wave-3 GPU SVGF extensions (backward-compatible default = all off).
struct GpuSvgfExtOptions {
    bool glass_temporal = false;
    int glass_temporal_cap[2] = {0, 0}; // [0]=slot 6 (clear), [1]=slot 9 (amber)
    bool ball_temporal = false;
    int ball_temporal_cap[16] = {};     // per-slot cap (0..15) for opaque balls (mid=100+slot, !is_glass)
    int adaptive_levels = 0;            // 0=off, 1=skip lvl>=1, 2=+skip lvl>=0
    std::uint32_t adaptive_lvl1_mask = (1u << 0) | (1u << 12);
    std::uint32_t adaptive_lvl0_mask = (1u << 0);
};

// Pure ACG_HD per-pixel RT-adaptive SPP/Sobol/PathControl budget matching CPU render_row_fast().
ACG_HD inline void gpu_rt_adaptive_budget(
    const acg_svgf::GBufferPixel& gb,
    bool is_ball_halo,
    bool unocc_cell,
    int base_spp,
    int rt_adaptive,
    int rt_glass_spp,
    int rt_ball_spp,
    bool random_light,
    bool base_sobol,
    const acg_scene_detail::PathControl& base_pc,
    int& out_spp,
    bool& out_sobol,
    acg_scene_detail::PathControl& out_pc) {
    using namespace acg_scene_detail;
    constexpr std::int16_t svgf_mesh_felt = 0;
    constexpr std::int16_t svgf_mesh_timber = static_cast<std::int16_t>(1 + static_cast<int>(Timber));
    constexpr std::int16_t svgf_mesh_floor = static_cast<std::int16_t>(1 + static_cast<int>(Floor));
    constexpr std::int16_t svgf_mesh_cushion = static_cast<std::int16_t>(1 + static_cast<int>(CushionCloth));
    int px_spp = base_spp;
    bool px_sobol = base_sobol;
    PathControl px_pc = base_pc;
    const std::int16_t mid = gb.mesh_id;
    if (rt_adaptive > 0) {
        const bool low_var = (mid == svgf_mesh_floor) || (mid == svgf_mesh_felt && unocc_cell) ||
            (rt_adaptive >= 2 && (mid == svgf_mesh_timber || mid == svgf_mesh_cushion));
        if (low_var) px_spp = 1;
    }
    if (gb.is_glass && rt_glass_spp > 0) {
        if (rt_glass_spp > px_spp) px_spp = rt_glass_spp;
        if (rt_ball_spp > px_spp && mid >= 100 && mid != 106 && mid != 109) px_spp = rt_ball_spp;
        px_sobol = !random_light;
        px_pc = PathControl{3, 0, 0, base_pc.glass_split, base_pc.area_stratify, 0,
                            base_pc.unocc_area_spp, base_pc.unocc_timber, base_pc.analytic_stratify,
                            base_pc.bounce_stbn, base_pc.rr_mode};
    } else if (rt_ball_spp > 0 && ((mid >= 100 && !gb.is_glass) || is_ball_halo)) {
        if (rt_ball_spp > px_spp) px_spp = rt_ball_spp;
        px_sobol = !random_light;
        const int rr = (base_pc.rr_start > 1) ? static_cast<int>(base_pc.rr_start) : 1;
        px_pc = PathControl{rr, 0, 0, base_pc.glass_split, base_pc.area_stratify, 0,
                            base_pc.unocc_area_spp, base_pc.unocc_timber, base_pc.analytic_stratify,
                            base_pc.bounce_stbn, base_pc.rr_mode};
    }
    out_spp = px_spp;
    out_sobol = px_sobol;
    out_pc = px_pc;
}

// ---- Pass 1: Demodulation, G-buffer packing & amortized -1.f sentinel detection ----

ACG_HD inline void gpu_svgf_demod_pixel(
    int x, int y, int w,
    const float* linear_rgb,
    const acg_svgf::GBufferPixel* gbuf,
    const std::uint8_t* static_safe,
    bool has_prev,
    const std::int16_t* prev_mesh_id,
    const acg_svgf::HistoryPixel* prev_hist,
    acg_svgf::AtrousColor* irrad,
    acg_svgf::AtrousGeom* geom,
    std::int16_t* mesh_id,
    std::uint8_t* flags) {
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                          static_cast<std::size_t>(x);
    const acg_svgf::GBufferPixel g = gbuf[i];
    const float raw_r = linear_rgb[3 * i + 0];
    std::uint8_t flg = static_cast<std::uint8_t>((g.demodulate ? 1u : 0u) | (g.is_glass ? 2u : 0u));
    if (static_safe && has_prev && static_safe[i] && raw_r < 0.f && gpu_isfinite(raw_r) &&
        g.mesh_id >= 0 && g.mesh_id < 100 && !g.is_glass &&
        prev_mesh_id && prev_mesh_id[i] == g.mesh_id &&
        prev_hist && prev_hist[i].history_len > 0.f) {
        const acg_svgf::HistoryPixel ph = prev_hist[i];
        irrad[i] = {ph.r, ph.g, ph.b, gpu_luma(ph.r, ph.g, ph.b)};
        flg = static_cast<std::uint8_t>(flg | 0x10u);
    } else {
        const float raw_g = linear_rgb[3 * i + 1];
        const float raw_b = linear_rgb[3 * i + 2];
        const float r  = gpu_isfinite(raw_r) ? gpu_max0(raw_r) : 0.f;
        const float gr = gpu_isfinite(raw_g) ? gpu_max0(raw_g) : 0.f;
        const float b  = gpu_isfinite(raw_b) ? gpu_max0(raw_b) : 0.f;
        float ir = r, ig = gr, ib = b;
        if (g.demodulate) {
            ir = gpu_safe_div(r, g.ar);
            ig = gpu_safe_div(gr, g.ag);
            ib = gpu_safe_div(b, g.ab);
        }
        irrad[i] = {ir, ig, ib, gpu_luma(ir, ig, ib)};
    }
    geom[i] = {g.nx, g.ny, g.nz, g.depth};
    mesh_id[i] = g.mesh_id;
    flags[i] = flg;
}

// ---- Pass 2: Depth gradient, temporal reprojection, variance clamp & moment accumulation ----

template<bool UseFp16 = false>
ACG_HD inline void gpu_svgf_temporal_pixel(
    int x, int y, int w, int h,
    int mode,
    bool has_prev,
    const float ball_dx[16],
    const float ball_dy[16],
    const acg_svgf::AtrousColor* irrad,
    const acg_svgf::AtrousGeom* geom,
    const std::int16_t* mesh_id,
    std::uint8_t* flags,
    float* grad_z,
    const acg_svgf::AtrousGeom* prev_geom,
    const std::int16_t* prev_mesh_id,
    const acg_svgf::HistoryPixel* prev_hist,
    acg_svgf::HistoryPixel* next_hist,
    GpuWorkingColor<UseFp16>* ping_col,
    float* ping_var,
    const std::uint8_t* static_safe = nullptr,
    float static_alpha_min = 0.05f,
    int glass_temporal = 0,
    const int* glass_temporal_cap = nullptr,
    int ball_temporal = 0,
    const int* ball_temporal_cap = nullptr,
    int adaptive_levels = 0,
    std::uint32_t adaptive_lvl1_mask = 0u,
    std::uint32_t adaptive_lvl0_mask = 0u) {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const std::int16_t mid = mesh_id[i];
    std::uint8_t flg = flags[i];
    const bool is_glass = (flg & 2u) != 0u;
    const bool is_ball_bypass = (ball_temporal != 0) && (mid >= 100) && !is_glass;
    const bool is_bypass = is_glass || is_ball_bypass;
    const bool skip_amort = (flg & 0x10u) != 0u;
    // Clear 0x90u after consuming Pass-1 amortized skip bit so Pass-4 adaptive skip_mask bits never collide.
    flg = static_cast<std::uint8_t>(flg & ~0x90u);

    float gz = 0.f;
    if (mid >= 0) {
        const float cd = geom[i].depth;
        if (x + 1 < w && mesh_id[i + 1] == mid) {
            const float d = fabsf(geom[i + 1].depth - cd);
            if (d > gz) gz = d;
        }
        if (x > 0 && mesh_id[i - 1] == mid) {
            const float d = fabsf(geom[i - 1].depth - cd);
            if (d > gz) gz = d;
        }
        if (y + 1 < h && mesh_id[i + sw] == mid) {
            const float d = fabsf(geom[i + sw].depth - cd);
            if (d > gz) gz = d;
        }
        if (y > 0 && mesh_id[i - sw] == mid) {
            const float d = fabsf(geom[i - sw].depth - cd);
            if (d > gz) gz = d;
        }
    }
    grad_z[i] = gz;

    bool uniform_3x3 = false;
    if (y > 0 && y + 1 < h && x > 0 && x + 1 < w && mid >= 0 && !is_bypass) {
        const std::int16_t* const r0 = mesh_id + i - sw;
        const std::int16_t* const r1 = mesh_id + i;
        const std::int16_t* const r2 = mesh_id + i + sw;
        const int diff = (r0[-1] ^ mid) | (r0[0] ^ mid) | (r0[1] ^ mid) |
                         (r1[-1] ^ mid) |                 (r1[1] ^ mid) |
                         (r2[-1] ^ mid) | (r2[0] ^ mid) | (r2[1] ^ mid);
        if (diff == 0) {
            uniform_3x3 = true;
            flg = static_cast<std::uint8_t>(flg | 8u);
        }
    }

    const acg_svgf::AtrousColor cur_ir = irrad[i];
    const float cr = cur_ir.r, cg = cur_ir.g, cb = cur_ir.b, clum = cur_ir.lum;

    bool valid_hist = false;
    float pr = 0.f, pg = 0.f, pb = 0.f, pm1 = 0.f, pm2 = 0.f, plen = 0.f;
    if (has_prev && prev_mesh_id && prev_geom && prev_hist && mid >= 0 && !is_bypass) {
        const acg_svgf::AtrousGeom cur_g = geom[i];
        const float z_tol = gpu_max(0.025f, 3.0f * gz);
        if (mid < 100) {
            if (prev_mesh_id[i] == mid) {
                const acg_svgf::AtrousGeom pgeom = prev_geom[i];
                if (fabsf(pgeom.depth - cur_g.depth) <= z_tol) {
                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                    if (ndot >= 0.90f) {
                        const acg_svgf::HistoryPixel hp = prev_hist[i];
                        if (hp.history_len > 0.f) {
                            pr = hp.r; pg = hp.g; pb = hp.b;
                            pm1 = hp.m1; pm2 = hp.m2; plen = hp.history_len;
                            valid_hist = true;
                        }
                    }
                }
            }
        } else {
            const int slot = mid - 100;
            float px = static_cast<float>(x), py = static_cast<float>(y);
            if (slot < 16 && ball_dx && ball_dy) {
                px -= ball_dx[slot];
                py -= ball_dy[slot];
            }
            const int x0 = static_cast<int>(floorf(px));
            const int y0 = static_cast<int>(floorf(py));
            const float fx = px - static_cast<float>(x0);
            const float fy = py - static_cast<float>(y0);
            const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                                 (1.f - fx) * fy, fx * fy};
            const int ox[4] = {0, 1, 0, 1};
            const int oy[4] = {0, 0, 1, 1};
            float wsum = 0.f;
            for (int k = 0; k < 4; ++k) {
                const int sx = x0 + ox[k], sy = y0 + oy[k];
                if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
                const std::size_t si = static_cast<std::size_t>(sy) * sw + static_cast<std::size_t>(sx);
                if (prev_mesh_id[si] != mid) continue;
                const acg_svgf::AtrousGeom pgeom = prev_geom[si];
                if (fabsf(pgeom.depth - cur_g.depth) > z_tol) continue;
                const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                if (ndot < 0.90f) continue;
                const acg_svgf::HistoryPixel hp = prev_hist[si];
                if (hp.history_len <= 0.f) continue;
                const float wk = ws[k];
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

    const float s_alpha_min = (gpu_isfinite(static_alpha_min) &&
                               static_alpha_min > 0.f && static_alpha_min <= 1.f)
        ? static_alpha_min : 0.05f;
    const float s_var_floor = s_alpha_min / (2.f - s_alpha_min);
    const float s_hist_cap = (s_alpha_min < (1.f / 64.f))
        ? gpu_min(16384.f, gpu_max(64.f, ceilf(1.f / s_alpha_min)))
        : 64.f;
    const bool is_static_safe = (static_safe != nullptr && static_safe[i] != 0u &&
                                 mid >= 0 && mid < 100 && !is_glass);

    acg_svgf::HistoryPixel out{};
    if (glass_temporal && is_glass) {
        const int glass_cap0 = (glass_temporal_cap && glass_temporal_cap[0] > 1) ? glass_temporal_cap[0] : 1;
        const int glass_cap1 = (glass_temporal_cap && glass_temporal_cap[1] > 1) ? glass_temporal_cap[1] : 1;
        const int glass_halo_cap = (glass_cap0 < glass_cap1) ? glass_cap0 : glass_cap1;
        int gcap = 1;
        if (mid == 106) gcap = glass_cap0;
        else if (mid == 109) gcap = glass_cap1;
        else if (mid >= 0 && mid < 100) gcap = glass_halo_cap;
        else if (ball_temporal && mid >= 100 && mid < 116) {
            const int bc = (ball_temporal_cap && ball_temporal_cap[mid - 100] > 1)
                ? ball_temporal_cap[mid - 100] : 1;
            gcap = (bc < glass_halo_cap) ? bc : glass_halo_cap;
        }
        bool glass_ok = false;
        if (has_prev && prev_mesh_id && prev_geom && prev_hist &&
            gcap > 1 && mid >= 0 && prev_mesh_id[i] == mid) {
            const acg_svgf::HistoryPixel hp = prev_hist[i];
            // Negative history_len tags glass-originated history so non-glass pixels never read it
            // and glass/halo pixels never read non-glass SVGF history (zero extra VRAM buffers).
            if (hp.history_len < 0.f) {
                const acg_svgf::AtrousGeom pgeom = prev_geom[i];
                const acg_svgf::AtrousGeom cur_g = geom[i];
                const float z_tol = gpu_max(0.025f, 3.0f * gz);
                if (fabsf(pgeom.depth - cur_g.depth) <= z_tol) {
                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                    if (ndot >= 0.90f) {
                        const float prev_n = gpu_max(1.f, -hp.history_len);
                        const float new_n = gpu_min(prev_n + 1.f, static_cast<float>(gcap));
                        const float alpha = 1.f / new_n;
                        out.r = (1.f - alpha) * hp.r + alpha * cr;
                        out.g = (1.f - alpha) * hp.g + alpha * cg;
                        out.b = (1.f - alpha) * hp.b + alpha * cb;
                        const float olum = gpu_luma(out.r, out.g, out.b);
                        out.m1 = olum;
                        out.m2 = olum * olum;
                        out.history_len = -new_n;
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
    } else if (ball_temporal && is_ball_bypass) {
        const int slot = mid - 100;
        const int bcap = (slot >= 0 && slot < 16 && ball_temporal_cap && ball_temporal_cap[slot] > 1)
            ? ball_temporal_cap[slot] : 1;
        bool ball_ok = false;
        if (has_prev && prev_mesh_id && prev_geom && prev_hist &&
            bcap > 1 && prev_mesh_id[i] == mid) {
            const acg_svgf::HistoryPixel hp = prev_hist[i];
            // Negative history_len tags ball-bypass history so non-ball SVGF never reads it
            // and opaque balls never read spatially filtered SVGF history.
            if (hp.history_len < 0.f) {
                const acg_svgf::AtrousGeom pgeom = prev_geom[i];
                const acg_svgf::AtrousGeom cur_g = geom[i];
                const float z_tol = gpu_max(0.025f, 3.0f * gz);
                if (fabsf(pgeom.depth - cur_g.depth) <= z_tol) {
                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                    if (ndot >= 0.90f) {
                        const float prev_n = gpu_max(1.f, -hp.history_len);
                        const float new_n = gpu_min(prev_n + 1.f, static_cast<float>(bcap));
                        const float alpha = 1.f / new_n;
                        out.r = (1.f - alpha) * hp.r + alpha * cr;
                        out.g = (1.f - alpha) * hp.g + alpha * cg;
                        out.b = (1.f - alpha) * hp.b + alpha * cb;
                        const float olum = gpu_luma(out.r, out.g, out.b);
                        out.m1 = olum;
                        out.m2 = olum * olum;
                        out.history_len = -new_n;
                        ball_ok = true;
                    }
                }
            }
        }
        if (!ball_ok) {
            out.r = cr; out.g = cg; out.b = cb;
            out.m1 = clum; out.m2 = clum * clum;
            out.history_len = -1.f;
        }
    } else if (valid_hist) {
        if (skip_amort) {
            out = {pr, pg, pb, pm1, pm2, plen};
        } else if (is_static_safe) {
            const float new_len = gpu_min(plen + 1.f, s_hist_cap);
            const float alpha = gpu_max(s_alpha_min, 1.f / new_len);
            out.r = (1.f - alpha) * pr + alpha * cr;
            out.g = (1.f - alpha) * pg + alpha * cg;
            out.b = (1.f - alpha) * pb + alpha * cb;
            out.m1 = (1.f - alpha) * pm1 + alpha * clum;
            out.m2 = (1.f - alpha) * pm2 + alpha * clum * clum;
            out.history_len = new_len;
        } else {
            float hist_cap = 32.f;
            if (mode >= 2) {
                float sr = 0.f, sg = 0.f, sb = 0.f;
                float s2r = 0.f, s2g = 0.f, s2b = 0.f;
                int cnt = 0;
                if (uniform_3x3) {
                    const acg_svgf::AtrousColor* const c0 = irrad + i - sw;
                    const acg_svgf::AtrousColor* const c1 = irrad + i;
                    const acg_svgf::AtrousColor* const c2 = irrad + i + sw;
                    const acg_svgf::AtrousColor taps[9] = {
                        c0[-1], c0[0], c0[1],
                        c1[-1], c1[0], c1[1],
                        c2[-1], c2[0], c2[1]
                    };
                    for (int t = 0; t < 9; ++t) {
                        const acg_svgf::AtrousColor& v = taps[t];
                        sr += v.r; sg += v.g; sb += v.b;
                        s2r += v.r * v.r; s2g += v.g * v.g; s2b += v.b * v.b;
                    }
                    cnt = 9;
                } else {
                    const int y0_n = y > 0 ? y - 1 : 0;
                    const int y1_n = y + 1 < h ? y + 1 : h - 1;
                    const int x0_n = x > 0 ? x - 1 : 0;
                    const int x1_n = x + 1 < w ? x + 1 : w - 1;
                    for (int ny = y0_n; ny <= y1_n; ++ny) {
                        const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                        for (int nx = x0_n; nx <= x1_n; ++nx) {
                            const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                            if (mesh_id[ni] != mid) continue;
                            const acg_svgf::AtrousColor& v = irrad[ni];
                            sr += v.r; sg += v.g; sb += v.b;
                            s2r += v.r * v.r; s2g += v.g * v.g; s2b += v.b * v.b;
                            ++cnt;
                        }
                    }
                }
                if (cnt >= 3) {
                    const float inv_c = 1.f / static_cast<float>(cnt);
                    const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                    const float vr = sqrtf(gpu_max0(s2r * inv_c - mr * mr));
                    const float vg = sqrtf(gpu_max0(s2g * inv_c - mg * mg));
                    const float vb = sqrtf(gpu_max0(s2b * inv_c - mb * mb));
                    constexpr float gamma = 1.5f;
                    const float cr_cl = gpu_clamp(pr, mr - gamma * vr, mr + gamma * vr);
                    const float cg_cl = gpu_clamp(pg, mg - gamma * vg, mg + gamma * vg);
                    const float cb_cl = gpu_clamp(pb, mb - gamma * vb, mb + gamma * vb);
                    if (cr_cl != pr || cg_cl != pg || cb_cl != pb) {
                        pr = cr_cl; pg = cg_cl; pb = cb_cl;
                        const float plum = gpu_luma(pr, pg, pb);
                        pm1 = plum;
                        pm2 = plum * plum;
                        hist_cap = 4.f;
                    }
                }
            }
            const float new_len = gpu_min(plen + 1.f, hist_cap);
            const float alpha = gpu_max(0.20f, 1.f / new_len);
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
        flg = static_cast<std::uint8_t>(flg | 4u);
    }
    if (adaptive_levels > 0 && mid >= 0 && mid < 32 && !is_glass) {
        std::uint8_t af = 0u;
        if ((((adaptive_lvl1_mask >> mid) & 1u) != 0u) && out.history_len >= 8.f) af |= 0x10u;
        if (adaptive_levels >= 2 && (((adaptive_lvl0_mask >> mid) & 1u) != 0u) && out.history_len >= 12.f) af |= 0x90u;
        flg = static_cast<std::uint8_t>(flg | af);
    }
    flags[i] = flg;
    next_hist[i] = out;
    pack_gpu_color(ping_col + i, out.r, out.g, out.b, gpu_luma(out.r, out.g, out.b));
    float ovar = gpu_max0(out.m2 - out.m1 * out.m1);
    if (valid_hist && is_static_safe) {
        const float vscale = gpu_min(1.f, gpu_max(s_var_floor, 1.f / gpu_max(1.f, out.history_len)));
        ovar *= vscale;
    }
    ping_var[i] = ovar;
}

// ---- Pass 3: Spatial 3x3 moment estimation for short history (history_len < 4) ----

template<bool UseFp16 = false>
ACG_HD inline void gpu_svgf_short_hist_pixel(
    int x, int y, int w, int h,
    const acg_svgf::HistoryPixel* next_hist,
    const acg_svgf::AtrousGeom* geom,
    const std::int16_t* mesh_id,
    const std::uint8_t* flags,
    const float* grad_z,
    GpuWorkingColor<UseFp16>* ping_col,
    float* ping_var) {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    if ((flags[i] & 4u) == 0u) return;

    const acg_svgf::HistoryPixel cur = next_hist[i];
    const std::int16_t mid = mesh_id[i];
    const acg_svgf::AtrousGeom g = geom[i];
    const float inv_z_tol = 1.f / gpu_max(0.02f, 3.0f * grad_z[i]);

    float wsum = 0.f, m1 = 0.f, m2 = 0.f;
    float sr = 0.f, sg = 0.f, sb = 0.f;
    const int y0 = y > 0 ? y - 1 : 0;
    const int y1 = y + 1 < h ? y + 1 : h - 1;
    const int x0 = x > 0 ? x - 1 : 0;
    const int x1 = x + 1 < w ? x + 1 : w - 1;
    for (int ny = y0; ny <= y1; ++ny) {
        const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
        for (int nx = x0; nx <= x1; ++nx) {
            const std::size_t ni = n_row + static_cast<std::size_t>(nx);
            if (mesh_id[ni] != mid) continue;
            const acg_svgf::AtrousGeom ng = geom[ni];
            const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
            float wn = gpu_pow128(gpu_max0(ndot));
            if (g.nx == ng.nx && g.ny == ng.ny && g.nz == ng.nz && ndot >= 0.9999f) wn = 1.f;
            const float wz = (g.depth == ng.depth)
                ? 1.f
                : gpu_fast_exp_neg(fabsf(g.depth - ng.depth) * inv_z_tol);
            const float w_ij = wz * wn;
            const acg_svgf::HistoryPixel nh = next_hist[ni];
            const float nl = gpu_luma(nh.r, nh.g, nh.b);
            sr += w_ij * nh.r; sg += w_ij * nh.g; sb += w_ij * nh.b;
            m1 += w_ij * nl; m2 += w_ij * nl * nl;
            wsum += w_ij;
        }
    }
    if (wsum > 1.e-5f) {
        const float inv = 1.f / wsum;
        const float mean1 = m1 * inv;
        const float var = gpu_max0(m2 * inv - mean1 * mean1);
        ping_var[i] = var * (4.f / gpu_max(1.f, cur.history_len));
        const float rr = sr * inv, rg = sg * inv, rb = sb * inv;
        pack_gpu_color(ping_col + i, rr, rg, rb, gpu_luma(rr, rg, rb));
    }
}

// ---- Pass 4a: 3x3 Gaussian variance pre-filter ----

ACG_HD inline void gpu_svgf_smooth_var_pixel(
    int x, int y, int w, int h,
    const float* src_var,
    const std::int16_t* mesh_id,
    const std::uint8_t* flags,
    float* smooth_var,
    int ball_temporal = 0,
    std::uint8_t skip_mask = 0u) {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const std::uint8_t flg = flags[i];
    if (skip_mask && (flg & skip_mask) != 0u) return;
    if ((flg & 8u) != 0u) {
        const float* const v0 = src_var + i - sw;
        const float* const v1 = src_var + i;
        const float* const v2 = src_var + i + sw;
        smooth_var[i] = 0.25f * v1[0] +
                        0.125f * (v0[0] + v1[-1] + v1[1] + v2[0]) +
                        0.0625f * (v0[-1] + v0[1] + v2[-1] + v2[1]);
        return;
    }
    const std::int16_t mid = mesh_id[i];
    if (mid < 0 || (flg & 2u) != 0u || (ball_temporal && mid >= 100)) {
        smooth_var[i] = src_var[i];
        return;
    }
    constexpr float g_var[3] = {1.f / 4.f, 1.f / 8.f, 1.f / 16.f};
    const int y0 = y > 0 ? y - 1 : 0;
    const int y1 = y + 1 < h ? y + 1 : h - 1;
    const int x0 = x > 0 ? x - 1 : 0;
    const int x1 = x + 1 < w ? x + 1 : w - 1;
    float fv = 0.f, vw = 0.f;
    for (int ny = y0; ny <= y1; ++ny) {
        const int ady = gpu_iabs(ny - y);
        const std::size_t ro = static_cast<std::size_t>(ny) * sw;
        for (int nx = x0; nx <= x1; ++nx) {
            const std::size_t ni = ro + static_cast<std::size_t>(nx);
            if (mesh_id[ni] != mid) continue;
            const float kw = g_var[ady + gpu_iabs(nx - x)];
            fv += kw * src_var[ni];
            vw += kw;
        }
    }
    smooth_var[i] = (vw > 0.f) ? (fv / vw) : src_var[i];
}

// ---- Pass 4b: Separable 1D-H a-trous wavelet filter (Radius=1 -> k=3, Radius=2 -> k=5) ----

template<int Radius, bool WriteVar = true, bool UseFp16 = false>
ACG_HD inline void gpu_svgf_atrous_h_pixel(
    int x, int y, int w, int h, int step,
    const GpuWorkingColor<UseFp16>* src_col,
    GpuWorkingColor<UseFp16>* dst_col,
    const float* src_var,
    float* dst_var,
    const float* smooth_var,
    const acg_svgf::AtrousGeom* geom,
    const std::int16_t* mesh_id,
    const std::uint8_t* flags,
    const float* grad_z,
    int ball_temporal = 0,
    std::uint8_t skip_mask = 0u) {
    static_assert(Radius == 1 || Radius == 2, "Radius must be 1 (k=3) or 2 (k=5)");
    constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                             Radius == 1 ? 0.25f : 1.f / 4.f,
                             Radius == 1 ? 0.f : 1.f / 16.f};
    constexpr float w0 = k1[0];
    const std::size_t row_i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
    const std::size_t i = row_i + static_cast<std::size_t>(x);
    const std::int16_t mid = mesh_id[i];
    const std::uint8_t flg = flags[i];

    // Adaptive level bypass: pass through center color/var whenever any vertical neighbor in V-pass
    // is non-skipped so V-pass reads valid intermediate data (matching CPU svgf.h).
    if (skip_mask && (flg & skip_mask) != 0u) {
        if constexpr (Radius == 1) {
            const std::size_t sw = static_cast<std::size_t>(step) * static_cast<std::size_t>(w);
            if ((y < step || (flags[i - sw] & skip_mask) != 0u) &&
                (y + step >= h || (flags[i + sw] & skip_mask) != 0u)) {
                return;
            }
        }
        dst_col[i] = src_col[i];
        if constexpr (WriteVar) dst_var[i] = src_var[i];
        return;
    }
    (void)h;

    // Strict miss, glass, and ball_temporal opaque-ball bypass.
    if (mid < 0 || (flg & 2u) != 0u || (ball_temporal && mid >= 100)) {
        dst_col[i] = src_col[i];
        if constexpr (WriteVar) dst_var[i] = src_var[i];
        return;
    }

    const acg_svgf::AtrousColor cc = unpack_gpu_color(src_col[i]);
    const float sigma_l = 4.0f * sqrtf(gpu_max0(smooth_var[i])) + 1.e-4f;
    const float inv_phi_l = ((flg & 1u) ? 1.f : 2.f) / sigma_l;

    float sum_r = w0 * cc.r, sum_g = w0 * cc.g, sum_b = w0 * cc.b;
    float sum_v = 0.f;
    if constexpr (WriteVar) sum_v = (w0 * w0) * src_var[i];
    float sum_w = w0;

    const float gz = grad_z[i];
    const acg_svgf::AtrousGeom g = geom[i];

    for (int dx = -Radius; dx <= Radius; ++dx) {
        if (dx == 0) continue;
        const int nx = x + dx * step;
        if (nx < 0 || nx >= w) continue;
        const std::size_t ni = row_i + static_cast<std::size_t>(nx);
        if (mesh_id[ni] != mid) continue;
        const acg_svgf::AtrousGeom ng = geom[ni];
        const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
        if (ndot < 0.80f) continue;
        const float wn = (g.nx == ng.nx && g.ny == ng.ny && g.nz == ng.nz && ndot >= 0.9999f)
            ? 1.f : gpu_pow128(ndot);
        const acg_svgf::AtrousColor nc = unpack_gpu_color(src_col[ni]);
        const int adx = gpu_iabs(dx);
        const float z_term = (g.depth == ng.depth)
            ? 0.f
            : (fabsf(g.depth - ng.depth) / (gz * static_cast<float>(adx * step) + 1.e-4f));
        const float expo = z_term + fabsf(cc.lum - nc.lum) * inv_phi_l;
        if (expo >= 16.f) continue;
        const float w_tap = k1[adx] * wn * gpu_fast_exp_neg(expo);
        sum_r += w_tap * nc.r;
        sum_g += w_tap * nc.g;
        sum_b += w_tap * nc.b;
        if constexpr (WriteVar) sum_v += (w_tap * w_tap) * src_var[ni];
        sum_w += w_tap;
    }

    const float inv_w = 1.f / sum_w;
    const float dr = sum_r * inv_w, dg = sum_g * inv_w, db = sum_b * inv_w;
    pack_gpu_color(dst_col + i, dr, dg, db, gpu_luma(dr, dg, db));
    if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
}

// ---- Pass 4c: Separable 1D-V a-trous wavelet filter + optional fused remodulation & history writeback ----

namespace detail {

template<bool FuseRemod, bool UseFp16>
ACG_HD inline void store_atrous_v_pixel(
    std::size_t i,
    std::int16_t mid,
    std::uint8_t flg,
    float dr, float dg, float db,
    GpuWorkingColor<UseFp16>* dst_col,
    bool write_history,
    const std::uint8_t* static_safe,
    acg_svgf::HistoryPixel* next_hist,
    float* linear_rgb,
    const acg_svgf::GBufferPixel* gbuf,
    unsigned char* out_rgb8 = nullptr,
    int glass_temporal = 0,
    int ball_temporal = 0) {
    if constexpr (FuseRemod) {
        const acg_svgf::GBufferPixel gb = gbuf[i];
        float out_r = dr, out_g = dg, out_b = db;
        if (gb.demodulate) {
            if constexpr (UseFp16) {
                out_r = dr * gpu_round_fp16_clamped(gb.ar);
                out_g = dg * gpu_round_fp16_clamped(gb.ag);
                out_b = db * gpu_round_fp16_clamped(gb.ab);
            } else {
                out_r = dr * gb.ar;
                out_g = dg * gb.ag;
                out_b = db * gb.ab;
            }
        }
        if (out_rgb8) {
            out_rgb8[3 * i + 0] = gpu_display_byte(out_r);
            out_rgb8[3 * i + 1] = gpu_display_byte(out_g);
            out_rgb8[3 * i + 2] = gpu_display_byte(out_b);
        } else {
            linear_rgb[3 * i + 0] = out_r;
            linear_rgb[3 * i + 1] = out_g;
            linear_rgb[3 * i + 2] = out_b;
        }
    } else {
        pack_gpu_color(dst_col + i, dr, dg, db, gpu_luma(dr, dg, db));
    }
    if (write_history && next_hist) {
        if ((glass_temporal && (flg & 2u) != 0u) ||
            (ball_temporal && mid >= 100 && (flg & 2u) == 0u)) {
            // Keep exact FP32 temporal EMA written in Pass 2 without FP16 round-trip.
        } else if (!static_safe || !static_safe[i] || mid < 0 || mid >= 100 || (flg & 2u) != 0u) {
            next_hist[i].r = dr;
            next_hist[i].g = dg;
            next_hist[i].b = db;
        }
    }
}

} // namespace detail

template<int Radius, bool WriteVar = true, bool FuseRemod = false, bool UseFp16 = false>
ACG_HD inline void gpu_svgf_atrous_v_pixel(
    int x, int y, int w, int h, int step,
    const GpuWorkingColor<UseFp16>* h_col,
    GpuWorkingColor<UseFp16>* dst_col,
    const float* h_var,
    float* dst_var,
    const float* smooth_var,
    const acg_svgf::AtrousGeom* geom,
    const std::int16_t* mesh_id,
    const std::uint8_t* flags,
    const float* grad_z,
    bool write_history,
    const std::uint8_t* static_safe,
    acg_svgf::HistoryPixel* next_hist,
    float* linear_rgb,
    const acg_svgf::GBufferPixel* gbuf,
    unsigned char* out_rgb8 = nullptr,
    int glass_temporal = 0,
    int ball_temporal = 0,
    std::uint8_t skip_mask = 0u) {
    static_assert(Radius == 1 || Radius == 2, "Radius must be 1 (k=3) or 2 (k=5)");
    constexpr float k1[3] = {Radius == 1 ? 0.5f : 3.f / 8.f,
                             Radius == 1 ? 0.25f : 1.f / 4.f,
                             Radius == 1 ? 0.f : 1.f / 16.f};
    constexpr float w0 = k1[0];
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const std::int16_t mid = mesh_id[i];
    const std::uint8_t flg = flags[i];

    // Adaptive level bypass: dst_col/dst_var is the in-place ping buffer (pre-H-pass src), so it
    // already holds the exact unfiltered pixel value and next_hist already holds exact FP32 Pass-2 history.
    if (skip_mask && (flg & skip_mask) != 0u) {
        if constexpr (FuseRemod) {
            const acg_svgf::AtrousColor cc = unpack_gpu_color(dst_col ? dst_col[i] : h_col[i]);
            detail::store_atrous_v_pixel<true, UseFp16>(
                i, mid, flg, cc.r, cc.g, cc.b, dst_col,
                false, static_safe, next_hist, linear_rgb, gbuf, out_rgb8,
                glass_temporal, ball_temporal);
        }
        return;
    }

    // Strict miss, glass, and ball_temporal opaque-ball bypass.
    if (mid < 0 || (flg & 2u) != 0u || (ball_temporal && mid >= 100)) {
        if constexpr (FuseRemod) {
            if (next_hist && ((glass_temporal && (flg & 2u) != 0u) ||
                              (ball_temporal && mid >= 100 && (flg & 2u) == 0u))) {
                const acg_svgf::HistoryPixel nh = next_hist[i];
                const acg_svgf::GBufferPixel gb = gbuf[i];
                float out_r = nh.r, out_g = nh.g, out_b = nh.b;
                if (gb.demodulate) {
                    out_r *= gb.ar;
                    out_g *= gb.ag;
                    out_b *= gb.ab;
                }
                if (out_rgb8) {
                    out_rgb8[3 * i + 0] = gpu_display_byte(out_r);
                    out_rgb8[3 * i + 1] = gpu_display_byte(out_g);
                    out_rgb8[3 * i + 2] = gpu_display_byte(out_b);
                } else {
                    linear_rgb[3 * i + 0] = out_r;
                    linear_rgb[3 * i + 1] = out_g;
                    linear_rgb[3 * i + 2] = out_b;
                }
                if constexpr (WriteVar) dst_var[i] = h_var[i];
                return;
            }
        }
        const acg_svgf::AtrousColor cc = unpack_gpu_color(h_col[i]);
        detail::store_atrous_v_pixel<FuseRemod, UseFp16>(
            i, mid, flg, cc.r, cc.g, cc.b, dst_col,
            write_history, static_safe, next_hist, linear_rgb, gbuf, out_rgb8,
            glass_temporal, ball_temporal);
        if constexpr (WriteVar) dst_var[i] = h_var[i];
        return;
    }

    const acg_svgf::AtrousColor cc = unpack_gpu_color(h_col[i]);
    const float sigma_l = 4.0f * sqrtf(gpu_max0(smooth_var[i])) + 1.e-4f;
    const float inv_phi_l = ((flg & 1u) ? 1.f : 2.f) / sigma_l;

    float sum_r = w0 * cc.r, sum_g = w0 * cc.g, sum_b = w0 * cc.b;
    float sum_v = 0.f;
    if constexpr (WriteVar) sum_v = (w0 * w0) * h_var[i];
    float sum_w = w0;

    const float gz = grad_z[i];
    const acg_svgf::AtrousGeom g = geom[i];

    for (int dy = -Radius; dy <= Radius; ++dy) {
        if (dy == 0) continue;
        const int ny = y + dy * step;
        if (ny < 0 || ny >= h) continue;
        const std::size_t ni = static_cast<std::size_t>(ny) * sw + static_cast<std::size_t>(x);
        if (mesh_id[ni] != mid) continue;
        const acg_svgf::AtrousGeom ng = geom[ni];
        const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
        if (ndot < 0.80f) continue;
        const float wn = (g.nx == ng.nx && g.ny == ng.ny && g.nz == ng.nz && ndot >= 0.9999f)
            ? 1.f : gpu_pow128(ndot);
        const acg_svgf::AtrousColor nc = unpack_gpu_color(h_col[ni]);
        const int ady = gpu_iabs(dy);
        const float z_term = (g.depth == ng.depth)
            ? 0.f
            : (fabsf(g.depth - ng.depth) / (gz * static_cast<float>(ady * step) + 1.e-4f));
        const float expo = z_term + fabsf(cc.lum - nc.lum) * inv_phi_l;
        if (expo >= 16.f) continue;
        const float w_tap = k1[ady] * wn * gpu_fast_exp_neg(expo);
        sum_r += w_tap * nc.r;
        sum_g += w_tap * nc.g;
        sum_b += w_tap * nc.b;
        if constexpr (WriteVar) sum_v += (w_tap * w_tap) * h_var[ni];
        sum_w += w_tap;
    }

    const float inv_w = 1.f / sum_w;
    detail::store_atrous_v_pixel<FuseRemod, UseFp16>(
        i, mid, flg, sum_r * inv_w, sum_g * inv_w, sum_b * inv_w, dst_col,
        write_history, static_safe, next_hist, linear_rgb, gbuf, out_rgb8,
        glass_temporal, ball_temporal);
    if constexpr (WriteVar) dst_var[i] = sum_v * (inv_w * inv_w);
}

// ---- Pass 5 fallback when levels <= 0: pure albedo remodulation (+ optional fused tonemap) ----

template<bool UseFp16 = false>
ACG_HD inline void gpu_svgf_remod_pixel(
    int x, int y, int w,
    const GpuWorkingColor<UseFp16>* src_col,
    const acg_svgf::GBufferPixel* gbuf,
    float* linear_rgb,
    unsigned char* out_rgb8 = nullptr,
    const acg_svgf::HistoryPixel* next_hist = nullptr,
    const std::int16_t* mesh_id = nullptr,
    const std::uint8_t* flags = nullptr,
    int glass_temporal = 0,
    int ball_temporal = 0) {
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                          static_cast<std::size_t>(x);
    const acg_svgf::GBufferPixel gb = gbuf[i];
    if (next_hist && mesh_id && flags) {
        const std::uint8_t flg = flags[i];
        if ((glass_temporal && (flg & 2u) != 0u) ||
            (ball_temporal && mesh_id[i] >= 100 && (flg & 2u) == 0u)) {
            const acg_svgf::HistoryPixel nh = next_hist[i];
            float out_r = nh.r, out_g = nh.g, out_b = nh.b;
            if (gb.demodulate) {
                out_r *= gb.ar;
                out_g *= gb.ag;
                out_b *= gb.ab;
            }
            if (out_rgb8) {
                out_rgb8[3 * i + 0] = gpu_display_byte(out_r);
                out_rgb8[3 * i + 1] = gpu_display_byte(out_g);
                out_rgb8[3 * i + 2] = gpu_display_byte(out_b);
            } else {
                linear_rgb[3 * i + 0] = out_r;
                linear_rgb[3 * i + 1] = out_g;
                linear_rgb[3 * i + 2] = out_b;
            }
            return;
        }
    }
    const acg_svgf::AtrousColor c = unpack_gpu_color(src_col[i]);
    float out_r = c.r, out_g = c.g, out_b = c.b;
    if (gb.demodulate) {
        if constexpr (UseFp16) {
            out_r = c.r * gpu_round_fp16_clamped(gb.ar);
            out_g = c.g * gpu_round_fp16_clamped(gb.ag);
            out_b = c.b * gpu_round_fp16_clamped(gb.ab);
        } else {
            out_r = c.r * gb.ar;
            out_g = c.g * gb.ag;
            out_b = c.b * gb.ab;
        }
    }
    if (out_rgb8) {
        out_rgb8[3 * i + 0] = gpu_display_byte(out_r);
        out_rgb8[3 * i + 1] = gpu_display_byte(out_g);
        out_rgb8[3 * i + 2] = gpu_display_byte(out_b);
    } else {
        linear_rgb[3 * i + 0] = out_r;
        linear_rgb[3 * i + 1] = out_g;
        linear_rgb[3 * i + 2] = out_b;
    }
}

// ---- __grid_constant__ SVGF kernel parameter block ----

struct alignas(16) CudaSvgfParams {
    float* linear_rgb = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::uint8_t* static_safe = nullptr;
    acg_svgf::AtrousColor* irrad = nullptr;
    acg_svgf::AtrousGeom* geom = nullptr;
    const acg_svgf::AtrousGeom* prev_geom = nullptr;
    std::int16_t* mesh_id = nullptr;
    const std::int16_t* prev_mesh_id = nullptr;
    std::uint8_t* flags = nullptr;
    float* grad_z = nullptr;
    const acg_svgf::HistoryPixel* prev_hist = nullptr;
    acg_svgf::HistoryPixel* next_hist = nullptr;
    void* src_col = nullptr;
    void* dst_col = nullptr;
    float* src_var = nullptr;
    float* dst_var = nullptr;
    float* smooth_var = nullptr;
    unsigned char* out_rgb8 = nullptr;

    int w = 0;
    int h = 0;
    int mode = 2;
    int step = 1;
    float static_alpha_min = 0.05f;
    std::uint8_t has_prev = 0;
    std::uint8_t write_history = 0;
    std::uint8_t use_fp16 = 0;
    std::uint8_t skip_mask = 0;
    int glass_temporal = 0;
    int ball_temporal = 0;
    int adaptive_levels = 0;
    std::uint32_t adaptive_lvl1_mask = 0u;
    std::uint32_t adaptive_lvl0_mask = 0u;
    int glass_temporal_cap[2] = {1, 1};
    int ball_temporal_cap[16] = {};
    float ball_dx[16] = {};
    float ball_dy[16] = {};
};

static_assert(std::is_trivially_copyable_v<CudaSvgfParams> &&
              sizeof(CudaSvgfParams) % 16 == 0 &&
              sizeof(CudaSvgfParams) <= 4096,
              "CudaSvgfParams must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

// ---- Tile-mapped kernel bodies shared by CUDA __global__ wrappers and ACG_CUDA_EMU ----

#if defined(__CUDACC__) || defined(ACG_CUDA_EMU)

namespace detail {

ACG_HD inline void kernel_body_demod(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_demod_pixel(x, y, p.w, p.linear_rgb, p.gbuf, p.static_safe,
                         p.has_prev != 0u, p.prev_mesh_id, p.prev_hist,
                         p.irrad, p.geom, p.mesh_id, p.flags);
}

template<bool UseFp16>
ACG_HD inline void kernel_body_temporal(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_temporal_pixel<UseFp16>(
        x, y, p.w, p.h, p.mode, p.has_prev != 0u, p.ball_dx, p.ball_dy,
        p.irrad, p.geom, p.mesh_id, p.flags, p.grad_z,
        p.prev_geom, p.prev_mesh_id, p.prev_hist, p.next_hist,
        static_cast<GpuWorkingColor<UseFp16>*>(p.src_col),
        p.src_var, p.static_safe, p.static_alpha_min,
        p.glass_temporal, p.glass_temporal_cap,
        p.ball_temporal, p.ball_temporal_cap,
        p.adaptive_levels, p.adaptive_lvl1_mask, p.adaptive_lvl0_mask);
}

template<bool UseFp16>
ACG_HD inline void kernel_body_short_hist(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_short_hist_pixel<UseFp16>(
        x, y, p.w, p.h, p.next_hist, p.geom, p.mesh_id, p.flags, p.grad_z,
        static_cast<GpuWorkingColor<UseFp16>*>(p.src_col), p.src_var);
}

ACG_HD inline void kernel_body_smooth_var(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_smooth_var_pixel(x, y, p.w, p.h, p.src_var, p.mesh_id, p.flags, p.smooth_var,
                              p.ball_temporal, p.skip_mask);
}

template<int Radius, bool WriteVar, bool UseFp16>
ACG_HD inline void kernel_body_atrous_h(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_atrous_h_pixel<Radius, WriteVar, UseFp16>(
        x, y, p.w, p.h, p.step,
        static_cast<const GpuWorkingColor<UseFp16>*>(p.src_col),
        static_cast<GpuWorkingColor<UseFp16>*>(p.dst_col),
        p.src_var, p.dst_var, p.smooth_var,
        p.geom, p.mesh_id, p.flags, p.grad_z,
        p.ball_temporal, p.skip_mask);
}

template<int Radius, bool WriteVar, bool FuseRemod, bool UseFp16>
ACG_HD inline void kernel_body_atrous_v(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_atrous_v_pixel<Radius, WriteVar, FuseRemod, UseFp16>(
        x, y, p.w, p.h, p.step,
        static_cast<const GpuWorkingColor<UseFp16>*>(p.dst_col),
        static_cast<GpuWorkingColor<UseFp16>*>(p.src_col),
        p.dst_var, p.src_var, p.smooth_var,
        p.geom, p.mesh_id, p.flags, p.grad_z,
        p.write_history != 0u, p.static_safe, p.next_hist,
        p.linear_rgb, p.gbuf, p.out_rgb8,
        p.glass_temporal, p.ball_temporal, p.skip_mask);
}

template<bool UseFp16>
ACG_HD inline void kernel_body_remod(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_remod_pixel<UseFp16>(
        x, y, p.w, static_cast<const GpuWorkingColor<UseFp16>*>(p.src_col),
        p.gbuf, p.linear_rgb, p.out_rgb8,
        p.next_hist, p.mesh_id, p.flags, p.glass_temporal, p.ball_temporal);
}

} // namespace detail

#ifdef __CUDACC__

// ---- Thin __global__ CUDA kernels (128 threads/block = 4 warps of 8x4 tiles) ----

template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_demod_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_demod(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                              static_cast<int>(threadIdx.x), p);
}

template<bool UseFp16>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_temporal_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_temporal<UseFp16>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                          static_cast<int>(threadIdx.x), p);
}

template<bool UseFp16>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_short_hist_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_short_hist<UseFp16>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                            static_cast<int>(threadIdx.x), p);
}

template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_smooth_var_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_smooth_var(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                   static_cast<int>(threadIdx.x), p);
}

template<int Radius, bool WriteVar, bool UseFp16>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_atrous_h_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_atrous_h<Radius, WriteVar, UseFp16>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), p);
}

template<int Radius, bool WriteVar, bool FuseRemod, bool UseFp16>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_atrous_v_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_atrous_v<Radius, WriteVar, FuseRemod, UseFp16>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), p);
}

template<bool UseFp16>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_remod_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_remod<UseFp16>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                       static_cast<int>(threadIdx.x), p);
}

// ---- GPU-resident SVGF state (zero host-device roundtrip between frames) ----

class CudaSvgfState {
public:
    CudaSvgfState() = default;
    ~CudaSvgfState() { release(); }

    CudaSvgfState(const CudaSvgfState&) = delete;
    CudaSvgfState& operator=(const CudaSvgfState&) = delete;

    void release() noexcept {
        free_ptr(d_geom_);
        free_ptr(d_prev_geom_);
        free_ptr(d_mesh_id_);
        free_ptr(d_prev_mesh_id_);
        free_ptr(d_prev_hist_);
        free_ptr(d_next_hist_);
        free_ptr(d_irrad_);
        free_ptr(d_ping_col32_);
        free_ptr(d_pong_col32_);
        free_ptr(d_ping_col16_);
        free_ptr(d_pong_col16_);
        free_ptr(d_flags_);
        free_ptr(d_grad_z_);
        free_ptr(d_ping_var_);
        free_ptr(d_pong_var_);
        free_ptr(d_smooth_var_);
        if (last_done_) {
            (void)cudaEventDestroy(last_done_);
            last_done_ = nullptr;
        }
        last_stream_ = nullptr;
        w_ = 0;
        h_ = 0;
        n_ = 0;
        has_prev_ = false;
    }

    void reset(int w, int h, bool alloc_fp16 = false) {
        release();
        if (w <= 0 || h <= 0) return;
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w, h);
        if (tg.gy > acg_launch::kMaxGridDimY) {
            throw std::length_error("CudaSvgfState height exceeds CUDA 2D grid limit");
        }
        w_ = w;
        h_ = h;
        n_ = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        try {
            alloc_buf(d_geom_, n_);
            alloc_buf(d_prev_geom_, n_);
            alloc_buf(d_mesh_id_, n_);
            alloc_buf(d_prev_mesh_id_, n_);
            alloc_buf(d_prev_hist_, n_);
            alloc_buf(d_next_hist_, n_);
            alloc_buf(d_irrad_, n_);
            alloc_buf(d_ping_col32_, n_);
            alloc_buf(d_pong_col32_, n_);
            alloc_buf(d_flags_, n_);
            alloc_buf(d_grad_z_, n_);
            alloc_buf(d_ping_var_, n_);
            alloc_buf(d_pong_var_, n_);
            alloc_buf(d_smooth_var_, n_);
            if (alloc_fp16) ensure_fp16_buffers();
            cuda_check(cudaMemset(d_prev_geom_, 0, n_ * sizeof(acg_svgf::AtrousGeom)), "cudaMemset(prev_geom)");
            cuda_check(cudaMemset(d_prev_mesh_id_, 0xff, n_ * sizeof(std::int16_t)), "cudaMemset(prev_mesh_id)");
            cuda_check(cudaMemset(d_prev_hist_, 0, n_ * sizeof(acg_svgf::HistoryPixel)), "cudaMemset(prev_hist)");
        } catch (...) {
            release();
            throw;
        }
        has_prev_ = false;
    }

    bool has_prev() const { return has_prev_; }
    int width() const { return w_; }
    int height() const { return h_; }
    const acg_svgf::HistoryPixel* prev_history() const { return has_prev_ ? d_prev_hist_ : nullptr; }
    const std::int16_t* prev_mesh_id() const { return has_prev_ ? d_prev_mesh_id_ : nullptr; }

    // When d_out_rgb8 is non-null, the final pass fuses albedo remodulation + Reinhard/sRGB
    // tonemapping directly into d_out_rgb8 (3 B/pixel) without writing back d_linear_rgb.
    void process(float* d_linear_rgb,
                 const acg_svgf::GBufferPixel* d_gbuf,
                 const float ball_dx[16],
                 const float ball_dy[16],
                 int mode,
                 int levels = 4,
                 int kernel_size = 5,
                 bool use_fp16 = false,
                 int step_base = 2,
                 const std::uint8_t* d_static_safe = nullptr,
                 float static_alpha_min = 0.05f,
                 cudaStream_t stream = 0,
                 unsigned char* d_out_rgb8 = nullptr,
                 const GpuSvgfExtOptions& ext = {}) {
        if (w_ <= 0 || h_ <= 0) return;
        if (!d_linear_rgb || !d_gbuf) {
            throw std::invalid_argument("CudaSvgfState::process requires non-null linear_rgb and gbuf");
        }
        if (use_fp16) {
            ensure_fp16_buffers();
            process_impl<true>(d_linear_rgb, d_gbuf, ball_dx, ball_dy, mode, levels,
                               kernel_size, step_base, d_static_safe, static_alpha_min,
                               stream, d_out_rgb8, ext);
        } else {
            process_impl<false>(d_linear_rgb, d_gbuf, ball_dx, ball_dy, mode, levels,
                                kernel_size, step_base, d_static_safe, static_alpha_min,
                                stream, d_out_rgb8, ext);
        }
    }

private:
    static void cuda_check(cudaError_t e, const char* op) {
        if (e != cudaSuccess) {
            throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
        }
    }

    template<class T>
    static void alloc_buf(T*& ptr, std::size_t count) {
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)), "cudaMalloc");
    }

    template<class T>
    static void free_ptr(T*& ptr) noexcept {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    void ensure_fp16_buffers() {
        if (!d_ping_col16_ && n_ > 0) alloc_buf(d_ping_col16_, n_);
        if (!d_pong_col16_ && n_ > 0) alloc_buf(d_pong_col16_, n_);
    }

    template<bool UseFp16>
    void process_impl(float* d_linear_rgb,
                      const acg_svgf::GBufferPixel* d_gbuf,
                      const float ball_dx[16],
                      const float ball_dy[16],
                      int mode,
                      int levels,
                      int kernel_size,
                      int step_base,
                      const std::uint8_t* d_static_safe,
                      float static_alpha_min,
                      cudaStream_t stream,
                      unsigned char* d_out_rgb8,
                      const GpuSvgfExtOptions& ext) {
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 block(acg_launch::kTileBlockThreads);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy));

        // Guard cross-stream callers so consecutive process() calls on different nonblocking
        // streams serialize history/scratch access without forcing a host sync.
        if (has_prev_ && last_done_ && stream != last_stream_) {
            cuda_check(cudaStreamWaitEvent(stream, last_done_, 0), "cudaStreamWaitEvent");
        }
        if (!last_done_) {
            cuda_check(cudaEventCreateWithFlags(&last_done_, cudaEventDisableTiming), "cudaEventCreateWithFlags");
        }

        CudaSvgfParams p{};
        p.linear_rgb = d_linear_rgb;
        p.gbuf = d_gbuf;
        p.static_safe = d_static_safe;
        p.irrad = d_irrad_;
        p.geom = d_geom_;
        p.prev_geom = d_prev_geom_;
        p.mesh_id = d_mesh_id_;
        p.prev_mesh_id = d_prev_mesh_id_;
        p.flags = d_flags_;
        p.grad_z = d_grad_z_;
        p.prev_hist = d_prev_hist_;
        p.next_hist = d_next_hist_;
        p.src_col = UseFp16 ? static_cast<void*>(d_ping_col16_) : static_cast<void*>(d_ping_col32_);
        p.dst_col = UseFp16 ? static_cast<void*>(d_pong_col16_) : static_cast<void*>(d_pong_col32_);
        p.src_var = d_ping_var_;
        p.dst_var = d_pong_var_;
        p.smooth_var = d_smooth_var_;
        p.out_rgb8 = d_out_rgb8;
        p.w = w_;
        p.h = h_;
        p.mode = mode;
        p.step = 1;
        p.static_alpha_min = static_alpha_min;
        const int adaptive_levels = (levels > 0)
            ? ((ext.adaptive_levels >= 2) ? 2 : ((ext.adaptive_levels == 1) ? 1 : 0))
            : 0;
        p.has_prev = has_prev_ ? 1u : 0u;
        p.write_history = 0u;
        p.use_fp16 = UseFp16 ? 1u : 0u;
        p.skip_mask = 0u;
        p.glass_temporal = ext.glass_temporal ? 1 : 0;
        p.ball_temporal = ext.ball_temporal ? 1 : 0;
        p.adaptive_levels = adaptive_levels;
        p.adaptive_lvl1_mask = ext.adaptive_lvl1_mask;
        p.adaptive_lvl0_mask = ext.adaptive_lvl0_mask;
        p.glass_temporal_cap[0] = (ext.glass_temporal_cap[0] > 1) ? ext.glass_temporal_cap[0] : 1;
        p.glass_temporal_cap[1] = (ext.glass_temporal_cap[1] > 1) ? ext.glass_temporal_cap[1] : 1;
        for (int b = 0; b < 16; ++b) {
            p.ball_temporal_cap[b] = (ext.ball_temporal_cap[b] > 1) ? ext.ball_temporal_cap[b] : 1;
            p.ball_dx[b] = ball_dx ? ball_dx[b] : 0.f;
            p.ball_dy[b] = ball_dy ? ball_dy[b] : 0.f;
        }

        // Pass 1: Demodulation & G-buffer unpack
        cuda_svgf_demod_kernel<0><<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_svgf_demod_kernel");

        // Pass 2: Temporal reprojection, variance clamp & moment accumulation
        cuda_svgf_temporal_kernel<UseFp16><<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_svgf_temporal_kernel");

        // Pass 3: Spatial 3x3 moment estimation for short history (history_len < 4)
        cuda_svgf_short_hist_kernel<UseFp16><<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_svgf_short_hist_kernel");

        // Pass 4: Multi-level separable 1D-H + 1D-V a-trous with fused final remodulation
        const bool compact_3x3 = (kernel_size == 3);
        const int sbase = (step_base == 3) ? 3 : 2;
        int step = 1;
        for (int lvl = 0; lvl < levels; ++lvl) {
            p.step = step;
            p.write_history = (lvl == 0) ? 1u : 0u;
            p.skip_mask =
                (adaptive_levels <= 0) ? static_cast<std::uint8_t>(0u)
                : (lvl == 0) ? ((adaptive_levels >= 2) ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u))
                             : static_cast<std::uint8_t>(0x10u);
            const bool write_var = (lvl + 1 < levels);

            cuda_svgf_smooth_var_kernel<0><<<grid, block, 0, stream>>>(p);
            cuda_check(cudaGetLastError(), "cuda_svgf_smooth_var_kernel");

            if (compact_3x3) {
                if (write_var) {
                    cuda_svgf_atrous_h_kernel<1, true, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_h_kernel<1,true>");
                    cuda_svgf_atrous_v_kernel<1, true, false, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_v_kernel<1,true,false>");
                } else {
                    cuda_svgf_atrous_h_kernel<1, false, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_h_kernel<1,false>");
                    cuda_svgf_atrous_v_kernel<1, false, true, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_v_kernel<1,false,true>");
                }
            } else {
                if (write_var) {
                    cuda_svgf_atrous_h_kernel<2, true, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_h_kernel<2,true>");
                    cuda_svgf_atrous_v_kernel<2, true, false, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_v_kernel<2,true,false>");
                } else {
                    cuda_svgf_atrous_h_kernel<2, false, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_h_kernel<2,false>");
                    cuda_svgf_atrous_v_kernel<2, false, true, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_v_kernel<2,false,true>");
                }
            }
            step *= sbase;
        }
        if (levels <= 0) {
            cuda_svgf_remod_kernel<UseFp16><<<grid, block, 0, stream>>>(p);
            cuda_check(cudaGetLastError(), "cuda_svgf_remod_kernel");
        }

        // O(1) device pointer swap for next frame (zero D2D copy, zero host roundtrip).
        cuda_check(cudaEventRecord(last_done_, stream), "cudaEventRecord(last_done)");
        last_stream_ = stream;
        std::swap(d_geom_, d_prev_geom_);
        std::swap(d_mesh_id_, d_prev_mesh_id_);
        std::swap(d_next_hist_, d_prev_hist_);
        has_prev_ = true;
    }

    int w_ = 0, h_ = 0;
    std::size_t n_ = 0;
    bool has_prev_ = false;
    cudaEvent_t last_done_ = nullptr;
    cudaStream_t last_stream_ = nullptr;
    acg_svgf::AtrousGeom* d_geom_ = nullptr;
    acg_svgf::AtrousGeom* d_prev_geom_ = nullptr;
    std::int16_t* d_mesh_id_ = nullptr;
    std::int16_t* d_prev_mesh_id_ = nullptr;
    acg_svgf::HistoryPixel* d_prev_hist_ = nullptr;
    acg_svgf::HistoryPixel* d_next_hist_ = nullptr;
    acg_svgf::AtrousColor* d_irrad_ = nullptr;
    acg_svgf::AtrousColor* d_ping_col32_ = nullptr;
    acg_svgf::AtrousColor* d_pong_col32_ = nullptr;
    GpuColor16* d_ping_col16_ = nullptr;
    GpuColor16* d_pong_col16_ = nullptr;
    std::uint8_t* d_flags_ = nullptr;
    float* d_grad_z_ = nullptr;
    float* d_ping_var_ = nullptr;
    float* d_pong_var_ = nullptr;
    float* d_smooth_var_ = nullptr;
};

#elif defined(ACG_CUDA_EMU)

// ---- CPU emulation of 128-thread (16x8 block / 8x4 warp) CUDA SVGF pipeline ----

template<class Fn>
inline void emu_launch_tiles(int w, int h, Fn&& fn) {
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w, h);
    for (int by = 0; by < tg.gy; ++by) {
        for (int bx = 0; bx < tg.gx; ++bx) {
            for (int tid = 0; tid < acg_launch::kTileBlockThreads; ++tid) {
                fn(bx, by, tid);
            }
        }
    }
}

class EmuSvgfState {
public:
    void reset(int w, int h, bool alloc_fp16 = false) {
        w_ = w;
        h_ = h;
        const std::size_t n = (w > 0 && h > 0)
            ? (static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) : 0u;
        geom_.assign(n, acg_svgf::AtrousGeom{0.f, 0.f, 0.f, 0.f});
        prev_geom_.assign(n, acg_svgf::AtrousGeom{0.f, 0.f, 0.f, 0.f});
        mesh_id_.assign(n, -1);
        prev_mesh_id_.assign(n, -1);
        prev_hist_.assign(n, acg_svgf::HistoryPixel{});
        next_hist_.assign(n, acg_svgf::HistoryPixel{});
        irrad_.assign(n, acg_svgf::AtrousColor{0.f, 0.f, 0.f, 0.f});
        ping_col32_.assign(n, acg_svgf::AtrousColor{0.f, 0.f, 0.f, 0.f});
        pong_col32_.assign(n, acg_svgf::AtrousColor{0.f, 0.f, 0.f, 0.f});
        if (alloc_fp16) {
            ping_col16_.assign(n, GpuColor16{0, 0, 0, 0});
            pong_col16_.assign(n, GpuColor16{0, 0, 0, 0});
        } else {
            ping_col16_.clear();
            pong_col16_.clear();
        }
        flags_.assign(n, 0u);
        grad_z_.assign(n, 0.f);
        ping_var_.assign(n, 0.f);
        pong_var_.assign(n, 0.f);
        smooth_var_.assign(n, 0.f);
        has_prev_ = false;
    }

    bool has_prev() const { return has_prev_; }
    int width() const { return w_; }
    int height() const { return h_; }
    const acg_svgf::HistoryPixel* prev_history() const { return has_prev_ ? prev_hist_.data() : nullptr; }
    const std::int16_t* prev_mesh_id() const { return has_prev_ ? prev_mesh_id_.data() : nullptr; }

    void process(float* linear_rgb,
                 const acg_svgf::GBufferPixel* gbuf,
                 const float ball_dx[16],
                 const float ball_dy[16],
                 int mode,
                 int levels = 4,
                 int kernel_size = 5,
                 bool use_fp16 = false,
                 int step_base = 2,
                 const std::uint8_t* static_safe = nullptr,
                 float static_alpha_min = 0.05f,
                 unsigned char* out_rgb8 = nullptr,
                 const GpuSvgfExtOptions& ext = {}) {
        if (w_ <= 0 || h_ <= 0) return;
        if (!linear_rgb || !gbuf) {
            throw std::invalid_argument("EmuSvgfState::process requires non-null linear_rgb and gbuf");
        }
        if (use_fp16) {
            const std::size_t n = static_cast<std::size_t>(w_) * static_cast<std::size_t>(h_);
            if (ping_col16_.size() != n) ping_col16_.resize(n);
            if (pong_col16_.size() != n) pong_col16_.resize(n);
            process_impl<true>(linear_rgb, gbuf, ball_dx, ball_dy, mode, levels,
                               kernel_size, step_base, static_safe, static_alpha_min, out_rgb8, ext);
        } else {
            process_impl<false>(linear_rgb, gbuf, ball_dx, ball_dy, mode, levels,
                                kernel_size, step_base, static_safe, static_alpha_min, out_rgb8, ext);
        }
    }

private:
    template<bool UseFp16>
    void process_impl(float* linear_rgb,
                      const acg_svgf::GBufferPixel* gbuf,
                      const float ball_dx[16],
                      const float ball_dy[16],
                      int mode,
                      int levels,
                      int kernel_size,
                      int step_base,
                      const std::uint8_t* static_safe,
                      float static_alpha_min,
                      unsigned char* out_rgb8,
                      const GpuSvgfExtOptions& ext) {
        CudaSvgfParams p{};
        p.linear_rgb = linear_rgb;
        p.gbuf = gbuf;
        p.static_safe = static_safe;
        p.irrad = irrad_.data();
        p.geom = geom_.data();
        p.prev_geom = prev_geom_.data();
        p.mesh_id = mesh_id_.data();
        p.prev_mesh_id = prev_mesh_id_.data();
        p.flags = flags_.data();
        p.grad_z = grad_z_.data();
        p.prev_hist = prev_hist_.data();
        p.next_hist = next_hist_.data();
        p.src_col = UseFp16 ? static_cast<void*>(ping_col16_.data())
                            : static_cast<void*>(ping_col32_.data());
        p.dst_col = UseFp16 ? static_cast<void*>(pong_col16_.data())
                            : static_cast<void*>(pong_col32_.data());
        p.src_var = ping_var_.data();
        p.dst_var = pong_var_.data();
        p.smooth_var = smooth_var_.data();
        p.out_rgb8 = out_rgb8;
        p.w = w_;
        p.h = h_;
        p.mode = mode;
        p.step = 1;
        p.static_alpha_min = static_alpha_min;
        const int adaptive_levels = (levels > 0)
            ? ((ext.adaptive_levels >= 2) ? 2 : ((ext.adaptive_levels == 1) ? 1 : 0))
            : 0;
        p.has_prev = has_prev_ ? 1u : 0u;
        p.write_history = 0u;
        p.use_fp16 = UseFp16 ? 1u : 0u;
        p.skip_mask = 0u;
        p.glass_temporal = ext.glass_temporal ? 1 : 0;
        p.ball_temporal = ext.ball_temporal ? 1 : 0;
        p.adaptive_levels = adaptive_levels;
        p.adaptive_lvl1_mask = ext.adaptive_lvl1_mask;
        p.adaptive_lvl0_mask = ext.adaptive_lvl0_mask;
        p.glass_temporal_cap[0] = (ext.glass_temporal_cap[0] > 1) ? ext.glass_temporal_cap[0] : 1;
        p.glass_temporal_cap[1] = (ext.glass_temporal_cap[1] > 1) ? ext.glass_temporal_cap[1] : 1;
        for (int b = 0; b < 16; ++b) {
            p.ball_temporal_cap[b] = (ext.ball_temporal_cap[b] > 1) ? ext.ball_temporal_cap[b] : 1;
            p.ball_dx[b] = ball_dx ? ball_dx[b] : 0.f;
            p.ball_dy[b] = ball_dy ? ball_dy[b] : 0.f;
        }

        emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
            detail::kernel_body_demod(bx, by, tid, p);
        });
        emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
            detail::kernel_body_temporal<UseFp16>(bx, by, tid, p);
        });
        emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
            detail::kernel_body_short_hist<UseFp16>(bx, by, tid, p);
        });

        const bool compact_3x3 = (kernel_size == 3);
        const int sbase = (step_base == 3) ? 3 : 2;
        int step = 1;
        for (int lvl = 0; lvl < levels; ++lvl) {
            p.step = step;
            p.write_history = (lvl == 0) ? 1u : 0u;
            p.skip_mask =
                (adaptive_levels <= 0) ? static_cast<std::uint8_t>(0u)
                : (lvl == 0) ? ((adaptive_levels >= 2) ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u))
                             : static_cast<std::uint8_t>(0x10u);
            const bool write_var = (lvl + 1 < levels);

            emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                detail::kernel_body_smooth_var(bx, by, tid, p);
            });
            if (compact_3x3) {
                if (write_var) {
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_h<1, true, UseFp16>(bx, by, tid, p);
                    });
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_v<1, true, false, UseFp16>(bx, by, tid, p);
                    });
                } else {
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_h<1, false, UseFp16>(bx, by, tid, p);
                    });
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_v<1, false, true, UseFp16>(bx, by, tid, p);
                    });
                }
            } else {
                if (write_var) {
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_h<2, true, UseFp16>(bx, by, tid, p);
                    });
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_v<2, true, false, UseFp16>(bx, by, tid, p);
                    });
                } else {
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_h<2, false, UseFp16>(bx, by, tid, p);
                    });
                    emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                        detail::kernel_body_atrous_v<2, false, true, UseFp16>(bx, by, tid, p);
                    });
                }
            }
            step *= sbase;
        }
        if (levels <= 0) {
            emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                detail::kernel_body_remod<UseFp16>(bx, by, tid, p);
            });
        }

        prev_geom_.swap(geom_);
        prev_mesh_id_.swap(mesh_id_);
        prev_hist_.swap(next_hist_);
        has_prev_ = true;
    }

    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    std::vector<acg_svgf::AtrousGeom> geom_, prev_geom_;
    std::vector<std::int16_t> mesh_id_, prev_mesh_id_;
    std::vector<acg_svgf::HistoryPixel> prev_hist_, next_hist_;
    std::vector<acg_svgf::AtrousColor> irrad_, ping_col32_, pong_col32_;
    std::vector<GpuColor16> ping_col16_, pong_col16_;
    std::vector<std::uint8_t> flags_;
    std::vector<float> grad_z_, ping_var_, pong_var_, smooth_var_;
};

#endif // __CUDACC__ / ACG_CUDA_EMU
#endif // defined(__CUDACC__) || defined(ACG_CUDA_EMU)

} // namespace acg_svgf_cuda

#endif // ACG_SVGF_CUDA_CUH_INCLUDED

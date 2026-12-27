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
//   - GPU-resident ball-uncover disocclusion & moving-ball shadow-wake classifier (ACG_RT_DISOCCLUDE=1|2)
//   - Adaptive a-trous level 3..5 (Timber + direct-lit Floor + static_safe==2 Felt penumbra L1 skip & L0 2x edge-stop tightening),
//     Karis moving ball/glass & stationary reflection clamp + dead-zone confidence + 3x3 moving-glass & opaque-ball micro-filters (ACG_SVGF_BALL_REPROJ=1..5),
//     static penumbra certification + co-moving Felt indirect ring & 5-tap wake DirectHist bilateral (ACG_SVGF_STATIC_PENUMBRA=1..3),
//     velocity/cap-adaptive ball/glass SPP table (ACG_RT_BALL_ADAPT=1..3),
//     stationary ball SPP reallocation (ACG_RT_STATIC_BALL_SPP), and certified table direct/indirect split + wake-safe L2 (ACG_SVGF_DIRECT_SPLIT=1..4)

#include <atomic>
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
ACG_HD inline int gpu_clamp_i(int x, int lo, int hi) {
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

// Compact 4-byte packed RGB8 + valid flag for rolling-ball albedo-mismatch guard (ball_qreproj).
ACG_HD inline std::uint32_t gpu_pack_alb_u32(float ar, float ag, float ab, bool valid) {
    auto q8 = [](float v) -> std::uint32_t {
        const float c = gpu_isfinite(v) ? gpu_clamp(v, 0.f, 1.f) : 0.f;
        return static_cast<std::uint32_t>(c * 255.f + 0.5f);
    };
    return q8(ar) | (q8(ag) << 8) | (q8(ab) << 16) | (valid ? 0x01000000u : 0u);
}

ACG_HD inline bool gpu_unpack_alb_u32(std::uint32_t v, float& ar, float& ag, float& ab) {
    if ((v & 0x01000000u) == 0u) return false;
    ar = static_cast<float>(v & 0xFFu) * (1.f / 255.f);
    ag = static_cast<float>((v >> 8) & 0xFFu) * (1.f / 255.f);
    ab = static_cast<float>((v >> 16) & 0xFFu) * (1.f / 255.f);
    return true;
}

// Precompute unit relative quaternion q_rel = normalize(prev_q * conj(curr_q)) mapping
// a current-frame world normal n_curr back to its previous-frame world normal n_prev.
ACG_HD inline bool gpu_quat_rel_prev_from_curr(
    const float prev_q[4], const float curr_q[4], float out_q[4]) {
    const float pw = prev_q[0], px = prev_q[1], py = prev_q[2], pz = prev_q[3];
    const float cw = curr_q[0], cx = curr_q[1], cy = curr_q[2], cz = curr_q[3];
    const float pn2 = pw * pw + px * px + py * py + pz * pz;
    const float cn2 = cw * cw + cx * cx + cy * cy + cz * cz;
    if (!gpu_isfinite(pn2) || !gpu_isfinite(cn2) || !(pn2 > 1e-12f) || !(cn2 > 1e-12f)) {
        return false;
    }
    const float rw =  pw * cw + px * cx + py * cy + pz * cz;
    const float rx = -pw * cx + px * cw - py * cz + pz * cy;
    const float ry = -pw * cy + px * cz + py * cw - pz * cx;
    const float rz = -pw * cz - px * cy + py * cx + pz * cw;
    const float rn2 = rw * rw + rx * rx + ry * ry + rz * rz;
    if (!gpu_isfinite(rn2) || !(rn2 > 1e-12f)) return false;
    const float inv = 1.f / sqrtf(rn2);
    out_q[0] = rw * inv;
    out_q[1] = rx * inv;
    out_q[2] = ry * inv;
    out_q[3] = rz * inv;
    return true;
}

ACG_HD inline void gpu_quat_rot(const float q[4], float vx, float vy, float vz,
                                float& ox, float& oy, float& oz) {
    const float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    const float tx = 2.f * (qy * vz - qz * vy);
    const float ty = 2.f * (qz * vx - qx * vz);
    const float tz = 2.f * (qx * vy - qy * vx);
    ox = vx + qw * tx + (qy * tz - qz * ty);
    oy = vy + qw * ty + (qz * tx - qx * tz);
    oz = vz + qw * tz + (qx * ty - qy * tx);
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

// Adaptive a-trous mesh_id masks matching CPU render.cu / svgf.h:
//   - mode 1: Felt(0) + CushionCloth(12) skip lvl >= 1 when history_len >= 8
//   - mode 2: + Felt(0) skip lvl >= 0 when history_len >= 12 (and not in shadow wake)
//   - mode 3: + variance-gated flat-top Timber(2) (ny > 0.99, ovar <= 0.02*(olum^2+1e-4)) skip lvl >= 1
//   - mode 4: + direct-lit flat Floor(6) (ny > 0.99, olum > 0.06, ovar <= 0.10*(olum^2+1e-4)) skip lvl >= 1
//             + 2x L0 edge-stop tightening on converged flat-top Timber(2)
//   - mode 5: + variance-gated converged static_safe==2 Felt(0) penumbra (ovar <= 0.05*(olum^2+1e-4)) skip lvl >= 1
//             + 2x L0 edge-stop tightening on converged Felt(0) when direct_rgb == nullptr
constexpr std::uint32_t kGpuAdaptiveLvl1MaskBase =
    (1u << 0) | (1u << (1 + static_cast<int>(acg_scene_detail::CushionCloth)));
constexpr std::uint32_t kGpuAdaptiveLvl1MaskTimber =
    (1u << (1 + static_cast<int>(acg_scene_detail::Timber)));
constexpr std::uint32_t kGpuAdaptiveLvl1MaskFloor =
    (1u << (1 + static_cast<int>(acg_scene_detail::Floor)));
constexpr std::uint32_t kGpuAdaptiveLvl0MaskBase = (1u << 0);
constexpr std::uint32_t kGpuDirectSplitMaskDefault =
    (1u << 0) |
    (1u << (1 + static_cast<int>(acg_scene_detail::Timber))) |
    (1u << (1 + static_cast<int>(acg_scene_detail::CushionCloth)));
constexpr std::uint32_t kGpuDirectSplitMaskWithFloor =
    kGpuDirectSplitMaskDefault |
    (1u << (1 + static_cast<int>(acg_scene_detail::Floor)));
constexpr std::uint32_t kGpuDirectSplitMaskFull =
    kGpuDirectSplitMaskWithFloor |
    (1u << (1 + static_cast<int>(acg_scene_detail::Leather))) |
    (1u << (1 + static_cast<int>(acg_scene_detail::Ebony)));
static_assert(1 + static_cast<int>(acg_scene_detail::Timber) == 2,
              "Timber mesh_id must remain 2 for direct_split_timber_top_only");
static_assert(acg_svgf::kSvgfCameraSin == acg_scene_detail::camera_sin &&
              acg_svgf::kSvgfCameraCos == acg_scene_detail::camera_cos,
              "acg_svgf camera tilt constants must match acg_scene_detail");
static_assert(acg_svgf::kSvgfBallRadius == acg_scene_detail::radius,
              "acg_svgf ball radius constant must match acg_scene_detail");

ACG_HD constexpr std::uint32_t gpu_adaptive_lvl1_mask(
    int adaptive_levels,
    std::uint32_t custom_mask = kGpuAdaptiveLvl1MaskBase) {
    return (adaptive_levels >= 6)
        ? ((custom_mask | kGpuAdaptiveLvl1MaskTimber) & ~kGpuAdaptiveLvl1MaskFloor)
        : ((adaptive_levels >= 4)
            ? (custom_mask | kGpuAdaptiveLvl1MaskTimber | kGpuAdaptiveLvl1MaskFloor)
            : ((adaptive_levels >= 3) ? (custom_mask | kGpuAdaptiveLvl1MaskTimber) : custom_mask));
}

// Optional Wave-3/5/6/7/8 GPU SVGF extensions (backward-compatible default = all off).
struct GpuSvgfExtOptions {
    bool glass_temporal = false;
    int glass_temporal_cap[2] = {0, 0}; // [0]=slot 6 (clear), [1]=slot 9 (amber)
    bool ball_temporal = false;
    int ball_temporal_cap[16] = {};     // per-slot cap (0..15) for opaque balls (mid=100+slot, !is_glass)
    int adaptive_levels = 0;            // 0=off, 1=skip lvl>=1, 2=+skip lvl>=0, 3=+Timber L1, 4=+Floor L1 & Timber L0 2x, 5=+ss==2 Felt penumbra L1 & Felt L0 2x
    std::uint32_t adaptive_lvl1_mask = kGpuAdaptiveLvl1MaskBase;
    std::uint32_t adaptive_lvl0_mask = kGpuAdaptiveLvl0MaskBase;
    int rt_disocclude = 0;              // 0=off, 1=geo uncover/change, 2=+shadow wake clamp
    const std::uint8_t* disocclude = nullptr; // optional override mask (falls back to state buffer when rt_disocclude>=2)
    int ball_reproj = 0;                // 0=stationary-only, 1=+moving opaque, 2=+slow glass, 3=+tight moving & stationary reflection clamp, 4=+<=20px dead-zone confidence & moving-glass 3x3 micro-filter, 5=+8R reflection cap & albedo-demodulated 3x3 opaque-ball micro-filter, 6=+relaxed glass firefly clamp, 7=+smooth opaque ramp & stationary glass Karis clamp, 8=+Wave-20 opaque dielectric diffuse/spec split, opaque FF clamp & tight moving-glass lag, 9=+Wave-23 clean extension on top of mode 6 (moving conductor d_comb parallax rejection)
    const float* direct_rgb = nullptr;  // optional depth-0 direct NEE RGB (length 3*w*h); linear_rgb then holds indirect on split static surfaces (and L_diff on opaque dielectric balls under ball_reproj==8)
    int direct_split_mode = 0;          // 0=off, 1=Felt L0 indirect, 2=Felt L0+L1 indirect, 3=certified table surfaces (Felt/Cushion/Timber_Top) L0+L1 indirect, 4=+wake-safe L2 indirect pass
    bool disocclude_has_wake = true;    // false when disocclude carries geometry-only flags without shadow-wake bits
    int glass_temporal_cap_extra[2] = {0, 0}; // extra LHF glass slots: [0]=slot 1, [1]=slot 14 (unused in Canonical)
    std::uint32_t direct_split_mask = kGpuDirectSplitMaskDefault; // static mesh_id mask (<29) split under mode 3|4
    std::uint8_t direct_split_timber_top_only = 1u; // under mode 3+: 0=all Timber, 1=flat-top Timber only (ny>0.99f, legacy bool true), 2=+45-deg Timber bevels (ny>0.5f)
    int static_penumbra_mode = 0;       // 0..2=legacy, 3=+co-moving Felt indirect ring around moving balls & 5-tap wake DirectHist bilateral, 4=+g_halo co-moving & 3x3 wake taper, 5=+speed-scaled moving opaque ring Karis anti-ghosting & g_halo direct_hist acc
    float ball_scr_cx[16] = {};         // optional length-16 current ball screen-space X centers (pixels)
    float ball_scr_cy[16] = {};         // optional length-16 current ball screen-space Y centers (pixels)
    float ball_felt_cy[16] = {};        // optional length-16 current ball felt-contact (y=0) screen-space Y centers (pixels)
    float ball_scr_r[16] = {};          // optional length-16 current ball screen-space radii (pixels; <=0 disables slot)
    std::uint16_t ball_on_table_mask = 0xFFFFu; // bit b=1 iff ball b is on table (prev & curr y ~= R)
    float ball_micro_scale[16] = {};    // optional per-slot sigma scale for ball_reproj>=5 opaque 3x3 micro-filter (0 => default 1.0; <0 => disable slot)
    const float* additive_rgb = nullptr; // optional current-only additive linear RGB (3*w*h) added at remodulation without temporal filtering
    std::uint8_t wake_ff_tight = 0u;    // 1=tight 3rd-largest 3x3 firefly clamp + variance cap on Felt wake/ring pixels
    std::uint8_t ball_rim_ff_guard = 0u; // 1=guarded ball-adjacent Felt firefly relaxation + close g_halo firefly clamp crack
    std::uint8_t op_ball_ff = 0u;        // 1=enable opaque-ball 3x3 firefly clamp independently of ball_reproj == 8
    std::uint8_t ball_qreproj = 0u;      // 1=rolling dielectric albedo-mismatch reject + quaternion rigid-surface tap fallback + d_comb
    std::uint8_t has_ball_quats = 0u;    // 1=ball_prev_q and ball_curr_q carry valid unit orientation quaternions
    float ball_prev_q[16][4] = {};       // previous-frame (w, x, y, z) quaternion per ball slot
    float ball_curr_q[16][4] = {};       // current-frame (w, x, y, z) quaternion per ball slot
    std::uint8_t ball_mat_class[16] = {}; // 0=matte diel, 1=glossy diel, 2=med conductor, 3=smooth conductor
    std::uint8_t short_hist_guard = 0u;   // 1=variance-only Pass-3 short_hist on Felt (mid==0) with 4-cardinal ball-silhouette isolation
    bool skip_smooth_var = false;         // true when custom spatial denoiser (e.g. KPCN2) does not consume p.smooth_var
    const std::uint8_t* led_owned = nullptr; // optional decoupled 4-LED ownership mask (length w*h) for fused merge in Pass 1/2
    const float* led_direct = nullptr;    // optional decoupled 4-LED direct RGB (length 3*w*h) fused into demod/temporal
};
using CudaSvgfExtParams = GpuSvgfExtOptions;

// Direct-split cache key matching CPU acg_svgf::FilterState::compute_direct_split_key bit-for-bit.
inline std::uint32_t compute_gpu_direct_split_key(const GpuSvgfExtOptions& ext) noexcept {
    if (!ext.direct_rgb) return 0u;
    if (ext.direct_split_mode >= 3) {
        const std::uint32_t m = ext.direct_split_mask & 0x1FFFFFFFu;
        if (m == 0u) return 0u;
        const std::uint32_t tbits = ((m & (1u << 2)) != 0u)
            ? ((ext.direct_split_timber_top_only >= 2u) ? 0x40000000u
                : ((ext.direct_split_timber_top_only == 1u) ? 0x80000000u : 0u))
            : 0u;
        return m | tbits;
    }
    return 1u;
}

// Per-pixel direct-split membership predicate matching CPU FilterState::is_direct_px.
// direct_timber_top_only: 0=all Timber, 1=ny>0.99f (legacy bool true), 2=ny>0.5f (+45-deg Timber bevels).
ACG_HD inline bool gpu_is_direct_px(
    std::int16_t mid,
    float ny,
    const void* direct_ptr,
    std::uint32_t direct_mid_mask = 1u,
    std::uint8_t direct_timber_top_only = 0u) {
    if (!direct_ptr || mid < 0 || mid >= 29) return false;
    if (((direct_mid_mask >> mid) & 1u) == 0u) return false;
    if (direct_timber_top_only != 0u && mid == 2) {
        return ny > ((direct_timber_top_only >= 2u) ? 0.5f : 0.99f);
    }
    return true;
}

// Co-moving Felt indirect ring descriptors (ACG_SVGF_STATIC_PENUMBRA=3|4) passed by __grid_constant__.
struct GpuMovingRingDesc {
    float dx = 0.f, dy = 0.f, spd = 0.f;
    float cx = 0.f, cy_scr = 0.f, cy_felt = 0.f;
    float pcx = 0.f, pcy_scr = 0.f, pcy_felt = 0.f;
    float r_sil = 0.f, r_out = 0.f, r_dec = 0.f;
    acg_svgf::BallStampRect cur_rc{0, -1, 0, -1};
    acg_svgf::BallStampRect prev_rc{0, -1, 0, -1};
    acg_svgf::BallStampRect dec_rc{0, -1, 0, -1};
    std::uint8_t is_glass = 0u;
    std::uint8_t pad_r[3] = {0u, 0u, 0u};
};

struct alignas(16) GpuMovingRings {
    int n_mrings = 0;
    int pad[3] = {0, 0, 0};
    GpuMovingRingDesc mrings[16]{};
};

static_assert(std::is_trivially_copyable_v<GpuMovingRings> &&
              sizeof(GpuMovingRings) % 16 == 0 &&
              sizeof(GpuMovingRings) <= 4096,
              "GpuMovingRings must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

// Build per-frame moving-ball Felt indirect ring descriptors on host (exact CPU svgf.h math).
inline GpuMovingRings build_gpu_moving_rings(
    int w, int h,
    bool has_prev,
    bool use_direct_split,
    const float ball_dx[16],
    const float ball_dy[16],
    const GpuSvgfExtOptions& ext) {
    GpuMovingRings out{};
    const bool use_ring = (ext.static_penumbra_mode >= 3) && has_prev &&
                          use_direct_split &&
                          (ball_dx != nullptr) && (ball_dy != nullptr) &&
                          w > 0 && h > 0;
    if (!use_ring) return out;
    const bool use_sp4 = (ext.static_penumbra_mode >= 4);
    for (int b = 0; b < 16; ++b) {
        if (((ext.ball_on_table_mask >> b) & 1u) == 0u) continue;
        const float bdx = ball_dx[b], bdy = ball_dy[b];
        const float cx = ext.ball_scr_cx[b];
        const float cy_s = ext.ball_scr_cy[b];
        const float cy_f = ext.ball_felt_cy[b];
        const float rb = ext.ball_scr_r[b];
        if (!std::isfinite(bdx) || !std::isfinite(bdy) ||
            !std::isfinite(cx) || !std::isfinite(cy_s) ||
            !std::isfinite(cy_f) || !std::isfinite(rb) || !(rb > 0.f)) continue;
        const float spd = std::hypotf(bdx, bdy);
        if (!(spd > 0.15f)) continue;
        const float r_sil = rb + 2.5f;
        const float r_out = rb + 5.0f;
        const float r_dec = (use_sp4 && spd > 1.5f) ? (rb + 12.0f) : 0.f;
        const float pcx = cx - bdx;
        const float pcy_s = cy_s - bdy;
        const float pcy_f = cy_f - bdy;
        auto clamp_f = [](float v) -> float {
            return (v < -1.e6f) ? -1.e6f : ((v > 1.e6f) ? 1.e6f : v);
        };
        auto make_rc = [&](float ccx, float cys, float cyf, float rv, float pad) -> acg_svgf::BallStampRect {
            const float ylo = (cys - r_sil < cyf - rv) ? (cys - r_sil) : (cyf - rv);
            const float yhi = (cys + r_sil > cyf + rv) ? (cys + r_sil) : (cyf + rv);
            const int x0_raw = static_cast<int>(std::floor(clamp_f(ccx - rv - pad)));
            const int x1_raw = static_cast<int>(std::ceil(clamp_f(ccx + rv + pad)));
            const int y0_raw = static_cast<int>(std::floor(clamp_f(ylo - pad)));
            const int y1_raw = static_cast<int>(std::ceil(clamp_f(yhi + pad)));
            const int x0 = (x0_raw > 0) ? x0_raw : 0;
            const int x1 = (x1_raw < w - 1) ? x1_raw : (w - 1);
            const int y0 = (y0_raw > 0) ? y0_raw : 0;
            const int y1 = (y1_raw < h - 1) ? y1_raw : (h - 1);
            return {x0, x1, y0, y1};
        };
        const acg_svgf::BallStampRect crc = make_rc(cx, cy_s, cy_f, r_out, 1.f);
        const acg_svgf::BallStampRect prc = make_rc(pcx, pcy_s, pcy_f, r_out, 2.f);
        const acg_svgf::BallStampRect drc = (r_dec > 0.f) ? make_rc(pcx, pcy_s, pcy_f, r_dec, 1.f)
                                                          : acg_svgf::BallStampRect{1, 0, 1, 0};
        if ((crc.x0 > crc.x1 || crc.y0 > crc.y1) &&
            (prc.x0 > prc.x1 || prc.y0 > prc.y1) &&
            (drc.x0 > drc.x1 || drc.y0 > drc.y1)) continue;
        const std::uint8_t is_glass =
            acg_scene_detail::is_glass_ball(b) ? 1u : 0u;
        out.mrings[out.n_mrings++] = {bdx, bdy, spd, cx, cy_s, cy_f, pcx, pcy_s, pcy_f,
                                      r_sil, r_out, r_dec, crc, prc, drc, is_glass, {0u, 0u, 0u}};
    }
    return out;
}

// ---- Pure ACG_HD shadow-wake & disocclusion classifier matching CPU svgf.h / render.cu ----

ACG_HD inline float gpu_eval_shadow_quad(float mx, float mz, float ux, float uz,
                                         float R, float L, float m2_minus_R2) {
    const float cross = mx * uz - mz * ux;
    return 2.f * R * L * (mx * ux + mz * uz) - cross * cross - L * L * m2_minus_R2;
}

// Exact concave quadratic extrema over rectangular emitter [lx0, lx1] x {L} x [lz0, lz1]
// with Wave-4 hardening (89e744f) NaN-safe corner comparisons.
ACG_HD inline acg_svgf::AreaShadowStatus gpu_eval_area_shadow_rect(
    float qx, float qz, float cx, float cz, float R,
    float lx0, float lx1, float lz0, float lz1, float L) {
    const float mx = cx - qx, mz = cz - qz;
    const float m2_minus_R2 = mx * mx + mz * mz - R * R;
    const float ux0 = lx0 - qx, ux1 = lx1 - qx;
    const float uz0 = lz0 - qz, uz1 = lz1 - qz;

    const float q00 = gpu_eval_shadow_quad(mx, mz, ux0, uz0, R, L, m2_minus_R2);
    const float q10 = gpu_eval_shadow_quad(mx, mz, ux1, uz0, R, L, m2_minus_R2);
    const float q01 = gpu_eval_shadow_quad(mx, mz, ux0, uz1, R, L, m2_minus_R2);
    const float q11 = gpu_eval_shadow_quad(mx, mz, ux1, uz1, R, L, m2_minus_R2);
    const bool umb = (q00 >= 0.f && q10 >= 0.f && q01 >= 0.f && q11 >= 0.f);
    bool out = (q00 >= 0.f || q10 >= 0.f || q01 >= 0.f || q11 >= 0.f);
    if (!out) {
        const float RL = R * L;
        const float mx2 = mx * mx;
        const float num_x0 = mz * (RL + mx * ux0);
        if (num_x0 > mx2 * uz0 && num_x0 < mx2 * uz1)
            out = (gpu_eval_shadow_quad(mx, mz, ux0, num_x0 / mx2, R, L, m2_minus_R2) >= 0.f);
        if (!out) {
            const float num_x1 = mz * (RL + mx * ux1);
            if (num_x1 > mx2 * uz0 && num_x1 < mx2 * uz1)
                out = (gpu_eval_shadow_quad(mx, mz, ux1, num_x1 / mx2, R, L, m2_minus_R2) >= 0.f);
        }
        if (!out) {
            const float mz2 = mz * mz;
            const float num_z0 = mx * (RL + mz * uz0);
            if (num_z0 > mz2 * ux0 && num_z0 < mz2 * ux1)
                out = (gpu_eval_shadow_quad(mx, mz, num_z0 / mz2, uz0, R, L, m2_minus_R2) >= 0.f);
            if (!out) {
                const float num_z1 = mx * (RL + mz * uz1);
                if (num_z1 > mz2 * ux0 && num_z1 < mz2 * ux1)
                    out = (gpu_eval_shadow_quad(mx, mz, num_z1 / mz2, uz1, R, L, m2_minus_R2) >= 0.f);
            }
        }
    }
    return {out, umb};
}

// Flux-weighted direction proxy for penumbra->penumbra transitions matching acg_svgf::eval_area_shadow_nearest_q.
ACG_HD inline float gpu_eval_area_shadow_nearest_q(
    float qx, float qz, float cx, float cz, float R,
    float lx0, float lx1, float lz0, float lz1, float L) {
    const float mx = cx - qx, mz = cz - qz;
    const float m2_minus_R2 = mx * mx + mz * mz - R * R;
    const float ux_n = gpu_clamp(0.f, lx0 - qx, lx1 - qx);
    const float uz_n = gpu_clamp(0.f, lz0 - qz, lz1 - qz);
    return gpu_eval_shadow_quad(mx, mz, ux_n, uz_n, R, L, m2_minus_R2);
}

// Conservative zero-sqrt check for stage-2 fill-light occlusion by overhead rectangular area lamp,
// matching acg_scene_detail::occluded_by_lamp_fast({qx, eps, qz}, {px_pt, py_pt, pz_pt}) bit-for-bit.
ACG_HD inline bool gpu_occluded_by_lamp_fast(
    float qx, float qz, float px_pt, float py_pt, float pz_pt,
    const acg_scene_detail::SoftEmitter& lamp) {
    constexpr float eps = acg_scene_detail::eps;
    if (!(py_pt > lamp.y + 4.f * eps && eps < lamp.y - 2.f * eps)) return false;
    const float dy = py_pt - eps;
    const float t_lamp = lamp.y - eps;
    const float hx = lamp.hx - 0.001f;
    const float hz = lamp.hz - 0.001f;
    return fabsf(qx * dy + t_lamp * (px_pt - qx)) < hx * dy &&
           fabsf((qz - lamp.z) * dy + t_lamp * (pz_pt - qz)) < hz * dy;
}

struct GpuMovingBallWake {
    float cpx = 0.f, cpz = 0.f, ccx = 0.f, ccz = 0.f, R = 0.f;
    float pax0 = 0.f, pax1 = 0.f, paz0 = 0.f, paz1 = 0.f;
    float cax0 = 0.f, cax1 = 0.f, caz0 = 0.f, caz1 = 0.f;
    float ex0[4] = {}, ex1[4] = {}, ez0[4] = {}, ez1[4] = {};
    int sx0 = 0, sx1 = -1, sy0 = 0, sy1 = -1;
    std::uint8_t need_fill = 0u;
    std::uint8_t on_table = 0u;
    std::uint8_t edge_valid_mask = 0u;
    std::uint8_t pad = 0u;
};

struct alignas(16) CudaDisoccludeParams {
    const acg_svgf::GBufferPixel* curr_gbuf = nullptr;
    const acg_svgf::GBufferPixel* prev_gbuf = nullptr; // optional fallback when prev_mesh_id == nullptr
    const std::int16_t* prev_mesh_id = nullptr;
    std::uint8_t* disocclude = nullptr;
    std::uint8_t* edge_wake_mask = nullptr;            // optional: per-pixel 0x10|4-bit shadowed edge-lamp mask
    std::uint8_t* static_safe = nullptr;               // optional: stripped to 0 on wake pixels
    unsigned int* counts = nullptr;                    // [0]=uncover_count, [1]=wake_only_count

    int w = 0;
    int h = 0;
    int stage = 2;
    int rt_disocclude = 0;
    int n_moving = 0;
    std::uint8_t has_prev = 0u;
    std::uint8_t pad_flags[3] = {0u, 0u, 0u};

    float footprint = 0.f;
    float half_w = 0.f;
    float half_h = 0.f;
    float inv_cos = 1.f / acg_scene_detail::camera_cos;
    acg_scene_detail::SoftEmitter soft_lamp = acg_scene_detail::soft_lamp;
    float px_pt = acg_scene_detail::point_light_position.x;
    float py_pt = acg_scene_detail::point_light_position.y;
    float pz_pt = acg_scene_detail::point_light_position.z;
    float pad_f = 0.f;

    GpuMovingBallWake moving[16]{};
};

static_assert(std::is_trivially_copyable_v<CudaDisoccludeParams> &&
              sizeof(CudaDisoccludeParams) % 16 == 0 &&
              sizeof(CudaDisoccludeParams) <= 4096 &&
              sizeof(CudaDisoccludeParams::moving) / sizeof(GpuMovingBallWake) <= 16,
              "CudaDisoccludeParams must be trivially copyable, 16-byte aligned, <= 4096 bytes, and <= 16 wakes");

// Precompute per-frame moving-ball shadow-wake bounding boxes on host (identical to CPU render.cu).
inline CudaDisoccludeParams build_cuda_disocclude_params(
    int w, int h, float footprint, int stage, int rt_disocclude, bool has_prev,
    const acg_svgf::GBufferPixel* curr_gbuf,
    const std::int16_t* prev_mesh_id,
    const acg_svgf::GBufferPixel* prev_gbuf,
    std::uint8_t* disocclude,
    std::uint8_t* static_safe,
    unsigned int* counts,
    const float prev_ball_c[16][3],
    const float curr_ball_c[16][3],
    const float ball_r[16] = nullptr,
    const acg_scene_detail::SoftEmitter& lamp = acg_scene_detail::soft_lamp,
    const Vec& point_light = acg_scene_detail::point_light_position,
    std::uint16_t* out_wake_on_table_mask = nullptr,
    std::uint8_t* edge_wake_mask = nullptr) {
    if (out_wake_on_table_mask) *out_wake_on_table_mask = 0u;
    CudaDisoccludeParams p{};
    p.curr_gbuf = curr_gbuf;
    p.prev_gbuf = prev_gbuf;
    p.prev_mesh_id = prev_mesh_id;
    p.disocclude = disocclude;
    p.edge_wake_mask = edge_wake_mask;
    p.static_safe = static_safe;
    p.counts = counts;
    p.w = w;
    p.h = h;
    p.stage = stage;
    p.rt_disocclude = rt_disocclude;
    p.has_prev = has_prev ? 1u : 0u;
    p.footprint = footprint;
    p.half_w = 0.5f * static_cast<float>(w);
    p.half_h = 0.5f * static_cast<float>(h);
    p.inv_cos = 1.f / acg_scene_detail::camera_cos;
    p.soft_lamp = lamp;
    p.px_pt = point_light.x;
    p.py_pt = point_light.y;
    p.pz_pt = point_light.z;
    p.n_moving = 0;

    if (!has_prev || rt_disocclude < 2 || stage != 2 || w <= 0 || h <= 0 ||
        !(footprint > 0.f) || !prev_ball_c || !curr_ball_c) {
        return p;
    }

    constexpr float eps = acg_scene_detail::eps;
    const float inv_fp = 1.f / footprint;
    const float L_area = lamp.y;
    const float lx0 = -lamp.hx, lx1 = lamp.hx;
    const float lz0 = lamp.z - lamp.hz, lz1 = lamp.z + lamp.hz;
    const float L_pt = point_light.y;
    const float px_pt = point_light.x, pz_pt = point_light.z;
    const float dy_pt = L_pt - eps;
    const float t_lamp = L_area - eps;
    const bool has_lamp_occ_slab = (L_pt > L_area + 4.f * eps);
    const float inv_occ_a = has_lamp_occ_slab ? (1.f / (dy_pt - t_lamp)) : 0.f;
    const float hx_in = lamp.hx - 0.001f;
    const float hz_in = lamp.hz - 0.001f;
    const float occ_qx_lo = (-hx_in * dy_pt - t_lamp * px_pt) * inv_occ_a + 1.e-4f;
    const float occ_qx_hi = ( hx_in * dy_pt - t_lamp * px_pt) * inv_occ_a - 1.e-4f;
    const float occ_qz_lo = lamp.z + (-hz_in * dy_pt - t_lamp * (pz_pt - lamp.z)) * inv_occ_a + 1.e-4f;
    const float occ_qz_hi = lamp.z + ( hz_in * dy_pt - t_lamp * (pz_pt - lamp.z)) * inv_occ_a - 1.e-4f;

    for (int slot = 0; slot < 16; ++slot) {
        const float R = ball_r ? ball_r[slot] : acg_scene_detail::radius;
        if (!(R > 0.f) || !(L_area > 2.f * R)) continue;
        const float cpx = prev_ball_c[slot][0], cpz = prev_ball_c[slot][2];
        const float ccx = curr_ball_c[slot][0], ccz = curr_ball_c[slot][2];
        const float dcx = ccx - cpx, dcz = ccz - cpz;
        if (dcx * dcx + dcz * dcz < 1.e-12f) continue;

        const float k_area = (2.f * R) / (L_area - 2.f * R);
        const float pax0 = (cpx - R) + gpu_min(0.f, k_area * (cpx - R - lx1));
        const float pax1 = (cpx + R) + gpu_max(0.f, k_area * (cpx + R - lx0));
        const float paz0 = (cpz - R) + gpu_min(0.f, k_area * (cpz - R - lz1));
        const float paz1 = (cpz + R) + gpu_max(0.f, k_area * (cpz + R - lz0));
        const float cax0 = (ccx - R) + gpu_min(0.f, k_area * (ccx - R - lx1));
        const float cax1 = (ccx + R) + gpu_max(0.f, k_area * (ccx + R - lx0));
        const float caz0 = (ccz - R) + gpu_min(0.f, k_area * (ccz - R - lz1));
        const float caz1 = (ccz + R) + gpu_max(0.f, k_area * (ccz + R - lz0));

        float qx0 = gpu_min(pax0, cax0), qx1 = gpu_max(pax1, cax1);
        float qz0 = gpu_min(paz0, caz0), qz1 = gpu_max(paz1, caz1);

        bool need_fill = false;
        if (L_pt > 2.f * R) {
            const float k_pt = (2.f * R) / (L_pt - 2.f * R);
            const float pbx0 = (cpx - R) + gpu_min(0.f, k_pt * (cpx - R - px_pt));
            const float pbx1 = (cpx + R) + gpu_max(0.f, k_pt * (cpx + R - px_pt));
            const float pbz0 = (cpz - R) + gpu_min(0.f, k_pt * (cpz - R - pz_pt));
            const float pbz1 = (cpz + R) + gpu_max(0.f, k_pt * (cpz + R - pz_pt));
            const float cbx0 = (ccx - R) + gpu_min(0.f, k_pt * (ccx - R - px_pt));
            const float cbx1 = (ccx + R) + gpu_max(0.f, k_pt * (ccx + R - px_pt));
            const float cbz0 = (ccz - R) + gpu_min(0.f, k_pt * (ccz - R - pz_pt));
            const float cbz1 = (ccz + R) + gpu_max(0.f, k_pt * (ccz + R - pz_pt));
            const float bx0 = gpu_min(pbx0, cbx0), bx1 = gpu_max(pbx1, cbx1);
            const float bz0 = gpu_min(pbz0, cbz0), bz1 = gpu_max(pbz1, cbz1);
            need_fill = !(has_lamp_occ_slab &&
                          bx0 > occ_qx_lo && bx1 < occ_qx_hi &&
                          bz0 > occ_qz_lo && bz1 < occ_qz_hi);
            if (need_fill) {
                qx0 = gpu_min(qx0, bx0); qx1 = gpu_max(qx1, bx1);
                qz0 = gpu_min(qz0, bz0); qz1 = gpu_max(qz1, bz1);
            }
        }
        const bool on_table =
            fabsf(prev_ball_c[slot][1] - R) <= 1.e-3f &&
            fabsf(curr_ball_c[slot][1] - R) <= 1.e-3f;
        float e_x0[4] = {}, e_x1[4] = {}, e_z0[4] = {}, e_z1[4] = {};
        std::uint8_t e_valid_mask = 0u;
        if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
            if (on_table) {
                constexpr float kLedge = acg_scene_detail::edge_light_y;
                constexpr float kBoundX = acg_scene_detail::rail_x + acg_scene_detail::rail_half_width;
                constexpr float kBoundZ = acg_scene_detail::rail_z + acg_scene_detail::rail_half_width;
                for (int e = 0; e < 4; ++e) {
                    const acg_svgf::EdgeLightBallBox bx = acg_svgf::compute_edge_light_ball_box(
                        e, cpx, cpz, ccx, ccz, R,
                        acg_scene_detail::rail_x, acg_scene_detail::rail_z,
                        kLedge,
                        acg_scene_detail::edge_line_half_x, acg_scene_detail::edge_line_half_z,
                        kBoundX, kBoundZ);
                    if (!bx.valid) continue;
                    e_valid_mask = static_cast<std::uint8_t>(e_valid_mask | (1u << e));
                    e_x0[e] = bx.x0 - 1.e-4f;
                    e_x1[e] = bx.x1 + 1.e-4f;
                    e_z0[e] = bx.z0 - 1.e-4f;
                    e_z1[e] = bx.z1 + 1.e-4f;
                    if (bx.x0 < qx0) qx0 = bx.x0;
                    if (bx.x1 > qx1) qx1 = bx.x1;
                    if (bx.z0 < qz0) qz0 = bx.z0;
                    if (bx.z1 > qz1) qz1 = bx.z1;
                }
            }
        }

        const float sy0_y = (acg_scene_detail::edge_light_gain > 0.f && on_table)
            ? (acg_scene_detail::radius - acg_scene_detail::rail_top)
            : acg_scene_detail::radius;
        int sx0 = static_cast<int>(floorf(qx0 * inv_fp + p.half_w - 1.5f));
        int sx1 = static_cast<int>(ceilf(qx1 * inv_fp + p.half_w + 0.5f));
        int sy0 = static_cast<int>(floorf((qz0 * acg_scene_detail::camera_cos +
                                           acg_scene_detail::camera_sin * sy0_y) * inv_fp +
                                          p.half_h - 1.5f));
        int sy1 = static_cast<int>(ceilf((qz1 * acg_scene_detail::camera_cos +
                                          acg_scene_detail::camera_sin * acg_scene_detail::radius) * inv_fp +
                                         p.half_h + 0.5f));
        if (sx0 < 0) sx0 = 0;
        if (sx1 >= w) sx1 = w - 1;
        if (sy0 < 0) sy0 = 0;
        if (sy1 >= h) sy1 = h - 1;
        if (sx0 > sx1 || sy0 > sy1) continue;
        if (out_wake_on_table_mask && on_table) {
            *out_wake_on_table_mask |= static_cast<std::uint16_t>(1u << slot);
        }

        GpuMovingBallWake& mb = p.moving[p.n_moving++];
        mb.cpx = cpx; mb.cpz = cpz; mb.ccx = ccx; mb.ccz = ccz; mb.R = R;
        mb.pax0 = pax0; mb.pax1 = pax1; mb.paz0 = paz0; mb.paz1 = paz1;
        mb.cax0 = cax0; mb.cax1 = cax1; mb.caz0 = caz0; mb.caz1 = caz1;
        for (int e = 0; e < 4; ++e) {
            mb.ex0[e] = e_x0[e]; mb.ex1[e] = e_x1[e];
            mb.ez0[e] = e_z0[e]; mb.ez1[e] = e_z1[e];
        }
        mb.sx0 = sx0; mb.sx1 = sx1; mb.sy0 = sy0; mb.sy1 = sy1;
        mb.need_fill = need_fill ? 1u : 0u;
        mb.on_table = on_table ? 1u : 0u;
        mb.edge_valid_mask = e_valid_mask;
    }
    return p;
}

// Bitmask of moving balls whose projected shadow wake intersects the viewport and whose
// previous & current centers lie on the table plane (y == R within 1e-3), matching CPU update_svgf_gbuffer_cpu.
inline std::uint16_t compute_wake_on_table_mask(
    int w, int h, float footprint, int stage, int rt_disocclude, bool has_prev,
    const float prev_ball_c[16][3], const float curr_ball_c[16][3],
    const float ball_r[16] = nullptr,
    const acg_scene_detail::SoftEmitter& lamp = acg_scene_detail::soft_lamp,
    const Vec& point_light = acg_scene_detail::point_light_position) {
    std::uint16_t mask = 0u;
    (void)build_cuda_disocclude_params(
        w, h, footprint, stage, rt_disocclude, has_prev,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        prev_ball_c, curr_ball_c, ball_r, lamp, point_light, &mask);
    return mask;
}

// Host-side static_safe builder matching CPU update_svgf_gbuffer_cpu across svgf_static_penumbra = 0, 1, 2
// (cell certification with mode-2 penumbra_clip & stationary blockers under do_wake excluding glass from wake_mov,
//  mode-2 opaque on-table 6px inner clear / 6..36px outer Felt 1u->2u downgrade preserving CushionCloth/Timber/2u,
//  stationary ball rect scrub, and mode-2 moving-only ball halo scrub).
inline void build_static_safe_host(
    std::uint8_t* out, const std::uint8_t* base_safe,
    const acg_svgf::GBufferPixel* gbuf,
    const std::int16_t* prev_mesh_id, int w, int h,
    const acg_svgf::BallStampRect prev_rects[16], const acg_svgf::BallStampRect cur_rects[16],
    const float ball_dx[16], const float ball_dy[16],
    const acg_scene_detail::PenumbraCell* cur_penumbra,
    const std::uint8_t* prev_penumbra_unocc,
    int pen_gx, int pen_gy, int pen_cell_px,
    bool has_prev, bool penumbra_clip = false,
    int svgf_static_penumbra = 0,
    const std::uint16_t* prev_blocker_mask = nullptr,
    std::uint16_t moving_ball_mask = 0xFFFFu,
    const std::uint8_t* ball_halo_mask = nullptr,
    bool do_wake = false,
    std::uint16_t wake_on_table_mask = 0u,
    int stage = 2,
    const acg_svgf::BallStampRect* ball_halo_rects = nullptr,
    const bool* ball_glass_flag = nullptr) {
    if (!out || w <= 0 || h <= 0) return;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (!has_prev || !prev_mesh_id || !base_safe || !gbuf) {
        std::memset(out, 0, n);
        return;
    }
    std::uint16_t glass_mask = 0u;
    for (int b = 0; b < 16; ++b) {
        const bool is_gl = ball_glass_flag
            ? ball_glass_flag[b]
            : (stage == 2 && acg_scene_detail::is_glass_ball(b));
        if (is_gl) glass_mask |= static_cast<std::uint16_t>(1u << b);
    }
    const std::uint16_t wake_mov = static_cast<std::uint16_t>(
        moving_ball_mask & wake_on_table_mask & ~glass_mask);
    const std::uint16_t non_wake_mov = static_cast<std::uint16_t>(
        moving_ball_mask & ~wake_mov);
    const std::uint16_t stationary_mask = static_cast<std::uint16_t>(~wake_mov);

    const bool has_pen = (cur_penumbra != nullptr && prev_penumbra_unocc != nullptr &&
                          pen_cell_px > 0 && pen_gx > 0 && pen_gy > 0);
#if defined(_OPENMP) && !defined(__CUDA_ARCH__)
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
        const std::uint8_t* const src = base_safe + row_off;
        std::uint8_t* const dst = out + row_off;
        if (has_pen) {
            const int cy = y / pen_cell_px;
            const bool cy_ok = (cy >= 0 && cy < pen_gy);
            const std::size_t cell_row = cy_ok ? (static_cast<std::size_t>(cy) * static_cast<std::size_t>(pen_gx)) : 0u;
            int covered_x = 0;
            for (int cx = 0; cx < pen_gx; ++cx) {
                const int x0 = cx * pen_cell_px;
                if (x0 >= w) break;
                const int x1 = (x0 + pen_cell_px < w) ? (x0 + pen_cell_px) : w;
                covered_x = x1;
                bool cell_unocc = false;
                bool cell_edge_clear = false;
                bool cell_static_penumbra = false;
                if (cy_ok) {
                    const std::size_t ci = cell_row + static_cast<std::size_t>(cx);
                    const acg_scene_detail::PenumbraCell& pc = cur_penumbra[ci];
                    const std::uint8_t prev_bits = prev_penumbra_unocc[ci];
                    cell_edge_clear = (penumbra_clip && pc.edge_ball_clear != 0 && (prev_bits & 2u) != 0u);
                    cell_unocc = (pc.valid_rect != 0 && pc.static_clear != 0 &&
                                  (penumbra_clip || pc.clipped == 0) &&
                                  pc.blocker_mask == 0 && pc.contact_mask == 0 &&
                                  (prev_bits & 1u) != 0u);
                    if (svgf_static_penumbra > 0 && prev_blocker_mask != nullptr &&
                        pc.valid_rect != 0 && pc.static_clear != 0 &&
                        ((svgf_static_penumbra >= 2 && penumbra_clip) || pc.clipped == 0) &&
                        pc.blocker_mask != 0u) {
                        if (svgf_static_penumbra >= 2 && do_wake) {
                            const std::uint16_t cur_s = static_cast<std::uint16_t>(pc.blocker_mask & stationary_mask);
                            const std::uint16_t prv_s = static_cast<std::uint16_t>(prev_blocker_mask[ci] & stationary_mask);
                            cell_static_penumbra = (cur_s != 0u && cur_s == prv_s && ((cur_s & non_wake_mov) == 0u));
                        } else {
                            cell_static_penumbra = (pc.blocker_mask == prev_blocker_mask[ci] &&
                                                    ((pc.blocker_mask & moving_ball_mask) == 0u));
                        }
                    }
                }
                if (cell_edge_clear) {
                    for (int x = x0; x < x1; ++x) dst[x] = (src[x] != 0u) ? 1u : 0u;
                } else if (cell_unocc) {
                    for (int x = x0; x < x1; ++x) dst[x] = (src[x] == 1u || src[x] == 2u) ? 1u : 0u;
                } else if (cell_static_penumbra) {
                    for (int x = x0; x < x1; ++x) dst[x] = (src[x] <= 2u) ? src[x] : 0u;
                } else {
                    for (int x = x0; x < x1; ++x) dst[x] = (src[x] == 1u) ? 1u : 0u;
                }
            }
            for (int x = covered_x; x < w; ++x) dst[x] = (src[x] == 1u) ? 1u : 0u;
        } else {
            for (int x = 0; x < w; ++x) dst[x] = (src[x] == 1u) ? 1u : 0u;
        }
    }

    constexpr int kOpaqueInnerDilate = 6;
    if (prev_rects && cur_rects && ball_dx && ball_dy) {
        // Pass 1: Moving-ball dilate rings (mode-2 + do_wake opaque on-table inner 6px clear / outer 6..36px Felt 1u->2u).
        for (int b = 0; b < 16; ++b) {
            const acg_svgf::BallStampRect& pr = prev_rects[b];
            const acg_svgf::BallStampRect& cr = cur_rects[b];
            const bool pv = (pr.x0 <= pr.x1 && pr.y0 <= pr.y1);
            const bool cv = (cr.x0 <= cr.x1 && cr.y0 <= cr.y1);
            if (!pv && !cv) continue;
            const bool mv = !(gpu_isfinite(ball_dx[b]) && gpu_isfinite(ball_dy[b])) ||
                            (fabsf(ball_dx[b]) + fabsf(ball_dy[b]) > 0.05f);
            if (!mv) continue;
            const int ux0 = (pv && cv) ? (pr.x0 < cr.x0 ? pr.x0 : cr.x0) : (pv ? pr.x0 : cr.x0);
            const int ux1 = (pv && cv) ? (pr.x1 > cr.x1 ? pr.x1 : cr.x1) : (pv ? pr.x1 : cr.x1);
            const int uy0 = (pv && cv) ? (pr.y0 < cr.y0 ? pr.y0 : cr.y0) : (pv ? pr.y0 : cr.y0);
            const int uy1 = (pv && cv) ? (pr.y1 > cr.y1 ? pr.y1 : cr.y1) : (pv ? pr.y1 : cr.y1);
            const int b_dilate = acg_scene_detail::moving_ball_static_safe_dilate_px(b, stage, w, h);
            const int sx0 = (ux0 - b_dilate > 0) ? (ux0 - b_dilate) : 0;
            const int sx1 = (ux1 + b_dilate < w - 1) ? (ux1 + b_dilate) : (w - 1);
            const int sy0 = (uy0 - b_dilate > 0) ? (uy0 - b_dilate) : 0;
            const int sy1 = (uy1 + b_dilate < h - 1) ? (uy1 + b_dilate) : (h - 1);
            if (sx0 > sx1 || sy0 > sy1) continue;
            const bool full_clear =
                (((glass_mask >> b) & 1u) != 0u) ||
                (((wake_on_table_mask >> b) & 1u) == 0u);
            if (svgf_static_penumbra >= 2 && do_wake && !full_clear) {
                const int ix0 = (ux0 - kOpaqueInnerDilate > 0) ? (ux0 - kOpaqueInnerDilate) : 0;
                const int ix1 = (ux1 + kOpaqueInnerDilate < w - 1) ? (ux1 + kOpaqueInnerDilate) : (w - 1);
                const int iy0 = (uy0 - kOpaqueInnerDilate > 0) ? (uy0 - kOpaqueInnerDilate) : 0;
                const int iy1 = (uy1 + kOpaqueInnerDilate < h - 1) ? (uy1 + kOpaqueInnerDilate) : (h - 1);
                for (int y = sy0; y <= sy1; ++y) {
                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
                    std::uint8_t* const dst = out + row;
                    const bool y_in = (y >= iy0 && y <= iy1);
                    for (int x = sx0; x <= sx1; ++x) {
                        if (y_in && x >= ix0 && x <= ix1) {
                            dst[x] = 0u;
                        } else if (gbuf[row + static_cast<std::size_t>(x)].mesh_id == 0 && dst[x] == 1u) {
                            dst[x] = 2u;
                        }
                    }
                }
            } else {
                const std::size_t span = static_cast<std::size_t>(sx1 - sx0 + 1);
                for (int y = sy0; y <= sy1; ++y) {
                    std::memset(out + static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                                static_cast<std::size_t>(sx0), 0, span);
                }
            }
        }
        // Pass 2: Stationary-ball rect scrub.
        auto scrub_rect = [&](const acg_svgf::BallStampRect& rc) {
            if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
            const int rx0 = (rc.x0 > 0) ? rc.x0 : 0;
            const int rx1 = (rc.x1 < w - 1) ? rc.x1 : (w - 1);
            const int ry0 = (rc.y0 > 0) ? rc.y0 : 0;
            const int ry1 = (rc.y1 < h - 1) ? rc.y1 : (h - 1);
            for (int y = ry0; y <= ry1; ++y) {
                const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
                for (int x = rx0; x <= rx1; ++x) {
                    const std::size_t i = row_off + static_cast<std::size_t>(x);
                    const acg_svgf::GBufferPixel& gb = gbuf[i];
                    if (gb.mesh_id < 0 || gb.mesh_id >= 100 || gb.is_glass ||
                        prev_mesh_id[i] != gb.mesh_id) {
                        out[i] = 0u;
                    }
                }
            }
        };
        for (int b = 0; b < 16; ++b) {
            const acg_svgf::BallStampRect& pr = prev_rects[b];
            const acg_svgf::BallStampRect& cr = cur_rects[b];
            const bool pv = (pr.x0 <= pr.x1 && pr.y0 <= pr.y1);
            const bool cv = (cr.x0 <= cr.x1 && cr.y0 <= cr.y1);
            if (!pv && !cv) continue;
            const bool mv = !(gpu_isfinite(ball_dx[b]) && gpu_isfinite(ball_dy[b])) ||
                            (fabsf(ball_dx[b]) + fabsf(ball_dy[b]) > 0.05f);
            if (mv) continue;
            if (pv) scrub_rect(pr);
            if (cv) scrub_rect(cr);
        }
    }

    // Pass 3: Ball halo scrub (mode 1 scrubs all opaque ball halos; mode 2 skips stationary balls).
    if (svgf_static_penumbra > 0 && stage == 2 && ball_halo_mask != nullptr) {
        if (ball_halo_rects != nullptr) {
            for (int s = 0; s < 16; ++s) {
                if (svgf_static_penumbra >= 2 && ((moving_ball_mask >> s) & 1u) == 0u) continue;
                const acg_svgf::BallStampRect& rc = ball_halo_rects[s];
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                const int rx0 = (rc.x0 > 0) ? rc.x0 : 0;
                const int rx1 = (rc.x1 < w - 1) ? rc.x1 : (w - 1);
                const int ry0 = (rc.y0 > 0) ? rc.y0 : 0;
                const int ry1 = (rc.y1 < h - 1) ? rc.y1 : (h - 1);
                for (int y = ry0; y <= ry1; ++y) {
                    const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
                    for (int x = rx0; x <= rx1; ++x) {
                        const std::size_t i = row_off + static_cast<std::size_t>(x);
                        if (ball_halo_mask[i] != 0u && out[i] == 2u) out[i] = 0u;
                    }
                }
            }
        } else if (svgf_static_penumbra == 1) {
            for (std::size_t i = 0; i < n; ++i) {
                if (ball_halo_mask[i] != 0u && out[i] == 2u) out[i] = 0u;
            }
        } else if (cur_rects != nullptr) {
            for (int s = 0; s < 16; ++s) {
                if (((moving_ball_mask >> s) & 1u) == 0u || ((glass_mask >> s) & 1u) != 0u) continue;
                const acg_svgf::BallStampRect& rc = cur_rects[s];
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                const int rx0 = (rc.x0 - 2 > 0) ? (rc.x0 - 2) : 0;
                const int rx1 = (rc.x1 + 2 < w - 1) ? (rc.x1 + 2) : (w - 1);
                const int ry0 = (rc.y0 - 2 > 0) ? (rc.y0 - 2) : 0;
                const int ry1 = (rc.y1 + 2 < h - 1) ? (rc.y1 + 2) : (h - 1);
                for (int y = ry0; y <= ry1; ++y) {
                    const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
                    for (int x = rx0; x <= rx1; ++x) {
                        const std::size_t i = row_off + static_cast<std::size_t>(x);
                        if (ball_halo_mask[i] != 0u && out[i] == 2u) out[i] = 0u;
                    }
                }
            }
        }
    }
}

// GPU-resident static-safe builder (bit-for-bit identical to build_static_safe_host,
// eliminating full-frame CPU scan and per-frame static_safe PCIe H2D upload).
struct alignas(16) GpuStaticSafeParams {
    std::uint8_t* out = nullptr;
    const std::uint8_t* base_safe = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::int16_t* prev_mesh_id = nullptr;
    const acg_scene_detail::PenumbraCell* cur_penumbra = nullptr;
    const std::uint8_t* prev_penumbra_unocc = nullptr;
    const std::uint16_t* prev_blocker_mask = nullptr;
    const std::uint8_t* ball_halo_mask = nullptr;

    acg_svgf::BallStampRect mov_dil[16]{};
    acg_svgf::BallStampRect mov_inner[16]{};
    acg_svgf::BallStampRect stat_scrub[32]{};
    acg_svgf::BallStampRect halo_scrub[16]{};
    std::uint8_t mov_full_clear[16]{};

    int w = 0, h = 0;
    int pen_gx = 0, pen_gy = 0, pen_cell_px = 0;
    int svgf_static_penumbra = 0;
    int mov_cnt = 0, stat_cnt = 0, halo_cnt = 0;
    std::uint16_t moving_ball_mask = 0xFFFFu;
    std::uint16_t non_wake_mov = 0u;
    std::uint16_t stationary_mask = 0xFFFFu;
    std::uint8_t has_prev = 0u;
    std::uint8_t has_pen = 0u;
    std::uint8_t penumbra_clip = 0u;
    std::uint8_t do_wake = 0u;
    std::uint8_t halo_all = 0u;
    std::uint8_t pad0 = 0u;
};

static_assert(std::is_trivially_copyable_v<GpuStaticSafeParams>,
              "GpuStaticSafeParams must be trivially copyable");
static_assert(sizeof(GpuStaticSafeParams) <= 4096,
              "GpuStaticSafeParams must fit in __grid_constant__ 4KB limit");

inline GpuStaticSafeParams build_gpu_static_safe_params(
    std::uint8_t* out, const std::uint8_t* base_safe,
    const acg_svgf::GBufferPixel* gbuf,
    const std::int16_t* prev_mesh_id, int w, int h,
    const acg_svgf::BallStampRect prev_rects[16], const acg_svgf::BallStampRect cur_rects[16],
    const float ball_dx[16], const float ball_dy[16],
    const acg_scene_detail::PenumbraCell* cur_penumbra,
    const std::uint8_t* prev_penumbra_unocc,
    int pen_gx, int pen_gy, int pen_cell_px,
    bool has_prev, bool penumbra_clip = false,
    int svgf_static_penumbra = 0,
    const std::uint16_t* prev_blocker_mask = nullptr,
    std::uint16_t moving_ball_mask = 0xFFFFu,
    const std::uint8_t* ball_halo_mask = nullptr,
    bool do_wake = false,
    std::uint16_t wake_on_table_mask = 0u,
    int stage = 2,
    const acg_svgf::BallStampRect* ball_halo_rects = nullptr,
    const bool* ball_glass_flag = nullptr) {
    GpuStaticSafeParams p{};
    p.out = out;
    p.base_safe = base_safe;
    p.gbuf = gbuf;
    p.prev_mesh_id = prev_mesh_id;
    p.cur_penumbra = cur_penumbra;
    p.prev_penumbra_unocc = prev_penumbra_unocc;
    p.prev_blocker_mask = prev_blocker_mask;
    p.ball_halo_mask = (svgf_static_penumbra > 0 && stage == 2) ? ball_halo_mask : nullptr;
    p.w = w;
    p.h = h;
    p.pen_gx = pen_gx;
    p.pen_gy = pen_gy;
    p.pen_cell_px = pen_cell_px;
    p.svgf_static_penumbra = svgf_static_penumbra;
    p.has_prev = (has_prev && prev_mesh_id && base_safe && gbuf) ? 1u : 0u;
    p.has_pen = (cur_penumbra != nullptr && prev_penumbra_unocc != nullptr &&
                 pen_cell_px > 0 && pen_gx > 0 && pen_gy > 0) ? 1u : 0u;
    p.penumbra_clip = penumbra_clip ? 1u : 0u;
    p.do_wake = do_wake ? 1u : 0u;
    p.moving_ball_mask = moving_ball_mask;
    if (!p.has_prev || w <= 0 || h <= 0) return p;

    std::uint16_t glass_mask = 0u;
    for (int b = 0; b < 16; ++b) {
        const bool is_gl = ball_glass_flag
            ? ball_glass_flag[b]
            : (stage == 2 && acg_scene_detail::is_glass_ball(b));
        if (is_gl) glass_mask |= static_cast<std::uint16_t>(1u << b);
    }
    const std::uint16_t wake_mov = static_cast<std::uint16_t>(
        moving_ball_mask & wake_on_table_mask & ~glass_mask);
    p.non_wake_mov = static_cast<std::uint16_t>(moving_ball_mask & ~wake_mov);
    p.stationary_mask = static_cast<std::uint16_t>(~wake_mov);

    constexpr int kOpaqueInnerDilate = 6;
    if (prev_rects && cur_rects && ball_dx && ball_dy) {
        for (int b = 0; b < 16; ++b) {
            const acg_svgf::BallStampRect& pr = prev_rects[b];
            const acg_svgf::BallStampRect& cr = cur_rects[b];
            const bool pv = (pr.x0 <= pr.x1 && pr.y0 <= pr.y1);
            const bool cv = (cr.x0 <= cr.x1 && cr.y0 <= cr.y1);
            if (!pv && !cv) continue;
            const bool mv = !(std::isfinite(ball_dx[b]) && std::isfinite(ball_dy[b])) ||
                            (std::fabs(ball_dx[b]) + std::fabs(ball_dy[b]) > 0.05f);
            if (mv) {
                const int ux0 = (pv && cv) ? (pr.x0 < cr.x0 ? pr.x0 : cr.x0) : (pv ? pr.x0 : cr.x0);
                const int ux1 = (pv && cv) ? (pr.x1 > cr.x1 ? pr.x1 : cr.x1) : (pv ? pr.x1 : cr.x1);
                const int uy0 = (pv && cv) ? (pr.y0 < cr.y0 ? pr.y0 : cr.y0) : (pv ? pr.y0 : cr.y0);
                const int uy1 = (pv && cv) ? (pr.y1 > cr.y1 ? pr.y1 : cr.y1) : (pv ? pr.y1 : cr.y1);
                const int b_dilate = acg_scene_detail::moving_ball_static_safe_dilate_px(b, stage, w, h);
                const int sx0 = (ux0 - b_dilate > 0) ? (ux0 - b_dilate) : 0;
                const int sx1 = (ux1 + b_dilate < w - 1) ? (ux1 + b_dilate) : (w - 1);
                const int sy0 = (uy0 - b_dilate > 0) ? (uy0 - b_dilate) : 0;
                const int sy1 = (uy1 + b_dilate < h - 1) ? (uy1 + b_dilate) : (h - 1);
                if (sx0 > sx1 || sy0 > sy1) continue;
                const bool full_clear =
                    (((glass_mask >> b) & 1u) != 0u) ||
                    (((wake_on_table_mask >> b) & 1u) == 0u);
                const int k = p.mov_cnt++;
                p.mov_dil[k] = {sx0, sx1, sy0, sy1};
                if (svgf_static_penumbra >= 2 && do_wake && !full_clear) {
                    p.mov_full_clear[k] = 0u;
                    const int ix0 = (ux0 - kOpaqueInnerDilate > 0) ? (ux0 - kOpaqueInnerDilate) : 0;
                    const int ix1 = (ux1 + kOpaqueInnerDilate < w - 1) ? (ux1 + kOpaqueInnerDilate) : (w - 1);
                    const int iy0 = (uy0 - kOpaqueInnerDilate > 0) ? (uy0 - kOpaqueInnerDilate) : 0;
                    const int iy1 = (uy1 + kOpaqueInnerDilate < h - 1) ? (uy1 + kOpaqueInnerDilate) : (h - 1);
                    p.mov_inner[k] = {ix0, ix1, iy0, iy1};
                } else {
                    p.mov_full_clear[k] = 1u;
                    p.mov_inner[k] = {1, 0, 1, 0};
                }
            } else {
                auto add_stat = [&](const acg_svgf::BallStampRect& rc) {
                    const int rx0 = (rc.x0 > 0) ? rc.x0 : 0;
                    const int rx1 = (rc.x1 < w - 1) ? rc.x1 : (w - 1);
                    const int ry0 = (rc.y0 > 0) ? rc.y0 : 0;
                    const int ry1 = (rc.y1 < h - 1) ? rc.y1 : (h - 1);
                    if (rx0 <= rx1 && ry0 <= ry1 && p.stat_cnt < 32) {
                        p.stat_scrub[p.stat_cnt++] = {rx0, rx1, ry0, ry1};
                    }
                };
                if (pv) add_stat(pr);
                if (cv) add_stat(cr);
            }
        }
    }
    if (p.ball_halo_mask != nullptr) {
        if (ball_halo_rects != nullptr) {
            for (int s = 0; s < 16; ++s) {
                if (svgf_static_penumbra >= 2 && ((moving_ball_mask >> s) & 1u) == 0u) continue;
                const acg_svgf::BallStampRect& rc = ball_halo_rects[s];
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                const int rx0 = (rc.x0 > 0) ? rc.x0 : 0;
                const int rx1 = (rc.x1 < w - 1) ? rc.x1 : (w - 1);
                const int ry0 = (rc.y0 > 0) ? rc.y0 : 0;
                const int ry1 = (rc.y1 < h - 1) ? rc.y1 : (h - 1);
                if (rx0 <= rx1 && ry0 <= ry1) p.halo_scrub[p.halo_cnt++] = {rx0, rx1, ry0, ry1};
            }
        } else if (svgf_static_penumbra == 1) {
            p.halo_all = 1u;
        } else if (cur_rects != nullptr) {
            for (int s = 0; s < 16; ++s) {
                if (((moving_ball_mask >> s) & 1u) == 0u || ((glass_mask >> s) & 1u) != 0u) continue;
                const acg_svgf::BallStampRect& rc = cur_rects[s];
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                const int rx0 = (rc.x0 - 2 > 0) ? (rc.x0 - 2) : 0;
                const int rx1 = (rc.x1 + 2 < w - 1) ? (rc.x1 + 2) : (w - 1);
                const int ry0 = (rc.y0 - 2 > 0) ? (rc.y0 - 2) : 0;
                const int ry1 = (rc.y1 + 2 < h - 1) ? (rc.y1 + 2) : (h - 1);
                if (rx0 <= rx1 && ry0 <= ry1) p.halo_scrub[p.halo_cnt++] = {rx0, rx1, ry0, ry1};
            }
        }
    }
    return p;
}

ACG_HD inline void gpu_build_static_safe_pixel(int x, int y, const GpuStaticSafeParams& p) {
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(p.w) + static_cast<std::size_t>(x);
    if (!p.has_prev) {
        p.out[i] = 0u;
        return;
    }
    const std::uint8_t src_v = p.base_safe[i];
    std::uint8_t val = (src_v == 1u) ? 1u : 0u;
    if (p.has_pen) {
        const int cx = x / p.pen_cell_px;
        const int cy = y / p.pen_cell_px;
        if (cx >= 0 && cx < p.pen_gx && cy >= 0 && cy < p.pen_gy) {
            const std::size_t ci = static_cast<std::size_t>(cy) * static_cast<std::size_t>(p.pen_gx) +
                                   static_cast<std::size_t>(cx);
            const acg_scene_detail::PenumbraCell& pc = p.cur_penumbra[ci];
            const std::uint8_t prev_bits = p.prev_penumbra_unocc[ci];
            const bool cell_edge_clear =
                (p.penumbra_clip != 0u && pc.edge_ball_clear != 0 && (prev_bits & 2u) != 0u);
            if (cell_edge_clear) {
                val = (src_v != 0u) ? 1u : 0u;
            } else {
                const bool cell_unocc =
                    (pc.valid_rect != 0 && pc.static_clear != 0 &&
                     (p.penumbra_clip != 0u || pc.clipped == 0) &&
                     pc.blocker_mask == 0 && pc.contact_mask == 0 &&
                     (prev_bits & 1u) != 0u);
                if (cell_unocc) {
                    val = (src_v == 1u || src_v == 2u) ? 1u : 0u;
                } else if (p.svgf_static_penumbra > 0 && p.prev_blocker_mask != nullptr &&
                           pc.valid_rect != 0 && pc.static_clear != 0 &&
                           ((p.svgf_static_penumbra >= 2 && p.penumbra_clip != 0u) || pc.clipped == 0) &&
                           pc.blocker_mask != 0u) {
                    bool cell_static_penumbra = false;
                    if (p.svgf_static_penumbra >= 2 && p.do_wake != 0u) {
                        const std::uint16_t cur_s = static_cast<std::uint16_t>(pc.blocker_mask & p.stationary_mask);
                        const std::uint16_t prv_s = static_cast<std::uint16_t>(p.prev_blocker_mask[ci] & p.stationary_mask);
                        cell_static_penumbra = (cur_s != 0u && cur_s == prv_s && ((cur_s & p.non_wake_mov) == 0u));
                    } else {
                        cell_static_penumbra = (pc.blocker_mask == p.prev_blocker_mask[ci] &&
                                                ((pc.blocker_mask & p.moving_ball_mask) == 0u));
                    }
                    if (cell_static_penumbra) {
                        val = (src_v <= 2u) ? src_v : 0u;
                    }
                }
            }
        }
    }
    if (val != 0u && p.mov_cnt > 0) {
        const std::int16_t cur_mid = p.gbuf[i].mesh_id;
        for (int k = 0; k < p.mov_cnt; ++k) {
            const acg_svgf::BallStampRect& rc = p.mov_dil[k];
            if (x >= rc.x0 && x <= rc.x1 && y >= rc.y0 && y <= rc.y1) {
                if (p.mov_full_clear[k] != 0u) {
                    val = 0u;
                    break;
                }
                const acg_svgf::BallStampRect& ir = p.mov_inner[k];
                if (x >= ir.x0 && x <= ir.x1 && y >= ir.y0 && y <= ir.y1) {
                    val = 0u;
                    break;
                }
                if (cur_mid == 0 && val == 1u) {
                    val = 2u;
                }
            }
        }
    }
    if (val != 0u && p.stat_cnt > 0) {
        for (int k = 0; k < p.stat_cnt; ++k) {
            const acg_svgf::BallStampRect& rc = p.stat_scrub[k];
            if (x >= rc.x0 && x <= rc.x1 && y >= rc.y0 && y <= rc.y1) {
                const acg_svgf::GBufferPixel& gb = p.gbuf[i];
                if (gb.mesh_id < 0 || gb.mesh_id >= 100 || gb.is_glass ||
                    p.prev_mesh_id[i] != gb.mesh_id) {
                    val = 0u;
                }
                break;
            }
        }
    }
    if (val == 2u && p.ball_halo_mask != nullptr && p.ball_halo_mask[i] != 0u) {
        if (p.halo_all != 0u) {
            val = 0u;
        } else {
            for (int k = 0; k < p.halo_cnt; ++k) {
                const acg_svgf::BallStampRect& rc = p.halo_scrub[k];
                if (x >= rc.x0 && x <= rc.x1 && y >= rc.y0 && y <= rc.y1) {
                    val = 0u;
                    break;
                }
            }
        }
    }
    p.out[i] = val;
}

// GPU-resident G-buffer ball stamper (bit-for-bit parity with CPU stamp_svgf_balls,
// eliminating single-threaded CPU material_ball loops & per-frame dirty G-buffer H2D uploads).
ACG_HD inline float gpu_nextafterf(float x, float y) {
#ifdef __CUDA_ARCH__
    return nextafterf(x, y);
#else
    return std::nextafter(x, y);
#endif
}

struct alignas(16) GpuStampGbufParams {
    acg_svgf::GBufferPixel* gbuf = nullptr;
    const acg_svgf::GBufferPixel* static_gbuf = nullptr;
    const acg_scene_detail::Balls* balls = nullptr;
    std::uint8_t* ball_halo_mask = nullptr;

    acg_svgf::BallStampRect prev_rects[16]{};
    acg_svgf::BallStampRect cur_rects[16]{};
    acg_svgf::BallStampRect prev_halo_rects[16]{};
    acg_svgf::BallStampRect cur_halo_rects[16]{};
    acg_svgf::BallStampRect glass_halo_rects[acg_scene_detail::kGlassSlotCount]{};
    float glass_halo_cx[acg_scene_detail::kGlassSlotCount]{};
    float glass_halo_cy[acg_scene_detail::kGlassSlotCount]{};
    float glass_halo_r2[acg_scene_detail::kGlassSlotCount]{};
    float ball_halo_cx[16]{};
    float ball_halo_cy[16]{};
    float ball_halo_r2[16]{};

    int w = 0, h = 0, stage = 2;
    float footprint = 0.f;
    float ball_time = 0.f;
    int glass_halo = 0;
    int ball_halo = 0;
    std::uint8_t store_ball_albedo = 0u;
    std::uint8_t had_prev = 0u;
    std::uint8_t _pad0 = 0u, _pad1 = 0u;
};

static_assert(std::is_trivially_copyable_v<GpuStampGbufParams>,
              "GpuStampGbufParams must be trivially copyable");
static_assert(sizeof(GpuStampGbufParams) <= 4096,
              "GpuStampGbufParams must fit in __grid_constant__ 4KB limit");

inline GpuStampGbufParams build_gpu_stamp_gbuf_params(
    acg_svgf::GBufferPixel* gbuf,
    const acg_svgf::GBufferPixel* static_gbuf,
    const acg_scene_detail::Balls* device_balls,
    const acg_scene_detail::Balls& host_balls,
    int w, int h, float footprint, int stage,
    const acg_svgf::BallStampRect prev_rects[16],
    acg_svgf::BallStampRect out_cur_rects[16],
    bool had_prev,
    int glass_halo,
    int ball_halo,
    std::uint8_t* ball_halo_mask,
    const acg_svgf::BallStampRect* prev_ball_halo_rects,
    acg_svgf::BallStampRect* out_cur_ball_halo_rects,
    int store_ball_albedo,
    float ball_time) {
    using namespace acg_scene_detail;
    GpuStampGbufParams p{};
    p.gbuf = gbuf;
    p.static_gbuf = static_gbuf;
    p.balls = device_balls;
    p.ball_halo_mask = (stage == 2 && ball_halo > 0) ? ball_halo_mask : nullptr;
    p.w = w;
    p.h = h;
    p.stage = stage;
    p.footprint = footprint;
    p.ball_time = ball_time;
    p.glass_halo = (stage == 2) ? glass_halo : 0;
    p.ball_halo = (stage == 2) ? ball_halo : 0;
    p.store_ball_albedo = static_cast<std::uint8_t>((store_ball_albedo < 0) ? 0 : (store_ball_albedo > 3 ? 3 : store_ball_albedo));
    p.had_prev = had_prev ? 1u : 0u;

    const float inv_fp = 1.f / footprint;
    for (int slot = 0; slot < 16; ++slot) {
        p.prev_rects[slot] = had_prev ? prev_rects[slot] : acg_svgf::BallStampRect{1, 0, 1, 0};
        p.prev_halo_rects[slot] = (had_prev && prev_ball_halo_rects)
            ? prev_ball_halo_rects[slot] : acg_svgf::BallStampRect{1, 0, 1, 0};
        p.cur_halo_rects[slot] = {1, 0, 1, 0};
        const Vec c = host_balls.c[slot];
        const float r_surf = ball_surface_radius(slot, stage);
        if (!(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) || (c.y + r_surf <= 0.f)) {
            p.cur_rects[slot] = {1, 0, 1, 0};
            out_cur_rects[slot] = {1, 0, 1, 0};
            if (out_cur_ball_halo_rects) out_cur_ball_halo_rects[slot] = {1, 0, 1, 0};
            continue;
        }
        const float cx_px = c.x * inv_fp + 0.5f * float(w);
        const float cz_w = (stage == 2) ? camera_screen_z(c) : c.z;
        const float cy_px = cz_w * inv_fp + 0.5f * float(h);
        const float rad_px = r_surf * inv_fp + 2.f;
        const int x0 = std::max(0, int(std::floor(cx_px - rad_px)));
        const int x1 = std::min(w - 1, int(std::ceil(cx_px + rad_px)));
        const int y0 = std::max(0, int(std::floor(cy_px - rad_px)));
        const int y1 = std::min(h - 1, int(std::ceil(cy_px + rad_px)));
        p.cur_rects[slot] = {x0, x1, y0, y1};
        out_cur_rects[slot] = {x0, x1, y0, y1};
        if (p.ball_halo > 0 && p.ball_halo_mask != nullptr && !is_glass_ball(slot)) {
            const float r_halo = r_surf * inv_fp + float(p.ball_halo);
            const int hx0 = std::max(0, int(std::floor(cx_px - r_halo - 1.f)));
            const int hx1 = std::min(w - 1, int(std::ceil(cx_px + r_halo + 1.f)));
            const int hy0 = std::max(0, int(std::floor(cy_px - r_halo - 1.f)));
            const int hy1 = std::min(h - 1, int(std::ceil(cy_px + r_halo + 1.f)));
            if (hx0 <= hx1 && hy0 <= hy1) {
                p.cur_halo_rects[slot] = {hx0, hx1, hy0, hy1};
                p.ball_halo_cx[slot] = cx_px;
                p.ball_halo_cy[slot] = cy_px;
                p.ball_halo_r2[slot] = r_halo * r_halo;
            }
        }
        if (out_cur_ball_halo_rects) out_cur_ball_halo_rects[slot] = p.cur_halo_rects[slot];
    }
    for (int k = 0; k < kGlassSlotCount; ++k) p.glass_halo_rects[k] = {1, 0, 1, 0};
    if (p.glass_halo > 0) {
        for (int k = 0; k < kGlassSlotCount; ++k) {
            const int slot = glass_slot_at(k);
            const Vec c = host_balls.c[slot];
            const float r_surf = ball_surface_radius(slot, stage);
            if (!(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) || (c.y + r_surf <= 0.f)) continue;
            const float cx_px = c.x * inv_fp + 0.5f * float(w);
            const float cy_px = camera_screen_z(c) * inv_fp + 0.5f * float(h);
            const float r_halo = r_surf * inv_fp + float(p.glass_halo);
            const int hx0 = std::max(0, int(std::floor(cx_px - r_halo - 1.f)));
            const int hx1 = std::min(w - 1, int(std::ceil(cx_px + r_halo + 1.f)));
            const int hy0 = std::max(0, int(std::floor(cy_px - r_halo - 1.f)));
            const int hy1 = std::min(h - 1, int(std::ceil(cy_px + r_halo + 1.f)));
            if (hx0 <= hx1 && hy0 <= hy1) {
                p.glass_halo_rects[k] = {hx0, hx1, hy0, hy1};
                p.glass_halo_cx[k] = cx_px;
                p.glass_halo_cy[k] = cy_px;
                p.glass_halo_r2[k] = r_halo * r_halo;
                if (out_cur_rects[slot].x0 > out_cur_rects[slot].x1 || out_cur_rects[slot].y0 > out_cur_rects[slot].y1) {
                    out_cur_rects[slot] = {hx0, hx1, hy0, hy1};
                } else {
                    out_cur_rects[slot].x0 = std::min(out_cur_rects[slot].x0, hx0);
                    out_cur_rects[slot].x1 = std::max(out_cur_rects[slot].x1, hx1);
                    out_cur_rects[slot].y0 = std::min(out_cur_rects[slot].y0, hy0);
                    out_cur_rects[slot].y1 = std::max(out_cur_rects[slot].y1, hy1);
                }
            }
        }
    }
    return p;
}

ACG_HD inline void gpu_stamp_gbuf_pixel(int x, int y, const GpuStampGbufParams& p) {
    using namespace acg_scene_detail;
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(p.w) + static_cast<std::size_t>(x);
    bool in_prev = (p.had_prev == 0u);
    if (!in_prev) {
        for (int s = 0; s < 16; ++s) {
            const acg_svgf::BallStampRect& rc = p.prev_rects[s];
            if (x >= rc.x0 && x <= rc.x1 && y >= rc.y0 && y <= rc.y1) { in_prev = true; break; }
        }
    }
    bool in_cur = false;
    for (int s = 0; s < 16; ++s) {
        const acg_svgf::BallStampRect& rc = p.cur_rects[s];
        if (x >= rc.x0 && x <= rc.x1 && y >= rc.y0 && y <= rc.y1) { in_cur = true; break; }
    }
    bool in_ghalo = false;
    if (p.glass_halo > 0) {
        for (int k = 0; k < kGlassSlotCount; ++k) {
            const acg_svgf::BallStampRect& rc = p.glass_halo_rects[k];
            if (x >= rc.x0 && x <= rc.x1 && y >= rc.y0 && y <= rc.y1) { in_ghalo = true; break; }
        }
    }
    bool in_bhalo_prev = false, in_bhalo_cur = false;
    if (p.ball_halo_mask != nullptr) {
        for (int s = 0; s < 16; ++s) {
            const acg_svgf::BallStampRect& pr = p.prev_halo_rects[s];
            if (x >= pr.x0 && x <= pr.x1 && y >= pr.y0 && y <= pr.y1) { in_bhalo_prev = true; break; }
        }
        for (int s = 0; s < 16; ++s) {
            const acg_svgf::BallStampRect& cr = p.cur_halo_rects[s];
            if (x >= cr.x0 && x <= cr.x1 && y >= cr.y0 && y <= cr.y1) { in_bhalo_cur = true; break; }
        }
    }
    if (!in_prev && !in_cur && !in_ghalo && !in_bhalo_prev && !in_bhalo_cur) return;

    acg_svgf::GBufferPixel gp = in_prev ? p.static_gbuf[i] : p.gbuf[i];
    bool dirty = in_prev;

    if (in_cur) {
        const Ray ray = camera_guide(camera_plane(float(x) + 0.5f, float(y) + 0.5f, p.w, p.h, p.footprint), p.stage);
        const Balls& bstate = *p.balls;
        for (int slot = 0; slot < 16; ++slot) {
            const acg_svgf::BallStampRect& rc = p.cur_rects[slot];
            if (x < rc.x0 || x > rc.x1 || y < rc.y0 || y > rc.y1) continue;
            const Vec c = bstate.c[slot];
            const float r_surf = ball_surface_radius(slot, p.stage);
            const float tmax = (gp.mesh_id < 0) ? far_t
                : (gp.mesh_id < 100 ? gpu_nextafterf(gp.depth, far_t) : gp.depth);
            float t_ball = 0.f;
            if (!sphere_t(ray, c, r_surf, eps, tmax, t_ball)) continue;
            const Vec n = unit((ray.o - c) + ray.d * t_ball);
            const Vec geom = dot(-ray.d, n) > 0.f ? n : -n;
            const std::uint8_t glass = (p.stage == 2 && is_glass_ball(slot)) ? 1u : 0u;
            gp.nx = geom.x; gp.ny = geom.y; gp.nz = geom.z;
            gp.depth = t_ball;
            std::uint8_t ball_demod = 0u;
            if (p.store_ball_albedo != 0u && !glass) {
                Hit bh{};
                bh.mat = Ball;
                bh.id = slot;
                bh.normal = n;
                const float bfp = lo(.30f, p.footprint / radius);
                const Material bm = material_ball(bh, bstate, p.ball_time, p.stage, bfp);
                if (p.store_ball_albedo >= 3u) {
                    if (peak(bm.diffuse) > 0.05f) {
                        gp.ar = hi(bm.diffuse.x, 0.05f);
                        gp.ag = hi(bm.diffuse.y, 0.05f);
                        gp.ab = hi(bm.diffuse.z, 0.05f);
                        ball_demod = 1u;
                    } else {
                        gp.ar = 1.f; gp.ag = 1.f; gp.ab = 1.f;
                        ball_demod = 0u;
                    }
                } else {
                    const Vec ba = bm.diffuse + bm.f0;
                    const float min_alb = (p.store_ball_albedo >= 2u && peak(bm.diffuse) > 0.10f) ? 0.08f : 0.02f;
                    gp.ar = hi(ba.x, min_alb);
                    gp.ag = hi(ba.y, min_alb);
                    gp.ab = hi(ba.z, min_alb);
                    if (p.store_ball_albedo >= 2u && peak(bm.diffuse) > 0.10f) ball_demod = 1u;
                }
            } else {
                gp.ar = 1.f; gp.ag = 1.f; gp.ab = 1.f;
            }
            gp.mesh_id = static_cast<std::int16_t>(100 + slot);
            gp.demodulate = ball_demod;
            gp.is_glass = glass;
            dirty = true;
        }
    }
    if (in_ghalo) {
        const float px_c = float(x) + 0.5f, py_c = float(y) + 0.5f;
        for (int k = 0; k < kGlassSlotCount; ++k) {
            const acg_svgf::BallStampRect& rc = p.glass_halo_rects[k];
            if (x < rc.x0 || x > rc.x1 || y < rc.y0 || y > rc.y1) continue;
            const float dx = px_c - p.glass_halo_cx[k];
            const float dy = py_c - p.glass_halo_cy[k];
            if (dx * dx + dy * dy <= p.glass_halo_r2[k]) {
                gp.is_glass = 1u;
                dirty = true;
            }
        }
    }
    if (dirty) p.gbuf[i] = gp;
    if (p.ball_halo_mask != nullptr && (in_bhalo_prev || in_bhalo_cur)) {
        std::uint8_t hm = 0u;
        if (in_bhalo_cur && gp.mesh_id < 100 && !gp.is_glass) {
            const float px_c = float(x) + 0.5f, py_c = float(y) + 0.5f;
            for (int s = 0; s < 16; ++s) {
                const acg_svgf::BallStampRect& rc = p.cur_halo_rects[s];
                if (x < rc.x0 || x > rc.x1 || y < rc.y0 || y > rc.y1) continue;
                const float dx = px_c - p.ball_halo_cx[s];
                const float dy = py_c - p.ball_halo_cy[s];
                if (dx * dx + dy * dy <= p.ball_halo_r2[s]) { hm = 1u; break; }
            }
        }
        p.ball_halo_mask[i] = hm;
    }
}

// Host helper computing per-slot bitmask of whether ANY OTHER ball is moving (exact CPU svgf.h criterion).
inline std::uint16_t compute_any_other_ball_moving_mask(
    int ball_reproj, const float ball_dx[16], const float ball_dy[16]) {
    if (ball_reproj < 3 || !ball_dx || !ball_dy) return 0u;
    int mov_cnt = 0;
    int sole_mov = -1;
    for (int b = 0; b < 16; ++b) {
        const float bdx = ball_dx[b], bdy = ball_dy[b];
        const bool mv = !std::isfinite(bdx) || !std::isfinite(bdy) || (std::hypotf(bdx, bdy) > 0.015f);
        if (mv) {
            ++mov_cnt;
            sole_mov = b;
        }
    }
    std::uint16_t mask = 0u;
    for (int b = 0; b < 16; ++b) {
        if ((mov_cnt > 1) || (mov_cnt == 1 && sole_mov != b)) {
            mask |= static_cast<std::uint16_t>(1u << b);
        }
    }
    return mask;
}

// Per-pixel geometric disocclusion + moving-ball shadow-wake classification matching CPU bit-for-bit.
ACG_HD inline std::uint8_t gpu_disocclude_classify_pixel(
    int x, int y,
    const CudaDisoccludeParams& p,
    unsigned int& out_uncover,
    unsigned int& out_wake_only) {
    out_uncover = 0u;
    out_wake_only = 0u;
    if (!p.curr_gbuf || x < 0 || x >= p.w || y < 0 || y >= p.h) return 0u;
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(p.w) +
                          static_cast<std::size_t>(x);
    if (!p.has_prev || p.rt_disocclude <= 0) {
        if (p.disocclude) p.disocclude[i] = 0u;
        if (p.edge_wake_mask) p.edge_wake_mask[i] = 0x10u;
        return 0u;
    }

    const acg_svgf::GBufferPixel gp = p.curr_gbuf[i];
    const std::int16_t cur_mid = gp.mesh_id;
    const std::int16_t prev_mid = p.prev_mesh_id
        ? p.prev_mesh_id[i]
        : (p.prev_gbuf ? p.prev_gbuf[i].mesh_id : static_cast<std::int16_t>(-1));
    const int prev_slot = (prev_mid >= 100 && prev_mid < 116)
        ? static_cast<int>(prev_mid - 100) : -1;

    std::uint8_t res = 0u;
    if (prev_slot >= 0 && cur_mid < 100) {
        res = acg_svgf::kDisGeoUncover;
        if (!gp.is_glass) out_uncover = 1u;
    } else if (cur_mid >= 100 && (prev_slot < 0 || cur_mid != 100 + prev_slot)) {
        res = acg_svgf::kDisGeoChange;
    }

    bool stripped_safe = false;
    std::uint8_t ew_bits = 0u;
    constexpr std::int16_t kWakeCushionMid = static_cast<std::int16_t>(1 + static_cast<int>(acg_scene_detail::CushionCloth));
    constexpr std::int16_t kWakeTimberMid  = static_cast<std::int16_t>(1 + static_cast<int>(acg_scene_detail::Timber));
    const bool is_edge_extra_mid = (acg_scene_detail::edge_light_gain > 0.f) &&
        (cur_mid == kWakeCushionMid || (cur_mid == kWakeTimberMid && gp.ny > 0.99f));
    if (p.rt_disocclude >= 2 && p.stage == 2 && (cur_mid == 0 || is_edge_extra_mid) && p.n_moving > 0) {
        const float qx = (static_cast<float>(x) + 0.5f - p.half_w) * p.footprint;
        const float rz = (static_cast<float>(y) + 0.5f - p.half_h) * p.footprint;
        const float qz_felt = (rz - acg_scene_detail::camera_sin * acg_scene_detail::radius) * p.inv_cos;
        const float qy = (cur_mid == 0) ? 0.f : (acg_scene_detail::camera_height - acg_scene_detail::camera_cos * gp.depth);
        const float qz = (cur_mid == 0) ? qz_felt
            : ((rz + acg_scene_detail::camera_sin * (acg_scene_detail::camera_height - acg_scene_detail::radius)) * p.inv_cos -
               acg_scene_detail::camera_sin * gp.depth);
        const float lx0 = -p.soft_lamp.hx, lx1 = p.soft_lamp.hx;
        const float lz0 = p.soft_lamp.z - p.soft_lamp.hz, lz1 = p.soft_lamp.z + p.soft_lamp.hz;
        const float L_area = p.soft_lamp.y;
        const float ux_pt = p.px_pt - qx;
        const float uz_pt = p.pz_pt - qz_felt;
        const float L_pt = p.py_pt;
        bool fill_occ_checked = false;
        bool fill_unoccluded = false;

        if (cur_mid == 0) {
        for (int b = 0; b < p.n_moving; ++b) {
            const GpuMovingBallWake& mb = p.moving[b];
            if (y < mb.sy0 || y > mb.sy1 || x < mb.sx0 || x > mb.sx1) continue;
            const bool pz_in = (qz_felt >= mb.paz0 && qz_felt <= mb.paz1);
            const bool cz_in = (qz_felt >= mb.caz0 && qz_felt <= mb.caz1);
            if (!pz_in && !cz_in && !mb.need_fill) continue;

            acg_svgf::AreaShadowStatus sp{}, sc{};
            if (pz_in && qx >= mb.pax0 && qx <= mb.pax1)
                sp = gpu_eval_area_shadow_rect(qx, qz_felt, mb.cpx, mb.cpz, mb.R, lx0, lx1, lz0, lz1, L_area);
            if (cz_in && qx >= mb.cax0 && qx <= mb.cax1)
                sc = gpu_eval_area_shadow_rect(qx, qz_felt, mb.ccx, mb.ccz, mb.R, lx0, lx1, lz0, lz1, L_area);
            const bool wake_area = (sp.out || sc.out) && !(sp.umb && sc.umb);

            bool wake_fill = false;
            bool fill_prev = false;
            if (mb.need_fill) {
                if (!fill_occ_checked) {
                    fill_unoccluded = !gpu_occluded_by_lamp_fast(qx, qz_felt, p.px_pt, L_pt, p.pz_pt, p.soft_lamp);
                    fill_occ_checked = true;
                }
                if (fill_unoccluded) {
                    const float mxp = mb.cpx - qx, mzp = mb.cpz - qz_felt;
                    const float mxc = mb.ccx - qx, mzc = mb.ccz - qz_felt;
                    fill_prev = gpu_eval_shadow_quad(mxp, mzp, ux_pt, uz_pt, mb.R, L_pt,
                                                     mxp * mxp + mzp * mzp - mb.R * mb.R) >= 0.f;
                    const bool fill_curr = gpu_eval_shadow_quad(mxc, mzc, ux_pt, uz_pt, mb.R, L_pt,
                                                                mxc * mxc + mzc * mzc - mb.R * mb.R) >= 0.f;
                    wake_fill = (fill_prev != fill_curr);
                }
            }
            if (!wake_area && !wake_fill) continue;

            std::uint8_t bits = 0u;
            if (wake_area) {
                bits |= acg_svgf::kDisWakeArea;
                if ((sp.out && !sc.out) || (sp.umb && !sc.umb)) {
                    bits |= acg_svgf::kDisLighten;
                } else if ((!sp.out && sc.out) || (!sp.umb && sc.umb)) {
                    bits |= acg_svgf::kDisDarken;
                } else {
                    const float qnp = gpu_eval_area_shadow_nearest_q(qx, qz_felt, mb.cpx, mb.cpz, mb.R, lx0, lx1, lz0, lz1, L_area);
                    const float qnc = gpu_eval_area_shadow_nearest_q(qx, qz_felt, mb.ccx, mb.ccz, mb.R, lx0, lx1, lz0, lz1, L_area);
                    bits |= (qnc < qnp) ? acg_svgf::kDisLighten : acg_svgf::kDisDarken;
                }
            }
            if (wake_fill) {
                bits |= acg_svgf::kDisWakeFill;
                bits |= fill_prev ? acg_svgf::kDisLighten : acg_svgf::kDisDarken;
            }
            if ((res & (acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeMask)) == 0u && !gp.is_glass) {
                out_wake_only = 1u;
            }
            res = static_cast<std::uint8_t>(res | bits);
            stripped_safe = true;
        }
        }
        if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
            std::uint16_t edge_masks[4] = {0u, 0u, 0u, 0u};
            for (int b = 0; b < p.n_moving; ++b) {
                const GpuMovingBallWake& mb = p.moving[b];
                if (!mb.on_table || !mb.edge_valid_mask ||
                    y < mb.sy0 || y > mb.sy1 || x < mb.sx0 || x > mb.sx1) continue;
                const std::uint16_t bit = static_cast<std::uint16_t>(1u << b);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (((mb.edge_valid_mask >> e) & 1u) &&
                        qx >= mb.ex0[e] && qx <= mb.ex1[e] &&
                        qz >= mb.ez0[e] && qz <= mb.ez1[e]) {
                        edge_masks[e] = static_cast<std::uint16_t>(edge_masks[e] | bit);
                    }
                }
            }
            if ((edge_masks[0] | edge_masks[1] | edge_masks[2] | edge_masks[3]) != 0u) {
                constexpr float L_edge = acg_scene_detail::edge_light_y;
                acg_svgf::EdgeLightWakeEval ev = acg_svgf::init_edge_light_wake_eval(
                    qx, qz,
                    acg_scene_detail::rail_x, acg_scene_detail::rail_z, L_edge,
                    acg_scene_detail::edge_line_half_x, acg_scene_detail::edge_line_half_z,
                    acg_scene_detail::edge_light_gain, acg_scene_detail::main_light_gain, qy,
                    (cur_mid == 0) ? 0.f : gp.nx,
                    (cur_mid == 0) ? 1.f : gp.ny,
                    (cur_mid == 0) ? 0.f : gp.nz);
                const float min_ee = 0.25f * acg_svgf::kEdgeLightWakePenTauRel * ev.e_tot;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    std::uint32_t m = edge_masks[e];
                    if (m == 0u || !(ev.ee[e] > min_ee)) continue;
                    while (m != 0u) {
#ifdef __CUDA_ARCH__
                        const int b = __ffs(static_cast<int>(m)) - 1;
#else
                        const int b = __builtin_ctz(m);
#endif
                        m &= (m - 1u);
                        const GpuMovingBallWake& mb = p.moving[b];
                        if (acg_svgf::accum_edge_light_wake_one(
                                ev, e, qx, qz, mb.cpx, mb.cpz, mb.ccx, mb.ccz, mb.R,
                                acg_scene_detail::rail_x, acg_scene_detail::rail_z, L_edge,
                                acg_scene_detail::edge_line_half_x, acg_scene_detail::edge_line_half_z, qy)) {
                            ew_bits = static_cast<std::uint8_t>(ew_bits | (1u << e));
                        }
                    }
                }
                const std::uint8_t ebits = acg_svgf::finalize_edge_light_wake_bits(ev);
                if (ebits != 0u) {
                    if ((ebits & acg_svgf::kDisWakeMask) != 0u &&
                        (res & (acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeMask)) == 0u && !gp.is_glass) {
                        out_wake_only = 1u;
                    }
                    res = static_cast<std::uint8_t>(res | ebits);
                    stripped_safe = true;
                } else {
                    ew_bits = 0u;
                }
            }
        }
    }

    if (p.disocclude) p.disocclude[i] = res;
    if (p.edge_wake_mask) p.edge_wake_mask[i] = static_cast<std::uint8_t>(0x10u | (ew_bits & 0x0Fu));
    if (p.static_safe && (stripped_safe || (res != 0u && p.static_safe[i] == 2u))) p.static_safe[i] = 0u;
    return res;
}

// Pure ACG_HD per-pixel RT-adaptive SPP/Sobol/PathControl budget matching CPU render_row_fast().
ACG_HD inline bool gpu_is_adj_glass_ball(
    const acg_svgf::GBufferPixel* gbuf, int x, int y, int w, int h) {
    return acg_svgf::is_adj_glass_ball(gbuf, x, y, w, h);
}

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
    acg_scene_detail::PathControl& out_pc,
    std::uint8_t dis_flg = 0u,
    int dis_uncover_spp = 0,
    int dis_wake_spp = 0,
    int rt_static_ball_spp = 0,
    std::uint16_t rt_static_ball_mask = 0u,
    const std::uint16_t* rt_ball_spp_table = nullptr,
    std::uint8_t edge_wmask = 0u,
    bool ball_inee = false,
    int ball_rr_start = 0,
    bool adj_glass_ball = false) {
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
        bool edge_pen_block = false;
        if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
            edge_pen_block = ((dis_flg & acg_svgf::kDisWakeEdgePen) != 0u);
        }
        // rt_adaptive == 3 (quality-first): keep full base_spp on Felt/Timber/Cushion (plus all visible LEDs);
        // only Floor (30% screen area, dark under-table shadow) stays at 1 spp where k=5 SVGF + rr_mode=6 already saturates.
        const bool low_var = (mid == svgf_mesh_floor) ||
            (rt_adaptive <= 2 && mid == svgf_mesh_felt && unocc_cell && !edge_pen_block) ||
            (rt_adaptive == 2 && !edge_pen_block && (mid == svgf_mesh_timber || mid == svgf_mesh_cushion));
        if (low_var) px_spp = 1;
    }
    if (dis_flg && !gb.is_glass) {
        if ((dis_flg & acg_svgf::kDisGeoUncover) && dis_uncover_spp > px_spp)
            px_spp = dis_uncover_spp;
        if ((dis_flg & acg_svgf::kDisWakeMask) && dis_wake_spp > px_spp)
            px_spp = dis_wake_spp;
    }
    if (gb.is_glass && rt_glass_spp > 0) {
        int g_spp = (!acg_scene_detail::is_glass_mesh_id(mid) && mid < 100 && !adj_glass_ball && rt_glass_spp > 32)
            ? 32 : rt_glass_spp;
        if (rt_ball_spp_table && mid >= 100 && mid < 116) {
            const int tbl = static_cast<int>(rt_ball_spp_table[mid - 100]);
            if (acg_scene_detail::is_glass_mesh_id(mid)) {
                if (tbl > 0) g_spp = tbl;
            } else if (tbl > g_spp) {
                g_spp = tbl;
            }
        }
        if (g_spp > px_spp) px_spp = g_spp;
        if (!rt_ball_spp_table && rt_ball_spp > px_spp && mid >= 100 && !acg_scene_detail::is_glass_mesh_id(mid)) px_spp = rt_ball_spp;
        px_sobol = !random_light;
        px_pc = base_pc;
        px_pc.rr_start = 3; px_pc.primary_nee = 0;
        if (!ball_inee) { px_pc.indirect_nee = 0; px_pc.flux_nee = 0; }
        px_pc.edge_wake_strat = 0; px_pc.edge_wake_mask = 0;
    } else if (rt_ball_spp > 0 && ((mid >= 100 && !gb.is_glass) || is_ball_halo)) {
        if (rt_ball_spp_table && mid >= 100 && mid < 116 && rt_ball_spp_table[mid - 100] > 0u) {
            const int tbl = static_cast<int>(rt_ball_spp_table[mid - 100]);
            if (tbl > px_spp) px_spp = tbl;
        } else if (rt_static_ball_spp > 0 && mid >= 100 && mid < 116 && ((rt_static_ball_mask >> (mid - 100)) & 1u)) {
            if (rt_static_ball_spp > px_spp) px_spp = rt_static_ball_spp;
        } else if (rt_ball_spp > px_spp) {
            px_spp = rt_ball_spp;
        }
        px_sobol = !random_light;
        px_pc = base_pc;
        px_pc.rr_start = (ball_rr_start > 0 && mid >= 100 && !gb.is_glass)
            ? static_cast<std::int8_t>(gpu_clamp_i(ball_rr_start, 1, 127))
            : static_cast<std::int8_t>((base_pc.rr_start > 1) ? base_pc.rr_start : 1);
        px_pc.primary_nee = 0;
        if (!ball_inee) { px_pc.indirect_nee = 0; px_pc.flux_nee = 0; }
        px_pc.edge_wake_strat = 0; px_pc.edge_wake_mask = 0;
    }
    if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
        // rt_adaptive >= 3 (quality-first): keep edge_wake_strat = 0u (all visible horizon-culled LEDs).
        // For rt_adaptive <= 2: restrict position-only 1-of-4 MIS strictly to flat upward static surfaces
        // (Felt or flat ny > 0.99 static) — never opaque balls, cushions, or beveled timber where the
        // nearest LED can lie behind the surface normal and blow up 1/pmf variance 10-30x.
        const bool allow_1of4_pbr = acg_scene_detail::phys_edge_lights_enabled &&
            rt_adaptive <= 2 &&
            (mid == 0 || (mid > 0 && mid < 100 && !gb.is_glass && gb.ny > 0.99f));
        if (mid >= 0 && mid < 100 && !gb.is_glass &&
            ((dis_flg & (acg_svgf::kDisWakeMask | acg_svgf::kDisWakeEdgePen)) != 0u)) {
            if ((edge_wmask & 0x10u) != 0u) {
                const std::uint8_t wm = static_cast<std::uint8_t>(edge_wmask & 0x0Fu);
                px_pc.edge_wake_mask = wm;
                // Stratify 4x ONLY on shadowed edge lamp bits; overhead-only wakes follow allow_1of4_pbr.
                px_pc.edge_wake_strat = (wm != 0u) ? 2u : (allow_1of4_pbr ? 3u : 0u);
            } else {
                px_pc.edge_wake_mask = 0u;
                px_pc.edge_wake_strat = 2u; // legacy fallback when per-light mask is not supplied
            }
        } else if (allow_1of4_pbr) {
            px_pc.edge_wake_mask = 0u;
            px_pc.edge_wake_strat = 3u;
        }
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
    std::uint8_t* flags,
    const std::uint8_t* disocclude = nullptr,
    float indirect_ff_cap = 0.f,
    std::uint32_t direct_mid_mask = 0u,
    std::uint8_t direct_timber_top_only = 0u,
    bool has_direct_rgb = false,
    std::uint32_t* curr_alb = nullptr,
    const std::uint8_t* led_owned = nullptr,
    const float* led_direct = nullptr) {
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                          static_cast<std::size_t>(x);
    const acg_svgf::GBufferPixel g = gbuf[i];
    const float raw_r = linear_rgb[3 * i + 0];
    std::uint8_t flg = static_cast<std::uint8_t>((g.demodulate ? 1u : 0u) | (g.is_glass ? 2u : 0u));
    const bool dis_blocked = (disocclude != nullptr) &&
        ((disocclude[i] & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)) != 0u);
    if (static_safe && has_prev && static_safe[i] == 1u && !dis_blocked && raw_r < 0.f && gpu_isfinite(raw_r) &&
        g.mesh_id >= 0 && g.mesh_id < 100 && !g.is_glass &&
        prev_mesh_id && prev_mesh_id[i] == g.mesh_id &&
        prev_hist && prev_hist[i].history_len > 0.f) {
        const acg_svgf::HistoryPixel ph = prev_hist[i];
        irrad[i] = {ph.r, ph.g, ph.b, gpu_luma(ph.r, ph.g, ph.b)};
        flg = static_cast<std::uint8_t>(flg | 0x10u);
    } else {
        float raw_r_eff = raw_r;
        float raw_g = linear_rgb[3 * i + 1];
        float raw_b = linear_rgb[3 * i + 2];
        const bool is_direct_px = has_direct_rgb &&
            gpu_is_direct_px(g.mesh_id, g.ny, linear_rgb, direct_mid_mask, direct_timber_top_only);
        if (led_owned != nullptr && led_direct != nullptr && led_owned[i] != 0u && !(raw_r < 0.f)) {
            if (is_direct_px) {
                // Defer exact FP32 direct_rgb += led_direct add to Pass 2 via transient flag bit 0x20u
                // (cleared at Pass-2 entry), avoiding a separate kernel and keeping const direct_rgb read-only.
                flg = static_cast<std::uint8_t>(flg | 0x20u);
            } else {
                raw_r_eff += led_direct[3 * i + 0];
                raw_g += led_direct[3 * i + 1];
                raw_b += led_direct[3 * i + 2];
            }
        }
        const float r  = gpu_isfinite(raw_r_eff) ? gpu_max0(raw_r_eff) : 0.f;
        const float gr = gpu_isfinite(raw_g) ? gpu_max0(raw_g) : 0.f;
        const float b  = gpu_isfinite(raw_b) ? gpu_max0(raw_b) : 0.f;
        float ir = r, ig = gr, ib = b;
        if (g.demodulate) {
            ir = gpu_safe_div(r, g.ar);
            ig = gpu_safe_div(gr, g.ag);
            ib = gpu_safe_div(b, g.ab);
            if (!gpu_isfinite(ir)) ir = 0.f;
            if (!gpu_isfinite(ig)) ig = 0.f;
            if (!gpu_isfinite(ib)) ib = 0.f;
            // Optional caller-requested chromaticity-preserving firefly cap (pass 0.f when Pass-2
            // 3x3 neighborhood-supported firefly clamp handles direct_split_mode >= 5).
            const bool is_split_static = is_direct_px && !g.is_glass;
            if (indirect_ff_cap > 0.f && is_split_static) {
                const float pk_ir = gpu_max(ir, gpu_max(ig, ib));
                if (pk_ir > indirect_ff_cap) {
                    const float sc = indirect_ff_cap / pk_ir;
                    ir *= sc; ig *= sc; ib *= sc;
                }
            }
        }
        irrad[i] = {ir, ig, ib, gpu_luma(ir, ig, ib)};
    }
    geom[i] = {g.nx, g.ny, g.nz, g.depth};
    mesh_id[i] = g.mesh_id;
    flags[i] = flg;
    if (curr_alb) {
        const bool valid_a = (g.mesh_id >= 0) && gpu_isfinite(g.ar) && gpu_isfinite(g.ag) && gpu_isfinite(g.ab);
        curr_alb[i] = gpu_pack_alb_u32(g.ar, g.ag, g.ab, valid_a);
    }
}

// ---- Pass 1B: Co-moving Felt indirect ring tagger (ACG_SVGF_STATIC_PENUMBRA=3) ----

ACG_HD inline void gpu_svgf_ring_tag_pixel(
    int x, int y, int w,
    const GpuMovingRings& rings,
    std::uint8_t* ring_tag) {
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x);
    std::uint8_t tag = 0u;
    const float fx = static_cast<float>(x) + 0.5f;
    const float fy = static_cast<float>(y) + 0.5f;
    for (int k = 0; k < rings.n_mrings; ++k) {
        const GpuMovingRingDesc& mr = rings.mrings[k];
        const acg_svgf::BallStampRect& prc = mr.prev_rc;
        if (x >= prc.x0 && x <= prc.x1 && y >= prc.y0 && y <= prc.y1) {
            const float ro2 = mr.r_out * mr.r_out;
            const float rs2 = mr.r_sil * mr.r_sil;
            const float dys = fy - mr.pcy_scr;
            const float dyf = fy - mr.pcy_felt;
            const float dys2 = dys * dys;
            const float dyf2 = dyf * dyf;
            if (dys2 <= rs2 || dyf2 <= ro2) {
                const float dx_p = fx - mr.pcx;
                const float dx2 = dx_p * dx_p;
                if (dx2 + dys2 <= rs2) {
                    tag = static_cast<std::uint8_t>(tag | 0xC0u);
                } else if (dx2 + dyf2 <= ro2) {
                    tag = static_cast<std::uint8_t>(tag | 0x80u);
                }
            }
        }
        if (mr.r_dec > 0.f) {
            const acg_svgf::BallStampRect& drc = mr.dec_rc;
            if (x >= drc.x0 && x <= drc.x1 && y >= drc.y0 && y <= drc.y1) {
                const float dx_p = fx - mr.pcx;
                const float dy_f = fy - mr.pcy_felt;
                if (dx_p * dx_p + dy_f * dy_f <= mr.r_dec * mr.r_dec) {
                    tag = static_cast<std::uint8_t>(tag | 0x80u);
                }
            }
        }
    }
    for (int k = 0; k < rings.n_mrings; ++k) {
        const GpuMovingRingDesc& mr = rings.mrings[k];
        const acg_svgf::BallStampRect& crc = mr.cur_rc;
        if (x < crc.x0 || x > crc.x1 || y < crc.y0 || y > crc.y1) continue;
        const float ro2 = mr.r_out * mr.r_out;
        const float rs2 = mr.r_sil * mr.r_sil;
        const float dys = fy - mr.cy_scr;
        const float dyf = fy - mr.cy_felt;
        const float dys2 = dys * dys;
        const float dyf2 = dyf * dyf;
        if (dys2 > rs2 && dyf2 > ro2) continue;
        const float dx_c = fx - mr.cx;
        const float dx2 = dx_c * dx_c;
        const bool in_sil = (dx2 + dys2 <= rs2);
        const bool in_out = in_sil || (dx2 + dyf2 <= ro2);
        if (!in_out) continue;
        const std::uint8_t prev_k = static_cast<std::uint8_t>(tag & 0x1Fu);
        bool take = (prev_k == 0u);
        if (!take) {
            const bool prev_sil = ((tag & 0x20u) != 0u);
            if (in_sil && !prev_sil) {
                take = true;
            } else if (in_sil == prev_sil) {
                const GpuMovingRingDesc& omr = rings.mrings[prev_k - 1u];
                const float odx = fx - omr.cx;
                const float ody = fy - (in_sil ? omr.cy_scr : omr.cy_felt);
                const float od2 = odx * odx + ody * ody;
                const float nd2 = dx2 + (in_sil ? dys2 : dyf2);
                take = (nd2 < od2);
            }
        }
        if (take) {
            const std::uint8_t kcode = static_cast<std::uint8_t>(k + 1);
            tag = static_cast<std::uint8_t>((tag & 0xC0u) | kcode | (in_sil ? 0x20u : 0u));
        }
    }
    ring_tag[idx] = tag;
}

// ---- Pass 2: Depth gradient, temporal reprojection, variance clamp & moment accumulation ----

ACG_HD inline bool gpu_reproject_moving_ball(
    int x, int y, int w, int h,
    std::size_t i, std::int16_t mid, float gz,
    float cr, float cg, float cb,
    float dx, float dy, float spd,
    bool is_glass_ball_px,
    const acg_svgf::AtrousColor* irrad,
    const acg_svgf::AtrousGeom* geom,
    const std::int16_t* mesh_id,
    const acg_svgf::AtrousGeom* prev_geom,
    const std::int16_t* prev_mesh_id,
    const acg_svgf::HistoryPixel* prev_hist,
    acg_svgf::HistoryPixel& out,
    int ball_reproj = 1,
    bool is_ball_diff_v8 = false,
    std::uint8_t op_ball_ff = 0u,
    std::uint8_t ball_qreproj = 0u,
    const std::uint32_t* curr_alb = nullptr,
    const std::uint32_t* prev_alb = nullptr,
    std::uint8_t mat_class = 0u,
    float ball_scr_r = 0.f,
    const float* rel_q = nullptr) {
    const float spd_720 = spd * (1280.f / gpu_max(640.f, static_cast<float>(w)));
    const bool ball_v7 = (ball_reproj == 7 || ball_reproj == 8);
    const bool ball_v8 = (ball_reproj == 8);
    const bool ball_v9 = (ball_reproj >= 9);
    const bool glass_smooth_v4 = (ball_reproj >= 4 && is_glass_ball_px);
    const bool use_diel_dcomb = (ball_qreproj != 0u && !is_glass_ball_px && mat_class <= 1u);
    const bool use_cond_dcomb_v9 = (ball_v9 && !is_glass_ball_px && mat_class >= 2u && spd_720 > 4.f);
    const float max_spd = ball_v7
        ? (is_glass_ball_px ? 40.f : 36.f)
        : (glass_smooth_v4
            ? 24.f
            : ((ball_reproj >= 4) ? 20.f : (is_glass_ball_px ? 6.f : 13.f)));
    const float eff_spd_check = (glass_smooth_v4 || ball_v7) ? spd_720 : spd;
    if (!gpu_isfinite(dx) || !gpu_isfinite(dy) || !(spd > 0.015f && eff_spd_check <= max_spd)) return false;
    const float glass_s = glass_smooth_v4
        ? gpu_clamp((spd_720 - 2.f) / (ball_v7 ? 24.f : 14.f), 0.f, 1.f)
        : 0.f;
    const float opaque_s = ((ball_v7 || use_diel_dcomb) && !is_glass_ball_px)
        ? gpu_clamp((spd_720 - 6.f) / 18.f, 0.f, 1.f)
        : 0.f;
    const std::size_t sw = static_cast<std::size_t>(w);
    const acg_svgf::AtrousGeom cur_g = geom[i];
    const float z_tol = gpu_max(0.025f, 3.0f * gz);
    float px = static_cast<float>(x) - dx;
    float py = static_cast<float>(y) - dy;
    float ref_nx = cur_g.nx, ref_ny = cur_g.ny, ref_nz = cur_g.nz;
    float ref_depth = cur_g.depth;
    float eff_z_tol = z_tol;
    float cur_ar = 0.f, cur_ag = 0.f, cur_ab = 0.f;
    const bool use_alb_guard = (ball_qreproj != 0u) && !is_glass_ball_px && (mat_class <= 1u) &&
                               (curr_alb != nullptr) && (prev_alb != nullptr) &&
                               gpu_unpack_alb_u32(curr_alb[i], cur_ar, cur_ag, cur_ab);
    if (use_alb_guard) {
        bool alb_mismatch = false;
        if (px >= -0.5f && px <= static_cast<float>(w) - 0.5f &&
            py >= -0.5f && py <= static_cast<float>(h) - 0.5f) {
            const int ix = static_cast<int>(lroundf(px));
            const int iy = static_cast<int>(lroundf(py));
            if (ix >= 0 && ix < w && iy >= 0 && iy < h) {
                const std::size_t ii = static_cast<std::size_t>(iy) * sw + static_cast<std::size_t>(ix);
                if (prev_mesh_id[ii] == mid) {
                    float par = 0.f, pag = 0.f, pab = 0.f;
                    if (gpu_unpack_alb_u32(prev_alb[ii], par, pag, pab)) {
                        const float adiff = gpu_max(fabsf(cur_ar - par),
                                                    gpu_max(fabsf(cur_ag - pag), fabsf(cur_ab - pab)));
                        if (adiff > 0.08f) alb_mismatch = true;
                    } else {
                        alb_mismatch = true;
                    }
                }
            }
        }
        if (alb_mismatch) {
            bool quat_ok = false;
            if (rel_q != nullptr && gpu_isfinite(ball_scr_r) && ball_scr_r > 1.0f &&
                gpu_isfinite(cur_g.nx) && gpu_isfinite(cur_g.ny) && gpu_isfinite(cur_g.nz)) {
                float pnx = 0.f, pny = 0.f, pnz = 0.f;
                gpu_quat_rot(rel_q, cur_g.nx, cur_g.ny, cur_g.nz, pnx, pny, pnz);
                const float cam_dot = pny * acg_scene_detail::camera_cos +
                                      pnz * acg_scene_detail::camera_sin;
                if (gpu_isfinite(cam_dot) && cam_dot > 0.15f) {
                    const float d_scr_x = (pnx - cur_g.nx) * ball_scr_r;
                    const float d_scr_y =
                        ((pnz * acg_scene_detail::camera_cos - pny * acg_scene_detail::camera_sin) -
                         (cur_g.nz * acg_scene_detail::camera_cos - cur_g.ny * acg_scene_detail::camera_sin)) * ball_scr_r;
                    const float px_q = px + d_scr_x;
                    const float py_q = py + d_scr_y;
                    if (gpu_isfinite(px_q) && gpu_isfinite(py_q) &&
                        px_q >= -0.5f && px_q <= static_cast<float>(w) - 0.5f &&
                        py_q >= -0.5f && py_q <= static_cast<float>(h) - 0.5f) {
                        const int iqx = static_cast<int>(lroundf(px_q));
                        const int iqy = static_cast<int>(lroundf(py_q));
                        if (iqx >= 0 && iqx < w && iqy >= 0 && iqy < h) {
                            const std::size_t iqi = static_cast<std::size_t>(iqy) * sw + static_cast<std::size_t>(iqx);
                            if (prev_mesh_id[iqi] == mid) {
                                float qar = 0.f, qag = 0.f, qab = 0.f;
                                if (gpu_unpack_alb_u32(prev_alb[iqi], qar, qag, qab)) {
                                    const float qdiff = gpu_max(fabsf(cur_ar - qar),
                                                                gpu_max(fabsf(cur_ag - qag), fabsf(cur_ab - qab)));
                                    if (qdiff <= 0.08f) {
                                        px = px_q;
                                        py = py_q;
                                        ref_nx = pnx;
                                        ref_ny = pny;
                                        ref_nz = pnz;
                                        ref_depth = cur_g.depth +
                                            (acg_scene_detail::radius / acg_scene_detail::camera_cos) * (cur_g.ny - pny);
                                        eff_z_tol = gpu_max(z_tol, 0.06f);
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
    const int x0 = static_cast<int>(floorf(px));
    const int y0 = static_cast<int>(floorf(py));
    const float fx = px - static_cast<float>(x0);
    const float fy = py - static_cast<float>(y0);
    const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                         (1.f - fx) * fy, fx * fy};
    const int ox[4] = {0, 1, 0, 1};
    const int oy[4] = {0, 0, 1, 1};

    // Karis/Reinhard-compressed space T(c) = c / (1 + luma(c)) prevents HDR specular
    // highlights on glossy/metallic/glass balls from smearing across bilinear taps.
    const bool use_glass_edge_bilin = is_glass_ball_px && ball_v9;
    float htr = 0.f, htg = 0.f, htb = 0.f, hn = 0.f, wsum = 0.f;
    float min_tl = 1e9f, max_tl = -1.f;
    std::uint8_t valid_mask = 0u;
    for (int k = 0; k < 4; ++k) {
        const int sx = x0 + ox[k], sy = y0 + oy[k];
        if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
        const std::size_t si = static_cast<std::size_t>(sy) * sw + static_cast<std::size_t>(sx);
        if (prev_mesh_id[si] != mid) continue;
        const acg_svgf::AtrousGeom pgeom = prev_geom[si];
        if (!(fabsf(pgeom.depth - ref_depth) <= eff_z_tol)) continue;
        const float ndot = ref_nx * pgeom.nx + ref_ny * pgeom.ny + ref_nz * pgeom.nz;
        if (!(ndot >= 0.88f)) continue;
        if (use_alb_guard) {
            float tar = 0.f, tag = 0.f, tab = 0.f;
            if (!gpu_unpack_alb_u32(prev_alb[si], tar, tag, tab)) continue;
            const float tdiff = gpu_max(fabsf(cur_ar - tar),
                                        gpu_max(fabsf(cur_ag - tag), fabsf(cur_ab - tab)));
            if (tdiff > 0.08f) continue;
        }
        const acg_svgf::HistoryPixel hp = prev_hist[si];
        if (!(hp.history_len < 0.f)) continue;
        if (!gpu_isfinite(hp.r) || !gpu_isfinite(hp.g) || !gpu_isfinite(hp.b) || !gpu_isfinite(hp.history_len)) continue;
        const float wk = ws[k];
        if (!(wk > 0.f)) continue;
        const float hp_lum = gpu_max0(gpu_luma(hp.r, hp.g, hp.b));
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
        hn += wk * gpu_max(1.f, -hp.history_len);
        wsum += wk;
    }
    if (use_glass_edge_bilin && (max_tl - min_tl > 0.20f) &&
        gpu_isfinite(cr) && gpu_isfinite(cg) && gpu_isfinite(cb)) {
        const float cur_lum = gpu_max0(gpu_luma(cr, cg, cb));
        const float cur_tlum = cur_lum / (1.f + cur_lum);
        htr = 0.f; htg = 0.f; htb = 0.f; hn = 0.f; wsum = 0.f;
        for (int k = 0; k < 4; ++k) {
            if (((valid_mask >> k) & 1u) == 0u) continue;
            const int sx = x0 + ox[k], sy = y0 + oy[k];
            const std::size_t si = static_cast<std::size_t>(sy) * sw + static_cast<std::size_t>(sx);
            const acg_svgf::HistoryPixel hp = prev_hist[si];
            const float hp_lum = gpu_max0(gpu_luma(hp.r, hp.g, hp.b));
            const float tr_scale = 1.f / (1.f + hp_lum);
            const float d = (hp_lum * tr_scale) - cur_tlum;
            const float wk = ws[k] * gpu_max(1.0e-4f, gpu_fast_exp_neg(d * d * 25.f));
            htr += wk * (hp.r * tr_scale);
            htg += wk * (hp.g * tr_scale);
            htb += wk * (hp.b * tr_scale);
            hn += wk * gpu_max(1.f, -hp.history_len);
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
        const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
        for (int nx = x0_n; nx <= x1_n; ++nx) {
            if (nx == x && ny == y) continue;
            const std::size_t ni = n_row + static_cast<std::size_t>(nx);
            if (mesh_id[ni] != mid) continue;
            const acg_svgf::AtrousColor v = irrad[ni];
            if (!gpu_isfinite(v.r) || !gpu_isfinite(v.g) || !gpu_isfinite(v.b) || !gpu_isfinite(v.lum)) continue;
            const float vl = gpu_max0(v.lum);
            const float ts = 1.f / (1.f + vl);
            const float tr = gpu_max0(v.r) * ts;
            const float tg = gpu_max0(v.g) * ts;
            const float tb = gpu_max0(v.b) * ts;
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
    const bool use_op_ff = !is_glass_ball_px && (ball_v8 || op_ball_ff != 0u);
    if ((glass_smooth_v4 || use_op_ff) &&
        n_nbr >= 2 && gpu_isfinite(cr) && gpu_isfinite(cg) && gpu_isfinite(cb)) {
        const float c_lum_raw = gpu_max0(gpu_luma(cr, cg, cb));
        const float raw_htl = gpu_clamp(gpu_luma(htr, htg, htb), 0.f, 0.995f);
        const float raw_hlum = raw_htl / gpu_max(5e-3f, 1.f - raw_htl);
        const float spatial_ref = (n_nbr >= 4) ? top2_lum : top1_lum;
        const float support_lum = gpu_max(spatial_ref, raw_hlum);
        const float ff_cap = (ball_reproj >= 6 || use_op_ff)
            ? (6.0f * support_lum + 0.15f)
            : (2.0f * support_lum + 0.04f);
        if (c_lum_raw > ff_cap && c_lum_raw > 0.f) {
            const float sc = ff_cap / c_lum_raw;
            cr *= sc; cg *= sc; cb *= sc;
        }
    }
    if (gpu_isfinite(cr) && gpu_isfinite(cg) && gpu_isfinite(cb)) {
        const float vl = gpu_max0(gpu_luma(cr, cg, cb));
        const float ts = 1.f / (1.f + vl);
        const float tr = gpu_max0(cr) * ts;
        const float tg = gpu_max0(cg) * ts;
        const float tb = gpu_max0(cb) * ts;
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
    const float inv_c = 1.f / static_cast<float>(cnt);
    const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
    const float vr = sqrtf(gpu_max0(s2r * inv_c - mr * mr));
    const float vg = sqrtf(gpu_max0(s2g * inv_c - mg * mg));
    const float vb = sqrtf(gpu_max0(s2b * inv_c - mb * mb));
    const float gamma = is_ball_diff_v8
        ? gpu_clamp(1.25f - 0.35f * opaque_s, 0.90f, 1.25f)
        : (glass_smooth_v4
            ? (1.05f - 0.40f * glass_s)
            : ((ball_reproj >= 3)
                ? (is_glass_ball_px
                    ? 0.60f
                    : gpu_clamp(0.95f / (1.f + 0.25f * spd), 0.40f, 0.95f))
                : (is_glass_ball_px
                    ? gpu_clamp(1.25f / (1.f + 0.35f * spd), 0.50f, 1.25f)
                    : gpu_clamp(1.50f / (1.f + 0.18f * spd), 0.60f, 1.50f))));
    const float lo_r = gpu_max0(gpu_max(min_tr, mr - gamma * vr));
    const float hi_r = gpu_max(lo_r, gpu_min(max_tr, mr + gamma * vr));
    const float lo_g = gpu_max0(gpu_max(min_tg, mg - gamma * vg));
    const float hi_g = gpu_max(lo_g, gpu_min(max_tg, mg + gamma * vg));
    const float lo_b = gpu_max0(gpu_max(min_tb, mb - gamma * vb));
    const float hi_b = gpu_max(lo_b, gpu_min(max_tb, mb + gamma * vb));
    const float raw_htr = htr, raw_htg = htg, raw_htb = htb;
    const float htr_cl = gpu_min(gpu_max(htr, lo_r), hi_r);
    const float htg_cl = gpu_min(gpu_max(htg, lo_g), hi_g);
    const float htb_cl = gpu_min(gpu_max(htb, lo_b), hi_b);
    bool was_clamped = (htr_cl != htr || htg_cl != htg || htb_cl != htb);
    htr = htr_cl; htg = htg_cl; htb = htb_cl;
    // Keep clamped Karis triplet strictly inside the 3x3 Karis-luma simplex before inversion.
    const float klum = gpu_luma(htr, htg, htb);
    const float klum_cap = gpu_min(0.995f, max_tlum);
    if (klum > klum_cap && klum > 0.f) {
        const float sc = klum_cap / klum;
        htr *= sc; htg *= sc; htb *= sc;
        was_clamped = true;
    }
    // Invert Karis compression back to linear HDR before temporal blend.
    const float inv_k = 1.f / gpu_max(5e-3f, 1.f - gpu_luma(htr, htg, htb));
    const float hr = htr * inv_k;
    const float hg = htg * inv_k;
    const float hb = htb * inv_k;
    float eff_cap_f = (ball_v8 && is_glass_ball_px)
        ? 2.5f
        : (is_ball_diff_v8
            ? 6.f
            : (glass_smooth_v4
                ? (5.f - 3.f * glass_s)
                : static_cast<float>((ball_reproj >= 3)
                    ? (is_glass_ball_px
                        ? 2
                        : gpu_clamp_i(static_cast<int>(lroundf(4.f / (1.f + 0.50f * spd))), 2, 4))
                    : (is_glass_ball_px
                        ? gpu_clamp_i(static_cast<int>(lroundf(6.f / (1.f + 0.8f * spd))), 2, 6)
                        : gpu_clamp_i(static_cast<int>(lroundf(10.f / (1.f + 0.35f * spd))), 2, 12)))));
    const float clamp_cap = (ball_v8 && is_glass_ball_px) ? 2.f
        : ((is_ball_diff_v8 || glass_smooth_v4) ? 3.f : 2.f);
    if (was_clamped && eff_cap_f > clamp_cap) eff_cap_f = clamp_cap;
    float new_n = gpu_min(hn + 1.f, eff_cap_f);
    float alpha = 1.f / new_n;
    if (ball_reproj >= 4 && (is_glass_ball_px || ball_v7 || use_diel_dcomb || use_cond_dcomb_v9 || spd > 13.f)) {
        const float dev_m = gpu_max(fabsf(raw_htr - mr),
                                    gpu_max(fabsf(raw_htg - mg), fabsf(raw_htb - mb)));
        // On glass balls, use spatial mean deviation dev_m so single-pixel MC spikes cannot
        // collapse conf -> 0 / alpha -> 1.0 while genuine parallax/refraction motion still rejects.
        float d_comb = dev_m;
        bool d_ok = gpu_isfinite(raw_htr) && gpu_isfinite(raw_htg) && gpu_isfinite(raw_htb) &&
                    gpu_isfinite(mr) && gpu_isfinite(mg) && gpu_isfinite(mb) &&
                    gpu_isfinite(cr) && gpu_isfinite(cg) && gpu_isfinite(cb);
        if (!is_glass_ball_px) {
            const float c_lum = gpu_max0(gpu_luma(cr, cg, cb));
            const float c_ts = 1.f / (1.f + c_lum);
            const float ctr = gpu_max0(cr) * c_ts;
            const float ctg = gpu_max0(cg) * c_ts;
            const float ctb = gpu_max0(cb) * c_ts;
            const float dev_c = gpu_max(fabsf(raw_htr - ctr),
                                        gpu_max(fabsf(raw_htg - ctg), fabsf(raw_htb - ctb)));
            d_comb = 0.5f * (dev_c + dev_m);
            d_ok = d_ok && gpu_isfinite(ctr) && gpu_isfinite(ctg) && gpu_isfinite(ctb);
        }
        d_ok = d_ok && gpu_isfinite(d_comb);
        if (!d_ok) {
            alpha = 1.f;
        } else if (is_glass_ball_px) {
            const float alpha_flr = ball_v8 ? (0.55f + 0.35f * glass_s) : (0.28f + 0.27f * glass_s);
            const float dz = ball_v8 ? (0.030f - 0.015f * glass_s) : (0.055f - 0.025f * glass_s);
            const float sig = ball_v8 ? (0.045f - 0.020f * glass_s) : (0.080f - 0.030f * glass_s);
            alpha = gpu_max(alpha, alpha_flr);
            const float ex = gpu_max0(d_comb - dz);
            const float conf = gpu_fast_exp_neg((ex * ex) / (2.f * sig * sig));
            alpha = 1.f - (1.f - alpha) * conf;
        } else if (is_ball_diff_v8) {
            // Wave-20 opaque dielectric rotation-invariant E_diff(N): relaxed alpha_flr=0.25 with smooth d_comb at all spd > 0.015.
            const float alpha_flr = 0.25f;
            const float dz = 0.045f - 0.020f * opaque_s;
            const float sig = 0.065f - 0.025f * opaque_s;
            alpha = gpu_max(alpha, alpha_flr);
            const float ex = gpu_max0(d_comb - dz);
            const float conf = gpu_fast_exp_neg((ex * ex) / (2.f * sig * sig));
            alpha = 1.f - (1.f - alpha) * conf;
        } else if (use_cond_dcomb_v9) {
            // Wave-23 moving conductor parallax rejection (closes use_diel_dcomb gap for mat_class >= 2).
            const float cond_s = gpu_clamp((spd_720 - 4.f) / 16.f, 0.f, 1.f);
            const float alpha_flr = 0.30f + 0.30f * cond_s;
            const float dz = 0.045f - 0.020f * cond_s;
            const float sig = 0.065f - 0.025f * cond_s;
            alpha = gpu_max(alpha, alpha_flr);
            const float ex = gpu_max0(d_comb - dz);
            const float conf = gpu_fast_exp_neg((ex * ex) / (2.f * sig * sig));
            alpha = 1.f - (1.f - alpha) * conf;
        } else if (ball_v7 || use_diel_dcomb) {
            // Smooth resolution-independent opaque ramp (eliminates 13 px/frame step pop; also used by conductors in ball_v8).
            const float alpha_flr = 0.25f + 0.35f * opaque_s;
            const float dz = 0.045f - 0.020f * opaque_s;
            const float sig = 0.065f - 0.025f * opaque_s;
            alpha = gpu_max(alpha, alpha_flr);
            const float ex = gpu_max0(d_comb - dz);
            const float conf = gpu_fast_exp_neg((ex * ex) / (2.f * sig * sig));
            alpha = 1.f - (1.f - alpha) * conf;
        } else {
            alpha = gpu_max(alpha, 0.55f);
            const float ex = gpu_max0(d_comb - 0.025f);
            const float conf = gpu_fast_exp_neg((ex * ex) / (2.f * 0.04f * 0.04f));
            alpha = 1.f - (1.f - alpha) * conf;
        }
        new_n = 1.f / gpu_max(0.05f, alpha);
    }
    out.r = (1.f - alpha) * hr + alpha * cr;
    out.g = (1.f - alpha) * hg + alpha * cg;
    out.b = (1.f - alpha) * hb + alpha * cb;
    const float olum = gpu_luma(out.r, out.g, out.b);
    out.m1 = olum;
    out.m2 = olum * olum;
    out.history_len = -new_n;
    return true;
}

// Wave-20 (ball_reproj == 8): race-free opaque dielectric ball specular (L_spec) temporal reprojection
// into direct_hist (reads immutable prev_direct_hist) with 3x3 neighborhood-supported firefly clamp
// (6.0 * support + 0.15) and tight speed/confidence rejection.
ACG_HD inline acg_svgf::DirectHist gpu_reproject_ball_spec_v8(
    int x, int y, int w, int h,
    std::size_t i, std::int16_t mid, float gz,
    float dx, float dy, float spd,
    int bcap, bool any_other_moving, bool has_prev,
    const float* direct_rgb,
    const acg_svgf::AtrousGeom* geom,
    const std::int16_t* mesh_id,
    const acg_svgf::AtrousGeom* prev_geom,
    const std::int16_t* prev_mesh_id,
    const acg_svgf::DirectHist* prev_direct_hist) {
    const float raw_sr = direct_rgb[3 * i + 0];
    const float raw_sg = direct_rgb[3 * i + 1];
    const float raw_sb = direct_rgb[3 * i + 2];
    float sr_cur = (gpu_isfinite(raw_sr) && raw_sr > 0.f) ? raw_sr : 0.f;
    float sg_cur = (gpu_isfinite(raw_sg) && raw_sg > 0.f) ? raw_sg : 0.f;
    float sb_cur = (gpu_isfinite(raw_sb) && raw_sb > 0.f) ? raw_sb : 0.f;

    const std::size_t sw = static_cast<std::size_t>(w);
    const acg_svgf::AtrousGeom cur_g = geom[i];
    const float z_tol = gpu_max(0.025f, 3.0f * gz);
    const float spd_720 = spd * (1280.f / gpu_max(640.f, static_cast<float>(w)));
    const bool is_moving = (spd > 0.015f);

    bool valid_h = false;
    float htr = 0.f, htg = 0.f, htb = 0.f, hn = 0.f;
    float hr_stat = 0.f, hg_stat = 0.f, hb_stat = 0.f;
    if (has_prev && prev_mesh_id && prev_geom && prev_direct_hist) {
        if (is_moving) {
            if (gpu_isfinite(dx) && gpu_isfinite(dy) && spd_720 <= 36.f) {
                const float px = static_cast<float>(x) - dx;
                const float py = static_cast<float>(y) - dy;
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
                    if (!(fabsf(pgeom.depth - cur_g.depth) <= z_tol)) continue;
                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                    if (!(ndot >= 0.88f)) continue;
                    const acg_svgf::DirectHist pdh = prev_direct_hist[si];
                    if (!(pdh.len > 0.f)) continue;
                    if (!gpu_isfinite(pdh.r) || !gpu_isfinite(pdh.g) || !gpu_isfinite(pdh.b) || !gpu_isfinite(pdh.len)) continue;
                    const float tr_s = 1.f / (1.f + gpu_max0(gpu_luma(pdh.r, pdh.g, pdh.b)));
                    const float wk = ws[k];
                    htr += wk * (gpu_max0(pdh.r) * tr_s);
                    htg += wk * (gpu_max0(pdh.g) * tr_s);
                    htb += wk * (gpu_max0(pdh.b) * tr_s);
                    hn += wk * gpu_max(1.f, pdh.len);
                    wsum += wk;
                }
                if (wsum > 0.01f) {
                    const float inv_w = 1.f / wsum;
                    htr *= inv_w; htg *= inv_w; htb *= inv_w; hn *= inv_w;
                    valid_h = true;
                }
            }
        } else if (bcap > 1 && prev_mesh_id[i] == mid) {
            const acg_svgf::DirectHist pdh = prev_direct_hist[i];
            if (pdh.len > 0.f && gpu_isfinite(pdh.r) && gpu_isfinite(pdh.g) &&
                gpu_isfinite(pdh.b) && gpu_isfinite(pdh.len)) {
                const acg_svgf::AtrousGeom pgeom = prev_geom[i];
                if (fabsf(pgeom.depth - cur_g.depth) <= z_tol) {
                    const float ndot = cur_g.nx * pgeom.nx + cur_g.ny * pgeom.ny + cur_g.nz * pgeom.nz;
                    if (ndot >= 0.90f) {
                        hr_stat = gpu_max0(pdh.r);
                        hg_stat = gpu_max0(pdh.g);
                        hb_stat = gpu_max0(pdh.b);
                        hn = pdh.len;
                        valid_h = true;
                    }
                }
            }
        }
    }

    // Fused 3x3 same-ball neighborhood scan for pre-temporal firefly clamp + Karis variance bounds.
    float sr = 0.f, sg = 0.f, sb = 0.f;
    float s2r = 0.f, s2g = 0.f, s2b = 0.f;
    float min_tr = 1e9f, min_tg = 1e9f, min_tb = 1e9f;
    float max_tr = 0.f, max_tg = 0.f, max_tb = 0.f;
    float max_tlum = 0.f;
    float top1_lum = 0.f, top2_lum = 0.f;
    int cnt = 0, n_nbr = 0;
    const int y0_n = y > 0 ? y - 1 : 0;
    const int y1_n = y + 1 < h ? y + 1 : h - 1;
    const int x0_n = x > 0 ? x - 1 : 0;
    const int x1_n = x + 1 < w ? x + 1 : w - 1;
    for (int ny = y0_n; ny <= y1_n; ++ny) {
        const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
        for (int nx = x0_n; nx <= x1_n; ++nx) {
            if (nx == x && ny == y) continue;
            const std::size_t ni = n_row + static_cast<std::size_t>(nx);
            if (mesh_id[ni] != mid) continue;
            const float nr_raw = direct_rgb[3 * ni + 0];
            const float ng_raw = direct_rgb[3 * ni + 1];
            const float nb_raw = direct_rgb[3 * ni + 2];
            if (!gpu_isfinite(nr_raw) || !gpu_isfinite(ng_raw) || !gpu_isfinite(nb_raw)) continue;
            const float nr = gpu_max0(nr_raw), ng = gpu_max0(ng_raw), nb = gpu_max0(nb_raw);
            const float vl = gpu_max0(gpu_luma(nr, ng, nb));
            const float ts = 1.f / (1.f + vl);
            const float tr = nr * ts, tg = ng * ts, tb = nb * ts;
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
            if (vl >= top1_lum) { top2_lum = top1_lum; top1_lum = vl; }
            else if (vl > top2_lum) { top2_lum = vl; }
            ++n_nbr;
            ++cnt;
        }
    }
    if (n_nbr >= 2) {
        const float c_lum_raw = gpu_max0(gpu_luma(sr_cur, sg_cur, sb_cur));
        float raw_hlum = 0.f;
        if (valid_h) {
            if (is_moving) {
                const float raw_htl = gpu_clamp(gpu_luma(htr, htg, htb), 0.f, 0.995f);
                raw_hlum = raw_htl / gpu_max(5e-3f, 1.f - raw_htl);
            } else {
                raw_hlum = gpu_max0(gpu_luma(hr_stat, hg_stat, hb_stat));
            }
        }
        const float spatial_ref = (n_nbr >= 4) ? top2_lum : top1_lum;
        const float support_lum = gpu_max(spatial_ref, raw_hlum);
        const float ff_cap = 6.0f * support_lum + 0.15f;
        if (c_lum_raw > ff_cap && c_lum_raw > 0.f) {
            const float sc = ff_cap / c_lum_raw;
            sr_cur *= sc; sg_cur *= sc; sb_cur *= sc;
        }
    }
    {
        const float vl = gpu_max0(gpu_luma(sr_cur, sg_cur, sb_cur));
        const float ts = 1.f / (1.f + vl);
        const float tr = sr_cur * ts, tg = sg_cur * ts, tb = sb_cur * ts;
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

    if (!valid_h) return {sr_cur, sg_cur, sb_cur, 1.f};

    if (is_moving) {
        if (cnt < 3) return {sr_cur, sg_cur, sb_cur, 1.f};
        const float inv_c = 1.f / static_cast<float>(cnt);
        const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
        const float vr = sqrtf(gpu_max0(s2r * inv_c - mr * mr));
        const float vg = sqrtf(gpu_max0(s2g * inv_c - mg * mg));
        const float vb = sqrtf(gpu_max0(s2b * inv_c - mb * mb));
        const float gamma = gpu_clamp(0.85f / (1.f + 0.25f * spd_720), 0.35f, 0.85f);
        const float lo_r = gpu_max0(gpu_max(min_tr, mr - gamma * vr));
        const float hi_r = gpu_max(lo_r, gpu_min(max_tr, mr + gamma * vr));
        const float lo_g = gpu_max0(gpu_max(min_tg, mg - gamma * vg));
        const float hi_g = gpu_max(lo_g, gpu_min(max_tg, mg + gamma * vg));
        const float lo_b = gpu_max0(gpu_max(min_tb, mb - gamma * vb));
        const float hi_b = gpu_max(lo_b, gpu_min(max_tb, mb + gamma * vb));
        const float raw_htr = htr, raw_htg = htg, raw_htb = htb;
        htr = gpu_min(gpu_max(htr, lo_r), hi_r);
        htg = gpu_min(gpu_max(htg, lo_g), hi_g);
        htb = gpu_min(gpu_max(htb, lo_b), hi_b);
        const float klum = gpu_luma(htr, htg, htb);
        const float klum_cap = gpu_min(0.995f, max_tlum);
        if (klum > klum_cap && klum > 0.f) {
            const float sc = klum_cap / klum;
            htr *= sc; htg *= sc; htb *= sc;
        }
        const float inv_k = 1.f / gpu_max(5e-3f, 1.f - gpu_luma(htr, htg, htb));
        const float hr = htr * inv_k, hg = htg * inv_k, hb = htb * inv_k;
        float new_n = gpu_min(hn + 1.f, 2.f);
        float alpha = 1.f / new_n;
        const float dev_m = gpu_max(fabsf(raw_htr - mr),
                                    gpu_max(fabsf(raw_htg - mg), fabsf(raw_htb - mb)));
        const float c_lum = gpu_max0(gpu_luma(sr_cur, sg_cur, sb_cur));
        const float c_ts = 1.f / (1.f + c_lum);
        const float ctr = sr_cur * c_ts, ctg = sg_cur * c_ts, ctb = sb_cur * c_ts;
        const float dev_c = gpu_max(fabsf(raw_htr - ctr),
                                    gpu_max(fabsf(raw_htg - ctg), fabsf(raw_htb - ctb)));
        const float d_comb = 0.5f * (dev_c + dev_m);
        if (!gpu_isfinite(d_comb)) {
            alpha = 1.f;
        } else {
            const float spec_s = gpu_min(spd_720 / 15.f, 1.f);
            const float alpha_flr = 0.50f + 0.35f * spec_s;
            const float dz = 0.030f - 0.015f * spec_s;
            const float sig = 0.045f - 0.020f * spec_s;
            alpha = gpu_max(alpha, alpha_flr);
            const float ex = gpu_max0(d_comb - dz);
            const float conf = gpu_fast_exp_neg((ex * ex) / (2.f * sig * sig));
            alpha = 1.f - (1.f - alpha) * conf;
        }
        new_n = 1.f / gpu_max(0.05f, alpha);
        return {(1.f - alpha) * hr + alpha * sr_cur,
                (1.f - alpha) * hg + alpha * sg_cur,
                (1.f - alpha) * hb + alpha * sb_cur,
                new_n};
    }

    int eff_bcap = bcap;
    if (any_other_moving && bcap > 2 && cnt >= 3) {
        const float inv_c = 1.f / static_cast<float>(cnt);
        const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
        const float vr = sqrtf(gpu_max0(s2r * inv_c - mr * mr));
        const float vg = sqrtf(gpu_max0(s2g * inv_c - mg * mg));
        const float vb = sqrtf(gpu_max0(s2b * inv_c - mb * mb));
        constexpr float kReflGamma = 2.2f;
        constexpr float kReflEps = 1.e-5f;
        const float wr = gpu_max(kReflGamma * vr, kReflEps);
        const float wg = gpu_max(kReflGamma * vg, kReflEps);
        const float wb = gpu_max(kReflGamma * vb, kReflEps);
        const float h_ts = 1.f / (1.f + gpu_max0(gpu_luma(hr_stat, hg_stat, hb_stat)));
        const float htr_s = hr_stat * h_ts, htg_s = hg_stat * h_ts, htb_s = hb_stat * h_ts;
        float htr_cl = gpu_clamp(htr_s, gpu_max0(mr - wr), gpu_max(gpu_max0(mr - wr), mr + wr));
        float htg_cl = gpu_clamp(htg_s, gpu_max0(mg - wg), gpu_max(gpu_max0(mg - wg), mg + wg));
        float htb_cl = gpu_clamp(htb_s, gpu_max0(mb - wb), gpu_max(gpu_max0(mb - wb), mb + wb));
        if (htr_cl != htr_s || htg_cl != htg_s || htb_cl != htb_s) {
            const float kl = gpu_luma(htr_cl, htg_cl, htb_cl);
            const float kc = gpu_min(0.995f, max_tlum);
            if (kl > kc && kl > 0.f) {
                const float sc = kc / kl;
                htr_cl *= sc; htg_cl *= sc; htb_cl *= sc;
            }
            const float inv_k = 1.f / gpu_max(5e-3f, 1.f - gpu_luma(htr_cl, htg_cl, htb_cl));
            hr_stat = htr_cl * inv_k;
            hg_stat = htg_cl * inv_k;
            hb_stat = htb_cl * inv_k;
            eff_bcap = (bcap < 2) ? bcap : 2;
        }
    }
    const float new_n = gpu_min(hn + 1.f, static_cast<float>(eff_bcap));
    const float alpha = 1.f / new_n;
    return {(1.f - alpha) * hr_stat + alpha * sr_cur,
            (1.f - alpha) * hg_stat + alpha * sg_cur,
            (1.f - alpha) * hb_stat + alpha * sb_cur,
            new_n};
}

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
    std::uint32_t adaptive_lvl0_mask = 0u,
    const std::uint8_t* disocclude = nullptr,
    int ball_reproj = 0,
    std::uint16_t any_other_ball_moving_mask = 0u,
    const float* direct_rgb = nullptr,
    acg_svgf::DirectHist* direct_hist = nullptr,
    int direct_split_mode = 0,
    bool disocclude_has_wake = true,
    std::uint32_t direct_mid_mask = 1u,
    std::uint8_t direct_timber_top_only = 0u,
    const GpuMovingRingDesc* mrings = nullptr,
    const std::uint8_t* ring_tag = nullptr,
    bool ring_active = false,
    int static_penumbra_mode = 0,
    const int* glass_temporal_cap_extra = nullptr,
    std::uint8_t wake_ff_tight = 0u,
    const acg_svgf::DirectHist* prev_direct_hist = nullptr,
    std::uint8_t ball_rim_ff_guard = 0u,
    std::uint8_t op_ball_ff = 0u,
    std::uint8_t ball_qreproj = 0u,
    const std::uint32_t* curr_alb = nullptr,
    const std::uint32_t* prev_alb = nullptr,
    const std::uint8_t* ball_mat_class = nullptr,
    const float* ball_scr_r = nullptr,
    const float* ball_rel_q = nullptr,
    std::uint16_t ball_rel_q_valid_mask = 0u,
    const float* led_direct = nullptr) {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const std::int16_t mid = mesh_id[i];
    std::uint8_t flg = flags[i];
    const bool is_glass = (flg & 2u) != 0u;
    const bool is_ball_bypass = (ball_temporal != 0) && (mid >= 100) && !is_glass;
    const bool is_bypass = is_glass || is_ball_bypass;
    const bool skip_amort = (flg & 0x10u) != 0u;
    const bool add_led_direct = (flg & 0x20u) != 0u;
    const std::uint8_t dis_flg = disocclude ? disocclude[i] : 0u;
    const bool is_uncover = (dis_flg & acg_svgf::kDisGeoUncover) != 0u;
    const bool is_wake = (dis_flg & acg_svgf::kDisWakeMask) != 0u;
    const int eff_ds_mode = (direct_rgb != nullptr && direct_mid_mask != 0u)
        ? ((direct_split_mode >= 5) ? 5
            : ((direct_split_mode == 4) ? 4
                : ((direct_split_mode == 3) ? 3
                    : ((direct_split_mode == 2) ? 2 : 1))))
        : 0;
    const std::uint32_t eff_direct_mid_mask = (eff_ds_mode >= 3)
        ? (direct_mid_mask & 0x1FFFFFFFu)
        : ((eff_ds_mode >= 1) ? 1u : 0u);
    const std::uint8_t eff_direct_timber_top = (eff_ds_mode >= 3) ? direct_timber_top_only : static_cast<std::uint8_t>(0u);
    // Clear 0xF0u after consuming Pass-1 transient bits (0x10u skip_amort, 0x20u add_led_direct) so
    // Pass-2/3/4 flags (0x20u wake_ff_clamped, 0x40u Felt nb4_ball, 0x90u adaptive skip) never collide.
    flg = static_cast<std::uint8_t>(flg & ~0xF0u);

    float gz = 0.f;
    bool nb4_ball = false;
    if (mid >= 0) {
        const float cd = geom[i].depth;
        if (x + 1 < w) {
            const std::int16_t nm = mesh_id[i + 1];
            if (nm == mid) {
                const float d = fabsf(geom[i + 1].depth - cd);
                if (d > gz) gz = d;
            } else if (mid == 0 && nm >= 100) {
                nb4_ball = true;
            }
        }
        if (x > 0) {
            const std::int16_t nm = mesh_id[i - 1];
            if (nm == mid) {
                const float d = fabsf(geom[i - 1].depth - cd);
                if (d > gz) gz = d;
            } else if (mid == 0 && nm >= 100) {
                nb4_ball = true;
            }
        }
        if (y + 1 < h) {
            const std::int16_t nm = mesh_id[i + sw];
            if (nm == mid) {
                const float d = fabsf(geom[i + sw].depth - cd);
                if (d > gz) gz = d;
            } else if (mid == 0 && nm >= 100) {
                nb4_ball = true;
            }
        }
        if (y > 0) {
            const std::int16_t nm = mesh_id[i - sw];
            if (nm == mid) {
                const float d = fabsf(geom[i - sw].depth - cd);
                if (d > gz) gz = d;
            } else if (mid == 0 && nm >= 100) {
                nb4_ball = true;
            }
        }
    }
    grad_z[i] = gz;
    if (nb4_ball) {
        flg = static_cast<std::uint8_t>(flg | 0x40u);
    }

    bool uniform_3x3 = false;
    if (y > 0 && y + 1 < h && x > 0 && x + 1 < w && mid >= 0 && mid != 29 && mid != 30 && !is_bypass) {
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
    float cr = cur_ir.r, cg = cur_ir.g, cb = cur_ir.b, clum = cur_ir.lum;

    bool valid_hist = false;
    float pr = 0.f, pg = 0.f, pb = 0.f, pm1 = 0.f, pm2 = 0.f, plen = 0.f;
    if (has_prev && prev_mesh_id && prev_geom && prev_hist && mid >= 0 && !is_bypass && !is_uncover) {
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
                                 !is_wake && !is_uncover &&
                                 mid >= 0 && mid < 100 && !is_glass);

    const std::uint8_t rtag_raw = (ring_active && ring_tag != nullptr && mid == 0)
        ? ring_tag[i] : static_cast<std::uint8_t>(0u);
    const std::uint8_t rtag_i = !is_glass ? rtag_raw : static_cast<std::uint8_t>(0u);

    // Fast-path 3x3 neighborhood-supported indirect firefly clamp (direct_split_mode >= 5, Felt only):
    // clamps isolated 10-40x metallic-ball -> physical-LED reflective-caustic spikes on Felt (mid == 0)
    // before temporal EMA and 3-level a-trous, while leaving dark Floor/Timber RR survivors 100% unbiased
    // and keeping 3.5x headroom above unoccluded Felt RR survival (1/0.45 = 2.22x).
    // When wake_ff_tight != 0 on Felt wake/ring pixels, use 3rd-largest t3 (immune to 2-px bounce pairs),
    // tighter cap max(2.0 * max(t3, hist_lum) + 0.06, 0.25), and cap output variance so L0 a-trous never
    // inflates sigma_l and writes a 5x5 smeared green blob back into next_hist.
    bool wake_ff_clamped = false;
    if (!is_bypass && !skip_amort && eff_ds_mode >= 5 && mid == 0 &&
        gpu_is_direct_px(mid, geom[i].ny, direct_rgb, eff_direct_mid_mask, eff_direct_timber_top)) {
        const bool use_wake_tight = (wake_ff_tight != 0u) && (is_wake || rtag_i != 0u);
        const float pk_ir = gpu_max(cr, gpu_max(cg, cb));
        const float trig_thresh = use_wake_tight ? 0.25f : 0.35f;
        if (pk_ir > trig_thresh && gpu_isfinite(clum) && clum > 0.f) {
            float t1 = 0.f, t2 = 0.f, t3 = 0.f;
            int nn = 0;
            bool near_ball = (ball_rim_ff_guard != 0u) && ((rtag_i & 0x20u) != 0u);
            const int y0_n = y > 0 ? y - 1 : 0;
            const int y1_n = y + 1 < h ? y + 1 : h - 1;
            const int x0_n = x > 0 ? x - 1 : 0;
            const int x1_n = x + 1 < w ? x + 1 : w - 1;
            for (int ny = y0_n; ny <= y1_n; ++ny) {
                const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                for (int nx = x0_n; nx <= x1_n; ++nx) {
                    if (nx == x && ny == y) continue;
                    const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                    const std::int16_t nmid = mesh_id[ni];
                    if (nmid != mid) {
                        if (ball_rim_ff_guard != 0u && nmid >= 100) near_ball = true;
                        continue;
                    }
                    const acg_svgf::AtrousColor v = irrad[ni];
                    if (!gpu_isfinite(v.lum)) continue;
                    const float vl = gpu_max0(v.lum);
                    if (vl >= t1) { t3 = t2; t2 = t1; t1 = vl; }
                    else if (vl >= t2) { t3 = t2; t2 = vl; }
                    else if (vl > t3) { t3 = vl; }
                    ++nn;
                }
            }
            if (nn >= 2) {
                const float hist_lum = (valid_hist && gpu_isfinite(pr) && gpu_isfinite(pg) && gpu_isfinite(pb))
                    ? gpu_max0(gpu_luma(pr, pg, pb)) : 0.f;
                float ff_cap;
                if (use_wake_tight) {
                    const float spatial_ref = (nn >= 5) ? t3 : ((nn >= 4) ? t2 : t1);
                    const float support_lum = gpu_max(spatial_ref, hist_lum);
                    ff_cap = gpu_max(2.0f * support_lum + 0.06f, 0.25f);
                } else {
                    const float spatial_ref = (nn >= 4) ? t2 : t1;
                    const float support_lum = gpu_max(spatial_ref, hist_lum);
                    ff_cap = gpu_max(3.5f * support_lum + 0.15f, 0.35f);
                }
                if (near_ball) {
                    ff_cap = gpu_max(ff_cap, 28.0f);
                }
                if (clum > ff_cap) {
                    const float sc = ff_cap / clum;
                    cr *= sc; cg *= sc; cb *= sc;
                    clum = ff_cap;
                    if (use_wake_tight) wake_ff_clamped = true;
                }
            }
        }
    } else if (ball_rim_ff_guard != 0u && is_glass && mid == 0 && !skip_amort) {
        if (gpu_isfinite(clum) && clum > 1.5f) {
            float t1 = 0.f, t2 = 0.f;
            int nn = 0;
            bool adj_glass_ball = false;
            const int y0_n = y > 0 ? y - 1 : 0;
            const int y1_n = y + 1 < h ? y + 1 : h - 1;
            const int x0_n = x > 0 ? x - 1 : 0;
            const int x1_n = x + 1 < w ? x + 1 : w - 1;
            for (int ny = y0_n; ny <= y1_n; ++ny) {
                const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                for (int nx = x0_n; nx <= x1_n; ++nx) {
                    if (nx == x && ny == y) continue;
                    const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                    const std::int16_t nmid = mesh_id[ni];
                    if (nmid != 0) {
                        if (acg_scene_detail::is_glass_mesh_id(nmid)) adj_glass_ball = true;
                        continue;
                    }
                    const acg_svgf::AtrousColor v = irrad[ni];
                    if (!gpu_isfinite(v.lum)) continue;
                    const float vl = gpu_max0(v.lum);
                    if (vl >= t1) { t2 = t1; t1 = vl; }
                    else if (vl > t2) { t2 = vl; }
                    ++nn;
                }
            }
            if (nn >= 2) {
                const float spatial_ref = (nn >= 4) ? t2 : t1;
                float hist_lum = 0.f;
                if (has_prev && prev_mesh_id && prev_hist && !is_uncover && prev_mesh_id[i] == 0) {
                    const acg_svgf::HistoryPixel hp = prev_hist[i];
                    if (hp.history_len < 0.f && gpu_isfinite(hp.r) && gpu_isfinite(hp.g) && gpu_isfinite(hp.b)) {
                        hist_lum = gpu_max0(gpu_luma(hp.r, hp.g, hp.b));
                    }
                }
                const float sup = gpu_max(spatial_ref, hist_lum);
                float ff_cap = gpu_max(6.0f * sup + 0.25f, 1.5f);
                if (adj_glass_ball) {
                    ff_cap = gpu_max(ff_cap, 28.0f);
                }
                if (clum > ff_cap) {
                    const float sc = ff_cap / clum;
                    cr *= sc; cg *= sc; cb *= sc;
                    clum = ff_cap;
                }
            }
        }
    }

    acg_svgf::HistoryPixel out{};
    bool glass_halo_acc = false;
    int glass_halo_gcap = 1;
    bool held_amort = false;
    const bool use_sp4 = (static_penumbra_mode >= 4);
    const bool ball_v7 = (ball_reproj == 7 || ball_reproj == 8);
    const bool ball_v8 = (ball_reproj == 8);
    const bool is_ball_spec_split_px = ball_v8 && is_ball_bypass &&
        ((flg & 1u) != 0u) && (direct_rgb != nullptr) && (direct_hist != nullptr);
    if (glass_temporal && is_glass) {
        bool glass_halo_comov_ok = false;
        if (use_sp4 && has_prev && mid == 0 && (rtag_raw & 0x1Fu) != 0u &&
            mrings != nullptr && prev_mesh_id != nullptr && prev_hist != nullptr) {
            const GpuMovingRingDesc& mr = mrings[(rtag_raw & 0x1Fu) - 1u];
            if (mr.is_glass != 0u && mr.prev_rc.x0 <= mr.prev_rc.x1 && mr.prev_rc.y0 <= mr.prev_rc.y1) {
                const float px = static_cast<float>(x) - mr.dx;
                const float py = static_cast<float>(y) - mr.dy;
                const int x0 = static_cast<int>(floorf(px));
                const int y0 = static_cast<int>(floorf(py));
                const float fx = px - static_cast<float>(x0);
                const float fy = py - static_cast<float>(y0);
                const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                                     (1.f - fx) * fy, fx * fy};
                const int ox[4] = {0, 1, 0, 1}, oy[4] = {0, 0, 1, 1};
                const float cur_r = hypotf((static_cast<float>(x) + 0.5f) - mr.cx,
                                           (static_cast<float>(y) + 0.5f) - mr.cy_scr);
                float htr = 0.f, htg = 0.f, htb = 0.f, rlen = 0.f, wsum = 0.f;
                for (int k = 0; k < 4; ++k) {
                    const int sx = x0 + ox[k], sy = y0 + oy[k];
                    if (sx < 0 || sx >= w || sy < 0 || sy >= h ||
                        sx < mr.prev_rc.x0 || sx > mr.prev_rc.x1 ||
                        sy < mr.prev_rc.y0 || sy > mr.prev_rc.y1) continue;
                    const std::size_t si = static_cast<std::size_t>(sy) * sw + static_cast<std::size_t>(sx);
                    if (prev_mesh_id[si] != 0) continue;
                    const acg_svgf::HistoryPixel hp = prev_hist[si];
                    if (hp.history_len == 0.f) continue;
                    if (!gpu_isfinite(hp.r) || !gpu_isfinite(hp.g) || !gpu_isfinite(hp.b) ||
                        !gpu_isfinite(hp.history_len)) continue;
                    const float pr_d = hypotf((static_cast<float>(sx) + 0.5f) - mr.pcx,
                                              (static_cast<float>(sy) + 0.5f) - mr.pcy_scr);
                    const float dr_r = cur_r - pr_d;
                    const float wk = ws[k] * gpu_fast_exp_neg(dr_r * dr_r * 4.f);
                    const float ts = 1.f / (1.f + gpu_max0(gpu_luma(hp.r, hp.g, hp.b)));
                    htr += wk * (gpu_max0(hp.r) * ts);
                    htg += wk * (gpu_max0(hp.g) * ts);
                    htb += wk * (gpu_max0(hp.b) * ts);
                    rlen += wk * gpu_max(1.f, fabsf(hp.history_len));
                    wsum += wk;
                }
                if (wsum > 0.01f) {
                    const float inv_w = 1.f / wsum;
                    htr *= inv_w; htg *= inv_w; htb *= inv_w;
                    float gh_cap = (mr.spd <= 4.f) ? 6.f : 4.f;
                    float sr = 0.f, sg = 0.f, sb = 0.f;
                    float s2r = 0.f, s2g = 0.f, s2b = 0.f, max_tlum = 0.f;
                    int cnt = 0;
                    const int y0_n = y > 0 ? y - 1 : 0;
                    const int y1_n = y + 1 < h ? y + 1 : h - 1;
                    const int x0_n = x > 0 ? x - 1 : 0;
                    const int x1_n = x + 1 < w ? x + 1 : w - 1;
                    for (int ny = y0_n; ny <= y1_n; ++ny) {
                        const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                        for (int nx = x0_n; nx <= x1_n; ++nx) {
                            const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                            if (mesh_id[ni] != 0) continue;
                            const acg_svgf::AtrousColor v = irrad[ni];
                            if (!gpu_isfinite(v.r) || !gpu_isfinite(v.g) ||
                                !gpu_isfinite(v.b) || !gpu_isfinite(v.lum)) continue;
                            const float vl = gpu_max0(v.lum);
                            const float ts = 1.f / (1.f + vl);
                            const float tr = gpu_max0(v.r) * ts;
                            const float tg = gpu_max0(v.g) * ts;
                            const float tb = gpu_max0(v.b) * ts;
                            sr += tr; sg += tg; sb += tb;
                            s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                            const float tlum = vl * ts;
                            if (tlum > max_tlum) max_tlum = tlum;
                            ++cnt;
                        }
                    }
                    if (cnt >= 3) {
                        const float inv_c = 1.f / static_cast<float>(cnt);
                        const float mr_ = sr * inv_c, mg_ = sg * inv_c, mb_ = sb * inv_c;
                        const float vr = sqrtf(gpu_max0(s2r * inv_c - mr_ * mr_));
                        const float vg = sqrtf(gpu_max0(s2g * inv_c - mg_ * mg_));
                        const float vb = sqrtf(gpu_max0(s2b * inv_c - mb_ * mb_));
                        constexpr float kGhGamma = 1.5f;
                        const float lo_r = gpu_max0(mr_ - kGhGamma * vr);
                        const float hi_r = gpu_max(lo_r, mr_ + kGhGamma * vr);
                        const float lo_g = gpu_max0(mg_ - kGhGamma * vg);
                        const float hi_g = gpu_max(lo_g, mg_ + kGhGamma * vg);
                        const float lo_b = gpu_max0(mb_ - kGhGamma * vb);
                        const float hi_b = gpu_max(lo_b, mb_ + kGhGamma * vb);
                        const float cr_ = gpu_clamp(htr, lo_r, hi_r);
                        const float cg_ = gpu_clamp(htg, lo_g, hi_g);
                        const float cb_ = gpu_clamp(htb, lo_b, hi_b);
                        if (cr_ != htr || cg_ != htg || cb_ != htb) {
                            htr = cr_; htg = cg_; htb = cb_;
                            const float kl = gpu_luma(htr, htg, htb);
                            const float kc = gpu_min(0.995f, max_tlum);
                            if (kl > kc && kl > 0.f) {
                                const float sc = kc / kl;
                                htr *= sc; htg *= sc; htb *= sc;
                            }
                            gh_cap = gpu_min(gh_cap, 2.f);
                        }
                    }
                    const float kl_out = gpu_luma(htr, htg, htb);
                    const float inv_k = 1.f / gpu_max(5e-3f, 1.f - kl_out);
                    const float hr = htr * inv_k;
                    const float hg = htg * inv_k;
                    const float hb = htb * inv_k;
                    const float new_n = gpu_min(rlen * inv_w + 1.f, gh_cap);
                    const float alpha = gpu_max(1.f / gh_cap, 1.f / new_n);
                    const float nr = (1.f - alpha) * hr + alpha * cr;
                    const float ng = (1.f - alpha) * hg + alpha * cg;
                    const float nb = (1.f - alpha) * hb + alpha * cb;
                    const float olum_g = gpu_luma(nr, ng, nb);
                    if (gpu_isfinite(kl_out) && gpu_isfinite(hr) && gpu_isfinite(hg) && gpu_isfinite(hb) &&
                        gpu_isfinite(nr) && gpu_isfinite(ng) && gpu_isfinite(nb) && gpu_isfinite(olum_g) &&
                        gpu_isfinite(new_n) && new_n > 0.f) {
                        out.r = nr; out.g = ng; out.b = nb;
                        out.m1 = olum_g; out.m2 = olum_g * olum_g;
                        out.history_len = -new_n;
                        glass_halo_comov_ok = true;
                        glass_halo_gcap = static_cast<int>(gh_cap);
                        if (static_penumbra_mode >= 5) {
                            glass_halo_acc = gpu_is_direct_px(
                                mid, geom[i].ny, direct_rgb, eff_direct_mid_mask, eff_direct_timber_top);
                        }
                    }
                }
            }
        }
        if (!glass_halo_comov_ok) {
        const int glass_cap0 = (glass_temporal_cap && glass_temporal_cap[0] > 1) ? glass_temporal_cap[0] : 1;
        const int glass_cap1 = (glass_temporal_cap && glass_temporal_cap[1] > 1) ? glass_temporal_cap[1] : 1;
        int glass_halo_cap = (glass_cap0 < glass_cap1) ? glass_cap0 : glass_cap1;
        int glass_cap_ex0 = 1;
        int glass_cap_ex1 = 1;
        (void)glass_cap_ex0;
        (void)glass_cap_ex1;
        (void)glass_temporal_cap_extra;
        if constexpr (acg_svgf::kHasExtraGlassBalls) {
            glass_cap_ex0 = (glass_temporal_cap_extra && glass_temporal_cap_extra[0] > 0)
                ? ((glass_temporal_cap_extra[0] > 1) ? glass_temporal_cap_extra[0] : 1)
                : glass_halo_cap;
            glass_cap_ex1 = (glass_temporal_cap_extra && glass_temporal_cap_extra[1] > 0)
                ? ((glass_temporal_cap_extra[1] > 1) ? glass_temporal_cap_extra[1] : 1)
                : glass_halo_cap;
            const int ex_min = (glass_cap_ex0 < glass_cap_ex1) ? glass_cap_ex0 : glass_cap_ex1;
            if (ex_min < glass_halo_cap) glass_halo_cap = ex_min;
        }
        // Keep conservative min glass_halo_cap across outer glass halos (prevents moving-ball
        // shadow/caustic smearing across distant stationary halos), while letting 1-px AA glass
        // silhouette pixels on stationary wake-free Felt inherit their adjacent glass ball's cap.
        auto cap_for_glass_mid = [&](std::int16_t gm) -> int {
            if (gm == 106) return glass_cap0;
            if (gm == 109) return glass_cap1;
            if constexpr (acg_svgf::kHasExtraGlassBalls) {
                if (gm == 101) return glass_cap_ex0;
                if (gm == 114) return glass_cap_ex1;
            }
            return 1;
        };
        int gcap = 1;
        if (acg_scene_detail::is_glass_mesh_id(mid)) {
            gcap = cap_for_glass_mid(mid);
        } else if (mid >= 0 && mid < 100) {
            gcap = glass_halo_cap;
            if (ball_rim_ff_guard != 0u && mid == 0 && !is_wake && !is_uncover && rtag_raw == 0u) {
                bool has_adj_glass = false;
                bool adj_mov_opq = false;
                int adj_cap = 1000;
                const int y0_g = y > 0 ? y - 1 : 0;
                const int y1_g = y + 1 < h ? y + 1 : h - 1;
                const int x0_g = x > 0 ? x - 1 : 0;
                const int x1_g = x + 1 < w ? x + 1 : w - 1;
                for (int ny = y0_g; ny <= y1_g; ++ny) {
                    const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                    for (int nx = x0_g; nx <= x1_g; ++nx) {
                        if (nx == x && ny == y) continue;
                        const std::int16_t nmid = mesh_id[n_row + static_cast<std::size_t>(nx)];
                        if (acg_scene_detail::is_glass_mesh_id(nmid)) {
                            has_adj_glass = true;
                            const int gc = cap_for_glass_mid(nmid);
                            if (gc < adj_cap) adj_cap = gc;
                        } else if (nmid >= 100 && nmid < 116) {
                            if (!ball_temporal || !ball_temporal_cap || ball_temporal_cap[nmid - 100] <= 1) {
                                adj_mov_opq = true;
                            }
                        }
                    }
                }
                if (has_adj_glass && !adj_mov_opq && adj_cap > gcap) {
                    gcap = adj_cap;
                }
            }
        } else if (ball_temporal && mid >= 100 && mid < 116) {
            const int bc = (ball_temporal_cap && ball_temporal_cap[mid - 100] > 1)
                ? ball_temporal_cap[mid - 100] : 1;
            gcap = (bc < glass_halo_cap) ? bc : glass_halo_cap;
        }
        glass_halo_gcap = gcap;
        bool glass_ok = false;
        bool try_glass_stationary = true;
        if (ball_reproj >= 2 && has_prev && prev_mesh_id && prev_geom && prev_hist && acg_scene_detail::is_glass_mesh_id(mid)) {
            const int gslot = mid - 100;
            const float dx = ball_dx ? ball_dx[gslot] : 0.f;
            const float dy = ball_dy ? ball_dy[gslot] : 0.f;
            const float spd = (gpu_isfinite(dx) && gpu_isfinite(dy)) ? hypotf(dx, dy) : 1e9f;
            if (spd > 0.015f) {
                try_glass_stationary = false;
                glass_ok = gpu_reproject_moving_ball(
                    x, y, w, h, i, mid, gz, cr, cg, cb, dx, dy, spd, true,
                    irrad, geom, mesh_id, prev_geom, prev_mesh_id, prev_hist, out, ball_reproj,
                    false, op_ball_ff, 0u, nullptr, nullptr, 255u, 0.f, nullptr);
            }
        }
        auto clamp_glass_cur_3x3 = [&](float hist_lum, float& r_io, float& g_io, float& b_io) {
            if (ball_reproj < 4 || !acg_scene_detail::is_glass_mesh_id(mid)) return;
            if (!gpu_isfinite(r_io) || !gpu_isfinite(g_io) || !gpu_isfinite(b_io)) return;
            const float c_lum_raw = gpu_max0(gpu_luma(r_io, g_io, b_io));
            if (!(c_lum_raw > 0.04f)) return;
            float t1 = 0.f, t2 = 0.f;
            int nn = 0;
            const int y0_n = y > 0 ? y - 1 : 0;
            const int y1_n = y + 1 < h ? y + 1 : h - 1;
            const int x0_n = x > 0 ? x - 1 : 0;
            const int x1_n = x + 1 < w ? x + 1 : w - 1;
            for (int ny = y0_n; ny <= y1_n; ++ny) {
                const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                for (int nx = x0_n; nx <= x1_n; ++nx) {
                    if (nx == x && ny == y) continue;
                    const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                    if (mesh_id[ni] != mid) continue;
                    const acg_svgf::AtrousColor v = irrad[ni];
                    if (!gpu_isfinite(v.lum)) continue;
                    const float vl = gpu_max0(v.lum);
                    if (vl >= t1) { t2 = t1; t1 = vl; }
                    else if (vl > t2) { t2 = vl; }
                    ++nn;
                }
            }
            if (nn < 2) return;
            const float spatial_ref = (nn >= 4) ? t2 : t1;
            const float support_lum = gpu_max(spatial_ref, hist_lum);
            const float ff_cap = (ball_reproj >= 6)
                ? (6.0f * support_lum + 0.15f)
                : (2.0f * support_lum + 0.04f);
            if (c_lum_raw > ff_cap && c_lum_raw > 0.f) {
                const float sc = ff_cap / c_lum_raw;
                r_io *= sc; g_io *= sc; b_io *= sc;
            }
        };
        if (try_glass_stationary && has_prev && prev_mesh_id && prev_geom && prev_hist &&
            !is_uncover && gcap > 1 && mid >= 0 && prev_mesh_id[i] == mid) {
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
                        float cr_g = cr, cg_g = cg, cb_g = cb;
                        float hr_g = hp.r, hg_g = hp.g, hb_g = hp.b;
                        int eff_gcap = gcap;
                        const float hl = (gpu_isfinite(hr_g) && gpu_isfinite(hg_g) && gpu_isfinite(hb_g))
                            ? gpu_max0(gpu_luma(hr_g, hg_g, hb_g)) : 0.f;
                        clamp_glass_cur_3x3(hl, cr_g, cg_g, cb_g);
                        // GL6 (ball_reproj == 7|8): stationary glass Karis 3x3 clamp when other balls move through refractions.
                        // Under ball_reproj == 8, also protect gcap == 2 and cap clamped pixels to <= 2.
                        const int gslot_st = mid - 100;
                        const bool other_mov_g = ball_v7 && acg_scene_detail::is_glass_mesh_id(mid) &&
                            (gslot_st >= 0 && gslot_st < 16) &&
                            (((any_other_ball_moving_mask >> gslot_st) & 1u) != 0u) &&
                            (ball_v8 ? (gcap >= 2) : (gcap > 2));
                        if (other_mov_g && gpu_isfinite(hr_g) && gpu_isfinite(hg_g) && gpu_isfinite(hb_g)) {
                            float sr = 0.f, sg = 0.f, sb = 0.f;
                            float s2r = 0.f, s2g = 0.f, s2b = 0.f, max_tl = 0.f;
                            int cnt = 0;
                            const int y0_n = y > 0 ? y - 1 : 0;
                            const int y1_n = y + 1 < h ? y + 1 : h - 1;
                            const int x0_n = x > 0 ? x - 1 : 0;
                            const int x1_n = x + 1 < w ? x + 1 : w - 1;
                            for (int ny = y0_n; ny <= y1_n; ++ny) {
                                const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                                for (int nx = x0_n; nx <= x1_n; ++nx) {
                                    const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                                    if (mesh_id[ni] != mid) continue;
                                    const acg_svgf::AtrousColor v = irrad[ni];
                                    if (!gpu_isfinite(v.r) || !gpu_isfinite(v.g) || !gpu_isfinite(v.b) || !gpu_isfinite(v.lum)) continue;
                                    const float vl = gpu_max0(v.lum);
                                    const float ts = 1.f / (1.f + vl);
                                    const float tr = gpu_max0(v.r) * ts;
                                    const float tg = gpu_max0(v.g) * ts;
                                    const float tb = gpu_max0(v.b) * ts;
                                    sr += tr; sg += tg; sb += tb;
                                    s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                                    const float tlum = vl * ts;
                                    if (tlum > max_tl) max_tl = tlum;
                                    ++cnt;
                                }
                            }
                            if (cnt >= 3) {
                                const float inv_c = 1.f / static_cast<float>(cnt);
                                const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                                const float vr = sqrtf(gpu_max0(s2r * inv_c - mr * mr));
                                const float vg = sqrtf(gpu_max0(s2g * inv_c - mg * mg));
                                const float vb = sqrtf(gpu_max0(s2b * inv_c - mb * mb));
                                constexpr float kGlassReflGamma = 2.0f;
                                constexpr float kGlassReflEps = 1.e-5f;
                                const float wr = gpu_max(kGlassReflGamma * vr, kGlassReflEps);
                                const float wg = gpu_max(kGlassReflGamma * vg, kGlassReflEps);
                                const float wb = gpu_max(kGlassReflGamma * vb, kGlassReflEps);
                                const float h_ts = 1.f / (1.f + gpu_max0(gpu_luma(hr_g, hg_g, hb_g)));
                                const float htr = gpu_max0(hr_g) * h_ts;
                                const float htg = gpu_max0(hg_g) * h_ts;
                                const float htb = gpu_max0(hb_g) * h_ts;
                                float htr_cl = gpu_clamp(htr, gpu_max0(mr - wr), gpu_max(gpu_max0(mr - wr), mr + wr));
                                float htg_cl = gpu_clamp(htg, gpu_max0(mg - wg), gpu_max(gpu_max0(mg - wg), mg + wg));
                                float htb_cl = gpu_clamp(htb, gpu_max0(mb - wb), gpu_max(gpu_max0(mb - wb), mb + wb));
                                if (htr_cl != htr || htg_cl != htg || htb_cl != htb) {
                                    const float kl = gpu_luma(htr_cl, htg_cl, htb_cl);
                                    const float kc = gpu_min(0.995f, max_tl);
                                    if (kl > kc && kl > 0.f) {
                                        const float sc = kc / kl;
                                        htr_cl *= sc; htg_cl *= sc; htb_cl *= sc;
                                    }
                                    const float inv_k = 1.f / gpu_max(5e-3f, 1.f - gpu_luma(htr_cl, htg_cl, htb_cl));
                                    hr_g = htr_cl * inv_k;
                                    hg_g = htg_cl * inv_k;
                                    hb_g = htb_cl * inv_k;
                                    const int clamp_gcap_lim = ball_v8 ? 2 : 3;
                                    eff_gcap = (gcap < clamp_gcap_lim) ? gcap : clamp_gcap_lim;
                                }
                            }
                        }
                        const float prev_n = gpu_max(1.f, -hp.history_len);
                        const float new_n = gpu_min(prev_n + 1.f, static_cast<float>(eff_gcap));
                        const float alpha = 1.f / new_n;
                        out.r = (1.f - alpha) * hr_g + alpha * cr_g;
                        out.g = (1.f - alpha) * hg_g + alpha * cg_g;
                        out.b = (1.f - alpha) * hb_g + alpha * cb_g;
                        const float olum = gpu_luma(out.r, out.g, out.b);
                        out.m1 = olum;
                        out.m2 = olum * olum;
                        out.history_len = -new_n;
                        glass_ok = true;
                        glass_halo_acc = gpu_is_direct_px(
                            mid, cur_g.ny, direct_rgb, eff_direct_mid_mask, eff_direct_timber_top);
                    }
                }
            }
        }
        if (!glass_ok) {
            float cr_g = cr, cg_g = cg, cb_g = cb;
            clamp_glass_cur_3x3(0.f, cr_g, cg_g, cb_g);
            const float clum_g = gpu_luma(cr_g, cg_g, cb_g);
            out.r = cr_g; out.g = cg_g; out.b = cb_g;
            out.m1 = clum_g; out.m2 = clum_g * clum_g;
            out.history_len = -1.f;
        }
        }
    } else if (ball_temporal && is_ball_bypass) {
        const int slot = mid - 100;
        const int bcap = (slot >= 0 && slot < 16 && ball_temporal_cap && ball_temporal_cap[slot] > 1)
            ? ball_temporal_cap[slot] : 1;
        bool ball_ok = false;
        bool try_ball_stationary = true;
        if (ball_reproj >= 1 && has_prev && prev_mesh_id && prev_geom && prev_hist && slot >= 0 && slot < 16) {
            const float dx = ball_dx ? ball_dx[slot] : 0.f;
            const float dy = ball_dy ? ball_dy[slot] : 0.f;
            const float spd = (gpu_isfinite(dx) && gpu_isfinite(dy)) ? hypotf(dx, dy) : 1e9f;
            if (spd > 0.015f) {
                try_ball_stationary = false;
                const std::uint8_t bmc = (ball_mat_class != nullptr) ? ball_mat_class[slot] : 0u;
                const float bsr = (ball_scr_r != nullptr) ? ball_scr_r[slot] : 0.f;
                const float* rq = (ball_rel_q != nullptr && (((ball_rel_q_valid_mask >> slot) & 1u) != 0u))
                    ? &ball_rel_q[slot * 4] : nullptr;
                ball_ok = gpu_reproject_moving_ball(
                    x, y, w, h, i, mid, gz, cr, cg, cb, dx, dy, spd, false,
                    irrad, geom, mesh_id, prev_geom, prev_mesh_id, prev_hist, out, ball_reproj,
                    is_ball_spec_split_px, op_ball_ff, ball_qreproj,
                    curr_alb, prev_alb, bmc, bsr, rq);
            }
        }
        auto clamp_opaque_cur_3x3 = [&](float hist_lum, float& r_io, float& g_io, float& b_io) {
            if (!ball_v8 && op_ball_ff == 0u) return;
            if (!gpu_isfinite(r_io) || !gpu_isfinite(g_io) || !gpu_isfinite(b_io)) return;
            const float c_lum_raw = gpu_max0(gpu_luma(r_io, g_io, b_io));
            if (!(c_lum_raw > 0.15f)) return;
            float t1 = 0.f, t2 = 0.f;
            int nn = 0;
            const int y0_n = y > 0 ? y - 1 : 0;
            const int y1_n = y + 1 < h ? y + 1 : h - 1;
            const int x0_n = x > 0 ? x - 1 : 0;
            const int x1_n = x + 1 < w ? x + 1 : w - 1;
            for (int ny = y0_n; ny <= y1_n; ++ny) {
                const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                for (int nx = x0_n; nx <= x1_n; ++nx) {
                    if (nx == x && ny == y) continue;
                    const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                    if (mesh_id[ni] != mid) continue;
                    const acg_svgf::AtrousColor v = irrad[ni];
                    if (!gpu_isfinite(v.lum)) continue;
                    const float vl = gpu_max0(v.lum);
                    if (vl >= t1) { t2 = t1; t1 = vl; }
                    else if (vl > t2) { t2 = vl; }
                    ++nn;
                }
            }
            if (nn < 2) return;
            const float spatial_ref = (nn >= 4) ? t2 : t1;
            const float support_lum = gpu_max(spatial_ref, hist_lum);
            const float ff_cap = 6.0f * support_lum + 0.15f;
            if (c_lum_raw > ff_cap && c_lum_raw > 0.f) {
                const float sc = ff_cap / c_lum_raw;
                r_io *= sc; g_io *= sc; b_io *= sc;
            }
        };
        if (try_ball_stationary && has_prev && prev_mesh_id && prev_geom && prev_hist &&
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
                        float hr = hp.r, hg = hp.g, hb = hp.b;
                        int eff_bcap = bcap;
                        bool hist_ok = true;
                        const bool any_other_moving =
                            (slot >= 0 && slot < 16) && (((any_other_ball_moving_mask >> slot) & 1u) != 0u);
                        if (ball_reproj >= 3 && any_other_moving && bcap > 2) {
                            if (!gpu_isfinite(hr) || !gpu_isfinite(hg) || !gpu_isfinite(hb) || !gpu_isfinite(hp.history_len)) {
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
                                    const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                                    for (int nx = x0_n; nx <= x1_n; ++nx) {
                                        const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                                        if (mesh_id[ni] != mid) continue;
                                        const acg_svgf::AtrousColor v = irrad[ni];
                                        if (!gpu_isfinite(v.r) || !gpu_isfinite(v.g) || !gpu_isfinite(v.b) || !gpu_isfinite(v.lum)) continue;
                                        const float vl = gpu_max0(v.lum);
                                        const float ts = 1.f / (1.f + vl);
                                        const float tr = gpu_max0(v.r) * ts;
                                        const float tg = gpu_max0(v.g) * ts;
                                        const float tb = gpu_max0(v.b) * ts;
                                        const float tlum = vl * ts;
                                        sr += tr; sg += tg; sb += tb;
                                        s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                                        if (tlum > max_tlum) max_tlum = tlum;
                                        ++cnt;
                                    }
                                }
                                if (cnt >= 3) {
                                    const float inv_c = 1.f / static_cast<float>(cnt);
                                    const float mr = sr * inv_c, mg = sg * inv_c, mb = sb * inv_c;
                                    const float vr = sqrtf(gpu_max0(s2r * inv_c - mr * mr));
                                    const float vg = sqrtf(gpu_max0(s2g * inv_c - mg * mg));
                                    const float vb = sqrtf(gpu_max0(s2b * inv_c - mb * mb));
                                    constexpr float kReflGamma = 2.2f;
                                    constexpr float kReflEps = 1.e-5f;
                                    const float hr_w = gpu_max(kReflGamma * vr, kReflEps);
                                    const float hg_w = gpu_max(kReflGamma * vg, kReflEps);
                                    const float hb_w = gpu_max(kReflGamma * vb, kReflEps);
                                    const float lo_r = gpu_max0(mr - hr_w);
                                    const float hi_r = gpu_max(lo_r, mr + hr_w);
                                    const float lo_g = gpu_max0(mg - hg_w);
                                    const float hi_g = gpu_max(lo_g, mg + hg_w);
                                    const float lo_b = gpu_max0(mb - hb_w);
                                    const float hi_b = gpu_max(lo_b, mb + hb_w);
                                    const float h_ts = 1.f / (1.f + gpu_max0(gpu_luma(hr, hg, hb)));
                                    const float htr = gpu_max0(hr) * h_ts;
                                    const float htg = gpu_max0(hg) * h_ts;
                                    const float htb = gpu_max0(hb) * h_ts;
                                    float htr_cl = gpu_min(gpu_max(htr, lo_r), hi_r);
                                    float htg_cl = gpu_min(gpu_max(htg, lo_g), hi_g);
                                    float htb_cl = gpu_min(gpu_max(htb, lo_b), hi_b);
                                    if (htr_cl != htr || htg_cl != htg || htb_cl != htb) {
                                        const float klum = gpu_luma(htr_cl, htg_cl, htb_cl);
                                        const float klum_cap = gpu_min(0.995f, max_tlum);
                                        if (klum > klum_cap && klum > 0.f) {
                                            const float sc = klum_cap / klum;
                                            htr_cl *= sc; htg_cl *= sc; htb_cl *= sc;
                                        }
                                        const float inv_k = 1.f / gpu_max(5e-3f, 1.f - gpu_luma(htr_cl, htg_cl, htb_cl));
                                        hr = htr_cl * inv_k;
                                        hg = htg_cl * inv_k;
                                        hb = htb_cl * inv_k;
                                        eff_bcap = (bcap < 2) ? bcap : 2;
                                    }
                                }
                            }
                        }
                        if (hist_ok) {
                            float cr_b = cr, cg_b = cg, cb_b = cb;
                            const float hl = (gpu_isfinite(hr) && gpu_isfinite(hg) && gpu_isfinite(hb))
                                ? gpu_max0(gpu_luma(hr, hg, hb)) : 0.f;
                            clamp_opaque_cur_3x3(hl, cr_b, cg_b, cb_b);
                            const float prev_n = gpu_max(1.f, -hp.history_len);
                            const float new_n = gpu_min(prev_n + 1.f, static_cast<float>(eff_bcap));
                            const float alpha = 1.f / new_n;
                            out.r = (1.f - alpha) * hr + alpha * cr_b;
                            out.g = (1.f - alpha) * hg + alpha * cg_b;
                            out.b = (1.f - alpha) * hb + alpha * cb_b;
                            const float olum = gpu_luma(out.r, out.g, out.b);
                            out.m1 = olum;
                            out.m2 = olum * olum;
                            out.history_len = -new_n;
                            ball_ok = true;
                        }
                    }
                }
            }
        }
        if (!ball_ok) {
            float cr_b = cr, cg_b = cg, cb_b = cb;
            clamp_opaque_cur_3x3(0.f, cr_b, cg_b, cb_b);
            const float clum_b = gpu_luma(cr_b, cg_b, cb_b);
            out.r = cr_b; out.g = cg_b; out.b = cb_b;
            out.m1 = clum_b; out.m2 = clum_b * clum_b;
            out.history_len = -1.f;
        }
    } else if ((rtag_i & 0x1Fu) != 0u && !skip_amort && mrings != nullptr &&
               prev_mesh_id != nullptr && prev_hist != nullptr) {
        const GpuMovingRingDesc& mr = mrings[(rtag_i & 0x1Fu) - 1u];
        const bool is_sil = ((rtag_i & 0x20u) != 0u);
        const float px = static_cast<float>(x) - mr.dx;
        const float py = static_cast<float>(y) - mr.dy;
        const int x0 = static_cast<int>(floorf(px));
        const int y0 = static_cast<int>(floorf(py));
        const float fx = px - static_cast<float>(x0);
        const float fy = py - static_cast<float>(y0);
        const float ws[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy),
                             (1.f - fx) * fy, fx * fy};
        const int ox[4] = {0, 1, 0, 1}, oy[4] = {0, 0, 1, 1};
        const float cur_r = is_sil
            ? hypotf((static_cast<float>(x) + 0.5f) - mr.cx,
                     (static_cast<float>(y) + 0.5f) - mr.cy_scr)
            : 0.f;
        float rr = 0.f, rg = 0.f, rb = 0.f, rm1 = 0.f, rm2 = 0.f, rlen = 0.f, wsum = 0.f;
        const acg_svgf::BallStampRect& prc = mr.prev_rc;
        if (prc.x0 <= prc.x1 && prc.y0 <= prc.y1) {
            for (int k = 0; k < 4; ++k) {
                const int sx = x0 + ox[k], sy = y0 + oy[k];
                if (sx < 0 || sx >= w || sy < 0 || sy >= h ||
                    sx < prc.x0 || sx > prc.x1 || sy < prc.y0 || sy > prc.y1) continue;
                const std::size_t si = static_cast<std::size_t>(sy) * sw + static_cast<std::size_t>(sx);
                if (prev_mesh_id[si] != 0) continue;
                const acg_svgf::HistoryPixel hp = prev_hist[si];
                const bool use_glass_sp4 = (use_sp4 && mr.is_glass != 0u);
                if (use_glass_sp4 ? (hp.history_len == 0.f) : !(hp.history_len > 0.f)) continue;
                if (!gpu_isfinite(hp.r) || !gpu_isfinite(hp.g) || !gpu_isfinite(hp.b) ||
                    !gpu_isfinite(hp.m1) || !gpu_isfinite(hp.m2) || !gpu_isfinite(hp.history_len)) continue;
                float wk = ws[k];
                if (is_sil) {
                    const float pr_d = hypotf((static_cast<float>(sx) + 0.5f) - mr.pcx,
                                              (static_cast<float>(sy) + 0.5f) - mr.pcy_scr);
                    const float dr_r = cur_r - pr_d;
                    wk *= gpu_fast_exp_neg(dr_r * dr_r * 4.f);
                }
                rr += wk * hp.r;
                rg += wk * hp.g;
                rb += wk * hp.b;
                rm1 += wk * hp.m1;
                rm2 += wk * hp.m2;
                rlen += wk * (use_glass_sp4 ? fabsf(hp.history_len) : hp.history_len);
                wsum += wk;
            }
        }
        if (wsum > 0.01f) {
            const float inv_w = 1.f / wsum;
            rr *= inv_w; rg *= inv_w; rb *= inv_w;
            rm1 *= inv_w; rm2 *= inv_w; rlen *= inv_w;
            const bool valid_ring = gpu_isfinite(rr) && gpu_isfinite(rg) && gpu_isfinite(rb) &&
                                    gpu_isfinite(rm1) && gpu_isfinite(rm2) &&
                                    gpu_isfinite(rlen) && (rlen >= 0.f);
            if (valid_ring) {
            float r_cap = (static_penumbra_mode >= 5)
                ? ((mr.spd <= 4.f) ? 6.f : ((mr.spd <= 12.f) ? 4.f : 2.5f))
                : 6.f;
            if (static_penumbra_mode >= 5) {
                float sr = 0.f, sg = 0.f, sb = 0.f;
                float s2r = 0.f, s2g = 0.f, s2b = 0.f, max_tlum = 0.f;
                int cnt = 0;
                const int y0_n = y > 0 ? y - 1 : 0;
                const int y1_n = y + 1 < h ? y + 1 : h - 1;
                const int x0_n = x > 0 ? x - 1 : 0;
                const int x1_n = x + 1 < w ? x + 1 : w - 1;
                for (int ny = y0_n; ny <= y1_n; ++ny) {
                    const std::size_t n_row = static_cast<std::size_t>(ny) * sw;
                    for (int nx = x0_n; nx <= x1_n; ++nx) {
                        const std::size_t ni = n_row + static_cast<std::size_t>(nx);
                        if (mesh_id[ni] != 0) continue;
                        const acg_svgf::AtrousColor v = irrad[ni];
                        if (!gpu_isfinite(v.r) || !gpu_isfinite(v.g) ||
                            !gpu_isfinite(v.b) || !gpu_isfinite(v.lum)) continue;
                        const float vl = gpu_max0(v.lum);
                        const float ts = 1.f / (1.f + vl);
                        const float tr = gpu_max0(v.r) * ts;
                        const float tg = gpu_max0(v.g) * ts;
                        const float tb = gpu_max0(v.b) * ts;
                        sr += tr; sg += tg; sb += tb;
                        s2r += tr * tr; s2g += tg * tg; s2b += tb * tb;
                        const float tlum = vl * ts;
                        if (tlum > max_tlum) max_tlum = tlum;
                        ++cnt;
                    }
                }
                if (cnt >= 3) {
                    const float inv_c = 1.f / static_cast<float>(cnt);
                    const float mr_ = sr * inv_c, mg_ = sg * inv_c, mb_ = sb * inv_c;
                    const float vr = sqrtf(gpu_max0(s2r * inv_c - mr_ * mr_));
                    const float vg = sqrtf(gpu_max0(s2g * inv_c - mg_ * mg_));
                    const float vb = sqrtf(gpu_max0(s2b * inv_c - mb_ * mb_));
                    constexpr float kRingGamma = 1.5f;
                    constexpr float kClipEps = 4.f * 1.1920929e-7f;
                    const float lo_r = gpu_max0(mr_ - kRingGamma * vr);
                    const float hi_r = gpu_max(lo_r, mr_ + kRingGamma * vr);
                    const float lo_g = gpu_max0(mg_ - kRingGamma * vg);
                    const float hi_g = gpu_max(lo_g, mg_ + kRingGamma * vg);
                    const float lo_b = gpu_max0(mb_ - kRingGamma * vb);
                    const float hi_b = gpu_max(lo_b, mb_ + kRingGamma * vb);
                    const float h_ts = 1.f / (1.f + gpu_max0(gpu_luma(rr, rg, rb)));
                    const float htr = gpu_max0(rr) * h_ts;
                    const float htg = gpu_max0(rg) * h_ts;
                    const float htb = gpu_max0(rb) * h_ts;
                    float cr_ = gpu_clamp(htr, lo_r, hi_r);
                    float cg_ = gpu_clamp(htg, lo_g, hi_g);
                    float cb_ = gpu_clamp(htb, lo_b, hi_b);
                    const float kl = gpu_luma(cr_, cg_, cb_);
                    const float kc = gpu_min(0.995f, max_tlum);
                    const bool color_clipped =
                        fabsf(cr_ - htr) > kClipEps ||
                        fabsf(cg_ - htg) > kClipEps ||
                        fabsf(cb_ - htb) > kClipEps;
                    const bool lum_clipped = (kl > kc + kClipEps);
                    if (color_clipped || lum_clipped) {
                        if (lum_clipped && kl > 0.f) {
                            const float sc = kc / kl;
                            cr_ *= sc; cg_ *= sc; cb_ *= sc;
                        }
                        const float inv_k = 1.f / gpu_max(5e-3f, 1.f - gpu_luma(cr_, cg_, cb_));
                        const float nr_c = cr_ * inv_k;
                        const float ng_c = cg_ * inv_k;
                        const float nb_c = cb_ * inv_k;
                        const float rlum = gpu_luma(nr_c, ng_c, nb_c);
                        if (gpu_isfinite(nr_c) && gpu_isfinite(ng_c) && gpu_isfinite(nb_c) && gpu_isfinite(rlum)) {
                            rr = nr_c; rg = ng_c; rb = nb_c;
                            rm1 = rlum;
                            rm2 = rlum * rlum;
                        }
                        r_cap = gpu_min(r_cap, 2.f);
                    }
                }
            }
            const float new_len = gpu_min(rlen + 1.f, r_cap);
            const float alpha = gpu_max(1.f / r_cap, 1.f / new_len);
            out.r = (1.f - alpha) * rr + alpha * cr;
            out.g = (1.f - alpha) * rg + alpha * cg;
            out.b = (1.f - alpha) * rb + alpha * cb;
            out.m1 = (1.f - alpha) * rm1 + alpha * clum;
            out.m2 = (1.f - alpha) * rm2 + alpha * clum * clum;
            out.history_len = new_len;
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
        if (skip_amort && !is_wake && !is_uncover) {
            out = {pr, pg, pb, pm1, pm2, plen};
            held_amort = true;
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
            float alpha_floor = 0.20f;
            float gamma_lo = 1.5f;
            float gamma_hi = 1.5f;
            const bool clamp_history = (mode >= 2);
            const bool wake_active = clamp_history && is_wake;
            const bool edge_pen_active = clamp_history && ((dis_flg & acg_svgf::kDisWakeEdgePen) != 0u);
            const bool split_felt_ind = gpu_is_direct_px(
                mid, geom[i].ny, direct_rgb, eff_direct_mid_mask, eff_direct_timber_top);
            if (wake_active) {
                if (split_felt_ind) {
                    // Direct shadow is already decoupled & reset; fast clamp-free decay tracks moving AO/caustics without zero-inflated clamp bias.
                    hist_cap = 2.f;
                    alpha_floor = 0.50f;
                } else {
                    const std::uint8_t dir = static_cast<std::uint8_t>(dis_flg & acg_svgf::kDisDirMask);
                    hist_cap = 4.f;
                    if (dir == acg_svgf::kDisLighten) {
                        gamma_lo = 0.25f;
                        gamma_hi = 1.5f;
                        alpha_floor = 0.50f;
                    } else if (dir == acg_svgf::kDisDarken) {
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
                    const float cr_cl = gpu_clamp(pr, mr - gamma_lo * vr, mr + gamma_hi * vr);
                    const float cg_cl = gpu_clamp(pg, mg - gamma_lo * vg, mg + gamma_hi * vg);
                    const float cb_cl = gpu_clamp(pb, mb - gamma_lo * vb, mb + gamma_hi * vb);
                    if (cr_cl != pr || cg_cl != pg || cb_cl != pb) {
                        pr = cr_cl; pg = cg_cl; pb = cb_cl;
                        const float plum = gpu_luma(pr, pg, pb);
                        pm1 = plum;
                        pm2 = plum * plum;
                        hist_cap = 4.f;
                    }
                }
            }
            const float new_len = (wake_active && !split_felt_ind)
                ? (gpu_min(plen, 3.f) + 1.f)
                : gpu_min(plen + 1.f, hist_cap);
            const float alpha = gpu_max(alpha_floor, 1.f / new_len);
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

    const float olum = gpu_luma(out.r, out.g, out.b);
    float ovar = gpu_max0(out.m2 - out.m1 * out.m1);
    if (rtag_i == 0u && valid_hist && is_static_safe) {
        const float vscale = gpu_min(1.f, gpu_max(s_var_floor, 1.f / gpu_max(1.f, out.history_len)));
        ovar *= vscale;
    }
    if (wake_ff_clamped) {
        const float var_cap = 0.04f * clum * clum + 1.e-4f;
        if (ovar > var_cap) ovar = var_cap;
        const float m2_cap = out.m1 * out.m1 + var_cap;
        if (out.m2 > m2_cap) out.m2 = m2_cap;
        flg = static_cast<std::uint8_t>(flg | 0x20u);
    }
    if (out.history_len < 4.f && mid >= 0 && mid != 29 && mid != 30 && !is_bypass) {
        flg = static_cast<std::uint8_t>(flg | 4u);
    }
    if (direct_rgb && direct_hist) {
        const acg_svgf::DirectHist* const dh_src = prev_direct_hist ? prev_direct_hist : direct_hist;
        if (gpu_is_direct_px(mid, geom[i].ny, direct_rgb, eff_direct_mid_mask, eff_direct_timber_top)) {
            if (held_amort) {
                if (dh_src != direct_hist) direct_hist[i] = dh_src[i];
            } else {
                float raw_dr = direct_rgb[3 * i + 0];
                float raw_dg = direct_rgb[3 * i + 1];
                float raw_db = direct_rgb[3 * i + 2];
                if (add_led_direct && led_direct != nullptr) {
                    raw_dr += led_direct[3 * i + 0];
                    raw_dg += led_direct[3 * i + 1];
                    raw_db += led_direct[3 * i + 2];
                }
                const float dr = (gpu_isfinite(raw_dr) && raw_dr > 0.f) ? raw_dr : 0.f;
                const float dg = (gpu_isfinite(raw_dg) && raw_dg > 0.f) ? raw_dg : 0.f;
                const float db = (gpu_isfinite(raw_db) && raw_db > 0.f) ? raw_db : 0.f;
                acg_svgf::DirectHist dh = dh_src[i];
                if (is_glass) {
                    if (glass_halo_acc &&
                        ((dis_flg & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)) == 0u) &&
                        dh.len > 0.f) {
                        const float dlen = gpu_min(dh.len + 1.f, static_cast<float>(glass_halo_gcap));
                        const float da = 1.f / dlen;
                        dh.r = (1.f - da) * dh.r + da * dr;
                        dh.g = (1.f - da) * dh.g + da * dg;
                        dh.b = (1.f - da) * dh.b + da * db;
                        dh.len = dlen;
                    } else {
                        dh = {dr, dg, db, 1.f};
                    }
                } else {
                    const bool d_reset = !valid_hist ||
                        ((dis_flg & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeEdgePen)) != 0u);
                    const bool dsplit_wake_ok = (disocclude != nullptr && disocclude_has_wake);
                    if (d_reset || !(dh.len > 0.f)) {
                        dh = {dr, dg, db, 1.f};
                    } else if ((static_safe && static_safe[i] != 0u) || (mid == 0 && dsplit_wake_ok)) {
                        const float dlen = gpu_min(dh.len + 1.f, s_hist_cap);
                        const float da = gpu_max(s_alpha_min, 1.f / dlen);
                        dh.r = (1.f - da) * dh.r + da * dr;
                        dh.g = (1.f - da) * dh.g + da * dg;
                        dh.b = (1.f - da) * dh.b + da * db;
                        dh.len = dlen;
                    } else {
                        const float dlen = gpu_min(dh.len + 1.f, 8.f);
                        const float da = gpu_max(0.20f, 1.f / dlen);
                        dh.r = (1.f - da) * dh.r + da * dr;
                        dh.g = (1.f - da) * dh.g + da * dg;
                        dh.b = (1.f - da) * dh.b + da * db;
                        dh.len = dlen;
                    }
                }
                direct_hist[i] = dh;
            }
        } else if (is_ball_spec_split_px) {
            const int slot = mid - 100;
            const int bcap = (slot >= 0 && slot < 16 && ball_temporal_cap && ball_temporal_cap[slot] > 1)
                ? ball_temporal_cap[slot] : 1;
            const float bdx = (slot >= 0 && slot < 16 && ball_dx) ? ball_dx[slot] : 0.f;
            const float bdy = (slot >= 0 && slot < 16 && ball_dy) ? ball_dy[slot] : 0.f;
            const float bspd = (gpu_isfinite(bdx) && gpu_isfinite(bdy)) ? hypotf(bdx, bdy) : 1e9f;
            const bool any_other_mv = (slot >= 0 && slot < 16) &&
                (((any_other_ball_moving_mask >> slot) & 1u) != 0u);
            direct_hist[i] = gpu_reproject_ball_spec_v8(
                x, y, w, h, i, mid, gz, bdx, bdy, bspd, bcap, any_other_mv, has_prev,
                direct_rgb, geom, mesh_id, prev_geom, prev_mesh_id,
                (prev_direct_hist && prev_direct_hist != direct_hist) ? prev_direct_hist : nullptr);
        } else {
            direct_hist[i] = {0.f, 0.f, 0.f, 0.f};
        }
    }
    if (adaptive_levels > 0 && mid >= 0 && mid < 29 && !is_glass) {
        std::uint32_t eff_lvl1_mask = gpu_adaptive_lvl1_mask(adaptive_levels, adaptive_lvl1_mask);
        std::uint32_t eff_lvl0_mask = adaptive_lvl0_mask;
        if (eff_ds_mode >= 3) {
            eff_lvl0_mask &= ~eff_direct_mid_mask;
            eff_lvl1_mask &= ~eff_direct_mid_mask;
        } else if (eff_ds_mode >= 1) {
            eff_lvl0_mask &= ~1u;
            if (eff_ds_mode >= 2) eff_lvl1_mask &= ~1u;
        }
        const std::uint8_t ss = static_safe ? static_safe[i] : static_cast<std::uint8_t>(0u);
        const bool allow_adapt = (!static_safe || ss != 2u);
        constexpr int kTimberMid = 1 + static_cast<int>(acg_scene_detail::Timber);
        constexpr int kFloorMid = 1 + static_cast<int>(acg_scene_detail::Floor);
        const bool vgated_mesh =
            (adaptive_levels >= 3 && mid == kTimberMid) ||
            (adaptive_levels >= 4 && adaptive_levels < 6 && mid == kFloorMid);
        const float lum2_eps = fmaf(olum, olum, 1.e-4f);
        const bool flat_ss1 = (!static_safe || ss == 1u) && (geom[i].ny > 0.99f);
        const bool vgated_ok = !vgated_mesh ||
            (flat_ss1 && ((mid == kFloorMid)
                ? (olum > 0.06f && ovar <= 0.10f * lum2_eps)
                : (ovar <= 0.02f * lum2_eps)));
        std::uint8_t af = 0u;
        if (allow_adapt && vgated_ok && (((eff_lvl1_mask >> mid) & 1u) != 0u) && out.history_len >= 8.f) af |= 0x10u;
        if (adaptive_levels >= 5 && static_safe && ss == 2u && mid == 0 &&
            (((eff_lvl1_mask >> 0) & 1u) != 0u) &&
            out.history_len >= 8.f && ovar <= 0.05f * lum2_eps) af |= 0x10u;
        if (allow_adapt && adaptive_levels >= 2 && (((eff_lvl0_mask >> mid) & 1u) != 0u) &&
            out.history_len >= 12.f && !is_wake) af |= 0x90u;
        if ((rtag_i & 0x1Fu) != 0u && out.history_len >= 1.f) af |= 0x10u;
        flg = static_cast<std::uint8_t>(flg | af);
    }
    flags[i] = flg;
    next_hist[i] = out;
    pack_gpu_color(ping_col + i, out.r, out.g, out.b, olum);
    ping_var[i] = ovar;
}

// ---- Pass 2B: Wake/uncover 5-tap cross-bilateral filter on fresh Felt DirectHist (sp=3|4) ----

ACG_HD inline void gpu_svgf_wake_dir_bilat_pixel(
    int x, int y, int w, int h,
    const acg_svgf::DirectHist* src_dhist,
    acg_svgf::DirectHist* dst_dhist,
    const std::int16_t* mesh_id,
    const std::uint8_t* flags,
    const std::uint8_t* disocclude,
    std::uint8_t dw_mask,
    int static_penumbra_mode = 0,
    bool has_prev = true,
    const acg_svgf::AtrousGeom* geom = nullptr,
    std::uint8_t direct_timber_top_only = 1u) {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const acg_svgf::DirectHist c = src_dhist[i];
    const std::int16_t cmid = mesh_id[i];
    const bool is_g = ((flags[i] & 2u) != 0u);
    const bool use_sp4 = (static_penumbra_mode >= 4);
    const bool use_wake_taper = use_sp4 && has_prev;
    const bool is_glass_felt = use_wake_taper && (cmid == 0) && is_g && (c.len > 0.f && c.len <= 1.5f);
    const float timber_ny_min = (direct_timber_top_only >= 2u) ? 0.5f : 0.99f;
    const bool dw_surf = (cmid == 0) ||
        (!is_g && cmid == 12 &&
            (use_wake_taper || ((disocclude[i] & (acg_svgf::kDisWakeMask | acg_svgf::kDisWakeEdgePen)) != 0u))) ||
        (use_wake_taper && !is_g && cmid == 2 && geom != nullptr && geom[i].ny > timber_ny_min);
    const bool is_wake_felt = dw_surf && !is_g &&
        (use_wake_taper ? (c.len > 0.f && c.len <= 2.5f)
                        : (((disocclude[i] & (dw_mask | acg_svgf::kDisWakeEdgePen)) != 0u) && (c.len > 0.f && c.len <= 1.5f)));
    if ((!is_wake_felt && !is_glass_felt) ||
        !gpu_isfinite(c.r) || !gpu_isfinite(c.g) || !gpu_isfinite(c.b)) {
        dst_dhist[i] = c;
        return;
    }
    const float cl = gpu_luma(c.r, c.g, c.b);
    if (!gpu_isfinite(cl)) {
        dst_dhist[i] = c;
        return;
    }
    float sr = 0.5f * c.r, sg = 0.5f * c.g, sb = 0.5f * c.b, wsum = 0.5f;
    if (use_wake_taper) {
        // Wave-18 scale-invariant 3x3 cross-bilateral on fresh DirectHist (len <= 2.5):
        // preserves dark shadow transitions while smoothing bright LED-adjacent MC grain.
        const float sig = gpu_max(0.08f, 0.13f * gpu_max0(cl));
        const float inv_2sig2 = 0.5f / (sig * sig);
        const float card_w = (c.len <= 1.5f) ? 0.20f : 0.08f;
        const int y0 = y > 0 ? y - 1 : 0;
        const int y1 = y + 1 < h ? y + 1 : h - 1;
        const int x0 = x > 0 ? x - 1 : 0;
        const int x1 = x + 1 < w ? x + 1 : w - 1;
        for (int ny = y0; ny <= y1; ++ny) {
            const std::size_t row = static_cast<std::size_t>(ny) * sw;
            const int ady = gpu_iabs(ny - y);
            for (int nx = x0; nx <= x1; ++nx) {
                const int adx = gpu_iabs(nx - x);
                if (adx == 0 && ady == 0) continue;
                const std::size_t ni = row + static_cast<std::size_t>(nx);
                if (mesh_id[ni] != cmid) continue;
                if (cmid == 2 && geom != nullptr) {
                    if (!(geom[ni].ny > timber_ny_min)) continue;
                    if (direct_timber_top_only >= 2u) {
                        const float nd = geom[i].nx * geom[ni].nx + geom[i].ny * geom[ni].ny + geom[i].nz * geom[ni].nz;
                        if (!(nd > 0.95f)) continue;
                    }
                }
                const acg_svgf::DirectHist nb = src_dhist[ni];
                if (!(nb.len > 0.f) || !gpu_isfinite(nb.r) || !gpu_isfinite(nb.g) || !gpu_isfinite(nb.b)) continue;
                const float nl = gpu_luma(nb.r, nb.g, nb.b);
                if (!gpu_isfinite(nl)) continue;
                const float dl = nl - cl;
                const float expo = dl * dl * inv_2sig2;
                if (expo >= 16.f) continue;
                const float base_w = (adx + ady == 1) ? card_w : (0.5f * card_w);
                const float wt = base_w * gpu_fast_exp_neg(expo);
                sr += wt * nb.r;
                sg += wt * nb.g;
                sb += wt * nb.b;
                wsum += wt;
            }
        }
    } else {
        constexpr float inv_2sig2 = 1.f / (2.f * 0.08f * 0.08f);
        constexpr int ox[4] = {-1, 1, 0, 0};
        constexpr int oy[4] = {0, 0, -1, 1};
        for (int t = 0; t < 4; ++t) {
            const int nx = x + ox[t];
            const int ny = y + oy[t];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            const std::size_t ni = static_cast<std::size_t>(ny) * sw + static_cast<std::size_t>(nx);
            if (mesh_id[ni] != cmid || (!use_sp4 && !is_glass_felt && (flags[ni] & 2u) != 0u)) continue;
            const acg_svgf::DirectHist nb = src_dhist[ni];
            if (!(nb.len > 0.f) || !gpu_isfinite(nb.r) || !gpu_isfinite(nb.g) || !gpu_isfinite(nb.b)) continue;
            const float nl = gpu_luma(nb.r, nb.g, nb.b);
            if (!gpu_isfinite(nl)) continue;
            const float dl = nl - cl;
            const float expo = dl * dl * inv_2sig2;
            if (expo >= 16.f) continue;
            const float wt = 0.25f * gpu_fast_exp_neg(expo);
            sr += wt * nb.r;
            sg += wt * nb.g;
            sb += wt * nb.b;
            wsum += wt;
        }
    }
    const float inv_w = 1.f / wsum;
    dst_dhist[i] = {sr * inv_w, sg * inv_w, sb * inv_w, c.len};
}

// ---- Pass 4 pre-L2: Wake-safe L2 skip flag update (ACG_SVGF_DIRECT_SPLIT=4) ----

ACG_HD inline void gpu_svgf_ds4_l2_flags_pixel(
    int x, int y, int w,
    const std::int16_t* mesh_id,
    const std::uint8_t* static_safe,
    const std::uint8_t* ring_tag,
    bool ring_active,
    bool clear_other,
    std::uint8_t* flags) {
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x);
    const std::int16_t m = mesh_id[idx];
    std::uint8_t flg = flags[idx];
    if (m >= 0 && m < 29 && (flg & 2u) == 0u) {
        if (static_safe[idx] == 0u || (ring_active && ring_tag != nullptr && (ring_tag[idx] & 0x1Fu) != 0u)) {
            flg = static_cast<std::uint8_t>(flg | 0x10u);
        } else if (clear_other) {
            flg = static_cast<std::uint8_t>(flg & static_cast<std::uint8_t>(~0x10u));
        }
    } else if (clear_other) {
        flg = static_cast<std::uint8_t>(flg & static_cast<std::uint8_t>(~0x10u));
    }
    flags[idx] = flg;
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
    float* ping_var,
    const std::uint8_t* ring_tag = nullptr,
    std::uint8_t short_hist_guard = 0u) {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const std::uint8_t flg = flags[i];
    if ((flg & 4u) == 0u) return;

    const acg_svgf::HistoryPixel cur = next_hist[i];
    const std::int16_t mid = mesh_id[i];
    if (mid == 29 || mid == 30) return;
    const acg_svgf::AtrousGeom g = geom[i];
    const float inv_z_tol = 1.f / gpu_max(0.02f, 3.0f * grad_z[i]);
    const bool guard_felt = (short_hist_guard != 0u) && (mid == 0);
    auto is_ball_sil_4 = [&](int px, int py, std::size_t pi) -> bool {
        if (ring_tag != nullptr && (ring_tag[pi] & 0x20u) != 0u) return true;
        return (px > 0 && mesh_id[pi - 1u] >= 100) ||
               (px + 1 < w && mesh_id[pi + 1u] >= 100) ||
               (py > 0 && mesh_id[pi - sw] >= 100) ||
               (py + 1 < h && mesh_id[pi + sw] >= 100);
    };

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
            if (guard_felt && !(nx == x && ny == y) && is_ball_sil_4(nx, ny, ni)) continue;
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
        const float var = gpu_max0(m2 * inv - mean1 * mean1);
        const float new_var = var * (4.f / gpu_max(1.f, cur.history_len));
        ping_var[i] = ((flg & 0x20u) != 0u) ? gpu_min(ping_var[i], new_var) : new_var;
        if (!guard_felt) {
            const float rr = sr * inv, rg = sg * inv, rb = sb * inv;
            pack_gpu_color(ping_col + i, rr, rg, rb, gpu_luma(rr, rg, rb));
        }
    }
}

// ---- Pass 4a: 3x3 Gaussian variance pre-filter -> separable inverse luminance weight inv_phi_l ----

ACG_HD inline void gpu_svgf_smooth_var_pixel(
    int x, int y, int w, int h,
    const float* src_var,
    const std::int16_t* mesh_id,
    const std::uint8_t* flags,
    float* smooth_var,
    int ball_temporal = 0,
    std::uint8_t skip_mask = 0u,
    int tighten_timber_l0 = 0) {
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t i = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const std::uint8_t flg = flags[i];
    if (skip_mask && (flg & skip_mask) != 0u) return;
    float sv = 0.f;
    std::int16_t mid = -1;
    if ((flg & 8u) != 0u) {
        const float* const v0 = src_var + i - sw;
        const float* const v1 = src_var + i;
        const float* const v2 = src_var + i + sw;
        sv = 0.25f * v1[0] +
             0.125f * (v0[0] + v1[-1] + v1[1] + v2[0]) +
             0.0625f * (v0[-1] + v0[1] + v2[-1] + v2[1]);
        if (tighten_timber_l0 && (flg & 0x10u) != 0u) {
            mid = mesh_id[i];
        }
    } else {
        mid = mesh_id[i];
        if (mid < 0 || mid == 29 || mid == 30 || (flg & 2u) != 0u || (ball_temporal && mid >= 100)) {
            smooth_var[i] = 0.f;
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
        sv = (vw > 0.f) ? (fv / vw) : src_var[i];
    }
    const float sigma_l = 4.0f * sqrtf(gpu_max0(sv)) + 1.e-4f;
    float inv_l = ((flg & 1u) ? 1.f : 2.f) / sigma_l;
    if (tighten_timber_l0 && (flg & 0x10u) != 0u &&
        (mid == (1 + static_cast<int>(acg_scene_detail::Timber)) ||
         (tighten_timber_l0 >= 2 && mid == 0))) {
        inv_l *= 2.0f;
    }
    smooth_var[i] = inv_l;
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

    // Strict miss, emissive EdgeLamp/Halo, glass, and ball_temporal opaque-ball bypass.
    if (mid < 0 || mid == 29 || mid == 30 || (flg & 2u) != 0u || (ball_temporal && mid >= 100)) {
        dst_col[i] = src_col[i];
        if constexpr (WriteVar) dst_var[i] = src_var[i];
        return;
    }

    const acg_svgf::AtrousColor cc = unpack_gpu_color(src_col[i]);
    const float inv_phi_l = smooth_var[i];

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

// ---- Surgical read-only 3x3 moving-glass Karis micro-filter (ball_reproj >= 4 && glass_temporal) ----

ACG_HD inline void gpu_eval_ball_glass_micro_filter(
    int x, int y, int w, int h, std::size_t i, std::int16_t mid,
    const acg_svgf::HistoryPixel* nhist,
    const acg_svgf::AtrousGeom* geoms,
    const std::int16_t* mids,
    const std::uint8_t* flgs,
    float& out_r, float& out_g, float& out_b) {
    const acg_svgf::HistoryPixel nh = nhist[i];
    out_r = nh.r; out_g = nh.g; out_b = nh.b;
    if (!acg_scene_detail::is_glass_mesh_id(mid)) return;
    const float hlen = -nh.history_len;
    if (!(hlen > 0.f && hlen <= 2.5f)) return;
    if (!gpu_isfinite(nh.r) || !gpu_isfinite(nh.g) || !gpu_isfinite(nh.b)) return;
    const acg_svgf::AtrousGeom g = geoms[i];
    float cr = nh.r, cg = nh.g, cb = nh.b;
    float clum = gpu_max0(gpu_luma(cr, cg, cb));
    const int y0 = y > 0 ? y - 1 : 0;
    const int y1 = y + 1 < h ? y + 1 : h - 1;
    const int x0 = x > 0 ? x - 1 : 0;
    const int x1 = x + 1 < w ? x + 1 : w - 1;
    const std::size_t sw = static_cast<std::size_t>(w);
    const float cts = 1.f / (1.f + clum);
    const float ctr = gpu_max0(cr) * cts;
    const float ctg = gpu_max0(cg) * cts;
    const float ctb = gpu_max0(cb) * cts;
    const float sig_eff = (hlen <= 1.5f) ? 0.060f : 0.040f;
    const float inv_2s2 = 0.5f / (sig_eff * sig_eff);
    float sr = cr, sg = cg, sb = cb, wsum = 1.f;
    for (int ny = y0; ny <= y1; ++ny) {
        const std::size_t row = static_cast<std::size_t>(ny) * sw;
        const int dy = gpu_iabs(ny - y);
        for (int nx = x0; nx <= x1; ++nx) {
            const int dx = gpu_iabs(nx - x);
            if (dx == 0 && dy == 0) continue;
            const std::size_t ni = row + static_cast<std::size_t>(nx);
            if (mids[ni] != mid || (flgs[ni] & 2u) == 0u) continue;
            const acg_svgf::AtrousGeom ng = geoms[ni];
            const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
            if (!(ndot >= 0.95f)) continue;
            const acg_svgf::HistoryPixel nnh = nhist[ni];
            if (!gpu_isfinite(nnh.r) || !gpu_isfinite(nnh.g) || !gpu_isfinite(nnh.b)) continue;
            const float nlum = gpu_max0(gpu_luma(nnh.r, nnh.g, nnh.b));
            const float nts = 1.f / (1.f + nlum);
            const float ntr = gpu_max0(nnh.r) * nts;
            const float ntg = gpu_max0(nnh.g) * nts;
            const float ntb = gpu_max0(nnh.b) * nts;
            const float dr = ntr - ctr, dg = ntg - ctg, db = ntb - ctb;
            const float expo = (dr * dr + dg * dg + db * db) * inv_2s2;
            if (!(expo < 12.f)) continue;
            const float ws = (dx + dy == 1) ? 0.5f : 0.25f;
            const float wt = ws * gpu_pow128(ndot) * gpu_fast_exp_neg(expo);
            sr += wt * nnh.r; sg += wt * nnh.g; sb += wt * nnh.b;
            wsum += wt;
        }
    }
    const float inv_w = 1.f / wsum;
    out_r = sr * inv_w; out_g = sg * inv_w; out_b = sb * inv_w;
}

// ---- Surgical read-only 3x3 opaque-ball albedo-demodulated micro-filter (ball_reproj >= 5 && ball_temporal) ----

ACG_HD inline float gpu_safe_ball_albedo(float a) {
    return (gpu_isfinite(a) && a >= 0.f) ? gpu_max(a, 0.08f) : 1.f;
}

ACG_HD inline void gpu_eval_ball_opaque_micro_filter(
    int x, int y, int w, int h, std::size_t i, std::int16_t mid,
    const acg_svgf::HistoryPixel* nhist,
    const acg_svgf::AtrousGeom* geoms,
    const std::int16_t* mids,
    const std::uint8_t* flgs,
    const acg_svgf::GBufferPixel* gbuf,
    const float* ball_micro_scale,
    float& out_r, float& out_g, float& out_b,
    int ball_reproj = 5) {
    const acg_svgf::HistoryPixel nh = nhist[i];
    out_r = nh.r; out_g = nh.g; out_b = nh.b;
    if (mid < 100 || mid >= 116 || !gbuf) return;
    const int slot = mid - 100;
    const float slot_scale = ball_micro_scale ? ball_micro_scale[slot] : 1.f;
    if (!(slot_scale > 0.f)) return;
    const acg_svgf::GBufferPixel gb = gbuf[i];
    const bool already_demod = (gb.demodulate != 0u);
    (void)ball_reproj;
    const float max_hlen = 8.f;
    const float hlen = -nh.history_len;
    if (!(hlen > 0.f && hlen < max_hlen)) return;
    if (!gpu_isfinite(nh.r) || !gpu_isfinite(nh.g) || !gpu_isfinite(nh.b)) return;
    const float taper = (hlen <= 2.f) ? 1.f : gpu_clamp((8.f - hlen) * (1.f / 6.f), 0.f, 1.f);
    if (!(taper > 0.01f)) return;
    const acg_svgf::AtrousGeom g = geoms[i];
    const float ar = already_demod ? 1.f : gpu_safe_ball_albedo(gb.ar);
    const float ag = already_demod ? 1.f : gpu_safe_ball_albedo(gb.ag);
    const float ab = already_demod ? 1.f : gpu_safe_ball_albedo(gb.ab);
    const float cir = nh.r / ar, cig = nh.g / ag, cib = nh.b / ab;
    if (!gpu_isfinite(cir) || !gpu_isfinite(cig) || !gpu_isfinite(cib)) return;
    const float clum = gpu_max0(gpu_luma(cir, cig, cib));
    const float raw_lum = already_demod
        ? gpu_max0(gpu_luma(nh.r * gb.ar, nh.g * gb.ag, nh.b * gb.ab))
        : gpu_max0(gpu_luma(nh.r, nh.g, nh.b));
    const float cts = 1.f / (1.f + clum);
    const float ctr = gpu_max0(cir) * cts;
    const float ctg = gpu_max0(cig) * cts;
    const float ctb = gpu_max0(cib) * cts;
    const float sig_base = 0.22f;
    const float sig_eff = sig_base * slot_scale * (0.65f + 0.35f * taper);
    const float inv_2s2 = 0.5f / gpu_max(1e-5f, sig_eff * sig_eff);
    float sr = cir, sg = cig, sb = cib, wsum = 1.f;
    const int y0 = y > 0 ? y - 1 : 0;
    const int y1 = y + 1 < h ? y + 1 : h - 1;
    const int x0 = x > 0 ? x - 1 : 0;
    const int x1 = x + 1 < w ? x + 1 : w - 1;
    const std::size_t sw = static_cast<std::size_t>(w);
    for (int ny = y0; ny <= y1; ++ny) {
        const std::size_t row = static_cast<std::size_t>(ny) * sw;
        const int dy = gpu_iabs(ny - y);
        for (int nx = x0; nx <= x1; ++nx) {
            const int dx = gpu_iabs(nx - x);
            if (dx == 0 && dy == 0) continue;
            const std::size_t ni = row + static_cast<std::size_t>(nx);
            if (mids[ni] != mid || (flgs[ni] & 2u) != 0u) continue;
            const acg_svgf::AtrousGeom ng = geoms[ni];
            const float ndot = g.nx * ng.nx + g.ny * ng.ny + g.nz * ng.nz;
            if (!(ndot >= 0.90f)) continue;
            const acg_svgf::HistoryPixel nnh = nhist[ni];
            if (!gpu_isfinite(nnh.r) || !gpu_isfinite(nnh.g) || !gpu_isfinite(nnh.b)) continue;
            const acg_svgf::GBufferPixel ngb = gbuf[ni];
            const bool n_demod = (ngb.demodulate != 0u);
            const float nar = n_demod ? 1.f : gpu_safe_ball_albedo(ngb.ar);
            const float nag = n_demod ? 1.f : gpu_safe_ball_albedo(ngb.ag);
            const float nab = n_demod ? 1.f : gpu_safe_ball_albedo(ngb.ab);
            const float nir = nnh.r / nar, nig = nnh.g / nag, nib = nnh.b / nab;
            if (!gpu_isfinite(nir) || !gpu_isfinite(nig) || !gpu_isfinite(nib)) continue;
            const float nlum = gpu_max0(gpu_luma(nir, nig, nib));
            const float nts = 1.f / (1.f + nlum);
            const float ntr = gpu_max0(nir) * nts;
            const float ntg = gpu_max0(nig) * nts;
            const float ntb = gpu_max0(nib) * nts;
            const float dr = ntr - ctr, dg = ntg - ctg, db = ntb - ctb;
            const float n_raw_lum = n_demod
                ? gpu_max0(gpu_luma(nnh.r * ngb.ar, nnh.g * ngb.ag, nnh.b * ngb.ab))
                : gpu_max0(gpu_luma(nnh.r, nnh.g, nnh.b));
            const float hi_l = gpu_max(raw_lum, n_raw_lum);
            const float hi_sc = (hi_l > 0.75f) ? gpu_min(16.f, 1.f + 0.5f * (hi_l - 0.75f)) : 1.f;
            const float expo = (dr * dr + dg * dg + db * db) * inv_2s2 * (hi_sc * hi_sc);
            if (!(expo < 12.f)) continue;
            const float ws = ((dx + dy == 1) ? 0.5f : 0.25f) * taper;
            const float wt = ws * gpu_pow128(ndot) * gpu_fast_exp_neg(expo);
            sr += wt * nir; sg += wt * nig; sb += wt * nib;
            wsum += wt;
        }
    }
    if (wsum <= 1.f) return;
    const float inv_w = 1.f / wsum;
    const float rr = (sr * inv_w) * ar;
    const float rg = (sg * inv_w) * ag;
    const float rb = (sb * inv_w) * ab;
    if (gpu_isfinite(rr) && gpu_isfinite(rg) && gpu_isfinite(rb)) {
        out_r = rr; out_g = rg; out_b = rb;
    }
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
    int ball_temporal = 0,
    const std::uint8_t* disocclude = nullptr,
    const acg_svgf::DirectHist* direct_hist = nullptr,
    std::uint32_t direct_mid_mask = 1u,
    std::uint8_t direct_timber_top_only = 0u,
    bool use_ring_no_l0_wb = false,
    const std::uint8_t* ring_tag = nullptr,
    const float* additive_rgb = nullptr) {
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
        if (gpu_is_direct_px(mid, gb.ny, direct_hist, direct_mid_mask, direct_timber_top_only)) {
            const acg_svgf::DirectHist d = direct_hist[i];
            out_r += d.r;
            out_g += d.g;
            out_b += d.b;
        }
        if (additive_rgb) {
            out_r += additive_rgb[3 * i + 0];
            out_g += additive_rgb[3 * i + 1];
            out_b += additive_rgb[3 * i + 2];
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
        const bool eff_static_safe = (static_safe != nullptr && static_safe[i] != 0u &&
            (!disocclude || (disocclude[i] & (acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)) == 0u));
        if (mid == 29 || mid == 30 ||
            (glass_temporal && (flg & 2u) != 0u) ||
            (ball_temporal && mid >= 100 && (flg & 2u) == 0u)) {
            // Keep exact FP32 temporal EMA written in Pass 2 without FP16 round-trip.
        } else if (use_ring_no_l0_wb && ring_tag != nullptr && mid == 0 && (flg & 2u) == 0u &&
                   (ring_tag[i] & 0x1Fu) != 0u) {
            // Keep Pass-2 co-moving indirect EMA on moving-ball Felt ring (no recursive L0 blur).
        } else if (!eff_static_safe || mid < 0 || mid >= 100 || (flg & 2u) != 0u) {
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
    std::uint8_t skip_mask = 0u,
    const std::uint8_t* disocclude = nullptr,
    int ball_reproj = 0,
    const acg_svgf::DirectHist* direct_hist = nullptr,
    std::uint32_t direct_mid_mask = 1u,
    std::uint8_t direct_timber_top_only = 0u,
    bool use_ring_no_l0_wb = false,
    const std::uint8_t* ring_tag = nullptr,
    const float* ball_micro_scale = nullptr,
    const float* additive_rgb = nullptr) {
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
    if (skip_mask && (flg & skip_mask) != 0u && mid != 29 && mid != 30) {
        if constexpr (FuseRemod) {
            const acg_svgf::AtrousColor cc = unpack_gpu_color(dst_col ? dst_col[i] : h_col[i]);
            detail::store_atrous_v_pixel<true, UseFp16>(
                i, mid, flg, cc.r, cc.g, cc.b, dst_col,
                false, static_safe, next_hist, linear_rgb, gbuf, out_rgb8,
                glass_temporal, ball_temporal, disocclude, direct_hist,
                direct_mid_mask, direct_timber_top_only,
                use_ring_no_l0_wb, ring_tag, additive_rgb);
        }
        return;
    }

    // Strict miss, emissive EdgeLamp/Halo, glass, and ball_temporal opaque-ball bypass.
    if (mid < 0 || mid == 29 || mid == 30 || (flg & 2u) != 0u || (ball_temporal && mid >= 100)) {
        if constexpr (FuseRemod) {
            if (next_hist && (mid == 29 || mid == 30 ||
                              (glass_temporal && (flg & 2u) != 0u) ||
                              (ball_temporal && mid >= 100 && (flg & 2u) == 0u))) {
                float out_r = 0.f, out_g = 0.f, out_b = 0.f;
                if (ball_reproj >= 4 && glass_temporal && (flg & 2u) != 0u &&
                    acg_scene_detail::is_glass_mesh_id(mid) && geom != nullptr) {
                    gpu_eval_ball_glass_micro_filter(
                        x, y, w, h, i, mid, next_hist, geom, mesh_id, flags, out_r, out_g, out_b);
                } else if (ball_reproj >= 5 && ball_temporal && (flg & 2u) == 0u &&
                           mid >= 100 && geom != nullptr) {
                    gpu_eval_ball_opaque_micro_filter(
                        x, y, w, h, i, mid, next_hist, geom, mesh_id, flags, gbuf, ball_micro_scale,
                        out_r, out_g, out_b, ball_reproj);
                } else {
                    const acg_svgf::HistoryPixel nh = next_hist[i];
                    out_r = nh.r; out_g = nh.g; out_b = nh.b;
                }
                const acg_svgf::GBufferPixel gb = gbuf[i];
                if (gb.demodulate) {
                    out_r *= gb.ar;
                    out_g *= gb.ag;
                    out_b *= gb.ab;
                }
                const bool add_ball_spec = (ball_reproj == 8) && (ball_temporal != 0) &&
                    (direct_hist != nullptr) && (mid >= 100) && ((flg & 2u) == 0u) && (gb.demodulate != 0u);
                if (add_ball_spec ||
                    gpu_is_direct_px(mid, gb.ny, direct_hist, direct_mid_mask, direct_timber_top_only)) {
                    const acg_svgf::DirectHist d = direct_hist[i];
                    out_r += d.r;
                    out_g += d.g;
                    out_b += d.b;
                }
                if (additive_rgb) {
                    out_r += additive_rgb[3 * i + 0];
                    out_g += additive_rgb[3 * i + 1];
                    out_b += additive_rgb[3 * i + 2];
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
            glass_temporal, ball_temporal, disocclude, direct_hist,
            direct_mid_mask, direct_timber_top_only,
            use_ring_no_l0_wb, ring_tag, additive_rgb);
        if constexpr (WriteVar) dst_var[i] = h_var[i];
        return;
    }

    const acg_svgf::AtrousColor cc = unpack_gpu_color(h_col[i]);
    const float inv_phi_l = smooth_var[i];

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
        glass_temporal, ball_temporal, disocclude, direct_hist,
        direct_mid_mask, direct_timber_top_only,
        use_ring_no_l0_wb, ring_tag, additive_rgb);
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
    int ball_temporal = 0,
    int h = 0,
    const acg_svgf::AtrousGeom* geom = nullptr,
    int ball_reproj = 0,
    const acg_svgf::DirectHist* direct_hist = nullptr,
    std::uint32_t direct_mid_mask = 1u,
    std::uint8_t direct_timber_top_only = 0u,
    const float* ball_micro_scale = nullptr,
    const float* additive_rgb = nullptr) {
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                          static_cast<std::size_t>(x);
    const acg_svgf::GBufferPixel gb = gbuf[i];
    if (next_hist && mesh_id && flags) {
        const std::uint8_t flg = flags[i];
        const std::int16_t cmid = mesh_id[i];
        if (cmid == 29 || cmid == 30 ||
            (glass_temporal && (flg & 2u) != 0u) ||
            (ball_temporal && cmid >= 100 && (flg & 2u) == 0u)) {
            float out_r = 0.f, out_g = 0.f, out_b = 0.f;
            if (ball_reproj >= 4 && glass_temporal && (flg & 2u) != 0u &&
                acg_scene_detail::is_glass_mesh_id(cmid) && geom != nullptr && h > 0) {
                gpu_eval_ball_glass_micro_filter(
                    x, y, w, h, i, cmid, next_hist, geom, mesh_id, flags, out_r, out_g, out_b);
            } else if (ball_reproj >= 5 && ball_temporal && (flg & 2u) == 0u &&
                       cmid >= 100 && geom != nullptr && h > 0) {
                gpu_eval_ball_opaque_micro_filter(
                    x, y, w, h, i, cmid, next_hist, geom, mesh_id, flags, gbuf, ball_micro_scale,
                    out_r, out_g, out_b, ball_reproj);
            } else {
                const acg_svgf::HistoryPixel nh = next_hist[i];
                out_r = nh.r; out_g = nh.g; out_b = nh.b;
            }
            if (gb.demodulate) {
                out_r *= gb.ar;
                out_g *= gb.ag;
                out_b *= gb.ab;
            }
            const bool add_ball_spec = (ball_reproj == 8) && (ball_temporal != 0) &&
                (direct_hist != nullptr) && (cmid >= 100) && ((flg & 2u) == 0u) && (gb.demodulate != 0u);
            if (add_ball_spec ||
                gpu_is_direct_px(cmid, gb.ny, direct_hist, direct_mid_mask, direct_timber_top_only)) {
                const acg_svgf::DirectHist d = direct_hist[i];
                out_r += d.r;
                out_g += d.g;
                out_b += d.b;
            }
            if (additive_rgb) {
                out_r += additive_rgb[3 * i + 0];
                out_g += additive_rgb[3 * i + 1];
                out_b += additive_rgb[3 * i + 2];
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
    if (gpu_is_direct_px(gb.mesh_id, gb.ny, direct_hist, direct_mid_mask, direct_timber_top_only)) {
        const acg_svgf::DirectHist d = direct_hist[i];
        out_r += d.r;
        out_g += d.g;
        out_b += d.b;
    }
    if (additive_rgb) {
        out_r += additive_rgb[3 * i + 0];
        out_g += additive_rgb[3 * i + 1];
        out_b += additive_rgb[3 * i + 2];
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
    const std::uint8_t* disocclude = nullptr;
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
    const float* direct_rgb = nullptr;
    const acg_svgf::DirectHist* prev_direct_hist = nullptr;
    acg_svgf::DirectHist* direct_hist = nullptr;
    acg_svgf::DirectHist* tmp_direct_hist = nullptr;
    std::uint8_t* ring_tag = nullptr;
    const float* additive_rgb = nullptr;
    const std::uint8_t* led_owned = nullptr;
    const float* led_direct = nullptr;
    std::uint32_t* curr_alb = nullptr;
    const std::uint32_t* prev_alb = nullptr;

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
    int ball_reproj = 0;
    int adaptive_levels = 0;
    int direct_split_mode = 0;
    std::uint32_t adaptive_lvl1_mask = 0u;
    std::uint32_t adaptive_lvl0_mask = 0u;
    std::uint32_t direct_mid_mask = 1u;
    int glass_temporal_cap[2] = {1, 1};
    int glass_temporal_cap_extra[2] = {0, 0};
    int ball_temporal_cap[16] = {};
    float ball_dx[16] = {};
    float ball_dy[16] = {};
    float ball_micro_scale[16] = {};
    float ball_scr_r[16] = {};
    float ball_rel_q[16][4] = {};
    std::uint16_t any_other_ball_moving_mask = 0u;
    std::uint16_t ball_rel_q_valid_mask = 0u;
    std::uint8_t ball_mat_class[16] = {};
    std::uint8_t tighten_timber_l0 = 0u;
    std::uint8_t direct_timber_top_only = 0u;
    std::uint8_t ring_active = 0u;
    std::uint8_t use_ring_no_l0_wb = 0u;
    std::uint8_t dw_mask = 0u;
    std::uint8_t ds4_clear_other = 0u;
    std::uint8_t static_penumbra_mode = 0u;
    std::uint8_t wake_ff_tight = 0u;
    std::uint8_t ball_rim_ff_guard = 0u;
    std::uint8_t op_ball_ff = 0u;
    std::uint8_t ball_qreproj = 0u;
    std::uint8_t short_hist_guard = 0u;
    std::uint8_t flags_has_ball_adj = 0u;
    bool disocclude_has_wake = true;
};

inline void populate_wave21_svgf_params(CudaSvgfParams& p, const GpuSvgfExtOptions& ext) noexcept {
    p.ball_rim_ff_guard = ext.ball_rim_ff_guard;
    p.op_ball_ff = ext.op_ball_ff;
    p.ball_qreproj = ext.ball_qreproj;
    p.short_hist_guard = ext.short_hist_guard;
    std::uint16_t qmask = 0u;
    for (int b = 0; b < 16; ++b) {
        p.ball_scr_r[b] = ext.ball_scr_r[b];
        p.ball_mat_class[b] = ext.ball_mat_class[b];
        if (ext.has_ball_quats != 0u &&
            gpu_quat_rel_prev_from_curr(ext.ball_prev_q[b], ext.ball_curr_q[b], p.ball_rel_q[b])) {
            qmask = static_cast<std::uint16_t>(qmask | (1u << b));
        } else {
            p.ball_rel_q[b][0] = 1.f;
            p.ball_rel_q[b][1] = 0.f;
            p.ball_rel_q[b][2] = 0.f;
            p.ball_rel_q[b][3] = 0.f;
        }
    }
    p.ball_rel_q_valid_mask = qmask;
}

static_assert(std::is_trivially_copyable_v<CudaSvgfParams> &&
              sizeof(CudaSvgfParams) % 16 == 0 &&
              sizeof(CudaSvgfParams) <= 4096,
              "CudaSvgfParams must be trivially copyable, 16-byte aligned, and <= 4096 bytes");
static_assert(sizeof(CudaSvgfParams) + sizeof(GpuMovingRings) <= 4096,
              "Combined CudaSvgfParams + GpuMovingRings must fit within sm_90 4 KB __grid_constant__ limit");

// ---- Tile-mapped kernel bodies shared by CUDA __global__ wrappers and ACG_CUDA_EMU ----

#if defined(__CUDACC__) || defined(ACG_CUDA_EMU)

namespace detail {

ACG_HD inline void kernel_body_demod(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    // Indirect firefly suppression for direct_split_mode >= 5 runs in Pass 2 using 3x3 neighborhood
    // + temporal support (zero darkening bias on bright dark-Floor/Timber indirect irradiance).
    gpu_svgf_demod_pixel(x, y, p.w, p.linear_rgb, p.gbuf, p.static_safe,
                         p.has_prev != 0u, p.prev_mesh_id, p.prev_hist,
                         p.irrad, p.geom, p.mesh_id, p.flags, p.disocclude,
                         0.f, p.direct_mid_mask, p.direct_timber_top_only,
                         p.direct_rgb != nullptr, p.curr_alb,
                         p.led_owned, p.led_direct);
}

ACG_HD inline void kernel_body_ring_tag(int bx, int by, int tid,
                                        const CudaSvgfParams& p,
                                        const GpuMovingRings& rings) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_ring_tag_pixel(x, y, p.w, rings, p.ring_tag);
}

template<bool UseFp16>
ACG_HD inline void kernel_body_temporal(int bx, int by, int tid,
                                        const CudaSvgfParams& p,
                                        const GpuMovingRings& rings) {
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
        p.adaptive_levels, p.adaptive_lvl1_mask, p.adaptive_lvl0_mask,
        p.disocclude, p.ball_reproj, p.any_other_ball_moving_mask,
        p.direct_rgb, p.direct_hist, p.direct_split_mode, p.disocclude_has_wake,
        p.direct_mid_mask, p.direct_timber_top_only,
        rings.mrings, p.ring_tag, p.ring_active != 0u, static_cast<int>(p.static_penumbra_mode),
        p.glass_temporal_cap_extra, p.wake_ff_tight, p.prev_direct_hist,
        p.ball_rim_ff_guard, p.op_ball_ff, p.ball_qreproj,
        p.curr_alb, p.prev_alb, p.ball_mat_class, p.ball_scr_r,
        &p.ball_rel_q[0][0], p.ball_rel_q_valid_mask, p.led_direct);
}

ACG_HD inline void kernel_body_wake_dir_bilat(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_wake_dir_bilat_pixel(
        x, y, p.w, p.h, p.direct_hist, p.tmp_direct_hist,
        p.mesh_id, p.flags, p.disocclude, p.dw_mask,
        static_cast<int>(p.static_penumbra_mode), p.has_prev != 0u, p.geom,
        p.direct_timber_top_only);
}

ACG_HD inline void kernel_body_ds4_l2_flags(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_ds4_l2_flags_pixel(
        x, y, p.w, p.mesh_id, p.static_safe, p.ring_tag,
        p.ring_active != 0u, p.ds4_clear_other != 0u, p.flags);
}

template<bool UseFp16>
ACG_HD inline void kernel_body_short_hist(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_short_hist_pixel<UseFp16>(
        x, y, p.w, p.h, p.next_hist, p.geom, p.mesh_id, p.flags, p.grad_z,
        static_cast<GpuWorkingColor<UseFp16>*>(p.src_col), p.src_var,
        p.ring_tag, p.short_hist_guard);
}

ACG_HD inline void kernel_body_smooth_var(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_smooth_var_pixel(x, y, p.w, p.h, p.src_var, p.mesh_id, p.flags, p.smooth_var,
                              p.ball_temporal, p.skip_mask, static_cast<int>(p.tighten_timber_l0));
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
        p.glass_temporal, p.ball_temporal, p.skip_mask, p.disocclude,
        p.ball_reproj, p.direct_hist,
        p.direct_mid_mask, p.direct_timber_top_only,
        p.use_ring_no_l0_wb != 0u, p.ring_tag, p.ball_micro_scale, p.additive_rgb);
}

template<bool UseFp16>
ACG_HD inline void kernel_body_remod(int bx, int by, int tid, const CudaSvgfParams& p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    if (x >= p.w || y >= p.h) return;
    gpu_svgf_remod_pixel<UseFp16>(
        x, y, p.w, static_cast<const GpuWorkingColor<UseFp16>*>(p.src_col),
        p.gbuf, p.linear_rgb, p.out_rgb8,
        p.next_hist, p.mesh_id, p.flags, p.glass_temporal, p.ball_temporal,
        p.h, p.geom, p.ball_reproj, p.direct_hist,
        p.direct_mid_mask, p.direct_timber_top_only, p.ball_micro_scale, p.additive_rgb);
}

} // namespace detail

#ifdef __CUDACC__

// ---- Thin __global__ CUDA kernels (128 threads/block = 4 warps of 8x4 tiles) ----

__device__ inline unsigned int gpu_atomic_add_u32(unsigned int* ptr, unsigned int val) {
#if defined(__CUDA_ARCH__)
#if defined(__NVCC__)
    return atomicAdd(ptr, val);
#else
    return __atomic_fetch_add(ptr, val, __ATOMIC_RELAXED);
#endif
#else
    const unsigned int prev = *ptr;
    *ptr = prev + val;
    return prev;
#endif
}

template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void gpu_disocclude_classify_kernel(const ACG_GRID_CONSTANT CudaDisoccludeParams p) {
    static_assert(acg_launch::kTileBlockThreads == 128, "gpu_disocclude_classify_kernel assumes 128-thread power-of-2 block");
    __shared__ unsigned int s_uncover[acg_launch::kTileBlockThreads];
    __shared__ unsigned int s_wake[acg_launch::kTileBlockThreads];
    const int tid = static_cast<int>(threadIdx.x);
    unsigned int l_uncover = 0u, l_wake = 0u;
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), tid, x, y);
    if (x < p.w && y < p.h) {
        (void)gpu_disocclude_classify_pixel(x, y, p, l_uncover, l_wake);
    }
    if (p.counts) {
        s_uncover[tid] = l_uncover;
        s_wake[tid] = l_wake;
        __syncthreads();
        for (int stride = acg_launch::kTileBlockThreads >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_uncover[tid] += s_uncover[tid + stride];
                s_wake[tid] += s_wake[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            if (s_uncover[0] != 0u) gpu_atomic_add_u32(&p.counts[0], s_uncover[0]);
            if (s_wake[0] != 0u)    gpu_atomic_add_u32(&p.counts[1], s_wake[0]);
        }
    }
}

template<int = 0>
__global__ void gpu_compute_disocclude_budget_kernel(
    const unsigned int* counts,
    int* out_budget,
    int disocclude_mode,
    int base_spp,
    std::size_t total_pixels,
    int wake_spp_override) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (disocclude_mode <= 0 || total_pixels == 0) {
        out_budget[0] = 0;
        out_budget[1] = 0;
        return;
    }
    const std::uint64_t uncover_count = counts ? static_cast<std::uint64_t>(counts[0]) : 0ull;
    const std::uint64_t wake_only_count = counts ? static_cast<std::uint64_t>(counts[1]) : 0ull;
    const std::uint64_t default_cap = static_cast<std::uint64_t>(0.03 * static_cast<double>(total_pixels));
    int uspp = base_spp > 4 ? base_spp : 4;
    const int default_wspp = (disocclude_mode >= 2) ? (base_spp > 2 ? base_spp : 2) : 0;
    const bool has_wake_override = (disocclude_mode >= 2 && wake_spp_override > 0);
    int wspp = has_wake_override ? (base_spp > wake_spp_override ? base_spp : wake_spp_override) : default_wspp;
    std::uint64_t cap = default_cap;
    if (has_wake_override && wspp > 2 && wake_only_count > 0) {
        const double extra_w = (wspp > 1) ? static_cast<double>(wspp - 1) : 0.0;
        double cap_frac = 0.03 + 0.02 * extra_w;
        if (cap_frac < 0.08) cap_frac = 0.08;
        if (cap_frac > 0.25) cap_frac = 0.25;
        const std::uint64_t c2 = static_cast<std::uint64_t>(cap_frac * static_cast<double>(total_pixels));
        cap = (c2 > default_cap) ? c2 : default_cap;
    }
    auto worst_extra = [&](int u, int w) -> std::uint64_t {
        const std::uint64_t du = (u > 1) ? static_cast<std::uint64_t>(u - 1) : 0ull;
        const std::uint64_t dw = (w > 1) ? static_cast<std::uint64_t>(w - 1) : 0ull;
        return du * uncover_count + dw * wake_only_count;
    };
    if (has_wake_override && wake_only_count > 0 && wspp > base_spp && worst_extra(uspp, wspp) > cap) {
        const std::uint64_t u_cost = ((uspp > 1) ? static_cast<std::uint64_t>(uspp - 1) : 0ull) * uncover_count;
        if (u_cost >= cap) {
            wspp = base_spp;
        } else {
            const std::uint64_t max_dw = (cap - u_cost) / wake_only_count;
            const int target_w = (max_dw >= static_cast<std::uint64_t>(wspp))
                ? wspp : static_cast<int>(max_dw + 1ull);
            int clamped = wspp < target_w ? wspp : target_w;
            wspp = base_spp > clamped ? base_spp : clamped;
        }
    }
    if (worst_extra(uspp, wspp) > cap) uspp = base_spp > 3 ? base_spp : 3;
    if (worst_extra(uspp, wspp) > cap) wspp = 0;
    if (worst_extra(uspp, wspp) > cap) uspp = base_spp > 2 ? base_spp : 2;
    if (worst_extra(uspp, wspp) > cap) uspp = 0;
    out_budget[0] = uspp;
    out_budget[1] = wspp;
}

template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_demod_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_demod(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                              static_cast<int>(threadIdx.x), p);
}

template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_ring_tag_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p,
                               const ACG_GRID_CONSTANT GpuMovingRings rings) {
    detail::kernel_body_ring_tag(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                 static_cast<int>(threadIdx.x), p, rings);
}

template<bool UseFp16>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_temporal_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p,
                               const ACG_GRID_CONSTANT GpuMovingRings rings) {
    detail::kernel_body_temporal<UseFp16>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                          static_cast<int>(threadIdx.x), p, rings);
}

template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_wake_dir_bilat_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_wake_dir_bilat(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                       static_cast<int>(threadIdx.x), p);
}

template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_svgf_ds4_l2_flags_kernel(const ACG_GRID_CONSTANT CudaSvgfParams p) {
    detail::kernel_body_ds4_l2_flags(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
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

template<int Dummy = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void gpu_build_static_safe_kernel(const ACG_GRID_CONSTANT GpuStaticSafeParams p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x < p.w && y < p.h) {
        gpu_build_static_safe_pixel(x, y, p);
    }
}

template<int Dummy = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void gpu_stamp_gbuf_kernel(const ACG_GRID_CONSTANT GpuStampGbufParams p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x < p.w && y < p.h) {
        gpu_stamp_gbuf_pixel(x, y, p);
    }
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
        free_ptr(d_disocclude_);
        free_ptr(d_edge_wake_mask_);
        free_ptr(d_dis_counts_);
        free_ptr(d_dis_budget_);
        free_ptr(d_direct_hist_);
        free_ptr(d_tmp_direct_hist_);
        free_ptr(d_ring_tag_);
        free_ptr(d_alb_);
        free_ptr(d_prev_alb_);
        if (last_done_) {
            (void)cudaEventDestroy(last_done_);
            last_done_ = nullptr;
        }
        last_stream_ = nullptr;
        w_ = 0;
        h_ = 0;
        n_ = 0;
        has_prev_ = false;
        has_prev_var_pong_ = false;
        prev_direct_split_key_ = 0u;
        last_levels_ = 0;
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
            cuda_check(cudaMemset(d_pong_var_, 0, n_ * sizeof(float)), "cudaMemset(pong_var)");
        } catch (...) {
            release();
            throw;
        }
        has_prev_ = false;
        has_prev_var_pong_ = false;
        configure_max_l1_for_current_device();
    }

    bool has_prev() const { return has_prev_; }
    int width() const { return w_; }
    int height() const { return h_; }
    const acg_svgf::HistoryPixel* prev_history() const { return has_prev_ ? d_prev_hist_ : nullptr; }
    const float* prev_var_pong() const { return (has_prev_ && has_prev_var_pong_) ? d_pong_var_ : nullptr; }
    void mark_prev_var_pong_valid(bool v = true) noexcept { has_prev_var_pong_ = v; }
    const std::int16_t* prev_mesh_id() const { return has_prev_ ? d_prev_mesh_id_ : nullptr; }
    const std::uint8_t* disocclude_data() const { return d_disocclude_; }
    const std::uint8_t* edge_wake_mask_data() const { return d_edge_wake_mask_; }
    const int* disocclude_budget_device() const { return d_dis_budget_; }
    const std::uint8_t* flags_data() const { return d_flags_; }
    const acg_svgf::DirectHist* direct_history() const { return d_direct_hist_; }
    const std::uint8_t* ring_tag_data() const { return d_ring_tag_; }
    bool has_tmp_direct_hist() const { return d_tmp_direct_hist_ != nullptr; }
    int last_a_trous_levels() const { return last_levels_; }

    // Lazily allocates GPU disocclusion mask + 2-word counter ONLY when rt_disocclude > 0.
    // Computes per-pixel uncover/wake mask on GPU, strips d_static_safe on wake pixels,
    // and copies back the 8-byte block-reduced (uncover_count, wake_only_count) pair.
    void classify_disocclude(
        const acg_svgf::GBufferPixel* d_gbuf,
        float footprint,
        int stage,
        int rt_disocclude,
        bool has_prev_balls,
        const float prev_ball_c[16][3],
        const float curr_ball_c[16][3],
        const float ball_r[16],
        const acg_scene_detail::SoftEmitter& lamp,
        const Vec& point_light,
        std::uint8_t* d_static_safe,
        std::size_t& out_uncover_count,
        std::size_t& out_wake_count,
        cudaStream_t stream = 0,
        cudaEvent_t ev_begin = nullptr,
        cudaEvent_t ev_end = nullptr,
        const acg_svgf::GBufferPixel* d_prev_gbuf_override = nullptr) {
        out_uncover_count = 0;
        out_wake_count = 0;
        if (w_ <= 0 || h_ <= 0 || rt_disocclude <= 0) return;
        if (!d_gbuf) {
            throw std::invalid_argument("CudaSvgfState::classify_disocclude requires non-null gbuf");
        }
        ensure_disocclude_buffers();
        if (has_prev_ && last_done_ && stream != last_stream_) {
            cuda_check(cudaStreamWaitEvent(stream, last_done_, 0), "cudaStreamWaitEvent");
        }
        const bool active_prev = (d_prev_gbuf_override != nullptr) || (has_prev_ && has_prev_balls);
        if (!active_prev) {
            if (ev_begin) cuda_check(cudaEventRecord(ev_begin, stream), "cudaEventRecord(dis_begin)");
            cuda_check(cudaMemsetAsync(d_disocclude_, 0, n_ * sizeof(std::uint8_t), stream),
                       "cudaMemsetAsync(disocclude)");
            if (d_edge_wake_mask_)
                cuda_check(cudaMemsetAsync(d_edge_wake_mask_, 0x10, n_ * sizeof(std::uint8_t), stream),
                           "cudaMemsetAsync(edge_wake_mask)");
            if (ev_end) cuda_check(cudaEventRecord(ev_end, stream), "cudaEventRecord(dis_end)");
            return;
        }
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 block(acg_launch::kTileBlockThreads);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy));
        const CudaDisoccludeParams dp = build_cuda_disocclude_params(
            w_, h_, footprint, stage, rt_disocclude, true,
            d_gbuf,
            d_prev_gbuf_override ? nullptr : d_prev_mesh_id_,
            d_prev_gbuf_override,
            d_disocclude_, d_static_safe, d_dis_counts_,
            prev_ball_c, curr_ball_c, ball_r, lamp, point_light,
            nullptr, d_edge_wake_mask_);
        if (ev_begin) cuda_check(cudaEventRecord(ev_begin, stream), "cudaEventRecord(dis_begin)");
        cuda_check(cudaMemsetAsync(d_dis_counts_, 0, 2u * sizeof(unsigned int), stream),
                   "cudaMemsetAsync(dis_counts)");
        gpu_disocclude_classify_kernel<0><<<grid, block, 0, stream>>>(dp);
        cuda_check(cudaGetLastError(), "gpu_disocclude_classify_kernel");
        if (ev_end) cuda_check(cudaEventRecord(ev_end, stream), "cudaEventRecord(dis_end)");
        unsigned int h_counts[2] = {0u, 0u};
        cuda_check(cudaMemcpyAsync(h_counts, d_dis_counts_, 2u * sizeof(unsigned int),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync(dis_counts)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(dis_counts)");
        out_uncover_count = static_cast<std::size_t>(h_counts[0]);
        out_wake_count = static_cast<std::size_t>(h_counts[1]);
    }

    // Zero-sync GPU disocclusion classifier + on-device budget computation (eliminates mid-frame cudaStreamSynchronize).
    void classify_disocclude_async(
        const acg_svgf::GBufferPixel* d_gbuf,
        float footprint,
        int stage,
        int rt_disocclude,
        bool has_prev_balls,
        const float prev_ball_c[16][3],
        const float curr_ball_c[16][3],
        const float ball_r[16],
        const acg_scene_detail::SoftEmitter& lamp,
        const Vec& point_light,
        std::uint8_t* d_static_safe,
        int base_spp,
        int rt_wake_spp,
        cudaStream_t stream = 0,
        cudaEvent_t ev_begin = nullptr,
        cudaEvent_t ev_end = nullptr) {
        if (w_ <= 0 || h_ <= 0 || rt_disocclude <= 0) return;
        if (!d_gbuf) {
            throw std::invalid_argument("CudaSvgfState::classify_disocclude_async requires non-null gbuf");
        }
        ensure_disocclude_buffers();
        if (has_prev_ && last_done_ && stream != last_stream_) {
            cuda_check(cudaStreamWaitEvent(stream, last_done_, 0), "cudaStreamWaitEvent");
        }
        const bool active_prev = has_prev_ && has_prev_balls;
        if (!active_prev) {
            if (ev_begin) cuda_check(cudaEventRecord(ev_begin, stream), "cudaEventRecord(dis_begin)");
            cuda_check(cudaMemsetAsync(d_disocclude_, 0, n_ * sizeof(std::uint8_t), stream),
                       "cudaMemsetAsync(disocclude)");
            if (d_edge_wake_mask_)
                cuda_check(cudaMemsetAsync(d_edge_wake_mask_, 0x10, n_ * sizeof(std::uint8_t), stream),
                           "cudaMemsetAsync(edge_wake_mask)");
            cuda_check(cudaMemsetAsync(d_dis_budget_, 0, 2u * sizeof(int), stream),
                       "cudaMemsetAsync(dis_budget)");
            if (ev_end) cuda_check(cudaEventRecord(ev_end, stream), "cudaEventRecord(dis_end)");
            return;
        }
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 block(acg_launch::kTileBlockThreads);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy));
        const CudaDisoccludeParams dp = build_cuda_disocclude_params(
            w_, h_, footprint, stage, rt_disocclude, true,
            d_gbuf, d_prev_mesh_id_, nullptr,
            d_disocclude_, d_static_safe, d_dis_counts_,
            prev_ball_c, curr_ball_c, ball_r, lamp, point_light,
            nullptr, d_edge_wake_mask_);
        if (ev_begin) cuda_check(cudaEventRecord(ev_begin, stream), "cudaEventRecord(dis_begin)");
        cuda_check(cudaMemsetAsync(d_dis_counts_, 0, 2u * sizeof(unsigned int), stream),
                   "cudaMemsetAsync(dis_counts)");
        gpu_disocclude_classify_kernel<0><<<grid, block, 0, stream>>>(dp);
        cuda_check(cudaGetLastError(), "gpu_disocclude_classify_kernel");
        gpu_compute_disocclude_budget_kernel<0><<<1, 1, 0, stream>>>(
            d_dis_counts_, d_dis_budget_, rt_disocclude, base_spp, n_, rt_wake_spp);
        cuda_check(cudaGetLastError(), "gpu_compute_disocclude_budget_kernel");
        if (ev_end) cuda_check(cudaEventRecord(ev_end, stream), "cudaEventRecord(dis_end)");
    }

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
        configure_max_l1_for_current_device();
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

    // Extensible CUDA SVGF driver allowing WALR-Lite to replace Pass-4 a-trous and/or
    // KPCN to refine demodulated irradiance prior to final remodulation+tonemapping (0 MB extra VRAM).
    template<class SpatialFn, class PostFn>
    void process_custom(float* d_linear_rgb,
                        const acg_svgf::GBufferPixel* d_gbuf,
                        const float ball_dx[16],
                        const float ball_dy[16],
                        int mode,
                        int levels,
                        int kernel_size,
                        bool use_fp16,
                        int step_base,
                        const std::uint8_t* d_static_safe,
                        float static_alpha_min,
                        cudaStream_t stream,
                        unsigned char* d_out_rgb8,
                        const GpuSvgfExtOptions& ext,
                        SpatialFn&& spatial_fn,
                        PostFn&& post_fn) {
        if (w_ <= 0 || h_ <= 0) return;
        if (!d_linear_rgb || !d_gbuf) {
            throw std::invalid_argument("CudaSvgfState::process_custom requires non-null linear_rgb and gbuf");
        }
        configure_max_l1_for_current_device();
        if (use_fp16) {
            ensure_fp16_buffers();
            process_impl_custom<true>(d_linear_rgb, d_gbuf, ball_dx, ball_dy, mode, levels,
                                      kernel_size, step_base, d_static_safe, static_alpha_min,
                                      stream, d_out_rgb8, ext, spatial_fn, post_fn);
        } else {
            process_impl_custom<false>(d_linear_rgb, d_gbuf, ball_dx, ball_dy, mode, levels,
                                       kernel_size, step_base, d_static_safe, static_alpha_min,
                                       stream, d_out_rgb8, ext, spatial_fn, post_fn);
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

    static void configure_max_l1_for_current_device() {
        int dev = 0;
        const cudaError_t derr = cudaGetDevice(&dev);
        if (derr != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        static std::atomic<std::uint64_t> configured_mask{0ull};
        const bool trackable = (dev >= 0 && dev < 64);
        const std::uint64_t bit = trackable ? (1ull << static_cast<unsigned>(dev)) : 0ull;
        if (trackable && (configured_mask.load(std::memory_order_acquire) & bit) != 0ull) return;
        auto set_l1 = [](const void* fn) {
            const cudaError_t err = cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxL1);
            if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
                (void)cudaGetLastError();
            } else if (err != cudaSuccess) {
                cuda_check(err, "cudaFuncSetAttribute(MaxL1)");
            }
        };
        set_l1(reinterpret_cast<const void*>(gpu_disocclude_classify_kernel<0>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_demod_kernel<0>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_ring_tag_kernel<0>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_temporal_kernel<false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_temporal_kernel<true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_wake_dir_bilat_kernel<0>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_short_hist_kernel<false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_short_hist_kernel<true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_ds4_l2_flags_kernel<0>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_smooth_var_kernel<0>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<1, true, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<1, false, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<1, true, false, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<1, false, true, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<2, true, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<2, false, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<2, true, false, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<2, false, true, false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<1, true, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<1, false, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<1, true, false, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<1, false, true, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<2, true, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_h_kernel<2, false, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<2, true, false, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_atrous_v_kernel<2, false, true, true>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_remod_kernel<false>));
        set_l1(reinterpret_cast<const void*>(cuda_svgf_remod_kernel<true>));
        if (trackable) configured_mask.fetch_or(bit, std::memory_order_release);
    }

    void ensure_disocclude_buffers() {
        if (!d_disocclude_ && n_ > 0) alloc_buf(d_disocclude_, n_);
        if (!d_edge_wake_mask_ && n_ > 0) alloc_buf(d_edge_wake_mask_, n_);
        if (!d_dis_counts_ && n_ > 0) alloc_buf(d_dis_counts_, 2u);
        if (!d_dis_budget_ && n_ > 0) alloc_buf(d_dis_budget_, 2u);
    }

    bool ensure_direct_hist_buffer() {
        if (!d_direct_hist_ && n_ > 0) {
            alloc_buf(d_direct_hist_, n_);
            return true;
        }
        return false;
    }

    void ensure_tmp_direct_hist_buffer() {
        if (!d_tmp_direct_hist_ && n_ > 0) alloc_buf(d_tmp_direct_hist_, n_);
    }

    void ensure_ring_tag_buffer() {
        if (!d_ring_tag_ && n_ > 0) alloc_buf(d_ring_tag_, n_);
    }

    bool ensure_alb_buffers() {
        bool just_alloc = false;
        if (!d_alb_ && n_ > 0) { alloc_buf(d_alb_, n_); just_alloc = true; }
        if (!d_prev_alb_ && n_ > 0) { alloc_buf(d_prev_alb_, n_); just_alloc = true; }
        return just_alloc;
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

        const std::uint32_t direct_split_key = compute_gpu_direct_split_key(ext);
        const bool use_direct_split = (direct_split_key != 0u);
        if (use_direct_split) {
            const bool just_alloc = ensure_direct_hist_buffer();
            if (just_alloc || prev_direct_split_key_ != direct_split_key) {
                cuda_check(cudaMemsetAsync(d_direct_hist_, 0, n_ * sizeof(acg_svgf::DirectHist), stream),
                           "cudaMemsetAsync(direct_hist)");
            }
        }
        if (has_prev_ && (direct_split_key != prev_direct_split_key_)) {
            has_prev_ = false;
            has_prev_var_pong_ = false;
        }

        const int direct_split_mode = use_direct_split
            ? ((ext.direct_split_mode >= 5) ? 5
                : ((ext.direct_split_mode == 4) ? 4
                    : ((ext.direct_split_mode == 3) ? 3
                        : ((ext.direct_split_mode == 2) ? 2 : 1))))
            : 0;
        const std::uint32_t direct_mid_mask = direct_split_key & 0x1FFFFFFFu;
        const std::uint8_t direct_timber_top_only = (direct_split_mode >= 3)
            ? static_cast<std::uint8_t>(ext.direct_split_timber_top_only > 2u ? 2u : ext.direct_split_timber_top_only)
            : static_cast<std::uint8_t>(0u);
        if (direct_split_mode >= 4 && levels == 2) {
            levels = 3;
        }

        const GpuMovingRings rings = build_gpu_moving_rings(
            w_, h_, has_prev_, use_direct_split, ball_dx, ball_dy, ext);
        const bool ring_active = (rings.n_mrings > 0);
        if (ring_active) ensure_ring_tag_buffer();

        const std::uint8_t* const eff_disocclude = ext.disocclude
            ? ext.disocclude
            : ((ext.rt_disocclude >= 2 && has_prev_) ? d_disocclude_ : nullptr);
        const bool use_wake_dir_bilat = (ext.static_penumbra_mode >= 3) &&
                                        use_direct_split && (eff_disocclude != nullptr);
        const int ball_reproj = (ext.ball_reproj >= 9) ? 9
            : ((ext.ball_reproj == 8) ? 8
                : ((ext.ball_reproj == 7) ? 7
                    : ((ext.ball_reproj == 6) ? 6
                        : ((ext.ball_reproj == 5) ? 5
                            : ((ext.ball_reproj == 4) ? 4
                                : ((ext.ball_reproj == 3) ? 3
                                    : ((ext.ball_reproj == 2) ? 2 : ((ext.ball_reproj == 1) ? 1 : 0))))))));
        const bool use_ball_spec_dbl = (ball_reproj == 8) && use_direct_split && (ext.ball_temporal != 0);
        if (use_wake_dir_bilat || use_ball_spec_dbl) ensure_tmp_direct_hist_buffer();
        if (ext.ball_qreproj != 0u && ensure_alb_buffers()) {
            cuda_check(cudaMemsetAsync(d_prev_alb_, 0, n_ * sizeof(std::uint32_t), stream),
                       "cudaMemsetAsync(prev_alb)");
        }

        CudaSvgfParams p{};
        p.linear_rgb = d_linear_rgb;
        p.gbuf = d_gbuf;
        p.static_safe = d_static_safe;
        p.disocclude = eff_disocclude;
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
        p.direct_rgb = use_direct_split ? ext.direct_rgb : nullptr;
        p.prev_direct_hist = use_ball_spec_dbl ? d_direct_hist_ : nullptr;
        p.direct_hist = use_direct_split ? (use_ball_spec_dbl ? d_tmp_direct_hist_ : d_direct_hist_) : nullptr;
        p.tmp_direct_hist = use_wake_dir_bilat ? d_tmp_direct_hist_ : nullptr;
        p.ring_tag = ring_active ? d_ring_tag_ : nullptr;
        p.additive_rgb = ext.additive_rgb;
        p.led_owned = ext.led_owned;
        p.led_direct = ext.led_direct;
        p.curr_alb = (ext.ball_qreproj != 0u) ? d_alb_ : nullptr;
        p.prev_alb = (ext.ball_qreproj != 0u) ? d_prev_alb_ : nullptr;
        p.w = w_;
        p.h = h_;
        p.mode = mode;
        p.step = 1;
        p.static_alpha_min = static_alpha_min;
        const int adaptive_levels = (levels > 0)
            ? ((ext.adaptive_levels >= 6) ? 6
                : ((ext.adaptive_levels == 5) ? 5
                    : ((ext.adaptive_levels == 4) ? 4
                        : ((ext.adaptive_levels == 3) ? 3
                            : ((ext.adaptive_levels == 2) ? 2 : ((ext.adaptive_levels == 1) ? 1 : 0))))))
            : 0;
        p.has_prev = has_prev_ ? 1u : 0u;
        p.write_history = 0u;
        p.use_fp16 = UseFp16 ? 1u : 0u;
        p.skip_mask = 0u;
        p.glass_temporal = ext.glass_temporal ? 1 : 0;
        p.ball_temporal = ext.ball_temporal ? 1 : 0;
        p.ball_reproj = ball_reproj;
        p.adaptive_levels = adaptive_levels;
        p.direct_split_mode = direct_split_mode;
        p.direct_mid_mask = direct_mid_mask;
        p.direct_timber_top_only = direct_timber_top_only;
        p.ring_active = ring_active ? 1u : 0u;
        p.use_ring_no_l0_wb = ring_active ? 1u : 0u;
        p.flags_has_ball_adj = 1u;
        p.dw_mask = ext.disocclude_has_wake
            ? static_cast<std::uint8_t>(acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)
            : acg_svgf::kDisGeoUncover;
        p.ds4_clear_other = (adaptive_levels <= 0) ? 1u : 0u;
        std::uint32_t eff_lvl1_mask = gpu_adaptive_lvl1_mask(adaptive_levels, ext.adaptive_lvl1_mask);
        std::uint32_t eff_lvl0_mask = ext.adaptive_lvl0_mask;
        if (direct_split_mode >= 3) {
            eff_lvl0_mask &= ~direct_mid_mask;
            eff_lvl1_mask &= ~direct_mid_mask;
        } else if (direct_split_mode >= 1) {
            eff_lvl0_mask &= ~1u;
            if (direct_split_mode >= 2) eff_lvl1_mask &= ~1u;
        }
        p.adaptive_lvl1_mask = eff_lvl1_mask;
        p.adaptive_lvl0_mask = eff_lvl0_mask;
        p.glass_temporal_cap[0] = (ext.glass_temporal_cap[0] > 1) ? ext.glass_temporal_cap[0] : 1;
        p.glass_temporal_cap[1] = (ext.glass_temporal_cap[1] > 1) ? ext.glass_temporal_cap[1] : 1;
        p.glass_temporal_cap_extra[0] = ext.glass_temporal_cap_extra[0];
        p.glass_temporal_cap_extra[1] = ext.glass_temporal_cap_extra[1];
        for (int b = 0; b < 16; ++b) {
            p.ball_temporal_cap[b] = (ext.ball_temporal_cap[b] > 1) ? ext.ball_temporal_cap[b] : 1;
            p.ball_dx[b] = ball_dx ? ball_dx[b] : 0.f;
            p.ball_dy[b] = ball_dy ? ball_dy[b] : 0.f;
            const float ms = ext.ball_micro_scale[b];
            p.ball_micro_scale[b] = (std::isfinite(ms) && ms != 0.f) ? ms : 1.f;
        }
        p.any_other_ball_moving_mask = compute_any_other_ball_moving_mask(p.ball_reproj, ball_dx, ball_dy);
        p.tighten_timber_l0 = 0u;
        p.static_penumbra_mode = static_cast<std::uint8_t>(ext.static_penumbra_mode < 0 ? 0 : (ext.static_penumbra_mode > 5 ? 5 : ext.static_penumbra_mode));
        p.wake_ff_tight = ext.wake_ff_tight;
        p.disocclude_has_wake = ext.disocclude_has_wake;
        populate_wave21_svgf_params(p, ext);

        // Pass 1: Demodulation & G-buffer unpack
        cuda_svgf_demod_kernel<0><<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_svgf_demod_kernel");

        // Pass 1B: Co-moving Felt indirect ring tagging (static_penumbra_mode >= 3)
        if (ring_active) {
            cuda_svgf_ring_tag_kernel<0><<<grid, block, 0, stream>>>(p, rings);
            cuda_check(cudaGetLastError(), "cuda_svgf_ring_tag_kernel");
        }

        // Pass 2: Temporal reprojection, variance clamp & moment accumulation
        cuda_svgf_temporal_kernel<UseFp16><<<grid, block, 0, stream>>>(p, rings);
        cuda_check(cudaGetLastError(), "cuda_svgf_temporal_kernel");
        if (use_ball_spec_dbl) {
            std::swap(d_direct_hist_, d_tmp_direct_hist_);
            p.direct_hist = d_direct_hist_;
            p.prev_direct_hist = nullptr;
            p.tmp_direct_hist = use_wake_dir_bilat ? d_tmp_direct_hist_ : nullptr;
        }

        // Pass 2B: Wake/uncover 5-tap cross-bilateral filter on fresh Felt DirectHist (static_penumbra_mode >= 3)
        if (use_wake_dir_bilat) {
            cuda_svgf_wake_dir_bilat_kernel<0><<<grid, block, 0, stream>>>(p);
            cuda_check(cudaGetLastError(), "cuda_svgf_wake_dir_bilat_kernel");
            std::swap(d_direct_hist_, d_tmp_direct_hist_);
            p.direct_hist = d_direct_hist_;
            p.tmp_direct_hist = d_tmp_direct_hist_;
        }

        // Pass 3: Spatial 3x3 moment estimation for short history (history_len < 4)
        cuda_svgf_short_hist_kernel<UseFp16><<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_svgf_short_hist_kernel");

        // Pass 4: Multi-level separable 1D-H + 1D-V a-trous with fused final remodulation
        const bool compact_3x3 = (kernel_size == 3);
        const int sbase = (step_base == 3) ? 3 : 2;
        int step = 1;
        for (int lvl = 0; lvl < levels; ++lvl) {
            if (lvl == 2 && direct_split_mode >= 4 && d_static_safe != nullptr) {
                cuda_svgf_ds4_l2_flags_kernel<0><<<grid, block, 0, stream>>>(p);
                cuda_check(cudaGetLastError(), "cuda_svgf_ds4_l2_flags_kernel");
            }
            p.step = step;
            p.write_history = (lvl == 0) ? 1u : 0u;
            p.skip_mask =
                (lvl >= 2 && direct_split_mode >= 4 && d_static_safe != nullptr) ? static_cast<std::uint8_t>(0x10u)
                : (adaptive_levels <= 0) ? static_cast<std::uint8_t>(0u)
                : (lvl == 0) ? ((adaptive_levels >= 2) ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u))
                             : static_cast<std::uint8_t>(0x10u);
            p.tighten_timber_l0 = (lvl == 0)
                ? ((direct_split_mode >= 3)
                    ? ((((direct_mid_mask & (1u << 2)) == 0u) && adaptive_levels >= 4)
                        ? static_cast<std::uint8_t>(1u) : static_cast<std::uint8_t>(0u))
                    : ((adaptive_levels >= 5 && !use_direct_split)
                        ? static_cast<std::uint8_t>(2u)
                        : ((adaptive_levels >= 4) ? static_cast<std::uint8_t>(1u) : static_cast<std::uint8_t>(0u))))
                : static_cast<std::uint8_t>(0u);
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
        // Record last_done_ AFTER the conditional prev_alb clear so cross-stream waits order the memset too.
        std::swap(d_geom_, d_prev_geom_);
        std::swap(d_mesh_id_, d_prev_mesh_id_);
        std::swap(d_next_hist_, d_prev_hist_);
        if (d_alb_ && d_prev_alb_) {
            if (ext.ball_qreproj != 0u) {
                std::swap(d_alb_, d_prev_alb_);
            } else {
                cuda_check(cudaMemsetAsync(d_prev_alb_, 0, n_ * sizeof(std::uint32_t), stream),
                           "cudaMemsetAsync(prev_alb_clear)");
            }
        }
        cuda_check(cudaEventRecord(last_done_, stream), "cudaEventRecord(last_done)");
        last_stream_ = stream;
        has_prev_ = true;
        has_prev_var_pong_ = false;
        prev_direct_split_key_ = direct_split_key;
        last_levels_ = levels;
    }

    template<bool UseFp16, class SpatialFn, class PostFn>
    void process_impl_custom(float* d_linear_rgb,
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
                             const GpuSvgfExtOptions& ext,
                             SpatialFn&& spatial_fn,
                             PostFn&& post_fn) {
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 block(acg_launch::kTileBlockThreads);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy));

        if (has_prev_ && last_done_ && stream != last_stream_) {
            cuda_check(cudaStreamWaitEvent(stream, last_done_, 0), "cudaStreamWaitEvent");
        }
        if (!last_done_) {
            cuda_check(cudaEventCreateWithFlags(&last_done_, cudaEventDisableTiming), "cudaEventCreateWithFlags");
        }

        const std::uint32_t direct_split_key = compute_gpu_direct_split_key(ext);
        const bool use_direct_split = (direct_split_key != 0u);
        if (use_direct_split) {
            const bool just_alloc = ensure_direct_hist_buffer();
            if (just_alloc || prev_direct_split_key_ != direct_split_key) {
                cuda_check(cudaMemsetAsync(d_direct_hist_, 0, n_ * sizeof(acg_svgf::DirectHist), stream),
                           "cudaMemsetAsync(direct_hist)");
            }
        }
        if (has_prev_ && (direct_split_key != prev_direct_split_key_)) {
            has_prev_ = false;
            has_prev_var_pong_ = false;
        }

        const int direct_split_mode = use_direct_split
            ? ((ext.direct_split_mode >= 5) ? 5
                : ((ext.direct_split_mode == 4) ? 4
                    : ((ext.direct_split_mode == 3) ? 3
                        : ((ext.direct_split_mode == 2) ? 2 : 1))))
            : 0;
        const std::uint32_t direct_mid_mask = direct_split_key & 0x1FFFFFFFu;
        const std::uint8_t direct_timber_top_only = (direct_split_mode >= 3)
            ? static_cast<std::uint8_t>(ext.direct_split_timber_top_only > 2u ? 2u : ext.direct_split_timber_top_only)
            : static_cast<std::uint8_t>(0u);
        if (direct_split_mode >= 4 && levels == 2) levels = 3;

        const GpuMovingRings rings = build_gpu_moving_rings(
            w_, h_, has_prev_, use_direct_split, ball_dx, ball_dy, ext);
        const bool ring_active = (rings.n_mrings > 0);
        if (ring_active) ensure_ring_tag_buffer();

        const std::uint8_t* const eff_disocclude = ext.disocclude
            ? ext.disocclude
            : ((ext.rt_disocclude >= 2 && has_prev_) ? d_disocclude_ : nullptr);
        const bool use_wake_dir_bilat = (ext.static_penumbra_mode >= 3) &&
                                        use_direct_split && (eff_disocclude != nullptr);
        const int ball_reproj = (ext.ball_reproj >= 9) ? 9
            : ((ext.ball_reproj == 8) ? 8
                : ((ext.ball_reproj == 7) ? 7
                    : ((ext.ball_reproj == 6) ? 6
                        : ((ext.ball_reproj == 5) ? 5
                            : ((ext.ball_reproj == 4) ? 4
                                : ((ext.ball_reproj == 3) ? 3
                                    : ((ext.ball_reproj == 2) ? 2 : ((ext.ball_reproj == 1) ? 1 : 0))))))));
        const bool use_ball_spec_dbl = (ball_reproj == 8) && use_direct_split && (ext.ball_temporal != 0);
        if (use_wake_dir_bilat || use_ball_spec_dbl) ensure_tmp_direct_hist_buffer();
        if (ext.ball_qreproj != 0u && ensure_alb_buffers()) {
            cuda_check(cudaMemsetAsync(d_prev_alb_, 0, n_ * sizeof(std::uint32_t), stream),
                       "cudaMemsetAsync(prev_alb)");
        }

        CudaSvgfParams p{};
        p.linear_rgb = d_linear_rgb;
        p.gbuf = d_gbuf;
        p.static_safe = d_static_safe;
        p.disocclude = eff_disocclude;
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
        p.direct_rgb = use_direct_split ? ext.direct_rgb : nullptr;
        p.prev_direct_hist = use_ball_spec_dbl ? d_direct_hist_ : nullptr;
        p.direct_hist = use_direct_split ? (use_ball_spec_dbl ? d_tmp_direct_hist_ : d_direct_hist_) : nullptr;
        p.tmp_direct_hist = use_wake_dir_bilat ? d_tmp_direct_hist_ : nullptr;
        p.ring_tag = ring_active ? d_ring_tag_ : nullptr;
        p.additive_rgb = ext.additive_rgb;
        p.led_owned = ext.led_owned;
        p.led_direct = ext.led_direct;
        p.curr_alb = (ext.ball_qreproj != 0u) ? d_alb_ : nullptr;
        p.prev_alb = (ext.ball_qreproj != 0u) ? d_prev_alb_ : nullptr;
        p.w = w_;
        p.h = h_;
        p.mode = mode;
        p.step = 1;
        p.static_alpha_min = static_alpha_min;
        const int adaptive_levels = (levels > 0)
            ? ((ext.adaptive_levels >= 6) ? 6
                : ((ext.adaptive_levels == 5) ? 5
                    : ((ext.adaptive_levels == 4) ? 4
                        : ((ext.adaptive_levels == 3) ? 3
                            : ((ext.adaptive_levels == 2) ? 2 : ((ext.adaptive_levels == 1) ? 1 : 0))))))
            : 0;
        p.has_prev = has_prev_ ? 1u : 0u;
        p.write_history = 0u;
        p.use_fp16 = UseFp16 ? 1u : 0u;
        p.skip_mask = 0u;
        p.glass_temporal = ext.glass_temporal ? 1 : 0;
        p.ball_temporal = ext.ball_temporal ? 1 : 0;
        p.ball_reproj = ball_reproj;
        p.adaptive_levels = adaptive_levels;
        p.direct_split_mode = direct_split_mode;
        p.direct_mid_mask = direct_mid_mask;
        p.direct_timber_top_only = direct_timber_top_only;
        p.ring_active = ring_active ? 1u : 0u;
        p.use_ring_no_l0_wb = ring_active ? 1u : 0u;
        p.flags_has_ball_adj = 1u;
        p.dw_mask = ext.disocclude_has_wake
            ? static_cast<std::uint8_t>(acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)
            : acg_svgf::kDisGeoUncover;
        p.ds4_clear_other = (adaptive_levels <= 0) ? 1u : 0u;
        std::uint32_t eff_lvl1_mask = gpu_adaptive_lvl1_mask(adaptive_levels, ext.adaptive_lvl1_mask);
        std::uint32_t eff_lvl0_mask = ext.adaptive_lvl0_mask;
        if (direct_split_mode >= 3) {
            eff_lvl0_mask &= ~direct_mid_mask;
            eff_lvl1_mask &= ~direct_mid_mask;
        } else if (direct_split_mode >= 1) {
            eff_lvl0_mask &= ~1u;
            if (direct_split_mode >= 2) eff_lvl1_mask &= ~1u;
        }
        p.adaptive_lvl1_mask = eff_lvl1_mask;
        p.adaptive_lvl0_mask = eff_lvl0_mask;
        p.glass_temporal_cap[0] = (ext.glass_temporal_cap[0] > 1) ? ext.glass_temporal_cap[0] : 1;
        p.glass_temporal_cap[1] = (ext.glass_temporal_cap[1] > 1) ? ext.glass_temporal_cap[1] : 1;
        p.glass_temporal_cap_extra[0] = ext.glass_temporal_cap_extra[0];
        p.glass_temporal_cap_extra[1] = ext.glass_temporal_cap_extra[1];
        for (int b = 0; b < 16; ++b) {
            p.ball_temporal_cap[b] = (ext.ball_temporal_cap[b] > 1) ? ext.ball_temporal_cap[b] : 1;
            p.ball_dx[b] = ball_dx ? ball_dx[b] : 0.f;
            p.ball_dy[b] = ball_dy ? ball_dy[b] : 0.f;
            const float ms = ext.ball_micro_scale[b];
            p.ball_micro_scale[b] = (std::isfinite(ms) && ms != 0.f) ? ms : 1.f;
        }
        p.any_other_ball_moving_mask = compute_any_other_ball_moving_mask(p.ball_reproj, ball_dx, ball_dy);
        p.tighten_timber_l0 = 0u;
        p.static_penumbra_mode = static_cast<std::uint8_t>(ext.static_penumbra_mode < 0 ? 0 : (ext.static_penumbra_mode > 5 ? 5 : ext.static_penumbra_mode));
        p.wake_ff_tight = ext.wake_ff_tight;
        p.disocclude_has_wake = ext.disocclude_has_wake;
        populate_wave21_svgf_params(p, ext);

        cuda_svgf_demod_kernel<0><<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_svgf_demod_kernel");
        if (ring_active) {
            cuda_svgf_ring_tag_kernel<0><<<grid, block, 0, stream>>>(p, rings);
            cuda_check(cudaGetLastError(), "cuda_svgf_ring_tag_kernel");
        }
        cuda_svgf_temporal_kernel<UseFp16><<<grid, block, 0, stream>>>(p, rings);
        cuda_check(cudaGetLastError(), "cuda_svgf_temporal_kernel");
        if (use_ball_spec_dbl) {
            std::swap(d_direct_hist_, d_tmp_direct_hist_);
            p.direct_hist = d_direct_hist_;
            p.prev_direct_hist = nullptr;
            p.tmp_direct_hist = use_wake_dir_bilat ? d_tmp_direct_hist_ : nullptr;
        }
        if (use_wake_dir_bilat) {
            cuda_svgf_wake_dir_bilat_kernel<0><<<grid, block, 0, stream>>>(p);
            cuda_check(cudaGetLastError(), "cuda_svgf_wake_dir_bilat_kernel");
            std::swap(d_direct_hist_, d_tmp_direct_hist_);
            p.direct_hist = d_direct_hist_;
            p.tmp_direct_hist = d_tmp_direct_hist_;
        }
        cuda_svgf_short_hist_kernel<UseFp16><<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_svgf_short_hist_kernel");

        // Compute pre-spatial smooth variance once so WALR-Lite can consume p.smooth_var on step=1.
        // Callers whose custom spatial denoiser (e.g. KPCN2) does not read p.smooth_var set skip_smooth_var=true.
        if (!ext.skip_smooth_var) {
            cuda_svgf_smooth_var_kernel<0><<<grid, block, 0, stream>>>(p);
            cuda_check(cudaGetLastError(), "cuda_svgf_smooth_var_kernel");
        }

        has_prev_var_pong_ = false;
        bool did_remod = false;
        const bool replaced = spatial_fn(p, UseFp16, did_remod, stream);
        if (!replaced) {
            const bool compact_3x3 = (kernel_size == 3);
            const int sbase = (step_base == 3) ? 3 : 2;
            int step = 1;
            for (int lvl = 0; lvl < levels; ++lvl) {
                if (lvl == 2 && direct_split_mode >= 4 && d_static_safe != nullptr) {
                    cuda_svgf_ds4_l2_flags_kernel<0><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_ds4_l2_flags_kernel");
                }
                p.step = step;
                p.write_history = (lvl == 0) ? 1u : 0u;
                p.skip_mask =
                    (lvl >= 2 && direct_split_mode >= 4 && d_static_safe != nullptr) ? static_cast<std::uint8_t>(0x10u)
                    : (adaptive_levels <= 0) ? static_cast<std::uint8_t>(0u)
                    : (lvl == 0) ? ((adaptive_levels >= 2) ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u))
                                 : static_cast<std::uint8_t>(0x10u);
                p.tighten_timber_l0 = (lvl == 0)
                    ? ((direct_split_mode >= 3)
                        ? ((((direct_mid_mask & (1u << 2)) == 0u) && adaptive_levels >= 4)
                            ? static_cast<std::uint8_t>(1u) : static_cast<std::uint8_t>(0u))
                        : ((adaptive_levels >= 5 && !use_direct_split)
                            ? static_cast<std::uint8_t>(2u)
                            : ((adaptive_levels >= 4) ? static_cast<std::uint8_t>(1u) : static_cast<std::uint8_t>(0u))))
                    : static_cast<std::uint8_t>(0u);
                if (lvl > 0 || ext.skip_smooth_var) {
                    cuda_svgf_smooth_var_kernel<0><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_smooth_var_kernel");
                }
                if (compact_3x3) {
                    cuda_svgf_atrous_h_kernel<1, true, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_h_kernel<1>");
                    cuda_svgf_atrous_v_kernel<1, true, false, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_v_kernel<1,no-remod>");
                } else {
                    cuda_svgf_atrous_h_kernel<2, true, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_h_kernel<2>");
                    cuda_svgf_atrous_v_kernel<2, true, false, UseFp16><<<grid, block, 0, stream>>>(p);
                    cuda_check(cudaGetLastError(), "cuda_svgf_atrous_v_kernel<2,no-remod>");
                }
                step *= sbase;
            }
            // h_kernel reads src_col -> writes dst_col (pong); v_kernel reads dst_col -> writes src_col (ping),
            // so after any number of a-trous levels, filtered demodulated irradiance is always in p.src_col.
        }
        if (!did_remod) {
            post_fn(p, UseFp16, did_remod, stream);
            if (!did_remod) {
                cuda_svgf_remod_kernel<UseFp16><<<grid, block, 0, stream>>>(p);
                cuda_check(cudaGetLastError(), "cuda_svgf_remod_kernel");
            }
        }

        std::swap(d_geom_, d_prev_geom_);
        std::swap(d_mesh_id_, d_prev_mesh_id_);
        std::swap(d_next_hist_, d_prev_hist_);
        if (d_alb_ && d_prev_alb_) {
            if (ext.ball_qreproj != 0u) {
                std::swap(d_alb_, d_prev_alb_);
            } else {
                cuda_check(cudaMemsetAsync(d_prev_alb_, 0, n_ * sizeof(std::uint32_t), stream),
                           "cudaMemsetAsync(prev_alb_clear)");
            }
        }
        cuda_check(cudaEventRecord(last_done_, stream), "cudaEventRecord(last_done)");
        last_stream_ = stream;
        has_prev_ = true;
        prev_direct_split_key_ = direct_split_key;
        last_levels_ = levels;
    }

    int w_ = 0, h_ = 0;
    std::size_t n_ = 0;
    bool has_prev_ = false;
    bool has_prev_var_pong_ = false;
    std::uint32_t prev_direct_split_key_ = 0u;
    int last_levels_ = 0;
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
    std::uint8_t* d_disocclude_ = nullptr;
    std::uint8_t* d_edge_wake_mask_ = nullptr;
    unsigned int* d_dis_counts_ = nullptr;
    int* d_dis_budget_ = nullptr;
    acg_svgf::DirectHist* d_direct_hist_ = nullptr;
    acg_svgf::DirectHist* d_tmp_direct_hist_ = nullptr;
    std::uint8_t* d_ring_tag_ = nullptr;
    std::uint32_t* d_alb_ = nullptr;
    std::uint32_t* d_prev_alb_ = nullptr;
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

inline void emu_stamp_gbuf_gpu(const GpuStampGbufParams& p) {
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(p.w, p.h);
    for (int by = 0; by < tg.gy; ++by) {
        for (int bx = 0; bx < tg.gx; ++bx) {
            for (int tid = 0; tid < acg_launch::kTileBlockThreads; ++tid) {
                int x = 0, y = 0;
                acg_launch::acg_tile_pixel(bx, by, tid, x, y);
                if (x < p.w && y < p.h) {
                    gpu_stamp_gbuf_pixel(x, y, p);
                }
            }
        }
    }
}

inline void emu_build_static_safe_gpu(const GpuStaticSafeParams& p) {
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(p.w, p.h);
    for (int by = 0; by < tg.gy; ++by) {
        for (int bx = 0; bx < tg.gx; ++bx) {
            for (int tid = 0; tid < acg_launch::kTileBlockThreads; ++tid) {
                int x = 0, y = 0;
                acg_launch::acg_tile_pixel(bx, by, tid, x, y);
                if (x < p.w && y < p.h) {
                    gpu_build_static_safe_pixel(x, y, p);
                }
            }
        }
    }
}

inline void emu_disocclude_classify(const CudaDisoccludeParams& p) {
    if (p.counts) {
        p.counts[0] = 0u;
        p.counts[1] = 0u;
    }
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(p.w, p.h);
    for (int by = 0; by < tg.gy; ++by) {
        for (int bx = 0; bx < tg.gx; ++bx) {
            unsigned int blk_uncover = 0u, blk_wake = 0u;
            for (int tid = 0; tid < acg_launch::kTileBlockThreads; ++tid) {
                int x = 0, y = 0;
                acg_launch::acg_tile_pixel(bx, by, tid, x, y);
                if (x >= p.w || y >= p.h) continue;
                unsigned int lu = 0u, lw = 0u;
                (void)gpu_disocclude_classify_pixel(x, y, p, lu, lw);
                blk_uncover += lu;
                blk_wake += lw;
            }
            if (p.counts) {
                p.counts[0] += blk_uncover;
                p.counts[1] += blk_wake;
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
        disocclude_.clear();
        edge_wake_mask_.clear();
        direct_hist_.clear();
        tmp_direct_hist_.clear();
        ring_tag_.clear();
        alb_.clear();
        prev_alb_.clear();
        has_prev_ = false;
        has_prev_var_pong_ = false;
        prev_direct_split_key_ = 0u;
        last_levels_ = 0;
    }

    bool has_prev() const { return has_prev_; }
    int width() const { return w_; }
    int height() const { return h_; }
    const acg_svgf::HistoryPixel* prev_history() const { return has_prev_ ? prev_hist_.data() : nullptr; }
    const float* prev_var_pong() const { return (has_prev_ && has_prev_var_pong_ && !pong_var_.empty()) ? pong_var_.data() : nullptr; }
    void mark_prev_var_pong_valid(bool v = true) noexcept { has_prev_var_pong_ = v; }
    const std::int16_t* prev_mesh_id() const { return has_prev_ ? prev_mesh_id_.data() : nullptr; }
    const std::uint8_t* disocclude_data() const { return disocclude_.empty() ? nullptr : disocclude_.data(); }
    const std::uint8_t* edge_wake_mask_data() const { return edge_wake_mask_.empty() ? nullptr : edge_wake_mask_.data(); }
    const std::uint8_t* flags_data() const { return flags_.empty() ? nullptr : flags_.data(); }
    const acg_svgf::DirectHist* direct_history() const { return direct_hist_.empty() ? nullptr : direct_hist_.data(); }
    const std::uint8_t* ring_tag_data() const { return ring_tag_.empty() ? nullptr : ring_tag_.data(); }
    bool has_tmp_direct_hist() const { return !tmp_direct_hist_.empty(); }
    int last_a_trous_levels() const { return last_levels_; }

    void classify_disocclude(
        const acg_svgf::GBufferPixel* gbuf,
        float footprint,
        int stage,
        int rt_disocclude,
        bool has_prev_balls,
        const float prev_ball_c[16][3],
        const float curr_ball_c[16][3],
        const float ball_r[16],
        const acg_scene_detail::SoftEmitter& lamp,
        const Vec& point_light,
        std::uint8_t* static_safe,
        std::size_t& out_uncover_count,
        std::size_t& out_wake_count,
        const acg_svgf::GBufferPixel* prev_gbuf_override = nullptr) {
        out_uncover_count = 0;
        out_wake_count = 0;
        if (w_ <= 0 || h_ <= 0 || rt_disocclude <= 0) return;
        if (!gbuf) {
            throw std::invalid_argument("EmuSvgfState::classify_disocclude requires non-null gbuf");
        }
        const std::size_t n = static_cast<std::size_t>(w_) * static_cast<std::size_t>(h_);
        if (disocclude_.size() != n) disocclude_.assign(n, 0u);
        if (edge_wake_mask_.size() != n) edge_wake_mask_.assign(n, 0x10u);
        const bool active_prev = (prev_gbuf_override != nullptr) || (has_prev_ && has_prev_balls);
        if (!active_prev) {
            std::memset(disocclude_.data(), 0, n);
            std::memset(edge_wake_mask_.data(), 0x10, n);
            return;
        }
        unsigned int counts[2] = {0u, 0u};
        const CudaDisoccludeParams dp = build_cuda_disocclude_params(
            w_, h_, footprint, stage, rt_disocclude, true,
            gbuf,
            prev_gbuf_override ? nullptr : prev_mesh_id_.data(),
            prev_gbuf_override,
            disocclude_.data(), static_safe, counts,
            prev_ball_c, curr_ball_c, ball_r, lamp, point_light,
            nullptr, edge_wake_mask_.data());
        emu_disocclude_classify(dp);
        out_uncover_count = static_cast<std::size_t>(counts[0]);
        out_wake_count = static_cast<std::size_t>(counts[1]);
    }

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
        const std::size_t n = static_cast<std::size_t>(w_) * static_cast<std::size_t>(h_);
        const std::uint32_t direct_split_key = compute_gpu_direct_split_key(ext);
        const bool use_direct_split = (direct_split_key != 0u);
        if (use_direct_split) {
            if (direct_hist_.size() != n || prev_direct_split_key_ != direct_split_key) {
                direct_hist_.assign(n, acg_svgf::DirectHist{});
            }
        }
        if (has_prev_ && (direct_split_key != prev_direct_split_key_)) {
            has_prev_ = false;
            has_prev_var_pong_ = false;
        }

        const int direct_split_mode = use_direct_split
            ? ((ext.direct_split_mode >= 5) ? 5
                : ((ext.direct_split_mode == 4) ? 4
                    : ((ext.direct_split_mode == 3) ? 3
                        : ((ext.direct_split_mode == 2) ? 2 : 1))))
            : 0;
        const std::uint32_t direct_mid_mask = direct_split_key & 0x1FFFFFFFu;
        const std::uint8_t direct_timber_top_only = (direct_split_mode >= 3)
            ? static_cast<std::uint8_t>(ext.direct_split_timber_top_only > 2u ? 2u : ext.direct_split_timber_top_only)
            : static_cast<std::uint8_t>(0u);
        if (direct_split_mode >= 4 && levels == 2) {
            levels = 3;
        }

        const GpuMovingRings rings = build_gpu_moving_rings(
            w_, h_, has_prev_, use_direct_split, ball_dx, ball_dy, ext);
        const bool ring_active = (rings.n_mrings > 0);
        if (ring_active && ring_tag_.size() != n) {
            ring_tag_.assign(n, 0u);
        }

        const std::uint8_t* const eff_disocclude = ext.disocclude
            ? ext.disocclude
            : ((ext.rt_disocclude >= 2 && has_prev_ && !disocclude_.empty()) ? disocclude_.data() : nullptr);
        const bool use_wake_dir_bilat = (ext.static_penumbra_mode >= 3) &&
                                        use_direct_split && (eff_disocclude != nullptr);
        const int ball_reproj = (ext.ball_reproj >= 9) ? 9
            : ((ext.ball_reproj == 8) ? 8
                : ((ext.ball_reproj == 7) ? 7
                    : ((ext.ball_reproj == 6) ? 6
                        : ((ext.ball_reproj == 5) ? 5
                            : ((ext.ball_reproj == 4) ? 4
                                : ((ext.ball_reproj == 3) ? 3
                                    : ((ext.ball_reproj == 2) ? 2 : ((ext.ball_reproj == 1) ? 1 : 0))))))));
        const bool use_ball_spec_dbl = (ball_reproj == 8) && use_direct_split && (ext.ball_temporal != 0);
        if ((use_wake_dir_bilat || use_ball_spec_dbl) && tmp_direct_hist_.size() != n) {
            tmp_direct_hist_.assign(n, acg_svgf::DirectHist{});
        }
        if (ext.ball_qreproj != 0u) {
            if (alb_.size() != n) alb_.assign(n, 0u);
            if (prev_alb_.size() != n) prev_alb_.assign(n, 0u);
        }

        CudaSvgfParams p{};
        p.linear_rgb = linear_rgb;
        p.gbuf = gbuf;
        p.static_safe = static_safe;
        p.disocclude = eff_disocclude;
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
        p.direct_rgb = use_direct_split ? ext.direct_rgb : nullptr;
        p.prev_direct_hist = use_ball_spec_dbl ? direct_hist_.data() : nullptr;
        p.direct_hist = use_direct_split ? (use_ball_spec_dbl ? tmp_direct_hist_.data() : direct_hist_.data()) : nullptr;
        p.tmp_direct_hist = use_wake_dir_bilat ? tmp_direct_hist_.data() : nullptr;
        p.ring_tag = ring_active ? ring_tag_.data() : nullptr;
        p.additive_rgb = ext.additive_rgb;
        p.led_owned = ext.led_owned;
        p.led_direct = ext.led_direct;
        p.curr_alb = (ext.ball_qreproj != 0u) ? alb_.data() : nullptr;
        p.prev_alb = (ext.ball_qreproj != 0u) ? prev_alb_.data() : nullptr;
        p.w = w_;
        p.h = h_;
        p.mode = mode;
        p.step = 1;
        p.static_alpha_min = static_alpha_min;
        const int adaptive_levels = (levels > 0)
            ? ((ext.adaptive_levels >= 6) ? 6
                : ((ext.adaptive_levels == 5) ? 5
                    : ((ext.adaptive_levels == 4) ? 4
                        : ((ext.adaptive_levels == 3) ? 3
                            : ((ext.adaptive_levels == 2) ? 2 : ((ext.adaptive_levels == 1) ? 1 : 0))))))
            : 0;
        p.has_prev = has_prev_ ? 1u : 0u;
        p.write_history = 0u;
        p.use_fp16 = UseFp16 ? 1u : 0u;
        p.skip_mask = 0u;
        p.glass_temporal = ext.glass_temporal ? 1 : 0;
        p.ball_temporal = ext.ball_temporal ? 1 : 0;
        p.ball_reproj = ball_reproj;
        p.adaptive_levels = adaptive_levels;
        p.direct_split_mode = direct_split_mode;
        p.direct_mid_mask = direct_mid_mask;
        p.direct_timber_top_only = direct_timber_top_only;
        p.ring_active = ring_active ? 1u : 0u;
        p.use_ring_no_l0_wb = ring_active ? 1u : 0u;
        p.flags_has_ball_adj = 1u;
        p.dw_mask = ext.disocclude_has_wake
            ? static_cast<std::uint8_t>(acg_svgf::kDisWakeMask | acg_svgf::kDisGeoUncover)
            : acg_svgf::kDisGeoUncover;
        p.ds4_clear_other = (adaptive_levels <= 0) ? 1u : 0u;
        std::uint32_t eff_lvl1_mask = gpu_adaptive_lvl1_mask(adaptive_levels, ext.adaptive_lvl1_mask);
        std::uint32_t eff_lvl0_mask = ext.adaptive_lvl0_mask;
        if (direct_split_mode >= 3) {
            eff_lvl0_mask &= ~direct_mid_mask;
            eff_lvl1_mask &= ~direct_mid_mask;
        } else if (direct_split_mode >= 1) {
            eff_lvl0_mask &= ~1u;
            if (direct_split_mode >= 2) eff_lvl1_mask &= ~1u;
        }
        p.adaptive_lvl1_mask = eff_lvl1_mask;
        p.adaptive_lvl0_mask = eff_lvl0_mask;
        p.glass_temporal_cap[0] = (ext.glass_temporal_cap[0] > 1) ? ext.glass_temporal_cap[0] : 1;
        p.glass_temporal_cap[1] = (ext.glass_temporal_cap[1] > 1) ? ext.glass_temporal_cap[1] : 1;
        p.glass_temporal_cap_extra[0] = ext.glass_temporal_cap_extra[0];
        p.glass_temporal_cap_extra[1] = ext.glass_temporal_cap_extra[1];
        for (int b = 0; b < 16; ++b) {
            p.ball_temporal_cap[b] = (ext.ball_temporal_cap[b] > 1) ? ext.ball_temporal_cap[b] : 1;
            p.ball_dx[b] = ball_dx ? ball_dx[b] : 0.f;
            p.ball_dy[b] = ball_dy ? ball_dy[b] : 0.f;
            const float ms = ext.ball_micro_scale[b];
            p.ball_micro_scale[b] = (std::isfinite(ms) && ms != 0.f) ? ms : 1.f;
        }
        p.any_other_ball_moving_mask = compute_any_other_ball_moving_mask(p.ball_reproj, ball_dx, ball_dy);
        p.tighten_timber_l0 = 0u;
        p.static_penumbra_mode = static_cast<std::uint8_t>(ext.static_penumbra_mode < 0 ? 0 : (ext.static_penumbra_mode > 5 ? 5 : ext.static_penumbra_mode));
        p.wake_ff_tight = ext.wake_ff_tight;
        p.disocclude_has_wake = ext.disocclude_has_wake;
        populate_wave21_svgf_params(p, ext);

        emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
            detail::kernel_body_demod(bx, by, tid, p);
        });
        if (ring_active) {
            emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                detail::kernel_body_ring_tag(bx, by, tid, p, rings);
            });
        }
        emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
            detail::kernel_body_temporal<UseFp16>(bx, by, tid, p, rings);
        });
        if (use_ball_spec_dbl) {
            direct_hist_.swap(tmp_direct_hist_);
            p.direct_hist = direct_hist_.data();
            p.prev_direct_hist = nullptr;
            p.tmp_direct_hist = use_wake_dir_bilat ? tmp_direct_hist_.data() : nullptr;
        }
        if (use_wake_dir_bilat) {
            emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                detail::kernel_body_wake_dir_bilat(bx, by, tid, p);
            });
            direct_hist_.swap(tmp_direct_hist_);
            p.direct_hist = direct_hist_.data();
            p.tmp_direct_hist = tmp_direct_hist_.data();
        }
        emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
            detail::kernel_body_short_hist<UseFp16>(bx, by, tid, p);
        });

        const bool compact_3x3 = (kernel_size == 3);
        const int sbase = (step_base == 3) ? 3 : 2;
        int step = 1;
        for (int lvl = 0; lvl < levels; ++lvl) {
            if (lvl == 2 && direct_split_mode >= 4 && static_safe != nullptr) {
                emu_launch_tiles(w_, h_, [&](int bx, int by, int tid) {
                    detail::kernel_body_ds4_l2_flags(bx, by, tid, p);
                });
            }
            p.step = step;
            p.write_history = (lvl == 0) ? 1u : 0u;
            p.skip_mask =
                (lvl >= 2 && direct_split_mode >= 4 && static_safe != nullptr) ? static_cast<std::uint8_t>(0x10u)
                : (adaptive_levels <= 0) ? static_cast<std::uint8_t>(0u)
                : (lvl == 0) ? ((adaptive_levels >= 2) ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u))
                             : static_cast<std::uint8_t>(0x10u);
            p.tighten_timber_l0 = (lvl == 0)
                ? ((direct_split_mode >= 3)
                    ? ((((direct_mid_mask & (1u << 2)) == 0u) && adaptive_levels >= 4)
                        ? static_cast<std::uint8_t>(1u) : static_cast<std::uint8_t>(0u))
                    : ((adaptive_levels >= 5 && !use_direct_split)
                        ? static_cast<std::uint8_t>(2u)
                        : ((adaptive_levels >= 4) ? static_cast<std::uint8_t>(1u) : static_cast<std::uint8_t>(0u))))
                : static_cast<std::uint8_t>(0u);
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
        if (!alb_.empty() && !prev_alb_.empty()) {
            if (ext.ball_qreproj != 0u) {
                prev_alb_.swap(alb_);
            } else {
                std::memset(prev_alb_.data(), 0, prev_alb_.size() * sizeof(std::uint32_t));
            }
        }
        has_prev_ = true;
        has_prev_var_pong_ = false;
        prev_direct_split_key_ = direct_split_key;
        last_levels_ = levels;
    }

    int w_ = 0, h_ = 0;
    bool has_prev_ = false;
    bool has_prev_var_pong_ = false;
    std::uint32_t prev_direct_split_key_ = 0u;
    int last_levels_ = 0;
    std::vector<acg_svgf::AtrousGeom> geom_, prev_geom_;
    std::vector<std::int16_t> mesh_id_, prev_mesh_id_;
    std::vector<acg_svgf::HistoryPixel> prev_hist_, next_hist_;
    std::vector<acg_svgf::AtrousColor> irrad_, ping_col32_, pong_col32_;
    std::vector<GpuColor16> ping_col16_, pong_col16_;
    std::vector<std::uint8_t> flags_;
    std::vector<float> grad_z_, ping_var_, pong_var_, smooth_var_;
    std::vector<std::uint8_t> disocclude_;
    std::vector<std::uint8_t> edge_wake_mask_;
    std::vector<acg_svgf::DirectHist> direct_hist_;
    std::vector<acg_svgf::DirectHist> tmp_direct_hist_;
    std::vector<std::uint8_t> ring_tag_;
    std::vector<std::uint32_t> alb_;
    std::vector<std::uint32_t> prev_alb_;
};

#endif // __CUDACC__ / ACG_CUDA_EMU
#endif // defined(__CUDACC__) || defined(ACG_CUDA_EMU)

} // namespace acg_svgf_cuda

#endif // ACG_SVGF_CUDA_CUH_INCLUDED

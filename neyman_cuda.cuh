#ifndef ACG_NEYMAN_CUDA_CUH_INCLUDED
#define ACG_NEYMAN_CUDA_CUH_INCLUDED

// Zero-host-sync, zero-RT-spill Online Display-Space Variance-Guided Neyman
// Sample Reallocation GPU Controller (sm_90 H100, <= 64 regs/thread, 0/0 spill, 0 bias).
//
// Core components:
//   1. Pure ACG_HD Reinhard-clamped perceptual Jacobian (CPU/GPU bit-identical, 0 SFU ops):
//        display_luma_slope(L) = clamp(12.92 / (1 + L)^2, 0.08, 3.0)
//      Preserves equal priority between curved LED-lit CushionCloth (L ~ 0.6..1.0) and
//      spatially-denoiseable dark Floor while compressing high-luma glare (L > 1.08),
//      and per-pixel display-space standard error estimator pixel_display_sigma(...)
//      with wake-floor safety (never trusts stale prev_var on uncover/wake/edge-penumbra),
//      un-owned LED bevel floor (>= 0.012f from frame 1), and strict exclusion of
//      glass, balls (mid >= 100), misses (mid < 0), and emissives (mid in {29, 30, 31}).
//   2. Two lightweight CUDA kernels (zero host synchronization):
//        - cuda_neyman_plan_kernel (__launch_bounds__(128, 4)): 1 warp = 1 8x4 pixel tile
//          via acg_launch::acg_tile_pixel, __shfl_down_sync warp reduction, per-pixel hot
//          promotion px_hot_spp[i] in {0, 4, 6, 8} (preserving disocclude floors), uniform
//          zero-divergence 8x4 tile budget tile_pass1_spp[tile_id] in {1, 2} (balanced) or
//          {1, 2, 3} (hq), and single warp-level atomicAdd telemetry into NeymanCtrl.
//        - cuda_neyman_update_dual_kernel (<<<1, 1>>>): 1-frame-lagged damped primal-dual
//          multiplier update S_{t+1} in [10, 600], online wake_sigma_ema (0.85/0.15 EMA),
//          and per-frame accumulator reset.
//   3. CudaNeymanState (#ifdef __CUDACC__): owns d_tile_pass1_spp (gx*gy*4 B),
//      d_px_hot_spp (w*h B), and d_ctrl (NeymanCtrl), with ensure / reset_async / plan_async.
//   4. plan_neyman_cpu(...): host/EMU reference sharing identical ACG_HD formulas for
//      check_soft_intervals.cpp unit and convergence testing.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <math.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "launch_map.h"
#include "svgf.h"

#ifdef __CUDACC__
#  include <cuda_runtime.h>
#endif

namespace acg_neyman {

// ---- Tunable Neyman controller constants (single source of truth for GPU & CPU) ----

constexpr float kSlopeMin = 0.08f;
constexpr float kSlopeMax = 3.0f;

constexpr float kUnownedBevelSigmaFloor = 0.012f;
constexpr float kDefaultWakeSigmaEma = 0.016f;
constexpr float kWakeSigmaMin = 0.008f;
constexpr float kWakeSigmaMax = 0.060f;
constexpr float kWakeEmaKeep = 0.85f;
constexpr float kWakeEmaNew = 0.15f;

constexpr float kTileLowMaxThresh = 1.35f;
constexpr float kHotPromoThresh = 2.6f;
constexpr float kHotTier6Thresh = 4.5f;
constexpr float kHotTier8Thresh = 6.8f;

constexpr float kDefaultDualScale = 260.0f;
constexpr float kDualScaleMin = 10.0f;
constexpr float kDualScaleMax = 600.0f;
constexpr float kDualStepMin = 0.85f;
constexpr float kDualStepMax = 1.18f;
constexpr float kDefaultTargetBudgetRatio = 0.85f;

constexpr std::uint8_t kWakeAllMask = static_cast<std::uint8_t>(
    acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeMask | acg_svgf::kDisWakeEdgePen);

// ---- Pure ACG_HD scalar & warp-tile indexing helpers ----

ACG_HD inline float neyman_min(float a, float b) noexcept { return a < b ? a : b; }
ACG_HD inline float neyman_max(float a, float b) noexcept { return a > b ? a : b; }
ACG_HD inline float neyman_max0(float x) noexcept { return x > 0.f ? x : 0.f; }
ACG_HD inline float neyman_clamp(float x, float lo, float hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}
ACG_HD inline int neyman_min_i(int a, int b) noexcept { return a < b ? a : b; }
ACG_HD inline int neyman_max_i(int a, int b) noexcept { return a > b ? a : b; }
ACG_HD inline int neyman_clamp_i(int x, int lo, int hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

ACG_HD inline bool neyman_isfinite(float v) noexcept {
#ifdef __CUDA_ARCH__
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
#else
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
#endif
}

ACG_HD inline float neyman_luma(float r, float g, float b) noexcept {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

// 8x4 warp-tile grid dimensions aligned to acg_launch::acg_tile_grid (16x8 blocks = 2x2 warps).
// Total 8x4 warp tiles = (2 * tg.gx) * (2 * tg.gy) = tg.gx * tg.gy * 4.
ACG_HD constexpr int warp_tile_stride_x(int w) noexcept {
    return acg_launch::acg_tile_grid(w, 1).gx * 2;
}

ACG_HD constexpr int warp_tile_stride_y(int h) noexcept {
    return acg_launch::acg_tile_grid(1, h).gy * 2;
}

ACG_HD constexpr std::size_t warp_tile_count(int w, int h) noexcept {
    const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w, h);
    return static_cast<std::size_t>(tg.gx) * static_cast<std::size_t>(tg.gy) * 4u;
}

// O(1) pixel -> 8x4 warp-tile index matching acg_launch::acg_tile_pixel:
//   wt_x = px >> 3 = (bx << 1) | (warp & 1),
//   wt_y = py >> 2 = (by << 1) | (warp >> 1).
ACG_HD constexpr int warp_tile_id(int px, int py, int tile_nx) noexcept {
    return (py >> 2) * tile_nx + (px >> 3);
}

// Phase-homogeneous amort-aligned warp-tile grid dimensions matching acg_launch::acg_tile_grid_amort
// and acg_launch::acg_tile_pixel_amort (for rt_amortize >= 3 with ACG_NEYMAN_AMORT_ALIGN=1).
// Each warp covers a 4-px horizontal strip x 8 even-or-odd rows where (px >> 2) and
// (((py >> 4) << 1) | (py & 1)) are constant across all 32 lanes of the warp.
ACG_HD constexpr int amort_warp_tile_stride_x(int w) noexcept {
    return acg_launch::acg_tile_grid_amort(w, 1).gx * 4;
}

ACG_HD constexpr int amort_warp_tile_stride_y(int h) noexcept {
    return acg_launch::acg_tile_grid_amort(1, h).gy;
}

ACG_HD constexpr std::size_t amort_warp_tile_count(int w, int h) noexcept {
    const acg_launch::TileGrid ag = acg_launch::acg_tile_grid_amort(w, h);
    return static_cast<std::size_t>(ag.gx) * static_cast<std::size_t>(ag.gy) * 4u;
}

// O(1) pixel -> amort-aligned warp-tile index matching acg_launch::acg_tile_pixel_amort:
//   wt_x_amort = px >> 2 = (tile_x << 2) | qx,
//   wt_y_amort = ((py >> 4) << 1) | (py & 1) = by_raw.
ACG_HD constexpr int warp_tile_id_amort(int px, int py, int tile_nx) noexcept {
    return (((py >> 4) << 1) | (py & 1)) * tile_nx + (px >> 2);
}

ACG_HD constexpr int warp_tile_id(int px, int py, int tile_nx, std::uint8_t amort_align) noexcept {
    return (amort_align != 0u) ? warp_tile_id_amort(px, py, tile_nx) : warp_tile_id(px, py, tile_nx);
}

// Static non-emissive, non-glass eligibility predicate:
// excludes glass (is_glass != 0), balls (mid >= 100), misses (mid < 0),
// and emissives / EdgeLamp AA halo / overhead Lamp (mid in {29, 30, 31}).
ACG_HD constexpr bool is_neyman_static_eligible(const acg_svgf::GBufferPixel& gb) noexcept {
    return (gb.is_glass == 0u) && (gb.mesh_id >= 0) && (gb.mesh_id < 29);
}

// ---- Display-Space Perceptual Jacobian & Neyman Error Estimator ----

// Reinhard-clamped perceptual Jacobian (CPU/GPU bit-identical, 0 SFU ops):
//   w(L) = clamp(12.92 / (1 + L)^2, kSlopeMin, kSlopeMax).
// Preserves full sensitivity on curved LED-lit CushionCloth (L ~ 0.6..1.0, hard to spatially
// denoise) relative to flat dark Floor (easily denoised by 3-scale KPCN2), while smoothly
// compressing high-luma specular/LED glare (L > 1.08 -> down to kSlopeMin = 0.08).
ACG_HD inline float display_luma_slope(float L) noexcept {
    if (L != L) return 1.0f; // NaN guard (neutral finite slope inside [kSlopeMin, kSlopeMax])
    if (L <= 0.0f) return kSlopeMax;
    if (L >= 1.0e4f) return kSlopeMin;
    const float inv1pL = 1.0f / (1.0f + L);
    return neyman_clamp(12.92f * inv1pL * inv1pL, kSlopeMin, kSlopeMax);
}

struct PixelSigmaEval {
    float sigma_disp;
    float raw_sigma;
    std::uint8_t is_wake;
    std::uint8_t raw_valid;
};

ACG_HD inline PixelSigmaEval eval_pixel_display_sigma(
    const acg_svgf::GBufferPixel& gb,
    float prev_luma,
    float prev_var,
    float prev_hlen,
    std::uint8_t dis_flg,
    std::uint8_t led_owned,
    std::uint8_t static_safe,
    float wake_sigma_ema) noexcept {
    if (!is_neyman_static_eligible(gb)) {
        return {0.f, 0.f, 0u, 0u};
    }
    const bool is_wake = ((dis_flg & kWakeAllMask) != 0u);
    const float w_disp = display_luma_slope(prev_luma);
    float alb_luma = 1.0f;
    if (gb.demodulate != 0u) {
        const float raw_alb = neyman_luma(gb.ar, gb.ag, gb.ab);
        alb_luma = neyman_isfinite(raw_alb) ? neyman_clamp(raw_alb, 0.02f, 1.0f) : 1.0f;
    }

    const bool fin_var = neyman_isfinite(prev_var) && (prev_var > 0.f);
    const float var_eff = fin_var ? neyman_min(prev_var, 100.0f) : 0.f;

    float h_eff = 1.0f;
    if (!is_wake && neyman_isfinite(prev_hlen) && prev_hlen > 1.0f) {
        // Match SVGF EMA effective temporal memory across static certification tiers.
        const float h_cap = (static_safe == 1u) ? 32.0f
                          : ((static_safe == 2u) ? 16.0f : 6.0f);
        h_eff = neyman_min(prev_hlen, h_cap);
    }

    const float raw_sigma = (var_eff > 0.f)
        ? (w_disp * alb_luma * sqrtf(var_eff / neyman_max(1.0f, h_eff)))
        : 0.f;
    float sigma_disp = raw_sigma;

    // CRITICAL WAKE SAFETY: never trust stale prev_var on uncover/wake/edge-penumbra pixels.
    if (is_wake) {
        const float ema_floor = (neyman_isfinite(wake_sigma_ema) && wake_sigma_ema > 0.f)
            ? wake_sigma_ema
            : kDefaultWakeSigmaEma;
        if (sigma_disp < ema_floor) sigma_disp = ema_floor;
    }

    // Conservative floor for un-owned static rail/bevel/pocket/cushion pixels so
    // non-LED-owned silhouettes and bevels immediately receive 4..6 spp from frame 1.
    if (gb.mesh_id > 0 && gb.mesh_id < 29 && led_owned == 0u) {
        if (sigma_disp < kUnownedBevelSigmaFloor) {
            sigma_disp = kUnownedBevelSigmaFloor;
        }
    }

    const bool raw_valid = fin_var && neyman_isfinite(prev_hlen) && (prev_hlen > 0.f);
    return {
        sigma_disp,
        raw_sigma,
        static_cast<std::uint8_t>(is_wake ? 1u : 0u),
        static_cast<std::uint8_t>(raw_valid ? 1u : 0u)
    };
}

ACG_HD inline float pixel_display_sigma(
    const acg_svgf::GBufferPixel& gb,
    float prev_luma,
    float prev_var,
    float prev_hlen,
    std::uint8_t dis_flg,
    std::uint8_t led_owned,
    std::uint8_t static_safe,
    float wake_sigma_ema) noexcept {
    return eval_pixel_display_sigma(
        gb, prev_luma, prev_var, prev_hlen, dis_flg, led_owned, static_safe, wake_sigma_ema).sigma_disp;
}

// Quantize per-pixel hot-queue promotion spp in {0, 4, 6, 8} (capped by max_hot_spp)
// while strictly preserving disocclude uncover/wake minimum floors.
ACG_HD inline std::uint8_t quantize_hot_spp(
    float n_i,
    int max_hot_spp,
    int max_tile_spp,
    int dis_min_spp) noexcept {
    int hot = 0;
    if (max_hot_spp >= 4 && neyman_isfinite(n_i) && n_i >= kHotPromoThresh) {
        hot = (n_i < kHotTier6Thresh) ? 4 : ((n_i < kHotTier8Thresh) ? 6 : 8);
        if (hot > max_hot_spp) hot = max_hot_spp;
    }
    if (dis_min_spp > 0) {
        if (hot > 0) {
            if (dis_min_spp > hot) hot = dis_min_spp;
        } else if (dis_min_spp > max_tile_spp) {
            hot = dis_min_spp;
        }
    }
    if (hot > 255) hot = 255;
    return static_cast<std::uint8_t>(hot > 0 ? hot : 0);
}

// Quantize uniform zero-divergence 8x4 warp-tile Pass1 budget in {1, 2} (balanced)
// or {1, 2, 3} (hq), dropping to 1 iff all non-hot static pixels in the warp tile are
// converged low-error (n_max < 1.35f && all_static_safe_and_led_owned).
// When fix_spp3_cliff != 0 and eff_base >= 3, provides a smooth 2-spp intermediate tier
// (n_mean < 1.85f && n_max < 2.25f) instead of jumping straight from 1 -> 3 spp.
ACG_HD inline std::uint8_t quantize_tile_pass1_spp(
    float n_max,
    float n_mean,
    std::uint32_t non_hot_count,
    bool all_safe_owned,
    int base_spp,
    int max_tile_spp,
    int tile_dis_min,
    std::uint8_t fix_spp3_cliff = 1u) noexcept {
    const int eff_max = neyman_clamp_i((max_tile_spp > 0) ? max_tile_spp : base_spp, 1, 4);
    const int eff_base = neyman_clamp_i(base_spp, 1, eff_max);
    int tile_spp = eff_base;
    if (non_hot_count > 0u) {
        if (fix_spp3_cliff != 0u && eff_base >= 3) {
            if (n_max < kTileLowMaxThresh && all_safe_owned) {
                tile_spp = 1;
            } else if (n_mean < 1.85f && n_max < 2.25f) {
                tile_spp = 2;
            } else {
                tile_spp = eff_base;
            }
        } else if (n_max < kTileLowMaxThresh && all_safe_owned) {
            tile_spp = 1;
        } else if (n_max >= kTileLowMaxThresh) {
            if (eff_base >= 2) {
                tile_spp = eff_base;
                if (eff_max >= 3 && n_mean >= 1.85f && tile_spp < 3) {
                    tile_spp = 3;
                }
            } else {
                tile_spp = (n_mean >= kTileLowMaxThresh && eff_max >= 2) ? 2 : 1;
            }
        } else {
            tile_spp = neyman_min_i(eff_base, neyman_min_i(2, eff_max));
        }
    }
    if (tile_dis_min > tile_spp) {
        tile_spp = neyman_min_i(tile_dis_min, eff_max);
    }
    return static_cast<std::uint8_t>(neyman_clamp_i(tile_spp, 1, eff_max));
}

// ---- GPU-resident controller state & __grid_constant__ launch parameters ----

struct alignas(16) NeymanCtrl {
    float dual_scale = kDefaultDualScale;           // S_t in [10, 600]
    float wake_sigma_ema = kDefaultWakeSigmaEma;    // Online EMA of observed wake sigma_disp
    float target_budget_ratio = kDefaultTargetBudgetRatio;
    float last_budget_ratio = 1.0f;                 // Previous frame B_actual / B_target

    unsigned long long planned_samples = 0ull;       // Current-frame warp-accumulated static samples
    unsigned long long planned_static_pixels = 0ull; // Current-frame eligible static pixel count
    unsigned long long last_planned_samples = 0ull;  // Snapshot saved before accumulator reset
    unsigned long long last_planned_static_pixels = 0ull;

    float wake_sigma_sum = 0.f;                     // Current-frame observed raw wake sigma sum
    unsigned int wake_sigma_count = 0u;             // Current-frame observed raw wake pixel count
    unsigned int hot_pixel_count = 0u;              // Current-frame promoted hot pixel count
    unsigned int tile_spp1_count = 0u;              // Current-frame 8x4 tiles quantized to 1 spp
    unsigned int last_hot_pixel_count = 0u;         // Snapshot saved before accumulator reset
    unsigned int last_tile_spp1_count = 0u;         // Snapshot saved before accumulator reset
    unsigned int frame_count = 0u;                  // Total dual updates completed
    unsigned int pad0 = 0u;
};

static_assert(std::is_trivially_copyable_v<NeymanCtrl> &&
              sizeof(NeymanCtrl) % 16 == 0 &&
              sizeof(NeymanCtrl) <= 4096,
              "NeymanCtrl must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

ACG_HD inline NeymanCtrl make_default_ctrl(
    float target_budget_ratio = kDefaultTargetBudgetRatio) noexcept {
    NeymanCtrl c{};
    c.dual_scale = kDefaultDualScale;
    c.wake_sigma_ema = kDefaultWakeSigmaEma;
    c.target_budget_ratio = (neyman_isfinite(target_budget_ratio) && target_budget_ratio > 0.f)
        ? neyman_clamp(target_budget_ratio, 0.25f, 4.0f)
        : kDefaultTargetBudgetRatio;
    c.last_budget_ratio = 1.0f;
    return c;
}

struct alignas(16) NeymanParams {
    // Device / host input buffers
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const acg_svgf::HistoryPixel* prev_hist = nullptr;
    const acg_svgf::DirectHist* prev_direct_hist = nullptr; // optional: direct-split linear radiance contribution
    const float* prev_var = nullptr;                        // optional: external variance floor/override
    const float* kpcn_var = nullptr;                        // optional: provenance-safe post-KPCN2 demodulated variance
    const std::uint8_t* disocclude = nullptr;
    const std::uint8_t* led_owned = nullptr;                // optional: Wave-19 LED ownership mask (nullptr => all owned)
    const std::uint8_t* static_safe = nullptr;
    const int* dis_budget_dev = nullptr;                    // optional: device [uncover_spp, wake_spp]

    // Output & controller buffers (auto-bound by CudaNeymanState::plan_async when null)
    std::uint8_t* tile_pass1_spp = nullptr;                 // gx * gy * 4 bytes (1 per 8x4 warp tile)
    std::uint8_t* px_hot_spp = nullptr;                     // w * h bytes (0 or {4, 6, 8} / disocclude floor)
    NeymanCtrl* ctrl = nullptr;

    // Frame dimensions & budget scalars
    int w = 0;
    int h = 0;
    int tile_nx = 0;                                        // warp_tile_stride_x(w) = 2 * tg.gx
    int base_spp = 2;
    int max_tile_spp = 2;                                   // 2 for balanced, 3 for hq
    int max_hot_spp = 6;                                    // 6 for balanced, 8 for hq
    int dis_uncover_spp = 0;
    int dis_wake_spp = 0;
    float target_budget_ratio = kDefaultTargetBudgetRatio;  // target static samples / (base_spp * static_px)
    float dual_scale_override = 0.f;                        // > 0 overrides ctrl->dual_scale
    float kpcn_var_weight = 0.f;                            // blend weight in [0, 1] for provenance-safe kpcn_var
    std::uint8_t has_prev = 0u;
    std::uint8_t fix_spp3_cliff = 1u;                       // 1 => smooth 2-spp intermediate tier when eff_base >= 3
    std::uint8_t amort_align = 0u;                          // 1 => align 32-lane warp tiles to acg_tile_pixel_amort (rt_amortize >= 3)
    std::uint8_t pad0 = 0u;
};

static_assert(std::is_trivially_copyable_v<NeymanParams> &&
              sizeof(NeymanParams) % 16 == 0 &&
              sizeof(NeymanParams) <= 4096,
              "NeymanParams must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

struct NeymanPlanView {
    const std::uint8_t* tile_pass1_spp = nullptr;
    const std::uint8_t* px_hot_spp = nullptr;
    int tile_nx = 0;
    int tile_ny = 0;
    std::uint8_t amort_align = 0u;
};

// Shared pure ACG_HD 1-frame-lagged primal-dual multiplier & wake EMA update.
ACG_HD inline void update_neyman_ctrl(
    NeymanCtrl& ctrl,
    int base_spp,
    float target_budget_ratio_override = 0.f) noexcept {
    const float ratio_cfg = (target_budget_ratio_override > 0.f && neyman_isfinite(target_budget_ratio_override))
        ? target_budget_ratio_override
        : ctrl.target_budget_ratio;
    const float eff_ratio = neyman_clamp(
        (ratio_cfg > 0.f && neyman_isfinite(ratio_cfg)) ? ratio_cfg : kDefaultTargetBudgetRatio,
        0.25f, 4.0f);
    const float eff_base = static_cast<float>((base_spp > 1) ? base_spp : 1);

    if (ctrl.planned_static_pixels > 0ull) {
        const float b_target = eff_ratio * eff_base * static_cast<float>(ctrl.planned_static_pixels);
        const float b_actual = neyman_max(1.0f, static_cast<float>(ctrl.planned_samples));
        const float step = neyman_clamp(sqrtf(b_target / b_actual), kDualStepMin, kDualStepMax);
        const float cur_s = (neyman_isfinite(ctrl.dual_scale) && ctrl.dual_scale > 0.f)
            ? ctrl.dual_scale
            : kDefaultDualScale;
        ctrl.dual_scale = neyman_clamp(cur_s * step, kDualScaleMin, kDualScaleMax);
        ctrl.last_budget_ratio = (b_target > 0.f) ? (b_actual / b_target) : 1.0f;
    }

    if (ctrl.wake_sigma_count > 0u && neyman_isfinite(ctrl.wake_sigma_sum) && ctrl.wake_sigma_sum > 0.f) {
        const float cur_wake = neyman_clamp(
            ctrl.wake_sigma_sum / static_cast<float>(ctrl.wake_sigma_count),
            kWakeSigmaMin, kWakeSigmaMax);
        const float old_ema = (neyman_isfinite(ctrl.wake_sigma_ema) && ctrl.wake_sigma_ema > 0.f)
            ? ctrl.wake_sigma_ema
            : kDefaultWakeSigmaEma;
        ctrl.wake_sigma_ema = neyman_clamp(
            kWakeEmaKeep * old_ema + kWakeEmaNew * cur_wake,
            kWakeSigmaMin, kWakeSigmaMax);
    }

    ctrl.last_planned_samples = ctrl.planned_samples;
    ctrl.last_planned_static_pixels = ctrl.planned_static_pixels;
    ctrl.last_hot_pixel_count = ctrl.hot_pixel_count;
    ctrl.last_tile_spp1_count = ctrl.tile_spp1_count;

    ctrl.planned_samples = 0ull;
    ctrl.planned_static_pixels = 0ull;
    ctrl.wake_sigma_sum = 0.f;
    ctrl.wake_sigma_count = 0u;
    ctrl.hot_pixel_count = 0u;
    ctrl.tile_spp1_count = 0u;
    ctrl.frame_count += 1u;
}

namespace detail {

struct PixelPlanSample {
    float n_non_hot;
    float wake_raw_sigma;
    std::uint8_t hot_spp;
    std::uint8_t dis_min_non_hot;
    std::uint8_t eligible;
    std::uint8_t non_hot_static;
    std::uint8_t safe_owned_ok; // 1 = does not block tile drop-to-1; 0 = blocks drop-to-1
    std::uint8_t wake_observed;
};

// Exact per-pixel Neyman evaluation shared between CUDA plan kernel and CPU reference.
ACG_HD inline PixelPlanSample eval_pixel_plan(
    std::size_t idx,
    const NeymanParams& p,
    float dual_scale,
    float wake_sigma_ema,
    int d_unc,
    int d_wake,
    int eff_max_tile) noexcept {
    PixelPlanSample out{0.f, 0.f, 0u, 0u, 0u, 0u, 1u, 0u};
    const acg_svgf::GBufferPixel gb = p.gbuf[idx];
    if (!is_neyman_static_eligible(gb)) {
        return out;
    }

    const std::uint8_t dis_flg = (p.disocclude != nullptr) ? p.disocclude[idx] : static_cast<std::uint8_t>(0u);
    const std::uint8_t owned = (p.led_owned != nullptr)
        ? static_cast<std::uint8_t>(p.led_owned[idx] != 0u ? 1u : 0u)
        : static_cast<std::uint8_t>(1u);
    const std::uint8_t ss = (p.static_safe != nullptr) ? p.static_safe[idx] : static_cast<std::uint8_t>(0u);

    float prev_luma = 0.f;
    float prev_var = 0.f;
    float prev_hlen = 0.f;
    if (p.has_prev != 0u && p.prev_hist != nullptr) {
        const acg_svgf::HistoryPixel hp = p.prev_hist[idx];
        if (neyman_isfinite(hp.history_len) && hp.history_len > 0.f) {
            prev_hlen = hp.history_len;
            const float m1 = (neyman_isfinite(hp.m1) && hp.m1 > 0.f) ? hp.m1 : 0.f;
            const float m2 = (neyman_isfinite(hp.m2) && hp.m2 > 0.f) ? hp.m2 : 0.f;
            prev_var = neyman_max0(m2 - m1 * m1);
            float tot_irrad_luma = m1;
            if (p.prev_direct_hist != nullptr) {
                const acg_svgf::DirectHist dh = p.prev_direct_hist[idx];
                if (neyman_isfinite(dh.len) && dh.len > 0.f) {
                    const float dl = neyman_luma(
                        neyman_isfinite(dh.r) ? neyman_max0(dh.r) : 0.f,
                        neyman_isfinite(dh.g) ? neyman_max0(dh.g) : 0.f,
                        neyman_isfinite(dh.b) ? neyman_max0(dh.b) : 0.f);
                    tot_irrad_luma += dl;
                }
            }
            float alb_luma = 1.0f;
            if (gb.demodulate != 0u) {
                const float raw_alb = neyman_luma(gb.ar, gb.ag, gb.ab);
                alb_luma = neyman_isfinite(raw_alb) ? neyman_clamp(raw_alb, 0.02f, 1.0f) : 1.0f;
            }
            prev_luma = tot_irrad_luma * alb_luma;
        }
    }
    if (p.prev_var != nullptr) {
        const float ev = p.prev_var[idx];
        if (neyman_isfinite(ev) && ev > prev_var) {
            prev_var = ev;
        }
    }
    if (p.has_prev != 0u && p.kpcn_var != nullptr &&
        neyman_isfinite(p.kpcn_var_weight) && p.kpcn_var_weight > 0.f) {
        const float kv = p.kpcn_var[idx];
        if (neyman_isfinite(kv) && kv >= 0.f) {
            const float kw = neyman_clamp(p.kpcn_var_weight, 0.f, 1.f);
            prev_var = (1.0f - kw) * prev_var + kw * neyman_min(kv, 100.0f);
        }
    }

    const PixelSigmaEval se = eval_pixel_display_sigma(
        gb, prev_luma, prev_var, prev_hlen, dis_flg, owned, ss, wake_sigma_ema);
    const float n_i = dual_scale * se.sigma_disp;

    int dis_min_spp = 0;
    if ((dis_flg & acg_svgf::kDisGeoUncover) != 0u && d_unc > dis_min_spp) dis_min_spp = d_unc;
    if ((dis_flg & acg_svgf::kDisWakeMask) != 0u && d_wake > dis_min_spp) dis_min_spp = d_wake;

    const std::uint8_t hot_spp = quantize_hot_spp(n_i, p.max_hot_spp, eff_max_tile, dis_min_spp);

    out.eligible = 1u;
    out.hot_spp = hot_spp;
    if (hot_spp == 0u) {
        out.non_hot_static = 1u;
        out.n_non_hot = neyman_isfinite(n_i) ? neyman_max0(n_i) : 0.f;
        out.dis_min_non_hot = static_cast<std::uint8_t>(neyman_clamp_i(dis_min_spp, 0, 255));
        // Require >= 2-frame history (non-zero variance DOF), static_safe == 1,
        // led_owned != 0, and no wake/uncover flag before collapsing a warp tile to 1 spp.
        const bool converged_safe =
            (ss == 1u) && (owned != 0u) && (se.is_wake == 0u) &&
            (prev_hlen >= 2.0f || (p.prev_var != nullptr && p.has_prev != 0u && prev_hlen > 0.f));
        out.safe_owned_ok = converged_safe ? 1u : 0u;
    }
    if (se.is_wake != 0u && se.raw_valid != 0u && se.raw_sigma > 0.f) {
        out.wake_raw_sigma = se.raw_sigma;
        out.wake_observed = 1u;
    }
    return out;
}

#ifdef __CUDACC__

__device__ __forceinline__ float warp_reduce_max_f32(float v) noexcept {
    constexpr unsigned kFullMask = 0xFFFFFFFFu;
    v = fmaxf(v, __shfl_down_sync(kFullMask, v, 16));
    v = fmaxf(v, __shfl_down_sync(kFullMask, v, 8));
    v = fmaxf(v, __shfl_down_sync(kFullMask, v, 4));
    v = fmaxf(v, __shfl_down_sync(kFullMask, v, 2));
    v = fmaxf(v, __shfl_down_sync(kFullMask, v, 1));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) noexcept {
    constexpr unsigned kFullMask = 0xFFFFFFFFu;
    v += __shfl_down_sync(kFullMask, v, 16);
    v += __shfl_down_sync(kFullMask, v, 8);
    v += __shfl_down_sync(kFullMask, v, 4);
    v += __shfl_down_sync(kFullMask, v, 2);
    v += __shfl_down_sync(kFullMask, v, 1);
    return v;
}

__device__ __forceinline__ std::uint32_t warp_reduce_sum_u32(std::uint32_t v) noexcept {
    constexpr unsigned kFullMask = 0xFFFFFFFFu;
    v += __shfl_down_sync(kFullMask, v, 16);
    v += __shfl_down_sync(kFullMask, v, 8);
    v += __shfl_down_sync(kFullMask, v, 4);
    v += __shfl_down_sync(kFullMask, v, 2);
    v += __shfl_down_sync(kFullMask, v, 1);
    return v;
}

__device__ __forceinline__ std::uint32_t warp_reduce_max_u32(std::uint32_t v) noexcept {
    constexpr unsigned kFullMask = 0xFFFFFFFFu;
    std::uint32_t o = __shfl_down_sync(kFullMask, v, 16); if (o > v) v = o;
    o = __shfl_down_sync(kFullMask, v, 8);  if (o > v) v = o;
    o = __shfl_down_sync(kFullMask, v, 4);  if (o > v) v = o;
    o = __shfl_down_sync(kFullMask, v, 2);  if (o > v) v = o;
    o = __shfl_down_sync(kFullMask, v, 1);  if (o > v) v = o;
    return v;
}

#endif // __CUDACC__

} // namespace detail

// ---- CUDA Kernels & GPU State Manager ----

#ifdef __CUDACC__

// Kernel 1: 8x4 warp-tile Neyman quantizer + per-pixel hot router.
// Launch with grid = acg_launch::acg_tile_grid(w, h), block = 128 threads (4 warps).
// Target sm_90 budget: <= 64 regs/thread, 0 B stack, 0/0 spill, 0 B smem.
template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void cuda_neyman_plan_kernel(const ACG_GRID_CONSTANT NeymanParams p) {
    if (!p.gbuf || !p.tile_pass1_spp || !p.px_hot_spp ||
        p.w <= 0 || p.h <= 0 || p.tile_nx <= 0) {
        return;
    }

    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int x = 0, y = 0;
    if (p.amort_align != 0u) {
        acg_launch::acg_tile_pixel_amort(bx, by, tid, x, y);
    } else {
        acg_launch::acg_tile_pixel(bx, by, tid, x, y);
    }
    const bool in_bounds = (x < p.w && y < p.h);

    const float dual_scale = (p.dual_scale_override > 0.f && neyman_isfinite(p.dual_scale_override))
        ? p.dual_scale_override
        : ((p.ctrl != nullptr && neyman_isfinite(p.ctrl->dual_scale) && p.ctrl->dual_scale > 0.f)
            ? p.ctrl->dual_scale
            : kDefaultDualScale);
    const float wake_ema = (p.ctrl != nullptr && neyman_isfinite(p.ctrl->wake_sigma_ema) && p.ctrl->wake_sigma_ema > 0.f)
        ? p.ctrl->wake_sigma_ema
        : kDefaultWakeSigmaEma;
    const int d_unc = (p.dis_budget_dev != nullptr) ? p.dis_budget_dev[0] : p.dis_uncover_spp;
    const int d_wake = (p.dis_budget_dev != nullptr) ? p.dis_budget_dev[1] : p.dis_wake_spp;
    const int eff_max_tile = neyman_clamp_i((p.max_tile_spp > 0) ? p.max_tile_spp : p.base_spp, 1, 4);

    detail::PixelPlanSample ps{0.f, 0.f, 0u, 0u, 0u, 0u, 1u, 0u};
    if (in_bounds) {
        const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(p.w) +
                                static_cast<std::size_t>(x);
        ps = detail::eval_pixel_plan(idx, p, dual_scale, wake_ema, d_unc, d_wake, eff_max_tile);
        p.px_hot_spp[idx] = ps.hot_spp;
    }

    // Full-warp 8x4 tile reduction (all 32 lanes participate unconditionally for ITS safety).
    constexpr unsigned kFullMask = 0xFFFFFFFFu;
    const bool all_safe_owned = (__all_sync(kFullMask, ps.safe_owned_ok != 0u) != 0);
    const std::uint32_t warp_non_hot_cnt = static_cast<std::uint32_t>(
        __popc(__ballot_sync(kFullMask, ps.non_hot_static != 0u)));
    const std::uint32_t warp_eligible_cnt = static_cast<std::uint32_t>(
        __popc(__ballot_sync(kFullMask, ps.eligible != 0u)));
    const std::uint32_t warp_hot_px = static_cast<std::uint32_t>(
        __popc(__ballot_sync(kFullMask, ps.hot_spp != 0u)));
    const std::uint32_t warp_wake_cnt = static_cast<std::uint32_t>(
        __popc(__ballot_sync(kFullMask, ps.wake_observed != 0u)));

    const float n_max = detail::warp_reduce_max_f32(ps.n_non_hot);
    const float n_sum = detail::warp_reduce_sum_f32(ps.n_non_hot);
    const std::uint32_t warp_hot_samples = detail::warp_reduce_sum_u32(
        static_cast<std::uint32_t>(ps.hot_spp));
    const std::uint32_t warp_dis_min = detail::warp_reduce_max_u32(
        static_cast<std::uint32_t>(ps.dis_min_non_hot));
    const float warp_wake_sum = (warp_wake_cnt > 0u)
        ? detail::warp_reduce_sum_f32(ps.wake_raw_sigma)
        : 0.f;

    if (lane == 0) {
        const float n_mean = (warp_non_hot_cnt > 0u)
            ? (n_sum / static_cast<float>(warp_non_hot_cnt))
            : 0.f;
        const std::uint8_t tile_spp = quantize_tile_pass1_spp(
            n_max, n_mean, warp_non_hot_cnt, all_safe_owned,
            p.base_spp, eff_max_tile, static_cast<int>(warp_dis_min), p.fix_spp3_cliff);

        int tile_id = 0;
        if (p.amort_align != 0u) {
            tile_id = by * p.tile_nx + (x >> 2);
        } else {
            const int wt_x = (bx << 1) | (warp & 1);
            const int wt_y = (by << 1) | (warp >> 1);
            tile_id = wt_y * p.tile_nx + wt_x;
        }
        p.tile_pass1_spp[tile_id] = tile_spp;

        if (p.ctrl != nullptr && warp_eligible_cnt > 0u) {
            const unsigned long long warp_samples =
                static_cast<unsigned long long>(warp_hot_samples) +
                static_cast<unsigned long long>(warp_non_hot_cnt) *
                    static_cast<unsigned long long>(tile_spp);
            atomicAdd(&p.ctrl->planned_samples, warp_samples);
            atomicAdd(&p.ctrl->planned_static_pixels, static_cast<unsigned long long>(warp_eligible_cnt));
            if (warp_hot_px > 0u) {
                atomicAdd(&p.ctrl->hot_pixel_count, warp_hot_px);
            }
            if (warp_non_hot_cnt > 0u && tile_spp == 1u) {
                atomicAdd(&p.ctrl->tile_spp1_count, 1u);
            }
            if (warp_wake_cnt > 0u) {
                atomicAdd(&p.ctrl->wake_sigma_sum, warp_wake_sum);
                atomicAdd(&p.ctrl->wake_sigma_count, warp_wake_cnt);
            }
        }
    }
}

// Kernel 2: 1-frame-lagged primal-dual multiplier & online wake_sigma_ema update (<<<1, 1>>>).
// Zero host synchronization. Target sm_90 budget: <= 32 regs/thread, 0 B stack, 0/0 spill.
template<int = 0>
__global__ ACG_LAUNCH_BOUNDS(32, 1)
void cuda_neyman_update_dual_kernel(
    NeymanCtrl* ctrl,
    int base_spp,
    float target_budget_ratio) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || ctrl == nullptr) return;
    update_neyman_ctrl(*ctrl, base_spp, target_budget_ratio);
}

class CudaNeymanState {
public:
    CudaNeymanState() = default;
    ~CudaNeymanState() { release(); }

    CudaNeymanState(const CudaNeymanState&) = delete;
    CudaNeymanState& operator=(const CudaNeymanState&) = delete;

    void release() noexcept {
        if (last_done_) {
            (void)cudaEventDestroy(last_done_);
            last_done_ = nullptr;
        }
        last_stream_ = nullptr;
        free_ptr(d_tile_pass1_spp_);
        free_ptr(d_px_hot_spp_);
        free_ptr(d_ctrl_);
        w_ = 0;
        h_ = 0;
        tile_nx_ = 0;
        tile_ny_ = 0;
        tile_count_ = 0u;
        n_ = 0u;
        initialized_ = false;
        has_pending_reset_ = false;
        pending_target_ratio_ = kDefaultTargetBudgetRatio;
    }

    void ensure(int w, int h) {
        if (w <= 0 || h <= 0) {
            release();
            return;
        }
        if (w == w_ && h == h_ && d_tile_pass1_spp_ && d_px_hot_spp_ && d_ctrl_) {
            return;
        }
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w, h);
        const acg_launch::TileGrid ag = acg_launch::acg_tile_grid_amort(w, h);
        if (tg.gy > acg_launch::kMaxGridDimY) {
            throw std::length_error("CudaNeymanState height exceeds CUDA 2D grid limit");
        }
        const bool keep_pending = has_pending_reset_;
        const float keep_ratio = pending_target_ratio_;
        release();
        w_ = w;
        h_ = h;
        tile_nx_ = tg.gx * 2;
        tile_ny_ = tg.gy * 2;
        const std::size_t reg_tiles = static_cast<std::size_t>(tg.gx) * static_cast<std::size_t>(tg.gy) * 4u;
        const std::size_t amort_tiles = static_cast<std::size_t>(ag.gx) * static_cast<std::size_t>(ag.gy) * 4u;
        tile_count_ = (amort_tiles > reg_tiles) ? amort_tiles : reg_tiles;
        if (tile_count_ > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("CudaNeymanState tile count exceeds signed 32-bit index limit");
        }
        n_ = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        try {
            alloc_buf(d_tile_pass1_spp_, tile_count_, "cudaMalloc(tile_pass1_spp)");
            alloc_buf(d_px_hot_spp_, n_, "cudaMalloc(px_hot_spp)");
            alloc_buf(d_ctrl_, 1u, "cudaMalloc(neyman_ctrl)");
        } catch (...) {
            release();
            throw;
        }
        initialized_ = false;
        has_pending_reset_ = keep_pending;
        pending_target_ratio_ = keep_ratio;
    }

    void reset_async(cudaStream_t stream = 0, float target_budget_ratio = kDefaultTargetBudgetRatio) {
        if (!d_ctrl_) {
            has_pending_reset_ = true;
            pending_target_ratio_ = target_budget_ratio;
            return;
        }
        wait_prev_stream(stream);
        h_init_ctrl_ = make_default_ctrl(target_budget_ratio);
        cuda_check(cudaMemcpyAsync(
            d_ctrl_, &h_init_ctrl_, sizeof(NeymanCtrl), cudaMemcpyHostToDevice, stream),
            "cudaMemcpyAsync(neyman_ctrl)");
        if (d_tile_pass1_spp_ && tile_count_ > 0u) {
            cuda_check(cudaMemsetAsync(d_tile_pass1_spp_, 1, tile_count_, stream),
                       "cudaMemsetAsync(tile_pass1_spp)");
        }
        if (d_px_hot_spp_ && n_ > 0u) {
            cuda_check(cudaMemsetAsync(d_px_hot_spp_, 0, n_, stream),
                       "cudaMemsetAsync(px_hot_spp)");
        }
        record_stream_done(stream);
        initialized_ = true;
        has_pending_reset_ = false;
        pending_target_ratio_ = h_init_ctrl_.target_budget_ratio;
    }

    NeymanPlanView plan_async(const NeymanParams& in_params, cudaStream_t stream = 0) {
        if (in_params.w <= 0 || in_params.h <= 0) {
            return {};
        }
        if (!in_params.gbuf) {
            throw std::invalid_argument("CudaNeymanState::plan_async requires non-null gbuf");
        }
        ensure(in_params.w, in_params.h);
        if (!initialized_) {
            const float init_ratio = has_pending_reset_
                ? pending_target_ratio_
                : in_params.target_budget_ratio;
            reset_async(stream, init_ratio);
        } else {
            wait_prev_stream(stream);
        }

        NeymanParams p = in_params;
        if (!p.tile_pass1_spp) p.tile_pass1_spp = d_tile_pass1_spp_;
        if (!p.px_hot_spp) p.px_hot_spp = d_px_hot_spp_;
        if (!p.ctrl) p.ctrl = d_ctrl_;
        const bool use_amort = (p.amort_align != 0u);
        const acg_launch::TileGrid tg = use_amort
            ? acg_launch::acg_tile_grid_amort(w_, h_)
            : acg_launch::acg_tile_grid(w_, h_);
        if (tg.gy > acg_launch::kMaxGridDimY) {
            throw std::length_error("CudaNeymanState amortized height exceeds CUDA 2D grid limit");
        }
        const int eff_tile_nx = use_amort ? (tg.gx * 4) : (tg.gx * 2);
        const int eff_tile_ny = use_amort ? tg.gy : (tg.gy * 2);
        if (static_cast<std::size_t>(eff_tile_nx) * static_cast<std::size_t>(eff_tile_ny) >
            static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::length_error("CudaNeymanState plan tile count exceeds signed 32-bit index limit");
        }
        tile_nx_ = eff_tile_nx;
        tile_ny_ = eff_tile_ny;
        p.tile_nx = eff_tile_nx;

        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy), 1u);
        const dim3 block(acg_launch::kTileBlockThreads, 1u, 1u);
        cuda_neyman_plan_kernel<<<grid, block, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "cuda_neyman_plan_kernel");

        if (p.ctrl != nullptr) {
            cuda_neyman_update_dual_kernel<<<1u, 1u, 0, stream>>>(
                p.ctrl, p.base_spp, p.target_budget_ratio);
            cuda_check(cudaGetLastError(), "cuda_neyman_update_dual_kernel");
        }
        record_stream_done(stream);
        return {p.tile_pass1_spp, p.px_hot_spp, eff_tile_nx, eff_tile_ny, p.amort_align};
    }

    // Optional opt-in telemetry readback for offline benchmarks/tests (never called per frame).
    NeymanCtrl readback_ctrl_sync(cudaStream_t stream = 0) const {
        NeymanCtrl out{};
        if (!d_ctrl_) return out;
        cuda_check(cudaMemcpyAsync(&out, d_ctrl_, sizeof(NeymanCtrl), cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync(ctrl_d2h)");
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(ctrl_d2h)");
        return out;
    }

    const std::uint8_t* tile_pass1_spp() const noexcept { return d_tile_pass1_spp_; }
    const std::uint8_t* px_hot_spp() const noexcept { return d_px_hot_spp_; }
    const NeymanCtrl* ctrl_device() const noexcept { return d_ctrl_; }
    NeymanCtrl* ctrl_device_mut() noexcept { return d_ctrl_; }
    int width() const noexcept { return w_; }
    int height() const noexcept { return h_; }
    int tile_nx() const noexcept { return tile_nx_; }
    int tile_ny() const noexcept { return tile_ny_; }
    std::size_t tile_count() const noexcept { return tile_count_; }
    bool ready() const noexcept {
        return w_ > 0 && h_ > 0 && d_tile_pass1_spp_ != nullptr &&
               d_px_hot_spp_ != nullptr && d_ctrl_ != nullptr;
    }

private:
    std::uint8_t* d_tile_pass1_spp_ = nullptr;
    std::uint8_t* d_px_hot_spp_ = nullptr;
    NeymanCtrl* d_ctrl_ = nullptr;
    NeymanCtrl h_init_ctrl_{};

    int w_ = 0;
    int h_ = 0;
    int tile_nx_ = 0;
    int tile_ny_ = 0;
    std::size_t tile_count_ = 0u;
    std::size_t n_ = 0u;
    bool initialized_ = false;
    bool has_pending_reset_ = false;
    float pending_target_ratio_ = kDefaultTargetBudgetRatio;
    cudaEvent_t last_done_ = nullptr;
    cudaStream_t last_stream_ = nullptr;

    void wait_prev_stream(cudaStream_t stream) {
        if (last_done_ && stream != last_stream_) {
            cuda_check(cudaStreamWaitEvent(stream, last_done_, 0), "cudaStreamWaitEvent");
        }
    }

    void record_stream_done(cudaStream_t stream) {
        if (!last_done_) {
            cuda_check(cudaEventCreateWithFlags(&last_done_, cudaEventDisableTiming), "cudaEventCreateWithFlags");
        }
        cuda_check(cudaEventRecord(last_done_, stream), "cudaEventRecord(last_done)");
        last_stream_ = stream;
    }

    static void cuda_check(cudaError_t err, const char* op) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("acg_neyman ") + op + ": " + cudaGetErrorString(err));
        }
    }

    template<class T>
    static void alloc_buf(T*& ptr, std::size_t count, const char* tag) {
        if (ptr || count == 0u) return;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T)), tag);
    }

    template<class T>
    static void free_ptr(T*& ptr) noexcept {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }
};

#endif // __CUDACC__

// ---- Host / EMU Reference Planner (bit-faithful to cuda_neyman_plan_kernel + update_dual) ----

inline NeymanPlanView plan_neyman_cpu(const NeymanParams& in_params, bool update_ctrl = true) {
    if (in_params.w <= 0 || in_params.h <= 0 ||
        !in_params.gbuf || !in_params.tile_pass1_spp || !in_params.px_hot_spp) {
        return {};
    }

    NeymanParams p = in_params;
    const bool use_amort = (p.amort_align != 0u);
    const acg_launch::TileGrid tg = use_amort
        ? acg_launch::acg_tile_grid_amort(p.w, p.h)
        : acg_launch::acg_tile_grid(p.w, p.h);
    const int tile_nx = use_amort ? (tg.gx * 4) : (tg.gx * 2);
    const int tile_ny = use_amort ? tg.gy : (tg.gy * 2);
    if (static_cast<std::size_t>(tile_nx) * static_cast<std::size_t>(tile_ny) >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("plan_neyman_cpu tile count exceeds signed 32-bit index limit");
    }
    p.tile_nx = tile_nx;

    const float dual_scale = (p.dual_scale_override > 0.f && neyman_isfinite(p.dual_scale_override))
        ? p.dual_scale_override
        : ((p.ctrl != nullptr && neyman_isfinite(p.ctrl->dual_scale) && p.ctrl->dual_scale > 0.f)
            ? p.ctrl->dual_scale
            : kDefaultDualScale);
    const float wake_ema = (p.ctrl != nullptr && neyman_isfinite(p.ctrl->wake_sigma_ema) && p.ctrl->wake_sigma_ema > 0.f)
        ? p.ctrl->wake_sigma_ema
        : kDefaultWakeSigmaEma;
    const int d_unc = (p.dis_budget_dev != nullptr) ? p.dis_budget_dev[0] : p.dis_uncover_spp;
    const int d_wake = (p.dis_budget_dev != nullptr) ? p.dis_budget_dev[1] : p.dis_wake_spp;
    const int eff_max_tile = neyman_clamp_i((p.max_tile_spp > 0) ? p.max_tile_spp : p.base_spp, 1, 4);

    // Unified 32-lane warp evaluator mirroring CUDA's 5-stage butterfly reduction (offsets 16,8,4,2,1)
    // so CPU reference FP32 rounding matches cuda_neyman_plan_kernel bit-for-bit on both layouts.
    auto eval_warp = [&](int bx, int by, int warp) {
        bool all_safe_owned = true;
        std::uint32_t non_hot_cnt = 0u;
        std::uint32_t eligible_cnt = 0u;
        std::uint32_t hot_px = 0u;
        std::uint32_t hot_samples = 0u;
        std::uint32_t tile_dis_min = 0u;
        std::uint32_t wake_cnt = 0u;
        float n_max = 0.f;
        float lane_n_sum[32]{};
        float lane_wake_sum[32]{};
        int x0_w = 0, y0_w = 0;

        for (int lane = 0; lane < 32; ++lane) {
            int x = 0, y = 0;
            const int tid = (warp << 5) | lane;
            if (use_amort) {
                acg_launch::acg_tile_pixel_amort(bx, by, tid, x, y);
            } else {
                acg_launch::acg_tile_pixel(bx, by, tid, x, y);
            }
            if (lane == 0) { x0_w = x; y0_w = y; }
            if (x >= p.w || y >= p.h) continue;
            const std::size_t idx =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(p.w) +
                static_cast<std::size_t>(x);
            const detail::PixelPlanSample ps =
                detail::eval_pixel_plan(idx, p, dual_scale, wake_ema, d_unc, d_wake, eff_max_tile);
            p.px_hot_spp[idx] = ps.hot_spp;

            if (ps.safe_owned_ok == 0u) all_safe_owned = false;
            if (ps.eligible != 0u) ++eligible_cnt;
            if (ps.non_hot_static != 0u) {
                ++non_hot_cnt;
                if (ps.n_non_hot > n_max) n_max = ps.n_non_hot;
                lane_n_sum[lane] = ps.n_non_hot;
                if (ps.dis_min_non_hot > tile_dis_min) tile_dis_min = ps.dis_min_non_hot;
            }
            if (ps.hot_spp != 0u) {
                ++hot_px;
                hot_samples += static_cast<std::uint32_t>(ps.hot_spp);
            }
            if (ps.wake_observed != 0u) {
                ++wake_cnt;
                lane_wake_sum[lane] = ps.wake_raw_sigma;
            }
        }
        (void)y0_w;
        for (int off : {16, 8, 4, 2, 1}) {
            for (int lane = 0; lane < off; ++lane) {
                lane_n_sum[lane] += lane_n_sum[lane + off];
                lane_wake_sum[lane] += lane_wake_sum[lane + off];
            }
        }
        const float n_mean = (non_hot_cnt > 0u) ? (lane_n_sum[0] / static_cast<float>(non_hot_cnt)) : 0.f;
        const std::uint8_t tile_spp = quantize_tile_pass1_spp(
            n_max, n_mean, non_hot_cnt, all_safe_owned,
            p.base_spp, eff_max_tile, static_cast<int>(tile_dis_min), p.fix_spp3_cliff);
        const int tile_id = use_amort
            ? (by * tile_nx + (x0_w >> 2))
            : (((by << 1) | (warp >> 1)) * tile_nx + ((bx << 1) | (warp & 1)));
        p.tile_pass1_spp[tile_id] = tile_spp;

        if (p.ctrl != nullptr && eligible_cnt > 0u) {
            p.ctrl->planned_samples +=
                static_cast<unsigned long long>(hot_samples) +
                static_cast<unsigned long long>(non_hot_cnt) *
                    static_cast<unsigned long long>(tile_spp);
            p.ctrl->planned_static_pixels += static_cast<unsigned long long>(eligible_cnt);
            p.ctrl->hot_pixel_count += hot_px;
            if (non_hot_cnt > 0u && tile_spp == 1u) {
                p.ctrl->tile_spp1_count += 1u;
            }
            if (wake_cnt > 0u) {
                p.ctrl->wake_sigma_sum += lane_wake_sum[0];
                p.ctrl->wake_sigma_count += wake_cnt;
            }
        }
    };

    for (int by = 0; by < tg.gy; ++by) {
        for (int bx = 0; bx < tg.gx; ++bx) {
            for (int warp = 0; warp < 4; ++warp) {
                eval_warp(bx, by, warp);
            }
        }
    }

    if (update_ctrl && p.ctrl != nullptr) {
        update_neyman_ctrl(*p.ctrl, p.base_spp, p.target_budget_ratio);
    }
    return {p.tile_pass1_spp, p.px_hot_spp, tile_nx, tile_ny, p.amort_align};
}

inline NeymanPlanView plan_neyman_cpu(
    const NeymanParams& in_params,
    NeymanCtrl& ctrl,
    std::vector<std::uint8_t>& out_tile_pass1_spp,
    std::vector<std::uint8_t>& out_px_hot_spp,
    bool update_ctrl = true) {
    if (in_params.w <= 0 || in_params.h <= 0 || !in_params.gbuf) {
        out_tile_pass1_spp.clear();
        out_px_hot_spp.clear();
        return {};
    }
    const std::size_t n_tiles = (in_params.amort_align != 0u)
        ? amort_warp_tile_count(in_params.w, in_params.h)
        : warp_tile_count(in_params.w, in_params.h);
    const std::size_t n_px = static_cast<std::size_t>(in_params.w) * static_cast<std::size_t>(in_params.h);
    out_tile_pass1_spp.assign(n_tiles, static_cast<std::uint8_t>(1u));
    out_px_hot_spp.assign(n_px, static_cast<std::uint8_t>(0u));

    NeymanParams p = in_params;
    p.tile_pass1_spp = out_tile_pass1_spp.data();
    p.px_hot_spp = out_px_hot_spp.data();
    p.ctrl = &ctrl;
    return plan_neyman_cpu(p, update_ctrl);
}

} // namespace acg_neyman

#endif // ACG_NEYMAN_CUDA_CUH_INCLUDED

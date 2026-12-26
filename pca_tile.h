#ifndef ACG_PCA_TILE_H_INCLUDED
#define ACG_PCA_TILE_H_INCLUDED

// Deep module: Per-tile local-light PCA basis construction, content-hashed disk cache,
// per-frame geometric candidate classification, and host/device (ACG_PCA_HD) strict online
// sparse-sample ridge / Trim-k / LOO-PRESS solver & tile reconstruction.
//
// Integrates Haifeng Liu's Strict Online Local-Light PCA optimization natively into the
// C++17 / CUDA main rendering path across all three scenes (Canonical S1, LHF S2, LHF Glow S3)
// with zero CUDA header dependencies in this file.

#include "scene.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#  include <omp.h>
#endif

#ifndef ACG_PCA_HD
#  if defined(__CUDACC__) || defined(__CUDA__)
#    define ACG_PCA_HD __host__ __device__
#  else
#    define ACG_PCA_HD
#  endif
#endif

namespace acg_pca {

static constexpr int kMaxK = 24;
static constexpr int kAnchorGridX = 8;
static constexpr int kAnchorGridY = 7;
static constexpr int kNumAnchors = kAnchorGridX * kAnchorGridY; // 56 border-inclusive uniform anchors
static constexpr std::uint32_t kCacheMagic = 0x41435043u;       // "ACPC"
static constexpr std::uint32_t kCacheSchemaVersion = 3u;

// Pixel role written by tile classification for Pass 1 / Pass 2 / Pass 3 dispatch.
static constexpr std::uint8_t kRoleNormal = 0u;           // Non-candidate pixel: trace full normal path
static constexpr std::uint8_t kRoleAnchor = 1u;           // Candidate interior tile anchor: trace in Pass 1
static constexpr std::uint8_t kRolePendingInterior = 2u;  // Candidate non-anchor: skip Pass 1; reconstruct or Pass 3 fallback

// Per-tile state written by classification and updated by Pass 2 solver.
static constexpr std::uint8_t kTileExact = 0u;
static constexpr std::uint8_t kTileCandidate = 1u;
static constexpr std::uint8_t kTileAccepted = 2u;
static constexpr std::uint8_t kTileFallback = 3u;

enum class GateMode : int {
    Press = 0,    // LOO-PRESS residual r_i / max(1 - h_ii, 0.15) (default: prevents in-sample overfitting)
    InSample = 1, // Raw in-sample residual (Haifeng prototype compatibility arm)
};

struct Options {
    int enabled = 0;         // 0=off (0-byte v1.1.1 parity), 1=strict online sparse PCA
    int tile_px = 0;         // 0=auto-scale by resolution (20@360p, 40@720p, 60@1080p)
    int k = 12;              // Basis rank (default 12; supports 1..24)
    int trim = 0;            // Robust Trim-k outlier drops (0=off unbiased default; <0=force off; 1..8=explicit)
    int guard = 1;           // 1=deterministic geometric glass-caustic / hard-wake tile guard
    int anchor_spp = 0;      // 0=auto (base_spp if SVGF=0; max(base_spp, 4) if SVGF=2)
    int force_mode = 0;      // 0=normal gate, 1=force reject all (P0 overhead), 2=force accept all
    GateMode gate = GateMode::Press;
    float threshold = -1.f;       // <0 => auto (0.065 for PRESS@SVGF=0, 0.06 for insample@SVGF=0, 0.11 for SVGF=2)
    float total_threshold = 0.f;  // <=0 => use threshold; >0 => relaxed total (direct+indirect) gate when dual_rhs
    float lambda_rel = 0.015f;    // Scale-normalized relative ridge lambda_eff = lambda_rel * trace(B^T B) / K
    std::string cache_dir = ".acg_pca_cache"; // "none" disables disk caching
    // Wave-19 Empirical-Bayes Restricted PCA++ (all default off -> 0-byte backward parity):
    int pca_plus = 0;               // 0=legacy PCA, >=1=Empirical-Bayes PCA++ (TempAnc + smooth EB ridge + guarded Trim-3)
    bool indirect_only = false;     // true: reconstruct linear_hdr (indirect+overhead) only; leave direct_hdr untouched
    bool unpeel_outer_felt = false; // true: allow pure outer-ring Felt tiles (still excluding LED rails / non-Felt border)
    float innov_thresh = 0.25f;     // Relative L2 Kalman innovation reset threshold (<=0 disables innovation reset)
    float eb_lam_min = 0.002f;      // Asymptotic smooth Empirical-Bayes ridge at L>=8 (decays smoothly from lambda_rel)
};

struct TileCoord {
    int tx = 0;
    int ty = 0;
    int x0 = 0;
    int y0 = 0;
};

struct ExBox {
    float x0 = 0.f;
    float y0 = 0.f;
    float x1 = 0.f;
    float y1 = 0.f;
};

// Reusable per-tile workspace for Trim-k Cholesky refit (~10 KB; lives in __shared__ on GPU, stack on CPU).
struct SolveScratch {
    float B_in[kNumAnchors * kMaxK];
    float h_in[kNumAnchors];
    float G[kMaxK * kMaxK];
    float L[kMaxK * kMaxK];
};

ACG_PCA_HD inline float fmax_hd(float a, float b) { return (a > b) ? a : b; }
ACG_PCA_HD inline float fmin_hd(float a, float b) { return (a < b) ? a : b; }
ACG_PCA_HD inline int imax_hd(int a, int b) { return (a > b) ? a : b; }
ACG_PCA_HD inline bool is_finite_hd(float v) {
#ifdef __CUDA_ARCH__
    return ::isfinite(v) != 0;
#else
    return std::isfinite(v);
#endif
}

// Resolve effective Trim-k count: default 0 (unbiased; Trim-k drops positive right-tail MC anchors
// causing slight downward energy bias unless explicitly opted in via ACG_PCA_TRIM=1..8).
ACG_PCA_HD inline int resolve_eff_trim(int trim, int pca_plus, int K) {
    (void)pca_plus;
    const int req = (trim > 0) ? trim : 0;
    return (req > 0 && req <= 8 && (kNumAnchors - req) > K + 4) ? req : 0;
}

// Smooth Empirical-Bayes adaptive relative ridge lambda(L): linearly decays from base_lam_rel
// at L<=1 down to eb_lam_min at L>=8 with zero discrete step flicker at history boundaries.
ACG_PCA_HD inline float effective_eb_lambda_rel(float base_lam_rel, float eb_lam_min, float anc_hist_len) {
    const float L = fmax_hd(1.f, anc_hist_len);
    const float t = fmin_hd(1.f, fmax_hd(0.f, (L - 1.f) * (1.f / 7.f)));
    const float lam_lo = (eb_lam_min > 0.f && eb_lam_min < base_lam_rel) ? eb_lam_min : base_lam_rel;
    return base_lam_rel * (1.f - t) + lam_lo * t;
}

// Temporal Kalman anchor EMA blend factor: 1/L for L in [1..16], floored at 1/16 (0.0625).
ACG_PCA_HD inline float temp_anc_alpha(float new_len) {
    const float clamped = fmin_hd(fmax_hd(1.f, new_len), 16.f);
    return fmax_hd(0.0625f, 1.f / clamped);
}

// Converged anchor-SPP decay tiers exposed to Pass 1:
//   0u: len < 4  -> keep full anchor_spp
//   1u: len in [4, 8) -> decay anchor_spp (e.g. 4 -> 2)
//   2u: len >= 8 -> decay anchor_spp further (e.g. 4 -> 1)
ACG_PCA_HD inline std::uint8_t classify_tile_convergence(float anc_hist_len) {
    if (anc_hist_len >= 8.f) return 2u;
    if (anc_hist_len >= 4.f) return 1u;
    return 0u;
}

ACG_PCA_HD inline int decayed_anchor_spp(int base_anchor_spp, std::uint8_t converged_tier) {
    if (base_anchor_spp <= 1 || converged_tier == 0u) return base_anchor_spp;
    if (converged_tier >= 2u) return imax_hd(1, base_anchor_spp >> 2);
    return imax_hd(1, base_anchor_spp >> 1);
}

ACG_PCA_HD inline int lookup_tile_id(
    const std::int16_t* grid_tile_id, int grid_nx, int grid_ny, int tile_px, int px, int py) {
    if (!grid_tile_id || tile_px <= 0) return -1;
    const int tx = px / tile_px;
    const int ty = py / tile_px;
    if (tx < 0 || tx >= grid_nx || ty < 0 || ty >= grid_ny) return -1;
    return static_cast<int>(grid_tile_id[ty * grid_nx + tx]);
}

struct KalmanDecision {
    bool reset = false;
    float new_len = 1.f;
    float new_var = 0.f;
    float alpha_anc = 1.f;
};

// Shared CPU/GPU Kalman innovation check for TempAnc (single source -> 0-ULP parity).
// Takes per-quadrant per-channel squared sums `quad_diff_ch[12]` / `quad_ref_ch[12]` (indexed
// [q * 3 + ch], directly from __shared__ on GPU -> guaranteed 0B .local stack frame).
ACG_PCA_HD inline KalmanDecision evaluate_kalman_innovation(
    bool use_dual, float prev_len, float prev_var, float innov_thresh,
    float diff2_pri, float ref2_pri, float diff2_sec, float ref2_sec,
    const float* quad_diff_ch, const float* quad_ref_ch) {
    KalmanDecision out{};
    if (!(prev_len > 0.f) || !is_finite_hd(prev_len)) {
        out.reset = true;
        return out;
    }
    const float min_b2 = 1e-4f * static_cast<float>(kNumAnchors);
    const float diff2_ind = use_dual ? diff2_sec : diff2_pri;
    const float ref2_ind = use_dual ? ref2_sec : ref2_pri;
    const bool stats_ok = is_finite_hd(diff2_pri) && is_finite_hd(ref2_pri) &&
                          (!use_dual || (is_finite_hd(diff2_sec) && is_finite_hd(ref2_sec)));
    if (!stats_ok) {
        out.reset = true;
        return out;
    }
    // Exact scalar Kalman innovation scaling sqrt(1 + 1/L) avoids false resets at L=1.
    const float inv_kscale = 1.f / sqrtf(1.f + 1.f / fmin_hd(fmax_hd(1.f, prev_len), 16.f));
    const float norm_ind = sqrtf(diff2_ind / fmax_hd(ref2_ind, min_b2)) * inv_kscale;
    if (!is_finite_hd(norm_ind)) {
        out.reset = true;
        return out;
    }
    bool trig = false;
    if (innov_thresh > 0.f) {
        if (use_dual) {
            const float norm_dir = sqrtf(diff2_pri / fmax_hd(ref2_pri, min_b2)) * inv_kscale;
            if (!is_finite_hd(norm_dir) || norm_dir > innov_thresh) trig = true;
        }
        if (!trig) {
            float sum_qd = 0.f, sum_qr = 0.f, max_q_rel = 0.f;
            for (int q = 0; q < 4; ++q) {
                const float qd = quad_diff_ch[q * 3 + 0] + quad_diff_ch[q * 3 + 1] + quad_diff_ch[q * 3 + 2];
                const float qr = quad_ref_ch[q * 3 + 0] + quad_ref_ch[q * 3 + 1] + quad_ref_ch[q * 3 + 2];
                if (!is_finite_hd(qd) || !is_finite_hd(qr)) {
                    trig = true;
                    break;
                }
                const float q_cnt = (q >= 2) ? 16.f : 12.f;
                const float min_qb2 = 1e-4f * q_cnt * q_cnt;
                const float q_rel = sqrtf(qd / fmax_hd(qr, min_qb2)) * inv_kscale;
                if (!is_finite_hd(q_rel)) {
                    trig = true;
                    break;
                }
                if (q_rel > max_q_rel) max_q_rel = q_rel;
                sum_qd += qd;
                sum_qr += qr;
            }
            if (!trig) {
                constexpr float kMinAllQB2 = 1e-4f * (2.f * 144.f + 2.f * 256.f); // 0.08f
                const float norm_q_rms = sqrtf(sum_qd / fmax_hd(sum_qr, kMinAllQB2)) * inv_kscale;
                const float var_gate = (prev_len >= 3.f && prev_var > 0.f && is_finite_hd(prev_var))
                    ? (3.f * sqrtf(prev_var)) : 0.f;
                const float ind_l2_gate = fmax_hd(2.5f * innov_thresh, var_gate);
                if (!is_finite_hd(norm_q_rms) ||
                    norm_q_rms > innov_thresh ||
                    max_q_rel > 1.4f * innov_thresh ||
                    norm_ind > ind_l2_gate) {
                    trig = true;
                }
            }
        }
    }
    if (trig) {
        out.reset = true;
        return out;
    }
    const float nl = fmin_hd(prev_len + 1.f, 256.f);
    const float cur_v = norm_ind * norm_ind;
    const float alpha_v = fmax_hd(0.125f, 1.f / fmin_hd(nl, 8.f));
    const float nv = (prev_len <= 1.f || !is_finite_hd(prev_var))
        ? cur_v : ((1.f - alpha_v) * prev_var + alpha_v * cur_v);
    out.reset = false;
    out.new_len = nl;
    out.new_var = is_finite_hd(nv) ? nv : 0.f;
    out.alpha_anc = temp_anc_alpha(nl);
    return out;
}

// Host-side temporal anchor runtime buffers for PCA++ (exact mirror of CudaPcaState TempAnc).
struct OnlinePcaRuntime {
    int num_tiles = 0;
    std::vector<float> anc_hist_dir;          // [num_tiles * 3 * kNumAnchors], layout [tid][ch][m]
    std::vector<float> anc_hist_ind;          // [num_tiles * 3 * kNumAnchors], layout [tid][ch][m]
    std::vector<float> anc_hist_len;          // [num_tiles]
    std::vector<float> anc_hist_var;          // [num_tiles]
    std::vector<std::uint8_t> tile_converged; // [num_tiles] 0: len<4, 1: 4<=len<8, 2: len>=8

    void allocate(int nt) {
        if (nt <= 0) {
            clear();
            return;
        }
        const std::size_t anc_sz = static_cast<std::size_t>(nt) * 3u * static_cast<std::size_t>(kNumAnchors);
        if (num_tiles == nt &&
            anc_hist_dir.size() == anc_sz &&
            anc_hist_ind.size() == anc_sz &&
            anc_hist_len.size() == static_cast<std::size_t>(nt) &&
            anc_hist_var.size() == static_cast<std::size_t>(nt) &&
            tile_converged.size() == static_cast<std::size_t>(nt)) {
            return;
        }
        num_tiles = nt;
        anc_hist_dir.assign(anc_sz, 0.f);
        anc_hist_ind.assign(anc_sz, 0.f);
        anc_hist_len.assign(static_cast<std::size_t>(nt), 0.f);
        anc_hist_var.assign(static_cast<std::size_t>(nt), 0.f);
        tile_converged.assign(static_cast<std::size_t>(nt), 0u);
    }

    void reset_history() {
        std::fill(anc_hist_len.begin(), anc_hist_len.end(), 0.f);
        std::fill(anc_hist_var.begin(), anc_hist_var.end(), 0.f);
        std::fill(tile_converged.begin(), tile_converged.end(), 0u);
    }

    void clear() {
        num_tiles = 0;
        anc_hist_dir.clear();
        anc_hist_ind.clear();
        anc_hist_len.clear();
        anc_hist_var.clear();
        tile_converged.clear();
    }
};

inline float effective_threshold(const Options& opt, int svgf_mode) {
    if (opt.threshold >= 0.f) return opt.threshold;
    if (svgf_mode > 0) return 0.11f;
    return (opt.gate == GateMode::Press) ? 0.065f : 0.060f;
}

inline int effective_anchor_spp(const Options& opt, int spp, int svgf_mode) {
    if (opt.anchor_spp > 0) return opt.anchor_spp;
    return (svgf_mode > 0) ? std::max(spp, 4) : spp;
}

ACG_PCA_HD inline int resolve_tile_px(int w, int h, int requested_tile_px) {
    if (requested_tile_px > 0) return imax_hd(8, requested_tile_px);
    // Keep physical patch size constant (~8 cm x 8 cm): 20@360p, 40@720p, 60@1080p.
    const int auto_t = ((h + 9) / 18);
    int t = (auto_t < 16) ? 16 : auto_t;
    // Round to nearest multiple of 4 so GPU 8x4 warps align cleanly.
    t = ((t + 2) / 4) * 4;
    if (t > w / 4) t = imax_hd(8, (w / 4) & ~3);
    if (t > h / 4) t = imax_hd(8, (h / 4) & ~3);
    return imax_hd(8, t);
}

ACG_PCA_HD inline void build_anchor_indices(int tile_px, int out_local_idx[kNumAnchors]) {
    // Border-inclusive 8x7 uniform grid inside [0, tile_px - 1]^2 (matches Haifeng's u56 exact layout at T=20).
    const float sx = (tile_px > 1) ? (float(tile_px - 1) / float(kAnchorGridX - 1)) : 0.f;
    const float sy = (tile_px > 1) ? (float(tile_px - 1) / float(kAnchorGridY - 1)) : 0.f;
    int idx = 0;
    for (int gy = 0; gy < kAnchorGridY; ++gy) {
        const int py = static_cast<int>(floorf(float(gy) * sy + 0.5f));
        for (int gx = 0; gx < kAnchorGridX; ++gx) {
            const int px = static_cast<int>(floorf(float(gx) * sx + 0.5f));
            out_local_idx[idx++] = py * tile_px + px;
        }
    }
}

// ============================================================================
// Pure C++17 / Host-Device FP32 Linear Algebra Primitives (K <= 24, M = 56)
// ============================================================================

// Exact inverse lower-triangular index map t in [0, K*(K+1)/2) -> (i, j) with 0 <= j <= i < K.
ACG_PCA_HD inline void tri_index_to_ij(int t, int& out_i, int& out_j) {
    int i = static_cast<int>(0.5f * (sqrtf(8.f * static_cast<float>(t) + 1.f) - 1.f));
    while ((i + 1) * (i + 2) <= 2 * t) ++i;
    while (i * (i + 1) > 2 * t) --i;
    out_i = i;
    out_j = t - ((i * (i + 1)) >> 1);
}

// Transpose host V_full from [tid][ch][loc][k] -> [tid][ch][k][loc] for 100% coalesced GPU reads.
inline void transpose_v_full_coalesced(
    const std::vector<float>& src_all, int num_tiles, int P, int K, std::vector<float>& dst_all) {
    dst_all.resize(src_all.size());
    const std::size_t ch_stride = static_cast<std::size_t>(P) * static_cast<std::size_t>(K);
    for (int tid = 0; tid < num_tiles; ++tid) {
        for (int ch = 0; ch < 3; ++ch) {
            const float* src = src_all.data() + (static_cast<std::size_t>(tid) * 3u + ch) * ch_stride;
            float* dst = dst_all.data() + (static_cast<std::size_t>(tid) * 3u + ch) * ch_stride;
            for (int loc = 0; loc < P; ++loc) {
                const float* srow = src + static_cast<std::size_t>(loc) * static_cast<std::size_t>(K);
                for (int k = 0; k < K; ++k) {
                    dst[static_cast<std::size_t>(k) * static_cast<std::size_t>(P) + static_cast<std::size_t>(loc)] = srow[k];
                }
            }
        }
    }
}

// In-place Cholesky factorization & multi-RHS solve on a pre-accumulated lower-triangular Gram
// matrix `gl` ([K * K], overwritten in place with L). Uses caller-provided `y_buf` ([K]) so GPU
// callers incur zero .local stack frame.
ACG_PCA_HD inline bool cholesky_factor_and_solve_inplace(
    int K, float lam_rel, float* gl,
    int n_rhs, const float* rhs_cols, float* c_out_0, float* c_out_1, float* y_buf) {
    float tr = 0.f;
    for (int i = 0; i < K; ++i) tr += gl[i * K + i];
    const float lam_eff = fmax_hd(1e-7f, lam_rel * (tr / static_cast<float>(K)));
    for (int i = 0; i < K; ++i) gl[i * K + i] += lam_eff;

    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            float sum = gl[i * K + j];
            for (int p = 0; p < j; ++p) sum -= gl[i * K + p] * gl[j * K + p];
            if (i == j) {
                if (!(sum > 1e-18f) || !is_finite_hd(sum)) return false;
                gl[i * K + j] = sqrtf(sum);
            } else {
                gl[i * K + j] = sum / gl[j * K + j];
            }
        }
    }
    for (int r = 0; r < n_rhs; ++r) {
        const float* rhs = rhs_cols + r * K;
        float* c_out = (r == 0) ? c_out_0 : c_out_1;
        for (int i = 0; i < K; ++i) {
            float sum = rhs[i];
            for (int p = 0; p < i; ++p) sum -= gl[i * K + p] * y_buf[p];
            y_buf[i] = sum / gl[i * K + i];
        }
        for (int i = K - 1; i >= 0; --i) {
            float sum = y_buf[i];
            for (int p = i + 1; p < K; ++p) sum -= gl[p * K + i] * c_out[p];
            const float val = sum / gl[i * K + i];
            if (!is_finite_hd(val)) return false;
            c_out[i] = val;
        }
    }
    return true;
}

// Single-anchor hat diagonal h_mm = ||L^{-1} b_m||^2 using caller-provided `z_buf` ([K]) for 0B stack.
ACG_PCA_HD inline float hat_diag_from_cholesky(int K, const float* gl, const float* bm, float* z_buf) {
    float hval = 0.f;
    for (int i = 0; i < K; ++i) {
        float sum = bm[i];
        for (int p = 0; p < i; ++p) sum -= gl[i * K + p] * z_buf[p];
        const float zi = sum / gl[i * K + i];
        z_buf[i] = zi;
        hval += zi * zi;
    }
    return hval;
}

// Solve SPD system G * X = rhs_cols for `n_rhs` columns (n_rhs in {1, 2}) and optionally
// compute hat diagonal h_ii = b_i^T G^{-1} b_i for each kept anchor in B_in (n_in x K).
// Delegates directly to cholesky_factor_and_solve_inplace + hat_diag_from_cholesky (single source).
ACG_PCA_HD inline bool cholesky_solve_multi_and_hat(
    int K, int n_in, const float* B_in, float lam_rel,
    int n_rhs, const float* rhs_cols, float* c_cols, float* h_diag_out,
    float* /*G*/, float* L) {
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = 0.f;
            for (int m = 0; m < n_in; ++m) s += B_in[m * K + i] * B_in[m * K + j];
            L[i * K + j] = s;
        }
    }
    float y[kMaxK];
    if (!cholesky_factor_and_solve_inplace(
            K, lam_rel, L, n_rhs, rhs_cols, c_cols, (n_rhs > 1) ? (c_cols + K) : nullptr, y)) {
        return false;
    }
    if (h_diag_out) {
        float z[kMaxK];
        for (int m = 0; m < n_in; ++m) {
            h_diag_out[m] = hat_diag_from_cholesky(K, L, B_in + m * K, z);
        }
    }
    return true;
}

// Solve one candidate tile (3 RGB channels, 1 or 2 RHS: total only, or [direct, indirect])
// from its M=56 traced anchor values.
// Layouts (for one tile t):
//   V_anchor: [3][M][K]
//   P_anchor: [3][K][M]  (precomputed (B^T B + lam_eff I)^{-1} B^T for trim=0 fast path)
//   h_diag:   [3][M]     (precomputed hat diag for trim=0 fast path)
//   anchor_primary:   [M][3]  (total radiance when !dual_rhs; direct radiance when dual_rhs)
//   anchor_secondary: [M][3]  (nullptr when !dual_rhs; indirect radiance when dual_rhs)
//   scratch:          required when trim > 0 (lives in __shared__ on GPU to avoid per-thread spills)
// Outputs:
//   coeffs_primary:   [3][K]
//   coeffs_secondary: [3][K]  (if dual_rhs)
//   out_rel_err:      relative residual used for gating
// Returns true iff tile is accepted (rel_err <= threshold and numerically clean).
ACG_PCA_HD inline bool solve_tile_online(
    int K, float lam_rel, int trim, int gate_mode, float threshold,
    const float* V_anchor, const float* P_anchor, const float* h_diag,
    const float* anchor_primary, const float* anchor_secondary,
    float* coeffs_primary, float* coeffs_secondary, float& out_rel_err,
    SolveScratch* scratch = nullptr, float total_threshold = 0.f,
    bool guarded_trim = false, float custom_lam_rel = -1.f) {
    const bool dual = (anchor_secondary != nullptr && coeffs_secondary != nullptr);
    const bool need_hat = (gate_mode == static_cast<int>(GateMode::Press));
    const int eff_trim = (trim > 0 && trim <= 8 && (kNumAnchors - trim) > K + 4 && scratch != nullptr) ? trim : 0;
    const bool use_guarded = guarded_trim && (eff_trim > 0);
    const float eff_lam = (custom_lam_rel > 0.f) ? custom_lam_rel : lam_rel;
    const bool use_custom_lam = (custom_lam_rel > 0.f) && (fabsf(eff_lam - lam_rel) > 1e-7f);
    if (use_custom_lam && scratch == nullptr) {
        out_rel_err = 1e9f;
        return false;
    }

    // Step 1: Fit on all M=56 anchors (fast O(K*M) P_anchor when eff_lam==lam_rel,
    // or exact Cholesky at smooth Empirical-Bayes eff_lam when use_custom_lam).
    float e2_total[kNumAnchors];
    for (int m = 0; m < kNumAnchors; ++m) e2_total[m] = 0.f;

    float r2_tot = 0.f, b2_tot = 0.f;
    float r2_dir = 0.f, b2_dir = 0.f;

    for (int ch = 0; ch < 3; ++ch) {
        const float* Bc = V_anchor + (ch * kNumAnchors * K);
        const float* Pc = P_anchor + (ch * K * kNumAnchors);
        const float* hc = h_diag + (ch * kNumAnchors);
        float c1[kMaxK], c2[kMaxK];

        if (!use_custom_lam) {
            for (int k = 0; k < K; ++k) {
                float s1 = 0.f, s2 = 0.f;
                const float* prow = Pc + k * kNumAnchors;
                for (int m = 0; m < kNumAnchors; ++m) {
                    const float pw = prow[m];
                    s1 += pw * anchor_primary[3 * m + ch];
                    if (dual) s2 += pw * anchor_secondary[3 * m + ch];
                }
                c1[k] = s1;
                if (dual) c2[k] = s2;
                coeffs_primary[ch * K + k] = s1;
                if (dual) coeffs_secondary[ch * K + k] = s2;
            }
        } else {
            float rhs_cols[2 * kMaxK];
            float c_cols[2 * kMaxK];
            for (int k = 0; k < K; ++k) {
                rhs_cols[k] = 0.f;
                if (dual) rhs_cols[K + k] = 0.f;
            }
            for (int m = 0; m < kNumAnchors; ++m) {
                const float b1 = anchor_primary[3 * m + ch];
                const float b2 = dual ? anchor_secondary[3 * m + ch] : 0.f;
                const float* brow = Bc + m * K;
                for (int k = 0; k < K; ++k) {
                    const float bv = brow[k];
                    scratch->B_in[m * K + k] = bv;
                    rhs_cols[k] += bv * b1;
                    if (dual) rhs_cols[K + k] += bv * b2;
                }
            }
            const bool need_hat_step1 = need_hat && (eff_trim == 0 || (use_guarded && dual));
            if (!cholesky_solve_multi_and_hat(
                    K, kNumAnchors, scratch->B_in, eff_lam, dual ? 2 : 1, rhs_cols, c_cols,
                    need_hat_step1 ? scratch->h_in : nullptr, scratch->G, scratch->L)) {
                out_rel_err = 1e9f;
                return false;
            }
            for (int k = 0; k < K; ++k) {
                c1[k] = c_cols[k];
                coeffs_primary[ch * K + k] = c_cols[k];
                if (dual) {
                    c2[k] = c_cols[K + k];
                    coeffs_secondary[ch * K + k] = c_cols[K + k];
                }
            }
            hc = scratch->h_in;
        }

        for (int m = 0; m < kNumAnchors; ++m) {
            const float* brow = Bc + m * K;
            float p1 = 0.f, p2 = 0.f;
            for (int k = 0; k < K; ++k) {
                p1 += brow[k] * c1[k];
                if (dual) p2 += brow[k] * c2[k];
            }
            const float b1 = anchor_primary[3 * m + ch];
            const float b2 = dual ? anchor_secondary[3 * m + ch] : 0.f;
            const float b_tot = dual ? (b1 + b2) : b1;
            const float r_tot = b_tot - (dual ? (p1 + p2) : p1);
            if (use_guarded && dual) {
                const float r_ind = b2 - p2;
                e2_total[m] += r_ind * r_ind;
            } else {
                e2_total[m] += r_tot * r_tot;
            }

            if (eff_trim == 0 || (use_guarded && dual)) {
                const float denom_h = need_hat ? fmax_hd(1.f - hc[m], 0.15f) : 1.f;
                if (eff_trim == 0) {
                    const float rt_g = r_tot / denom_h;
                    r2_tot += rt_g * rt_g;
                    b2_tot += b_tot * b_tot;
                }
                if (dual) {
                    const float rd_g = (b1 - p1) / denom_h;
                    r2_dir += rd_g * rd_g;
                    b2_dir += b1 * b1;
                }
            }
        }
    }

    // Step 2 (optional Robust Trim-k):
    // - Legacy (!use_guarded): drop top `eff_trim` anchors by total RGB residual and refit both channels.
    // - Guarded Trim-k (PCA++): drop top `eff_trim` indirect outliers ONLY from the indirect/total
    //   residual & indirect fit while preserving untrimmed direct coefficients & untrimmed rel_dir!
    if (eff_trim > 0) {
        if (use_guarded && dual && (!is_finite_hd(r2_dir) || !is_finite_hd(b2_dir))) {
            out_rel_err = 1e9f;
            return false;
        }
        for (int m = 0; m < kNumAnchors; ++m) {
            if (!is_finite_hd(e2_total[m])) {
                out_rel_err = 1e9f;
                return false;
            }
        }
        int drop_idx[8];
        for (int d = 0; d < eff_trim; ++d) {
            int best_m = -1;
            float best_v = -1.f;
            for (int m = 0; m < kNumAnchors; ++m) {
                bool already = false;
                for (int j = 0; j < d; ++j) if (drop_idx[j] == m) { already = true; break; }
                if (already) continue;
                if (e2_total[m] > best_v) { best_v = e2_total[m]; best_m = m; }
            }
            if (best_m < 0) {
                out_rel_err = 1e9f;
                return false;
            }
            drop_idx[d] = best_m;
        }
        int keep[kNumAnchors];
        int n_in = 0;
        for (int m = 0; m < kNumAnchors; ++m) {
            bool dropped = false;
            for (int d = 0; d < eff_trim; ++d) if (drop_idx[d] == m) { dropped = true; break; }
            if (!dropped) keep[n_in++] = m;
        }
        if (n_in != kNumAnchors - eff_trim) {
            out_rel_err = 1e9f;
            return false;
        }

        r2_tot = b2_tot = 0.f;
        if (!use_guarded) {
            r2_dir = b2_dir = 0.f;
        }
        float* const B_in = scratch->B_in;
        float* const h_in = scratch->h_in;
        float rhs_cols[2 * kMaxK];
        float c_cols[2 * kMaxK];
        const bool refit_ind_only = (use_guarded && dual);
        const int n_rhs = (!refit_ind_only && dual) ? 2 : 1;

        for (int ch = 0; ch < 3; ++ch) {
            const float* Bc = V_anchor + (ch * kNumAnchors * K);
            for (int k = 0; k < K; ++k) {
                rhs_cols[k] = 0.f;
                if (n_rhs == 2) rhs_cols[K + k] = 0.f;
            }
            for (int ii = 0; ii < n_in; ++ii) {
                const int m = keep[ii];
                const float b1 = anchor_primary[3 * m + ch];
                const float b2 = dual ? anchor_secondary[3 * m + ch] : 0.f;
                const float* brow = Bc + m * K;
                for (int k = 0; k < K; ++k) {
                    const float bv = brow[k];
                    B_in[ii * K + k] = bv;
                    if (refit_ind_only) {
                        rhs_cols[k] += bv * b2;
                    } else {
                        rhs_cols[k] += bv * b1;
                        if (dual) rhs_cols[K + k] += bv * b2;
                    }
                }
            }
            if (!cholesky_solve_multi_and_hat(K, n_in, B_in, eff_lam, n_rhs, rhs_cols, c_cols,
                                              need_hat ? h_in : nullptr, scratch->G, scratch->L)) {
                out_rel_err = 1e9f;
                return false;
            }
            if (refit_ind_only) {
                for (int k = 0; k < K; ++k) coeffs_secondary[ch * K + k] = c_cols[k];
            } else {
                for (int k = 0; k < K; ++k) {
                    coeffs_primary[ch * K + k] = c_cols[k];
                    if (dual) coeffs_secondary[ch * K + k] = c_cols[K + k];
                }
            }
            const float* const c1_ch = coeffs_primary + ch * K;
            const float* const c2_ch = dual ? (coeffs_secondary + ch * K) : nullptr;
            for (int ii = 0; ii < n_in; ++ii) {
                const int m = keep[ii];
                const float* brow = B_in + ii * K;
                float p1 = 0.f, p2 = 0.f;
                for (int k = 0; k < K; ++k) {
                    p1 += brow[k] * c1_ch[k];
                    if (dual) p2 += brow[k] * c2_ch[k];
                }
                const float b1 = anchor_primary[3 * m + ch];
                const float b_tot = dual ? (b1 + anchor_secondary[3 * m + ch]) : b1;
                const float r_tot = b_tot - (dual ? (p1 + p2) : p1);
                const float denom_h = need_hat ? fmax_hd(1.f - h_in[ii], 0.15f) : 1.f;
                const float rt_g = r_tot / denom_h;
                r2_tot += rt_g * rt_g;
                b2_tot += b_tot * b_tot;
                if (dual && !use_guarded) {
                    const float rd_g = (b1 - p1) / denom_h;
                    r2_dir += rd_g * rd_g;
                    b2_dir += b1 * b1;
                }
            }
        }
    }

    // Reject any overflowed/non-finite accumulated energy before division (guards 1e19f -> Inf -> rel=0).
    if (!is_finite_hd(r2_tot) || !is_finite_hd(b2_tot) ||
        (dual && (!is_finite_hd(r2_dir) || !is_finite_hd(b2_dir)))) {
        out_rel_err = 1e9f;
        return false;
    }
    // Denominator floor avoids false-accepting near-zero tiles with nonzero residual.
    const float min_b2 = 1e-4f * static_cast<float>(kNumAnchors);
    const float rel_tot = sqrtf(r2_tot / fmax_hd(b2_tot, min_b2));
    // Only relax the total (direct+indirect) gate when the direct channel is informative (b2_dir > min_b2)
    // and total_threshold strictly exceeds threshold; dark/shadowed tiles keep the strict threshold.
    const bool has_direct_anchor = dual && (b2_dir > min_b2);
    const float eff_tot_th = (has_direct_anchor && total_threshold > threshold) ? total_threshold : threshold;
    bool ok = is_finite_hd(rel_tot) && (rel_tot <= eff_tot_th);
    float rel = rel_tot;
    if (has_direct_anchor) {
        const float rel_dir = sqrtf(r2_dir / b2_dir);
        if (!is_finite_hd(rel_dir)) {
            out_rel_err = 1e9f;
            return false;
        }
        if (rel_dir > threshold) ok = false;
        const float scaled_tot = (threshold > 0.f && eff_tot_th > threshold)
            ? (rel_tot * (threshold / eff_tot_th)) : rel_tot;
        rel = (rel_dir > scaled_tot) ? rel_dir : scaled_tot;
    }
    out_rel_err = is_finite_hd(rel) ? rel : 1e9f;
    return ok && is_finite_hd(rel);
}

// ============================================================================
// Host-Side FP64 Subspace-Iteration SVD + Scene-Aware Local-Light Basis Builder
// ============================================================================

namespace detail {

struct Shell {
    float r;
    int n_ang;
    float ys[3];
    int n_y;
};

static constexpr Shell kLocalShells[] = {
    {0.06f, 16, {0.015f, 0.043f, 0.075f}, 3},  // 48
    {0.11f, 20, {0.015f, 0.043f, 0.075f}, 3},  // 60
    {0.18f, 24, {0.020f, 0.050f, 0.085f}, 3},  // 72
    {0.30f, 24, {0.025f, 0.060f, 0.100f}, 3},  // 72
    {0.50f, 24, {0.030f, 0.075f, 0.150f}, 3},  // 72
    {0.85f, 20, {0.050f, 0.150f, 0.350f}, 3},  // 60
    {1.50f,  8, {0.600f, 1.400f, 0.000f}, 2},  // 16
};

struct LocalLight {
    Vec pos;
    float weight;
    int edge_lamp_idx = -1;
};

inline std::vector<LocalLight> build_scene_local_lights(float cx, float cz) {
    using namespace acg_scene_detail;
    std::vector<LocalLight> lights;
    lights.reserve(430);
    if constexpr (edge_light_gain > 0.f) {
        for (int i = 0; i < 4; ++i) {
            lights.push_back({edge_line_sample(i, 0.15f), 4.0f, i});
            lights.push_back({edge_line_sample(i, 0.50f), 4.0f, i});
            lights.push_back({edge_line_sample(i, 0.85f), 4.0f, i});
        }
    }
    if constexpr (main_light_gain > 0.f) {
        // Primary weight on S1 Canonical; moderate weight on S2/S3 LHF so weak top light doesn't crowd edge bars.
        const float w_top = (edge_light_gain > 0.f) ? 2.0f : 4.0f;
        for (int iz = -1; iz <= 1; ++iz) {
            for (int ix = -1; ix <= 1; ++ix) {
                Vec lp{0.75f * float(ix) * light_hx, light_y, light_z + 0.75f * float(iz) * light_hz};
                lights.push_back({lp, w_top, -1});
            }
        }
    }
    lights.push_back({point_light_position, 1.0f, -1});
    for (const auto& s : kLocalShells) {
        for (int yi = 0; yi < s.n_y; ++yi) {
            const float y = s.ys[yi];
            for (int ai = 0; ai < s.n_ang; ++ai) {
                const float ang = (2.f * pi * static_cast<float>(ai)) / static_cast<float>(s.n_ang);
                float lx = cx + s.r * std::cos(ang);
                float lz = cz + s.r * std::sin(ang);
                if (y < 0.25f) {
                    lx = std::clamp(lx, -(table_nose_x - 0.02f), table_nose_x - 0.02f);
                    lz = std::clamp(lz, -(table_nose_z - 0.02f), table_nose_z - 0.02f);
                }
                lights.push_back({Vec{lx, y, lz}, 0.5f, -1});
            }
        }
    }
    return lights;
}

inline std::uint64_t fnv1a_update(std::uint64_t h, const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

template<typename T>
inline void fnv1a_pod(std::uint64_t& h, const T& v) {
    h = fnv1a_update(h, &v, sizeof(T));
}

// Symmetric Jacobi eigensolver for small dense r x r symmetric matrix S (FP64, r <= 40).
// Sorts eigenvalues descending and returns eigenvectors as columns of E (r x r, row-major E[row*r + col]).
inline void jacobi_sym_eigen_desc(int r, std::vector<double>& S, std::vector<double>& eigvals, std::vector<double>& E) {
    E.assign(static_cast<std::size_t>(r) * r, 0.0);
    for (int i = 0; i < r; ++i) E[i * r + i] = 1.0;

    const int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < r; ++p) {
            for (int q = p + 1; q < r; ++q) {
                const double apq = S[p * r + q];
                const double abs_apq = std::abs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq <= 1e-15) continue;
                const double app = S[p * r + p];
                const double aqq = S[q * r + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                const double h = s / (1.0 + c);

                S[p * r + p] = app - t * apq;
                S[q * r + q] = aqq + t * apq;
                S[p * r + q] = 0.0;
                S[q * r + p] = 0.0;
                for (int i = 0; i < r; ++i) {
                    if (i == p || i == q) continue;
                    const double aip = S[i * r + p];
                    const double aiq = S[i * r + q];
                    const double nip = aip - s * (aiq + h * aip);
                    const double niq = aiq + s * (aip - h * aiq);
                    S[i * r + p] = S[p * r + i] = nip;
                    S[i * r + q] = S[q * r + i] = niq;
                }
                for (int i = 0; i < r; ++i) {
                    const double eip = E[i * r + p];
                    const double eiq = E[i * r + q];
                    E[i * r + p] = eip - s * (eiq + h * eip);
                    E[i * r + q] = eiq + s * (eip - h * eiq);
                }
            }
        }
        if (max_off <= 1e-14) break;
    }

    std::vector<int> order(r);
    for (int i = 0; i < r; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return S[a * r + a] > S[b * r + b];
    });
    eigvals.resize(r);
    std::vector<double> E_sorted(static_cast<std::size_t>(r) * r, 0.0);
    for (int j = 0; j < r; ++j) {
        const int src = order[j];
        eigvals[j] = std::max(0.0, S[src * r + src]);
        for (int i = 0; i < r; ++i) E_sorted[i * r + j] = E[i * r + src];
    }
    E.swap(E_sorted);
}

// Re-orthonormalize columns of Q (rows x cols, row-major) using twice-iterated Modified Gram-Schmidt.
// Returns effective rank (number of non-zero orthonormal columns).
inline int mgs_orthonormalize(int rows, int cols, double* Q) {
    int rank = 0;
    for (int j = 0; j < cols; ++j) {
        // Two passes of MGS guarantee ||Q^T Q - I|| < 1e-14 even for ill-conditioned inputs.
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < rank; ++k) {
                double dot = 0.0;
                for (int i = 0; i < rows; ++i) dot += Q[i * cols + k] * Q[i * cols + j];
                for (int i = 0; i < rows; ++i) Q[i * cols + j] -= dot * Q[i * cols + k];
            }
        }
        double n2 = 0.0;
        for (int i = 0; i < rows; ++i) {
            const double v = Q[i * cols + j];
            n2 += v * v;
        }
        if (n2 > 1e-24) {
            const double inv = 1.0 / std::sqrt(n2);
            for (int i = 0; i < rows; ++i) Q[i * cols + rank] = Q[i * cols + j] * inv;
            ++rank;
        }
    }
    for (int j = rank; j < cols; ++j)
        for (int i = 0; i < rows; ++i) Q[i * cols + j] = 0.0;
    return rank;
}

// Exact top-K right singular vectors V (P x K, row-major) of A (L x P, row-major) via
// deterministic FP64 block subspace iteration (Rayleigh-Ritz + twice-MGS QR).
// Handles BOTH L <= P and L > P identically, O(L * P * r) per sweep (~50x faster than full Jacobi).
inline void compute_top_k_right_singular_vectors(
    int L, int P, int K, const double* A, float* V_out, double* svals_out = nullptr) {
    const int max_rank = std::min(L, P);
    const int eff_k = std::min(K, max_rank);
    const int r = std::min(max_rank, std::min(eff_k + 14, 38));

    std::fill(V_out, V_out + static_cast<std::size_t>(P) * K, 0.f);
    if (svals_out) std::fill(svals_out, svals_out + K, 0.0);
    if (eff_k <= 0 || L <= 0 || P <= 0) return;

    // Deterministic initial subspace Q (P x r) seeded by splitmix64.
    std::vector<double> Q(static_cast<std::size_t>(P) * r, 0.0);
    std::uint64_t st = 0x9e3779b97f4a7c15ull ^ (static_cast<std::uint64_t>(L) << 32) ^ static_cast<std::uint64_t>(P);
    auto next_u = [&]() -> double {
        st += 0x9e3779b97f4a7c15ull;
        std::uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z = z ^ (z >> 31);
        return (static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    };
    for (int i = 0; i < P; ++i)
        for (int j = 0; j < r; ++j)
            Q[i * r + j] = next_u();
    int cur_r = mgs_orthonormalize(P, r, Q.data());
    if (cur_r == 0) return;

    std::vector<double> Y(static_cast<std::size_t>(L) * r, 0.0);
    // 5 power iterations (A^T A)^5 on oversampled subspace r = K+14 converges top-K singular values to < 1e-11.
    constexpr int kPowerIters = 5;
    for (int iter = 0; iter < kPowerIters; ++iter) {
        // Y = A * Q  (L x r)
        std::fill(Y.begin(), Y.end(), 0.0);
        for (int li = 0; li < L; ++li) {
            const double* arow = A + static_cast<std::size_t>(li) * P;
            double* yrow = Y.data() + static_cast<std::size_t>(li) * r;
            for (int p = 0; p < P; ++p) {
                const double av = arow[p];
                if (av == 0.0) continue;
                const double* qrow = Q.data() + static_cast<std::size_t>(p) * r;
                for (int j = 0; j < cur_r; ++j) yrow[j] += av * qrow[j];
            }
        }
        cur_r = mgs_orthonormalize(L, r, Y.data());
        if (cur_r == 0) return;

        // Q = A^T * Y  (P x r)
        std::fill(Q.begin(), Q.end(), 0.0);
        for (int li = 0; li < L; ++li) {
            const double* arow = A + static_cast<std::size_t>(li) * P;
            const double* yrow = Y.data() + static_cast<std::size_t>(li) * r;
            for (int p = 0; p < P; ++p) {
                const double av = arow[p];
                if (av == 0.0) continue;
                double* qrow = Q.data() + static_cast<std::size_t>(p) * r;
                for (int j = 0; j < cur_r; ++j) qrow[j] += av * yrow[j];
            }
        }
        cur_r = mgs_orthonormalize(P, r, Q.data());
        if (cur_r == 0) return;
    }

    // Final Rayleigh-Ritz projection: B = A * Q (L x cur_r), S = B^T B (cur_r x cur_r).
    std::vector<double> B(static_cast<std::size_t>(L) * cur_r, 0.0);
    for (int li = 0; li < L; ++li) {
        const double* arow = A + static_cast<std::size_t>(li) * P;
        double* brow = B.data() + static_cast<std::size_t>(li) * cur_r;
        for (int p = 0; p < P; ++p) {
            const double av = arow[p];
            if (av == 0.0) continue;
            const double* qrow = Q.data() + static_cast<std::size_t>(p) * r;
            for (int j = 0; j < cur_r; ++j) brow[j] += av * qrow[j];
        }
    }
    std::vector<double> S(static_cast<std::size_t>(cur_r) * cur_r, 0.0);
    for (int li = 0; li < L; ++li) {
        const double* brow = B.data() + static_cast<std::size_t>(li) * cur_r;
        for (int i = 0; i < cur_r; ++i) {
            const double bi = brow[i];
            for (int j = 0; j <= i; ++j) S[i * cur_r + j] += bi * brow[j];
        }
    }
    for (int i = 0; i < cur_r; ++i)
        for (int j = i + 1; j < cur_r; ++j)
            S[i * cur_r + j] = S[j * cur_r + i];

    std::vector<double> eigvals, E;
    jacobi_sym_eigen_desc(cur_r, S, eigvals, E);

    // Recover V_d = Q * E[:, :eff_k], enforce deterministic sign (largest-magnitude entry >= 0) + final MGS.
    const int out_k = std::min(eff_k, cur_r);
    std::vector<double> Vd(static_cast<std::size_t>(P) * out_k, 0.0);
    for (int p = 0; p < P; ++p) {
        const double* qrow = Q.data() + static_cast<std::size_t>(p) * r;
        double* vrow = Vd.data() + static_cast<std::size_t>(p) * out_k;
        for (int k = 0; k < out_k; ++k) {
            double s = 0.0;
            for (int j = 0; j < cur_r; ++j) s += qrow[j] * E[j * cur_r + k];
            vrow[k] = s;
        }
    }
    const int final_k = mgs_orthonormalize(P, out_k, Vd.data());
    for (int k = 0; k < final_k; ++k) {
        // Canonical sign: entry with max absolute value is positive (guarantees reproducible cache files).
        double max_abs = -1.0;
        double max_val = 1.0;
        for (int p = 0; p < P; ++p) {
            const double v = Vd[p * out_k + k];
            const double av = std::abs(v);
            if (av > max_abs + 1e-15) {
                max_abs = av;
                max_val = v;
            }
        }
        const double sign = (max_val < 0.0) ? -1.0 : 1.0;
        for (int p = 0; p < P; ++p) {
            V_out[p * K + k] = static_cast<float>(Vd[p * out_k + k] * sign);
        }
        if (svals_out) svals_out[k] = std::sqrt(std::max(0.0, eigvals[k]));
    }
}

// Compute FP64 precomputed solver operator P_anchor = (B^T B + lam_eff I)^{-1} B^T (K x M)
// and exact hat-matrix diagonal h_diag[m] = B[m] * P_anchor[:, m] for one tile & channel.
inline bool precompute_anchor_operator(
    int P, int K, float lam_rel, const int anchor_idx[kNumAnchors],
    const float* V_full_ch, float* V_anchor_ch, float* P_anchor_ch, float* h_diag_ch) {
    (void)P;
    // Extract B (M x K) in FP64 and copy FP32 V_anchor_ch.
    double B[kNumAnchors * kMaxK];
    for (int m = 0; m < kNumAnchors; ++m) {
        const int pix = anchor_idx[m];
        for (int k = 0; k < K; ++k) {
            const float vf = V_full_ch[pix * K + k];
            V_anchor_ch[m * K + k] = vf;
            B[m * K + k] = static_cast<double>(vf);
        }
    }
    double G[kMaxK * kMaxK];
    double tr = 0.0;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int m = 0; m < kNumAnchors; ++m) s += B[m * K + i] * B[m * K + j];
            G[i * K + j] = G[j * K + i] = s;
            if (i == j) tr += s;
        }
    }
    const double lam_eff = std::max(1e-9, static_cast<double>(lam_rel) * (tr / static_cast<double>(K)));
    for (int i = 0; i < K; ++i) G[i * K + i] += lam_eff;

    // FP64 Cholesky factorization G = L L^T.
    double L[kMaxK * kMaxK];
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = G[i * K + j];
            for (int p = 0; p < j; ++p) sum -= L[i * K + p] * L[j * K + p];
            if (i == j) {
                if (!(sum > 1e-24)) return false;
                L[i * K + j] = std::sqrt(sum);
            } else {
                L[i * K + j] = sum / L[j * K + j];
            }
        }
    }

    // Solve G * P_col = B[m]^T for each anchor column m in 0..M-1.
    for (int m = 0; m < kNumAnchors; ++m) {
        double y[kMaxK], x[kMaxK];
        for (int i = 0; i < K; ++i) {
            double sum = B[m * K + i];
            for (int p = 0; p < i; ++p) sum -= L[i * K + p] * y[p];
            y[i] = sum / L[i * K + i];
        }
        double hm = 0.0;
        for (int i = K - 1; i >= 0; --i) {
            double sum = y[i];
            for (int p = i + 1; p < K; ++p) sum -= L[p * K + i] * x[p];
            x[i] = sum / L[i * K + i];
            P_anchor_ch[i * kNumAnchors + m] = static_cast<float>(x[i]);
            hm += B[m * K + i] * x[i];
        }
        h_diag_ch[m] = static_cast<float>(std::clamp(hm, 0.0, 0.999));
    }
    return true;
}

// Shared deterministic screen-space ball/caustic/glow exclusion box builder (CPU & CUDA single source).
inline int build_ball_exclusion_boxes(
    int w, int h,
    const acg_scene_detail::Balls& curr_balls,
    const acg_scene_detail::Balls* prev_balls,
    int guard_mode,
    ExBox out_boxes[32]) {
    using namespace acg_scene_detail;
    const float inv_pitch = 1.f / camera_pixel_width(w, h);
    const float half_w = 0.5f * static_cast<float>(w);
    const float half_h = 0.5f * static_cast<float>(h);
    int n_ex = 0;
    auto add_balls = [&](const Balls& bset) {
        for (int b = 0; b < 16; ++b) {
            const Vec c = bset.c[b];
            if (c.y + radius <= 0.f) continue;
            const bool is_g = is_glass_ball(b);
            const bool is_glow = glass_core_light_enabled && (b == glass_core_light_slot);
            float rad_m = radius + 0.004f;
            if (guard_mode >= 1) {
                if (is_glow) rad_m = std::max(rad_m, 2.3f * radius);
                else if (is_g) rad_m = std::max(rad_m, 2.1f * radius);
            }
            const float r_px = rad_m * inv_pitch + 4.0f;
            const float cx_px = c.x * inv_pitch + half_w;
            const float cy_px = camera_screen_z(c) * inv_pitch + half_h;
            out_boxes[n_ex++] = {cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px};
        }
    };
    add_balls(curr_balls);
    if (prev_balls) add_balls(*prev_balls);
    return n_ex;
}

} // namespace detail

// ============================================================================
// Deep Module Core Container: PcaTileBasis
// ============================================================================

struct PcaTileBasis {
    int w = 0;
    int h = 0;
    int tile_px = 0;
    int P = 0;           // tile_px * tile_px
    int K = 12;
    int grid_nx = 0;
    int grid_ny = 0;
    float lam_rel = 0.015f;
    std::uint64_t scene_hash = 0ull;

    int anchor_local_idx[kNumAnchors]{};
    std::vector<TileCoord> tiles;             // Active interior felt tiles
    std::vector<float> V_full;                // [N_tiles * 3 * P * K] FP32
    std::vector<float> V_anchor;              // [N_tiles * 3 * M * K] FP32
    std::vector<float> P_anchor;              // [N_tiles * 3 * K * M] FP32
    std::vector<float> h_diag;                // [N_tiles * 3 * M]     FP32

    bool valid() const { return !tiles.empty() && K > 0 && tile_px >= 8 && P == tile_px * tile_px; }
    int num_tiles() const { return static_cast<int>(tiles.size()); }

    struct CacheHeader {
        std::uint32_t magic;
        std::uint32_t version;
        std::uint64_t scene_hash;
        std::int32_t w, h, tile_px, K, grid_nx, grid_ny, num_tiles;
        float lam_rel;
        std::uint64_t payload_checksum;
    };

    std::uint64_t compute_payload_checksum() const {
        std::uint64_t csum = 14695981039346656037ull;
        csum = detail::fnv1a_update(csum, anchor_local_idx, sizeof(anchor_local_idx));
        csum = detail::fnv1a_update(csum, tiles.data(), tiles.size() * sizeof(TileCoord));
        csum = detail::fnv1a_update(csum, V_full.data(), V_full.size() * sizeof(float));
        csum = detail::fnv1a_update(csum, V_anchor.data(), V_anchor.size() * sizeof(float));
        csum = detail::fnv1a_update(csum, P_anchor.data(), P_anchor.size() * sizeof(float));
        csum = detail::fnv1a_update(csum, h_diag.data(), h_diag.size() * sizeof(float));
        return csum;
    }

    static std::uint64_t compute_scene_hash(
        int w, int h, int tile_px, int K, float lam_rel, bool unpeel_outer_felt = false) {
        using namespace acg_scene_detail;
        std::uint64_t hh = 14695981039346656037ull;
        detail::fnv1a_pod(hh, kCacheSchemaVersion);
        detail::fnv1a_pod(hh, w);
        detail::fnv1a_pod(hh, h);
        detail::fnv1a_pod(hh, tile_px);
        detail::fnv1a_pod(hh, K);
        detail::fnv1a_pod(hh, kNumAnchors);
        detail::fnv1a_pod(hh, lam_rel);
        // Compile-time scene geometry, lighting, camera & relief parameters (isolates S1/S2/S3).
        const float scene_floats[] = {
            radius, nominal_radius, ball_radius_scale,
            edge_light_gain, main_light_gain, felt_background_gain,
            edge_line_half_x, edge_line_half_z, rail_x, rail_z, rail_top,
            static_cast<float>(glass_core_light_slot), glass_core_light_gain,
            camera_cos, camera_sin, camera_height,
            table_nose_x, table_nose_z, table_clear_x, table_clear_z,
            light_hx, light_hz, light_y, light_z,
            point_light_position.x, point_light_position.y, point_light_position.z,
            surface_relief_enabled ? 1.f : 0.f,
        };
        hh = detail::fnv1a_update(hh, scene_floats, sizeof(scene_floats));
        if (unpeel_outer_felt) {
            // Isolate unpeeled basis cache while keeping default unpeel=false 100% hash-compatible.
            const std::uint32_t unpeel_tag = 0x554E504Cu;
            detail::fnv1a_pod(hh, unpeel_tag);
        }
        return hh;
    }

    std::filesystem::path cache_path(const std::string& cache_dir) const {
        std::ostringstream oss;
        oss << "pca_v" << kCacheSchemaVersion << "_" << w << "x" << h
            << "_t" << tile_px << "_k" << K
            << "_" << std::hex << std::setw(16) << std::setfill('0') << scene_hash << ".bin";
        return std::filesystem::path(cache_dir) / oss.str();
    }

    bool save_cache(const std::filesystem::path& path) const {
        if (!valid()) return false;
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        const std::uint64_t nonce =
            static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
            reinterpret_cast<std::uintptr_t>(this);
        const std::filesystem::path tmp = path.string() + ".tmp." + std::to_string(nonce);
        std::ofstream out(tmp, std::ios::binary);
        if (!out) return false;

        const CacheHeader hdr{
            kCacheMagic, kCacheSchemaVersion, scene_hash,
            w, h, tile_px, K, grid_nx, grid_ny, num_tiles(),
            lam_rel, compute_payload_checksum()
        };
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(anchor_local_idx), sizeof(anchor_local_idx));
        out.write(reinterpret_cast<const char*>(tiles.data()), tiles.size() * sizeof(TileCoord));
        out.write(reinterpret_cast<const char*>(V_full.data()), V_full.size() * sizeof(float));
        out.write(reinterpret_cast<const char*>(V_anchor.data()), V_anchor.size() * sizeof(float));
        out.write(reinterpret_cast<const char*>(P_anchor.data()), P_anchor.size() * sizeof(float));
        out.write(reinterpret_cast<const char*>(h_diag.data()), h_diag.size() * sizeof(float));
        out.close();
        if (!out) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        return true;
    }

    // Atomic load: deserializes into a temporary PcaTileBasis and validates header, bounds,
    // anchor uniqueness, EOF (no trailing bytes), and FNV-1a checksum before swapping *this.
    bool load_cache(const std::filesystem::path& path, int exp_w, int exp_h,
                    int exp_tile_px, int exp_K, float exp_lam_rel, std::uint64_t exp_hash) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        CacheHeader hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in || hdr.magic != kCacheMagic || hdr.version != kCacheSchemaVersion) return false;
        if (hdr.scene_hash != exp_hash || hdr.w != exp_w || hdr.h != exp_h ||
            hdr.tile_px != exp_tile_px || hdr.K != exp_K || hdr.lam_rel != exp_lam_rel) return false;
        if (hdr.tile_px < 8 || hdr.K <= 0 || hdr.K > kMaxK ||
            hdr.grid_nx != hdr.w / hdr.tile_px || hdr.grid_ny != hdr.h / hdr.tile_px ||
            hdr.grid_nx <= 0 || hdr.grid_ny <= 0) return false;
        const std::int64_t max_tiles = static_cast<std::int64_t>(hdr.grid_nx) * hdr.grid_ny;
        if (hdr.num_tiles <= 0 || static_cast<std::int64_t>(hdr.num_tiles) > max_tiles) return false;

        PcaTileBasis tmp;
        tmp.w = hdr.w; tmp.h = hdr.h; tmp.tile_px = hdr.tile_px;
        tmp.P = tmp.tile_px * tmp.tile_px; tmp.K = hdr.K;
        tmp.grid_nx = hdr.grid_nx; tmp.grid_ny = hdr.grid_ny;
        tmp.lam_rel = hdr.lam_rel; tmp.scene_hash = hdr.scene_hash;

        tmp.tiles.resize(static_cast<std::size_t>(hdr.num_tiles));
        tmp.V_full.resize(static_cast<std::size_t>(hdr.num_tiles) * 3 * tmp.P * tmp.K);
        tmp.V_anchor.resize(static_cast<std::size_t>(hdr.num_tiles) * 3 * kNumAnchors * tmp.K);
        tmp.P_anchor.resize(static_cast<std::size_t>(hdr.num_tiles) * 3 * tmp.K * kNumAnchors);
        tmp.h_diag.resize(static_cast<std::size_t>(hdr.num_tiles) * 3 * kNumAnchors);

        in.read(reinterpret_cast<char*>(tmp.anchor_local_idx), sizeof(tmp.anchor_local_idx));
        in.read(reinterpret_cast<char*>(tmp.tiles.data()), tmp.tiles.size() * sizeof(TileCoord));
        in.read(reinterpret_cast<char*>(tmp.V_full.data()), tmp.V_full.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(tmp.V_anchor.data()), tmp.V_anchor.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(tmp.P_anchor.data()), tmp.P_anchor.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(tmp.h_diag.data()), tmp.h_diag.size() * sizeof(float));
        char trailing = 0;
        if (!in || in.read(&trailing, 1)) return false;

        if (tmp.compute_payload_checksum() != hdr.payload_checksum) return false;

        // Validate anchor indices are strictly in [0, P) and unique, and tile coords lie within frame.
        std::vector<std::uint8_t> seen(static_cast<std::size_t>(tmp.P), 0u);
        for (int m = 0; m < kNumAnchors; ++m) {
            const int idx = tmp.anchor_local_idx[m];
            if (idx < 0 || idx >= tmp.P || seen[idx] != 0u) return false;
            seen[idx] = 1u;
        }
        for (const TileCoord& tc : tmp.tiles) {
            if (tc.x0 < 0 || tc.y0 < 0 || tc.x0 + tmp.tile_px > tmp.w || tc.y0 + tmp.tile_px > tmp.h)
                return false;
        }
        *this = std::move(tmp);
        return true;
    }

    // Build (or load from disk cache) per-tile local-light PCA bases for the active compile-time scene.
    bool build_or_load(int width, int height, const Options& opt, bool& out_cache_hit, double& out_ms) {
        using namespace acg_scene_detail;
        const auto t0 = std::chrono::steady_clock::now();
        out_cache_hit = false;

        const int resolved_t = resolve_tile_px(width, height, opt.tile_px);
        const int clamped_k = std::clamp(opt.k, 1, kMaxK);
        const float rel_lam = std::max(1e-5f, opt.lambda_rel);
        const std::uint64_t sh = compute_scene_hash(
            width, height, resolved_t, clamped_k, rel_lam, opt.unpeel_outer_felt);

        w = width; h = height; tile_px = resolved_t; P = tile_px * tile_px; K = clamped_k;
        grid_nx = w / tile_px; grid_ny = h / tile_px; lam_rel = rel_lam; scene_hash = sh;
        build_anchor_indices(tile_px, anchor_local_idx);

        const bool use_cache = !opt.cache_dir.empty() && opt.cache_dir != "none";
        const std::filesystem::path cpath = use_cache ? cache_path(opt.cache_dir) : std::filesystem::path();
        if (use_cache && load_cache(cpath, w, h, tile_px, K, lam_rel, scene_hash)) {
            out_cache_hit = true;
            out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }

        // Step 1: Discover all pure-Felt tiles from exact static room intersection, then peel outer border ring.
        const float pitch = camera_pixel_width(w, h);
        const float footprint = (0.5f * pitch) / camera_cos;
        std::vector<std::uint8_t> pure(static_cast<std::size_t>(grid_nx) * grid_ny, 0u);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int ty = 0; ty < grid_ny; ++ty) {
            for (int tx = 0; tx < grid_nx; ++tx) {
                bool ok = true;
                for (int yy = 0; yy < tile_px && ok; ++yy) {
                    for (int xx = 0; xx < tile_px; ++xx) {
                        const Ray r = camera_guide(
                            camera_plane(static_cast<float>(tx * tile_px + xx) + 0.5f,
                                         static_cast<float>(ty * tile_px + yy) + 0.5f, w, h, pitch), 2);
                        Hit ht{};
                        if (!intersect_primary_static(r, 2, eps, 1e30f, ht) || ht.mat != Felt) {
                            ok = false;
                            break;
                        }
                    }
                }
                pure[static_cast<std::size_t>(ty) * grid_nx + tx] = ok ? 1u : 0u;
            }
        }

        tiles.clear();
        if (!opt.unpeel_outer_felt) {
            for (int ty = 1; ty + 1 < grid_ny; ++ty) {
                for (int tx = 1; tx + 1 < grid_nx; ++tx) {
                    if (!pure[static_cast<std::size_t>(ty) * grid_nx + tx]) continue;
                    // Exclude outer ring adjacent to rails or pockets (exact generalization of Haifeng's border skip).
                    if (!pure[static_cast<std::size_t>(ty - 1) * grid_nx + tx] ||
                        !pure[static_cast<std::size_t>(ty + 1) * grid_nx + tx] ||
                        !pure[static_cast<std::size_t>(ty) * grid_nx + (tx - 1)] ||
                        !pure[static_cast<std::size_t>(ty) * grid_nx + (tx + 1)]) {
                        continue;
                    }
                    tiles.push_back({tx, ty, tx * tile_px, ty * tile_px});
                }
            }
        } else {
            // Relaxed outer-ring Felt inclusion (ACG_PCA_UNPEEL=1): include every pure-Felt tile
            // that keeps a >=2 px static-Felt border halo (no non-Felt/cushion/pocket kiss) AND
            // stays outside the steep LED-rail grazing zone.
            auto is_felt_px = [&](int px, int py) -> bool {
                if (px < 0 || px >= w || py < 0 || py >= h) return false;
                const Ray r = camera_guide(
                    camera_plane(static_cast<float>(px) + 0.5f,
                                 static_cast<float>(py) + 0.5f, w, h, pitch), 2);
                Hit ht{};
                return intersect_primary_static(r, 2, eps, 1e30f, ht) && ht.mat == Felt;
            };
            constexpr int kHaloPx = 2;
            for (int ty = 0; ty < grid_ny; ++ty) {
                for (int tx = 0; tx < grid_nx; ++tx) {
                    if (!pure[static_cast<std::size_t>(ty) * grid_nx + tx]) continue;
                    const bool interior_peeled =
                        (ty >= 1 && ty + 1 < grid_ny && tx >= 1 && tx + 1 < grid_nx) &&
                        pure[static_cast<std::size_t>(ty - 1) * grid_nx + tx] &&
                        pure[static_cast<std::size_t>(ty + 1) * grid_nx + tx] &&
                        pure[static_cast<std::size_t>(ty) * grid_nx + (tx - 1)] &&
                        pure[static_cast<std::size_t>(ty) * grid_nx + (tx + 1)];
                    const int x0 = tx * tile_px;
                    const int y0 = ty * tile_px;
                    if (!interior_peeled) {
                        bool halo_ok = (x0 >= kHaloPx && y0 >= kHaloPx &&
                                        x0 + tile_px + kHaloPx <= w && y0 + tile_px + kHaloPx <= h);
                        for (int d = 1; d <= kHaloPx && halo_ok; ++d) {
                            for (int xx = -kHaloPx; xx < tile_px + kHaloPx && halo_ok; ++xx) {
                                if (!is_felt_px(x0 + xx, y0 - d) || !is_felt_px(x0 + xx, y0 + tile_px - 1 + d))
                                    halo_ok = false;
                            }
                            for (int yy = 0; yy < tile_px && halo_ok; ++yy) {
                                if (!is_felt_px(x0 - d, y0 + yy) || !is_felt_px(x0 + tile_px - 1 + d, y0 + yy))
                                    halo_ok = false;
                            }
                        }
                        if (!halo_ok) continue;
                        if constexpr (edge_light_gain > 0.f) {
                            // Exclude outer-ring tiles kissing any of the 4 rail-mounted LED bars.
                            float min_x = 1e30f, max_x = -1e30f, min_z = 1e30f, max_z = -1e30f;
                            for (int cy = 0; cy < 2; ++cy) {
                                for (int cx = 0; cx < 2; ++cx) {
                                    const float sx = static_cast<float>(x0 + (cx ? (tile_px - 1) : 0)) + 0.5f;
                                    const float sy = static_cast<float>(y0 + (cy ? (tile_px - 1) : 0)) + 0.5f;
                                    const Vec p = camera_receiver(camera_guide(camera_plane(sx, sy, w, h, pitch), 2));
                                    min_x = std::min(min_x, p.x); max_x = std::max(max_x, p.x);
                                    min_z = std::min(min_z, p.z); max_z = std::max(max_z, p.z);
                                }
                            }
                            constexpr float kLedKissMargin = 0.05f;
                            const bool kiss_x_rail =
                                (max_x > table_nose_x - kLedKissMargin || min_x < -(table_nose_x - kLedKissMargin)) &&
                                (max_z >= -(edge_line_half_z + kLedKissMargin) && min_z <= (edge_line_half_z + kLedKissMargin));
                            const bool kiss_z_rail =
                                (max_z > table_nose_z - kLedKissMargin || min_z < -(table_nose_z - kLedKissMargin)) &&
                                (max_x >= -(edge_line_half_x + kLedKissMargin) && min_x <= (edge_line_half_x + kLedKissMargin));
                            if (kiss_x_rail || kiss_z_rail) continue;
                        }
                    }
                    tiles.push_back({tx, ty, x0, y0});
                }
            }
        }
        if (tiles.empty()) {
            out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return false;
        }

        const int nt = num_tiles();
        V_full.assign(static_cast<std::size_t>(nt) * 3 * P * K, 0.f);
        V_anchor.assign(static_cast<std::size_t>(nt) * 3 * kNumAnchors * K, 0.f);
        P_anchor.assign(static_cast<std::size_t>(nt) * 3 * K * kNumAnchors, 0.f);
        h_diag.assign(static_cast<std::size_t>(nt) * 3 * kNumAnchors, 0.f);

        const Vec geometric{0.f, 1.f, 0.f};
        const Vec wo{0.f, camera_cos, camera_sin};
        const Vec unit_white{1.f, 1.f, 1.f};
        Balls empty_balls{};
        for (int b = 0; b < 16; ++b) empty_balls.c[b] = {0.f, -5.f, 0.f};
        empty_balls.box = {{0.f, -6.f, 0.f}, {0.f, -4.f, 0.f}};

        // Step 2: Parallel per-tile 2x2 Box AA local-light rendering + weighted FP64 subspace SVD.
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int tid = 0; tid < nt; ++tid) {
            const TileCoord tc = tiles[tid];
            std::vector<Vec> sp(static_cast<std::size_t>(P) * 4);
            std::vector<Vec> sn(static_cast<std::size_t>(P) * 4);
            std::vector<Material> sm(static_cast<std::size_t>(P) * 4);
            std::vector<BrdfView> sv(static_cast<std::size_t>(P) * 4);

            for (int yy = 0; yy < tile_px; ++yy) {
                for (int xx = 0; xx < tile_px; ++xx) {
                    const int i = yy * tile_px + xx;
                    for (int s = 0; s < 4; ++s) {
                        const float dx = ((s & 1) + 0.5f) * 0.5f;
                        const float dy = ((s >> 1) + 0.5f) * 0.5f;
                        const Ray guide = camera_guide(
                            camera_plane(static_cast<float>(tc.x0 + xx) + dx,
                                         static_cast<float>(tc.y0 + yy) + dy, w, h, pitch), 2);
                        Vec p = camera_receiver(guide);
                        p.y = 0.f;
                        Hit hit{0.f, geometric, Felt, -1};
                        Material m = material(hit, p, empty_balls, 0.f, 2, footprint);
                        Vec n = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, true) : geometric;
                        const int idx = i * 4 + s;
                        sp[idx] = p; sm[idx] = m; sn[idx] = n;
                        sv[idx] = prepare_brdf_view(m, n, wo);
                    }
                }
            }
            const float cx = 0.5f * (sp[0].x + sp[(P - 1) * 4].x);
            const float cz = 0.5f * (sp[0].z + sp[(P - 1) * 4].z);
            const auto lights = detail::build_scene_local_lights(cx, cz);
            const int L = static_cast<int>(lights.size());

            // Build normalized weighted matrices A_ch (L x P) for R, G, B.
            std::vector<double> A_ch[3];
            for (int ch = 0; ch < 3; ++ch) A_ch[ch].assign(static_cast<std::size_t>(L) * P, 0.0);

            for (int li = 0; li < L; ++li) {
                const Vec Lp = lights[li].pos;
                const double lw = static_cast<double>(lights[li].weight);
                double n2[3] = {0.0, 0.0, 0.0};
                double* r0 = A_ch[0].data() + static_cast<std::size_t>(li) * P;
                double* r1 = A_ch[1].data() + static_cast<std::size_t>(li) * P;
                double* r2 = A_ch[2].data() + static_cast<std::size_t>(li) * P;
                for (int i = 0; i < P; ++i) {
                    Vec acc{};
                    for (int s = 0; s < 4; ++s) {
                        const int idx = i * 4 + s;
                        const Vec p = sp[idx];
                        const Vec org = p + geometric * eps;
                        const Vec delta = Lp - p;
                        const float dist = std::sqrt(dot(delta, delta));
                        if (!(dist > 1e-4f)) continue;
                        const Ray ray{org, delta * (1.f / dist)};
                        const float limit = dist - 2.f * eps;
                        if (!(limit > eps)) continue;
                        const float vis = visibility_with_inverse(
                            ray, invdir(ray.d), limit, empty_balls, 2, false, false, false, true,
                            lights[li].edge_lamp_idx);
                        if (vis == 0.f) continue;
                        const Vec v = direct_sample(
                            p, sn[idx], wo, org, Lp, unit_white, false, sm[idx], sv[idx],
                            empty_balls, 2, vis, false, geometric);
                        acc = acc + v * 0.25f;
                    }
                    r0[i] = static_cast<double>(acc.x);
                    r1[i] = static_cast<double>(acc.y);
                    r2[i] = static_cast<double>(acc.z);
                    n2[0] += r0[i] * r0[i];
                    n2[1] += r1[i] * r1[i];
                    n2[2] += r2[i] * r2[i];
                }
                for (int ch = 0; ch < 3; ++ch) {
                    double* row = A_ch[ch].data() + static_cast<std::size_t>(li) * P;
                    if (n2[ch] > 1e-24) {
                        const double sc = lw / std::sqrt(n2[ch]);
                        for (int i = 0; i < P; ++i) row[i] *= sc;
                    } else {
                        std::fill(row, row + P, 0.0);
                    }
                }
            }

            for (int ch = 0; ch < 3; ++ch) {
                float* vf_dst = V_full.data() + (static_cast<std::size_t>(tid) * 3 + ch) * P * K;
                float* va_dst = V_anchor.data() + (static_cast<std::size_t>(tid) * 3 + ch) * kNumAnchors * K;
                float* pa_dst = P_anchor.data() + (static_cast<std::size_t>(tid) * 3 + ch) * K * kNumAnchors;
                float* hd_dst = h_diag.data() + (static_cast<std::size_t>(tid) * 3 + ch) * kNumAnchors;
                detail::compute_top_k_right_singular_vectors(L, P, K, A_ch[ch].data(), vf_dst);
                if (!detail::precompute_anchor_operator(P, K, lam_rel, anchor_local_idx, vf_dst, va_dst, pa_dst, hd_dst)) {
                    std::fill(pa_dst, pa_dst + static_cast<std::size_t>(K) * kNumAnchors, 0.f);
                    std::fill(hd_dst, hd_dst + kNumAnchors, 0.999f);
                }
            }
        }

        if (use_cache) (void)save_cache(cpath);
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Per-frame deterministic tile classification:
    // Excludes tiles overlapped by any active ball (prev or curr frame) + optional geometric guard
    // (glass caustic halo <= 2.2R + hard wake pixels if disocclude buffer is provided).
    void classify_frame(
        const acg_scene_detail::Balls& curr_balls,
        const acg_scene_detail::Balls* prev_balls,
        int guard_mode,
        const std::uint8_t* disocclude_buf,
        std::vector<std::uint8_t>& tile_state,
        std::vector<std::uint8_t>& pixel_role,
        int& out_cand_tiles,
        OnlinePcaRuntime* runtime = nullptr,
        bool reset_history = false) const {
        const int nt = num_tiles();
        tile_state.assign(static_cast<std::size_t>(nt), kTileExact);
        pixel_role.assign(static_cast<std::size_t>(w) * h, kRoleNormal);
        out_cand_tiles = 0;
        if (runtime != nullptr) {
            runtime->allocate(nt);
            if (reset_history) runtime->reset_history();
        }

        ExBox ex_boxes[32];
        const int n_ex = detail::build_ball_exclusion_boxes(w, h, curr_balls, prev_balls, guard_mode, ex_boxes);

        for (int tid = 0; tid < nt; ++tid) {
            const TileCoord tc = tiles[tid];
            const float tx0 = static_cast<float>(tc.x0);
            const float ty0 = static_cast<float>(tc.y0);
            const float tx1 = static_cast<float>(tc.x0 + tile_px);
            const float ty1 = static_cast<float>(tc.y0 + tile_px);
            bool blocked = false;
            for (int i = 0; i < n_ex; ++i) {
                if (ex_boxes[i].x1 >= tx0 && ex_boxes[i].x0 <= tx1 &&
                    ex_boxes[i].y1 >= ty0 && ex_boxes[i].y0 <= ty1) {
                    blocked = true;
                    break;
                }
            }
            // Deterministic full-pixel hard-wake guard when SVGF disocclusion flags are available.
            if (!blocked && guard_mode >= 1 && disocclude_buf != nullptr) {
                for (int yy = 0; yy < tile_px && !blocked; ++yy) {
                    const std::uint8_t* row = disocclude_buf + static_cast<std::size_t>(tc.y0 + yy) * w + tc.x0;
                    for (int xx = 0; xx < tile_px; ++xx) {
                        // Bits 0..3 (geo uncover + overhead/pt/area wake) denote sharp shadow edges.
                        if ((row[xx] & 0x0Fu) != 0u) {
                            blocked = true;
                            break;
                        }
                    }
                }
            }
            if (blocked) {
                if (runtime != nullptr) {
                    runtime->anc_hist_len[tid] = 0.f;
                    runtime->anc_hist_var[tid] = 0.f;
                    runtime->tile_converged[tid] = 0u;
                }
                continue;
            }

            tile_state[tid] = kTileCandidate;
            ++out_cand_tiles;
            for (int yy = 0; yy < tile_px; ++yy) {
                std::uint8_t* prow = pixel_role.data() + static_cast<std::size_t>(tc.y0 + yy) * w + tc.x0;
                std::memset(prow, kRolePendingInterior, static_cast<std::size_t>(tile_px));
            }
            for (int m = 0; m < kNumAnchors; ++m) {
                const int loc = anchor_local_idx[m];
                const int lx = loc % tile_px;
                const int ly = loc / tile_px;
                pixel_role[static_cast<std::size_t>(tc.y0 + ly) * w + (tc.x0 + lx)] = kRoleAnchor;
            }
        }
    }

    // CPU Pass 2: OpenMP parallel online tile solve + reconstruction for accepted tiles.
    // Writes reconstructed linear radiance into `linear_hdr` (and `direct_hdr` when dual_rhs && !indirect_only)
    // and updates `tile_state[tid]` to kTileAccepted or kTileFallback.
    void solve_and_reconstruct_cpu(
        const Options& opt,
        int svgf_mode,
        float* linear_hdr,
        float* direct_hdr,
        std::vector<std::uint8_t>& tile_state,
        int& out_accepted,
        int& out_fallback,
        float total_threshold = 0.f,
        OnlinePcaRuntime* runtime = nullptr,
        const std::uint8_t* static_safe = nullptr,
        const std::uint8_t* disocclude = nullptr,
        bool reset_history = false) const {
        const int nt = num_tiles();
        const bool dual = (direct_hdr != nullptr) && !opt.indirect_only;
        const bool pca_plus_on = (opt.pca_plus >= 1);
        const bool use_temp_anc = pca_plus_on && (runtime != nullptr);
        if (use_temp_anc) {
            runtime->allocate(nt);
            if (reset_history) runtime->reset_history();
        }
        const int gate_i = static_cast<int>(opt.gate);
        const float th = effective_threshold(opt, svgf_mode);
        const float tot_th = (total_threshold > 0.f) ? total_threshold : opt.total_threshold;
        const int eff_trim = resolve_eff_trim(opt.trim, opt.pca_plus, K);
        const bool guarded_trim = pca_plus_on && (eff_trim > 0);

        int acc_cnt = 0;
        int fb_cnt = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4) reduction(+:acc_cnt, fb_cnt)
#endif
        for (int tid = 0; tid < nt; ++tid) {
            if (tile_state[tid] != kTileCandidate) {
                if (use_temp_anc) {
                    runtime->anc_hist_len[tid] = 0.f;
                    runtime->anc_hist_var[tid] = 0.f;
                    runtime->tile_converged[tid] = 0u;
                }
                continue;
            }
            const TileCoord tc = tiles[tid];

            float anc_pri[kNumAnchors * 3];
            float anc_sec[kNumAnchors * 3];
            bool any_unsafe = false;
            for (int m = 0; m < kNumAnchors; ++m) {
                const int loc = anchor_local_idx[m];
                const int px = tc.x0 + (loc % tile_px);
                const int py = tc.y0 + (loc / tile_px);
                const std::size_t idx = static_cast<std::size_t>(py) * w + px;
                if (dual) {
                    const float d0 = direct_hdr[3 * idx + 0];
                    const float d1 = direct_hdr[3 * idx + 1];
                    const float d2 = direct_hdr[3 * idx + 2];
                    const float i0 = linear_hdr[3 * idx + 0];
                    const float i1 = linear_hdr[3 * idx + 1];
                    const float i2 = linear_hdr[3 * idx + 2];
                    anc_pri[3 * m + 0] = d0;
                    anc_pri[3 * m + 1] = d1;
                    anc_pri[3 * m + 2] = d2;
                    anc_sec[3 * m + 0] = i0;
                    anc_sec[3 * m + 1] = i1;
                    anc_sec[3 * m + 2] = i2;
                    if (pca_plus_on && (!is_finite_hd(d0) || !is_finite_hd(d1) || !is_finite_hd(d2) ||
                                        !is_finite_hd(i0) || !is_finite_hd(i1) || !is_finite_hd(i2))) {
                        any_unsafe = true;
                    }
                } else {
                    const float v0 = linear_hdr[3 * idx + 0];
                    const float v1 = linear_hdr[3 * idx + 1];
                    const float v2 = linear_hdr[3 * idx + 2];
                    anc_pri[3 * m + 0] = v0;
                    anc_pri[3 * m + 1] = v1;
                    anc_pri[3 * m + 2] = v2;
                    if (pca_plus_on && (!is_finite_hd(v0) || !is_finite_hd(v1) || !is_finite_hd(v2))) {
                        any_unsafe = true;
                    }
                }
                if (use_temp_anc && !any_unsafe) {
                    if ((static_safe != nullptr && static_safe[idx] == 0u) ||
                        (disocclude != nullptr && disocclude[idx] != 0u)) {
                        any_unsafe = true;
                    }
                }
            }

            float lam_eff = lam_rel;
            float new_len = 0.f;
            if (use_temp_anc) {
                const std::size_t tile_hist_off = static_cast<std::size_t>(tid) * 3u * static_cast<std::size_t>(kNumAnchors);
                float* const hist_pri = dual
                    ? (runtime->anc_hist_dir.data() + tile_hist_off)
                    : (runtime->anc_hist_ind.data() + tile_hist_off);
                float* const hist_sec = dual
                    ? (runtime->anc_hist_ind.data() + tile_hist_off)
                    : nullptr;
                float* const hist_ind = runtime->anc_hist_ind.data() + tile_hist_off;
                const float prev_len = reset_history ? 0.f : runtime->anc_hist_len[tid];

                if (any_unsafe) {
                    runtime->anc_hist_len[tid] = 0.f;
                    runtime->anc_hist_var[tid] = 0.f;
                    runtime->tile_converged[tid] = 0u;
                    new_len = 0.f;
                    lam_eff = lam_rel;
                } else if (!(prev_len > 0.f) || !is_finite_hd(prev_len)) {
                    for (int ch = 0; ch < 3; ++ch) {
                        for (int m = 0; m < kNumAnchors; ++m) {
                            hist_pri[ch * kNumAnchors + m] = anc_pri[3 * m + ch];
                            if (dual) hist_sec[ch * kNumAnchors + m] = anc_sec[3 * m + ch];
                        }
                    }
                    runtime->anc_hist_len[tid] = 1.f;
                    runtime->anc_hist_var[tid] = 0.f;
                    runtime->tile_converged[tid] = 0u;
                    new_len = 1.f;
                    lam_eff = lam_rel;
                } else {
                    float diff2_pri = 0.f, ref2_pri = 0.f;
                    float diff2_sec = 0.f, ref2_sec = 0.f;
                    for (int ch = 0; ch < 3; ++ch) {
                        for (int m = 0; m < kNumAnchors; ++m) {
                            const int slot = ch * kNumAnchors + m;
                            const float hp = hist_pri[slot];
                            const float dp = anc_pri[3 * m + ch] - hp;
                            diff2_pri += dp * dp;
                            ref2_pri += hp * hp;
                            if (dual) {
                                const float hs = hist_sec[slot];
                                const float ds = anc_sec[3 * m + ch] - hs;
                                diff2_sec += ds * ds;
                                ref2_sec += hs * hs;
                            }
                        }
                    }
                    float qd_ch[12]{}, qr_ch[12]{};
                    const float* const cur_ind_interleaved = dual ? anc_sec : anc_pri;
                    for (int q = 0; q < 4; ++q) {
                        const int gx0 = (q & 1) ? 4 : 0;
                        const int gy0 = (q & 2) ? 3 : 0;
                        const int gy1 = (q & 2) ? kAnchorGridY : 3;
                        for (int ch = 0; ch < 3; ++ch) {
                            const float* const h_ind_ch = hist_ind + ch * kNumAnchors;
                            float d_acc = 0.f, r_acc = 0.f;
                            for (int gy = gy0; gy < gy1; ++gy) {
                                for (int gx = gx0; gx < gx0 + 4; ++gx) {
                                    const int m = gy * kAnchorGridX + gx;
                                    const float hv = h_ind_ch[m];
                                    d_acc += (cur_ind_interleaved[3 * m + ch] - hv);
                                    r_acc += hv;
                                }
                            }
                            qd_ch[q * 3 + ch] = d_acc * d_acc;
                            qr_ch[q * 3 + ch] = r_acc * r_acc;
                        }
                    }
                    const KalmanDecision kd = evaluate_kalman_innovation(
                        dual, prev_len, runtime->anc_hist_var[tid], opt.innov_thresh,
                        diff2_pri, ref2_pri, diff2_sec, ref2_sec, qd_ch, qr_ch);
                    new_len = kd.new_len;
                    runtime->anc_hist_len[tid] = kd.new_len;
                    runtime->anc_hist_var[tid] = kd.new_var;
                    if (kd.reset) {
                        runtime->tile_converged[tid] = 0u;
                        for (int ch = 0; ch < 3; ++ch) {
                            for (int m = 0; m < kNumAnchors; ++m) {
                                hist_pri[ch * kNumAnchors + m] = anc_pri[3 * m + ch];
                                if (dual) hist_sec[ch * kNumAnchors + m] = anc_sec[3 * m + ch];
                            }
                        }
                    } else {
                        const float a = kd.alpha_anc;
                        const float oma = 1.f - a;
                        for (int ch = 0; ch < 3; ++ch) {
                            for (int m = 0; m < kNumAnchors; ++m) {
                                const int slot = ch * kNumAnchors + m;
                                const float vp = oma * hist_pri[slot] + a * anc_pri[3 * m + ch];
                                hist_pri[slot] = vp;
                                anc_pri[3 * m + ch] = vp;
                                if (dual) {
                                    const float vs = oma * hist_sec[slot] + a * anc_sec[3 * m + ch];
                                    hist_sec[slot] = vs;
                                    anc_sec[3 * m + ch] = vs;
                                }
                            }
                        }
                    }
                    lam_eff = effective_eb_lambda_rel(lam_rel, opt.eb_lam_min, kd.new_len);
                }
            }

            const float* va = V_anchor.data() + static_cast<std::size_t>(tid) * 3 * kNumAnchors * K;
            const float* pa = P_anchor.data() + static_cast<std::size_t>(tid) * 3 * K * kNumAnchors;
            const float* hd = h_diag.data() + static_cast<std::size_t>(tid) * 3 * kNumAnchors;
            float c_pri[3 * kMaxK], c_sec[3 * kMaxK];
            float rel_err = 0.f;
            SolveScratch scratch;

            bool accept = solve_tile_online(
                K, lam_rel, eff_trim, gate_i, th,
                va, pa, hd,
                anc_pri, dual ? anc_sec : nullptr,
                c_pri, dual ? c_sec : nullptr,
                rel_err, &scratch, tot_th,
                guarded_trim, pca_plus_on ? lam_eff : -1.f);
            if (opt.force_mode == 1) accept = false;
            else if (opt.force_mode == 2 && std::isfinite(rel_err) && rel_err < 1e8f) accept = true;

            if (use_temp_anc) {
                runtime->tile_converged[tid] = (!any_unsafe && accept)
                    ? classify_tile_convergence(new_len)
                    : static_cast<std::uint8_t>(0u);
            }

            if (!accept) {
                tile_state[tid] = kTileFallback;
                ++fb_cnt;
                continue;
            }

            tile_state[tid] = kTileAccepted;
            ++acc_cnt;

            const float* vf_base = V_full.data() + static_cast<std::size_t>(tid) * 3 * P * K;
            const float* vf0 = vf_base + static_cast<std::size_t>(0) * P * K;
            const float* vf1 = vf_base + static_cast<std::size_t>(1) * P * K;
            const float* vf2 = vf_base + static_cast<std::size_t>(2) * P * K;
            for (int yy = 0; yy < tile_px; ++yy) {
                const int py = tc.y0 + yy;
                for (int xx = 0; xx < tile_px; ++xx) {
                    const int loc = yy * tile_px + xx;
                    const std::size_t idx = static_cast<std::size_t>(py) * w + (tc.x0 + xx);
                    const float* r0 = vf0 + static_cast<std::size_t>(loc) * K;
                    const float* r1 = vf1 + static_cast<std::size_t>(loc) * K;
                    const float* r2 = vf2 + static_cast<std::size_t>(loc) * K;
                    float p0 = 0.f, p1 = 0.f, p2 = 0.f;
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
                    for (int k = 0; k < K; ++k) {
                        p0 += r0[k] * c_pri[0 * K + k];
                        p1 += r1[k] * c_pri[1 * K + k];
                        p2 += r2[k] * c_pri[2 * K + k];
                        if (dual) {
                            s0 += r0[k] * c_sec[0 * K + k];
                            s1 += r1[k] * c_sec[1 * K + k];
                            s2 += r2[k] * c_sec[2 * K + k];
                        }
                    }
                    if (dual) {
                        direct_hdr[3 * idx + 0] = std::max(0.f, p0);
                        direct_hdr[3 * idx + 1] = std::max(0.f, p1);
                        direct_hdr[3 * idx + 2] = std::max(0.f, p2);
                        linear_hdr[3 * idx + 0] = std::max(0.f, s0);
                        linear_hdr[3 * idx + 1] = std::max(0.f, s1);
                        linear_hdr[3 * idx + 2] = std::max(0.f, s2);
                    } else {
                        linear_hdr[3 * idx + 0] = std::max(0.f, p0);
                        linear_hdr[3 * idx + 1] = std::max(0.f, p1);
                        linear_hdr[3 * idx + 2] = std::max(0.f, p2);
                    }
                }
            }
        }
        out_accepted = acc_cnt;
        out_fallback = fb_cnt;
    }
};

} // namespace acg_pca

#endif // ACG_PCA_TILE_H_INCLUDED

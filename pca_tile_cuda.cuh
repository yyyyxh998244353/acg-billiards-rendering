#ifndef ACG_PCA_TILE_CUDA_CUH_INCLUDED
#define ACG_PCA_TILE_CUDA_CUH_INCLUDED

// Zero-host-sync CUDA implementation of acg_pca::PcaTileBasis online classification,
// CTA-parallel solve + coalesced reconstruction, amortization-prefiltered deterministic
// fallback compaction, and linear HDR tonemap.
// Shares exact ACG_PCA_HD solver math with pca_tile.h.

#ifdef __CUDACC__

#include "launch_map.h"
#include "pca_tile.h"
#include "scene.h"
#include "svgf.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace acg_pca_cuda {

// Single contiguous device counter layout (5 uints = 20B, reset in 1 cudaMemsetAsync):
//   [0] = accepted tiles
//   [1] = fallback tiles
//   [2] = candidate tiles
//   [3] = compacted active fallback pixel count
//   [4] = warp work-stealing cursor for render_pca_fallback_pixels
static constexpr int kCtrAccepted = 0;
static constexpr int kCtrFallback = 1;
static constexpr int kCtrCandidates = 2;
static constexpr int kCtrFallbackCount = 3;
static constexpr int kCtrFallbackCursor = 4;
static constexpr int kNumCounters = 5;

struct alignas(16) GpuClassifyParams {
    int w = 0;
    int h = 0;
    int tile_px = 0;
    int P = 0;
    int num_tiles = 0;
    int guard_mode = 1;
    int num_ex_boxes = 0;
    acg_pca::ExBox ex_boxes[32]{};
    const acg_pca::TileCoord* tiles = nullptr;
    const int* anchor_local_idx = nullptr;
    const std::uint8_t* disocclude = nullptr;
    std::uint8_t* tile_state = nullptr;
    std::uint8_t* pixel_role = nullptr;
    unsigned int* counters = nullptr;
    // Optional Wave-19 PCA++ temporal anchor history reset pointers (nullptr when pca_plus == 0).
    float* anc_hist_len = nullptr;
    float* anc_hist_var = nullptr;
    std::uint8_t* tile_converged = nullptr;
};

static_assert(std::is_trivially_copyable_v<GpuClassifyParams> && sizeof(GpuClassifyParams) <= 4096,
              "GpuClassifyParams must be trivially copyable and <= 4096 bytes for __grid_constant__");

struct alignas(16) GpuSolveParams {
    int w = 0;
    int h = 0;
    int tile_px = 0;
    int P = 0;
    int K = 12;
    int num_tiles = 0;
    int trim = 0;
    int gate_mode = 0;
    int force_mode = 0;
    float threshold = 0.065f;
    float total_threshold = 0.f;
    float lam_rel = 0.015f;
    std::uint32_t fallback_cap = 0u;
    const acg_pca::TileCoord* tiles = nullptr;
    const int* anchor_local_idx = nullptr;
    const float* V_full = nullptr;   // Device-coalesced layout: [tid][ch][k][loc]
    const float* V_anchor = nullptr; // [tid][ch][m][k]
    const float* P_anchor = nullptr; // [tid][ch][k][m]
    const float* h_diag = nullptr;   // [tid][ch][m]
    float* linear_hdr = nullptr;
    float* direct_hdr = nullptr;
    std::uint8_t* tile_state = nullptr;
    const std::uint8_t* pixel_role = nullptr;
    std::uint32_t* fallback_pixels = nullptr;
    unsigned int* counters = nullptr;
    // Optional amortization pre-filter fields (active when rt_amortize_mode > 0 && static_safe && prev_hist).
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::uint8_t* static_safe = nullptr;
    const acg_svgf::HistoryPixel* prev_hist = nullptr;
    const std::uint8_t* disocclude = nullptr;
    const std::uint8_t* ball_halo = nullptr;
    acg_scene_detail::PenumbraGridView penumbra{};
    int rt_adaptive = 0;
    int rt_amortize_mode = 0;
    int amort_frame_parity = 0;
    int amort_target4 = 0;
    float amort_hist_min = 4.f;
    // Wave-19 Empirical-Bayes Restricted PCA++ (all default off -> 0-byte legacy parity).
    int pca_plus = 0;
    bool indirect_only = false;
    bool reset_history = false;
    float innov_thresh = 0.25f;
    float eb_lam_min = 0.002f;
    float* anc_hist_dir = nullptr;          // [num_tiles * 3 * kNumAnchors] [tid][ch][m]
    float* anc_hist_ind = nullptr;          // [num_tiles * 3 * kNumAnchors] [tid][ch][m]
    float* anc_hist_len = nullptr;          // [num_tiles]
    float* anc_hist_var = nullptr;          // [num_tiles]
    std::uint8_t* tile_converged = nullptr; // [num_tiles] 0: len<4, 1: 4<=len<8, 2: len>=8
};

static_assert(std::is_trivially_copyable_v<GpuSolveParams> && sizeof(GpuSolveParams) <= 4096,
              "GpuSolveParams must be trivially copyable and <= 4096 bytes for __grid_constant__");

__global__ __launch_bounds__(128, 8)
void gpu_pca_classify_tiles_kernel(const ACG_GRID_CONSTANT GpuClassifyParams p) {
    const int tid = static_cast<int>(blockIdx.x);
    if (tid >= p.num_tiles) return;
    const acg_pca::TileCoord tc = p.tiles[tid];

    __shared__ int s_blocked;
    if (threadIdx.x == 0) {
        int blk = 0;
        const float tx0 = static_cast<float>(tc.x0);
        const float ty0 = static_cast<float>(tc.y0);
        const float tx1 = static_cast<float>(tc.x0 + p.tile_px);
        const float ty1 = static_cast<float>(tc.y0 + p.tile_px);
        for (int i = 0; i < p.num_ex_boxes; ++i) {
            const acg_pca::ExBox b = p.ex_boxes[i];
            if (b.x1 >= tx0 && b.x0 <= tx1 && b.y1 >= ty0 && b.y0 <= ty1) {
                blk = 1;
                break;
            }
        }
        s_blocked = blk;
    }
    __syncthreads();

    // Parallel full-pixel hard-wake guard check directly on device_disocclude (zero host copy).
    if (s_blocked == 0 && p.guard_mode >= 1 && p.disocclude != nullptr) {
        int local_hit = 0;
        for (int loc = static_cast<int>(threadIdx.x); loc < p.P; loc += static_cast<int>(blockDim.x)) {
            const int lx = loc % p.tile_px;
            const int ly = loc / p.tile_px;
            const std::size_t idx = static_cast<std::size_t>(tc.y0 + ly) * p.w + (tc.x0 + lx);
            if ((p.disocclude[idx] & 0x0Fu) != 0u) {
                local_hit = 1;
                break;
            }
        }
        if (__syncthreads_or(local_hit)) {
            if (threadIdx.x == 0) s_blocked = 1;
        }
        __syncthreads();
    }

    if (s_blocked != 0) {
        if (threadIdx.x == 0) {
            p.tile_state[tid] = acg_pca::kTileExact;
            if (p.anc_hist_len != nullptr) p.anc_hist_len[tid] = 0.f;
            if (p.anc_hist_var != nullptr) p.anc_hist_var[tid] = 0.f;
            if (p.tile_converged != nullptr) p.tile_converged[tid] = 0u;
        }
        return;
    }

    if (threadIdx.x == 0) {
        p.tile_state[tid] = acg_pca::kTileCandidate;
        atomicAdd(&p.counters[kCtrCandidates], 1u);
    }
    for (int loc = static_cast<int>(threadIdx.x); loc < p.P; loc += static_cast<int>(blockDim.x)) {
        const int lx = loc % p.tile_px;
        const int ly = loc / p.tile_px;
        p.pixel_role[static_cast<std::size_t>(tc.y0 + ly) * p.w + (tc.x0 + lx)] = acg_pca::kRolePendingInterior;
    }
    __syncthreads();
    if (threadIdx.x < acg_pca::kNumAnchors) {
        const int loc = p.anchor_local_idx[threadIdx.x];
        const int lx = loc % p.tile_px;
        const int ly = loc / p.tile_px;
        p.pixel_role[static_cast<std::size_t>(tc.y0 + ly) * p.w + (tc.x0 + lx)] = acg_pca::kRoleAnchor;
    }
}

// 128-thread CTA-parallel online Ridge + Trim-k Cholesky + Hat-diagonal solver, coalesced
// reconstruction, and deterministic spatial-order amortization-prefiltered fallback compaction.
// Zero .local stack frame (all per-tile scratch lives in __shared__, ~19.5 KB/CTA).
// Preserves exact channel-major, anchor-major FP32 gate-statistic accumulation order of CPU solve_tile_online.
__global__ __launch_bounds__(128, 4)
void gpu_pca_solve_and_reconstruct_kernel(const ACG_GRID_CONSTANT GpuSolveParams p) {
    constexpr int M = acg_pca::kNumAnchors;
    constexpr int kMaxK = acg_pca::kMaxK;
    static_assert(3 * kMaxK <= 128, "Step 1A/2B require 3 * kMaxK <= 128 threads per CTA");
    const int tid = static_cast<int>(blockIdx.x);
    if (tid >= p.num_tiles) return;
    if (p.K <= 0 || p.K > kMaxK) return;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;

    __shared__ int s_active;
    __shared__ int s_accept;
    __shared__ int s_trim_valid;
    __shared__ int s_chol_ok[3];
    __shared__ int s_hist_mode;                // 0=raw/unsafe, 1=seed(len=1), 2=accumulate(len>1)
    __shared__ float s_prev_len;
    __shared__ float s_new_len;
    __shared__ float s_alpha_anc;
    __shared__ float s_lam_eff;
    __shared__ float s_quad_diff[12];          // [q * 3 + ch]
    __shared__ float s_quad_ref[12];           // [q * 3 + ch]
    __shared__ float s_anc_pri[3 * M];         // channel-major [ch][m]
    __shared__ float s_anc_sec[3 * M];         // channel-major [ch][m]
    __shared__ float s_c_pri[3 * kMaxK];       // [ch][k]
    __shared__ float s_c_sec[3 * kMaxK];       // [ch][k]
    __shared__ float s_e2_total[M];
    __shared__ int s_drop_idx[8];
    __shared__ std::uint8_t s_keep[M];
    __shared__ float s_GL[3][kMaxK * kMaxK];   // in-place G -> L per channel
    __shared__ float s_rhs[3][2 * kMaxK];
    __shared__ float s_y[3][kMaxK];
    __shared__ float s_h_in[3][M];
    __shared__ float s_z[64][kMaxK + 1];       // padded +1 to eliminate 8-way SMEM bank conflicts (0B stack)
    __shared__ float s_stat_terms[4][3 * M];   // ordered [r2_tot, b2_tot, r2_dir, b2_dir] terms [ch][m]
    __shared__ float s_tot_stats[4];
    __shared__ unsigned int s_warp_cnt[4];
    __shared__ unsigned int s_warp_off[4];
    __shared__ unsigned int s_chunk_base;

    const bool pca_plus_on = (p.pca_plus >= 1);
    const bool dual = (p.direct_hdr != nullptr) && !p.indirect_only;
    const bool temp_anc_ready =
        pca_plus_on && (p.anc_hist_len != nullptr) && (p.anc_hist_ind != nullptr) &&
        (!dual || p.anc_hist_dir != nullptr);

    if (tx == 0) {
        s_active = (p.tile_state[tid] == acg_pca::kTileCandidate) ? 1 : 0;
        if (!s_active && pca_plus_on && p.anc_hist_len != nullptr) {
            p.anc_hist_len[tid] = 0.f;
            if (p.anc_hist_var != nullptr) p.anc_hist_var[tid] = 0.f;
            if (p.tile_converged != nullptr) p.tile_converged[tid] = 0u;
        }
    }
    __syncthreads();
    if (!s_active) return;

    const acg_pca::TileCoord tc = p.tiles[tid];
    const int K = p.K;
    const bool need_hat = (p.gate_mode == static_cast<int>(acg_pca::GateMode::Press));
    const int eff_trim = acg_pca::resolve_eff_trim(p.trim, p.pca_plus, K);
    const bool guarded_trim = pca_plus_on && (eff_trim > 0);

    // Cooperative load of all M=56 traced anchor values into channel-major SMEM + PCA++ safety check.
    int local_unsafe = 0;
    if (tx < M) {
        const int loc = p.anchor_local_idx[tx];
        const int px = tc.x0 + (loc % p.tile_px);
        const int py = tc.y0 + (loc / p.tile_px);
        const std::size_t idx = static_cast<std::size_t>(py) * p.w + px;
        if (dual) {
            const float d0 = p.direct_hdr[3 * idx + 0];
            const float d1 = p.direct_hdr[3 * idx + 1];
            const float d2 = p.direct_hdr[3 * idx + 2];
            const float i0 = p.linear_hdr[3 * idx + 0];
            const float i1 = p.linear_hdr[3 * idx + 1];
            const float i2 = p.linear_hdr[3 * idx + 2];
            s_anc_pri[0 * M + tx] = d0;
            s_anc_pri[1 * M + tx] = d1;
            s_anc_pri[2 * M + tx] = d2;
            s_anc_sec[0 * M + tx] = i0;
            s_anc_sec[1 * M + tx] = i1;
            s_anc_sec[2 * M + tx] = i2;
            if (pca_plus_on && (!acg_pca::is_finite_hd(d0) || !acg_pca::is_finite_hd(d1) || !acg_pca::is_finite_hd(d2) ||
                                !acg_pca::is_finite_hd(i0) || !acg_pca::is_finite_hd(i1) || !acg_pca::is_finite_hd(i2))) {
                local_unsafe = 1;
            }
        } else {
            const float v0 = p.linear_hdr[3 * idx + 0];
            const float v1 = p.linear_hdr[3 * idx + 1];
            const float v2 = p.linear_hdr[3 * idx + 2];
            s_anc_pri[0 * M + tx] = v0;
            s_anc_pri[1 * M + tx] = v1;
            s_anc_pri[2 * M + tx] = v2;
            if (pca_plus_on && (!acg_pca::is_finite_hd(v0) || !acg_pca::is_finite_hd(v1) || !acg_pca::is_finite_hd(v2))) {
                local_unsafe = 1;
            }
        }
        if (temp_anc_ready && local_unsafe == 0) {
            if ((p.static_safe != nullptr && p.static_safe[idx] == 0u) ||
                (p.disocclude != nullptr && p.disocclude[idx] != 0u)) {
                local_unsafe = 1;
            }
        }
    }
    if (tx == 0) {
        s_lam_eff = p.lam_rel;
        s_hist_mode = 0;
        s_prev_len = (temp_anc_ready && !p.reset_history) ? p.anc_hist_len[tid] : 0.f;
        s_new_len = 0.f;
        s_alpha_anc = 1.f;
    }
    const bool any_unsafe = (__syncthreads_or(local_unsafe) != 0);

    // Wave-19 Temporal Kalman Anchor Accumulation (TempAnc) + Innovation Reset.
    if (temp_anc_ready) {
        const std::size_t tile_hist_off = static_cast<std::size_t>(tid) * 3u * M;
        float* const hist_pri = dual ? (p.anc_hist_dir + tile_hist_off) : (p.anc_hist_ind + tile_hist_off);
        float* const hist_sec = dual ? (p.anc_hist_ind + tile_hist_off) : nullptr;
        float* const hist_ind = p.anc_hist_ind + tile_hist_off;
        const float prev_len = s_prev_len;

        if (any_unsafe) {
            if (tx == 0) {
                p.anc_hist_len[tid] = 0.f;
                if (p.anc_hist_var != nullptr) p.anc_hist_var[tid] = 0.f;
                if (p.tile_converged != nullptr) p.tile_converged[tid] = 0u;
                s_hist_mode = 0;
                s_new_len = 0.f;
                s_lam_eff = p.lam_rel;
            }
            __syncthreads();
        } else if (!(prev_len > 0.f) || !acg_pca::is_finite_hd(prev_len)) {
            if (tx < M) {
                for (int ch = 0; ch < 3; ++ch) {
                    hist_pri[ch * M + tx] = s_anc_pri[ch * M + tx];
                    if (dual) hist_sec[ch * M + tx] = s_anc_sec[ch * M + tx];
                }
            }
            if (tx == 0) {
                p.anc_hist_len[tid] = 1.f;
                if (p.anc_hist_var != nullptr) p.anc_hist_var[tid] = 0.f;
                if (p.tile_converged != nullptr) p.tile_converged[tid] = 0u;
                s_hist_mode = 1;
                s_new_len = 1.f;
                s_lam_eff = p.lam_rel;
            }
            __syncthreads();
        } else {
            if (tx < M) {
                for (int ch = 0; ch < 3; ++ch) {
                    const int slot = ch * M + tx;
                    const float hp = hist_pri[slot];
                    const float dp = s_anc_pri[slot] - hp;
                    s_stat_terms[0][slot] = dp * dp;
                    s_stat_terms[1][slot] = hp * hp;
                    if (dual) {
                        const float hs = hist_sec[slot];
                        const float ds = s_anc_sec[slot] - hs;
                        s_stat_terms[2][slot] = ds * ds;
                        s_stat_terms[3][slot] = hs * hs;
                    }
                }
            } else if (tx >= 64 && tx < 76) {
                const int qi = tx - 64;
                const int q = qi / 3;
                const int ch = qi - q * 3;
                const int gx0 = (q & 1) ? 4 : 0;
                const int gy0 = (q & 2) ? 3 : 0;
                const int gy1 = (q & 2) ? acg_pca::kAnchorGridY : 3;
                const float* const cur_ind_ch = (dual ? s_anc_sec : s_anc_pri) + ch * M;
                const float* const h_ind_ch = hist_ind + ch * M;
                float d_acc = 0.f, r_acc = 0.f;
                for (int gy = gy0; gy < gy1; ++gy) {
                    for (int gx = gx0; gx < gx0 + 4; ++gx) {
                        const int m = gy * acg_pca::kAnchorGridX + gx;
                        const float hv = h_ind_ch[m];
                        d_acc += (cur_ind_ch[m] - hv);
                        r_acc += hv;
                    }
                }
                s_quad_diff[qi] = d_acc * d_acc;
                s_quad_ref[qi] = r_acc * r_acc;
            }
            __syncthreads();
            if (tx < (dual ? 4 : 2)) {
                float acc_s = 0.f;
                for (int i = 0; i < 3 * M; ++i) acc_s += s_stat_terms[tx][i];
                s_tot_stats[tx] = acc_s;
            } else if (tx < 4) {
                s_tot_stats[tx] = 0.f;
            }
            __syncthreads();
            if (tx == 0) {
                const float prev_var = (p.anc_hist_var != nullptr) ? p.anc_hist_var[tid] : 0.f;
                const acg_pca::KalmanDecision kd = acg_pca::evaluate_kalman_innovation(
                    dual, prev_len, prev_var, p.innov_thresh,
                    s_tot_stats[0], s_tot_stats[1], s_tot_stats[2], s_tot_stats[3],
                    s_quad_diff, s_quad_ref);
                s_hist_mode = kd.reset ? 1 : 2;
                s_new_len = kd.new_len;
                s_alpha_anc = kd.alpha_anc;
                s_lam_eff = acg_pca::effective_eb_lambda_rel(p.lam_rel, p.eb_lam_min, kd.new_len);
                p.anc_hist_len[tid] = kd.new_len;
                if (p.anc_hist_var != nullptr) p.anc_hist_var[tid] = kd.new_var;
                if (kd.reset && p.tile_converged != nullptr) p.tile_converged[tid] = 0u;
            }
            __syncthreads();
            if (tx < M) {
                if (s_hist_mode == 1) {
                    for (int ch = 0; ch < 3; ++ch) {
                        hist_pri[ch * M + tx] = s_anc_pri[ch * M + tx];
                        if (dual) hist_sec[ch * M + tx] = s_anc_sec[ch * M + tx];
                    }
                } else {
                    const float a = s_alpha_anc;
                    const float oma = 1.f - a;
                    for (int ch = 0; ch < 3; ++ch) {
                        const int slot = ch * M + tx;
                        const float vp = oma * hist_pri[slot] + a * s_anc_pri[slot];
                        hist_pri[slot] = vp;
                        s_anc_pri[slot] = vp;
                        if (dual) {
                            const float vs = oma * hist_sec[slot] + a * s_anc_sec[slot];
                            hist_sec[slot] = vs;
                            s_anc_sec[slot] = vs;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const float* const va_tile = p.V_anchor + static_cast<std::size_t>(tid) * 3 * M * K;
    const float* const pa_tile = p.P_anchor + static_cast<std::size_t>(tid) * 3 * K * M;
    const float* const hd_tile = p.h_diag + static_cast<std::size_t>(tid) * 3 * M;

    const float lam_eff = s_lam_eff;
    const bool use_custom_lam = pca_plus_on && (fabsf(lam_eff - p.lam_rel) > 1e-7f);
    bool solve_failed = false;

    // Unified 1- or 2-pass solver sharing ONE SMEM Gram + Cholesky + Hat codepath:
    //   pass == 0: all M=56 anchors (fast P_anchor when !use_custom_lam, else SMEM Cholesky at smooth lam_eff)
    //   pass == 1: optional Trim-k (legacy dual refit, or PCA++ Guarded Trim-k indirect-only refit
    //              that preserves untrimmed direct coefficients & untrimmed direct LOO-PRESS stats)
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const bool is_trim_pass = (pass == 1);
        const int n_cur = is_trim_pass ? (M - eff_trim) : M;

        if (!is_trim_pass && !use_custom_lam) {
            // Fast O(K * M) projection c = P_anchor * b across all 3 * K <= 72 threads.
            if (tx < 3 * K) {
                const int ch = tx / K;
                const int k = tx - ch * K;
                const float* const prow = pa_tile + (static_cast<std::size_t>(ch) * K + k) * M;
                const float* const ap = s_anc_pri + ch * M;
                const float* const as = s_anc_sec + ch * M;
                float s1 = 0.f, s2 = 0.f;
                for (int m = 0; m < M; ++m) {
                    const float pw = prow[m];
                    s1 += pw * ap[m];
                    if (dual) s2 += pw * as[m];
                }
                s_c_pri[ch * K + k] = s1;
                if (dual) s_c_sec[ch * K + k] = s2;
            }
            __syncthreads();
        } else {
            if (!is_trim_pass) {
                if (tx < M) s_keep[tx] = static_cast<std::uint8_t>(tx);
                __syncthreads();
            } else {
                // Deterministic top-eff_trim selection matching CPU solve_tile_online tie-break & NaN guard.
                if (tx == 0) {
                    int valid = 1;
                    if (guarded_trim && dual &&
                        (!acg_pca::is_finite_hd(s_tot_stats[2]) || !acg_pca::is_finite_hd(s_tot_stats[3]))) {
                        valid = 0;
                    }
                    for (int m = 0; m < M && valid; ++m) {
                        if (!acg_pca::is_finite_hd(s_e2_total[m])) {
                            valid = 0;
                            break;
                        }
                    }
                    if (valid) {
                        for (int d = 0; d < eff_trim; ++d) {
                            int best_m = -1;
                            float best_v = -1.f;
                            for (int m = 0; m < M; ++m) {
                                bool already = false;
                                for (int j = 0; j < d; ++j) if (s_drop_idx[j] == m) { already = true; break; }
                                if (already) continue;
                                if (s_e2_total[m] > best_v) { best_v = s_e2_total[m]; best_m = m; }
                            }
                            if (best_m < 0) {
                                valid = 0;
                                break;
                            }
                            s_drop_idx[d] = best_m;
                        }
                    }
                    if (valid) {
                        int cnt = 0;
                        for (int m = 0; m < M; ++m) {
                            bool dropped = false;
                            for (int d = 0; d < eff_trim; ++d) if (s_drop_idx[d] == m) { dropped = true; break; }
                            if (!dropped) s_keep[cnt++] = static_cast<std::uint8_t>(m);
                        }
                        if (cnt != n_cur) valid = 0;
                    }
                    s_trim_valid = valid;
                }
                __syncthreads();
                if (!s_trim_valid) {
                    solve_failed = true;
                    break;
                }
            }

            // rhs_mode: 0 = primary only, 1 = secondary (indirect) only, 2 = both primary & secondary.
            const bool refit_ind_only = is_trim_pass && guarded_trim && dual;
            const int rhs_mode = refit_ind_only ? 1 : (dual ? 2 : 0);

            // Parallel RHS accumulation across 3 * K threads.
            if (tx < 3 * K) {
                const int ch = tx / K;
                const int k = tx - ch * K;
                const float* const Bc = va_tile + static_cast<std::size_t>(ch) * M * K;
                const float* const ap = s_anc_pri + ch * M;
                const float* const as = s_anc_sec + ch * M;
                float r0 = 0.f, r1 = 0.f;
                for (int ii = 0; ii < n_cur; ++ii) {
                    const int m = static_cast<int>(s_keep[ii]);
                    const float bv = Bc[m * K + k];
                    if (rhs_mode == 1) {
                        r0 += bv * as[m];
                    } else {
                        r0 += bv * ap[m];
                        if (rhs_mode == 2) r1 += bv * as[m];
                    }
                }
                s_rhs[ch][k] = r0;
                if (rhs_mode == 2) s_rhs[ch][K + k] = r1;
            }

            // Parallel 3-channel lower-triangular Gram G = B_in^T B_in across all 128 threads.
            const int tri_n = (K * (K + 1)) >> 1;
            const int total_tri = 3 * tri_n;
            for (int u = tx; u < total_tri; u += 128) {
                const int ch = u / tri_n;
                const int t = u - ch * tri_n;
                int i = 0, j = 0;
                acg_pca::tri_index_to_ij(t, i, j);
                const float* const Bc = va_tile + static_cast<std::size_t>(ch) * M * K;
                float s = 0.f;
                for (int ii = 0; ii < n_cur; ++ii) {
                    const int m = static_cast<int>(s_keep[ii]);
                    s += Bc[m * K + i] * Bc[m * K + j];
                }
                s_GL[ch][i * K + j] = s;
            }
            __syncthreads();

            // 3-channel parallel in-place Cholesky factorization & solve (0B local stack).
            if (tx < 3) {
                const int ch = tx;
                const int n_rhs = (rhs_mode == 2) ? 2 : 1;
                float* const c0 = (rhs_mode == 1) ? (s_c_sec + ch * K) : (s_c_pri + ch * K);
                float* const c1 = (rhs_mode == 2) ? (s_c_sec + ch * K) : nullptr;
                const bool ok = acg_pca::cholesky_factor_and_solve_inplace(
                    K, lam_eff, s_GL[ch], n_rhs, s_rhs[ch], c0, c1, s_y[ch]);
                s_chol_ok[ch] = ok ? 1 : 0;
            }
            __syncthreads();

            if (!(s_chol_ok[0] && s_chol_ok[1] && s_chol_ok[2])) {
                solve_failed = true;
                break;
            }

            // 64-thread parallel hat-matrix diagonal h_in[ch][ii] = ||L_ch^{-1} b_{ch,m}||^2.
            const bool solve_hat = need_hat && (is_trim_pass || eff_trim == 0 || (guarded_trim && dual));
            if (solve_hat && tx < 64) {
                const int total_h = 3 * n_cur;
                float* const zbuf = s_z[tx];
                for (int t = tx; t < total_h; t += 64) {
                    const int ch = t / n_cur;
                    const int ii = t - ch * n_cur;
                    const int m = static_cast<int>(s_keep[ii]);
                    const float* const bm = va_tile + (static_cast<std::size_t>(ch) * M + m) * K;
                    s_h_in[ch][ii] = acg_pca::hat_diag_from_cholesky(K, s_GL[ch], bm, zbuf);
                }
            }
            __syncthreads();
        }

        // Residual evaluation & exact ordered FP32 gate-statistic sum.
        if (!is_trim_pass) {
            const bool eval_tot = (eff_trim == 0);
            const bool eval_dir = dual && (eff_trim == 0 || guarded_trim);
            if (tx < M) {
                float e2_m = 0.f;
                for (int ch = 0; ch < 3; ++ch) {
                    const float* const brow = va_tile + (static_cast<std::size_t>(ch) * M + tx) * K;
                    const float* const c1 = s_c_pri + ch * K;
                    const float* const c2 = s_c_sec + ch * K;
                    float p1 = 0.f, p2 = 0.f;
                    for (int k = 0; k < K; ++k) {
                        const float bv = brow[k];
                        p1 += bv * c1[k];
                        if (dual) p2 += bv * c2[k];
                    }
                    const float b1 = s_anc_pri[ch * M + tx];
                    const float b2 = dual ? s_anc_sec[ch * M + tx] : 0.f;
                    const float b_tot = dual ? (b1 + b2) : b1;
                    const float r_tot = b_tot - (dual ? (p1 + p2) : p1);
                    if (guarded_trim && dual) {
                        const float r_ind = b2 - p2;
                        e2_m += r_ind * r_ind;
                    } else {
                        e2_m += r_tot * r_tot;
                    }
                    if (eval_tot || eval_dir) {
                        const float h_val = use_custom_lam ? s_h_in[ch][tx] : hd_tile[ch * M + tx];
                        const float denom_h = need_hat ? fmaxf(1.f - h_val, 0.15f) : 1.f;
                        const int slot = ch * M + tx;
                        if (eval_tot) {
                            const float rt_g = r_tot / denom_h;
                            s_stat_terms[0][slot] = rt_g * rt_g;
                            s_stat_terms[1][slot] = b_tot * b_tot;
                        }
                        if (eval_dir) {
                            const float rd_g = (b1 - p1) / denom_h;
                            s_stat_terms[2][slot] = rd_g * rd_g;
                            s_stat_terms[3][slot] = b1 * b1;
                        }
                    }
                }
                s_e2_total[tx] = e2_m;
            }
            __syncthreads();
            if (eval_tot || eval_dir) {
                if (eval_tot) {
                    if (tx < (dual ? 4 : 2)) {
                        float acc_s = 0.f;
                        for (int i = 0; i < 3 * M; ++i) acc_s += s_stat_terms[tx][i];
                        s_tot_stats[tx] = acc_s;
                    } else if (tx < 4) {
                        s_tot_stats[tx] = 0.f;
                    }
                } else if (tx == 2 || tx == 3) {
                    float acc_s = 0.f;
                    for (int i = 0; i < 3 * M; ++i) acc_s += s_stat_terms[tx][i];
                    s_tot_stats[tx] = acc_s;
                }
                __syncthreads();
            }
            if (eff_trim == 0) break;
        } else {
            const bool eval_dir_trimmed = dual && !guarded_trim;
            if (tx < n_cur) {
                const int m = static_cast<int>(s_keep[tx]);
                for (int ch = 0; ch < 3; ++ch) {
                    const float* const brow = va_tile + (static_cast<std::size_t>(ch) * M + m) * K;
                    const float* const c1 = s_c_pri + ch * K;
                    const float* const c2 = s_c_sec + ch * K;
                    float p1 = 0.f, p2 = 0.f;
                    for (int k = 0; k < K; ++k) {
                        const float bv = brow[k];
                        p1 += bv * c1[k];
                        if (dual) p2 += bv * c2[k];
                    }
                    const float b1 = s_anc_pri[ch * M + m];
                    const float b_tot = dual ? (b1 + s_anc_sec[ch * M + m]) : b1;
                    const float r_tot = b_tot - (dual ? (p1 + p2) : p1);
                    const float denom_h = need_hat ? fmaxf(1.f - s_h_in[ch][tx], 0.15f) : 1.f;
                    const float rt_g = r_tot / denom_h;
                    const int slot = ch * n_cur + tx;
                    s_stat_terms[0][slot] = rt_g * rt_g;
                    s_stat_terms[1][slot] = b_tot * b_tot;
                    if (eval_dir_trimmed) {
                        const float rd_g = (b1 - p1) / denom_h;
                        s_stat_terms[2][slot] = rd_g * rd_g;
                        s_stat_terms[3][slot] = b1 * b1;
                    }
                }
            }
            __syncthreads();
            if (eval_dir_trimmed) {
                if (tx < 4) {
                    float acc_s = 0.f;
                    for (int i = 0; i < 3 * n_cur; ++i) acc_s += s_stat_terms[tx][i];
                    s_tot_stats[tx] = acc_s;
                }
            } else {
                if (tx < 2) {
                    float acc_s = 0.f;
                    for (int i = 0; i < 3 * n_cur; ++i) acc_s += s_stat_terms[tx][i];
                    s_tot_stats[tx] = acc_s;
                } else if (!dual && tx < 4) {
                    s_tot_stats[tx] = 0.f;
                }
            }
            __syncthreads();
        }
    }

    // Final residual gate & tile state update (exact finiteness + threshold parity with CPU solve_tile_online).
    if (tx == 0) {
        float rel_err = 1e9f;
        bool acc = false;
        if (!solve_failed) {
            const float r2_tot = s_tot_stats[0];
            const float b2_tot = s_tot_stats[1];
            const float r2_dir = s_tot_stats[2];
            const float b2_dir = s_tot_stats[3];
            const bool stats_finite =
                acg_pca::is_finite_hd(r2_tot) && acg_pca::is_finite_hd(b2_tot) &&
                (!dual || (acg_pca::is_finite_hd(r2_dir) && acg_pca::is_finite_hd(b2_dir)));
            if (stats_finite) {
                const float min_b2 = 1e-4f * static_cast<float>(M);
                const float rel_tot = sqrtf(r2_tot / acg_pca::fmax_hd(b2_tot, min_b2));
                const bool has_direct_anchor = dual && (b2_dir > min_b2);
                const float eff_tot_th = (has_direct_anchor && p.total_threshold > p.threshold)
                    ? p.total_threshold : p.threshold;
                bool ok = acg_pca::is_finite_hd(rel_tot) && (rel_tot <= eff_tot_th);
                float rel = rel_tot;
                bool dir_finite = true;
                if (has_direct_anchor) {
                    const float rel_dir = sqrtf(r2_dir / b2_dir);
                    if (!acg_pca::is_finite_hd(rel_dir)) {
                        dir_finite = false;
                    } else {
                        if (rel_dir > p.threshold) ok = false;
                        const float scaled_tot = (p.threshold > 0.f && eff_tot_th > p.threshold)
                            ? (rel_tot * (p.threshold / eff_tot_th)) : rel_tot;
                        rel = (rel_dir > scaled_tot) ? rel_dir : scaled_tot;
                    }
                }
                if (dir_finite && acg_pca::is_finite_hd(rel)) {
                    rel_err = rel;
                    acc = ok;
                }
            }
        }
        if (p.force_mode == 1) acc = false;
        else if (p.force_mode == 2 && acg_pca::is_finite_hd(rel_err) && rel_err < 1e8f) acc = true;

        s_accept = acc ? 1 : 0;
        if (temp_anc_ready && p.tile_converged != nullptr) {
            p.tile_converged[tid] = (!any_unsafe && acc)
                ? acg_pca::classify_tile_convergence(s_new_len)
                : static_cast<std::uint8_t>(0u);
        }
        if (acc) {
            p.tile_state[tid] = acg_pca::kTileAccepted;
            atomicAdd(&p.counters[kCtrAccepted], 1u);
        } else {
            p.tile_state[tid] = acg_pca::kTileFallback;
            atomicAdd(&p.counters[kCtrFallback], 1u);
        }
    }
    __syncthreads();

    if (s_accept != 0) {
        // 100% coalesced reconstruction using device-transposed V_full[tid][ch][k][loc].
        const std::size_t ch_stride = static_cast<std::size_t>(p.P) * static_cast<std::size_t>(K);
        const float* const vf_base = p.V_full + static_cast<std::size_t>(tid) * 3u * ch_stride;
        const float* const vf0 = vf_base;
        const float* const vf1 = vf_base + ch_stride;
        const float* const vf2 = vf_base + 2u * ch_stride;
        for (int loc = tx; loc < p.P; loc += 128) {
            const int lx = loc % p.tile_px;
            const int ly = loc / p.tile_px;
            const std::size_t idx = static_cast<std::size_t>(tc.y0 + ly) * p.w + (tc.x0 + lx);
            float p0 = 0.f, p1 = 0.f, p2 = 0.f;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f;
            for (int k = 0; k < K; ++k) {
                const std::size_t off = static_cast<std::size_t>(k) * static_cast<std::size_t>(p.P) +
                                        static_cast<std::size_t>(loc);
                const float v0 = vf0[off];
                const float v1 = vf1[off];
                const float v2 = vf2[off];
                p0 += v0 * s_c_pri[0 * K + k];
                p1 += v1 * s_c_pri[1 * K + k];
                p2 += v2 * s_c_pri[2 * K + k];
                if (dual) {
                    s0 += v0 * s_c_sec[0 * K + k];
                    s1 += v1 * s_c_sec[1 * K + k];
                    s2 += v2 * s_c_sec[2 * K + k];
                }
            }
            if (dual) {
                p.direct_hdr[3 * idx + 0] = fmaxf(0.f, p0);
                p.direct_hdr[3 * idx + 1] = fmaxf(0.f, p1);
                p.direct_hdr[3 * idx + 2] = fmaxf(0.f, p2);
                p.linear_hdr[3 * idx + 0] = fmaxf(0.f, s0);
                p.linear_hdr[3 * idx + 1] = fmaxf(0.f, s1);
                p.linear_hdr[3 * idx + 2] = fmaxf(0.f, s2);
            } else {
                p.linear_hdr[3 * idx + 0] = fmaxf(0.f, p0);
                p.linear_hdr[3 * idx + 1] = fmaxf(0.f, p1);
                p.linear_hdr[3 * idx + 2] = fmaxf(0.f, p2);
            }
        }
    } else {
        // Deterministic spatial-order warp-ballot fallback compaction with amortization pre-filter:
        // static-safe skipped pixels get the -1.f SVGF sentinel immediately and NEVER dilute warps
        // in render_pca_fallback_pixels (up to 4x higher SIMT lane efficiency under pat4).
        const bool pre_filter = (p.rt_amortize_mode > 0 && p.static_safe != nullptr && p.prev_hist != nullptr);
        for (int base_loc = 0; base_loc < p.P; base_loc += 128) {
            const int loc = base_loc + tx;
            bool keep_px = false;
            int px = 0, py = 0;
            if (loc < p.P) {
                px = tc.x0 + (loc % p.tile_px);
                py = tc.y0 + (loc / p.tile_px);
                const std::size_t idx = static_cast<std::size_t>(py) * p.w + px;
                if (p.pixel_role[idx] == acg_pca::kRolePendingInterior) {
                    if (pre_filter) {
                        bool unocc_cell = false;
                        if (p.rt_adaptive > 0 && p.penumbra.cells) {
                            const acg_scene_detail::PenumbraHint ph =
                                acg_scene_detail::lookup_penumbra_hint(p.penumbra, px, py);
                            unocc_cell = (ph.certified_cell && !ph.clipped_cell &&
                                          ph.blocker_mask == 0 && ph.contact_mask == 0);
                        }
                        const std::uint8_t dis_flg = p.disocclude ? p.disocclude[idx] : static_cast<std::uint8_t>(0u);
                        const bool is_ball_halo = p.ball_halo != nullptr && p.ball_halo[idx] != 0u;
                        const std::size_t row_off = static_cast<std::size_t>(py) * static_cast<std::size_t>(p.w);
                        if (acg_svgf::rt_amortize_should_skip(
                                px, py, p.rt_amortize_mode, p.amort_frame_parity, p.amort_target4, p.amort_hist_min,
                                p.static_safe + row_off, p.prev_hist + row_off,
                                dis_flg, is_ball_halo,
                                p.gbuf ? (p.gbuf + row_off) : nullptr, unocc_cell)) {
                            p.linear_hdr[3 * idx + 0] = -1.f;
                            p.linear_hdr[3 * idx + 1] = 0.f;
                            p.linear_hdr[3 * idx + 2] = 0.f;
                        } else {
                            keep_px = true;
                        }
                    } else {
                        keep_px = true;
                    }
                }
            }
            const unsigned wmask = __ballot_sync(0xffffffffu, keep_px);
            const unsigned wcnt = static_cast<unsigned>(__popc(wmask));
            const unsigned woff = static_cast<unsigned>(__popc(wmask & ((1u << lane) - 1u)));
            if (lane == 0) s_warp_cnt[warp] = wcnt;
            __syncthreads();
            if (tx == 0) {
                unsigned acc_off = 0u;
                for (int w = 0; w < 4; ++w) {
                    s_warp_off[w] = acc_off;
                    acc_off += s_warp_cnt[w];
                }
                s_chunk_base = (acc_off > 0u) ? atomicAdd(&p.counters[kCtrFallbackCount], acc_off) : 0u;
            }
            __syncthreads();
            if (keep_px) {
                const unsigned dst = s_chunk_base + s_warp_off[warp] + woff;
                if (dst < p.fallback_cap) {
                    p.fallback_pixels[dst] = (static_cast<std::uint32_t>(py) << 16) |
                                             static_cast<std::uint32_t>(px);
                }
            }
            __syncthreads();
        }
    }
}

__device__ inline unsigned char gpu_pca_display_byte(float linear) {
    if (!(linear > 0.0f)) return 0;
    // Matches render.cu display_reference() bit-for-bit: per-channel Reinhard + piecewise sRGB.
    const float t = (linear > 1.0f) ? (1.0f - 1.0f / (1.0f + linear))
                                    : (linear / (1.0f + linear));
    const float s = (t <= 0.0031308f) ? (12.92f * t)
                                      : (1.055f * powf(t, 1.0f / 2.4f) - 0.055f);
    return static_cast<unsigned char>(255.0f * s + 0.5f);
}

__global__ void gpu_tonemap_linear_to_rgb8_kernel(
    const float* __restrict__ linear_hdr, unsigned char* __restrict__ rgb8, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    rgb8[3 * i + 0] = gpu_pca_display_byte(linear_hdr[3 * i + 0]);
    rgb8[3 * i + 1] = gpu_pca_display_byte(linear_hdr[3 * i + 1]);
    rgb8[3 * i + 2] = gpu_pca_display_byte(linear_hdr[3 * i + 2]);
}

// Device RAII state uploaded once when PcaTileBasis is constructed.
struct CudaPcaState {
    acg_pca::TileCoord* d_tiles = nullptr;
    int* d_anchor_idx = nullptr;
    float* d_V_full = nullptr;
    float* d_V_anchor = nullptr;
    float* d_P_anchor = nullptr;
    float* d_h_diag = nullptr;
    std::uint8_t* d_tile_state = nullptr;
    std::uint8_t* d_pixel_role = nullptr;
    std::uint32_t* d_fallback_pixels = nullptr;
    unsigned int* d_counters = nullptr; // [0]=acc, [1]=fb, [2]=cand, [3]=fb_count, [4]=fb_cursor
    unsigned int* d_fallback_count = nullptr;
    unsigned int* d_fallback_cursor = nullptr;
    // Wave-19 PCA++ TempAnc buffers (allocated ONLY when pca_plus >= 1 -> 0B VRAM when pca_plus == 0).
    float* d_anc_hist_dir = nullptr;          // [num_tiles * 3 * kNumAnchors] [tid][ch][m]
    float* d_anc_hist_ind = nullptr;          // [num_tiles * 3 * kNumAnchors] [tid][ch][m]
    float* d_anc_hist_len = nullptr;          // [num_tiles]
    float* d_anc_hist_var = nullptr;          // [num_tiles]
    std::uint8_t* d_tile_converged = nullptr; // [num_tiles] 0: len<4, 1: 4<=len<8, 2: len>=8
    std::int16_t* d_grid_tile_id = nullptr;   // [grid_nx * grid_ny] O(1) (tx,ty)->tid map for Pass 1 anchor SPP decay
    std::vector<std::int16_t> h_grid_tile_id;
    std::uint32_t fallback_cap = 0u;
    int w = 0, h = 0, tile_px = 0, P = 0, K = 0, grid_nx = 0, grid_ny = 0, num_tiles = 0;
    float lam_rel = 0.015f;

    CudaPcaState() = default;
    ~CudaPcaState() { release(); }
    CudaPcaState(const CudaPcaState&) = delete;
    CudaPcaState& operator=(const CudaPcaState&) = delete;
    CudaPcaState(CudaPcaState&&) = delete;
    CudaPcaState& operator=(CudaPcaState&&) = delete;

    void release() {
        auto fre = [](auto*& ptr) {
            if (ptr) { cudaFree(ptr); ptr = nullptr; }
        };
        fre(d_tiles);
        fre(d_anchor_idx);
        fre(d_V_full);
        fre(d_V_anchor);
        fre(d_P_anchor);
        fre(d_h_diag);
        fre(d_tile_state);
        fre(d_pixel_role);
        fre(d_fallback_pixels);
        fre(d_counters);
        fre(d_anc_hist_dir);
        fre(d_anc_hist_ind);
        fre(d_anc_hist_len);
        fre(d_anc_hist_var);
        fre(d_tile_converged);
        fre(d_grid_tile_id);
        h_grid_tile_id.clear();
        d_fallback_count = nullptr;
        d_fallback_cursor = nullptr;
        fallback_cap = 0u;
        grid_nx = 0;
        grid_ny = 0;
        num_tiles = 0;
    }

    static void chk(cudaError_t e, const char* op) {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("CUDA PCA ") + op + ": " + cudaGetErrorString(e));
    }

    std::size_t temp_anc_vram_bytes() const {
        if (!d_anc_hist_len || num_tiles <= 0) return 0u;
        const std::size_t nt = static_cast<std::size_t>(num_tiles);
        const std::size_t anc_bytes = nt * 3u * static_cast<std::size_t>(acg_pca::kNumAnchors) * sizeof(float);
        const std::size_t grid_bytes = d_grid_tile_id
            ? (static_cast<std::size_t>(grid_nx) * static_cast<std::size_t>(grid_ny) * sizeof(std::int16_t))
            : 0u;
        return 2u * anc_bytes + 2u * nt * sizeof(float) + nt + grid_bytes;
    }

    void ensure_pca_plus_buffers(cudaStream_t stream = 0) {
        if (num_tiles <= 0 || d_anc_hist_len != nullptr) return;
        const std::size_t nt = static_cast<std::size_t>(num_tiles);
        const std::size_t anc_bytes = nt * 3u * static_cast<std::size_t>(acg_pca::kNumAnchors) * sizeof(float);
        chk(cudaMalloc(&d_anc_hist_dir, anc_bytes), "malloc anc_hist_dir");
        chk(cudaMalloc(&d_anc_hist_ind, anc_bytes), "malloc anc_hist_ind");
        chk(cudaMalloc(&d_anc_hist_len, nt * sizeof(float)), "malloc anc_hist_len");
        chk(cudaMalloc(&d_anc_hist_var, nt * sizeof(float)), "malloc anc_hist_var");
        chk(cudaMalloc(&d_tile_converged, nt), "malloc tile_converged");
        chk(cudaMemsetAsync(d_anc_hist_dir, 0, anc_bytes, stream), "zero anc_hist_dir");
        chk(cudaMemsetAsync(d_anc_hist_ind, 0, anc_bytes, stream), "zero anc_hist_ind");
        chk(cudaMemsetAsync(d_anc_hist_len, 0, nt * sizeof(float), stream), "zero anc_hist_len");
        chk(cudaMemsetAsync(d_anc_hist_var, 0, nt * sizeof(float), stream), "zero anc_hist_var");
        chk(cudaMemsetAsync(d_tile_converged, 0, nt, stream), "zero tile_converged");
        if (!h_grid_tile_id.empty()) {
            const std::size_t gbytes = h_grid_tile_id.size() * sizeof(std::int16_t);
            chk(cudaMalloc(&d_grid_tile_id, gbytes), "malloc grid_tile_id");
            chk(cudaMemcpy(d_grid_tile_id, h_grid_tile_id.data(), gbytes, cudaMemcpyHostToDevice),
                "copy grid_tile_id");
        }
    }

    void reset_history_async(cudaStream_t stream = 0) {
        if (num_tiles <= 0 || d_anc_hist_len == nullptr) return;
        const std::size_t nt = static_cast<std::size_t>(num_tiles);
        chk(cudaMemsetAsync(d_anc_hist_len, 0, nt * sizeof(float), stream), "reset anc_hist_len");
        if (d_anc_hist_var) chk(cudaMemsetAsync(d_anc_hist_var, 0, nt * sizeof(float), stream), "reset anc_hist_var");
        if (d_tile_converged) chk(cudaMemsetAsync(d_tile_converged, 0, nt, stream), "reset tile_converged");
    }

    void upload(const acg_pca::PcaTileBasis& b, bool enable_pca_plus = false) {
        release();
        if (!b.valid()) return;
        w = b.w; h = b.h; tile_px = b.tile_px; P = b.P; K = b.K;
        grid_nx = b.grid_nx; grid_ny = b.grid_ny;
        num_tiles = b.num_tiles();
        lam_rel = b.lam_rel;
        fallback_cap = static_cast<std::uint32_t>(w) * static_cast<std::uint32_t>(h);

        if (grid_nx > 0 && grid_ny > 0) {
            h_grid_tile_id.assign(static_cast<std::size_t>(grid_nx) * static_cast<std::size_t>(grid_ny),
                                  static_cast<std::int16_t>(-1));
            for (int tid = 0; tid < num_tiles; ++tid) {
                const acg_pca::TileCoord tc = b.tiles[static_cast<std::size_t>(tid)];
                if (tc.tx >= 0 && tc.tx < grid_nx && tc.ty >= 0 && tc.ty < grid_ny) {
                    h_grid_tile_id[static_cast<std::size_t>(tc.ty) * grid_nx + tc.tx] =
                        static_cast<std::int16_t>(tid);
                }
            }
        }

        // Transpose V_full once from [tid][ch][loc][k] -> [tid][ch][k][loc] for 100% coalesced GPU reads.
        std::vector<float> vf_coalesced;
        acg_pca::transpose_v_full_coalesced(b.V_full, num_tiles, P, K, vf_coalesced);

        chk(cudaMalloc(&d_tiles, b.tiles.size() * sizeof(acg_pca::TileCoord)), "malloc tiles");
        chk(cudaMalloc(&d_anchor_idx, sizeof(b.anchor_local_idx)), "malloc anchor_idx");
        chk(cudaMalloc(&d_V_full, vf_coalesced.size() * sizeof(float)), "malloc V_full");
        chk(cudaMalloc(&d_V_anchor, b.V_anchor.size() * sizeof(float)), "malloc V_anchor");
        chk(cudaMalloc(&d_P_anchor, b.P_anchor.size() * sizeof(float)), "malloc P_anchor");
        chk(cudaMalloc(&d_h_diag, b.h_diag.size() * sizeof(float)), "malloc h_diag");
        chk(cudaMalloc(&d_tile_state, static_cast<std::size_t>(num_tiles)), "malloc tile_state");
        chk(cudaMalloc(&d_pixel_role, static_cast<std::size_t>(w) * h), "malloc pixel_role");
        chk(cudaMalloc(&d_fallback_pixels, static_cast<std::size_t>(fallback_cap) * sizeof(std::uint32_t)), "malloc fallback_pixels");
        chk(cudaMalloc(&d_counters, kNumCounters * sizeof(unsigned int)), "malloc counters");
        d_fallback_count = d_counters + kCtrFallbackCount;
        d_fallback_cursor = d_counters + kCtrFallbackCursor;

        chk(cudaMemcpy(d_tiles, b.tiles.data(), b.tiles.size() * sizeof(acg_pca::TileCoord), cudaMemcpyHostToDevice), "copy tiles");
        chk(cudaMemcpy(d_anchor_idx, b.anchor_local_idx, sizeof(b.anchor_local_idx), cudaMemcpyHostToDevice), "copy anchor_idx");
        chk(cudaMemcpy(d_V_full, vf_coalesced.data(), vf_coalesced.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V_full");
        chk(cudaMemcpy(d_V_anchor, b.V_anchor.data(), b.V_anchor.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V_anchor");
        chk(cudaMemcpy(d_P_anchor, b.P_anchor.data(), b.P_anchor.size() * sizeof(float), cudaMemcpyHostToDevice), "copy P_anchor");
        chk(cudaMemcpy(d_h_diag, b.h_diag.data(), b.h_diag.size() * sizeof(float), cudaMemcpyHostToDevice), "copy h_diag");
        if (enable_pca_plus) ensure_pca_plus_buffers(0);
    }

    void classify_async(
        const acg_scene_detail::Balls& curr_balls,
        const acg_scene_detail::Balls* prev_balls,
        int guard_mode,
        const std::uint8_t* d_disocclude,
        cudaStream_t stream = 0,
        int pca_plus = 0,
        bool reset_history = false) {
        if (num_tiles <= 0) return;
        chk(cudaMemsetAsync(d_pixel_role, 0, static_cast<std::size_t>(w) * h, stream), "memset pixel_role");
        chk(cudaMemsetAsync(d_counters, 0, kNumCounters * sizeof(unsigned int), stream), "memset counters");

        GpuClassifyParams cp{};
        cp.w = w; cp.h = h; cp.tile_px = tile_px; cp.P = P; cp.num_tiles = num_tiles;
        cp.guard_mode = guard_mode;
        cp.tiles = d_tiles; cp.anchor_local_idx = d_anchor_idx;
        cp.disocclude = d_disocclude;
        cp.tile_state = d_tile_state; cp.pixel_role = d_pixel_role; cp.counters = d_counters;
        if (pca_plus >= 1) {
            ensure_pca_plus_buffers(stream);
            if (reset_history) reset_history_async(stream);
            cp.anc_hist_len = d_anc_hist_len;
            cp.anc_hist_var = d_anc_hist_var;
            cp.tile_converged = d_tile_converged;
        }
        cp.num_ex_boxes = acg_pca::detail::build_ball_exclusion_boxes(
            w, h, curr_balls, prev_balls, guard_mode, cp.ex_boxes);

        gpu_pca_classify_tiles_kernel<<<static_cast<unsigned>(num_tiles), 128u, 0, stream>>>(cp);
        chk(cudaGetLastError(), "launch classify");
    }

    void solve_and_reconstruct_async(
        const acg_pca::Options& opt,
        int svgf_mode,
        float* d_linear_hdr,
        float* d_direct_hdr,
        const acg_launch::CudaFrameParams* amort_fp,
        cudaStream_t stream = 0,
        float total_threshold = 0.f,
        bool reset_history = false) {
        if (num_tiles <= 0) return;
        GpuSolveParams sp{};
        sp.w = w; sp.h = h; sp.tile_px = tile_px; sp.P = P; sp.K = K; sp.num_tiles = num_tiles;
        sp.trim = opt.trim;
        sp.gate_mode = static_cast<int>(opt.gate);
        sp.force_mode = opt.force_mode;
        sp.threshold = acg_pca::effective_threshold(opt, svgf_mode);
        sp.total_threshold = (total_threshold > 0.f) ? total_threshold : opt.total_threshold;
        sp.lam_rel = lam_rel;
        sp.fallback_cap = fallback_cap;
        sp.tiles = d_tiles; sp.anchor_local_idx = d_anchor_idx;
        sp.V_full = d_V_full; sp.V_anchor = d_V_anchor; sp.P_anchor = d_P_anchor; sp.h_diag = d_h_diag;
        sp.linear_hdr = d_linear_hdr; sp.direct_hdr = d_direct_hdr;
        sp.tile_state = d_tile_state; sp.pixel_role = d_pixel_role;
        sp.fallback_pixels = d_fallback_pixels; sp.counters = d_counters;
        sp.pca_plus = opt.pca_plus;
        sp.indirect_only = opt.indirect_only;
        sp.reset_history = reset_history;
        sp.innov_thresh = opt.innov_thresh;
        sp.eb_lam_min = opt.eb_lam_min;
        if (opt.pca_plus >= 1) {
            ensure_pca_plus_buffers(stream);
            sp.anc_hist_dir = d_anc_hist_dir;
            sp.anc_hist_ind = d_anc_hist_ind;
            sp.anc_hist_len = d_anc_hist_len;
            sp.anc_hist_var = d_anc_hist_var;
            sp.tile_converged = d_tile_converged;
        }
        if (amort_fp) {
            sp.static_safe = amort_fp->static_safe;
            sp.disocclude = amort_fp->disocclude;
            if (amort_fp->rt_amortize_mode > 0 && amort_fp->static_safe && amort_fp->prev_hist) {
                sp.gbuf = amort_fp->gbuf;
                sp.prev_hist = amort_fp->prev_hist;
                sp.ball_halo = amort_fp->ball_halo;
                sp.penumbra = amort_fp->penumbra;
                sp.rt_adaptive = amort_fp->rt_adaptive;
                sp.rt_amortize_mode = amort_fp->rt_amortize_mode;
                sp.amort_frame_parity = amort_fp->amort_frame_parity;
                sp.amort_target4 = amort_fp->amort_target4;
                sp.amort_hist_min = amort_fp->amort_hist_min;
            }
        }

        gpu_pca_solve_and_reconstruct_kernel<<<static_cast<unsigned>(num_tiles), 128u, 0, stream>>>(sp);
        chk(cudaGetLastError(), "launch solve");
    }

    void readback_stats(int& out_cand, int& out_acc, int& out_fb, unsigned int& out_fb_px) const {
        unsigned int h_cnt[kNumCounters]{};
        if (d_counters) chk(cudaMemcpy(h_cnt, d_counters, sizeof(h_cnt), cudaMemcpyDeviceToHost), "readback counters");
        out_acc = static_cast<int>(h_cnt[kCtrAccepted]);
        out_fb = static_cast<int>(h_cnt[kCtrFallback]);
        out_cand = static_cast<int>(h_cnt[kCtrCandidates]);
        out_fb_px = h_cnt[kCtrFallbackCount];
    }
};

} // namespace acg_pca_cuda

#endif // __CUDACC__
#endif // ACG_PCA_TILE_CUDA_CUH_INCLUDED

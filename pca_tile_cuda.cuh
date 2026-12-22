#ifndef ACG_PCA_TILE_CUDA_CUH_INCLUDED
#define ACG_PCA_TILE_CUDA_CUH_INCLUDED

// Zero-host-sync CUDA implementation of acg_pca::PcaTileBasis online classification,
// solve + reconstruction, fallback pixel compaction, and linear HDR tonemap.
// Shares exact ACG_PCA_HD solver math with pca_tile.h.

#ifdef __CUDACC__

#include "pca_tile.h"
#include "scene.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace acg_pca_cuda {

struct GpuClassifyParams {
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
    unsigned int* stats = nullptr; // [0]=accepted, [1]=fallback, [2]=candidates
};

struct GpuSolveParams {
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
    float lam_rel = 0.015f;
    std::uint32_t fallback_cap = 0u;
    const acg_pca::TileCoord* tiles = nullptr;
    const int* anchor_local_idx = nullptr;
    const float* V_full = nullptr;
    const float* V_anchor = nullptr;
    const float* P_anchor = nullptr;
    const float* h_diag = nullptr;
    float* linear_hdr = nullptr;
    float* direct_hdr = nullptr;
    std::uint8_t* tile_state = nullptr;
    const std::uint8_t* pixel_role = nullptr;
    std::uint32_t* fallback_pixels = nullptr;
    unsigned int* fallback_count = nullptr;
    unsigned int* stats = nullptr; // [0]=accepted, [1]=fallback, [2]=candidates
};

__global__ void gpu_pca_classify_tiles_kernel(const GpuClassifyParams p) {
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
            const acg_pca::ExBox& b = p.ex_boxes[i];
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
        if (threadIdx.x == 0) p.tile_state[tid] = acg_pca::kTileExact;
        return;
    }

    if (threadIdx.x == 0) {
        p.tile_state[tid] = acg_pca::kTileCandidate;
        atomicAdd(&p.stats[2], 1u);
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

__global__ void gpu_pca_solve_and_reconstruct_kernel(const GpuSolveParams p) {
    const int tid = static_cast<int>(blockIdx.x);
    if (tid >= p.num_tiles) return;

    __shared__ int s_active;
    __shared__ int s_accept;
    __shared__ float s_anc_pri[acg_pca::kNumAnchors * 3];
    __shared__ float s_anc_sec[acg_pca::kNumAnchors * 3];
    __shared__ float s_c_pri[3 * acg_pca::kMaxK];
    __shared__ float s_c_sec[3 * acg_pca::kMaxK];
    __shared__ acg_pca::SolveScratch s_scratch;
    __shared__ unsigned int s_fb_base;

    if (threadIdx.x == 0) {
        s_active = (p.tile_state[tid] == acg_pca::kTileCandidate) ? 1 : 0;
    }
    __syncthreads();
    if (!s_active) return;

    const acg_pca::TileCoord tc = p.tiles[tid];
    const bool dual = (p.direct_hdr != nullptr);

    // Cooperative load of all 56 traced anchor values into shared memory.
    if (threadIdx.x < acg_pca::kNumAnchors) {
        const int m = static_cast<int>(threadIdx.x);
        const int loc = p.anchor_local_idx[m];
        const int px = tc.x0 + (loc % p.tile_px);
        const int py = tc.y0 + (loc / p.tile_px);
        const std::size_t idx = static_cast<std::size_t>(py) * p.w + px;
        if (dual) {
            s_anc_pri[3 * m + 0] = p.direct_hdr[3 * idx + 0];
            s_anc_pri[3 * m + 1] = p.direct_hdr[3 * idx + 1];
            s_anc_pri[3 * m + 2] = p.direct_hdr[3 * idx + 2];
            s_anc_sec[3 * m + 0] = p.linear_hdr[3 * idx + 0];
            s_anc_sec[3 * m + 1] = p.linear_hdr[3 * idx + 1];
            s_anc_sec[3 * m + 2] = p.linear_hdr[3 * idx + 2];
        } else {
            s_anc_pri[3 * m + 0] = p.linear_hdr[3 * idx + 0];
            s_anc_pri[3 * m + 1] = p.linear_hdr[3 * idx + 1];
            s_anc_pri[3 * m + 2] = p.linear_hdr[3 * idx + 2];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const float* va = p.V_anchor + static_cast<std::size_t>(tid) * 3 * acg_pca::kNumAnchors * p.K;
        const float* pa = p.P_anchor + static_cast<std::size_t>(tid) * 3 * p.K * acg_pca::kNumAnchors;
        const float* hd = p.h_diag + static_cast<std::size_t>(tid) * 3 * acg_pca::kNumAnchors;
        float rel_err = 0.f;
        bool acc = acg_pca::solve_tile_online(
            p.K, p.lam_rel, p.trim, p.gate_mode, p.threshold,
            va, pa, hd,
            s_anc_pri, dual ? s_anc_sec : nullptr,
            s_c_pri, dual ? s_c_sec : nullptr,
            rel_err, &s_scratch);
        if (p.force_mode == 1) acc = false;
        else if (p.force_mode == 2 && isfinite(rel_err) && rel_err < 1e8f) acc = true;

        s_accept = acc ? 1 : 0;
        if (acc) {
            p.tile_state[tid] = acg_pca::kTileAccepted;
            atomicAdd(&p.stats[0], 1u);
        } else {
            p.tile_state[tid] = acg_pca::kTileFallback;
            atomicAdd(&p.stats[1], 1u);
            // Reserve exact fallback pixel slots for this tile in one atomicAdd (zero warp contention).
            const unsigned int need = static_cast<unsigned int>(p.P - acg_pca::kNumAnchors);
            s_fb_base = atomicAdd(p.fallback_count, need);
        }
    }
    __syncthreads();

    if (s_accept != 0) {
        const float* vf_base = p.V_full + static_cast<std::size_t>(tid) * 3 * p.P * p.K;
        const float* vf0 = vf_base + static_cast<std::size_t>(0) * p.P * p.K;
        const float* vf1 = vf_base + static_cast<std::size_t>(1) * p.P * p.K;
        const float* vf2 = vf_base + static_cast<std::size_t>(2) * p.P * p.K;
        for (int loc = static_cast<int>(threadIdx.x); loc < p.P; loc += static_cast<int>(blockDim.x)) {
            const int lx = loc % p.tile_px;
            const int ly = loc / p.tile_px;
            const std::size_t idx = static_cast<std::size_t>(tc.y0 + ly) * p.w + (tc.x0 + lx);
            const float* r0 = vf0 + static_cast<std::size_t>(loc) * p.K;
            const float* r1 = vf1 + static_cast<std::size_t>(loc) * p.K;
            const float* r2 = vf2 + static_cast<std::size_t>(loc) * p.K;
            float p0 = 0.f, p1 = 0.f, p2 = 0.f;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f;
            for (int k = 0; k < p.K; ++k) {
                p0 += r0[k] * s_c_pri[0 * p.K + k];
                p1 += r1[k] * s_c_pri[1 * p.K + k];
                p2 += r2[k] * s_c_pri[2 * p.K + k];
                if (dual) {
                    s0 += r0[k] * s_c_sec[0 * p.K + k];
                    s1 += r1[k] * s_c_sec[1 * p.K + k];
                    s2 += r2[k] * s_c_sec[2 * p.K + k];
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
        // Compact ONLY non-anchor (role == kRolePendingInterior) pixels into the reserved block slice.
        __shared__ unsigned int s_local_pos;
        if (threadIdx.x == 0) s_local_pos = 0u;
        __syncthreads();
        for (int loc = static_cast<int>(threadIdx.x); loc < p.P; loc += static_cast<int>(blockDim.x)) {
            const int lx = loc % p.tile_px;
            const int ly = loc / p.tile_px;
            const int px = tc.x0 + lx;
            const int py = tc.y0 + ly;
            if (p.pixel_role[static_cast<std::size_t>(py) * p.w + px] == acg_pca::kRolePendingInterior) {
                const unsigned int off = atomicAdd(&s_local_pos, 1u);
                const unsigned int dst = s_fb_base + off;
                if (dst < p.fallback_cap) {
                    p.fallback_pixels[dst] = (static_cast<std::uint32_t>(py) << 16) |
                                             static_cast<std::uint32_t>(px);
                }
            }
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
    unsigned int* d_fallback_count = nullptr;
    unsigned int* d_stats = nullptr; // [0]=accepted, [1]=fallback, [2]=candidates
    std::uint32_t fallback_cap = 0u;
    int w = 0, h = 0, tile_px = 0, P = 0, K = 0, num_tiles = 0;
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
        fre(d_fallback_count);
        fre(d_stats);
        fallback_cap = 0u;
        num_tiles = 0;
    }

    static void chk(cudaError_t e, const char* op) {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("CUDA PCA ") + op + ": " + cudaGetErrorString(e));
    }

    void upload(const acg_pca::PcaTileBasis& b) {
        release();
        if (!b.valid()) return;
        w = b.w; h = b.h; tile_px = b.tile_px; P = b.P; K = b.K;
        num_tiles = b.num_tiles();
        lam_rel = b.lam_rel;
        fallback_cap = static_cast<std::uint32_t>(w) * static_cast<std::uint32_t>(h);

        chk(cudaMalloc(&d_tiles, b.tiles.size() * sizeof(acg_pca::TileCoord)), "malloc tiles");
        chk(cudaMalloc(&d_anchor_idx, sizeof(b.anchor_local_idx)), "malloc anchor_idx");
        chk(cudaMalloc(&d_V_full, b.V_full.size() * sizeof(float)), "malloc V_full");
        chk(cudaMalloc(&d_V_anchor, b.V_anchor.size() * sizeof(float)), "malloc V_anchor");
        chk(cudaMalloc(&d_P_anchor, b.P_anchor.size() * sizeof(float)), "malloc P_anchor");
        chk(cudaMalloc(&d_h_diag, b.h_diag.size() * sizeof(float)), "malloc h_diag");
        chk(cudaMalloc(&d_tile_state, static_cast<std::size_t>(num_tiles)), "malloc tile_state");
        chk(cudaMalloc(&d_pixel_role, static_cast<std::size_t>(w) * h), "malloc pixel_role");
        chk(cudaMalloc(&d_fallback_pixels, static_cast<std::size_t>(fallback_cap) * sizeof(std::uint32_t)), "malloc fallback_pixels");
        chk(cudaMalloc(&d_fallback_count, sizeof(unsigned int)), "malloc fallback_count");
        chk(cudaMalloc(&d_stats, 3 * sizeof(unsigned int)), "malloc stats");

        chk(cudaMemcpy(d_tiles, b.tiles.data(), b.tiles.size() * sizeof(acg_pca::TileCoord), cudaMemcpyHostToDevice), "copy tiles");
        chk(cudaMemcpy(d_anchor_idx, b.anchor_local_idx, sizeof(b.anchor_local_idx), cudaMemcpyHostToDevice), "copy anchor_idx");
        chk(cudaMemcpy(d_V_full, b.V_full.data(), b.V_full.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V_full");
        chk(cudaMemcpy(d_V_anchor, b.V_anchor.data(), b.V_anchor.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V_anchor");
        chk(cudaMemcpy(d_P_anchor, b.P_anchor.data(), b.P_anchor.size() * sizeof(float), cudaMemcpyHostToDevice), "copy P_anchor");
        chk(cudaMemcpy(d_h_diag, b.h_diag.data(), b.h_diag.size() * sizeof(float), cudaMemcpyHostToDevice), "copy h_diag");
    }

    void classify_async(
        const acg_scene_detail::Balls& curr_balls,
        const acg_scene_detail::Balls* prev_balls,
        int guard_mode,
        const std::uint8_t* d_disocclude,
        cudaStream_t stream = 0) {
        if (num_tiles <= 0) return;
        chk(cudaMemsetAsync(d_pixel_role, 0, static_cast<std::size_t>(w) * h, stream), "memset pixel_role");
        chk(cudaMemsetAsync(d_fallback_count, 0, sizeof(unsigned int), stream), "memset fb_count");
        chk(cudaMemsetAsync(d_stats, 0, 3 * sizeof(unsigned int), stream), "memset stats");

        GpuClassifyParams cp{};
        cp.w = w; cp.h = h; cp.tile_px = tile_px; cp.P = P; cp.num_tiles = num_tiles;
        cp.guard_mode = guard_mode;
        cp.tiles = d_tiles; cp.anchor_local_idx = d_anchor_idx;
        cp.disocclude = d_disocclude;
        cp.tile_state = d_tile_state; cp.pixel_role = d_pixel_role; cp.stats = d_stats;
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
        cudaStream_t stream = 0) {
        if (num_tiles <= 0) return;
        GpuSolveParams sp{};
        sp.w = w; sp.h = h; sp.tile_px = tile_px; sp.P = P; sp.K = K; sp.num_tiles = num_tiles;
        sp.trim = opt.trim;
        sp.gate_mode = static_cast<int>(opt.gate);
        sp.force_mode = opt.force_mode;
        sp.threshold = acg_pca::effective_threshold(opt, svgf_mode);
        sp.lam_rel = lam_rel;
        sp.fallback_cap = fallback_cap;
        sp.tiles = d_tiles; sp.anchor_local_idx = d_anchor_idx;
        sp.V_full = d_V_full; sp.V_anchor = d_V_anchor; sp.P_anchor = d_P_anchor; sp.h_diag = d_h_diag;
        sp.linear_hdr = d_linear_hdr; sp.direct_hdr = d_direct_hdr;
        sp.tile_state = d_tile_state; sp.pixel_role = d_pixel_role;
        sp.fallback_pixels = d_fallback_pixels; sp.fallback_count = d_fallback_count; sp.stats = d_stats;

        gpu_pca_solve_and_reconstruct_kernel<<<static_cast<unsigned>(num_tiles), 128u, 0, stream>>>(sp);
        chk(cudaGetLastError(), "launch solve");
    }

    void readback_stats(int& out_cand, int& out_acc, int& out_fb, unsigned int& out_fb_px) const {
        unsigned int h_st[3] = {0u, 0u, 0u};
        unsigned int h_fb = 0u;
        if (d_stats) cudaMemcpy(h_st, d_stats, sizeof(h_st), cudaMemcpyDeviceToHost);
        if (d_fallback_count) cudaMemcpy(&h_fb, d_fallback_count, sizeof(h_fb), cudaMemcpyDeviceToHost);
        out_acc = static_cast<int>(h_st[0]);
        out_fb = static_cast<int>(h_st[1]);
        out_cand = static_cast<int>(h_st[2]);
        out_fb_px = h_fb;
    }
};

} // namespace acg_pca_cuda

#endif // __CUDACC__
#endif // ACG_PCA_TILE_CUDA_CUH_INCLUDED

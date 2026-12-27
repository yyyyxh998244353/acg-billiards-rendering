#pragma once
#include <cstdint>
#include "scene.h"

namespace acg_wf {

// Bit-packed per-ray flags (32 bits) — host+device accessible for unit testing (W24-3).
// [0..3]   depth (0..15)
// [4..7]   max_hits (1..15)
// [8..12]  medium_plus1 (0=air/-1, 1..16=ball 0..15)
// [13]     delta
// [14..15] caustic_state (0..3)
// [16]     primary_felt
// [17]     primary_ball
// [18]     has_glass_first
// [19]     has_direct (pixel has direct_hdr split)
// [20]     bnc_direct (depth-1 Lamp/EdgeLamp MIS routes to direct_hdr)
// [21]     sobol
// [22]     skip_d0_led
// [23..24] rr_start (0..3)
// [25..26] edge_wake_strat (0..3)
// [27..28] indirect_nee (0..3)
// [29]     flux_nee
// [30]     primary_nee_ge2 (primary_nee >= 2)
// [31]     unocc_cell
struct WfFlagOps {
    ACG_HD ACG_ALWAYS_INLINE static std::uint32_t pack(
        int depth, int max_hits, int medium, bool delta, std::uint32_t caustic_state,
        bool primary_felt, bool primary_ball, bool has_glass_first,
        bool has_direct, bool bnc_direct, bool sobol, bool skip_d0_led,
        int rr_start, int edge_wake_strat, int indirect_nee,
        bool flux_nee, bool primary_nee_ge2, bool unocc_cell) {
        std::uint32_t f = 0u;
        f |= (static_cast<std::uint32_t>(depth) & 0xfu) << 0;
        f |= (static_cast<std::uint32_t>(max_hits) & 0xfu) << 4;
        f |= (static_cast<std::uint32_t>(medium + 1) & 0x1fu) << 8;
        if (delta) f |= 1u << 13;
        f |= (caustic_state & 3u) << 14;
        if (primary_felt) f |= 1u << 16;
        if (primary_ball) f |= 1u << 17;
        if (has_glass_first) f |= 1u << 18;
        if (has_direct) f |= 1u << 19;
        if (bnc_direct) f |= 1u << 20;
        if (sobol) f |= 1u << 21;
        if (skip_d0_led) f |= 1u << 22;
        f |= (static_cast<std::uint32_t>(rr_start < 0 ? 0 : (rr_start > 3 ? 3 : rr_start)) & 3u) << 23;
        f |= (static_cast<std::uint32_t>(edge_wake_strat) & 3u) << 25;
        f |= (static_cast<std::uint32_t>(indirect_nee) & 3u) << 27;
        if (flux_nee) f |= 1u << 29;
        if (primary_nee_ge2) f |= 1u << 30;
        if (unocc_cell) f |= 1u << 31;
        return f;
    }
    ACG_HD ACG_ALWAYS_INLINE static int depth(std::uint32_t f) { return static_cast<int>(f & 0xfu); }
    ACG_HD ACG_ALWAYS_INLINE static int max_hits(std::uint32_t f) { return static_cast<int>((f >> 4) & 0xfu); }
    ACG_HD ACG_ALWAYS_INLINE static int medium(std::uint32_t f) { return static_cast<int>((f >> 8) & 0x1fu) - 1; }
    ACG_HD ACG_ALWAYS_INLINE static bool delta(std::uint32_t f) { return ((f >> 13) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static std::uint32_t caustic_state(std::uint32_t f) { return (f >> 14) & 3u; }
    ACG_HD ACG_ALWAYS_INLINE static bool primary_felt(std::uint32_t f) { return ((f >> 16) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool primary_ball(std::uint32_t f) { return ((f >> 17) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool has_glass_first(std::uint32_t f) { return ((f >> 18) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool has_direct(std::uint32_t f) { return ((f >> 19) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool bnc_direct(std::uint32_t f) { return ((f >> 20) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool sobol(std::uint32_t f) { return ((f >> 21) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool skip_d0_led(std::uint32_t f) { return ((f >> 22) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static int rr_start(std::uint32_t f) { return static_cast<int>((f >> 23) & 3u); }
    ACG_HD ACG_ALWAYS_INLINE static int edge_wake_strat(std::uint32_t f) { return static_cast<int>((f >> 25) & 3u); }
    ACG_HD ACG_ALWAYS_INLINE static int indirect_nee(std::uint32_t f) { return static_cast<int>((f >> 27) & 3u); }
    ACG_HD ACG_ALWAYS_INLINE static bool flux_nee(std::uint32_t f) { return ((f >> 29) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool primary_nee_ge2(std::uint32_t f) { return ((f >> 30) & 1u) != 0u; }
    ACG_HD ACG_ALWAYS_INLINE static bool unocc_cell(std::uint32_t f) { return ((f >> 31) & 1u) != 0u; }
};

} // namespace acg_wf

#ifdef __CUDACC__
// Wave-25 Coherent Multi-Stage Hopper sm_90 Wavefront Path Tracer (acg_wf)
// - __constant__ Balls + BallBVH (0 B SMEM/CTA across all Wavefront kernels, zero cooperative CTA copy!)
// - Fused wf_gen_isect_d0_kernel (coalesced warp-append writes, skips dead 36 B/ray D0 fields & miss/emitter traffic)
// - Measured sm_90 0/0-spill register profile: WfGenIsD0=168r, WfIsBnc=151r, WfFastD0<=163r,
//   WfOpqBnc<=128r, WfGlass=96r (128,5), WfFastFelt<=84r (128,5), WfShEdge/WfShOvh=96r (128,5)
// - Compact lossless SoA queues (pix_ewm, pix_sf, 9 B PenHits, delta-ray skip, frame-uniform stbn skip)

#include <cstdio>
#include <stdexcept>
#include <cuda_runtime.h>

namespace acg_wf {

// Frame-constant pose & BVH (wavefront_active enforces poses == 1): 1,264 B total, 0 B SMEM/CTA!
// Stored as aligned raw byte arrays so nvcc accepts trivially-copyable types with member initializers in __constant__.
alignas(acg_scene_detail::Balls) static __device__ __constant__ unsigned char d_wf_balls_raw[sizeof(acg_scene_detail::Balls)];
alignas(acg_scene_detail::BallBVH) static __device__ __constant__ unsigned char d_wf_bvh_raw[sizeof(acg_scene_detail::BallBVH)];

__device__ __forceinline__ const acg_scene_detail::Balls& wf_const_balls() {
    return *reinterpret_cast<const acg_scene_detail::Balls*>(d_wf_balls_raw);
}

// Overhead shadow ray kind encoding inside sflags (8 bits packed into upper byte of pix_sf):
// [0]     is_direct (0=linear_hdr, 1=direct_hdr)
// [1..2]  kind (0=Area, 1=Point, 2=EdgeLamp [used in EdgeShadowQueue], 3=GlassCore)
// [3..7]  aux_id (EdgeLamp skip_idx 0..3 or GlassCore receiver_slot+1 0..16)
constexpr std::uint32_t kShadowKindArea = 0u;
constexpr std::uint32_t kShadowKindPoint = 1u;
constexpr std::uint32_t kShadowKindEdgeLamp = 2u;
constexpr std::uint32_t kShadowKindGlassCore = 3u;
constexpr std::uint32_t kMaxWfPixels = (1u << 24); // 16.7M pixels (> 4K UHD)

struct alignas(128) WavefrontCounters {
    std::uint32_t ray_count[2];
    std::uint32_t glass_hit_count;
    std::uint32_t opaque_hit_count;
    std::uint32_t fast_d0_count;
    std::uint32_t fast_felt_d0_count;
    std::uint32_t pen_d0_count;
    std::uint32_t ovh_shadow_count;
    std::uint32_t edge_shadow_count;
    std::uint32_t overflow_mask; // bit0=ray, bit1=glass, bit2=opaque, bit3=ovh_shadow, bit4=edge_shadow, bit5=pen_d0, bit6=fast_d0, bit7=fast_felt_d0
};

struct WavefrontRayPool {
    float *ox, *oy, *oz;
    float *dx, *dy, *dz;
    float *br, *bg, *bb, *eta;
    float *px, *py, *pz, *prev_pdf, *prev_area_scale;
    std::uint32_t *rng_s;
    std::uint32_t *pix_ewm;     // [0..23]=pixel_idx, [24..31]=edge_wake_mask
    std::uint32_t *sample_pack; // (total_spp << 16) | sample_s
    std::uint32_t *flags;
    std::uint16_t *stbn_frame;
};

struct WavefrontGlassHits {
    std::uint32_t *ray_idx;
    float *t, *nx, *ny, *nz;
    std::int8_t *hit_id;
};

struct WavefrontOpaqueHits {
    std::uint32_t *ray_idx;
    float *t, *nx, *ny, *nz;
    std::uint8_t *mat;
    std::int8_t  *hit_id;
};

// Lean Felt-only Penumbra hits (normal is guaranteed {0,1,0}, mat is guaranteed Felt -> 9 B/hit!)
struct WavefrontPenHits {
    std::uint32_t *ray_idx;
    float *t;
    std::int8_t *hit_id;
};

struct WavefrontShadows {
    float *ox, *oy, *oz;
    float *qx, *qy, *qz;
    float *rr, *rg, *rb;
    std::uint32_t *pix_sf;      // [0..23]=pixel_idx, [24..31]=sflags
};

struct WavefrontDeviceView {
    WavefrontCounters* counters;
    WavefrontRayPool pool[2];
    WavefrontGlassHits glass_hits;
    WavefrontOpaqueHits opaque_hits; // heavy depth-0 hits AND all depth>=1 opaque hits
    WavefrontOpaqueHits fast_d0_hits;
    WavefrontPenHits fast_felt_d0_hits;
    WavefrontPenHits pen_d0_hits;
    WavefrontShadows ovh_shadows;    // Area / Point / GlassCore shadow queue
    WavefrontShadows edge_shadows;   // Pure physical EdgeLamp shadow queue (zero divergence!)
    std::uint32_t ray_cap;
    std::uint32_t glass_cap;
    std::uint32_t opaque_cap;
    std::uint32_t fast_d0_cap;
    std::uint32_t fast_felt_d0_cap;
    std::uint32_t pen_d0_cap;
    std::uint32_t ovh_shadow_cap;
    std::uint32_t edge_shadow_cap;
    std::uint16_t batch_s_start;     // starting sample index for batched raw MC / ultra-hi-res RT
    std::uint16_t batch_s_count;     // max samples per pixel in this batch (0 = all px_spp)
};

// Warp-aggregated single-item queue append (exact for any active mask & convergent/divergent counters).
__device__ __forceinline__ std::uint32_t wf_warp_reserve_one(std::uint32_t* counter) {
    const unsigned active = __activemask();
    const unsigned peers = __match_any_sync(active, reinterpret_cast<std::uintptr_t>(counter));
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int leader = __ffs(static_cast<int>(peers)) - 1;
    const std::uint32_t total = static_cast<std::uint32_t>(__popc(peers));
    const std::uint32_t rank = static_cast<std::uint32_t>(__popc(peers & ((1u << lane) - 1u)));
    std::uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(counter, total);
    base = __shfl_sync(peers, base, leader);
    return base + rank;
}

// Warp-match atomic radiance accumulation into linear_hdr or direct_hdr.
__device__ __forceinline__ void wf_accum_hdr(
    float* linear_hdr, float* direct_hdr, std::uint32_t pixel_idx, bool is_direct,
    float r, float g, float b) {
    if (!isfinite(r) || !isfinite(g) || !isfinite(b)) return;
    if (r == 0.f && g == 0.f && b == 0.f) return;
    const std::uint64_t key = (static_cast<std::uint64_t>(pixel_idx) << 1) | (is_direct ? 1ull : 0ull);
    const unsigned active = __activemask();
    const unsigned peers = __match_any_sync(active, key);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int leader = __ffs(static_cast<int>(peers)) - 1;
    const int cnt = __popc(peers);
    const unsigned expected = (cnt == 32) ? 0xffffffffu : (((1u << cnt) - 1u) << leader);
    const bool can_red = (cnt > 1) && (peers == expected);
    if (__any_sync(active, can_red)) {
        float rr = r, rg = g, rb = b;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float sr = __shfl_down_sync(active, rr, off);
            const float sg = __shfl_down_sync(active, rg, off);
            const float sb = __shfl_down_sync(active, rb, off);
            if (can_red && (lane + off < 32) && ((peers >> (lane + off)) & 1u)) {
                rr += sr; rg += sg; rb += sb;
            }
        }
        if (can_red) { r = rr; g = rg; b = rb; }
    }
    if (!can_red || lane == leader) {
        float* const dst = (is_direct && direct_hdr) ? (direct_hdr + 3u * static_cast<size_t>(pixel_idx))
                                                     : (linear_hdr + 3u * static_cast<size_t>(pixel_idx));
        atomicAdd(&dst[0], r);
        atomicAdd(&dst[1], g);
        atomicAdd(&dst[2], b);
    }
}

__device__ __forceinline__ void wf_enqueue_ovh_shadow(
    const WavefrontDeviceView& wf,
    const Vec& org, const Vec& q, const Vec& rad,
    std::uint32_t pixel_idx, bool is_direct, std::uint32_t kind, std::uint32_t aux_id) {
    if (!(rad.x > 0.f || rad.y > 0.f || rad.z > 0.f)) return;
    if (!isfinite(rad.x) || !isfinite(rad.y) || !isfinite(rad.z)) return;
    const std::uint32_t slot = wf_warp_reserve_one(&wf.counters->ovh_shadow_count);
    if (slot >= wf.ovh_shadow_cap) {
        atomicOr(&wf.counters->overflow_mask, 8u);
        return;
    }
    wf.ovh_shadows.ox[slot] = org.x; wf.ovh_shadows.oy[slot] = org.y; wf.ovh_shadows.oz[slot] = org.z;
    if (kind == kShadowKindArea) {
        wf.ovh_shadows.qx[slot] = q.x;
        wf.ovh_shadows.qz[slot] = q.z;
    } else if (kind != kShadowKindPoint) {
        wf.ovh_shadows.qx[slot] = q.x; wf.ovh_shadows.qy[slot] = q.y; wf.ovh_shadows.qz[slot] = q.z;
    }
    wf.ovh_shadows.rr[slot] = rad.x; wf.ovh_shadows.rg[slot] = rad.y; wf.ovh_shadows.rb[slot] = rad.z;
    const std::uint32_t sf = (is_direct ? 1u : 0u) | ((kind & 3u) << 1) | ((aux_id & 0x1fu) << 3);
    wf.ovh_shadows.pix_sf[slot] = (sf << 24) | (pixel_idx & 0xffffffu);
}

__device__ __forceinline__ void wf_enqueue_edge_shadow(
    const WavefrontDeviceView& wf,
    const Vec& org, const Vec& q, const Vec& rad,
    std::uint32_t pixel_idx, bool is_direct, std::uint32_t lamp_id) {
    if (!(rad.x > 0.f || rad.y > 0.f || rad.z > 0.f)) return;
    if (!isfinite(rad.x) || !isfinite(rad.y) || !isfinite(rad.z)) return;
    const std::uint32_t slot = wf_warp_reserve_one(&wf.counters->edge_shadow_count);
    if (slot >= wf.edge_shadow_cap) {
        atomicOr(&wf.counters->overflow_mask, 16u);
        return;
    }
    wf.edge_shadows.ox[slot] = org.x; wf.edge_shadows.oy[slot] = org.y; wf.edge_shadows.oz[slot] = org.z;
    wf.edge_shadows.qx[slot] = q.x;   wf.edge_shadows.qy[slot] = q.y;   wf.edge_shadows.qz[slot] = q.z;
    wf.edge_shadows.rr[slot] = rad.x; wf.edge_shadows.rg[slot] = rad.y; wf.edge_shadows.rb[slot] = rad.z;
    const std::uint32_t sf = (is_direct ? 1u : 0u) | (kShadowKindEdgeLamp << 1) | ((lamp_id & 0x1fu) << 3);
    wf.edge_shadows.pix_sf[slot] = (sf << 24) | (pixel_idx & 0xffffffu);
}

template<bool IsDelta = false>
__device__ __forceinline__ void wf_enqueue_ray(
    const WavefrontDeviceView& wf, int dst_buf,
    const Vec& org, const Vec& dir,
    const Vec& beta, float eta_scale,
    const Vec& prev, float prev_pdf, float prev_area_scale,
    std::uint32_t rng_s, std::uint32_t pix_ewm, std::uint32_t sample_pack,
    std::uint32_t flags, std::uint16_t stbn_frame, bool write_stbn) {
    const std::uint32_t slot = wf_warp_reserve_one(&wf.counters->ray_count[dst_buf]);
    if (slot >= wf.ray_cap) {
        atomicOr(&wf.counters->overflow_mask, 1u);
        return;
    }
    const WavefrontRayPool& dst = wf.pool[dst_buf];
    dst.ox[slot] = org.x; dst.oy[slot] = org.y; dst.oz[slot] = org.z;
    dst.dx[slot] = dir.x; dst.dy[slot] = dir.y; dst.dz[slot] = dir.z;
    dst.br[slot] = beta.x; dst.bg[slot] = beta.y; dst.bb[slot] = beta.z; dst.eta[slot] = eta_scale;
    if constexpr (!IsDelta) {
        dst.px[slot] = prev.x; dst.py[slot] = prev.y; dst.pz[slot] = prev.z;
        dst.prev_pdf[slot] = prev_pdf; dst.prev_area_scale[slot] = prev_area_scale;
    }
    dst.rng_s[slot] = rng_s;
    dst.pix_ewm[slot] = pix_ewm;
    dst.sample_pack[slot] = sample_pack;
    dst.flags[slot] = flags;
    if (write_stbn) dst.stbn_frame[slot] = stbn_frame;
}

__device__ __forceinline__ acg_scene_detail::FirstSample wf_reconstruct_first_sample(
    const acg_launch::CudaFrameParams& fp, int x, int y, int s, bool sobol, std::uint16_t stbn_frame) {
    const RowSeed row = row_seed(y, fp.sample_seed);
    const std::uint32_t first = mix_bits(row.sample_key ^ static_cast<std::uint32_t>(x));
    const std::uint32_t light_key = mix_bits(first ^ 0x9e764389u);
    return make_cuda_first_sample(fp, s, light_key, sobol, x, y, stbn_frame);
}

// ---- Tiny device-side counter reset kernels (zero host sync!) ----
__global__ void wf_reset_frame_kernel(WavefrontCounters* c, bool reset_overflow) {
    c->ray_count[0] = 0u;
    c->ray_count[1] = 0u;
    c->glass_hit_count = 0u;
    c->opaque_hit_count = 0u;
    c->fast_d0_count = 0u;
    c->fast_felt_d0_count = 0u;
    c->pen_d0_count = 0u;
    c->ovh_shadow_count = 0u;
    c->edge_shadow_count = 0u;
    if (reset_overflow) c->overflow_mask = 0u;
}

__global__ void wf_prep_bounce_kernel(WavefrontCounters* c, int next_buf, bool reset_shadows) {
    c->ray_count[next_buf] = 0u;
    c->glass_hit_count = 0u;
    c->opaque_hit_count = 0u;
    if (reset_shadows) {
        c->ovh_shadow_count = 0u;
        c->edge_shadow_count = 0u;
    }
}

// ---- Inlined Pixel Setup for Fused Stage 0+1A (avoids &plan local-memory stack escape!) ----
struct WfD0PixelPlan {
    std::uint32_t base_flags;
    std::uint32_t pix_ewm;
    std::uint32_t first_k;
    std::uint32_t path_key;
    std::uint32_t light_key;
    std::uint32_t pball_mask;
    std::uint16_t stbn_frame;
    std::uint16_t px_spp;
    std::uint16_t s_begin;
    std::uint16_t need_i;
    bool px_sobol;
    bool write_stbn;
};

__device__ __forceinline__ bool wf_d0_pixel_setup(
    const acg_launch::CudaFrameParams& fp, const WavefrontDeviceView& wf,
    int x, int y, size_t i, WfD0PixelPlan& out) {
    using namespace acg_scene_detail;
    bool unocc_cell = false;
    if (fp.rt_adaptive > 0 && fp.penumbra.cells) {
        const PenumbraHint ph = lookup_penumbra_hint(fp.penumbra, x, y);
        unocc_cell = (ph.certified_cell && !ph.clipped_cell && ph.blocker_mask == 0 && ph.contact_mask == 0);
    }
    const std::uint8_t dis_flg = fp.disocclude != nullptr ? fp.disocclude[i] : static_cast<std::uint8_t>(0u);
    const bool is_ball_halo = fp.ball_halo != nullptr && fp.ball_halo[i] != 0u;

    if (fp.rt_amortize_mode > 0 && fp.static_safe != nullptr && fp.prev_hist != nullptr) {
        if (wf.batch_s_start > 0u) {
            if (fp.linear_hdr[3 * i + 0] < -0.5f) return false;
        } else {
            const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(fp.w);
            if (acg_svgf::rt_amortize_should_skip(
                    x, y, fp.rt_amortize_mode, fp.amort_frame_parity, fp.amort_target4, fp.amort_hist_min,
                    fp.static_safe + row_off, fp.prev_hist + row_off,
                    dis_flg, is_ball_halo,
                    fp.gbuf ? (fp.gbuf + row_off) : nullptr, unocc_cell)) {
                fp.linear_hdr[3 * i + 0] = -1.f;
                fp.linear_hdr[3 * i + 1] = 0.f;
                fp.linear_hdr[3 * i + 2] = 0.f;
                return false;
            }
        }
    }

    const int d_unc = fp.dis_budget_dev ? fp.dis_budget_dev[0] : fp.dis_uncover_spp;
    const int d_wake = fp.dis_budget_dev ? fp.dis_budget_dev[1] : fp.dis_wake_spp;
    int px_spp = fp.spp;
    bool px_sobol = (fp.primary_sobol != 0u);
    PathControl px_pc = fp.path_control;
    if (fp.gbuf != nullptr && (fp.rt_adaptive > 0 || fp.rt_glass_spp > 0 || fp.rt_ball_spp > 0 ||
                               fp.rt_static_ball_spp > 0 || fp.ball_inee != 0u || fp.ball_rr_start > 0u ||
                               fp.has_rt_ball_spp_table != 0u ||
                               (fp.disocclude != nullptr && (d_unc > 0 || d_wake > 0)))) {
        const bool adj_glass = (fp.gbuf[i].is_glass != 0u && fp.gbuf[i].mesh_id < 100 && fp.rt_glass_spp > 32)
            ? acg_svgf_cuda::gpu_is_adj_glass_ball(fp.gbuf, x, y, fp.w, fp.h) : false;
        acg_svgf_cuda::gpu_rt_adaptive_budget(
            fp.gbuf[i], is_ball_halo, unocc_cell,
            fp.spp, fp.rt_adaptive, fp.rt_glass_spp, fp.rt_ball_spp,
            fp.random_light != 0u, fp.primary_sobol != 0u, fp.path_control,
            px_spp, px_sobol, px_pc,
            dis_flg, d_unc, d_wake,
            fp.rt_static_ball_spp, fp.rt_static_ball_mask,
            fp.has_rt_ball_spp_table ? fp.rt_ball_spp_table : nullptr,
            fp.edge_wake_mask ? fp.edge_wake_mask[i] : static_cast<std::uint8_t>(0u),
            fp.ball_inee != 0u,
            static_cast<int>(fp.ball_rr_start),
            adj_glass);
    }
    if (fp.led_owned && fp.led_owned[i] != 0u) {
        px_pc.skip_d0_edge_led = 1u;
    }
    if (fp.neyman_tile_pass1_spp != nullptr && fp.neyman_px_hot_spp != nullptr && fp.gbuf != nullptr) {
        const acg_svgf::GBufferPixel& gb_n = fp.gbuf[i];
        if (acg_neyman::is_neyman_static_eligible(gb_n) && !is_ball_halo) {
            const int hot_n = static_cast<int>(fp.neyman_px_hot_spp[i]);
            if (hot_n > 0) {
                if (hot_n > px_spp) px_spp = hot_n;
            } else if (fp.neyman_tile_nx > 0) {
                const std::uint8_t amort_align_n =
                    (fp.rt_amortize_mode >= 3 && d_neyman_amort_align != 0) ? 1u : 0u;
                const int tid_n = acg_neyman::warp_tile_id(x, y, fp.neyman_tile_nx, amort_align_n);
                const int tile_n = static_cast<int>(fp.neyman_tile_pass1_spp[tid_n]);
                if (tile_n > 0) {
                    const int dis_floor = ((dis_flg & acg_svgf::kDisGeoUncover) ? d_unc : 0);
                    const int wake_floor = ((dis_flg & acg_svgf::kDisWakeMask) ? d_wake : 0);
                    const int floor_spp = (dis_floor > wake_floor) ? dis_floor : wake_floor;
                    px_spp = (tile_n > floor_spp) ? tile_n : floor_spp;
                }
            }
        }
    }

    bool has_direct = false;
    bool is_glass = false;
    if (fp.gbuf) {
        const acg_svgf::GBufferPixel& gb = fp.gbuf[i];
        is_glass = (gb.is_glass != 0u) || is_glass_mesh_id(gb.mesh_id);
        if (fp.direct_hdr && is_direct_split_static_mesh_id(
                gb.mesh_id, gb.ny, fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
                fp.direct_timber_bevel != 0u, fp.direct_pockets_and_vert != 0u)) {
            has_direct = true;
        }
    }

    if (wf.batch_s_start == 0u) {
        fp.linear_hdr[3 * i + 0] = 0.f;
        fp.linear_hdr[3 * i + 1] = 0.f;
        fp.linear_hdr[3 * i + 2] = 0.f;
        if (has_direct) {
            fp.direct_hdr[3 * i + 0] = 0.f;
            fp.direct_hdr[3 * i + 1] = 0.f;
            fp.direct_hdr[3 * i + 2] = 0.f;
        }
    }

    const int s_begin = static_cast<int>(wf.batch_s_start);
    const int s_end = (wf.batch_s_count > 0u)
        ? ((s_begin + static_cast<int>(wf.batch_s_count) < px_spp) ? (s_begin + static_cast<int>(wf.batch_s_count)) : px_spp)
        : px_spp;
    const int need_i = s_end - s_begin;
    if (need_i <= 0) return false;

    const bool write_stbn = (fp.rt_amortize_mode > 0) && (fp.amort_qmc_cnt != nullptr);
    std::uint16_t px_stbn_frame = fp.stbn_frame;
    if (write_stbn && !is_glass && px_spp <= fp.split_spp_thresh &&
        fp.static_safe && fp.static_safe[i] == 1u) {
        const std::uint16_t qcnt = fp.amort_qmc_cnt[i];
        if (wf.batch_s_start == 0u) {
            px_stbn_frame = qcnt;
            fp.amort_qmc_cnt[i] = static_cast<std::uint16_t>(qcnt + 1u);
        } else {
            px_stbn_frame = static_cast<std::uint16_t>(qcnt - 1u);
        }
    }

    const RowSeed row = row_seed(y, fp.sample_seed);
    const std::uint32_t column = static_cast<std::uint32_t>(x);
    out.first_k = mix_bits(row.sample_key ^ column);
    out.path_key = row.path_key ^ hash32(column + 0x9e3779b9u);
    out.light_key = mix_bits(out.first_k ^ 0x9e764389u);
    out.base_flags = WfFlagOps::pack(
        0, ACG_MAX_HITS, -1, true, 0u,
        false, false, false,
        has_direct, false, px_sobol, px_pc.skip_d0_edge_led != 0u,
        px_pc.rr_start, px_pc.edge_wake_strat, px_pc.indirect_nee,
        px_pc.flux_nee != 0u, px_pc.primary_nee >= 2, unocc_cell);
    out.pix_ewm = (static_cast<std::uint32_t>(px_pc.edge_wake_mask) << 24) |
                  (static_cast<std::uint32_t>(i) & 0xffffffu);
    out.pball_mask = 0xffffu;
    if (fp.primary_ball_tiles) {
        const PrimaryBallTileGrid bt{fp.primary_ball_tiles, fp.primary_ball_gx, fp.primary_ball_gy};
        out.pball_mask = lookup_primary_ball_mask(bt, x, y);
    }
    out.stbn_frame = px_stbn_frame;
    out.px_spp = static_cast<std::uint16_t>(px_spp);
    out.s_begin = static_cast<std::uint16_t>(s_begin);
    out.need_i = static_cast<std::uint16_t>(need_i);
    out.px_sobol = px_sobol;
    out.write_stbn = write_stbn;
    return true;
}

__device__ __noinline__ void wf_d0_emitter_hit_cold(
    float* linear_hdr, float* direct_hdr, std::uint32_t pi,
    bool is_edge_lamp, float inv_spp) {
    using namespace acg_scene_detail;
    const Vec c = (is_edge_lamp ? edge_lamp_radiance() : emission()) * inv_spp;
    wf_accum_hdr(linear_hdr, direct_hdr, pi, false, c.x, c.y, c.z);
}

// Helper: store surviving D0 ray + route to Glass / PenD0 / FastFeltD0 / FastD0 / HeavyD0
__device__ __forceinline__ void wf_commit_d0_hit(
    const WavefrontDeviceView& wf, bool pen_enabled, bool pen_mode_all, bool fast_felt_ok, bool write_stbn,
    const Vec& org, const Vec& dir, std::uint32_t rng_s,
    std::uint32_t pix_ewm, std::uint32_t sample_pack, std::uint32_t flg, std::uint16_t stbn_frame,
    float ht, float nx, float ny, float nz, std::uint8_t mat_u8, std::int8_t hit_id, bool front) {
    using namespace acg_scene_detail;
    const std::uint32_t slot = wf_warp_reserve_one(&wf.counters->ray_count[0]);
    if (slot >= wf.ray_cap) {
        atomicOr(&wf.counters->overflow_mask, 1u);
        return;
    }
    const WavefrontRayPool& dst = wf.pool[0];
    // Write ONLY active D0 fields (skips 9 dead arrays br,bg,bb,eta,px,py,pz,prev_pdf,prev_area_scale = 36 B/ray!)
    dst.ox[slot] = org.x; dst.oy[slot] = org.y; dst.oz[slot] = org.z;
    dst.dx[slot] = dir.x; dst.dy[slot] = dir.y; dst.dz[slot] = dir.z;
    dst.rng_s[slot] = rng_s;
    dst.pix_ewm[slot] = pix_ewm;
    dst.sample_pack[slot] = sample_pack;
    dst.flags[slot] = flg;
    if (write_stbn) dst.stbn_frame[slot] = stbn_frame;

    const Surface mat = static_cast<Surface>(mat_u8);
    if (mat == Ball && is_glass_ball(static_cast<int>(hit_id))) {
        const std::uint32_t gslot = wf_warp_reserve_one(&wf.counters->glass_hit_count);
        if (gslot < wf.glass_cap) {
            wf.glass_hits.ray_idx[gslot] = slot;
            wf.glass_hits.t[gslot] = ht;
            wf.glass_hits.nx[gslot] = nx;
            wf.glass_hits.ny[gslot] = ny;
            wf.glass_hits.nz[gslot] = nz;
            wf.glass_hits.hit_id[gslot] = hit_id;
        } else {
            atomicOr(&wf.counters->overflow_mask, 2u);
        }
        return;
    }
    const bool no_d0_led = (!phys_edge_lights_enabled) || WfFlagOps::skip_d0_led(flg);
    if (no_d0_led) {
        const bool is_flat_felt = (mat == Felt && front && nx == 0.f && ny == 1.f && nz == 0.f && fabsf(org.y + dir.y * ht) <= .25f * eps);
        const bool maybe_pen = is_flat_felt && pen_enabled && (pen_mode_all || !WfFlagOps::unocc_cell(flg));
        if (maybe_pen) {
            const std::uint32_t pslot = wf_warp_reserve_one(&wf.counters->pen_d0_count);
            if (pslot < wf.pen_d0_cap) {
                wf.pen_d0_hits.ray_idx[pslot] = slot;
                wf.pen_d0_hits.t[pslot] = ht;
                wf.pen_d0_hits.hit_id[pslot] = hit_id;
            } else {
                atomicOr(&wf.counters->overflow_mask, 32u);
            }
            return;
        }
        if (is_flat_felt && fast_felt_ok) {
            const std::uint32_t ffslot = wf_warp_reserve_one(&wf.counters->fast_felt_d0_count);
            if (ffslot < wf.fast_felt_d0_cap) {
                wf.fast_felt_d0_hits.ray_idx[ffslot] = slot;
                wf.fast_felt_d0_hits.t[ffslot] = ht;
                wf.fast_felt_d0_hits.hit_id[ffslot] = hit_id;
            } else {
                atomicOr(&wf.counters->overflow_mask, 128u);
            }
            return;
        }
        if (mat != Ball) {
            const std::uint32_t fslot = wf_warp_reserve_one(&wf.counters->fast_d0_count);
            if (fslot < wf.fast_d0_cap) {
                wf.fast_d0_hits.ray_idx[fslot] = slot;
                wf.fast_d0_hits.t[fslot] = ht;
                wf.fast_d0_hits.nx[fslot] = nx;
                wf.fast_d0_hits.ny[fslot] = ny;
                wf.fast_d0_hits.nz[fslot] = nz;
                wf.fast_d0_hits.mat[fslot] = mat_u8;
                wf.fast_d0_hits.hit_id[fslot] = hit_id;
            } else {
                atomicOr(&wf.counters->overflow_mask, 64u);
            }
            return;
        }
    }
    const std::uint32_t oslot = wf_warp_reserve_one(&wf.counters->opaque_hit_count);
    if (oslot < wf.opaque_cap) {
        wf.opaque_hits.ray_idx[oslot] = slot;
        wf.opaque_hits.t[oslot] = ht;
        wf.opaque_hits.nx[oslot] = nx;
        wf.opaque_hits.ny[oslot] = ny;
        wf.opaque_hits.nz[oslot] = nz;
        wf.opaque_hits.mat[oslot] = mat_u8;
        wf.opaque_hits.hit_id[oslot] = hit_id;
    } else {
        atomicOr(&wf.counters->overflow_mask, 4u);
    }
}

// ---- Fused Stage 0 + 1A: Primary Ray Generation, Intersection & Coherent 5-Way Queue Routing ----
// Spill-free (128, 3) <=168r; skips 36 B/ray dead D0 fields & miss/emitter DRAM traffic!
__global__ ACG_LAUNCH_BOUNDS(128, 3)
void wf_gen_isect_d0_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf) {
    using namespace acg_scene_detail;
    int x = 0, y = 0;
    if (fp.rt_amortize_mode >= 3) {
        acg_launch::acg_tile_pixel_amort(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                         static_cast<int>(threadIdx.x), x, y);
    } else {
        acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                   static_cast<int>(threadIdx.x), x, y);
    }
    if (x >= fp.w || y >= fp.h) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(fp.w) + static_cast<size_t>(x);
    if (!fp.linear_hdr) return;

    WfD0PixelPlan plan{};
    if (!wf_d0_pixel_setup(fp, wf, x, y, i, plan)) return;

    const std::uint32_t total_hi = static_cast<std::uint32_t>(plan.px_spp) << 16;
    const float inv_spp = 1.f / static_cast<float>(plan.px_spp);
    const bool pen_mode_all = (fp.penumbra.mode == AnalyticMode::All);
    const bool pen_enabled = (fp.penumbra.mode != AnalyticMode::Off);
    const bool fast_felt_ok = (fp.path_control.unocc_area_spp <= 2);
    const std::uint32_t pi = static_cast<std::uint32_t>(i);
    const int need_i = static_cast<int>(plan.need_i);
    const int s_begin = static_cast<int>(plan.s_begin);

    for (int k = 0; k < need_i; ++k) {
        const int s = s_begin + k;
        const std::uint32_t seed = mix_bits(plan.first_k + static_cast<std::uint32_t>(s));
        Rng rng = {hash32((seed ? seed : base_seed) ^ plan.path_key)};
        const FirstSample light = make_cuda_first_sample(fp, s, plan.light_key, plan.px_sobol, x, y, plan.stbn_frame);
        const Ray ray = camera(x, y, fp.w, fp.h, kSplitStage, fp.footprint, rng, light);

        Hit hit{};
        bool found = false;
        float t0 = eps;
        for (;;) {
            if (!intersect_primary_masked(ray, wf_const_balls(), 2, t0, far_t, hit, plan.pball_mask)) break;
            if (hit.mat != Grille || rng.next() < coverage(ray.o + ray.d * hit.t)) { found = true; break; }
            t0 = hit.t + eps;
        }
        if (!found) continue;

        const bool front = dot(-ray.d, hit.normal) > 0.f;
        if (hit.mat == Lamp) {
            if (front) wf_d0_emitter_hit_cold(fp.linear_hdr, fp.direct_hdr, pi, false, inv_spp);
            continue;
        }
        if constexpr (phys_edge_lights_enabled) {
            if (hit.mat == EdgeLamp) {
                if (front) wf_d0_emitter_hit_cold(fp.linear_hdr, fp.direct_hdr, pi, true, inv_spp);
                continue;
            }
        }
        const std::uint32_t spack = total_hi | (static_cast<std::uint32_t>(s) & 0xffffu);
        wf_commit_d0_hit(
            wf, pen_enabled, pen_mode_all, fast_felt_ok, plan.write_stbn,
            ray.o, ray.d, rng.s, plan.pix_ewm, spack,
            plan.base_flags, plan.stbn_frame,
            hit.t, hit.normal.x, hit.normal.y, hit.normal.z,
            static_cast<std::uint8_t>(hit.mat), static_cast<std::int8_t>(hit.id), front);
    }
}

// ---- Outlined Cold Bounce Emitter MIS Helper (pass scalars/Vec by value -> ZERO &fp/&wf stack escape!) ----
__device__ __noinline__ void wf_bnc_emitter_hit_cold(
    float* linear_hdr, float* direct_hdr, acg_scene_detail::PathControl pc,
    Vec prev, float prev_pdf, float prev_area_scale,
    Vec ray_o, Vec ray_d, float ht, Vec hnorm, std::uint8_t hmat_u8, std::int8_t hid,
    Vec beta, std::uint32_t flg, std::uint32_t pix_ewm, float inv_spp,
    float normal_cosine, bool front, bool caustic_suppress) {
    using namespace acg_scene_detail;
    const Surface hmat = static_cast<Surface>(hmat_u8);
    const std::uint32_t pi = pix_ewm & 0xffffffu;
    const bool delta = WfFlagOps::delta(flg);
    const std::uint32_t cs = WfFlagOps::caustic_state(flg);
    const bool suppress_c = caustic_suppress && ((delta && cs == 2u) || (cs == 3u));
    if (hmat == Lamp) {
        if (front && !suppress_c) {
            float w = 1.f;
            if (!delta) {
                const Vec p = ray_o + ray_d * ht;
                const Vec d = p - prev;
                const float d2 = dot(d, d);
                if (prev_area_scale > 0.f && d.y > 0.f && d2 > 1e-8f) {
                    const float lp = d2 * sqrtf(d2) / (light_area * d.y);
                    w = power_weight(prev_pdf, prev_area_scale * lp);
                }
            }
            const Vec c = beta * emission() * (w * inv_spp);
            const bool to_dir = (WfFlagOps::depth(flg) == 1) && WfFlagOps::bnc_direct(flg);
            wf_accum_hdr(linear_hdr, direct_hdr, pi, to_dir, c.x, c.y, c.z);
        }
        return;
    }
    if constexpr (phys_edge_lights_enabled) {
        if (hmat == EdgeLamp) {
            const int depth = WfFlagOps::depth(flg);
            const bool skip_led = (depth == 1) && !delta && WfFlagOps::skip_d0_led(flg);
            if (front && !skip_led && !suppress_c) {
                float w = 1.f;
                if (!delta) {
                    const Vec p = ray_o + ray_d * ht;
                    pc.edge_wake_strat = static_cast<std::uint8_t>(WfFlagOps::edge_wake_strat(flg));
                    pc.edge_wake_mask = static_cast<std::uint8_t>(pix_ewm >> 24);
                    w = edge_lamp_bsdf_mis_weight(prev, p, hnorm, normal_cosine,
                                                  static_cast<int>(hid), prev_pdf, depth, pc);
                }
                const Vec c = beta * edge_lamp_radiance() * (w * inv_spp);
                const bool to_dir = (depth == 1) && WfFlagOps::bnc_direct(flg);
                wf_accum_hdr(linear_hdr, direct_hdr, pi, to_dir, c.x, c.y, c.z);
            }
        }
    }
}

__device__ __noinline__ bool wf_bnc_glass_core_cold(
    float* linear_hdr, float* direct_hdr, Vec ray_o, Vec ray_d, int medium,
    float ht, Vec beta, std::uint32_t pi, float inv_spp) {
    using namespace acg_scene_detail;
    if constexpr (glass_core_light_enabled) {
        const Ray ray{ray_o, ray_d};
        Vec core_rad{};
        if (glass_core_luminous_hit(ray, wf_const_balls(), 2, medium, ht, beta, core_rad)) {
            wf_accum_hdr(linear_hdr, direct_hdr, pi, false,
                         core_rad.x * inv_spp, core_rad.y * inv_spp, core_rad.z * inv_spp);
            return true;
        }
    }
    return false;
}

// ---- Stage 1B: Lean Bounce Ray Intersection (depth >= 1 ONLY, 0 B SMEM, <= 168r 0/0 spill!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 3)
void wf_intersect_bnc_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf, int cur_buf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->ray_count[cur_buf];
    const std::uint32_t n = (raw_n < wf.ray_cap) ? raw_n : wf.ray_cap;
    if (n == 0u) return;

    const WavefrontRayPool& src = wf.pool[cur_buf];
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;
    const bool caustic_suppress = (fp.path_control.caustic_suppress != 0u);

    for (std::uint32_t idx = tid; idx < n; idx += stride) {
        const Ray ray = {
            {src.ox[idx], src.oy[idx], src.oz[idx]},
            {src.dx[idx], src.dy[idx], src.dz[idx]}
        };
        const std::uint32_t flg = src.flags[idx];
        const int medium = WfFlagOps::medium(flg);
        Rng rng = {src.rng_s[idx]};
        const std::uint32_t orig_rng = rng.s;

        Hit hit{};
        bool found = false;
        float t0 = eps;
        for (;;) {
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
            if (medium >= 0 && intersect_glass_exit(ray, wf_const_balls(), medium, hit)) { found = true; break; }
#endif
            if (!intersect_bounce_stage2(ray, wf_const_balls(), t0, hit)) break;
            if (hit.mat != Grille || rng.next() < coverage(ray.o + ray.d * hit.t)) { found = true; break; }
            t0 = hit.t + eps;
        }
        if (!found) continue;

        if (medium >= 0) {
            Vec beta = {src.br[idx], src.bg[idx], src.bb[idx]};
            if constexpr (glass_core_light_enabled) {
                const std::uint32_t pi = src.pix_ewm[idx] & 0xffffffu;
                const float inv_spp = 1.f / static_cast<float>(src.sample_pack[idx] >> 16);
                if (wf_bnc_glass_core_cold(fp.linear_hdr, fp.direct_hdr, ray.o, ray.d, medium, hit.t, beta, pi, inv_spp)) continue;
            }
            beta = beta * glass_attenuation(medium, hit.t);
            src.br[idx] = beta.x; src.bg[idx] = beta.y; src.bb[idx] = beta.z;
        }

        if (hit.mat == Lamp || (phys_edge_lights_enabled && hit.mat == EdgeLamp)) {
            const float normal_cosine = dot(-ray.d, hit.normal);
            const Vec beta = {src.br[idx], src.bg[idx], src.bb[idx]};
            const float inv_spp = 1.f / static_cast<float>(src.sample_pack[idx] >> 16);
            const bool is_delta = WfFlagOps::delta(flg);
            const Vec prev_p = is_delta ? Vec{0.f, 0.f, 0.f} : Vec{src.px[idx], src.py[idx], src.pz[idx]};
            const float p_pdf = is_delta ? 0.f : src.prev_pdf[idx];
            const float p_asc = is_delta ? 0.f : src.prev_area_scale[idx];
            wf_bnc_emitter_hit_cold(fp.linear_hdr, fp.direct_hdr, fp.path_control,
                                    prev_p, p_pdf, p_asc,
                                    ray.o, ray.d, hit.t, hit.normal,
                                    static_cast<std::uint8_t>(hit.mat), static_cast<std::int8_t>(hit.id),
                                    beta, flg, src.pix_ewm[idx], inv_spp,
                                    normal_cosine, normal_cosine > 0.f, caustic_suppress);
            continue;
        }

        if (rng.s != orig_rng) src.rng_s[idx] = rng.s;

        if (hit.mat == Ball && is_glass_ball(hit.id)) {
            const std::uint32_t gslot = wf_warp_reserve_one(&wf.counters->glass_hit_count);
            if (gslot < wf.glass_cap) {
                wf.glass_hits.ray_idx[gslot] = idx;
                wf.glass_hits.t[gslot] = hit.t;
                wf.glass_hits.nx[gslot] = hit.normal.x;
                wf.glass_hits.ny[gslot] = hit.normal.y;
                wf.glass_hits.nz[gslot] = hit.normal.z;
                wf.glass_hits.hit_id[gslot] = static_cast<std::int8_t>(hit.id);
            } else {
                atomicOr(&wf.counters->overflow_mask, 2u);
            }
        } else {
            const std::uint32_t oslot = wf_warp_reserve_one(&wf.counters->opaque_hit_count);
            if (oslot < wf.opaque_cap) {
                wf.opaque_hits.ray_idx[oslot] = idx;
                wf.opaque_hits.t[oslot] = hit.t;
                wf.opaque_hits.nx[oslot] = hit.normal.x;
                wf.opaque_hits.ny[oslot] = hit.normal.y;
                wf.opaque_hits.nz[oslot] = hit.normal.z;
                wf.opaque_hits.mat[oslot] = static_cast<std::uint8_t>(hit.mat);
                wf.opaque_hits.hit_id[oslot] = static_cast<std::int8_t>(hit.id);
            } else {
                atomicOr(&wf.counters->overflow_mask, 4u);
            }
        }
    }
}

// ---- Stage 2A: Pure Dielectric Glass Optics & Zero-Recursion Fresnel Split (<=96r, 31.25% SM occ!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 5)
void wf_shade_glass_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf, int cur_buf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->glass_hit_count;
    const std::uint32_t n = (raw_n < wf.glass_cap) ? raw_n : wf.glass_cap;
    if (n == 0u) return;

    const WavefrontRayPool& src = wf.pool[cur_buf];
    const int next_buf = cur_buf ^ 1;
    const SecondaryCausticView sec = active_sec_caustic();
    const int glass_split = fp.path_control.glass_split;
    const bool use_stbn_arr = (fp.rt_amortize_mode > 0) && (fp.amort_qmc_cnt != nullptr);
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t gidx = tid; gidx < n; gidx += stride) {
        const std::uint32_t ridx = wf.glass_hits.ray_idx[gidx];
        const Vec org = {src.ox[ridx], src.oy[ridx], src.oz[ridx]};
        const Vec dir = {src.dx[ridx], src.dy[ridx], src.dz[ridx]};
        const float ht = wf.glass_hits.t[gidx];
        const Vec hnorm = {wf.glass_hits.nx[gidx], wf.glass_hits.ny[gidx], wf.glass_hits.nz[gidx]};
        const int hit_id = static_cast<int>(wf.glass_hits.hit_id[gidx]);

        const std::uint32_t flg = src.flags[ridx];
        const int depth = WfFlagOps::depth(flg);
        int max_hits = WfFlagOps::max_hits(flg);
        const int medium = WfFlagOps::medium(flg);
        const bool primary_felt = WfFlagOps::primary_felt(flg);
        const bool primary_ball_out = WfFlagOps::primary_ball(flg) || (depth == 0);
        const bool has_glass_first = WfFlagOps::has_glass_first(flg) || (depth == 0);
        const std::uint32_t cs = WfFlagOps::caustic_state(flg);

        const Vec p = org + dir * ht;
        const bool front = dot(-dir, hnorm) > 0.f;
        const Vec geometric = front ? hnorm : -hnorm;
        const float ior = glass_ior(hit_id);

#if defined(ACG_PRIMARY_GLASS_HITS)
        if (depth == 0) max_hits = ACG_PRIMARY_GLASS_HITS;
#endif
#if defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION)
        const bool extend_from_felt = (depth == 1) && primary_felt && front;
#else
        const bool extend_from_felt = false;
#endif
        if (depth + 1 >= max_hits && !extend_from_felt) continue;

        Vec beta = (depth == 0) ? Vec{1.f, 1.f, 1.f} : Vec{src.br[ridx], src.bg[ridx], src.bb[ridx]};
        float eta_scale = (depth == 0) ? 1.f : src.eta[ridx];
        Rng rng = {src.rng_s[ridx]};
        const std::uint32_t pix_ewm = src.pix_ewm[ridx];
        const std::uint32_t pi = pix_ewm & 0xffffffu;
        const std::uint32_t spack = src.sample_pack[ridx];
        const std::uint16_t stbn_f = use_stbn_arr ? src.stbn_frame[ridx] : fp.stbn_frame;

        // Single-ball deterministic glass split:
        //   depth==0 front: splits into exterior reflection (next_gf=false) + entry transmission (next_gf=true).
        //   depth==1 !front (inside original glass ball): splits into 1st exit (next_gf=true for depth==2 Felt QMC,
        //            medium=-1 so cannot re-split) + 1st internal reflection (next_gf=true, medium=hit_id).
        //   depth==2 !front (glass_split==3, still inside original glass ball): splits once more into 2nd exit +
        //            2nd internal reflection (both next_gf=false).
        // Strict <=4 concurrent descendants per primary sample (R0, T0->T1, T0->R1->T2, T0->R1->R2).
        const bool do_det_split =
            (glass_split >= 1 && depth == 0 && front) ||
            ((glass_split == 2 || glass_split == 3 || glass_split >= 5) && has_glass_first && depth == 1 && !front && medium == hit_id) ||
            (glass_split == 3 && has_glass_first && depth == 2 && !front && medium == hit_id);

        auto push_glass_ray = [&](const Vec& wi, const Vec& b_out, float eta_out, int med_out,
                                  std::uint32_t next_cs, bool next_gf, Rng& r_out) {
            Vec b_final = b_out;
            float q = 0.f;
            if (rr_depth3_eval(glass_split, depth, true, peak(b_final) * eta_out, q)) {
                if (r_out.next() >= q) return;
                b_final = b_final * (1.f / q);
            }
            const Vec next_org = p + geometric * (dot(wi, geometric) > 0.f ? eps : -eps);
            const std::uint32_t next_flg = WfFlagOps::pack(
                depth + 1, max_hits, med_out, true, next_cs,
                primary_felt, primary_ball_out, next_gf,
                WfFlagOps::has_direct(flg), false, WfFlagOps::sobol(flg),
                WfFlagOps::skip_d0_led(flg), WfFlagOps::rr_start(flg),
                WfFlagOps::edge_wake_strat(flg), WfFlagOps::indirect_nee(flg),
                WfFlagOps::flux_nee(flg), WfFlagOps::primary_nee_ge2(flg),
                WfFlagOps::unocc_cell(flg));
            wf_enqueue_ray<true>(wf, next_buf, next_org, wi, b_final, eta_out,
                                 {0.f, 0.f, 0.f}, 0.f, 0.f,
                                 r_out.s, pix_ewm, spack, next_flg, stbn_f, use_stbn_arr);
        };

        if (do_det_split) {
            const GlassInterface optics = glass_interface(dir, geometric, front, ior);
            const float R = optics.reflectance;
            const float T = 1.f - R;
            const Vec wi_refl = unit(dir + geometric * (2.f * optics.incident_cosine));
            if (R > 0.f) {
                const std::uint32_t r_salt = (depth == 0) ? 0x9e3779b9u : ((depth == 1) ? 0x85ebca6bu : 0xc2b2ae35u);
                Rng refl_rng = {hash32(rng.s ^ r_salt)};
                bool take_r = true;
                float r_w = R;
                if (glass_split >= 5 && R < 0.25f) {
                    const float q_r = clamp(2.5f * R, 0.20f, 1.f);
                    if (rng.next() < q_r) r_w = R / q_r;
                    else take_r = false;
                }
                if (take_r) {
                    const bool refl_gf = (depth == 1) && has_glass_first && !front && (medium == hit_id);
                    push_glass_ray(wi_refl, beta * r_w, eta_scale, medium, 0u, refl_gf, refl_rng);
                }
            }
            if (T > 0.f && optics.transmitted_cosine > 0.f) {
                const Vec wi_tr = glass_transmission_direction(dir, geometric, optics);
                const float w_tr = optics.eta * optics.eta;
                const int next_med = front ? hit_id : -1;
                const bool tr_gf = (depth <= 1) && has_glass_first;
                push_glass_ray(wi_tr, beta * (T * w_tr), eta_scale / w_tr, next_med, 0u, tr_gf, rng);
            }
        } else {
            Vec wi{};
            float w = 1.f;
            bool transmit = false;
            if (extend_from_felt) {
#if defined(ACG_FELT_GLASS_HITS) && defined(ACG_FELT_GLASS_TRANSMISSION)
                rng.advance();
                const GlassInterface optics = glass_interface(dir, geometric, true, ior);
                const float prob = 1.f - optics.reflectance;
                if (!(prob > 0.f)) continue;
                wi = glass_transmission_direction(dir, geometric, optics);
                w = optics.eta * optics.eta;
                beta = beta * prob;
                transmit = true;
#else
                transmit = glass_bounce(dir, geometric, front, ior, rng.next(), wi, w);
#endif
            } else {
                float choice;
                const bool use_sobol_d1 = (depth == 1) && (medium == hit_id) &&
                    (WfFlagOps::sobol(flg) || (fp.stbn != 0u && fp.random_light == 0u));
                if (use_sobol_d1) {
                    rng.advance();
                    const int py = static_cast<int>(pi / static_cast<std::uint32_t>(fp.w));
                    const int px = static_cast<int>(pi - static_cast<std::uint32_t>(py * fp.w));
                    const FirstSample fs = wf_reconstruct_first_sample(
                        fp, px, py, static_cast<int>(spack & 0xffffu), WfFlagOps::sobol(flg), stbn_f);
                    choice = primary_sobol(fs, DirectionU);
                } else {
                    choice = rng.next();
                }
                transmit = glass_bounce(dir, geometric, front, ior, choice, wi, w);
            }
            int next_med = medium;
            if (transmit) {
#if defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION)
                if (extend_from_felt) max_hits = ACG_FELT_GLASS_HITS;
#endif
                next_med = front ? hit_id : -1;
                beta = beta * w;
                eta_scale /= w;
            }
            if (depth + 1 >= max_hits) continue;
            std::uint32_t next_cs = cs;
            if (cs == 1u) {
                next_cs = (front && (next_med >= 0 || (sec.secondary_mode >= 3 && sec.map_rgb != nullptr))) ? 2u : 0u;
            } else if (cs == 2u && front) {
                next_cs = 0u;
            } else if (cs == 3u) {
                next_cs = 0u;
            }
            const bool else_gf = (depth == 0) ? (front && transmit) : (has_glass_first && (depth <= 1));
            push_glass_ray(wi, beta, eta_scale, next_med, next_cs, else_gf, rng);
        }
    }
}

// ---- Shared Opaque NEE & Bounce Helpers (zero shadow BVH traversal!) ----
struct WfEdgeLampPrep {
    float ca, hl, h2, h, e1_a, e1_y, e2_a, e2_y, ps, t0, dt;
    bool along_z, valid;
};

__device__ __forceinline__ WfEdgeLampPrep wf_prep_edge_lamp(int lamp_i, const Vec& p) {
    using namespace acg_scene_detail;
    const bool along_z = (lamp_i < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    const float ca = along_z ? ((lamp_i == 0) ? rail_x : -rail_x)
                             : ((lamp_i == 2) ? rail_z : -rail_z);
    const float va = (along_z ? p.x : p.z) - ca;
    const float vy = p.y - edge_light_y;
    const float h2 = va * va + vy * vy;
    WfEdgeLampPrep ep{ca, hl, h2, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, along_z, false};
    constexpr float min_h = edge_lamp_r + 1e-4f;
    if (!(h2 > min_h * min_h)) return ep;
    const float inv_h = rsqrtf(h2);
    const float h = h2 * inv_h;
    const float ps = along_z ? p.z : p.x;
    const float t0 = atan2f(-hl - ps, h);
    const float t1 = atan2f( hl - ps, h);
    const float dt = t1 - t0;
    if (!(dt > 1e-6f)) return ep;
    ep.h = h;
    ep.e1_a = va * inv_h; ep.e1_y = vy * inv_h;
    ep.e2_a = -ep.e1_y;   ep.e2_y = ep.e1_a;
    ep.ps = ps; ep.t0 = t0; ep.dt = dt; ep.valid = true;
    return ep;
}

// Evaluate one unshadowed physical cylindrical EdgeLamp candidate (exact MIS). Returns false if invalid/culled.
__device__ __forceinline__ bool wf_eval_edge_lamp_cand(
    int lamp_i, const WfEdgeLampPrep& ep,
    const acg_scene_detail::ShadePoint& sp, const acg_scene_detail::Material& m,
    const acg_scene_detail::BrdfView& view,
    float u_s, float u_phi, float eff_scale, bool compete, float mis_scale,
    Vec& out_q, Vec& out_rad) {
    using namespace acg_scene_detail;
    const float theta = ep.t0 + u_s * ep.dt;
    const float s = clamp(ep.ps + ep.h * tanf(theta), -ep.hl, ep.hl);
    const float ds = s - ep.ps;
    const float p_s = ep.h / (ep.dt * (ep.h2 + ds * ds));
    const float sin_phi = 2.f * u_phi - 1.f;
    const float cos_phi = sqrtf(hi(0.f, 1.f - sin_phi * sin_phi));
    if (!(cos_phi > 0.f)) return false;
    const float n_a = ep.e1_a * cos_phi + ep.e2_a * sin_phi;
    const float n_y = ep.e1_y * cos_phi + ep.e2_y * sin_phi;
    const Vec n_l = ep.along_z ? Vec{n_a, n_y, 0.f} : Vec{0.f, n_y, n_a};
    const Vec q = ep.along_z
        ? Vec{ep.ca + edge_lamp_r * n_a, edge_light_y + edge_lamp_r * n_y, s}
        : Vec{s, edge_light_y + edge_lamp_r * n_y, ep.ca + edge_lamp_r * n_a};
    const Vec delta = q - sp.p;
    const float nd = dot(sp.n, delta);
    if (nd <= 0.f || dot(sp.geometric, delta) < 0.f) return false;
    const float nl_neg = -dot(n_l, delta);
    if (!(nl_neg > 0.f)) return false;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f)) return false;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
    if constexpr (phys_edge_lights_enabled && floor_table_slab_cert_valid) {
        if (sp.origin.y < -0.5f && floor_org_inside_room(sp.origin) &&
            floor_seg_hits_solid_table(sp.origin, q))
            return false;
    }
#endif
    const float inv_dist = rsqrtf(d2);
    const Vec wi = delta * inv_dist;
    const float cos_p = nd * inv_dist;
    const float cos_l = nl_neg * inv_dist;
    const BrdfEval ev = brdf_eval<true>(m, sp.n, sp.wo, wi, cos_p, view);
    const float p_A = p_s * (0.5f * cos_phi / edge_lamp_r);
    const float inv_lp = cos_l / (d2 * eff_scale * p_A);
    float w_mis = 1.f;
    if (compete) {
        const float inv_lp_mis = (mis_scale > 0.f) ? (cos_l / (d2 * mis_scale * p_A)) : inv_lp;
        const float u_m = ev.pdf * inv_lp_mis;
        w_mis = 1.f / (1.f + u_m * u_m);
    }
    const Vec rad = ev.f * edge_lamp_radiance() * (cos_p * w_mis * inv_lp);
    if (!(rad.x > 0.f || rad.y > 0.f || rad.z > 0.f) ||
        !isfinite(rad.x) || !isfinite(rad.y) || !isfinite(rad.z)) return false;
    out_q = q;
    out_rad = rad;
    return true;
}

__device__ __forceinline__ void wf_enqueue_edge_lamp_prepared(
    const WavefrontDeviceView& wf, int lamp_i, const WfEdgeLampPrep& ep,
    const acg_scene_detail::ShadePoint& sp, const acg_scene_detail::Material& m,
    const acg_scene_detail::BrdfView& view, const Vec& beta_scale,
    float u_s, float u_phi, float eff_scale, bool compete, float mis_scale,
    std::uint32_t pixel_idx, bool is_direct) {
    using namespace acg_scene_detail;
    Vec q{}, rad{};
    if (wf_eval_edge_lamp_cand(lamp_i, ep, sp, m, view, u_s, u_phi, eff_scale, compete, mis_scale, q, rad)) {
        wf_enqueue_edge_shadow(wf, sp.origin, q, beta_scale * rad, pixel_idx, is_direct, static_cast<std::uint32_t>(lamp_i));
    }
}

__device__ __forceinline__ void wf_enqueue_edge_lamp_one(
    const WavefrontDeviceView& wf, int lamp_i,
    const acg_scene_detail::ShadePoint& sp, const acg_scene_detail::Material& m,
    const acg_scene_detail::BrdfView& view, const Vec& beta_scale,
    float u_s, float u_phi, float eff_scale, bool compete, float mis_scale,
    std::uint32_t pixel_idx, bool is_direct) {
    const WfEdgeLampPrep ep = wf_prep_edge_lamp(lamp_i, sp.p);
    if (!ep.valid) return;
    wf_enqueue_edge_lamp_prepared(wf, lamp_i, ep, sp, m, view, beta_scale, u_s, u_phi,
                                  eff_scale, compete, mis_scale, pixel_idx, is_direct);
}

__device__ __forceinline__ void wf_enqueue_area_one(
    const WavefrontDeviceView& wf,
    const acg_scene_detail::ShadePoint& sp, const Vec& q,
    const acg_scene_detail::Material& m, const acg_scene_detail::BrdfView& view,
    const Vec& beta_scale, bool compete, float nee_scale,
    std::uint32_t pixel_idx, bool is_direct) {
    using namespace acg_scene_detail;
    const Vec delta = q - sp.p;
    const float nd = dot(sp.n, delta);
    if (nd <= 0.f || dot(sp.geometric, delta) < 0.f || delta.y <= 0.f) return;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f)) return;
    const float inv_d = rsqrtf(d2);
    const Vec wi = delta * inv_d;
    const float cos_p = nd * inv_d;
    const float cos_l = delta.y * inv_d;
    const BrdfEval ev = brdf_eval<true>(m, sp.n, sp.wo, wi, cos_p, view);
    const float lp = d2 / (light_area * cos_l);
    const float w = compete ? power_weight(nee_scale * lp, ev.pdf) : 1.f;
    const Vec rad = beta_scale * ev.f * emission() * (cos_p * w / (nee_scale * lp));
    wf_enqueue_ovh_shadow(wf, sp.origin, q, rad, pixel_idx, is_direct, kShadowKindArea, 0u);
}

__device__ __forceinline__ void wf_enqueue_point_one(
    const WavefrontDeviceView& wf,
    const acg_scene_detail::ShadePoint& sp, const Vec& pt_I,
    const acg_scene_detail::Material& m, const acg_scene_detail::BrdfView& view,
    const Vec& beta_scale, std::uint32_t pixel_idx, bool is_direct) {
    using namespace acg_scene_detail;
    const Vec plp = {point_light_position.x, point_light_position.y, point_light_position.z};
    const Vec delta = plp - sp.p;
    const float nd = dot(sp.n, delta);
    if (nd <= 0.f || dot(sp.geometric, delta) < 0.f) return;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f)) return;
    const float inv_d = rsqrtf(d2);
    const Vec wi = delta * inv_d;
    const float cos_p = nd * inv_d;
    const BrdfEval ev = brdf_eval<false>(m, sp.n, sp.wo, wi, cos_p, view);
    const Vec rad = beta_scale * ev.f * pt_I * (cos_p / d2);
    wf_enqueue_ovh_shadow(wf, sp.origin, plp, rad, pixel_idx, is_direct, kShadowKindPoint, 0u);
}

// Inline CUDA 2-sample unoccluded overhead area fast-path (avoids ACG_NOINLINE eval_unocc_area_sp 304B stack spill!)
__device__ __forceinline__ Vec wf_eval_unocc_area_2_inline(
    const acg_scene_detail::ShadePoint& sp, const acg_scene_detail::Material& m,
    const acg_scene_detail::BrdfView& view, acg_scene_detail::Rng& rng,
    bool compete, const acg_scene_detail::FirstSample& first, int analytic_area_cv) {
    using namespace acg_scene_detail;
    const bool r2 = (first.sample != ~0u);
    std::uint32_t u24, v24;
    if (r2) {
        rng.advance_pair();
        if (first.sobol) {
            u24 = static_cast<std::uint32_t>(primary_sobol(first, EmitterX) * 0x1p24f) & 0xffffffu;
            v24 = static_cast<std::uint32_t>(primary_sobol(first, EmitterZ) * 0x1p24f) & 0xffffffu;
        } else {
            const std::uint32_t bu = first.stbn ? stbn_shift_u32(first, EmitterX) : hash32(first.key ^ 0xa4aba1c3u);
            const std::uint32_t bv = first.stbn ? stbn_shift_u32(first, EmitterZ) : hash32(first.key ^ 0x392fe91bu);
            u24 = (bu + 0xc13fa9a9u * first.sample) >> 8;
            v24 = (bv + 0x91e10da5u * first.sample) >> 8;
        }
    } else {
        u24 = static_cast<std::uint32_t>(rng.next() * 0x1p24f) & 0xffffffu;
        v24 = static_cast<std::uint32_t>(rng.next() * 0x1p24f) & 0xffffffu;
    }
    const std::uint32_t j23 = u24 >> 1;
    const float h_scale = .30f * (light_y - sp.p.y);
    const bool anti_x = fabsf(sp.p.x + h_scale * sp.n.x) > .58f * light_hx;
    const bool anti_z = fabsf((sp.p.z - light_z) + h_scale * sp.n.z) > .53f * light_hz;
    const std::uint32_t u0 = j23;
    const std::uint32_t u1 = (1u << 23) | (anti_x ? (0x7fffffu - j23) : j23);
    const std::uint32_t v0 = v24;
    const std::uint32_t v1 = anti_z ? (0xffffffu - v24) : (v24 ^ 0x800000u);
    constexpr float area_over_2 = light_area * .5f;

    auto eval_pt = [&](std::uint32_t uu, std::uint32_t vv, float& cil_out) -> Vec {
        const Vec q = {
            (2.f * (float(uu) * 0x1p-24f) - 1.f) * light_hx,
            light_y,
            light_z + (2.f * (float(vv) * 0x1p-24f) - 1.f) * light_hz
        };
        const Vec delta = q - sp.p;
        const float nd = dot(sp.n, delta);
        if (nd <= 0.f || dot(sp.geometric, delta) < 0.f || delta.y <= 0.f) { cil_out = 0.f; return {}; }
        const float d2 = dot(delta, delta);
        const float inv_d = rsqrtf(d2);
        const Vec wi = delta * inv_d;
        const float cos_p = nd * inv_d;
        const float cos_l = delta.y * inv_d;
        const BrdfEval ev = brdf_eval<true>(m, sp.n, sp.wo, wi, cos_p, view);
        const float inv_lp = (area_over_2 * cos_l) / d2;
        const float w = compete ? power_weight(1.f, ev.pdf * inv_lp) : 1.f;
        cil_out = cos_p * inv_lp;
        return ev.f * emission() * (cil_out * w);
    };
    float cil0 = 0.f, cil1 = 0.f;
    const Vec s_sum = eval_pt(u0, v0, cil0) + eval_pt(u1, v1, cil1);
    if (ACG_UNLIKELY(analytic_area_cv != 0)) {
        Vec cv_cd_e{};
        float cv_F = 0.f;
        if (eval_unocc_area_cv_coeff(sp, m, view, cv_cd_e, cv_F)) {
            return s_sum + cv_cd_e * fmaf(-(1.f / acg_scene_detail::pi), cil0 + cil1, cv_F);
        }
    }
    return s_sum;
}

// Shared depth-0 helper: Point Light NEE (RR + enqueue)
__device__ __forceinline__ void wf_d0_point_nee(
    const acg_launch::CudaFrameParams& fp, const WavefrontDeviceView& wf,
    const acg_scene_detail::Hit& hit, const acg_scene_detail::ShadePoint& sp,
    const acg_scene_detail::Material& m, const acg_scene_detail::BrdfView& view,
    const acg_scene_detail::FirstSample& first, acg_scene_detail::Rng& rng,
    std::uint32_t flg, const Vec& inv_v, std::uint32_t pi, bool is_direct) {
    using namespace acg_scene_detail;
    constexpr Vec I_pt = {.36f, .326f, .304f};
    bool eval_pt = true;
    if (occluded_by_lamp_fast(sp.origin, point_light_position)) eval_pt = false;
    if (eval_pt && fp.path_control.unocc_floor > 0 && floor_point_light_valid &&
        hit.mat == Floor && hit.normal.y > 0.999f && sp.geometric.y > 0.999f &&
        floor_point_light_umbra(sp.origin))
        eval_pt = false;
    if (!eval_pt) return;
    Vec pt_I = I_pt;
    const bool det_pt = (fp.path_control.analytic_area_cv >= 2) &&
        (hit.mat == Felt || hit.mat == Timber || hit.mat == CushionCloth);
    if (WfFlagOps::primary_nee_ge2(flg) && !det_pt && sp.p.y < light_y) {
        float p_pt = .25f;
        if (WfFlagOps::flux_nee(flg)) {
            const Vec d_pt = point_light_position - sp.p;
            const float nd_pt = dot(sp.n, d_pt);
            if (nd_pt <= 0.f || dot(sp.geometric, d_pt) < 0.f) {
                eval_pt = false;
            } else {
                bool area_valid = false;
                const float e_area = area_light_irradiance_proxy(sp, area_valid);
                if (!area_valid) {
                    p_pt = 1.f;
                } else {
                    constexpr float I_luma = 0.2126f * .36f + 0.7152f * .326f + 0.0722f * .304f;
                    const float d2_pt = hi(dot(d_pt, d_pt), 1.e-6f);
                    const float e_pt = I_luma * nd_pt * rsqrtf(d2_pt) / d2_pt;
                    p_pt = clamp(2.5f * e_pt / hi(e_area + e_pt, 1.e-30f), .10f, 1.f);
                }
            }
        }
        if (eval_pt && p_pt < 1.f) {
            float u_pt;
            if (first.stbn && first.sample != ~0u) {
                rng.advance();
                u_pt = primary_stbn_sample(first, StbnPtRR);
            } else {
                u_pt = rng.next();
            }
            if (u_pt < p_pt) pt_I = I_pt * (1.f / p_pt);
            else eval_pt = false;
        }
    }
    if (eval_pt) {
        wf_enqueue_point_one(wf, sp, pt_I, m, view, inv_v, pi, is_direct);
    }
}

// Inlined S3 Glass-Core direct light helpers (no &__noinline__ struct escape -> zero S3 stack blowup!)
__device__ __forceinline__ void wf_d0_glass_core_inline(
    const WavefrontDeviceView& wf,
    const acg_scene_detail::ShadePoint& sp, const acg_scene_detail::Material& m,
    const acg_scene_detail::BrdfView& view, float inv_spp, std::uint32_t pi, int rec_slot) {
    using namespace acg_scene_detail;
    if constexpr (glass_core_light_enabled) {
        if (rec_slot != glass_core_light_slot && glass_core_ball_active(wf_const_balls())) {
            const Vec center = wf_const_balls().c[glass_core_light_slot];
            const Vec dc = center - sp.p;
            const float nd = dot(sp.n, dc);
            const float d2 = dot(dc, dc);
            if (nd > 0.f && dot(sp.geometric, dc) > 0.f && d2 > radius * radius * 0.25f) {
                const float inv_d = rsqrtf(d2);
                const Vec wi = dc * inv_d;
                const float cos_p = nd * inv_d;
                const BrdfEval ev = brdf_eval<false>(m, sp.n, sp.wo, wi, cos_p, view);
                const Vec rad = ev.f * (glass_core_light_color() * glass_core_light_gain) * (cos_p / d2 * inv_spp);
                wf_enqueue_ovh_shadow(wf, sp.origin, center, rad, pi, false, kShadowKindGlassCore,
                                      static_cast<std::uint32_t>(rec_slot + 1));
            }
        }
    }
}

__device__ __forceinline__ void wf_bnc_glass_core_nee_inline(
    const WavefrontDeviceView& wf,
    const acg_scene_detail::ShadePoint& sp, const acg_scene_detail::Material& m,
    const Vec& beta_inv, std::uint32_t pix, int rec_slot) {
    using namespace acg_scene_detail;
    if constexpr (glass_core_light_enabled) {
        if (rec_slot != glass_core_light_slot && peak(m.diffuse) > 0.f &&
            glass_core_ball_active(wf_const_balls()) && dot(sp.n, sp.wo) > 0.f) {
            const Vec center = wf_const_balls().c[glass_core_light_slot];
            const Vec dc = center - sp.p;
            const float nd = dot(sp.n, dc);
            const float d2 = dot(dc, dc);
            if (nd > 0.f && dot(sp.geometric, dc) > 0.f && d2 > radius * radius * 0.25f) {
                const float inv_d = rsqrtf(d2);
                const float scale = (nd * inv_d) * (inv_d * inv_d) * ((1.f / acg_scene_detail::pi) * glass_core_light_gain);
                const Vec rad = beta_inv * m.diffuse * (glass_core_light_color() * scale);
                wf_enqueue_ovh_shadow(wf, sp.origin, center, rad, pix, false, kShadowKindGlassCore,
                                      static_cast<std::uint32_t>(rec_slot + 1));
            }
        }
    }
}

// Shared depth-0 helper: Depth-0 RR + BRDF bounce -> RayPool[1]
__device__ __forceinline__ void wf_d0_bounce(
    const acg_launch::CudaFrameParams& fp, const WavefrontDeviceView& wf,
    const acg_scene_detail::Hit& hit, const acg_scene_detail::ShadePoint& sp,
    const acg_scene_detail::Material& m, const acg_scene_detail::BrdfView& view,
    const acg_scene_detail::FirstSample& first, acg_scene_detail::Rng& rng,
    std::uint32_t flg, std::uint32_t pix_ewm, std::uint32_t spack,
    std::uint16_t stbn_f, bool write_stbn, bool is_flat_felt, bool unocc_felt_d0,
    bool bnc_direct, float next_area_scale) {
    using namespace acg_scene_detail;
    const int max_hits = WfFlagOps::max_hits(flg);
    if (1 >= max_hits) return;
    Vec beta = {1.f, 1.f, 1.f};
    const int rr_start = WfFlagOps::rr_start(flg);
    const bool p_ball = (hit.mat == Ball);
    const std::uint8_t ewm = static_cast<std::uint8_t>(pix_ewm >> 24);
    if (rr_start == 0) {
        if (!rr_should_skip_d0(fp.path_control.rr_mode, p_ball, hit.mat, unocc_felt_d0, ewm)) {
            const float fx = clamp(1.f - view.cosine, 0.f, 1.f), fx2 = fx * fx, f5 = fx2 * fx2 * fx;
            const float refl = lo(1.f, peak(m.diffuse) + peak(m.f0) * (1.f - f5) + f5);
            const float q = rr_survival_d0(fp.path_control.rr_mode, refl, hit.mat, unocc_felt_d0);
            float u_rr;
            if (first.stbn && first.sample != ~0u) { rng.advance(); u_rr = primary_stbn_sample(first, StbnRR); }
            else u_rr = rng.next();
            if (u_rr >= q) return;
            beta = beta * (1.f / q);
        }
    }
    float dir_c, dir_u, dir_v;
    if (first.sobol || (first.stbn && first.sample != ~0u)) {
        rng.advance_triple();
        dir_c = primary_sobol(first, Lobe);
        dir_u = primary_sobol(first, DirectionU);
        dir_v = primary_sobol(first, DirectionV);
    } else {
        dir_c = rng.next(); dir_u = rng.next(); dir_v = rng.next();
    }
    const Vec wi = sample_direction_uv_sp(sp, m.rough, view.specular_probability, dir_c, dir_u, dir_v);
    const float c_cos = dot(sp.n, wi);
    if (c_cos <= 0.f || dot(wi, sp.geometric) <= 0.f) return;
    const BrdfEval ev = brdf_eval_sp<true>(m, sp, wi, c_cos, view);
    if (!(ev.pdf > 0.f) || !isfinite(ev.pdf)) return;
    beta = beta * ev.f * (c_cos / ev.pdf);

    const std::uint32_t next_flg = WfFlagOps::pack(
        1, max_hits, -1, false, is_flat_felt ? 1u : 0u,
        is_flat_felt, p_ball, false,
        WfFlagOps::has_direct(flg), bnc_direct, WfFlagOps::sobol(flg),
        WfFlagOps::skip_d0_led(flg), rr_start, WfFlagOps::edge_wake_strat(flg),
        WfFlagOps::indirect_nee(flg), WfFlagOps::flux_nee(flg),
        WfFlagOps::primary_nee_ge2(flg), WfFlagOps::unocc_cell(flg));
    wf_enqueue_ray<false>(wf, 1, sp.origin, wi, beta, 1.f, sp.p, ev.pdf, next_area_scale,
                          rng.s, pix_ewm, spack, next_flg, stbn_f, write_stbn);
}

// Shared depth-0 helper: sample stratified overhead area light uv
__device__ __forceinline__ void wf_sample_area_uv_d0(
    const acg_launch::CudaFrameParams& fp, const acg_scene_detail::FirstSample& first,
    acg_scene_detail::Rng& rng, const Vec& p, const Vec& n_sh, bool eligible,
    float& u, float& v) {
    using namespace acg_scene_detail;
    const bool r2 = (first.sample != ~0u);
    if (r2) {
        rng.advance_pair();
        if (fp.path_control.area_stratify && !first.sobol && !eligible) {
            const std::uint32_t bu = first.stbn ? stbn_shift_u32(first, EmitterX) : hash32(first.key ^ 0xa4aba1c3u);
            const std::uint32_t bv = first.stbn ? stbn_shift_u32(first, EmitterZ) : hash32(first.key ^ 0x392fe91bu);
            const std::uint32_t kk = first.sample >> 1;
            std::uint32_t half = bu >> 31;
            std::uint32_t j23 = ((bu << 1) + 0xc13fa9a9u * kk) >> 9;
            v = float((bv + 0x91e10da5u * kk) >> 8) * 0x1p-24f;
            if (first.sample & 1u) {
                half ^= 1u;
                constexpr float kMaxU = 1.f - 0x1p-24f;
                const float hs = .30f * (light_y - p.y);
                if (fabsf(p.x + hs * n_sh.x) > .58f * light_hx) j23 = 0x7fffffu - j23;
                v = (fabsf((p.z - light_z) + hs * n_sh.z) > .53f * light_hz) ? (kMaxU - v) : (v >= .5f ? v - .5f : v + .5f);
            }
            u = float((half << 23) | j23) * 0x1p-24f;
        } else {
            const Vec st = first.sobol ? Vec{primary_sobol(first, EmitterX), 0, primary_sobol(first, EmitterZ)}
                                       : first_light_r2(first);
            u = st.x; v = st.z;
        }
    } else {
        u = rng.next(); v = rng.next();
    }
}

// ---- Stage 2B-1: Pure Flat-Felt Depth-0 Fast Shading (9 B hits, ZERO eval_unocc_area_sp -> <=96r 31.25% SM occ!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 5)
void wf_shade_d0_fast_felt_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->fast_felt_d0_count;
    const std::uint32_t n = (raw_n < wf.fast_felt_d0_cap) ? raw_n : wf.fast_felt_d0_cap;
    if (n == 0u) return;

    const WavefrontRayPool& src = wf.pool[0];
    const bool use_stbn_arr = (fp.rt_amortize_mode > 0) && (fp.amort_qmc_cnt != nullptr);
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t oidx = tid; oidx < n; oidx += stride) {
        const std::uint32_t ridx = wf.fast_felt_d0_hits.ray_idx[oidx];
        const Vec org = {src.ox[ridx], src.oy[ridx], src.oz[ridx]};
        const Vec dir = {src.dx[ridx], src.dy[ridx], src.dz[ridx]};
        const float ht = wf.fast_felt_d0_hits.t[oidx];
        Hit hit{};
        hit.t = ht;
        hit.normal = {0.f, 1.f, 0.f};
        hit.mat = Felt;
        hit.id = static_cast<int>(wf.fast_felt_d0_hits.hit_id[oidx]);

        const std::uint32_t flg = src.flags[ridx];
        const std::uint32_t pix_ewm = src.pix_ewm[ridx];
        const std::uint32_t pi = pix_ewm & 0xffffffu;
        const std::uint32_t spack = src.sample_pack[ridx];
        const int s = static_cast<int>(spack & 0xffffu);
        const float inv_spp = 1.f / static_cast<float>(spack >> 16);
        const std::uint16_t stbn_f = use_stbn_arr ? src.stbn_frame[ridx] : fp.stbn_frame;
        const int py = static_cast<int>(pi / static_cast<std::uint32_t>(fp.w));
        const int px = static_cast<int>(pi - static_cast<std::uint32_t>(py * fp.w));
        const FirstSample first = wf_reconstruct_first_sample(fp, px, py, s, WfFlagOps::sobol(flg), stbn_f);
        Rng rng = {src.rng_s[ridx]};

        const Vec p = org + dir * ht;
        const Vec wo = -dir;
        const Vec geometric = {0.f, 1.f, 0.f};
        const float half_pixel = hi(.5f * fp.footprint, 0.f);
        const float footprint = half_pixel / hi(.20f, fabsf(wo.y));
        const Material m = material_flat_felt(p, footprint);
        const Vec n_sh = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, true) : geometric;
        const Vec next_origin = p + geometric * eps;
        const BrdfView view = prepare_brdf_view(m, n_sh, wo);
        const ShadePoint sp{p, n_sh, wo, geometric, next_origin};

        const bool is_direct = WfFlagOps::has_direct(flg) && is_direct_split_static_hit(
            Felt, true, geometric, p,
            fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
            fp.direct_timber_bevel != 0u, fp.direct_pockets_and_vert != 0u);
        const bool bnc_direct = is_direct && (fp.direct_include_floor != 0u);
        const bool continue_path = (1 < WfFlagOps::max_hits(flg));
        const Vec inv_v = {inv_spp, inv_spp, inv_spp};

        wf_d0_point_nee(fp, wf, hit, sp, m, view, first, rng, flg, inv_v, pi, is_direct);

        Vec direct_acc{};
        float next_area_scale = float(area_samples);
        bool unocc_felt_d0 = false;
        {
            bool certified_unoccluded = false;
            PenumbraHint ph{};
            if (fp.penumbra.cells) ph = lookup_penumbra_hint(fp.penumbra, px, py);
            if (ph.certified_cell && p.x >= ph.rx0 && p.x <= ph.rx1 && p.z >= ph.rz0 && p.z <= ph.rz1 &&
                ph.blocker_mask == 0 && ph.contact_mask == 0) {
                unocc_felt_d0 = true;
                if (fp.penumbra.mode != AnalyticMode::Penumbra) certified_unoccluded = true;
            }
            if (certified_unoccluded && fp.path_control.unocc_area_spp >= 2) {
                next_area_scale = 2.f;
                direct_acc = wf_eval_unocc_area_2_inline(sp, m, view, rng, continue_path, first, fp.path_control.analytic_area_cv);
            } else {
                float u, v;
                wf_sample_area_uv_d0(fp, first, rng, p, n_sh, false, u, v);
                const Vec q = {(2.f * u - 1.f) * light_hx, light_y, light_z + (2.f * v - 1.f) * light_hz};
                next_area_scale = 1.f;
                if (certified_unoccluded) {
                    direct_acc = direct_sample_sp_area_vis1<FeltPass::Full>(sp, q, m, view, continue_path, 1.f);
                } else {
                    wf_enqueue_area_one(wf, sp, q, m, view, inv_v, continue_path, 1.f, pi, is_direct);
                }
            }
        }
        if (direct_acc.x != 0.f || direct_acc.y != 0.f || direct_acc.z != 0.f) {
            wf_accum_hdr(fp.linear_hdr, fp.direct_hdr, pi, is_direct,
                         direct_acc.x * inv_spp, direct_acc.y * inv_spp, direct_acc.z * inv_spp);
        }
        if constexpr (glass_core_light_enabled) {
            if (!(is_direct && fp.direct_hdr != nullptr)) {
                wf_d0_glass_core_inline(wf, sp, m, view, inv_spp, pi, -1);
            }
        }
        wf_d0_bounce(fp, wf, hit, sp, m, view, first, rng, flg, pix_ewm, spack, stbn_f, use_stbn_arr, true, unocc_felt_d0, bnc_direct, next_area_scale);
    }
}

// ---- Stage 2B-2: Fast Depth-0 Static Fallback Shading (Timber/Cushion/Floor/Wall/Ceiling & uas>2 Felt; <=168r 0/0 spill!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 3)
void wf_shade_d0_fast_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->fast_d0_count;
    const std::uint32_t n = (raw_n < wf.fast_d0_cap) ? raw_n : wf.fast_d0_cap;
    if (n == 0u) return;

    const WavefrontRayPool& src = wf.pool[0];
    const bool use_stbn_arr = (fp.rt_amortize_mode > 0) && (fp.amort_qmc_cnt != nullptr);
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t oidx = tid; oidx < n; oidx += stride) {
        const std::uint32_t ridx = wf.fast_d0_hits.ray_idx[oidx];
        const Vec org = {src.ox[ridx], src.oy[ridx], src.oz[ridx]};
        const Vec dir = {src.dx[ridx], src.dy[ridx], src.dz[ridx]};
        const float ht = wf.fast_d0_hits.t[oidx];
        Hit hit{};
        hit.t = ht;
        hit.normal = {wf.fast_d0_hits.nx[oidx], wf.fast_d0_hits.ny[oidx], wf.fast_d0_hits.nz[oidx]};
        hit.mat = static_cast<Surface>(wf.fast_d0_hits.mat[oidx]);
        hit.id = static_cast<int>(wf.fast_d0_hits.hit_id[oidx]);

        const std::uint32_t flg = src.flags[ridx];
        const std::uint32_t pix_ewm = src.pix_ewm[ridx];
        const std::uint32_t pi = pix_ewm & 0xffffffu;
        const std::uint32_t spack = src.sample_pack[ridx];
        const int s = static_cast<int>(spack & 0xffffu);
        const float inv_spp = 1.f / static_cast<float>(spack >> 16);
        const std::uint16_t stbn_f = use_stbn_arr ? src.stbn_frame[ridx] : fp.stbn_frame;
        const int py = static_cast<int>(pi / static_cast<std::uint32_t>(fp.w));
        const int px = static_cast<int>(pi - static_cast<std::uint32_t>(py * fp.w));
        const FirstSample first = wf_reconstruct_first_sample(fp, px, py, s, WfFlagOps::sobol(flg), stbn_f);
        Rng rng = {src.rng_s[ridx]};

        const Vec p = org + dir * ht;
        const Vec wo = -dir;
        const float normal_cosine = dot(wo, hit.normal);
        const bool front = normal_cosine > 0.f;
        const Vec geometric = front ? hit.normal : -hit.normal;
        const float half_pixel = hi(.5f * fp.footprint, 0.f);
        const float footprint = half_pixel / hi(.20f, fabsf(normal_cosine));
        const Material m = material(hit, p, wf_const_balls(), 0.f, 2, footprint, 0.f);
        const Vec n_sh = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, front) : geometric;
        const Vec next_origin = p + geometric * eps;
        const BrdfView view = prepare_brdf_view(m, n_sh, wo);
        const ShadePoint sp{p, n_sh, wo, geometric, next_origin};

        const bool is_flat_felt = (hit.mat == Felt && front && hit.normal.y == 1.f && fabsf(p.y) < 4.f * eps);
        const bool is_direct = WfFlagOps::has_direct(flg) && is_direct_split_static_hit(
            hit.mat, front, geometric, p,
            fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
            fp.direct_timber_bevel != 0u, fp.direct_pockets_and_vert != 0u);
        const bool bnc_direct = is_direct && (fp.direct_include_floor != 0u);
        const bool continue_path = (1 < WfFlagOps::max_hits(flg));
        const Vec inv_v = {inv_spp, inv_spp, inv_spp};

        wf_d0_point_nee(fp, wf, hit, sp, m, view, first, rng, flg, inv_v, pi, is_direct);

        Vec direct_acc{};
        float next_area_scale = float(area_samples);
        bool unocc_felt_d0 = false;
        if (p.y < light_y) {
            bool certified_unoccluded = false, cushion_unocc = false;
            int timber_status = 0, floor_status = 0;
            float floor_qz_edge = 0.f;
            if (is_flat_felt && fabsf(p.y) <= .25f * eps) {
                PenumbraHint ph{};
                if (fp.penumbra.cells) ph = lookup_penumbra_hint(fp.penumbra, px, py);
                if (ph.certified_cell && p.x >= ph.rx0 && p.x <= ph.rx1 && p.z >= ph.rz0 && p.z <= ph.rz1 &&
                    ph.blocker_mask == 0 && ph.contact_mask == 0) {
                    unocc_felt_d0 = true;
                    if (fp.penumbra.mode != AnalyticMode::Penumbra) certified_unoccluded = true;
                }
            } else if (timber_top_cert_valid && hit.mat == Timber &&
                       hit.normal.y > 0.999f && geometric.y > 0.999f && fabsf(p.y - rail_top) < 1.e-4f) {
                timber_status = timber_top_lamp_status(p, next_origin, wf_const_balls(), 2);
            } else if (fp.path_control.unocc_cushion > 0 && cushion_lamp_cert_valid && hit.mat == CushionCloth) {
                cushion_unocc = cushion_lamp_unoccluded(p, next_origin, geometric, hit, wf_const_balls(), 2);
            } else if (fp.path_control.unocc_floor > 0 && floor_table_slab_cert_valid &&
                       hit.mat == Floor && hit.normal.y > 0.999f && geometric.y > 0.999f) {
                floor_status = floor_lamp_classify(next_origin, wf_const_balls(), 2, floor_qz_edge);
            }

            bool area_done = false;
            const int uas = fp.path_control.unocc_area_spp;
            const int aacv = fp.path_control.analytic_area_cv;
            auto run_unocc = [&](int want_n) {
                if (want_n == 2) {
                    next_area_scale = 2.f;
                    direct_acc = direct_acc + wf_eval_unocc_area_2_inline(sp, m, view, rng, continue_path, first, aacv);
                } else {
                    direct_acc = direct_acc + eval_unocc_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, want_n, aacv);
                }
                area_done = true;
            };
            if (certified_unoccluded && uas >= 2) {
                run_unocc(uas);
            } else if (timber_status == 1 && fp.path_control.unocc_timber > 0) {
                run_unocc(timber_unocc_area_samples(fp.path_control.unocc_timber, uas, p.z));
            } else if (timber_status == 2 && fp.path_control.unocc_timber >= 3) {
                const int sn = timber_screen_area_samples(fp.path_control.unocc_timber);
                direct_acc = direct_acc + eval_unocc_area_sp<FeltPass::Full, true>(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, sn, 0);
                area_done = true;
            } else if (cushion_unocc) {
                run_unocc((fp.path_control.unocc_cushion >= 2 || uas >= 4) ? 4 : 2);
            } else if (floor_status != 0) {
                if (floor_status == 1) { next_area_scale = 0.f; area_done = true; }
                else if (floor_status == 2) {
                    run_unocc((uas >= 4) ? 4 : 2);
                } else {
                    const int fn = (fp.path_control.unocc_floor >= 2) ? ((uas >= 4) ? 4 : 2) : 1;
                    direct_acc = direct_acc + eval_floor_clipped_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, floor_qz_edge, fn);
                    area_done = true;
                }
            } else if (fp.path_control.unocc_floor >= 2 && hit.mat == Floor &&
                       hit.normal.y > 0.999f && geometric.y > 0.999f) {
                next_area_scale = 2.f;
                const bool r2 = (first.sample != ~0u);
                std::uint32_t u24, v24;
                if (r2) {
                    rng.advance_pair();
                    if (first.sobol) {
                        u24 = static_cast<std::uint32_t>(primary_sobol(first, EmitterX) * 0x1p24f) & 0xffffffu;
                        v24 = static_cast<std::uint32_t>(primary_sobol(first, EmitterZ) * 0x1p24f) & 0xffffffu;
                    } else {
                        const std::uint32_t bu = first.stbn ? stbn_shift_u32(first, EmitterX) : hash32(first.key ^ 0xa4aba1c3u);
                        const std::uint32_t bv = first.stbn ? stbn_shift_u32(first, EmitterZ) : hash32(first.key ^ 0x392fe91bu);
                        u24 = (bu + 0xc13fa9a9u * first.sample) >> 8;
                        v24 = (bv + 0x91e10da5u * first.sample) >> 8;
                    }
                } else {
                    u24 = static_cast<std::uint32_t>(rng.next() * 0x1p24f) & 0xffffffu;
                    v24 = static_cast<std::uint32_t>(rng.next() * 0x1p24f) & 0xffffffu;
                }
                const std::uint32_t j23 = u24 >> 1;
                const std::uint32_t u0 = j23, u1 = (1u << 23) | (0x7fffffu - j23);
                const std::uint32_t v0 = v24, v1 = 0xffffffu - v24;
                const Vec q0 = {(2.f * (float(u0) * 0x1p-24f) - 1.f) * light_hx, light_y, light_z + (2.f * (float(v0) * 0x1p-24f) - 1.f) * light_hz};
                const Vec q1 = {(2.f * (float(u1) * 0x1p-24f) - 1.f) * light_hx, light_y, light_z + (2.f * (float(v1) * 0x1p-24f) - 1.f) * light_hz};
                wf_enqueue_area_one(wf, sp, q0, m, view, inv_v, continue_path, 2.f, pi, is_direct);
                wf_enqueue_area_one(wf, sp, q1, m, view, inv_v, continue_path, 2.f, pi, is_direct);
                area_done = true;
            }
            if (!area_done) {
                float u, v;
                wf_sample_area_uv_d0(fp, first, rng, p, n_sh, false, u, v);
                const Vec q = {(2.f * u - 1.f) * light_hx, light_y, light_z + (2.f * v - 1.f) * light_hz};
                next_area_scale = 1.f;
                if (certified_unoccluded || timber_status == 1) {
                    direct_acc = direct_acc + direct_sample_sp_area_vis1<FeltPass::Full>(sp, q, m, view, continue_path, 1.f);
                } else {
                    wf_enqueue_area_one(wf, sp, q, m, view, inv_v, continue_path, 1.f, pi, is_direct);
                }
            }
        }
        if (direct_acc.x != 0.f || direct_acc.y != 0.f || direct_acc.z != 0.f) {
            wf_accum_hdr(fp.linear_hdr, fp.direct_hdr, pi, is_direct,
                         direct_acc.x * inv_spp, direct_acc.y * inv_spp, direct_acc.z * inv_spp);
        }
        if constexpr (glass_core_light_enabled) {
            if (!(is_direct && fp.direct_hdr != nullptr)) {
                wf_d0_glass_core_inline(wf, sp, m, view, inv_spp, pi, -1);
            }
        }
        wf_d0_bounce(fp, wf, hit, sp, m, view, first, rng, flg, pix_ewm, spack, stbn_f, use_stbn_arr, is_flat_felt, unocc_felt_d0, bnc_direct, next_area_scale);
    }
}

// ---- Stage 2C: Coherent Depth-0 Felt Penumbra Shading (9 B PenHits, 0 B SMEM!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 3)
void wf_shade_d0_penumbra_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->pen_d0_count;
    const std::uint32_t n = (raw_n < wf.pen_d0_cap) ? raw_n : wf.pen_d0_cap;
    if (n == 0u) return;

    const WavefrontRayPool& src = wf.pool[0];
    const bool use_stbn_arr = (fp.rt_amortize_mode > 0) && (fp.amort_qmc_cnt != nullptr);
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t oidx = tid; oidx < n; oidx += stride) {
        const std::uint32_t ridx = wf.pen_d0_hits.ray_idx[oidx];
        const Vec org = {src.ox[ridx], src.oy[ridx], src.oz[ridx]};
        const Vec dir = {src.dx[ridx], src.dy[ridx], src.dz[ridx]};
        const float ht = wf.pen_d0_hits.t[oidx];
        Hit hit{};
        hit.t = ht;
        hit.normal = {0.f, 1.f, 0.f};
        hit.mat = Felt;
        hit.id = static_cast<int>(wf.pen_d0_hits.hit_id[oidx]);

        const std::uint32_t flg = src.flags[ridx];
        const std::uint32_t pix_ewm = src.pix_ewm[ridx];
        const std::uint32_t pi = pix_ewm & 0xffffffu;
        const std::uint32_t spack = src.sample_pack[ridx];
        const int s = static_cast<int>(spack & 0xffffu);
        const float inv_spp = 1.f / static_cast<float>(spack >> 16);
        const std::uint16_t stbn_f = use_stbn_arr ? src.stbn_frame[ridx] : fp.stbn_frame;
        const int py = static_cast<int>(pi / static_cast<std::uint32_t>(fp.w));
        const int px = static_cast<int>(pi - static_cast<std::uint32_t>(py * fp.w));
        const FirstSample first = wf_reconstruct_first_sample(fp, px, py, s, WfFlagOps::sobol(flg), stbn_f);
        Rng rng = {src.rng_s[ridx]};

        const Vec p = org + dir * ht;
        const Vec wo = -dir;
        const Vec geometric = {0.f, 1.f, 0.f};
        const float half_pixel = hi(.5f * fp.footprint, 0.f);
        const float footprint = half_pixel / hi(.20f, fabsf(wo.y));
        const Material m = material_flat_felt(p, footprint);
        const Vec n_sh = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, true) : geometric;
        const Vec next_origin = p + geometric * eps;
        const BrdfView view = prepare_brdf_view(m, n_sh, wo);
        const ShadePoint sp{p, n_sh, wo, geometric, next_origin};

        const bool is_direct = WfFlagOps::has_direct(flg) && is_direct_split_static_hit(
            Felt, true, geometric, p,
            fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
            fp.direct_timber_bevel != 0u, fp.direct_pockets_and_vert != 0u);
        const bool bnc_direct = is_direct && (fp.direct_include_floor != 0u);
        const bool continue_path = (1 < WfFlagOps::max_hits(flg));
        const Vec inv_v = {inv_spp, inv_spp, inv_spp};

        wf_d0_point_nee(fp, wf, hit, sp, m, view, first, rng, flg, inv_v, pi, is_direct);

        Vec direct_acc{};
        float next_area_scale = float(area_samples);
        bool unocc_felt_d0 = false;
        {
            PenumbraHint ph{};
            if (fp.penumbra.cells) ph = lookup_penumbra_hint(fp.penumbra, px, py);
            const AnalyticMode mode = fp.penumbra.mode;
            bool eligible = false, certified_unoccluded = false;
            std::uint32_t blocker_mask = 0xffffu;
            const bool in_cell = ph.certified_cell &&
                p.x >= ph.rx0 && p.x <= ph.rx1 && p.z >= ph.rz0 && p.z <= ph.rz1;
            if (in_cell) {
                if (ph.blocker_mask == 0 && ph.contact_mask == 0) {
                    unocc_felt_d0 = true;
                    if (mode == AnalyticMode::All && n_sh.y >= 0.7f) { eligible = true; blocker_mask = 0u; }
                    else if (mode != AnalyticMode::Penumbra) certified_unoccluded = true;
                } else if (mode != AnalyticMode::Off && n_sh.y >= 0.7f) {
                    if (ph.contact_mask == 0 || soft_contact_clear(next_origin, wf_const_balls().c, ph.contact_mask)) {
                        eligible = true; blocker_mask = ph.blocker_mask;
                    }
                }
            } else if (mode == AnalyticMode::All && n_sh.y >= 0.7f) {
                eligible = soft_eligible_relief(2, hit, p, geometric, n_sh, wf_const_balls().c);
            }

            bool area_done = false;
            const int uas = fp.path_control.unocc_area_spp;
            if (certified_unoccluded && uas >= 2) {
                if (uas <= 2) {
                    next_area_scale = 2.f;
                    direct_acc = direct_acc + wf_eval_unocc_area_2_inline(sp, m, view, rng, continue_path, first, fp.path_control.analytic_area_cv);
                } else {
                    direct_acc = direct_acc + eval_unocc_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, uas, fp.path_control.analytic_area_cv);
                }
                area_done = true;
            }
            if (!area_done) {
                float u, v;
                wf_sample_area_uv_d0(fp, first, rng, p, n_sh, eligible, u, v);
                const Vec q = {(2.f * u - 1.f) * light_hx, light_y, light_z + (2.f * v - 1.f) * light_hz};
                bool done_elig = false;
                if (eligible) {
                    if (fp.path_control.analytic_stratify != 0) {
                        constexpr float kMaxU = 1.f - 0x1p-24f;
                        const float u1 = (u >= .5f) ? (u - .5f) : (u + .5f);
                        const float v1 = kMaxU - v;
                        const Vec q1 = {(2.f * u1 - 1.f) * light_hx, light_y, light_z + (2.f * v1 - 1.f) * light_hz};
                        Vec c0, c1;
                        if (analytic_area_sample(p, n_sh, wo, q, m, view, wf_const_balls(), c0, continue_path, blocker_mask, 2.f) &&
                            analytic_area_sample(p, n_sh, wo, q1, m, view, wf_const_balls(), c1, continue_path, blocker_mask, 2.f)) {
                            next_area_scale = 2.f;
                            direct_acc = direct_acc + c0 + c1;
                            done_elig = true;
                        }
                    } else {
                        Vec contrib;
                        if (analytic_area_sample(p, n_sh, wo, q, m, view, wf_const_balls(), contrib, continue_path, blocker_mask, 1.f)) {
                            next_area_scale = 1.f;
                            direct_acc = direct_acc + contrib;
                            done_elig = true;
                        }
                    }
                }
                if (!done_elig) {
                    next_area_scale = 1.f;
                    if (certified_unoccluded) {
                        direct_acc = direct_acc + direct_sample_sp_area_vis1<FeltPass::Full>(sp, q, m, view, continue_path, 1.f);
                    } else {
                        wf_enqueue_area_one(wf, sp, q, m, view, inv_v, continue_path, 1.f, pi, is_direct);
                    }
                }
            }
        }
        if (direct_acc.x != 0.f || direct_acc.y != 0.f || direct_acc.z != 0.f) {
            wf_accum_hdr(fp.linear_hdr, fp.direct_hdr, pi, is_direct,
                         direct_acc.x * inv_spp, direct_acc.y * inv_spp, direct_acc.z * inv_spp);
        }
        if constexpr (glass_core_light_enabled) {
            if (!(is_direct && fp.direct_hdr != nullptr)) {
                wf_d0_glass_core_inline(wf, sp, m, view, inv_spp, pi, -1);
            }
        }
        wf_d0_bounce(fp, wf, hit, sp, m, view, first, rng, flg, pix_ewm, spack, stbn_f, use_stbn_arr, true, unocc_felt_d0, bnc_direct, next_area_scale);
    }
}

// ---- Stage 2D: Heavy Depth-0 Opaque Shading (Balls, Wake, Non-Owned Walls, Raw MC; 0 B SMEM, <=168r 0/0 spill!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 3)
void wf_shade_opaque_d0_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->opaque_hit_count;
    const std::uint32_t n = (raw_n < wf.opaque_cap) ? raw_n : wf.opaque_cap;
    if (n == 0u) return;

    const WavefrontRayPool& src = wf.pool[0];
    const SecondaryCausticView sec = active_sec_caustic();
    const bool use_stbn_arr = (fp.rt_amortize_mode > 0) && (fp.amort_qmc_cnt != nullptr);
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t oidx = tid; oidx < n; oidx += stride) {
        const std::uint32_t ridx = wf.opaque_hits.ray_idx[oidx];
        const Vec org = {src.ox[ridx], src.oy[ridx], src.oz[ridx]};
        const Vec dir = {src.dx[ridx], src.dy[ridx], src.dz[ridx]};
        const float ht = wf.opaque_hits.t[oidx];
        Hit hit{};
        hit.t = ht;
        hit.normal = {wf.opaque_hits.nx[oidx], wf.opaque_hits.ny[oidx], wf.opaque_hits.nz[oidx]};
        hit.mat = static_cast<Surface>(wf.opaque_hits.mat[oidx]);
        hit.id = static_cast<int>(wf.opaque_hits.hit_id[oidx]);

        const std::uint32_t flg = src.flags[ridx];
        const std::uint32_t pix_ewm = src.pix_ewm[ridx];
        const std::uint32_t pi = pix_ewm & 0xffffffu;
        const std::uint8_t ewm = static_cast<std::uint8_t>(pix_ewm >> 24);
        const std::uint32_t spack = src.sample_pack[ridx];
        const int s = static_cast<int>(spack & 0xffffu);
        const float inv_spp = 1.f / static_cast<float>(spack >> 16);
        const std::uint16_t stbn_f = use_stbn_arr ? src.stbn_frame[ridx] : fp.stbn_frame;
        const int py = static_cast<int>(pi / static_cast<std::uint32_t>(fp.w));
        const int px = static_cast<int>(pi - static_cast<std::uint32_t>(py * fp.w));
        const FirstSample first = wf_reconstruct_first_sample(fp, px, py, s, WfFlagOps::sobol(flg), stbn_f);
        Rng rng = {src.rng_s[ridx]};

        const Vec p = org + dir * ht;
        const Vec wo = -dir;
        const float normal_cosine = dot(wo, hit.normal);
        const bool front = normal_cosine > 0.f;
        const Vec geometric = front ? hit.normal : -hit.normal;
        const float half_pixel = hi(.5f * fp.footprint, 0.f);
        const float footprint = half_pixel / hi(.20f, fabsf(normal_cosine));
        const float ball_footprint = (hit.mat == Ball) ? lo(.30f, footprint / radius) : 0.f;
        const Material m = material(hit, p, wf_const_balls(), 0.f, 2, footprint, ball_footprint);
        const Vec n_sh = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, front) : geometric;
        const Vec next_origin = p + geometric * eps;
        const BrdfView view = prepare_brdf_view(m, n_sh, wo);
        const ShadePoint sp{p, n_sh, wo, geometric, next_origin};

        const bool is_flat_felt = (hit.mat == Felt && front && hit.normal.y == 1.f && fabsf(p.y) < 4.f * eps);
        const bool is_direct = WfFlagOps::has_direct(flg) && is_direct_split_static_hit(
            hit.mat, front, geometric, p,
            fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
            fp.direct_timber_bevel != 0u, fp.direct_pockets_and_vert != 0u);
        const bool bnc_direct = is_direct && (fp.direct_include_floor != 0u);
        const bool continue_path = (1 < WfFlagOps::max_hits(flg));
        const Vec inv_v = {inv_spp, inv_spp, inv_spp};

        wf_d0_point_nee(fp, wf, hit, sp, m, view, first, rng, flg, inv_v, pi, is_direct);

        Vec direct_acc{};
        float next_area_scale = float(area_samples);
        bool unocc_felt_d0 = false;
        if (p.y < light_y) {
            PenumbraHint ph{};
            if (fp.penumbra.cells) ph = lookup_penumbra_hint(fp.penumbra, px, py);
            const AnalyticMode mode = fp.penumbra.mode;
            bool eligible = false, certified_unoccluded = false, cushion_unocc = false;
            int timber_status = 0, floor_status = 0;
            float floor_qz_edge = 0.f;
            std::uint32_t blocker_mask = 0xffffu;
            if (hit.mat == Felt && hit.normal.y == 1.f &&
                geometric.x == 0.f && geometric.y == 1.f && geometric.z == 0.f && fabsf(p.y) <= .25f * eps) {
                const bool in_cell = ph.certified_cell &&
                    p.x >= ph.rx0 && p.x <= ph.rx1 && p.z >= ph.rz0 && p.z <= ph.rz1;
                if (in_cell) {
                    if (ph.blocker_mask == 0 && ph.contact_mask == 0) {
                        unocc_felt_d0 = true;
                        if (mode == AnalyticMode::All && n_sh.y >= 0.7f) { eligible = true; blocker_mask = 0u; }
                        else if (mode != AnalyticMode::Penumbra) certified_unoccluded = true;
                    } else if (mode != AnalyticMode::Off && n_sh.y >= 0.7f) {
                        if (ph.contact_mask == 0 || soft_contact_clear(next_origin, wf_const_balls().c, ph.contact_mask)) {
                            eligible = true; blocker_mask = ph.blocker_mask;
                        }
                    }
                } else if (mode == AnalyticMode::All && n_sh.y >= 0.7f) {
                    eligible = soft_eligible_relief(2, hit, p, geometric, n_sh, wf_const_balls().c);
                }
            } else if (timber_top_cert_valid && hit.mat == Timber &&
                       hit.normal.y > 0.999f && geometric.y > 0.999f && fabsf(p.y - rail_top) < 1.e-4f) {
                timber_status = timber_top_lamp_status(p, next_origin, wf_const_balls(), 2);
            } else if (fp.path_control.unocc_cushion > 0 && cushion_lamp_cert_valid && hit.mat == CushionCloth) {
                cushion_unocc = cushion_lamp_unoccluded(p, next_origin, geometric, hit, wf_const_balls(), 2);
            } else if (fp.path_control.unocc_floor > 0 && floor_table_slab_cert_valid &&
                       hit.mat == Floor && hit.normal.y > 0.999f && geometric.y > 0.999f) {
                floor_status = floor_lamp_classify(next_origin, wf_const_balls(), 2, floor_qz_edge);
            }

            bool area_done = false;
            const int uas = fp.path_control.unocc_area_spp;
            const int aacv = fp.path_control.analytic_area_cv;
            if (certified_unoccluded && uas >= 2) {
                direct_acc = direct_acc + eval_unocc_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, uas, aacv);
                area_done = true;
            } else if (timber_status == 1 && fp.path_control.unocc_timber > 0) {
                const int tn = timber_unocc_area_samples(fp.path_control.unocc_timber, uas, p.z);
                direct_acc = direct_acc + eval_unocc_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, tn, aacv);
                area_done = true;
            } else if (timber_status == 2 && fp.path_control.unocc_timber >= 3) {
                const int sn = timber_screen_area_samples(fp.path_control.unocc_timber);
                direct_acc = direct_acc + eval_unocc_area_sp<FeltPass::Full, true>(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, sn, 0);
                area_done = true;
            } else if (cushion_unocc) {
                const int cn = (fp.path_control.unocc_cushion >= 2 || uas >= 4) ? 4 : 2;
                direct_acc = direct_acc + eval_unocc_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, cn, aacv);
                area_done = true;
            } else if (floor_status != 0) {
                if (floor_status == 1) { next_area_scale = 0.f; area_done = true; }
                else if (floor_status == 2) {
                    const int fn = (uas >= 4) ? 4 : 2;
                    direct_acc = direct_acc + eval_unocc_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, fn, aacv);
                    area_done = true;
                } else {
                    const int fn = (fp.path_control.unocc_floor >= 2) ? ((uas >= 4) ? 4 : 2) : 1;
                    direct_acc = direct_acc + eval_floor_clipped_area_sp(sp, m, view, wf_const_balls(), 2, rng, continue_path, first, &next_area_scale, floor_qz_edge, fn);
                    area_done = true;
                }
            } else if (fp.path_control.unocc_floor >= 2 && hit.mat == Floor &&
                       hit.normal.y > 0.999f && geometric.y > 0.999f) {
                next_area_scale = 2.f;
                const bool r2 = (first.sample != ~0u);
                std::uint32_t u24, v24;
                if (r2) {
                    rng.advance_pair();
                    if (first.sobol) {
                        u24 = static_cast<std::uint32_t>(primary_sobol(first, EmitterX) * 0x1p24f) & 0xffffffu;
                        v24 = static_cast<std::uint32_t>(primary_sobol(first, EmitterZ) * 0x1p24f) & 0xffffffu;
                    } else {
                        const std::uint32_t bu = first.stbn ? stbn_shift_u32(first, EmitterX) : hash32(first.key ^ 0xa4aba1c3u);
                        const std::uint32_t bv = first.stbn ? stbn_shift_u32(first, EmitterZ) : hash32(first.key ^ 0x392fe91bu);
                        u24 = (bu + 0xc13fa9a9u * first.sample) >> 8;
                        v24 = (bv + 0x91e10da5u * first.sample) >> 8;
                    }
                } else {
                    u24 = static_cast<std::uint32_t>(rng.next() * 0x1p24f) & 0xffffffu;
                    v24 = static_cast<std::uint32_t>(rng.next() * 0x1p24f) & 0xffffffu;
                }
                const std::uint32_t j23 = u24 >> 1;
                const std::uint32_t u0 = j23, u1 = (1u << 23) | (0x7fffffu - j23);
                const std::uint32_t v0 = v24, v1 = 0xffffffu - v24;
                const Vec q0 = {(2.f * (float(u0) * 0x1p-24f) - 1.f) * light_hx, light_y, light_z + (2.f * (float(v0) * 0x1p-24f) - 1.f) * light_hz};
                const Vec q1 = {(2.f * (float(u1) * 0x1p-24f) - 1.f) * light_hx, light_y, light_z + (2.f * (float(v1) * 0x1p-24f) - 1.f) * light_hz};
                wf_enqueue_area_one(wf, sp, q0, m, view, inv_v, continue_path, 2.f, pi, is_direct);
                wf_enqueue_area_one(wf, sp, q1, m, view, inv_v, continue_path, 2.f, pi, is_direct);
                area_done = true;
            }
            if (!area_done) {
                float u, v;
                wf_sample_area_uv_d0(fp, first, rng, p, n_sh, eligible, u, v);
                const Vec q = {(2.f * u - 1.f) * light_hx, light_y, light_z + (2.f * v - 1.f) * light_hz};
                bool done_elig = false;
                if (eligible) {
                    if (fp.path_control.analytic_stratify != 0) {
                        constexpr float kMaxU = 1.f - 0x1p-24f;
                        const float u1 = (u >= .5f) ? (u - .5f) : (u + .5f);
                        const float v1 = kMaxU - v;
                        const Vec q1 = {(2.f * u1 - 1.f) * light_hx, light_y, light_z + (2.f * v1 - 1.f) * light_hz};
                        Vec c0, c1;
                        if (analytic_area_sample(p, n_sh, wo, q, m, view, wf_const_balls(), c0, continue_path, blocker_mask, 2.f) &&
                            analytic_area_sample(p, n_sh, wo, q1, m, view, wf_const_balls(), c1, continue_path, blocker_mask, 2.f)) {
                            next_area_scale = 2.f;
                            direct_acc = direct_acc + c0 + c1;
                            done_elig = true;
                        }
                    } else {
                        Vec contrib;
                        if (analytic_area_sample(p, n_sh, wo, q, m, view, wf_const_balls(), contrib, continue_path, blocker_mask, 1.f)) {
                            next_area_scale = 1.f;
                            direct_acc = direct_acc + contrib;
                            done_elig = true;
                        }
                    }
                }
                if (!done_elig) {
                    next_area_scale = 1.f;
                    if (certified_unoccluded || timber_status == 1) {
                        direct_acc = direct_acc + direct_sample_sp_area_vis1<FeltPass::Full>(sp, q, m, view, continue_path, 1.f);
                    } else {
                        wf_enqueue_area_one(wf, sp, q, m, view, inv_v, continue_path, 1.f, pi, is_direct);
                    }
                }
            }
        }
        if (direct_acc.x != 0.f || direct_acc.y != 0.f || direct_acc.z != 0.f) {
            wf_accum_hdr(fp.linear_hdr, fp.direct_hdr, pi, is_direct,
                         direct_acc.x * inv_spp, direct_acc.y * inv_spp, direct_acc.z * inv_spp);
        }

        // ---- 2. Physical 4-EdgeLamp Depth-0 NEE -> EdgeShadowQueue ----
        if constexpr (phys_edge_lights_enabled) {
            if (!WfFlagOps::skip_d0_led(flg)) {
                const bool floor_umbra = (fp.path_control.floor_led_umbra != 0u) &&
                    floor_led_umbra_rect_valid && next_origin.y >= room_min_y && next_origin.y < -0.5f &&
                    fabsf(next_origin.x) <= kFloorLedUmbraX && fabsf(next_origin.z) <= kFloorLedUmbraZ;
                if (!floor_umbra) {
                    const int ews = WfFlagOps::edge_wake_strat(flg);
                    const bool use_owen = (sec.owen_sobol != 0) && (first.sample != ~0u);
                    const std::uint32_t owen_base = use_owen
                        ? hash32(first.key ^ (static_cast<std::uint32_t>(first.px) * 0x27d4eb2du) ^
                                 (static_cast<std::uint32_t>(first.py) * 0x165667b1u) ^
                                 (static_cast<std::uint32_t>(first.frame) * 0x9e3779b9u))
                        : 0u;
                    if (ews == 3) {
                        float u_sel, u_s, u_phi;
                        if (use_owen) {
                            rng.advance_triple();
                            u_sel = primary_sobol_owen(first.sample, Lobe, owen_base ^ 0x51a7c31du);
                            u_s   = primary_sobol_owen(first.sample, EmitterX, owen_base ^ 0x85ebca6bu);
                            u_phi = primary_sobol_owen(first.sample, EmitterZ, owen_base ^ 0xc2b2ae35u);
                        } else {
                            u_sel = rng.next(); u_s = rng.next(); u_phi = rng.next();
                        }
                        const float wp0 = eval_edge_lamp_weight_p(p, 0), wp1 = eval_edge_lamp_weight_p(p, 1);
                        const float wp2 = eval_edge_lamp_weight_p(p, 2), wp3 = eval_edge_lamp_weight_p(p, 3);
                        const float sum_p = wp0 + wp1 + wp2 + wp3;
                        if (sum_p > 0.f) {
                            const bool nw = (fp.path_control.edge_bounce_pn != 0u) || (hit.mat == Ball);
                            float w0 = wp0, w1 = wp1, w2 = wp2, w3 = wp3, sum_w = sum_p;
                            if (nw) {
                                w0 = (wp0 > 0.f) ? (wp0 * eval_edge_lamp_normal_factor(p, n_sh, 0)) : 0.f;
                                w1 = (wp1 > 0.f) ? (wp1 * eval_edge_lamp_normal_factor(p, n_sh, 1)) : 0.f;
                                w2 = (wp2 > 0.f) ? (wp2 * eval_edge_lamp_normal_factor(p, n_sh, 2)) : 0.f;
                                w3 = (wp3 > 0.f) ? (wp3 * eval_edge_lamp_normal_factor(p, n_sh, 3)) : 0.f;
                                sum_w = w0 + w1 + w2 + w3;
                            }
                            if (sum_w > 0.f) {
                                const float tgt = u_sel * sum_w;
                                int chosen = -1; float wc = 0.f, wpc = 0.f, acc = 0.f;
                                if (w0 > 0.f) { chosen = 0; wc = w0; wpc = wp0; acc += w0; }
                                if (w1 > 0.f && !(chosen >= 0 && tgt < acc)) { chosen = 1; wc = w1; wpc = wp1; acc += w1; }
                                if (w2 > 0.f && !(chosen >= 0 && tgt < acc)) { chosen = 2; wc = w2; wpc = wp2; acc += w2; }
                                if (w3 > 0.f && !(chosen >= 0 && tgt < acc)) { chosen = 3; wc = w3; wpc = wp3; acc += w3; }
                                if (chosen >= 0 && wc > 0.f) {
                                    const float mis_s = nw ? (wpc / sum_p) : -1.f;
                                    wf_enqueue_edge_lamp_one(wf, chosen, sp, m, view, inv_v, u_s, u_phi,
                                                             wc / sum_w, continue_path, mis_s, pi, is_direct);
                                }
                            }
                        }
                    } else {
                        PathControl tmp_pc{};
                        tmp_pc.edge_wake_strat = static_cast<std::uint8_t>(ews);
                        tmp_pc.edge_wake_mask = ewm;
                        for (int li = 0; li < 4; ++li) {
                            float u_s, u_phi;
                            if (use_owen) {
                                rng.advance_pair();
                                const std::uint32_t s_i = owen_base ^ (0x85ebca6bu * static_cast<std::uint32_t>(li + 1));
                                u_s = primary_sobol_owen(first.sample, EmitterX, s_i);
                                u_phi = primary_sobol_owen(first.sample, EmitterZ, s_i ^ 0xc2b2ae35u);
                            } else {
                                u_s = rng.next(); u_phi = rng.next();
                            }
                            const Vec e0 = (li==0)?Vec{rail_x,edge_light_y,-edge_line_half_z}:
                                           (li==1)?Vec{-rail_x,edge_light_y,-edge_line_half_z}:
                                           (li==2)?Vec{-edge_line_half_x,edge_light_y,rail_z}:
                                                  Vec{-edge_line_half_x,edge_light_y,-rail_z};
                            const Vec e1 = (li==0)?Vec{rail_x,edge_light_y,edge_line_half_z}:
                                           (li==1)?Vec{-rail_x,edge_light_y,edge_line_half_z}:
                                           (li==2)?Vec{edge_line_half_x,edge_light_y,rail_z}:
                                                  Vec{edge_line_half_x,edge_light_y,-rail_z};
                            if (hi(dot(n_sh, e0 - p), dot(n_sh, e1 - p)) + edge_lamp_r <= 0.f ||
                                hi(dot(geometric, e0 - p), dot(geometric, e1 - p)) + edge_lamp_r < 0.f)
                                continue;
                            const WfEdgeLampPrep ep = wf_prep_edge_lamp(li, p);
                            if (!ep.valid) continue;
                            const int n_s = edge_lamp_d0_samples(tmp_pc, li);
                            if (n_s <= 1) {
                                wf_enqueue_edge_lamp_prepared(wf, li, ep, sp, m, view, inv_v, u_s, u_phi, 1.f, continue_path, -1.f, pi, is_direct);
                            } else {
                                const float inv_n = 1.f / float(n_s);
                                for (int k = 0; k < n_s; ++k) {
                                    const float uk = (float(k) + u_s) * inv_n;
                                    const float vk = (k & 1) ? (1.f - u_phi) : u_phi;
                                    wf_enqueue_edge_lamp_prepared(wf, li, ep, sp, m, view, inv_v, uk, vk, float(n_s), continue_path, -1.f, pi, is_direct);
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- 3. S3 Glass-Core Direct Point Light ----
        if constexpr (glass_core_light_enabled) {
            if (!(is_direct && fp.direct_hdr != nullptr)) {
                wf_d0_glass_core_inline(wf, sp, m, view, inv_spp, pi, (hit.mat == Ball) ? hit.id : -1);
            }
        }

        wf_d0_bounce(fp, wf, hit, sp, m, view, first, rng, flg, pix_ewm, spack, stbn_f, use_stbn_arr,
                     is_flat_felt, unocc_felt_d0, bnc_direct, next_area_scale);
    }
}

// ---- Stage 2E: Depth>=1 Opaque Bounce Shading (0 B SMEM, <=128r 0/0 spill -> 25% SM occupancy!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void wf_shade_opaque_bnc_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf, int cur_buf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->opaque_hit_count;
    const std::uint32_t n = (raw_n < wf.opaque_cap) ? raw_n : wf.opaque_cap;
    if (n == 0u) return;

    const WavefrontRayPool& src = wf.pool[cur_buf];
    const int next_buf = cur_buf ^ 1;
    const SecondaryCausticView sec = active_sec_caustic();
    const bool caustic_suppress = (fp.path_control.caustic_suppress != 0u);
    const bool bounce_stbn_en = (fp.path_control.bounce_stbn != 0u);
    const bool edge_bounce_pn = (fp.path_control.edge_bounce_pn != 0u);
    const bool use_stbn_arr = (fp.rt_amortize_mode > 0) && (fp.amort_qmc_cnt != nullptr);
    const float pt_vis1_min_y = hi(wf_const_balls().box.b.y, room_interior_max_y) + .001f;
    const float half_pixel_bnc = hi(.5f * fp.footprint, .0015f);
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t oidx = tid; oidx < n; oidx += stride) {
        const std::uint32_t ridx = wf.opaque_hits.ray_idx[oidx];
        const Vec org = {src.ox[ridx], src.oy[ridx], src.oz[ridx]};
        const Vec dir = {src.dx[ridx], src.dy[ridx], src.dz[ridx]};
        const float ht = wf.opaque_hits.t[oidx];
        Hit hit{};
        hit.t = ht;
        hit.normal = {wf.opaque_hits.nx[oidx], wf.opaque_hits.ny[oidx], wf.opaque_hits.nz[oidx]};
        hit.mat = static_cast<Surface>(wf.opaque_hits.mat[oidx]);
        hit.id = static_cast<int>(wf.opaque_hits.hit_id[oidx]);

        const std::uint32_t flg = src.flags[ridx];
        const int depth = WfFlagOps::depth(flg);
        const int max_hits = WfFlagOps::max_hits(flg);
        const std::uint32_t cs = WfFlagOps::caustic_state(flg);
        const bool has_glass_first = WfFlagOps::has_glass_first(flg);
        const bool primary_ball = WfFlagOps::primary_ball(flg);
        const std::uint32_t pix_ewm = src.pix_ewm[ridx];
        const std::uint32_t pix = pix_ewm & 0xffffffu;
        const std::uint32_t spack = src.sample_pack[ridx];
        const float inv_spp = 1.f / static_cast<float>(spack >> 16);
        const std::uint16_t stbn_f = use_stbn_arr ? src.stbn_frame[ridx] : fp.stbn_frame;

        Vec beta = {src.br[ridx], src.bg[ridx], src.bb[ridx]};
        const float eta_scale = src.eta[ridx];
        Rng rng = {src.rng_s[ridx]};

        const Vec p = org + dir * ht;
        const Vec wo = -dir;
        const float normal_cosine = dot(wo, hit.normal);
        const bool front = normal_cosine > 0.f;
        const Vec geometric = front ? hit.normal : -hit.normal;
        const float footprint = half_pixel_bnc / hi(.20f, fabsf(normal_cosine));
        const float ball_footprint = (hit.mat == Ball) ? lo(.30f, footprint / radius) : 0.f;

        const bool is_flat_felt = (hit.mat == Felt && front && hit.normal.y == 1.f && fabsf(p.y) < 4.f * eps);
        Material m;
        Vec n_sh;
        if (hit.mat == Ceiling && 965.f * footprint >= acg_scene_detail::pi) {
            m = varnish(Vec{.67f, .65f, .594f} * .99f, .83f);
            n_sh = geometric;
        } else if (hit.mat == Wall && p.y > .142f && 1245.f * footprint >= acg_scene_detail::pi) {
            m = varnish(Vec{.32f, .364f, .351f} * .99f, .74f);
            n_sh = geometric;
        } else if (is_flat_felt) {
            m = material_flat_felt(p, footprint);
            n_sh = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, true) : geometric;
        } else {
            m = material(hit, p, wf_const_balls(), 0.f, 2, footprint, ball_footprint);
            n_sh = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, front) : geometric;
        }

        const Vec beta_inv = beta * inv_spp;
        Vec direct_acc{};

        if (ACG_UNLIKELY(sec.secondary_mode >= 1 && sec.map_rgb != nullptr && is_flat_felt)) {
            const Vec E_c = sample_felt_caustic_map_irrad(sec.map_rgb, p);
            direct_acc = direct_acc + beta_inv * (E_c * m.diffuse * (grey(1.f) - m.f0) * (1.f / acg_scene_detail::pi));
        }

        const bool suppress_cond = (sec.secondary_mode >= 2 && sec.map_rgb != nullptr && caustic_suppress &&
            cs == 1u && hit.mat == Ball && peak(m.diffuse) == 0.f);
        const bool continue_path = (depth + 1 < max_hits);
        const Vec next_origin = p + geometric * eps;
        const BrdfView view = prepare_brdf_view(m, n_sh, wo);
        const ShadePoint sp{p, n_sh, wo, geometric, next_origin};

        FirstSample bounce_fs{};
        const bool prev_delta = WfFlagOps::delta(flg);
        const bool use_bounce_stbn = bounce_stbn_en &&
            (depth == 1 || (has_glass_first && depth == 2 && prev_delta)) &&
            (fp.stbn != 0u) && (fp.random_light == 0u);
        const bool use_owen_d2 = (sec.owen_sobol != 0) && has_glass_first && (depth == 2) && (fp.random_light == 0u);
        if (use_bounce_stbn || use_owen_d2) {
            const int py = static_cast<int>(pix / static_cast<std::uint32_t>(fp.w));
            const int px = static_cast<int>(pix - static_cast<std::uint32_t>(py * fp.w));
            bounce_fs = wf_reconstruct_first_sample(fp, px, py, static_cast<int>(spack & 0xffffu),
                                                    WfFlagOps::sobol(flg), stbn_f);
        }

        float next_area_scale = float(area_samples);
        constexpr Vec I_pt = {.36f, .326f, .304f};
        if (ACG_UNLIKELY(suppress_cond)) {
            wf_enqueue_point_one(wf, sp, I_pt, m, view, beta_inv, pix, false);
        } else {
            const int ind_nee = WfFlagOps::indirect_nee(flg);
            if (ind_nee >= 2) {
                if (p.y >= light_y) {
                    next_area_scale = 0.f;
                    bool pt_vis1_ok = false;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
                    if constexpr (room_decomp_valid && point_light_position.y > light_y) {
                        pt_vis1_ok = (next_origin.y >= light_y) &&
                                     (next_origin.y > pt_vis1_min_y) &&
                                     (point_light_position.y > pt_vis1_min_y) &&
                                     inside_room_point(next_origin) &&
                                     inside_room_point_inset(point_light_position, .001f);
                    }
#endif
                    if (pt_vis1_ok) {
                        direct_acc = direct_acc + beta_inv * direct_sample_sp_pt_vis1_leaf(sp, m, view);
                    } else {
                        wf_enqueue_point_one(wf, sp, I_pt, m, view, beta_inv, pix, false);
                    }
                } else {
                    float p_area = .80f;
                    bool force_area = false, only_pt = false, neither = false;
                    if (WfFlagOps::flux_nee(flg)) {
                        const Vec d_pt = point_light_position - p;
                        const float nd_pt = dot(n_sh, d_pt);
                        bool pt_valid = (nd_pt > 0.f && dot(geometric, d_pt) >= 0.f) &&
                            !occluded_by_lamp_fast(next_origin, point_light_position);
                        bool area_valid = false;
                        const float e_area = area_light_irradiance_proxy(sp, area_valid);
                        if (!pt_valid) {
                            if (!area_valid) { neither = true; next_area_scale = 0.f; }
                            else { p_area = 1.f; force_area = true; }
                        } else if (!area_valid) {
                            only_pt = true; next_area_scale = 0.f;
                        } else {
                            constexpr float I_luma = 0.2126f * .36f + 0.7152f * .326f + 0.0722f * .304f;
                            const float d2_pt = hi(dot(d_pt, d_pt), 1.e-6f);
                            const float e_pt = I_luma * nd_pt * rsqrtf(d2_pt) / d2_pt;
                            p_area = clamp(e_area / hi(e_area + e_pt, 1.e-30f), .15f, .90f);
                        }
                    }
                    if (!neither) {
                        if (only_pt) {
                            wf_enqueue_point_one(wf, sp, I_pt, m, view, beta_inv, pix, false);
                        } else {
                            next_area_scale = p_area;
                            bool choose_area = force_area;
                            if (!force_area) {
                                float u_sel;
                                if (use_bounce_stbn) { rng.advance(); u_sel = bounce_stbn_sample(bounce_fs, StbnIndLightSel); }
                                else u_sel = rng.next();
                                choose_area = (u_sel < p_area);
                            }
                            if (choose_area) {
                                float u, v;
                                if (use_bounce_stbn) {
                                    rng.advance_pair();
                                    const Vec q2 = bounce_light_r2(bounce_fs);
                                    u = q2.x; v = q2.z;
                                } else {
                                    u = rng.next(); v = rng.next();
                                }
                                const Vec q = {(2.f * u - 1.f) * light_hx, light_y, light_z + (2.f * v - 1.f) * light_hz};
                                wf_enqueue_area_one(wf, sp, q, m, view, beta_inv, continue_path, p_area, pix, false);
                            } else {
                                wf_enqueue_point_one(wf, sp, I_pt * (1.f / (1.f - p_area)), m, view, beta_inv, pix, false);
                            }
                        }
                    }
                }
            } else {
                if (!occluded_by_lamp_fast(next_origin, point_light_position))
                    wf_enqueue_point_one(wf, sp, I_pt, m, view, beta_inv, pix, false);
                if (p.y < light_y) {
                    next_area_scale = 1.f;
                    const float u = rng.next(), v = rng.next();
                    const Vec q = {(2.f * u - 1.f) * light_hx, light_y, light_z + (2.f * v - 1.f) * light_hz};
                    wf_enqueue_area_one(wf, sp, q, m, view, beta_inv, continue_path, 1.f, pix, false);
                } else {
                    next_area_scale = 0.f;
                }
            }

            if constexpr (phys_edge_lights_enabled) {
                const bool floor_umbra = (fp.path_control.floor_led_umbra != 0u) &&
                    floor_led_umbra_rect_valid && next_origin.y >= room_min_y && next_origin.y < -0.5f &&
                    fabsf(next_origin.x) <= kFloorLedUmbraX && fabsf(next_origin.z) <= kFloorLedUmbraZ;
                if (!floor_umbra) {
                    float u_sel, u_s, u_phi;
                    if ((use_bounce_stbn || use_owen_d2) && (sec.owen_sobol != 0) && (bounce_fs.sample != ~0u)) {
                        rng.advance_triple();
                        const std::uint32_t owen_led = hash32(bounce_fs.key ^
                            (static_cast<std::uint32_t>(bounce_fs.px) * 0x27d4eb2du) ^
                            (static_cast<std::uint32_t>(bounce_fs.py) * 0x165667b1u) ^
                            (static_cast<std::uint32_t>(bounce_fs.frame) * 0x9e3779b9u) ^
                            (static_cast<std::uint32_t>(depth) * 0x85ebca6bu) ^ 0x3c6ef372u);
                        u_sel = primary_sobol_owen(bounce_fs.sample, Lobe, owen_led);
                        u_s   = primary_sobol_owen(bounce_fs.sample, EmitterX, owen_led ^ 0x9e3779b9u);
                        u_phi = primary_sobol_owen(bounce_fs.sample, EmitterZ, owen_led ^ 0xc2b2ae35u);
                    } else {
                        u_sel = rng.next(); u_s = rng.next(); u_phi = rng.next();
                    }
                    const float wp0 = eval_edge_lamp_weight_p(p, 0), wp1 = eval_edge_lamp_weight_p(p, 1);
                    const float wp2 = eval_edge_lamp_weight_p(p, 2), wp3 = eval_edge_lamp_weight_p(p, 3);
                    const float sum_p = wp0 + wp1 + wp2 + wp3;
                    if (sum_p > 0.f) {
                        const bool nw = edge_bounce_pn || (has_glass_first && depth == 2);
                        float w0 = wp0, w1 = wp1, w2 = wp2, w3 = wp3, sum_w = sum_p;
                        if (nw) {
                            w0 = (wp0 > 0.f) ? (wp0 * eval_edge_lamp_normal_factor(p, n_sh, 0)) : 0.f;
                            w1 = (wp1 > 0.f) ? (wp1 * eval_edge_lamp_normal_factor(p, n_sh, 1)) : 0.f;
                            w2 = (wp2 > 0.f) ? (wp2 * eval_edge_lamp_normal_factor(p, n_sh, 2)) : 0.f;
                            w3 = (wp3 > 0.f) ? (wp3 * eval_edge_lamp_normal_factor(p, n_sh, 3)) : 0.f;
                            sum_w = w0 + w1 + w2 + w3;
                        }
                        if (sum_w > 0.f) {
                            const float tgt = u_sel * sum_w;
                            int chosen = -1; float wc = 0.f, wpc = 0.f, acc = 0.f;
                            if (w0 > 0.f) { chosen = 0; wc = w0; wpc = wp0; acc += w0; }
                            if (w1 > 0.f && !(chosen >= 0 && tgt < acc)) { chosen = 1; wc = w1; wpc = wp1; acc += w1; }
                            if (w2 > 0.f && !(chosen >= 0 && tgt < acc)) { chosen = 2; wc = w2; wpc = wp2; acc += w2; }
                            if (w3 > 0.f && !(chosen >= 0 && tgt < acc)) { chosen = 3; wc = w3; wpc = wp3; acc += w3; }
                            if (chosen >= 0 && wc > 0.f) {
                                const float mis_s = nw ? (wpc / sum_p) : -1.f;
                                wf_enqueue_edge_lamp_one(wf, chosen, sp, m, view, beta_inv, u_s, u_phi,
                                                         wc / sum_w, continue_path, mis_s, pix, false);
                            }
                        }
                    }
                }
            }
        }

        if constexpr (glass_core_light_enabled) {
            wf_bnc_glass_core_nee_inline(wf, sp, m, beta_inv, pix, (hit.mat == Ball) ? hit.id : -1);
        }

        if (direct_acc.x != 0.f || direct_acc.y != 0.f || direct_acc.z != 0.f) {
            wf_accum_hdr(fp.linear_hdr, fp.direct_hdr, pix, false, direct_acc.x, direct_acc.y, direct_acc.z);
        }

        if (!continue_path) continue;

        const int rr_start = WfFlagOps::rr_start(flg);
        const int medium = WfFlagOps::medium(flg);
        if (rr_start < 3 && depth >= rr_start && depth < 3 && medium < 0) {
            const bool skip_rr = (depth == 1) && (fp.path_control.rr_mode == 2 || (fp.path_control.rr_mode >= 1 && primary_ball));
            if (!skip_rr) {
                const float fx = clamp(1.f - view.cosine, 0.f, 1.f), fx2 = fx * fx, f5 = fx2 * fx2 * fx;
                const float refl = lo(1.f, peak(m.diffuse) + peak(m.f0) * (1.f - f5) + f5);
                const float q = rr_survival_bounce(fp.path_control.rr_mode, depth, peak(beta) * refl * eta_scale, primary_ball);
                float u_rr;
                if (use_bounce_stbn) { rng.advance(); u_rr = bounce_stbn_sample(bounce_fs, StbnIndRR); }
                else u_rr = rng.next();
                if (u_rr >= q) continue;
                beta = beta * (1.f / q);
            }
        }

        float dir_c, dir_u, dir_v;
        if (use_bounce_stbn) {
            rng.advance_triple();
            dir_c = bounce_stbn_sample(bounce_fs, StbnIndLobe);
            const Vec uv = bounce_dir_r2(bounce_fs);
            dir_u = uv.x; dir_v = uv.z;
        } else if (use_owen_d2) {
            rng.advance_triple();
            const std::uint32_t oseed = hash32(bounce_fs.key ^
                (static_cast<std::uint32_t>(bounce_fs.px) * 0x27d4eb2du) ^
                (static_cast<std::uint32_t>(bounce_fs.py) * 0x165667b1u) ^
                (static_cast<std::uint32_t>(bounce_fs.frame) * 0x9e3779b9u) ^ 0x7f4a7c15u);
            dir_c = primary_sobol_owen(bounce_fs.sample, Lobe, oseed);
            dir_u = primary_sobol_owen(bounce_fs.sample, DirectionU, oseed);
            dir_v = primary_sobol_owen(bounce_fs.sample, DirectionV, oseed);
        } else {
            dir_c = rng.next(); dir_u = rng.next(); dir_v = rng.next();
        }

        const Vec wi = sample_direction_uv_sp(sp, m.rough, view.specular_probability, dir_c, dir_u, dir_v);
        const float c_cos = dot(n_sh, wi);
        if (c_cos <= 0.f || dot(wi, geometric) <= 0.f) continue;
        const BrdfEval ev = brdf_eval_sp<true>(m, sp, wi, c_cos, view);
        if (ev.pdf <= 0.f) continue;
        beta = beta * ev.f * (c_cos / ev.pdf);

        {
            float q = 0.f;
            if (rr_depth3_eval(fp.path_control.glass_split, depth, false, peak(beta) * eta_scale, q)) {
                if (rng.next() >= q) continue;
                beta = beta * (1.f / q);
            }
        }

        const std::uint32_t next_cs = suppress_cond ? 3u : ((sec.secondary_mode >= 1 && is_flat_felt) ? 1u : 0u);
        const std::uint32_t next_flg = WfFlagOps::pack(
            depth + 1, max_hits, medium, false, next_cs,
            WfFlagOps::primary_felt(flg), primary_ball, has_glass_first,
            WfFlagOps::has_direct(flg), false, WfFlagOps::sobol(flg),
            WfFlagOps::skip_d0_led(flg), rr_start, WfFlagOps::edge_wake_strat(flg),
            WfFlagOps::indirect_nee(flg), WfFlagOps::flux_nee(flg),
            WfFlagOps::primary_nee_ge2(flg), WfFlagOps::unocc_cell(flg));
        wf_enqueue_ray<false>(wf, next_buf, next_origin, wi, beta, eta_scale, p, ev.pdf, next_area_scale,
                              rng.s, pix_ewm, spack, next_flg, stbn_f, use_stbn_arr);
    }
}

// ---- Stage 3A: Pure Physical EdgeLamp Shadow Kernel (0 B SMEM, <=96r -> 31.25% SM Occupancy!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 5)
void wf_shadow_edge_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->edge_shadow_count;
    const std::uint32_t n = (raw_n < wf.edge_shadow_cap) ? raw_n : wf.edge_shadow_cap;
    if (n == 0u) return;

    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t idx = tid; idx < n; idx += stride) {
        const Vec org = {wf.edge_shadows.ox[idx], wf.edge_shadows.oy[idx], wf.edge_shadows.oz[idx]};
        const Vec q   = {wf.edge_shadows.qx[idx], wf.edge_shadows.qy[idx], wf.edge_shadows.qz[idx]};
        const std::uint32_t psf = wf.edge_shadows.pix_sf[idx];
        const std::uint32_t sf = psf >> 24;
        const int lamp_id = static_cast<int>((sf >> 3) & 0x1fu);
        if (lamp_id >= 4) continue;
        const float vis = visibility_to_edge_lamp_inline(org, q, wf_const_balls(), 2, lamp_id);
        if (vis > 0.f) {
            const float r = wf.edge_shadows.rr[idx] * vis;
            const float g = wf.edge_shadows.rg[idx] * vis;
            const float b = wf.edge_shadows.rb[idx] * vis;
            wf_accum_hdr(fp.linear_hdr, fp.direct_hdr, psf & 0xffffffu, (sf & 1u) != 0u, r, g, b);
        }
    }
}

__device__ __noinline__ float wf_ovh_non_area_vis_cold(
    Vec org, std::uint32_t kind, std::uint32_t sf, Vec q) {
    using namespace acg_scene_detail;
    if (kind == kShadowKindPoint) {
        return visibility_to_light(org, point_light_position, wf_const_balls(), 2, -1);
    }
    if constexpr (glass_core_light_enabled) {
        if (kind == kShadowKindGlassCore) {
            const std::uint32_t aux = (sf >> 3) & 0x1fu;
            return glass_core_point_visibility(org, wf_const_balls(), 2, q, static_cast<int>(aux) - 1);
        }
    }
    return 0.f;
}

// ---- Stage 3B: Pure Overhead Shadow Kernel (0 B SMEM, outlined Point/Core -> <=96r, 31.25% SM occ!) ----
__global__ ACG_LAUNCH_BOUNDS(128, 5)
void wf_shadow_overhead_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp, WavefrontDeviceView wf) {
    using namespace acg_scene_detail;
    const std::uint32_t raw_n = wf.counters->ovh_shadow_count;
    const std::uint32_t n = (raw_n < wf.ovh_shadow_cap) ? raw_n : wf.ovh_shadow_cap;
    if (n == 0u) return;

    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t idx = tid; idx < n; idx += stride) {
        const Vec org = {wf.ovh_shadows.ox[idx], wf.ovh_shadows.oy[idx], wf.ovh_shadows.oz[idx]};
        const std::uint32_t psf = wf.ovh_shadows.pix_sf[idx];
        const std::uint32_t sf = psf >> 24;
        const std::uint32_t kind = (sf >> 1) & 3u;
        float vis = 0.f;
        if (kind == kShadowKindArea) {
            const Vec q = {wf.ovh_shadows.qx[idx], light_y, wf.ovh_shadows.qz[idx]};
            vis = visibility_to_area_light(org, q, wf_const_balls());
        } else {
            Vec q{};
            if constexpr (glass_core_light_enabled) {
                if (kind == kShadowKindGlassCore) {
                    q = {wf.ovh_shadows.qx[idx], wf.ovh_shadows.qy[idx], wf.ovh_shadows.qz[idx]};
                }
            }
            vis = wf_ovh_non_area_vis_cold(org, kind, sf, q);
        }
        if (vis > 0.f) {
            const float r = wf.ovh_shadows.rr[idx] * vis;
            const float g = wf.ovh_shadows.rg[idx] * vis;
            const float b = wf.ovh_shadows.rb[idx] * vis;
            wf_accum_hdr(fp.linear_hdr, fp.direct_hdr, psf & 0xffffffu, (sf & 1u) != 0u, r, g, b);
        }
    }
}

// ---- Stage 4 (optional): Post-CV Non-Negativity Clamp (matches finalize_hot_samples_cv) ----
__global__ ACG_LAUNCH_BOUNDS(256, 4)
void wf_finalize_clamp_kernel(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= fp.count || !fp.linear_hdr) return;
    float* const lin = fp.linear_hdr + 3u * i;
    if (fp.rt_amortize_mode > 0 && lin[0] < -0.5f) return; // amort skip sentinel (-1.f)
    float* direct_out = nullptr;
    if (fp.direct_hdr && fp.gbuf) {
        const acg_svgf::GBufferPixel& gb = fp.gbuf[i];
        if (acg_scene_detail::is_direct_split_static_mesh_id(
                gb.mesh_id, gb.ny, fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
                fp.direct_timber_bevel != 0u, fp.direct_pockets_and_vert != 0u)) {
            direct_out = fp.direct_hdr + 3u * i;
        }
    }
    if (direct_out) {
        auto clamp_pair = [](float& d, float& l) {
            if (d < 0.f) { l = fmaxf(0.f, l + d); d = 0.f; }
            else if (l < 0.f) { d = fmaxf(0.f, d + l); l = 0.f; }
        };
        float dd0 = direct_out[0], dd1 = direct_out[1], dd2 = direct_out[2];
        float in0 = lin[0], in1 = lin[1], in2 = lin[2];
        clamp_pair(dd0, in0);
        clamp_pair(dd1, in1);
        clamp_pair(dd2, in2);
        direct_out[0] = dd0; direct_out[1] = dd1; direct_out[2] = dd2;
        lin[0] = in0; lin[1] = in1; lin[2] = in2;
    } else {
        lin[0] = fmaxf(0.f, lin[0]);
        lin[1] = fmaxf(0.f, lin[1]);
        lin[2] = fmaxf(0.f, lin[2]);
    }
}

struct WavefrontStageTiming {
    float gen_ms = 0.f;
    float isect_d0_ms = 0.f;
    float glass_d0_ms = 0.f;
    float fast_d0_ms = 0.f;
    float pen_d0_ms = 0.f;
    float opaque_d0_ms = 0.f;
    float shadow_d0_ms = 0.f;
    float bnc_isect_ms = 0.f;
    float bnc_glass_ms = 0.f;
    float bnc_opaque_ms = 0.f;
    float bnc_shadow_ms = 0.f;
    float clamp_ms = 0.f;
    float total_ms() const {
        return gen_ms + isect_d0_ms + glass_d0_ms + fast_d0_ms + pen_d0_ms + opaque_d0_ms + shadow_d0_ms +
               bnc_isect_ms + bnc_glass_ms + bnc_opaque_ms + bnc_shadow_ms + clamp_ms;
    }
};

// Persistent single-slab GPU Wavefront allocator & zero-host-sync dispatcher (non-copyable).
struct CudaWavefrontState {
    static_assert(ACG_MAX_HITS >= 1 && ACG_MAX_HITS <= 15,
                  "Wavefront flags pack depth/max_hits in 4-bit fields (1..15)");
#if defined(ACG_PRIMARY_GLASS_HITS)
    static_assert(ACG_PRIMARY_GLASS_HITS >= 1 && ACG_PRIMARY_GLASS_HITS <= 15,
                  "ACG_PRIMARY_GLASS_HITS must fit in 4-bit Wavefront max_hits field");
#endif
#if defined(ACG_FELT_GLASS_HITS)
    static_assert(ACG_FELT_GLASS_HITS >= 1 && ACG_FELT_GLASS_HITS <= 15,
                  "ACG_FELT_GLASS_HITS must fit in 4-bit Wavefront max_hits field");
#endif
    void* slab = nullptr;
    size_t slab_bytes = 0;
    WavefrontDeviceView view{};
    int sm_count = 0;
    bool initialized = false;
    bool timing_enabled = false;
    bool ev_did_clamp = false;
    acg_scene_detail::BallBVH* d_bvh_sym_addr = nullptr;
    acg_scene_detail::Balls* h_pinned_balls = nullptr;
    acg_scene_detail::BallBVH* h_pinned_bvh = nullptr;
    cudaEvent_t ev_pose_upload = nullptr;
    bool pose_upload_pending = false;
    // Timing events: depth-0 (7 events) + (ACG_MAX_HITS-1)*4 + 1 (depth=1 sh1) + 2 (shrem) + 2 (clamp)
    static constexpr int kMaxEv = 128;
    static constexpr int kClampEventIdx = kMaxEv - 2;
    static_assert(7 + 4 * (ACG_MAX_HITS - 1) + 3 <= kClampEventIdx,
                  "Wavefront timing events must fit before kClampEventIdx");
    cudaEvent_t ev[kMaxEv]{};
    int ev_count = 0;
    std::uint32_t* h_overflow_mask = nullptr; // pinned host memory for async overflow readback

    CudaWavefrontState() = default;
    CudaWavefrontState(const CudaWavefrontState&) = delete;
    CudaWavefrontState& operator=(const CudaWavefrontState&) = delete;
    CudaWavefrontState(CudaWavefrontState&&) = delete;
    CudaWavefrontState& operator=(CudaWavefrontState&&) = delete;

    static void check_cuda(cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("CudaWavefrontState ") + what + ": " + cudaGetErrorString(err));
        }
    }

    void release_slab() {
        if (slab) { cudaFree(slab); slab = nullptr; }
        slab_bytes = 0;
        view = {};
        initialized = false;
    }

    void release() {
        release_slab();
        for (int i = 0; i < ev_count; ++i) {
            if (ev[i]) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
        }
        ev_count = 0;
        if (ev_pose_upload) { cudaEventDestroy(ev_pose_upload); ev_pose_upload = nullptr; }
        pose_upload_pending = false;
        if (h_overflow_mask) { cudaFreeHost(h_overflow_mask); h_overflow_mask = nullptr; }
        if (h_pinned_balls) { cudaFreeHost(h_pinned_balls); h_pinned_balls = nullptr; }
        if (h_pinned_bvh) { cudaFreeHost(h_pinned_bvh); h_pinned_bvh = nullptr; }
        timing_enabled = false;
        ev_did_clamp = false;
    }

    ~CudaWavefrontState() { release(); }

    void enable_timing() {
        if (timing_enabled) return;
        for (; ev_count < kMaxEv; ++ev_count) {
            check_cuda(cudaEventCreate(&ev[ev_count]), "cudaEventCreate(timing)");
        }
        timing_enabled = true;
    }

    void upload_pose_async(
        const acg_scene_detail::Balls& h_balls,
        const acg_scene_detail::BallBVH* h_tree,
        cudaStream_t stream = 0) {
        if (!d_bvh_sym_addr) {
            check_cuda(cudaGetSymbolAddress(reinterpret_cast<void**>(&d_bvh_sym_addr), d_wf_bvh_raw),
                       "cudaGetSymbolAddress(d_wf_bvh_raw)");
        }
        if (!h_pinned_balls) {
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pinned_balls), sizeof(acg_scene_detail::Balls), cudaHostAllocDefault),
                       "cudaHostAlloc(h_pinned_balls)");
        }
        if (!h_pinned_bvh) {
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pinned_bvh), sizeof(acg_scene_detail::BallBVH), cudaHostAllocDefault),
                       "cudaHostAlloc(h_pinned_bvh)");
        }
        if (!ev_pose_upload) {
            check_cuda(cudaEventCreateWithFlags(&ev_pose_upload, cudaEventDisableTiming),
                       "cudaEventCreateWithFlags(ev_pose_upload)");
        }
        if (pose_upload_pending) {
            check_cuda(cudaEventSynchronize(ev_pose_upload), "cudaEventSynchronize(ev_pose_upload)");
            pose_upload_pending = false;
        }
        if (h_tree != nullptr) {
            *h_pinned_bvh = *h_tree;
            check_cuda(cudaMemcpyToSymbolAsync(d_wf_bvh_raw, h_pinned_bvh, sizeof(acg_scene_detail::BallBVH),
                                               0, cudaMemcpyHostToDevice, stream),
                       "cudaMemcpyToSymbolAsync(d_wf_bvh_raw)");
        }
        *h_pinned_balls = h_balls;
        h_pinned_balls->tree = (h_tree != nullptr) ? d_bvh_sym_addr : nullptr;
        check_cuda(cudaMemcpyToSymbolAsync(d_wf_balls_raw, h_pinned_balls, sizeof(acg_scene_detail::Balls),
                                           0, cudaMemcpyHostToDevice, stream),
                   "cudaMemcpyToSymbolAsync(d_wf_balls_raw)");
        check_cuda(cudaEventRecord(ev_pose_upload, stream), "cudaEventRecord(ev_pose_upload)");
        pose_upload_pending = true;
    }

    void ensure(int w, int h, int mp_count, int base_spp_hint = 2) {
        if (w <= 0 || h <= 0) {
            throw std::runtime_error("CudaWavefrontState::ensure: invalid dimensions");
        }
        sm_count = (mp_count > 0) ? mp_count : 114;
        const size_t px = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (px >= kMaxWfPixels) {
            throw std::runtime_error("CudaWavefrontState::ensure: image pixel count exceeds 24-bit Wavefront index limit");
        }
        const int clamped_hint = std::min(std::max(base_spp_hint, 1), 32);
        const size_t est_mult = static_cast<size_t>(std::min(std::max(clamped_hint + 2, 4), 11));
        const std::uint32_t want_rays = static_cast<std::uint32_t>(
            std::min<size_t>(std::max<size_t>(px * est_mult, 4194304u), 10485760u));
        if (want_rays < px) {
            throw std::runtime_error("CudaWavefrontState::ensure: image pixel count exceeds maximum ray pool");
        }
        const std::uint32_t want_glass = static_cast<std::uint32_t>(std::min<size_t>(want_rays, 2621440u));
        const std::uint32_t want_opaque = want_rays;
        const std::uint32_t want_fast = want_rays;
        const std::uint32_t want_fast_felt = want_rays;
        const std::uint32_t want_pen = static_cast<std::uint32_t>(std::min<size_t>(want_rays, 4194304u));
        const std::uint32_t want_ovh_sh = static_cast<std::uint32_t>(std::min<size_t>(static_cast<size_t>(want_rays) * 2u, 12582912u));
        const std::uint32_t want_edge_sh = static_cast<std::uint32_t>(std::min<size_t>(static_cast<size_t>(want_rays) * 3u, 16777216u));
        if (initialized && view.ray_cap >= want_rays && view.edge_shadow_cap >= want_edge_sh) return;
        // Preserve timing events across dynamic slab growth (e.g. live-pipe spp_override increase).
        release_slab();

        auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
        size_t off = 0;
        auto alloc_slot = [&](size_t bytes) -> size_t {
            const size_t cur = off;
            off += align256(bytes);
            return cur;
        };
        const size_t o_cnt = alloc_slot(sizeof(WavefrontCounters));
        size_t o_pool[2][20]{};
        for (int b = 0; b < 2; ++b) {
            for (int f = 0; f < 15; ++f) o_pool[b][f] = alloc_slot(want_rays * sizeof(float));
            for (int u = 15; u < 19; ++u) o_pool[b][u] = alloc_slot(want_rays * sizeof(std::uint32_t));
            o_pool[b][19] = alloc_slot(want_rays * sizeof(std::uint16_t));
        }
        auto alloc_gh = [&](std::uint32_t cap, size_t out_o[6]) {
            out_o[0] = alloc_slot(cap * sizeof(std::uint32_t));
            for (int k = 1; k < 5; ++k) out_o[k] = alloc_slot(cap * sizeof(float));
            out_o[5] = alloc_slot(cap * sizeof(std::int8_t));
        };
        auto alloc_oh = [&](std::uint32_t cap, size_t out_o[7]) {
            out_o[0] = alloc_slot(cap * sizeof(std::uint32_t));
            for (int k = 1; k < 5; ++k) out_o[k] = alloc_slot(cap * sizeof(float));
            out_o[5] = alloc_slot(cap * sizeof(std::uint8_t));
            out_o[6] = alloc_slot(cap * sizeof(std::int8_t));
        };
        auto alloc_ph = [&](std::uint32_t cap, size_t out_o[3]) {
            out_o[0] = alloc_slot(cap * sizeof(std::uint32_t));
            out_o[1] = alloc_slot(cap * sizeof(float));
            out_o[2] = alloc_slot(cap * sizeof(std::int8_t));
        };
        auto alloc_sh = [&](std::uint32_t cap, size_t out_o[10]) {
            for (int k = 0; k < 9; ++k) out_o[k] = alloc_slot(cap * sizeof(float));
            out_o[9] = alloc_slot(cap * sizeof(std::uint32_t));
        };
        size_t o_gh[6]{}, o_oh[7]{}, o_fh[7]{}, o_ffh[3]{}, o_ph[3]{}, o_osh[10]{}, o_esh[10]{};
        alloc_gh(want_glass, o_gh);
        alloc_oh(want_opaque, o_oh);
        alloc_oh(want_fast, o_fh);
        alloc_ph(want_fast_felt, o_ffh);
        alloc_ph(want_pen, o_ph);
        alloc_sh(want_ovh_sh, o_osh);
        alloc_sh(want_edge_sh, o_esh);

        if (cudaMalloc(&slab, off) != cudaSuccess) {
            throw std::runtime_error("CudaWavefrontState: cudaMalloc failed (" + std::to_string(off) + " B)");
        }
        slab_bytes = off;
        auto* base = static_cast<unsigned char*>(slab);
        view.counters = reinterpret_cast<WavefrontCounters*>(base + o_cnt);
        for (int b = 0; b < 2; ++b) {
            auto& p = view.pool[b];
            p.ox = reinterpret_cast<float*>(base + o_pool[b][0]);
            p.oy = reinterpret_cast<float*>(base + o_pool[b][1]);
            p.oz = reinterpret_cast<float*>(base + o_pool[b][2]);
            p.dx = reinterpret_cast<float*>(base + o_pool[b][3]);
            p.dy = reinterpret_cast<float*>(base + o_pool[b][4]);
            p.dz = reinterpret_cast<float*>(base + o_pool[b][5]);
            p.br = reinterpret_cast<float*>(base + o_pool[b][6]);
            p.bg = reinterpret_cast<float*>(base + o_pool[b][7]);
            p.bb = reinterpret_cast<float*>(base + o_pool[b][8]);
            p.eta = reinterpret_cast<float*>(base + o_pool[b][9]);
            p.px = reinterpret_cast<float*>(base + o_pool[b][10]);
            p.py = reinterpret_cast<float*>(base + o_pool[b][11]);
            p.pz = reinterpret_cast<float*>(base + o_pool[b][12]);
            p.prev_pdf = reinterpret_cast<float*>(base + o_pool[b][13]);
            p.prev_area_scale = reinterpret_cast<float*>(base + o_pool[b][14]);
            p.rng_s = reinterpret_cast<std::uint32_t*>(base + o_pool[b][15]);
            p.pix_ewm = reinterpret_cast<std::uint32_t*>(base + o_pool[b][16]);
            p.sample_pack = reinterpret_cast<std::uint32_t*>(base + o_pool[b][17]);
            p.flags = reinterpret_cast<std::uint32_t*>(base + o_pool[b][18]);
            p.stbn_frame = reinterpret_cast<std::uint16_t*>(base + o_pool[b][19]);
        }
        auto bind_oh = [&](const size_t o[7]) -> WavefrontOpaqueHits {
            return {
                reinterpret_cast<std::uint32_t*>(base + o[0]),
                reinterpret_cast<float*>(base + o[1]),
                reinterpret_cast<float*>(base + o[2]),
                reinterpret_cast<float*>(base + o[3]),
                reinterpret_cast<float*>(base + o[4]),
                reinterpret_cast<std::uint8_t*>(base + o[5]),
                reinterpret_cast<std::int8_t*>(base + o[6])
            };
        };
        auto bind_sh = [&](const size_t o[10]) -> WavefrontShadows {
            return {
                reinterpret_cast<float*>(base + o[0]),
                reinterpret_cast<float*>(base + o[1]),
                reinterpret_cast<float*>(base + o[2]),
                reinterpret_cast<float*>(base + o[3]),
                reinterpret_cast<float*>(base + o[4]),
                reinterpret_cast<float*>(base + o[5]),
                reinterpret_cast<float*>(base + o[6]),
                reinterpret_cast<float*>(base + o[7]),
                reinterpret_cast<float*>(base + o[8]),
                reinterpret_cast<std::uint32_t*>(base + o[9])
            };
        };
        view.glass_hits = {
            reinterpret_cast<std::uint32_t*>(base + o_gh[0]),
            reinterpret_cast<float*>(base + o_gh[1]),
            reinterpret_cast<float*>(base + o_gh[2]),
            reinterpret_cast<float*>(base + o_gh[3]),
            reinterpret_cast<float*>(base + o_gh[4]),
            reinterpret_cast<std::int8_t*>(base + o_gh[5])
        };
        view.opaque_hits = bind_oh(o_oh);
        view.fast_d0_hits = bind_oh(o_fh);
        view.fast_felt_d0_hits = {
            reinterpret_cast<std::uint32_t*>(base + o_ffh[0]),
            reinterpret_cast<float*>(base + o_ffh[1]),
            reinterpret_cast<std::int8_t*>(base + o_ffh[2])
        };
        view.pen_d0_hits = {
            reinterpret_cast<std::uint32_t*>(base + o_ph[0]),
            reinterpret_cast<float*>(base + o_ph[1]),
            reinterpret_cast<std::int8_t*>(base + o_ph[2])
        };
        view.ovh_shadows = bind_sh(o_osh);
        view.edge_shadows = bind_sh(o_esh);
        view.ray_cap = want_rays;
        view.glass_cap = want_glass;
        view.opaque_cap = want_opaque;
        view.fast_d0_cap = want_fast;
        view.fast_felt_d0_cap = want_fast_felt;
        view.pen_d0_cap = want_pen;
        view.ovh_shadow_cap = want_ovh_sh;
        view.edge_shadow_cap = want_edge_sh;

        auto set_max_l1 = [](const void* fn) {
            const cudaError_t err = cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
            if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
                (void)cudaGetLastError();
            } else {
                check_cuda(err, "cudaFuncSetAttribute(MaxL1)");
            }
        };
        set_max_l1(reinterpret_cast<const void*>(wf_gen_isect_d0_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_intersect_bnc_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shade_glass_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shade_d0_fast_felt_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shade_d0_fast_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shade_d0_penumbra_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shade_opaque_d0_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shade_opaque_bnc_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shadow_edge_kernel));
        set_max_l1(reinterpret_cast<const void*>(wf_shadow_overhead_kernel));
        if (!h_overflow_mask) {
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_overflow_mask), sizeof(std::uint32_t), cudaHostAllocDefault),
                       "cudaHostAlloc(h_overflow_mask)");
            *h_overflow_mask = 0u;
        }
        initialized = true;
    }

    void trace_frame_async(
        const acg_launch::CudaFrameParams& fp,
        dim3 gen_grid, dim3 gen_block,
        int max_batch_spp, cudaStream_t stream = 0,
        cudaEvent_t ev_caustic_ready = nullptr) {
        if (!initialized || fp.count == 0u) return;
        const unsigned sm_isect     = static_cast<unsigned>(sm_count * 3);
        const unsigned sm_glass     = static_cast<unsigned>(sm_count * 5);
        const unsigned sm_fast_felt = static_cast<unsigned>(sm_count * 5);
        const unsigned sm_fast      = static_cast<unsigned>(sm_count * 3);
        const unsigned sm_opq_d0    = static_cast<unsigned>(sm_count * 3);
        const unsigned sm_opq_bn    = static_cast<unsigned>(sm_count * 4);
        const unsigned sm_pen       = static_cast<unsigned>(sm_count * 3);
        const unsigned sm_shadow    = static_cast<unsigned>(sm_count * 5);
        const int total_max_spp = std::min(std::max((max_batch_spp > 0) ? max_batch_spp : fp.spp, 1), 65535);
        const size_t px_cnt = static_cast<size_t>(fp.count);
        const size_t cap_spp = std::max<size_t>(1u, static_cast<size_t>(view.ray_cap) / px_cnt);
        int chunk = 0;
        if (fp.gbuf == nullptr) {
            const int raw_cap_chunk = static_cast<int>(std::min<size_t>(cap_spp, 2u));
            if (total_max_spp > raw_cap_chunk) chunk = raw_cap_chunk;
        } else if (static_cast<size_t>(std::max(fp.spp, 1)) * px_cnt > (static_cast<size_t>(view.ray_cap) * 85u) / 100u) {
            chunk = static_cast<int>(std::max<size_t>(1u, std::min<size_t>(cap_spp / 2u, 4u)));
        }
        const int n_batches = (chunk > 0) ? ((total_max_spp + chunk - 1) / chunk) : 1;

        for (int b = 0; b < n_batches; ++b) {
            WavefrontDeviceView v = view;
            const int b_start = (chunk > 0) ? (b * chunk) : 0;
            const int b_cnt = (chunk > 0) ? std::min(chunk, total_max_spp - b_start) : 0;
            v.batch_s_start = static_cast<std::uint16_t>(b_start);
            v.batch_s_count = static_cast<std::uint16_t>(b_cnt);
            const bool rec = timing_enabled && (b == 0);
            int ei = 0;

            wf_reset_frame_kernel<<<1, 1, 0, stream>>>(v.counters, b == 0);
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(gen_begin)");
            // Fused Depth-0 Generate + Intersect + 4-Way Queue Routing!
            wf_gen_isect_d0_kernel<<<gen_grid, gen_block, 0, stream>>>(fp, v);
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(gen_isect0_end)");

            wf_shade_glass_kernel<<<sm_glass, 128, 0, stream>>>(fp, v, 0);
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(glass0_end)");
            wf_shade_d0_fast_felt_kernel<<<sm_fast_felt, 128, 0, stream>>>(fp, v);
            wf_shade_d0_fast_kernel<<<sm_fast, 128, 0, stream>>>(fp, v);
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(fast0_end)");
            wf_shade_d0_penumbra_kernel<<<sm_pen, 128, 0, stream>>>(fp, v);
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(pen0_end)");
            wf_shade_opaque_d0_kernel<<<sm_opq_d0, 128, 0, stream>>>(fp, v);
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(opq0_end)");
            if constexpr (acg_scene_detail::phys_edge_lights_enabled) {
                wf_shadow_edge_kernel<<<sm_shadow, 128, 0, stream>>>(fp, v);
            }
            wf_shadow_overhead_kernel<<<sm_shadow, 128, 0, stream>>>(fp, v);
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(sh0_end)");

            // Secondary caustic map is only dereferenced by depth>=1 bounce shading (wf_shade_opaque_bnc_kernel);
            // waiting here hides caustic photon trace + blur completely behind depth-0 generation & shading.
            if (b == 0 && ev_caustic_ready != nullptr) {
                check_cuda(cudaStreamWaitEvent(stream, ev_caustic_ready, 0), "streamWaitEvent(caustic_ready)");
            }

            // Depth 1..ACG_MAX_HITS-1: Zero-host-sync compacted Wavefront bounce loop!
            int cur = 1;
            for (int depth = 1; depth < ACG_MAX_HITS; ++depth) {
                const int nxt = cur ^ 1;
                const bool reset_sh = (depth == 1 || depth == 2);
                wf_prep_bounce_kernel<<<1, 1, 0, stream>>>(v.counters, nxt, reset_sh);
                if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(bnc_prep)");
                wf_intersect_bnc_kernel<<<sm_isect, 128, 0, stream>>>(fp, v, cur);
                if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(bnc_isect)");
                wf_shade_glass_kernel<<<sm_glass, 128, 0, stream>>>(fp, v, cur);
                if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(bnc_glass)");
                wf_shade_opaque_bnc_kernel<<<sm_opq_bn, 128, 0, stream>>>(fp, v, cur);
                if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(bnc_opq)");
                if (depth == 1) {
                    if constexpr (acg_scene_detail::phys_edge_lights_enabled) {
                        wf_shadow_edge_kernel<<<sm_shadow, 128, 0, stream>>>(fp, v);
                    }
                    wf_shadow_overhead_kernel<<<sm_shadow, 128, 0, stream>>>(fp, v);
                    if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(bnc_sh1)");
                }
                cur = nxt;
            }
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(bnc_shrem_begin)");
            if constexpr (ACG_MAX_HITS > 2) {
                if constexpr (acg_scene_detail::phys_edge_lights_enabled) {
                    wf_shadow_edge_kernel<<<sm_shadow, 128, 0, stream>>>(fp, v);
                }
                wf_shadow_overhead_kernel<<<sm_shadow, 128, 0, stream>>>(fp, v);
            }
            if (rec) check_cuda(cudaEventRecord(ev[ei++], stream), "eventRecord(bnc_shrem_end)");
        }
        ev_did_clamp = (fp.path_control.analytic_area_cv != 0);
        if (ev_did_clamp) {
            const unsigned c_blocks = static_cast<unsigned>((fp.count + 255u) / 256u);
            if (timing_enabled && kClampEventIdx + 1 < ev_count) {
                check_cuda(cudaEventRecord(ev[kClampEventIdx], stream), "eventRecord(clamp_begin)");
            }
            wf_finalize_clamp_kernel<<<c_blocks, 256u, 0, stream>>>(fp);
            if (timing_enabled && kClampEventIdx + 1 < ev_count) {
                check_cuda(cudaEventRecord(ev[kClampEventIdx + 1], stream), "eventRecord(clamp_end)");
            }
        }
        if (h_overflow_mask && view.counters) {
            check_cuda(cudaMemcpyAsync(h_overflow_mask, &view.counters->overflow_mask,
                                       sizeof(std::uint32_t), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync(overflow_mask)");
        }
    }

    WavefrontStageTiming collect_timing() const {
        WavefrontStageTiming t{};
        if (!timing_enabled) return t;
        int ei = 0;
        check_cuda(cudaEventElapsedTime(&t.gen_ms, ev[ei], ev[ei + 1]), "elapsed(gen_isect0)"); ei += 1;
        t.isect_d0_ms = 0.f; // fused into gen_ms (wf_gen_isect_d0_kernel)
        check_cuda(cudaEventElapsedTime(&t.glass_d0_ms, ev[ei], ev[ei + 1]), "elapsed(glass0)"); ei += 1;
        check_cuda(cudaEventElapsedTime(&t.fast_d0_ms, ev[ei], ev[ei + 1]), "elapsed(fast0)"); ei += 1;
        check_cuda(cudaEventElapsedTime(&t.pen_d0_ms, ev[ei], ev[ei + 1]), "elapsed(pen0)"); ei += 1;
        check_cuda(cudaEventElapsedTime(&t.opaque_d0_ms, ev[ei], ev[ei + 1]), "elapsed(opq0)"); ei += 1;
        check_cuda(cudaEventElapsedTime(&t.shadow_d0_ms, ev[ei], ev[ei + 1]), "elapsed(sh0)"); ei += 2;
        for (int depth = 1; depth < ACG_MAX_HITS; ++depth) {
            float d_is = 0.f, d_gl = 0.f, d_op = 0.f, d_sh = 0.f;
            check_cuda(cudaEventElapsedTime(&d_is, ev[ei], ev[ei + 1]), "elapsed(bnc_isect)"); ei += 1;
            check_cuda(cudaEventElapsedTime(&d_gl, ev[ei], ev[ei + 1]), "elapsed(bnc_glass)"); ei += 1;
            check_cuda(cudaEventElapsedTime(&d_op, ev[ei], ev[ei + 1]), "elapsed(bnc_opq)"); ei += 1;
            t.bnc_isect_ms += d_is;
            t.bnc_glass_ms += d_gl;
            t.bnc_opaque_ms += d_op;
            if (depth == 1) {
                check_cuda(cudaEventElapsedTime(&d_sh, ev[ei], ev[ei + 1]), "elapsed(bnc_sh1)"); ei += 1;
                t.bnc_shadow_ms += d_sh;
            }
            ei += 1;
        }
        float d_sh_rem = 0.f;
        check_cuda(cudaEventElapsedTime(&d_sh_rem, ev[ei], ev[ei + 1]), "elapsed(bnc_shrem)");
        t.bnc_shadow_ms += d_sh_rem;
        if (ev_did_clamp && kClampEventIdx + 1 < ev_count) {
            check_cuda(cudaEventElapsedTime(&t.clamp_ms, ev[kClampEventIdx], ev[kClampEventIdx + 1]), "elapsed(clamp)");
        }
        return t;
    }

    // Read pinned overflow mask copied asynchronously on the producing stream (caller must synchronize stream first).
    std::uint32_t readback_overflow_mask() const {
        return (initialized && h_overflow_mask) ? *h_overflow_mask : 0u;
    }
};

} // namespace acg_wf
#endif

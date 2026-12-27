#ifndef ACG_LED_DIRECT_CUDA_CUH_INCLUDED
#define ACG_LED_DIRECT_CUDA_CUH_INCLUDED

// Decoupled Depth-0 4-Physical-LED Direct-Lighting Engines (CUDA + ACG_HD CPU-testable).
//
// Provides two mutually exclusive high-performance engines for the 4 physical rail-midpoint
// cylindrical LED bars (scene.h: edge_light_y, edge_lamp_r, edge_lamp_radiance):
//
//   1. Mode::AnalyticRatio (ACG_LED_DIRECT_MODE=1 — Heitz 2018 Ratio Estimator + Dynamic
//      Sphere-Cone Certifier):
//        - One-time static unoccluded bake (bake_static_led_kernel: 2x2 AA supersampling +
//          32x4 area strata + 8-sample GGX VNDF Power-Heuristic MIS on glossy surfaces, or
//          legacy 64-SPP center bake when mis_supersample=false) storing 4x3 FP16 per-LED
//          static direct radiance (24 B/px = 22.1 MB @ 720p, fits in H100 L2), 4-bit static
//          visibility mask (1 B/px), and 16 B/px StaticMatCache.
//        - Per-frame eval_led_analytic_kernel stages 16 ball spheres in SMEM (256 B), certifies
//          each (pixel, LED) via exact conservative 3D sphere-vs-triangle(p, A, B) distance with
//          cylinder radius inflation (ZERO false negatives):
//            * occ_mask == 0 (~80-88% of pairs): ZERO shadow rays, ZERO variance -> E_static[e].
//            * occ_mask != 0 (penumbra): N_pen = 16 (32 on wakes) stratified equiangular samples
//              with STBN + Laine-Karras Owen scrambling tested ONLY against the 1..3 set spheres
//              in closed form (0 BVH traversal) -> E_static[e] * ratio.
//
//   2. Mode::RestirDI (ACG_LED_DIRECT_MODE=2 — Decoupled ReSTIR DI for 4 Physical LEDs):
//        - Compact 32-byte world-space cylinder LedReservoir (domain-invariant across spatial
//          and temporal neighbors) + 16-byte StaticMatCache (eliminates procedural material trig).
//        - Exact cylinder surface-area measure Omega_A = union_{e=0..3} C_e with dA(y):
//            G(x, y) = cos_p * cos_l / d^2,
//            F(x, y) = f_r(x, wi, wo) * L_e * G(x, y),
//            p_hat(x, y) = luma(F(x, y)),
//            p_A(y | x, e) matches acg_scene_detail::eval_edge_lamp_area_pdf(x, q, n_l, e).
//        - Pass R1 (restir_di_init_temporal_kernel): MIS-RIS over 8 stratified cylinder candidates
//          (2 per visible LED) + 1 analytic BSDF candidate on glossy surfaces (rough < 0.5) with
//          exact Balance Heuristic candidate mixture, 1 initial visibility ray (zeroing W if
//          occluded BEFORE reuse), and 3-layer zero-ghosting wake-guarded temporal reuse (M_cap=16).
//        - Pass R2 (restir_di_spatial_shade_kernel): Bitterli 2022 / Lin 2022 Defensive Pairwise
//          MIS over k=4 spatial neighbors (radius 10 px static, 4 px in wakes), 1 final visibility
//          ray, final radiance write to out_led_direct, and post-spatial reservoir writeback.
//
// Clean static interior pixels get led_owned[i] = 1u; balls (mid >= 100), glass/glass-halo,
// ball-halo, alpha Grille, emissive Lamp/EdgeLamp, and 3x3 G-buffer silhouettes/creases get
// led_owned[i] = 0u so Pass1/P2_Hot/P2_Glass preserve exact multi-sample AA/DoF edge_lamp_direct_d0.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <math.h>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "launch_map.h"
#include "scene.h"
#include "svgf.h"
#include "svgf_cuda.cuh"

#ifdef __CUDACC__
#  include <cuda_fp16.h>
#  include <cuda_runtime.h>
#endif

namespace acg_led_direct {

enum class Mode : int {
    Off = 0,
    AnalyticRatio = 1,
    RestirDI = 2,
};

// Tuning & sampling constants (single source of truth for CUDA and CPU/EMU).
constexpr int kStaticBakeAxialStrata = 16;
constexpr int kStaticBakeAzimStrata = 4;
constexpr int kStaticBakeSpp = kStaticBakeAxialStrata * kStaticBakeAzimStrata; // 64 SPP/LED (legacy)
constexpr int kStaticBakeMisAxialStrata = 32;
constexpr int kStaticBakeMisAzimStrata = 4;
constexpr int kStaticBakeMisAreaSpp = kStaticBakeMisAxialStrata * kStaticBakeMisAzimStrata; // 128 area SPP/LED
constexpr int kStaticBakeMisBsdfSpp = 8;         // 8 GGX VNDF MIS samples/subpixel on glossy surfaces
constexpr int kAnalyticPenumbraSpp = 16;
constexpr int kAnalyticWakePenumbraSpp = 32;
constexpr int kRestirInitPerLed = 2;             // 2 stratified samples x up to 4 LEDs = 8
constexpr std::uint16_t kRestirTemporalMCap = 16u;
constexpr std::uint16_t kRestirLightenMCap = 2u;
constexpr std::uint16_t kRestirWakeStoreMCap = 4u;
constexpr int kRestirSpatialNeighbors = 4;
constexpr float kRestirSpatialRadiusStatic = 10.f;
constexpr float kRestirSpatialRadiusWake = 4.f;
constexpr float kRestirGlossyRoughThresh = 0.5f;
constexpr float kLedOwnedNormalCosMin = 0.75f;
constexpr float kLedOwnedDepthDiffMax = 0.03f;
constexpr float kRestirSpatialNormalCosMin = 0.90f;
constexpr float kRestirSpatialDepthDiffMax = 0.05f;

// StaticMatCache flag bits.
constexpr std::uint16_t kMatFlagMetallic = 1u << 0; // Brass: diffuse=0, f0=(ar,ag,ab)
constexpr std::uint16_t kMatFlagValid    = 1u << 1;
constexpr std::uint16_t kMatFlagVisShift = 4u;      // bits 4..7: 4-bit static LED horizon mask

// static_vis_flag bit layout (1 B/px).
constexpr std::uint8_t kStaticVisLedMask    = 0x0Fu;   // bits 0..3: 4-bit per-LED static visibility mask
constexpr std::uint8_t kStaticVisPureTimber = 1u << 4; // bit 4: sampled co-planar Timber thin-lens DoF certification

// LedReservoir flag bits.
constexpr std::uint32_t kResFlagValid    = 1u << 0;
constexpr std::uint32_t kResFlagBsdfCand = 1u << 1;
constexpr std::uint32_t kResFlagNegCos   = 1u << 2; // fallback sign of cos_phi if only sin_phi set
constexpr std::uint32_t kResFlagAgeShift = 8u;
constexpr std::uint32_t kResFlagAgeMask  = 0xFFu << kResFlagAgeShift;

// ---- Compact GPU-friendly data structures ----

// 24 B/px packed FP16 per-LED static unoccluded direct radiance (4 LEDs x 3 RGB).
// At 1280x720 (921,600 px): 22.12 MB — comfortably fits in H100 50 MB L2 cache.
struct alignas(8) StaticLedRadiance16 {
    std::uint16_t rgb[4][3];
};
static_assert(std::is_trivially_copyable_v<StaticLedRadiance16> && sizeof(StaticLedRadiance16) == 24,
              "StaticLedRadiance16 must be trivially copyable and 24 bytes");

// 16 B/px static material & relief-normal cache built once at startup/camera-change.
// Eliminates all procedural wood/cloth/floor trig inside per-frame LED kernels.
struct alignas(16) StaticMatCache {
    std::uint16_t ar;     // dielectric: diffuse.x FP16 | metallic: f0.x FP16
    std::uint16_t ag;     // dielectric: diffuse.y FP16 | metallic: f0.y FP16
    std::uint16_t ab;     // dielectric: diffuse.z FP16 | metallic: f0.z FP16
    std::uint16_t f0;     // dielectric: grey f0 FP16   | metallic: 0
    std::uint16_t rough;  // roughness FP16
    std::uint16_t flags;  // kMatFlag* + bits 4..7 static LED horizon mask
    std::int16_t  oct_nx; // Y-up octahedral relief normal X (SNORM16)
    std::int16_t  oct_nz; // Y-up octahedral relief normal Z (SNORM16)
};
static_assert(std::is_trivially_copyable_v<StaticMatCache> && sizeof(StaticMatCache) == 16,
              "StaticMatCache must be trivially copyable and 16 bytes");

// 32 B/px world-space cylindrical LED reservoir for ReSTIR DI.
// Stores the cylinder surface sample in WORLD-SPACE cylinder coordinates (light_id, s_coord,
// sin_phi = n_y, cos_phi = n_a) so the light-space point q(y) and normal n_l(y) are strictly
// invariant across spatial and temporal neighbors (exact unit Jacobian during reuse).
struct alignas(16) LedReservoir {
    std::uint16_t light_id = 0u; // 0..3
    std::uint16_t M = 0u;        // sample confidence count
    float s_coord = 0.f;         // axial coordinate along cylinder in [-hl, +hl]
    float sin_phi = 0.f;         // world-space cylinder outward normal Y component (n_y)
    float cos_phi = 0.f;         // world-space cylinder outward normal transverse component (n_a)
    float W = 0.f;               // unbiased contribution weight (area measure dA)
    float p_hat = 0.f;           // target luminance at current pixel
    float w_sum = 0.f;           // running RIS weight sum
    std::uint32_t flags = 0u;    // kResFlagValid | kResFlagBsdfCand | kResFlagNegCos | age<<8
};
static_assert(std::is_trivially_copyable_v<LedReservoir> && sizeof(LedReservoir) == 32 &&
              alignof(LedReservoir) == 16,
              "LedReservoir must be trivially copyable, 16-byte aligned, and exactly 32 bytes");

// ---- Pure ACG_HD scalar, FP16, octahedral normal & QMC helpers ----

ACG_HD inline std::uint32_t res_get_age(std::uint32_t flags) {
    return (flags & kResFlagAgeMask) >> kResFlagAgeShift;
}

ACG_HD inline std::uint32_t res_set_age(std::uint32_t flags, std::uint32_t age) {
    const std::uint32_t clamped = (age > 255u) ? 255u : age;
    return (flags & ~kResFlagAgeMask) | (clamped << kResFlagAgeShift);
}

// Y-up octahedral unit-normal encoding: (0, 1, 0) encodes to exact (0, 0) with 0 ULP drift.
ACG_HD inline void oct_encode_normal(Vec n, std::int16_t& out_x, std::int16_t& out_z) {
    const float l1 = fabsf(n.x) + fabsf(n.y) + fabsf(n.z);
    if (!(l1 > 1.e-12f && acg_svgf_cuda::gpu_isfinite(l1))) {
        out_x = 0;
        out_z = 0;
        return;
    }
    const float inv_l1 = 1.f / l1;
    float ox = n.x * inv_l1;
    float oz = n.z * inv_l1;
    if (n.y < 0.f) {
        const float tx = (1.f - fabsf(oz)) * ((ox >= 0.f) ? 1.f : -1.f);
        const float tz = (1.f - fabsf(ox)) * ((oz >= 0.f) ? 1.f : -1.f);
        ox = tx;
        oz = tz;
    }
    const float sx = acg_svgf_cuda::gpu_clamp(ox * 32767.f, -32767.f, 32767.f);
    const float sz = acg_svgf_cuda::gpu_clamp(oz * 32767.f, -32767.f, 32767.f);
    out_x = static_cast<std::int16_t>(sx >= 0.f ? (sx + 0.5f) : (sx - 0.5f));
    out_z = static_cast<std::int16_t>(sz >= 0.f ? (sz + 0.5f) : (sz - 0.5f));
}

ACG_HD inline Vec oct_decode_normal(std::int16_t qx, std::int16_t qz) {
    constexpr float kInv = 1.f / 32767.f;
    const float ox = static_cast<float>(qx) * kInv;
    const float oz = static_cast<float>(qz) * kInv;
    const float ny = 1.f - fabsf(ox) - fabsf(oz);
    float nx = ox;
    float nz = oz;
    if (ny < 0.f) {
        nx = (1.f - fabsf(oz)) * ((ox >= 0.f) ? 1.f : -1.f);
        nz = (1.f - fabsf(ox)) * ((oz >= 0.f) ? 1.f : -1.f);
    }
    const float len2 = nx * nx + ny * ny + nz * nz;
    if (!(len2 > 1.e-12f)) return {0.f, 1.f, 0.f};
    const float inv = 1.f / sqrtf(len2);
    return {nx * inv, ny * inv, nz * inv};
}

ACG_HD inline StaticLedRadiance16 pack_static_led(const Vec e_rgb[4]) {
    StaticLedRadiance16 out{};
    for (int e = 0; e < 4; ++e) {
        out.rgb[e][0] = acg_svgf_cuda::gpu_float_to_fp16_clamped(e_rgb[e].x);
        out.rgb[e][1] = acg_svgf_cuda::gpu_float_to_fp16_clamped(e_rgb[e].y);
        out.rgb[e][2] = acg_svgf_cuda::gpu_float_to_fp16_clamped(e_rgb[e].z);
    }
    return out;
}

ACG_HD inline Vec unpack_static_led(const StaticLedRadiance16& s, int e) {
    return {
        acg_svgf_cuda::gpu_fp16_to_float(s.rgb[e][0]),
        acg_svgf_cuda::gpu_fp16_to_float(s.rgb[e][1]),
        acg_svgf_cuda::gpu_fp16_to_float(s.rgb[e][2]),
    };
}

ACG_HD inline StaticMatCache pack_static_mat_cache(
    const acg_scene_detail::Material& m, Vec n_relief, std::uint8_t horizon_vis_mask = 0x0Fu) {
    using namespace acg_scene_detail;
    StaticMatCache c{};
    const bool is_metal = (peak(m.diffuse) == 0.f && peak(m.f0) > 0.f);
    if (is_metal) {
        c.ar = acg_svgf_cuda::gpu_float_to_fp16_clamped(m.f0.x);
        c.ag = acg_svgf_cuda::gpu_float_to_fp16_clamped(m.f0.y);
        c.ab = acg_svgf_cuda::gpu_float_to_fp16_clamped(m.f0.z);
        c.f0 = 0u;
    } else {
        c.ar = acg_svgf_cuda::gpu_float_to_fp16_clamped(m.diffuse.x);
        c.ag = acg_svgf_cuda::gpu_float_to_fp16_clamped(m.diffuse.y);
        c.ab = acg_svgf_cuda::gpu_float_to_fp16_clamped(m.diffuse.z);
        c.f0 = acg_svgf_cuda::gpu_float_to_fp16_clamped(peak(m.f0));
    }
    c.rough = acg_svgf_cuda::gpu_float_to_fp16_clamped(m.rough);
    c.flags = static_cast<std::uint16_t>(
        kMatFlagValid |
        (is_metal ? kMatFlagMetallic : 0u) |
        ((static_cast<std::uint16_t>(horizon_vis_mask) & 0x0Fu) << kMatFlagVisShift));
    oct_encode_normal(n_relief, c.oct_nx, c.oct_nz);
    return c;
}

ACG_HD inline void unpack_static_mat_cache(
    const StaticMatCache& c, acg_scene_detail::Material& out_m, Vec& out_n) {
    const float r = acg_svgf_cuda::gpu_fp16_to_float(c.ar);
    const float g = acg_svgf_cuda::gpu_fp16_to_float(c.ag);
    const float b = acg_svgf_cuda::gpu_fp16_to_float(c.ab);
    if ((c.flags & kMatFlagMetallic) != 0u) {
        out_m.diffuse = {0.f, 0.f, 0.f};
        out_m.f0 = {r, g, b};
    } else {
        out_m.diffuse = {r, g, b};
        const float f0s = acg_svgf_cuda::gpu_fp16_to_float(c.f0);
        out_m.f0 = {f0s, f0s, f0s};
    }
    out_m.rough = acg_svgf_cuda::gpu_fp16_to_float(c.rough);
    out_m.gradient = {0.f, 0.f, 0.f};
    out_n = oct_decode_normal(c.oct_nx, c.oct_nz);
}

// Bit-reversal + Laine-Karras Owen-scrambled base-2 radical inverse in [0, 1).
ACG_HD inline std::uint32_t bit_reverse32(std::uint32_t x) {
#ifdef __CUDA_ARCH__
    return __brev(x);
#else
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
    x = ((x & 0x00ff00ffu) << 8) | ((x >> 8) & 0x00ff00ffu);
    return (x << 16) | (x >> 16);
#endif
}

ACG_HD inline std::uint32_t laine_karras_perm(std::uint32_t x, std::uint32_t seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

ACG_HD inline float owen_radical_inv(std::uint32_t idx, std::uint32_t seed) {
    return static_cast<float>(bit_reverse32(laine_karras_perm(idx, seed)) >> 8) * 0x1p-24f;
}

// Exact 5-FMA world point & orthographic view direction reconstruction matching
// acg_scene_detail::camera_guide(camera_plane(x + 0.5f, y + 0.5f, w, h, footprint), stage).
ACG_HD inline void reconstruct_world_point_wo(
    int x, int y, int w, int h, float footprint, int stage,
    float depth, std::int16_t mesh_id, Vec& out_p, Vec& out_wo) {
    using namespace acg_scene_detail;
    const float rx = (static_cast<float>(x) + 0.5f - 0.5f * static_cast<float>(w)) * footprint;
    const float rz = (static_cast<float>(y) + 0.5f - 0.5f * static_cast<float>(h)) * footprint;
    if (stage == 2) {
        constexpr float inv_cos = 1.f / camera_cos;
        constexpr float sin_yr = camera_sin * (camera_height - radius);
        const float oz = (rz + sin_yr) * inv_cos;
        const float py = (mesh_id == 0) ? 0.f : (camera_height - camera_cos * depth);
        const float pz = (mesh_id == 0)
            ? ((rz - camera_sin * radius) * inv_cos)
            : (oz - camera_sin * depth);
        out_p = {rx, py, pz};
        out_wo = {0.f, camera_cos, camera_sin};
    } else {
        const float py = (mesh_id == 0) ? 0.f : (camera_height - depth);
        out_p = {rx, py, rz};
        out_wo = {0.f, 1.f, 0.f};
    }
}

// Physical LED axis endpoints A, B for led_id in {0, 1, 2, 3}.
ACG_HD inline void led_axis_endpoints(int led_id, Vec& out_a, Vec& out_b) {
    using namespace acg_scene_detail;
    if (led_id == 0) {
        out_a = {rail_x, edge_light_y, -edge_line_half_z};
        out_b = {rail_x, edge_light_y,  edge_line_half_z};
    } else if (led_id == 1) {
        out_a = {-rail_x, edge_light_y, -edge_line_half_z};
        out_b = {-rail_x, edge_light_y,  edge_line_half_z};
    } else if (led_id == 2) {
        out_a = {-edge_line_half_x, edge_light_y, rail_z};
        out_b = { edge_line_half_x, edge_light_y, rail_z};
    } else {
        out_a = {-edge_line_half_x, edge_light_y, -rail_z};
        out_b = { edge_line_half_x, edge_light_y, -rail_z};
    }
}

// Conservative horizon test matching scene.h:6350 (+ edge_lamp_r prevents grazing clipping).
ACG_HD inline bool led_above_horizon(int led_id, Vec p, Vec n_shade, Vec n_geom) {
    using namespace acg_scene_detail;
    Vec e0{}, e1{};
    led_axis_endpoints(led_id, e0, e1);
    if (hi(dot(n_shade, e0 - p), dot(n_shade, e1 - p)) + edge_lamp_r <= 0.f) return false;
    if (hi(dot(n_geom, e0 - p), dot(n_geom, e1 - p)) + edge_lamp_r < 0.f) return false;
    return true;
}

ACG_HD inline bool is_static_led_eligible_mesh_id(std::int16_t mid) {
    // Valid static non-emissive opaque surfaces: Felt(0), Timber(2), Brass(3), Ebony(4),
    // Leather(5), Floor(6), Wall(7), Ceiling(8), CushionCloth(12).
    // Excludes miss(-1), balls(>=100), EdgeLamp(29 / 13 / -1), EdgeLamp-halo(30),
    // Lamp(31 / 11), alpha Grille(9), Ball(10).
    if (mid < 0 || mid >= 100) return false;
    if (mid == 29 || mid == 30 || mid == 31 || mid == 9 || mid == 10 || mid == 11 || mid == 13) return false;
    return true;
}

// ---- Exported Pure ACG_HD Helper 1: Clean Static Interior Eligibility Mask ----

ACG_HD inline std::uint8_t is_led_owned_pixel(
    int x, int y, int w, int h,
    const acg_svgf::GBufferPixel* gbuf,
    const std::uint8_t* ball_halo = nullptr,
    bool relax_static_seams = false,
    bool pure_timber_dof = false) {
    if (!gbuf || x < 0 || x >= w || y < 0 || y >= h) return 0u;
    const std::size_t sw = static_cast<std::size_t>(w);
    const std::size_t idx = static_cast<std::size_t>(y) * sw + static_cast<std::size_t>(x);
    const acg_svgf::GBufferPixel& gp = gbuf[idx];
    if (!is_static_led_eligible_mesh_id(gp.mesh_id)) return 0u;
    if (gp.is_glass != 0u) return 0u;
    if (!(gp.depth > 0.f && acg_svgf_cuda::gpu_isfinite(gp.depth))) return 0u;
    if (ball_halo != nullptr && ball_halo[idx] != 0u) return 0u;

    const int x0 = (x > 0) ? (x - 1) : 0;
    const int x1 = (x + 1 < w) ? (x + 1) : (w - 1);
    const int y0 = (y > 0) ? (y - 1) : 0;
    const int y1 = (y + 1 < h) ? (y + 1) : (h - 1);
    for (int ny = y0; ny <= y1; ++ny) {
        const std::size_t row = static_cast<std::size_t>(ny) * sw;
        for (int nx = x0; nx <= x1; ++nx) {
            if (nx == x && ny == y) continue;
            const std::size_t ni = row + static_cast<std::size_t>(nx);
            const acg_svgf::GBufferPixel& nb = gbuf[ni];
            if (!(nb.depth > 0.f && acg_svgf_cuda::gpu_isfinite(nb.depth))) return 0u;
            // Safe d=2 Timber ownership: when startup thin-lens DoF bake certified that all
            // sampled DoF rays hit co-planar Timber (zero EdgeLamp hits), ignore 1-px
            // EdgeLamp-dilation (mid==30) mesh-ID mismatch while preserving depth/normal
            // discontinuity rejection and rejecting balls, glass halos, and direct EdgeLamp (mid==29).
            if (pure_timber_dof && gp.mesh_id == 2 && nb.mesh_id == 30 && nb.is_glass == 0u) {
                const float ndot = gp.nx * nb.nx + gp.ny * nb.ny + gp.nz * nb.nz;
                if (!(nb.depth > 0.f &&
                      fabsf(nb.depth - gp.depth) <= kLedOwnedDepthDiffMax &&
                      ndot >= kLedOwnedNormalCosMin)) {
                    return 0u;
                }
                continue;
            }
            if (relax_static_seams) {
                if (!is_static_led_eligible_mesh_id(nb.mesh_id) || nb.is_glass != 0u) {
                    return 0u;
                }
                if (fabsf(nb.depth - gp.depth) > kLedOwnedDepthDiffMax) return 0u;
                // Only relax cross-mesh / bevel seams across co-planar table surfaces
                // (Felt=0, Timber=2, Brass=3, CushionCloth=12) within kLedOwnedDepthDiffMax;
                // keep Floor(6)/Wall(7)/Ceiling(8)/Ebony(4)/Leather(5) strictly same-mesh + normal.
                const bool gp_table = (gp.mesh_id == 0 || gp.mesh_id == 2 || gp.mesh_id == 3 || gp.mesh_id == 12);
                const bool nb_table = (nb.mesh_id == 0 || nb.mesh_id == 2 || nb.mesh_id == 3 || nb.mesh_id == 12);
                if (!(gp_table && nb_table)) {
                    if (nb.mesh_id != gp.mesh_id) return 0u;
                    const float ndot = gp.nx * nb.nx + gp.ny * nb.ny + gp.nz * nb.nz;
                    if (!(ndot >= kLedOwnedNormalCosMin)) return 0u;
                }
            } else {
                if (nb.mesh_id != gp.mesh_id || nb.is_glass != 0u) return 0u;
                const float ndot = gp.nx * nb.nx + gp.ny * nb.ny + gp.nz * nb.nz;
                if (!(ndot >= kLedOwnedNormalCosMin)) return 0u;
                if (fabsf(nb.depth - gp.depth) > kLedOwnedDepthDiffMax) return 0u;
            }
        }
    }
    return 1u;
}

inline void compute_led_owned_mask(
    std::uint8_t* out_owned,
    int w, int h,
    const acg_svgf::GBufferPixel* gbuf,
    const std::uint8_t* ball_halo = nullptr,
    bool relax_static_seams = false,
    const std::uint8_t* static_vis_flag = nullptr) {
    if (!out_owned || w <= 0 || h <= 0) return;
    const std::size_t sw = static_cast<std::size_t>(w);
    for (int y = 0; y < h; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * sw;
        for (int x = 0; x < w; ++x) {
            const std::size_t idx = row + static_cast<std::size_t>(x);
            const bool pure_timber_dof = (static_vis_flag != nullptr) &&
                ((static_vis_flag[idx] & kStaticVisPureTimber) != 0u);
            out_owned[idx] =
                is_led_owned_pixel(x, y, w, h, gbuf, ball_halo, relax_static_seams, pure_timber_dof);
        }
    }
}

// ---- Exported Pure ACG_HD Helper 2: Conservative 3D Sphere-Cone Certifier (S1) ----

// Exact closest point on triangle (a, b, c) to point p (Ericson, Real-Time Collision Detection 5.1.5).
// Returns squared Euclidean distance ||p - Q*||^2, or 0.f conservatively on degenerate interior.
ACG_HD inline float point_to_triangle_dist2(Vec p, Vec a, Vec b, Vec c) {
    using namespace acg_scene_detail;
    const Vec ab = b - a;
    const Vec ac = c - a;
    const Vec ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return dot(ap, ap);

    const Vec bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return dot(bp, bp);

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const float denom = d1 - d3;
        const float v = (denom > 1.e-18f) ? (d1 / denom) : 0.f;
        const Vec diff = ap - ab * v;
        return dot(diff, diff);
    }

    const Vec cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) return dot(cp, cp);

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        const float denom = d2 - d6;
        const float w = (denom > 1.e-18f) ? (d2 / denom) : 0.f;
        const Vec diff = ap - ac * w;
        return dot(diff, diff);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
        const float num = d4 - d3;
        const float denom = num + (d5 - d6);
        const float w = (denom > 1.e-18f) ? (num / denom) : 0.f;
        const Vec diff = bp - (c - b) * w;
        return dot(diff, diff);
    }

    const float sum = va + vb + vc;
    if (!(sum > 1.e-18f)) return 0.f; // conservative fallback for degenerate collinear triangle
    const float inv_sum = 1.f / sum;
    const float v = vb * inv_sum;
    const float w = vc * inv_sum;
    const Vec diff = ap - ab * v - ac * w;
    return dot(diff, diff);
}

// Strictly conservative 3D sphere-vs-cone/capsule certifier between shading point p and physical
// cylindrical LED bar led_id (axis [A, B], radius edge_lamp_r).
//
// Proof of ZERO false negatives:
//   Any point q on cylinder ([A, B], r) satisfies ||q - L(u)|| <= r for some L(u) in [A, B].
//   If segment X(alpha) = p + alpha*(q - p) (alpha in [0, 1]) intersects sphere (C, R), then
//   the corresponding triangle point Y(alpha) = p + alpha*(L(u) - p) in tri(p, A, B) satisfies
//     ||Y(alpha) - C|| <= ||Y(alpha) - X(alpha)|| + ||X(alpha) - C|| <= alpha*r + R <= R + r.
//   Hence dist(C, tri(p, A, B)) > R + r + safety_pad strictly certifies zero ball occlusion
//   for ALL rays from (p + geometric*eps) to ALL points on LED cylinder led_id!
ACG_HD inline bool sphere_cone_overlaps_led(
    Vec p, int led_id, Vec sphere_center, float sphere_radius, float safety_pad = 1.e-4f) {
    using namespace acg_scene_detail;
    if (led_id < 0 || led_id >= 4 || !(sphere_radius > 0.f)) return false;
    Vec a{}, b{};
    led_axis_endpoints(led_id, a, b);
    const float r_eff = sphere_radius + edge_lamp_r + safety_pad;

    // Ultra-cheap 3D triangle AABB reject (~6 FLOPs, prunes ~65% of spheres immediately).
    const float min_x = lo(p.x, lo(a.x, b.x)) - r_eff;
    const float max_x = hi(p.x, hi(a.x, b.x)) + r_eff;
    if (sphere_center.x < min_x || sphere_center.x > max_x) return false;
    const float min_y = lo(p.y, lo(a.y, b.y)) - r_eff;
    const float max_y = hi(p.y, hi(a.y, b.y)) + r_eff;
    if (sphere_center.y < min_y || sphere_center.y > max_y) return false;
    const float min_z = lo(p.z, lo(a.z, b.z)) - r_eff;
    const float max_z = hi(p.z, hi(a.z, b.z)) + r_eff;
    if (sphere_center.z < min_z || sphere_center.z > max_z) return false;

    return point_to_triangle_dist2(sphere_center, p, a, b) <= r_eff * r_eff;
}

ACG_HD inline std::uint16_t build_led_ball_occ_mask(
    Vec p, int led_id, const Vec bc[16], const float br[16], float safety_pad = 1.e-4f) {
    using namespace acg_scene_detail;
    if (led_id < 0 || led_id >= 4) return 0u;
    Vec a{}, b{};
    led_axis_endpoints(led_id, a, b);
    const float tx0 = lo(p.x, lo(a.x, b.x));
    const float tx1 = hi(p.x, hi(a.x, b.x));
    const float ty0 = lo(p.y, lo(a.y, b.y));
    const float ty1 = hi(p.y, hi(a.y, b.y));
    const float tz0 = lo(p.z, lo(a.z, b.z));
    const float tz1 = hi(p.z, hi(a.z, b.z));
    std::uint16_t mask = 0u;
    for (int s = 0; s < 16; ++s) {
        const float rs = br[s];
        if (!(rs > 0.f)) continue;
        const Vec c = bc[s];
        const float r_eff = rs + edge_lamp_r + safety_pad;
        if (c.x < tx0 - r_eff || c.x > tx1 + r_eff) continue;
        if (c.y < ty0 - r_eff || c.y > ty1 + r_eff) continue;
        if (c.z < tz0 - r_eff || c.z > tz1 + r_eff) continue;
        if (point_to_triangle_dist2(c, p, a, b) <= r_eff * r_eff) {
            mask = static_cast<std::uint16_t>(mask | (1u << s));
        }
    }
    return mask;
}

// ---- Exported Pure ACG_HD Helper 3: Exact Cylinder Surface Measure & Geometry ----

struct CylinderSampleGeom {
    Vec q{};           // 3D point on LED cylinder surface
    Vec n_l{};         // unit outward cylinder normal at q
    Vec wi{};          // unit incoming direction from p to q
    float dist = 0.f;
    float d2 = 0.f;
    float cos_p = 0.f; // dot(n_shade, wi)
    float cos_l = 0.f; // -dot(n_l, wi)
    float G = 0.f;     // area-to-solid-angle geometry factor: cos_p * cos_l / d^2
    float p_A = 0.f;   // exact cylinder surface-area PDF matching eval_edge_lamp_area_pdf
    bool valid = false;
};

// Decode world-space cylinder parameters (light_id, s_coord, sin_phi=n_y, cos_phi=n_a, flags)
// and evaluate exact area-to-solid-angle geometry G = cos_p * cos_l / d^2 and proposal PDF p_A.
ACG_HD inline CylinderSampleGeom eval_cylinder_sample_geom(
    int light_id,
    float s_coord,
    float sin_phi,
    float cos_phi,
    std::uint32_t flags,
    Vec p,
    Vec n_shade,
    Vec n_geom) {
    using namespace acg_scene_detail;
    CylinderSampleGeom out{};
    if (light_id < 0 || light_id >= 4) return out;
    if (!(acg_svgf_cuda::gpu_isfinite(s_coord) && acg_svgf_cuda::gpu_isfinite(sin_phi) &&
          acg_svgf_cuda::gpu_isfinite(cos_phi))) {
        return out;
    }
    const bool along_z = (light_id < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    if (fabsf(s_coord) > hl + 1.e-5f) return out;
    const float s = clamp(s_coord, -hl, hl);
    const float ca = along_z ? ((light_id == 0) ? rail_x : -rail_x)
                             : ((light_id == 2) ? rail_z : -rail_z);

    float n_y = clamp(sin_phi, -1.f, 1.f);
    float n_a = cos_phi;
    const float n2 = n_a * n_a + n_y * n_y;
    if (fabsf(n2 - 1.f) > 0.05f) {
        const float mag = sqrtf(hi(0.f, 1.f - n_y * n_y));
        n_a = ((flags & kResFlagNegCos) != 0u) ? -mag : mag;
    } else if (n2 > 1.e-12f && fabsf(n2 - 1.f) > 1.e-5f) {
        const float inv = 1.f / sqrtf(n2);
        n_a *= inv;
        n_y *= inv;
    }

    const Vec n_l = along_z ? Vec{n_a, n_y, 0.f} : Vec{0.f, n_y, n_a};
    const Vec q = along_z
        ? Vec{ca + edge_lamp_r * n_a, edge_light_y + edge_lamp_r * n_y, s}
        : Vec{s, edge_light_y + edge_lamp_r * n_y, ca + edge_lamp_r * n_a};

    const Vec delta = q - p;
    const float nd = dot(n_shade, delta);
    if (!(nd > 0.f) || dot(n_geom, delta) < 0.f) return out;
    const float nl_neg = -dot(n_l, delta);
    if (!(nl_neg > 0.f)) return out;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1.e-8f)) return out;

    const float dist = sqrtf(d2);
    const float inv_dist = 1.f / dist;
    const Vec wi = delta * inv_dist;
    const float cos_p = nd * inv_dist;
    const float cos_l = nl_neg * inv_dist;
    const float G = (cos_p * cos_l) / d2;
    const float p_A = eval_edge_lamp_area_pdf(p, q, n_l, light_id);
    if (!(G > 0.f && acg_svgf_cuda::gpu_isfinite(G))) return out;

    out.q = q;
    out.n_l = n_l;
    out.wi = wi;
    out.dist = dist;
    out.d2 = d2;
    out.cos_p = cos_p;
    out.cos_l = cos_l;
    out.G = G;
    out.p_A = p_A;
    out.valid = true;
    return out;
}

ACG_HD inline CylinderSampleGeom eval_cylinder_sample_geom(
    const LedReservoir& res, Vec p, Vec n_shade, Vec n_geom) {
    if ((res.flags & kResFlagValid) == 0u || res.light_id >= 4u) return CylinderSampleGeom{};
    return eval_cylinder_sample_geom(
        static_cast<int>(res.light_id), res.s_coord, res.sin_phi, res.cos_phi, res.flags,
        p, n_shade, n_geom);
}

// Equiangular-axial + facing-cosine-azimuth sampler matching scene.h:eval_edge_lamp_one_mis
// and eval_edge_lamp_area_pdf bit-for-bit, returning world-space cylinder parameters.
ACG_HD inline bool sample_led_cylinder(
    int light_id,
    Vec p,
    float u_s,
    float u_phi,
    float& out_s_coord,
    float& out_sin_phi,
    float& out_cos_phi,
    std::uint32_t& out_flags,
    float& out_p_A) {
    using namespace acg_scene_detail;
    if (light_id < 0 || light_id >= 4) return false;
    const bool along_z = (light_id < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    const float ca = along_z ? ((light_id == 0) ? rail_x : -rail_x)
                             : ((light_id == 2) ? rail_z : -rail_z);
    const float va = (along_z ? p.x : p.z) - ca;
    const float vy = p.y - edge_light_y;
    const float h2 = va * va + vy * vy;
    constexpr float min_h = edge_lamp_r + 1.e-4f;
    if (!(h2 > min_h * min_h)) return false;
    const float h = sqrtf(h2);
    const float inv_h = 1.f / h;
    const float e1_a = va * inv_h;
    const float e1_y = vy * inv_h;
    const float e2_a = -e1_y;
    const float e2_y = e1_a;
    const float ps = along_z ? p.z : p.x;
    const float t0 = atan2f(-hl - ps, h);
    const float t1 = atan2f( hl - ps, h);
    const float dt = t1 - t0;
    if (!(dt > 1.e-6f)) return false;

    const float theta = t0 + u_s * dt;
    const float s = clamp(ps + h * tanf(theta), -hl, hl);
    const float ds = s - ps;
    const float p_s = h / (dt * (h2 + ds * ds));

    const float sin_local = 2.f * u_phi - 1.f;
    const float cos_local = sqrtf(hi(0.f, 1.f - sin_local * sin_local));
    if (!(cos_local > 0.f)) return false;

    const float n_a = e1_a * cos_local + e2_a * sin_local;
    const float n_y = e1_y * cos_local + e2_y * sin_local;
    const float p_A = p_s * (0.5f * cos_local / edge_lamp_r);
    if (!(p_A > 0.f && acg_svgf_cuda::gpu_isfinite(p_A))) return false;

    out_s_coord = s;
    out_sin_phi = n_y;
    out_cos_phi = n_a;
    out_flags = kResFlagValid | ((n_a < 0.f) ? kResFlagNegCos : 0u);
    out_p_A = p_A;
    return true;
}

// Unoccluded integrand evaluation F(x, y) = f_r(x, wi, wo) * L_e * G(x, y) and p_hat = luma(F).
struct LedTargetEval {
    Vec F{};
    float p_hat = 0.f;
    float bsdf_pdf = 0.f;
    CylinderSampleGeom geom{};
};

template<bool NeedBsdfPdf = false>
ACG_HD inline LedTargetEval eval_led_target(
    int light_id,
    float s_coord,
    float sin_phi,
    float cos_phi,
    std::uint32_t flags,
    Vec p,
    Vec n_shade,
    Vec n_geom,
    Vec wo,
    const acg_scene_detail::Material& m,
    const acg_scene_detail::BrdfView& view) {
    using namespace acg_scene_detail;
    LedTargetEval out{};
    out.geom = eval_cylinder_sample_geom(light_id, s_coord, sin_phi, cos_phi, flags, p, n_shade, n_geom);
    if (!out.geom.valid) return out;
#ifndef ACG_NO_FAST_HOTPATH
    const BrdfEval ev = brdf_eval<NeedBsdfPdf>(m, n_shade, wo, out.geom.wi, out.geom.cos_p, view);
    const Vec f = ev.f;
    out.bsdf_pdf = ev.pdf;
#else
    float bpdf = 0.f;
    const Vec f = brdf(m, n_shade, wo, out.geom.wi, out.geom.cos_p, view, bpdf);
    out.bsdf_pdf = bpdf;
#endif
    const Vec Le = edge_lamp_radiance();
    const Vec F = f * Le * out.geom.G;
    const float ph = acg_svgf_cuda::gpu_luma(F.x, F.y, F.z);
    if (!(ph > 0.f && acg_svgf_cuda::gpu_isfinite(ph))) {
        out.geom.valid = false;
        return out;
    }
    out.F = F;
    out.p_hat = ph;
    return out;
}

// ---- Exported Pure ACG_HD Helper 4: Weighted Reservoir Sampling Update ----

ACG_HD inline bool reservoir_update(
    LedReservoir& r,
    std::uint16_t light_id,
    float s_coord,
    float sin_phi,
    float cos_phi,
    float p_hat,
    std::uint32_t flags,
    float w,
    float u,
    std::uint16_t cand_M = 1u) {
    const std::uint32_t next_M = static_cast<std::uint32_t>(r.M) + static_cast<std::uint32_t>(cand_M);
    r.M = static_cast<std::uint16_t>((next_M > 0xFFFFu) ? 0xFFFFu : next_M);
    if (!(w > 0.f && acg_svgf_cuda::gpu_isfinite(w))) return false;

    const float prev_sum = r.w_sum;
    const float new_sum = prev_sum + w;
    if (!acg_svgf_cuda::gpu_isfinite(new_sum)) return false;
    r.w_sum = new_sum;

    const float u_clamped = acg_svgf_cuda::gpu_clamp(u, 0.f, 0.99999994f);
    if ((r.flags & kResFlagValid) == 0u || prev_sum <= 0.f || (u_clamped * new_sum < w)) {
        r.light_id = light_id;
        r.s_coord = s_coord;
        r.sin_phi = sin_phi;
        r.cos_phi = cos_phi;
        r.p_hat = (p_hat > 0.f && acg_svgf_cuda::gpu_isfinite(p_hat)) ? p_hat : 0.f;
        r.flags = flags | kResFlagValid;
        return true;
    }
    return false;
}

ACG_HD inline bool reservoir_update(
    LedReservoir& r,
    const LedReservoir& cand,
    float p_hat_at_curr,
    float w,
    float u,
    std::uint16_t cand_M = 1u) {
    return reservoir_update(
        r, cand.light_id, cand.s_coord, cand.sin_phi, cand.cos_phi,
        p_hat_at_curr, cand.flags, w, u, cand_M);
}

// Finalize unbiased contribution weight W after streaming candidates.
//   divide_by_M = true:  single-technique / temporal-RIS normalization W = w_sum / (M * p_hat).
//   divide_by_M = false: MIS-normalized RIS (initial multi-LED+BSDF & Pairwise MIS) W = w_sum / p_hat.
ACG_HD inline void finalize_reservoir(LedReservoir& r, bool divide_by_M = true) {
    if ((r.flags & kResFlagValid) == 0u || !(r.p_hat > 0.f && r.w_sum > 0.f) ||
        !acg_svgf_cuda::gpu_isfinite(r.w_sum) || !acg_svgf_cuda::gpu_isfinite(r.p_hat)) {
        r.W = 0.f;
        return;
    }
    const float denom = divide_by_M ? (static_cast<float>(r.M) * r.p_hat) : r.p_hat;
    const float W = (denom > 0.f) ? (r.w_sum / denom) : 0.f;
    r.W = (W > 0.f && acg_svgf_cuda::gpu_isfinite(W)) ? W : 0.f;
}

// ---- Exported Pure ACG_HD Helper 5: Bitterli 2022 Defensive Pairwise MIS ----

ACG_HD inline float pairwise_mis_canonical_base(float M_c, float M_tot) {
    if (!(M_tot > 0.f && M_c > 0.f && acg_svgf_cuda::gpu_isfinite(M_tot) && acg_svgf_cuda::gpu_isfinite(M_c))) {
        return 0.f;
    }
    return M_c / M_tot;
}

// Computes Bitterli 2022 / Lin et al. 2022 Defensive Pairwise MIS weights for one accepted spatial
// neighbor i (confidence M_i) paired against canonical pixel c (confidence M_c), given total
// accepted neighbor confidence M_nb_sum = sum_j M_j and M_tot = M_c + M_nb_sum:
//   out_m_i       = (M_i / M_tot) * (M_nb_sum * p_hat_i(y_i)) / (M_nb_sum * p_hat_i(y_i) + M_c * p_hat_c(y_i))
//   out_m_c_delta = (M_i / M_tot) * (M_c * p_hat_c(y_c))      / (M_nb_sum * p_hat_i(y_c) + M_c * p_hat_c(y_c))
// Canonical total MIS weight is: m_c = (M_c / M_tot) + sum_i out_m_c_delta.
// Exact partition-of-unity invariant: for any sample y with p_hat_c(y) > 0,
//   m_c(y) + sum_{i=1..k} m_i(y) == 1 identically, with zero division by zero and zero NaN/Inf.
ACG_HD inline void pairwise_mis_weight(
    float p_hat_c_at_yi,
    float p_hat_i_at_yi,
    float p_hat_c_at_yc,
    float p_hat_i_at_yc,
    float M_c,
    float M_i,
    float M_nb_sum,
    float M_tot,
    float& out_m_i,
    float& out_m_c_delta) {
    out_m_i = 0.f;
    out_m_c_delta = 0.f;
    if (!(M_tot > 0.f && M_i > 0.f && M_nb_sum > 0.f &&
          acg_svgf_cuda::gpu_isfinite(M_tot) && acg_svgf_cuda::gpu_isfinite(M_i) &&
          acg_svgf_cuda::gpu_isfinite(M_nb_sum))) {
        return;
    }
    const float mc = (M_c > 0.f && acg_svgf_cuda::gpu_isfinite(M_c)) ? M_c : 0.f;
    const float frac_i = M_i / M_tot;

    const float pci = (p_hat_c_at_yi > 0.f && acg_svgf_cuda::gpu_isfinite(p_hat_c_at_yi)) ? p_hat_c_at_yi : 0.f;
    const float pii = (p_hat_i_at_yi > 0.f && acg_svgf_cuda::gpu_isfinite(p_hat_i_at_yi)) ? p_hat_i_at_yi : 0.f;
    const float num_i = M_nb_sum * pii;
    const float den_i = num_i + mc * pci;
    if (den_i > 0.f && num_i > 0.f) {
        const float v = frac_i * (num_i / den_i);
        out_m_i = acg_svgf_cuda::gpu_isfinite(v) ? v : 0.f;
    }

    const float pcc = (p_hat_c_at_yc > 0.f && acg_svgf_cuda::gpu_isfinite(p_hat_c_at_yc)) ? p_hat_c_at_yc : 0.f;
    const float pic = (p_hat_i_at_yc > 0.f && acg_svgf_cuda::gpu_isfinite(p_hat_i_at_yc)) ? p_hat_i_at_yc : 0.f;
    const float num_c = mc * pcc;
    const float den_c = M_nb_sum * pic + num_c;
    if (den_c > 0.f && num_c > 0.f) {
        const float v = frac_i * (num_c / den_c);
        out_m_c_delta = acg_svgf_cuda::gpu_isfinite(v) ? v : 0.f;
    }
}

// ---- Visibility Helpers (Static-Only & SMEM 16-Sphere + Static) ----

ACG_HD inline void init_empty_balls(acg_scene_detail::Balls& b) {
    for (int k = 0; k < 16; ++k) {
        b.c[k] = {0.f, -1000.f, 0.f};
    }
    b.box = {{-1001.f, -1001.f, -1001.f}, {-1000.f, -1000.f, -1000.f}};
    b.tree = nullptr;
    b.from_snapshot = true;
    b.has_quats = false;
    b.inside_room = false;
}

// Exact static-only visibility to a point on LED skip_edge_lamp (NO balls tested!).
// Passes skip_balls=true as a compile-time constant so NVCC dead-code-eliminates BallBVH traversal.
ACG_HD inline float visibility_static_only(
    Vec origin, Vec source, const acg_scene_detail::Balls& empty_balls,
    int stage, int skip_edge_lamp) {
    using namespace acg_scene_detail;
    const Vec delta = source - origin;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1.e-12f)) return 0.f;
    const float dist = sqrtf(d2);
    const float limit = dist - 3.f * eps;
    if (!(limit > eps)) return 1.f;
    const Ray ray{origin, delta * (1.f / dist)};
    const Vec inv = invdir(ray.d);
    const bool test_emitter = (stage == 2) &&
        ((source.y > light_y && origin.y < light_y) || (origin.y > light_y && source.y < light_y));
    bool known_interior = false;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW)
    if constexpr (room_decomp_valid) {
        constexpr float room_margin = 0.001f;
        known_interior = inside_room_point(origin) && inside_room_point_inset(source, room_margin);
    }
#endif
    return visibility_with_inverse(
        ray, inv, limit, empty_balls, stage,
        /*skip_static=*/false, test_emitter, known_interior,
        /*skip_balls=*/true, skip_edge_lamp);
}

// Exact full visibility (16 SMEM spheres + static room/table/other LEDs) geometrically identical
// to acg_scene_detail::visibility_to_light(origin, source, balls, stage, skip_edge_lamp),
// without staging or traversing BallBVH (saves ~25-35 registers).
ACG_HD inline float visibility_to_led_smem(
    Vec origin, Vec source,
    const Vec bc[16], const float br[16],
    const acg_scene_detail::Balls& empty_balls,
    int stage, int skip_edge_lamp) {
    using namespace acg_scene_detail;
    const Vec delta = source - origin;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1.e-12f)) return 0.f;
    const float dist = sqrtf(d2);
    const float limit = dist - 3.f * eps;
    if (!(limit > eps)) return 1.f;
    const Ray ray{origin, delta * (1.f / dist)};

    // Closed-form 16-sphere early-out from SMEM before touching static BVH.
    for (int s = 0; s < 16; ++s) {
        const float rs = br[s];
        if (!(rs > 0.f)) continue;
        float t_hit = 0.f;
        if (sphere_t(ray, bc[s], rs, eps, limit, t_hit)) return 0.f;
    }

    const Vec inv = invdir(ray.d);
    const bool test_emitter = (stage == 2) &&
        ((source.y > light_y && origin.y < light_y) || (origin.y > light_y && source.y < light_y));
    bool known_interior = false;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW)
    if constexpr (room_decomp_valid) {
        constexpr float room_margin = 0.001f;
        known_interior = inside_room_point(origin) && inside_room_point_inset(source, room_margin);
    }
#endif
    return visibility_with_inverse(
        ray, inv, limit, empty_balls, stage,
        /*skip_static=*/false, test_emitter, known_interior,
        /*skip_balls=*/true, skip_edge_lamp);
}

// Closed-form 16-sphere SMEM visibility check (0 BVH traversal, ~100 FLOPs).
// Used by Pass R2 Unbiased Defensive Pairwise MIS to eliminate ball-shadow darkening bias!
ACG_HD inline bool visibility_balls_all_smem(
    Vec origin, Vec source, const Vec bc[16], const float br[16]) {
    using namespace acg_scene_detail;
    const Vec delta = source - origin;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1.e-12f)) return false;
    const float dist = sqrtf(d2);
    const float limit = dist - 3.f * eps;
    if (!(limit > eps)) return true;
    const Ray ray{origin, delta * (1.f / dist)};
    for (int s = 0; s < 16; ++s) {
        const float rs = br[s];
        if (!(rs > 0.f)) continue;
        float t_hit = 0.f;
        if (sphere_t(ray, bc[s], rs, eps, limit, t_hit)) return false;
    }
    return true;
}

// Closed-form sphere-only visibility testing ONLY the set bits of occ_mask (1..3 spheres).
ACG_HD inline float visibility_balls_masked(
    Vec origin, Vec wi, float limit, std::uint16_t occ_mask,
    const Vec bc[16], const float br[16]) {
    using namespace acg_scene_detail;
    if (!(limit > eps) || occ_mask == 0u) return 1.f;
    const Ray ray{origin, wi};
    std::uint32_t m = occ_mask;
    while (m != 0u) {
#ifdef __CUDA_ARCH__
        const int s = __ffs(static_cast<int>(m)) - 1;
#elif defined(_MSC_VER)
        unsigned long idx_s = 0;
        _BitScanForward(&idx_s, m);
        const int s = static_cast<int>(idx_s);
#else
        const int s = __builtin_ctz(m);
#endif
        m &= (m - 1u);
        float t_hit = 0.f;
        if (sphere_t(ray, bc[s], br[s], eps, limit, t_hit)) return 0.f;
    }
    return 1.f;
}

// ---- Per-Pixel Pure ACG_HD Engine Cores (Shared 1:1 by CUDA Kernels & CPU/EMU) ----

// One-time static material cache builder pixel (for Mode::RestirDI and shared by bake).
ACG_HD inline void build_static_mat_cache_pixel(
    int x, int y, int w, int h, float footprint, int stage,
    const acg_scene_detail::Balls& empty_balls,
    StaticMatCache* out_mat_cache) {
    using namespace acg_scene_detail;
    if (!out_mat_cache || x < 0 || x >= w || y < 0 || y >= h) return;
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x);
    const Ray ray = camera_guide(camera_plane(static_cast<float>(x) + 0.5f,
                                              static_cast<float>(y) + 0.5f, w, h, footprint), stage);
    Hit hit{};
    if (!intersect_primary_static(ray, stage, eps, far_t, hit)) {
        out_mat_cache[idx] = StaticMatCache{};
        return;
    }
    if (hit.mat == Lamp || hit.mat == EdgeLamp || hit.mat == Grille) {
        out_mat_cache[idx] = StaticMatCache{};
        return;
    }
    const Vec p = ray.o + ray.d * hit.t;
    const Vec wo = -ray.d;
    const float ncos = dot(wo, hit.normal);
    const bool front = (ncos > 0.f);
    const Vec geometric = front ? hit.normal : -hit.normal;
    const float fp = (0.5f * footprint) / hi(0.20f, fabsf(ncos));
    const Material m = material(hit, p, empty_balls, 0.f, stage, fp, 0.f);
    const Vec n = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, front) : geometric;

    std::uint8_t hmask = 0u;
    const Vec origin = p + geometric * eps;
    bool in_floor_umbra = false;
    if constexpr (phys_edge_lights_enabled && floor_led_umbra_rect_valid) {
        if (stage == 2 && origin.y >= room_min_y && origin.y < -0.5f &&
            fabsf(origin.x) <= kFloorLedUmbraX && fabsf(origin.z) <= kFloorLedUmbraZ) {
            in_floor_umbra = true;
        }
    }
    if (!in_floor_umbra) {
        for (int e = 0; e < 4; ++e) {
            if (led_above_horizon(e, p, n, geometric)) {
                hmask = static_cast<std::uint8_t>(hmask | (1u << e));
            }
        }
    }
    out_mat_cache[idx] = pack_static_mat_cache(m, n, hmask);
}

// Exact GGX VNDF solid-angle density D(h) * G1(wo) / (4 * n.wo) matching scene.h:brdf_eval
// bit-for-bit without diffuse-term cancellation.
ACG_HD inline float eval_ggx_vndf_pdf(
    Vec n, Vec wo, Vec wi, float cos_p, const acg_scene_detail::BrdfView& view) {
    using namespace acg_scene_detail;
    if (!(view.cosine > 0.f && cos_p > 0.f && view.specular_probability > 0.f)) return 0.f;
    const Vec h_raw = wo + wi;
    const float h2 = dot(h_raw, h_raw);
    if (!(h2 > 1.e-24f)) return 0.f;
    if (!(h2 > 1.e-6f)) {
        const float inv_h = 1.f / sqrtf(h2);
        const float nh = clamp(dot(n, h_raw) * inv_h, 0.f, 1.f);
        const float d = 1.f - (nh * nh) * view.one_minus_a2;
        return view.d_view_factor / (d * d);
    }
    const float nh_raw = hi(dot(n, h_raw), 0.f);
    const float nh_sq = lo(nh_raw * nh_raw, h2);
    const float t = h2 - nh_sq * view.one_minus_a2;
    return (view.d_view_factor * (h2 * h2)) / (t * t);
}

// Exact thin-lens camera ray matching acg_scene_detail::camera(...) bit-for-bit
// (camera_aperture = 0.004f focused at y = radius), driven by explicit 4D
// (jx, jy, u_rad, u_phase) in [0, 1)^4 so pixel XY and lens XY are jointly stratified.
ACG_HD inline acg_scene_detail::Ray make_thin_lens_camera_ray(
    int x, int y, int w, int h, int stage, float pitch,
    float jx, float jy, float u_rad, float u_phase) {
    using namespace acg_scene_detail;
#ifdef ACG_NO_AA
    jx = 0.5f;
    jy = 0.5f;
#endif
    const Ray guide = camera_guide(
        camera_plane(static_cast<float>(x) + jx, static_cast<float>(y) + jy, w, h, pitch),
        stage);
    if (stage == 0) return guide;
    const float rad = camera_aperture * sqrtf(u_rad);
    const float phase = u_phase;
#if defined(ACG_LENS_LUT) && !defined(ACG_PINHOLE)
    const auto direction = azimuth_direction(phase);
    const float u = rad * direction.x;
    const float v = rad * direction.z;
#else
    const SinCos sc = fast_sincos_turn(phase);
    const float u = rad * sc.c;
    const float v = rad * sc.s;
#endif
    Vec lens = {u, (stage == 2) ? (-camera_sin * v) : 0.f, (stage == 2) ? (camera_cos * v) : v};
#ifdef ACG_PINHOLE
    lens = {0.f, 0.f, 0.f};
#endif
#if !defined(ACG_NO_FAST_HOTPATH)
    constexpr float focus_stage2 = (camera_height - radius) / camera_cos;
    constexpr float focus_stage1 = camera_height - radius;
    const float focus = (stage == 2) ? focus_stage2 : focus_stage1;
#else
    const float focus = (camera_height - radius) / (-guide.d.y);
#endif
#if (defined(ACG_LENS_RADIAL) || !defined(ACG_NO_FAST_HOTPATH)) && !defined(ACG_PINHOLE)
    constexpr float inverse_focus = 1.f / (camera_height - radius);
    const float inverse = (stage == 2) ? (inverse_focus * camera_cos) : inverse_focus;
    const float aperture_ratio = rad * inverse;
    const float correction = 1.f - 0.5f * aperture_ratio * aperture_ratio;
    return {guide.o + lens, (guide.d * focus - lens) * (inverse * correction)};
#else
    return {guide.o + lens, unit(guide.d * focus - lens)};
#endif
}

// Fast primary static intersection using outlined intersect_primary_static_fast when enabled
// (keeps LedBake register & stack budgets minimal while supporting arbitrary t0 > eps).
ACG_HD inline bool intersect_primary_static_bake(
    acg_scene_detail::Ray r, int stage, float t0, float t1, acg_scene_detail::Hit& h) {
    using namespace acg_scene_detail;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
#ifndef ACG_NO_PRIMARY_SLATE
    if (stage == 2) {
        const float depth = primary_slate_cross_depth_lazy(r, t0, t1);
        if (depth < t1) {
            record(h, depth, {0.f, 1.f, 0.f}, Felt, BoredBlock);
            return true;
        }
    }
#endif
    return intersect_primary_static_fast(r, invdir(r.d), stage, t0, t1, h);
#else
    return intersect_primary_static(r, stage, t0, t1, h);
#endif
}

// One-time static per-LED direct radiance bake (Mode::AnalyticRatio).
// When dof_bake_spp > 1 (Wave-22 4D Thin-Lens DoF Bake):
//   - Traces dof_bake_spp jointly Owen-scrambled 4D Sobol (pixel XY x thin-lens aperture XY)
//     camera rays matching acg_scene_detail::camera (camera_aperture = 0.004f focused at y = radius).
//   - Transparent Grille holes (coverage(p)) continue traversal to underlying geometry.
//   - Direct Lamp/EdgeLamp self-emission hits contribute 0 reflected LED direct radiance so
//     mixed pixels naturally scale by (1 - alpha_led) when normalizing by dof_bake_spp.
//   - Populates out_mat_cache from the canonical center ray (x + 0.5, y + 0.5) and certifies
//     kStaticVisPureTimber when the center ray and ALL dof_bake_spp DoF rays hit front-facing
//     Timber with dot(hit.normal, center_n) > 0.85f (zero EdgeLamp hits).
// When dof_bake_spp <= 1 (legacy default = 0):
//   - 100% bit-exact legacy behavior: 2x2 pinhole AA subpixels when mis_supersample == true
//     (center pixel only with 16x4 area strata when mis_supersample == false).
ACG_HD inline void bake_static_led_pixel(
    int x, int y, int w, int h, float footprint, int stage,
    const acg_scene_detail::Balls& empty_balls,
    StaticLedRadiance16* out_static_led,
    std::uint8_t* out_static_vis_flag,
    StaticMatCache* out_mat_cache,
    bool mis_supersample = true,
    int dof_bake_spp = 0) {
    using namespace acg_scene_detail;
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x);

    // Scalar per-LED accumulators keep all 12 floats in registers (0B local array stack).
    Vec e_rad0{0.f, 0.f, 0.f};
    Vec e_rad1{0.f, 0.f, 0.f};
    Vec e_rad2{0.f, 0.f, 0.f};
    Vec e_rad3{0.f, 0.f, 0.f};
    int valid_sub = 0;

    const std::uint32_t px_hash = hash32(
        static_cast<std::uint32_t>(x) * 0x9e3779b9u ^
        hash32(static_cast<std::uint32_t>(y) * 0x85ebca6bu + 0x243f6a88u));

    const int n_ax = mis_supersample ? kStaticBakeMisAxialStrata : kStaticBakeAxialStrata;
    constexpr int n_az = kStaticBakeAzimStrata;
    const float inv_ax = mis_supersample
        ? (1.f / static_cast<float>(kStaticBakeMisAxialStrata))
        : (1.f / static_cast<float>(kStaticBakeAxialStrata));
    constexpr float inv_az = 1.f / static_cast<float>(n_az);
    const float n_area_f = static_cast<float>(n_ax * n_az);
    constexpr float n_bsdf_f = static_cast<float>(kStaticBakeMisBsdfSpp);
    constexpr float inv_bsdf = 1.f / n_bsdf_f;

    const bool use_dof = (dof_bake_spp > 1);
    const int sp_begin = use_dof ? -1 : (mis_supersample ? 0 : 4);
    const int sp_end   = use_dof ? dof_bake_spp : 5;
    const std::uint32_t dof_seed = hash32(px_hash ^ 0x517cc1b7u);
    bool pure_timber_all = false;
    Vec center_n{0.f, 1.f, 0.f};
    Vec center_p{0.f, 0.f, 0.f};

    // Unified loop keeps ONE syntactic call site for intersect_primary_static_bake/material.
    // Legacy (use_dof == false): sp=0..3 are 2x2 pinhole subpixels; sp=4 is center (mat_cache & fallback).
    // DoF    (use_dof == true):  sp=-1 is center (mat_cache & center_n); sp=0..dof_bake_spp-1 are 4D thin-lens rays.
    for (int sp = sp_begin; sp < sp_end; ++sp) {
        const bool is_center = use_dof ? (sp == -1) : (sp == 4);
        if (!use_dof && is_center && mis_supersample && valid_sub > 0 && out_mat_cache == nullptr) break;

        Ray ray{};
        if (use_dof && !is_center) {
            const float jx      = primary_sobol_owen(static_cast<std::uint32_t>(sp), 0, dof_seed);
            const float jy      = primary_sobol_owen(static_cast<std::uint32_t>(sp), 1, dof_seed);
            const float u_rad   = primary_sobol_owen(static_cast<std::uint32_t>(sp), 2, dof_seed);
            const float u_phase = primary_sobol_owen(static_cast<std::uint32_t>(sp), 3, dof_seed);
            ray = make_thin_lens_camera_ray(x, y, w, h, stage, footprint, jx, jy, u_rad, u_phase);
        } else {
            const float ox = is_center ? 0.5f : ((sp & 1) ? 0.75f : 0.25f);
            const float oy = is_center ? 0.5f : ((sp & 2) ? 0.75f : 0.25f);
            ray = camera_guide(camera_plane(static_cast<float>(x) + ox,
                                            static_cast<float>(y) + oy, w, h, footprint), stage);
        }

        Hit hit{};
        bool found = false;
        const int max_g_iter = (use_dof && !is_center) ? 4 : 1;
        float t0 = eps;
        for (int g_iter = 0; g_iter < max_g_iter; ++g_iter) {
            found = intersect_primary_static_bake(ray, stage, t0, far_t, hit);
            if (!found || !use_dof || is_center || hit.mat != Grille) break;
            const float cov = coverage(ray.o + ray.d * hit.t);
            if (cov >= 1.f) break;
            const float u_cov = (g_iter == 0)
                ? primary_sobol_owen(static_cast<std::uint32_t>(sp), 4, dof_seed)
                : static_cast<float>(hash32(dof_seed ^ (static_cast<std::uint32_t>(sp * 17 + g_iter) * 0x9e3779b9u)) >> 8) * 0x1p-24f;
            if (u_cov < cov) break;
            t0 = hit.t + eps;
            found = false;
        }

        const bool skip_hit = !found || hit.mat == Lamp || hit.mat == EdgeLamp ||
                              ((!use_dof || is_center) && hit.mat == Grille);
        if (skip_hit) {
            if (is_center && out_mat_cache) out_mat_cache[idx] = StaticMatCache{};
            if (use_dof) pure_timber_all = false;
            continue;
        }

        const Vec p = ray.o + ray.d * hit.t;
        const Vec wo = -ray.d;
        const float ncos = dot(wo, hit.normal);
        const bool front = (ncos > 0.f);
        const Vec geometric = front ? hit.normal : -hit.normal;

        if (use_dof) {
            if (is_center) {
                if (hit.mat == Timber && front) {
                    pure_timber_all = true;
                    center_n = geometric;
                    center_p = p;
                } else {
                    pure_timber_all = false;
                }
            } else if (pure_timber_all) {
                const float plane_off = fabsf(dot(p - center_p, center_n));
                if (hit.mat != Timber || !front || !(dot(hit.normal, center_n) > 0.85f) ||
                    !(plane_off <= 0.005f)) {
                    pure_timber_all = false;
                }
            }
            if (is_center && out_mat_cache == nullptr) continue;
        }

        const float fp = (0.5f * footprint) / hi(0.20f, fabsf(ncos));
        const Material m = material(hit, p, empty_balls, 0.f, stage, fp, 0.f);
        const Vec n = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, front) : geometric;
        const Vec origin = p + geometric * eps;

        bool in_floor_umbra = false;
        if constexpr (phys_edge_lights_enabled && floor_led_umbra_rect_valid) {
            if (stage == 2 && origin.y >= room_min_y && origin.y < -0.5f &&
                fabsf(origin.x) <= kFloorLedUmbraX && fabsf(origin.z) <= kFloorLedUmbraZ) {
                in_floor_umbra = true;
            }
        }

        std::uint8_t sub_hor_bits = 0u;
        if (!in_floor_umbra) {
            for (int e = 0; e < 4; ++e) {
                if (led_above_horizon(e, p, n, geometric)) {
                    sub_hor_bits = static_cast<std::uint8_t>(sub_hor_bits | (1u << e));
                }
            }
        }

        if (is_center && out_mat_cache) {
            out_mat_cache[idx] = pack_static_mat_cache(m, n, sub_hor_bits);
        }

        const bool eval_led = use_dof ? !is_center : (!is_center || (valid_sub == 0));
        if (!eval_led) continue;
        ++valid_sub;

        if constexpr (phys_edge_lights_enabled) {
            if (!in_floor_umbra && stage == 2 && sub_hor_bits != 0u) {
                const BrdfView view = prepare_brdf_view(m, n, wo);
                const Vec Le = edge_lamp_radiance();
                const bool use_bsdf_mis = mis_supersample &&
                    (m.rough < 0.5f) && (peak(m.f0) > 0.01f) && (view.specular_probability > 0.f);
                const std::uint32_t sub_hash = (mis_supersample || use_dof)
                    ? hash32(px_hash ^ (static_cast<std::uint32_t>(sp + 1) * 0x27d4eb2du))
                    : px_hash;
                std::uint8_t area_led_mask = 0u;

                for (int e = 0; e < 4; ++e) {
                    if (((sub_hor_bits >> e) & 1u) == 0u) continue;

                    const bool along_z = (e < 2);
                    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
                    const float ca = along_z ? ((e == 0) ? rail_x : -rail_x)
                                             : ((e == 2) ? rail_z : -rail_z);
                    const float va = (along_z ? p.x : p.z) - ca;
                    const float vy = p.y - edge_light_y;
                    const float h2 = va * va + vy * vy;
                    constexpr float min_h = edge_lamp_r + 1.e-4f;
                    if (!(h2 > min_h * min_h)) continue;
                    const float h_perp = sqrtf(h2);
                    const float inv_h = 1.f / h_perp;
                    const float e1_a = va * inv_h;
                    const float e1_y = vy * inv_h;
                    const float ps = along_z ? p.z : p.x;
                    const float t0 = atan2f(-hl - ps, h_perp);
                    const float t1 = atan2f( hl - ps, h_perp);
                    const float dt = t1 - t0;
                    if (!(dt > 1.e-6f)) continue;

                    area_led_mask = static_cast<std::uint8_t>(area_led_mask | (1u << e));
                    const std::uint32_t seed_e = hash32(sub_hash ^ (static_cast<std::uint32_t>(e + 1) * 0x517cc1b7u));
                    Vec acc{0.f, 0.f, 0.f};
                    for (int ks = 0; ks < n_ax; ++ks) {
                        for (int kp = 0; kp < n_az; ++kp) {
                            const std::uint32_t cell_h = hash32(seed_e ^ static_cast<std::uint32_t>((ks << 4) | kp));
                            const float js = static_cast<float>((cell_h >> 8) & 0xFFFFu) * 0x1p-16f;
                            const float jp = static_cast<float>((hash32(cell_h ^ 0x6a09e667u) >> 8) & 0xFFFFu) * 0x1p-16f;
                            const float u_s = (static_cast<float>(ks) + js) * inv_ax;
                            const float u_phi = (static_cast<float>(kp) + jp) * inv_az;

                            const float s = clamp(ps + h_perp * tanf(t0 + u_s * dt), -hl, hl);
                            const float ds = s - ps;
                            const float p_s = h_perp / (dt * (h2 + ds * ds));
                            const float sin_l = 2.f * u_phi - 1.f;
                            const float cos_l_az = sqrtf(hi(0.f, 1.f - sin_l * sin_l));
                            if (!(cos_l_az > 0.f)) continue;
                            const float n_a = e1_a * cos_l_az - e1_y * sin_l;
                            const float n_y = e1_y * cos_l_az + e1_a * sin_l;
                            const Vec n_l = along_z ? Vec{n_a, n_y, 0.f} : Vec{0.f, n_y, n_a};
                            const Vec q = along_z
                                ? Vec{ca + edge_lamp_r * n_a, edge_light_y + edge_lamp_r * n_y, s}
                                : Vec{s, edge_light_y + edge_lamp_r * n_y, ca + edge_lamp_r * n_a};

                            const Vec delta = q - p;
                            const float nd = dot(n, delta);
                            if (!(nd > 0.f) || dot(geometric, delta) < 0.f) continue;
                            const float nl_neg = -dot(n_l, delta);
                            if (!(nl_neg > 0.f)) continue;
                            const float d2 = dot(delta, delta);
                            if (!(d2 > 1.e-8f)) continue;

                            const float inv_dist = 1.f / sqrtf(d2);
                            const Vec wi = delta * inv_dist;
                            const float cos_p = nd * inv_dist;
                            const float cos_l = nl_neg * inv_dist;
                            const float p_A = p_s * (0.5f * cos_l_az / edge_lamp_r);
                            const float inv_lp = cos_l / (d2 * n_area_f * p_A);
                            float w_mis = 1.f;
                            if (use_bsdf_mis) {
                                const float p_ggx = eval_ggx_vndf_pdf(n, wo, wi, cos_p, view);
                                const float u_m = (n_bsdf_f * p_ggx) * inv_lp;
                                w_mis = (u_m < 1.e15f) ? (1.f / (1.f + u_m * u_m)) : 0.f;
                            }
                            const float scale = cos_p * w_mis * inv_lp;
                            if (!(scale > 0.f && acg_svgf_cuda::gpu_isfinite(scale))) continue;

#ifndef ACG_NO_FAST_HOTPATH
                            const Vec f = brdf_eval<false>(m, n, wo, wi, cos_p, view).f;
#else
                            float tmp_pdf = 0.f;
                            const Vec f = brdf(m, n, wo, wi, cos_p, view, tmp_pdf);
#endif
                            const Vec unocc = f * Le * scale;
                            if (!(peak(unocc) > 0.f)) continue;

                            // Compute unocc before visibility_static_only so sample geometry is dead across call.
                            const float vis = visibility_static_only(origin, q, empty_balls, stage, e);
                            if (vis > 0.f) {
                                acc = acc + unocc * vis;
                            }
                        }
                    }
                    if (e == 0) e_rad0 = e_rad0 + acc;
                    else if (e == 1) e_rad1 = e_rad1 + acc;
                    else if (e == 2) e_rad2 = e_rad2 + acc;
                    else e_rad3 = e_rad3 + acc;
                }

                // 8-sample Owen-stratified GGX VNDF Power-Heuristic MIS complement for glossy surfaces.
                if (use_bsdf_mis) {
                    const std::uint32_t bsdf_seed1 = hash32(sub_hash ^ 0x9e3779b9u);
                    const std::uint32_t bsdf_seed2 = hash32(sub_hash ^ 0xbb67ae85u);
                    const float j_u1 = static_cast<float>(bsdf_seed1 >> 8) * 0x1p-24f;
                    for (int kb = 0; kb < kStaticBakeMisBsdfSpp; ++kb) {
                        const float u1 = (static_cast<float>(kb) + j_u1) * inv_bsdf;
                        const float u2 = owen_radical_inv(static_cast<std::uint32_t>(kb), bsdf_seed2);
                        const Vec wi = sample_direction_uv(n, wo, m.rough, 1.f, 0.f, u1, u2);
                        const float cos_p = dot(n, wi);
                        if (!(cos_p > 0.f && dot(geometric, wi) > 0.f)) continue;

                        Hit eh{};
                        eh.t = far_t;
                        eh.mat = Felt;
                        eh.id = -1;
                        intersect_edge_lamps<true>(Ray{origin, wi}, eps, eh);
                        if (!(eh.t < far_t && eh.mat == EdgeLamp && eh.id >= 0 && eh.id < 4)) continue;

                        const int e_hit = eh.id;
                        const Vec q_hit = origin + wi * eh.t;
                        const Vec n_l = eh.normal;
                        const float cos_l = -dot(n_l, wi);
                        if (!(cos_l > 0.f)) continue;
                        const Vec delta = q_hit - p;
                        const float d2 = dot(delta, delta);
                        if (!(d2 > 1.e-8f)) continue;

                        const float p_ggx = eval_ggx_vndf_pdf(n, wo, wi, cos_p, view);
                        if (!(p_ggx > 1.e-12f && acg_svgf_cuda::gpu_isfinite(p_ggx))) continue;

                        float w_mis = 1.f;
                        if (((area_led_mask >> e_hit) & 1u) != 0u) {
                            const float p_A = eval_edge_lamp_area_pdf(p, q_hit, n_l, e_hit);
                            if (p_A > 0.f) {
                                const float inv_lp = cos_l / (d2 * n_area_f * p_A);
                                const float r = (n_bsdf_f * p_ggx) * inv_lp;
                                if (r < 1.e15f) {
                                    const float r2 = r * r;
                                    w_mis = r2 / (1.f + r2);
                                }
                            }
                        }
                        const float scale = (cos_p * w_mis) / (n_bsdf_f * p_ggx);
                        if (!(scale > 0.f && acg_svgf_cuda::gpu_isfinite(scale))) continue;

#ifndef ACG_NO_FAST_HOTPATH
                        const Vec f = brdf_eval<false>(m, n, wo, wi, cos_p, view).f;
#else
                        float tmp_pdf = 0.f;
                        const Vec f = brdf(m, n, wo, wi, cos_p, view, tmp_pdf);
#endif
                        const Vec unocc = f * Le * scale;
                        if (!(peak(unocc) > 0.f)) continue;

                        const float vis = visibility_static_only(origin, q_hit, empty_balls, stage, e_hit);
                        if (vis > 0.f) {
                            const Vec contrib = unocc * vis;
                            if (e_hit == 0) e_rad0 = e_rad0 + contrib;
                            else if (e_hit == 1) e_rad1 = e_rad1 + contrib;
                            else if (e_hit == 2) e_rad2 = e_rad2 + contrib;
                            else e_rad3 = e_rad3 + contrib;
                        }
                    }
                }
            }
        }
    }

    Vec e_rad[4] = {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}};
    std::uint8_t vis_bits = 0u;
    const int norm_count = use_dof ? dof_bake_spp : valid_sub;
    if (norm_count > 0 && valid_sub > 0) {
        const float inv_sub = 1.f / static_cast<float>(norm_count);
        const Vec raw[4] = {e_rad0 * inv_sub, e_rad1 * inv_sub, e_rad2 * inv_sub, e_rad3 * inv_sub};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (acg_svgf_cuda::gpu_luma(raw[e].x, raw[e].y, raw[e].z) > 1.e-7f) {
                e_rad[e] = raw[e];
                vis_bits = static_cast<std::uint8_t>(vis_bits | (1u << e));
            }
        }
    }
    if (use_dof && pure_timber_all) {
        vis_bits = static_cast<std::uint8_t>(vis_bits | kStaticVisPureTimber);
    }

    if (out_static_led) out_static_led[idx] = pack_static_led(e_rad);
    if (out_static_vis_flag) out_static_vis_flag[idx] = vis_bits;
}

// Mode 1 (AnalyticRatio) per-pixel evaluator (pure ACG_HD, ZERO BVH traversal).
// When PrecomputedOwned=true, reads in_led_owned[idx] directly (skipping the 3x3 G-buffer
// neighborhood scan and never writing out_led_owned) so eval_led_analytic_kernel can overlap
// safely on stream_glass concurrently with neyman & wavefront reading d_led_owned_ on stream 0.
template<bool PrecomputedOwned = false>
ACG_HD inline void eval_led_analytic_pixel(
    int x, int y, int w, int h, float footprint, int stage,
    const Vec bc[16], const float br[16],
    const acg_svgf::GBufferPixel* gbuf,
    const std::uint8_t* ball_halo,
    const std::uint8_t* disocclude,
    const std::uint8_t* edge_wake_mask,
    const StaticLedRadiance16* static_led,
    const std::uint8_t* static_vis_flag,
    const StaticMatCache* mat_cache,
    std::uint32_t frame_idx,
    std::uint32_t seed,
    float* out_led_direct,
    std::uint8_t* out_led_owned,
    bool relax_static_seams = false,
    const std::uint8_t* in_led_owned = nullptr) {
    using namespace acg_scene_detail;
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x);

    if constexpr (!phys_edge_lights_enabled) {
        (void)footprint; (void)stage; (void)bc; (void)br; (void)gbuf; (void)ball_halo;
        (void)disocclude; (void)edge_wake_mask; (void)static_led; (void)static_vis_flag;
        (void)mat_cache; (void)frame_idx; (void)seed; (void)relax_static_seams;
        (void)in_led_owned;
        if constexpr (!PrecomputedOwned) {
            if (out_led_owned) out_led_owned[idx] = 0u;
        } else {
            (void)out_led_owned;
        }
        if (out_led_direct) {
            out_led_direct[3u * idx + 0u] = 0.f;
            out_led_direct[3u * idx + 1u] = 0.f;
            out_led_direct[3u * idx + 2u] = 0.f;
        }
        return;
    } else {
        std::uint8_t vis_flag = 0u;
        std::uint8_t owned = 0u;
        if constexpr (PrecomputedOwned) {
            (void)ball_halo;
            (void)out_led_owned;
            (void)relax_static_seams;
            owned = (stage == 2 && static_led && static_vis_flag && in_led_owned)
                ? in_led_owned[idx]
                : 0u;
            if (!owned) {
                if (out_led_direct) {
                    out_led_direct[3u * idx + 0u] = 0.f;
                    out_led_direct[3u * idx + 1u] = 0.f;
                    out_led_direct[3u * idx + 2u] = 0.f;
                }
                return;
            }
            vis_flag = static_vis_flag[idx];
        } else {
            (void)in_led_owned;
            vis_flag = (static_vis_flag != nullptr) ? static_vis_flag[idx] : 0u;
            const bool pure_timber_dof = (vis_flag & kStaticVisPureTimber) != 0u;
            owned = (stage == 2 && static_led && static_vis_flag)
                ? is_led_owned_pixel(x, y, w, h, gbuf, ball_halo, relax_static_seams, pure_timber_dof)
                : 0u;
            if (out_led_owned) out_led_owned[idx] = owned;
            if (!owned) {
                if (out_led_direct) {
                    out_led_direct[3u * idx + 0u] = 0.f;
                    out_led_direct[3u * idx + 1u] = 0.f;
                    out_led_direct[3u * idx + 2u] = 0.f;
                }
                return;
            }
        }

        if ((vis_flag & kStaticVisLedMask) == 0u) {
            if (out_led_direct) {
                out_led_direct[3u * idx + 0u] = 0.f;
                out_led_direct[3u * idx + 1u] = 0.f;
                out_led_direct[3u * idx + 2u] = 0.f;
            }
            return;
        }

        const acg_svgf::GBufferPixel& gp = gbuf[idx];
        Vec p{}, wo{};
        reconstruct_world_point_wo(x, y, w, h, footprint, stage, gp.depth, gp.mesh_id, p, wo);
        const Vec geometric{gp.nx, gp.ny, gp.nz};
        const Vec origin = p + geometric * eps;

        const StaticLedRadiance16 sl = static_led[idx];
        const std::uint8_t dis = disocclude ? disocclude[idx] : 0u;
        const std::uint8_t ewm = edge_wake_mask ? static_cast<std::uint8_t>(edge_wake_mask[idx] & 0x0Fu) : 0u;

        // Lazy-load StaticMatCache ONLY if at least one LED hits the dynamic ball penumbra path.
        bool mat_loaded = false;
        bool has_mat = false;
        Material m{};
        Vec n_shade = geometric;
        BrdfView view{};

        float acc_r = 0.f, acc_g = 0.f, acc_b = 0.f;

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (((vis_flag >> e) & 1u) == 0u) continue;
            const Vec E_stat = unpack_static_led(sl, e);
            const std::uint16_t occ_mask = build_led_ball_occ_mask(p, e, bc, br);

            if (occ_mask == 0u) {
                // Fast certified path (~80-88% of (px, LED) pairs): ZERO shadow rays, ZERO variance!
                acc_r += E_stat.x;
                acc_g += E_stat.y;
                acc_b += E_stat.z;
                continue;
            }

            // Dynamic ball penumbra path: Heitz 2018 Ratio Estimator against ONLY occ_mask spheres.
            if (!mat_loaded) {
                mat_loaded = true;
                if (mat_cache != nullptr && (mat_cache[idx].flags & kMatFlagValid) != 0u) {
                    unpack_static_mat_cache(mat_cache[idx], m, n_shade);
                    view = prepare_brdf_view(m, n_shade, wo);
                    has_mat = true;
                }
            }

            const bool along_z = (e < 2);
            const float hl = along_z ? edge_line_half_z : edge_line_half_x;
            const float ca = along_z ? ((e == 0) ? rail_x : -rail_x)
                                     : ((e == 2) ? rail_z : -rail_z);
            const float va = (along_z ? p.x : p.z) - ca;
            const float vy = p.y - edge_light_y;
            const float h2 = va * va + vy * vy;
            constexpr float min_h = edge_lamp_r + 1.e-4f;
            if (!(h2 > min_h * min_h)) {
                acc_r += E_stat.x;
                acc_g += E_stat.y;
                acc_b += E_stat.z;
                continue;
            }
            const float h_perp = sqrtf(h2);
            const float inv_h = 1.f / h_perp;
            const float e1_a = va * inv_h;
            const float e1_y = vy * inv_h;
            const float e2_a = -e1_y;
            const float e2_y = e1_a;
            const float ps = along_z ? p.z : p.x;
            const float t0 = atan2f(-hl - ps, h_perp);
            const float t1 = atan2f( hl - ps, h_perp);
            const float dt = t1 - t0;
            if (!(dt > 1.e-6f)) {
                acc_r += E_stat.x;
                acc_g += E_stat.y;
                acc_b += E_stat.z;
                continue;
            }

            const bool in_wake = ((((ewm >> e) & 1u) != 0u) ||
                                  ((dis & (acg_svgf::kDisWakeMask | acg_svgf::kDisWakeEdgePen)) != 0u));
            const int n_pen = in_wake ? kAnalyticWakePenumbraSpp : kAnalyticPenumbraSpp;
            const float inv_n = 1.f / static_cast<float>(n_pen);

            const FirstSample fs{
                0u,
                seed ^ (static_cast<std::uint32_t>(e + 1) * 0x9e3779b9u),
                false,
                1u,
                static_cast<std::uint16_t>(x & 0xFFFF),
                static_cast<std::uint16_t>(y & 0xFFFF),
                static_cast<std::uint16_t>(frame_idx & 0xFFFFu),
            };
            const float j_s = static_cast<float>(stbn_shift_u32(fs, StbnEmitterX) >> 8) * 0x1p-24f;
            const std::uint32_t phi_seed = stbn_shift_u32(fs, StbnEmitterZ) ^
                hash32(static_cast<std::uint32_t>(x) * 0x45d9f3bu ^
                       static_cast<std::uint32_t>(y) * 0x27d4eb2du ^
                       (static_cast<std::uint32_t>(e) * 0x165667b1u) ^ seed);

            float sum_w = 0.f;
            float sum_w_vis = 0.f;
            for (int k = 0; k < n_pen; ++k) {
                const float u_s = (static_cast<float>(k) + j_s) * inv_n;
                const float u_phi = owen_radical_inv(static_cast<std::uint32_t>(k), phi_seed);
                const float s = clamp(ps + h_perp * tanf(t0 + u_s * dt), -hl, hl);
                const float ds = s - ps;
                const float p_s = h_perp / (dt * (h2 + ds * ds));
                const float sin_l = 2.f * u_phi - 1.f;
                const float cos_l_az = sqrtf(hi(0.f, 1.f - sin_l * sin_l));
                if (!(cos_l_az > 0.f)) continue;
                const float n_a = e1_a * cos_l_az + e2_a * sin_l;
                const float n_y = e1_y * cos_l_az + e2_y * sin_l;
                const Vec n_l = along_z ? Vec{n_a, n_y, 0.f} : Vec{0.f, n_y, n_a};
                const Vec q = along_z
                    ? Vec{ca + edge_lamp_r * n_a, edge_light_y + edge_lamp_r * n_y, s}
                    : Vec{s, edge_light_y + edge_lamp_r * n_y, ca + edge_lamp_r * n_a};

                const Vec delta = q - p;
                const float nd = dot(n_shade, delta);
                if (!(nd > 0.f) || dot(geometric, delta) < 0.f) continue;
                const float nl_neg = -dot(n_l, delta);
                if (!(nl_neg > 0.f)) continue;
                const float d2 = dot(delta, delta);
                if (!(d2 > 1.e-8f)) continue;

                const float dist = sqrtf(d2);
                const float inv_dist = 1.f / dist;
                const Vec wi = delta * inv_dist;
                const float cos_p = nd * inv_dist;
                const float cos_l = nl_neg * inv_dist;
                const float p_A = p_s * (0.5f * cos_l_az / edge_lamp_r);
                if (!(p_A > 0.f)) continue;

                float w_k = (cos_p * cos_l) / (d2 * p_A);
                if (has_mat) {
#ifndef ACG_NO_FAST_HOTPATH
                    const Vec f = brdf_eval<false>(m, n_shade, wo, wi, cos_p, view).f;
#else
                    float tmp_pdf = 0.f;
                    const Vec f = brdf(m, n_shade, wo, wi, cos_p, view, tmp_pdf);
#endif
                    w_k *= acg_svgf_cuda::gpu_luma(f.x, f.y, f.z);
                }
                if (!(w_k > 0.f && acg_svgf_cuda::gpu_isfinite(w_k))) continue;

                const float v_ball = visibility_balls_masked(origin, wi, dist - 3.f * eps, occ_mask, bc, br);
                sum_w += w_k;
                if (v_ball > 0.f) sum_w_vis += w_k;
            }

            const float ratio = (sum_w > 1.e-12f)
                ? acg_svgf_cuda::gpu_clamp(sum_w_vis / sum_w, 0.f, 1.f)
                : 1.f;
            acc_r += E_stat.x * ratio;
            acc_g += E_stat.y * ratio;
            acc_b += E_stat.z * ratio;
        }

        if (out_led_direct) {
            out_led_direct[3u * idx + 0u] = acg_svgf_cuda::gpu_isfinite(acc_r) && acc_r > 0.f ? acc_r : 0.f;
            out_led_direct[3u * idx + 1u] = acg_svgf_cuda::gpu_isfinite(acc_g) && acc_g > 0.f ? acc_g : 0.f;
            out_led_direct[3u * idx + 2u] = acg_svgf_cuda::gpu_isfinite(acc_b) && acc_b > 0.f ? acc_b : 0.f;
        }
    }
}

// Mode 2 (RestirDI) Pass R1: led_owned + initial MIS-RIS (8 cylinder + optional 1 BSDF on glossy)
// + 1 initial visibility ray + 3-layer wake-guarded temporal reuse (M_cap = 16).
// Uses ONE syntactic visibility_to_led_smem call site (looping pass=0..1) so NVCC never duplicates
// static BVH traversal registers across initial and temporal visibility checks!
ACG_HD inline void restir_di_init_temporal_pixel(
    int x, int y, int w, int h, float footprint, int stage,
    const Vec bc[16], const float br[16],
    const acg_scene_detail::Balls& empty_balls,
    const acg_svgf::GBufferPixel* gbuf,
    const std::uint8_t* ball_halo,
    const std::uint8_t* disocclude,
    const std::uint8_t* edge_wake_mask,
    const StaticMatCache* mat_cache,
    const LedReservoir* prev_res,
    bool has_prev,
    std::uint32_t frame_idx,
    std::uint32_t seed,
    LedReservoir* out_temp_res,
    std::uint8_t* out_led_owned,
    bool relax_static_seams = false) {
    using namespace acg_scene_detail;
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x);

    if constexpr (!phys_edge_lights_enabled) {
        (void)footprint; (void)stage; (void)bc; (void)br; (void)empty_balls; (void)gbuf;
        (void)ball_halo; (void)disocclude; (void)edge_wake_mask; (void)mat_cache;
        (void)prev_res; (void)has_prev; (void)frame_idx; (void)seed; (void)relax_static_seams;
        if (out_led_owned) out_led_owned[idx] = 0u;
        if (out_temp_res) out_temp_res[idx] = LedReservoir{};
        return;
    } else {
        const std::uint8_t owned = (stage == 2 && mat_cache != nullptr)
            ? is_led_owned_pixel(x, y, w, h, gbuf, ball_halo, relax_static_seams)
            : 0u;
        if (out_led_owned) out_led_owned[idx] = owned;
        if (!owned) {
            if (out_temp_res) out_temp_res[idx] = LedReservoir{};
            return;
        }

        const StaticMatCache mc = mat_cache[idx];
        if ((mc.flags & kMatFlagValid) == 0u) {
            if (out_led_owned) out_led_owned[idx] = 0u;
            if (out_temp_res) out_temp_res[idx] = LedReservoir{};
            return;
        }

        const acg_svgf::GBufferPixel& gp = gbuf[idx];
        Vec p{}, wo{};
        reconstruct_world_point_wo(x, y, w, h, footprint, stage, gp.depth, gp.mesh_id, p, wo);
        const Vec geometric{gp.nx, gp.ny, gp.nz};
        const Vec origin = p + geometric * eps;

        Material m{};
        Vec n_shade{};
        unpack_static_mat_cache(mc, m, n_shade);
        const BrdfView view = prepare_brdf_view(m, n_shade, wo);
        const std::uint8_t hor_mask = static_cast<std::uint8_t>((mc.flags >> kMatFlagVisShift) & 0x0Fu);

        Rng rng{hash32(seed ^
                       (static_cast<std::uint32_t>(x) * 0x9e3779b9u) ^
                       hash32(static_cast<std::uint32_t>(y) * 0x85ebca6bu ^
                              (frame_idx * 0x517cc1b7u + 0x243f6a88u)))};

        // 1. Initial MIS-RIS (0 shadow rays): 2 stratified cylinder candidates per visible LED
        //    + 1 analytic BSDF candidate on glossy surfaces (rough < 0.5) with Balance Heuristic MIS.
        const bool use_bsdf = (m.rough < kRestirGlossyRoughThresh && view.specular_probability > 0.f);
        const float n_bsdf_f = use_bsdf ? 1.f : 0.f;
        std::uint8_t sampled_led_mask = 0u;

        LedReservoir r_init{};
        if (hor_mask != 0u) {
            constexpr float inv_per = 1.f / static_cast<float>(kRestirInitPerLed);
            constexpr float n_cyl_f = static_cast<float>(kRestirInitPerLed);

            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (((hor_mask >> e) & 1u) == 0u) continue;
                sampled_led_mask = static_cast<std::uint8_t>(sampled_led_mask | (1u << e));
                const float js = rng.next();
                const float jp = rng.next();
                for (int k = 0; k < kRestirInitPerLed; ++k) {
                    const float u_s = (static_cast<float>(k) + js) * inv_per;
                    const float u_phi = (k & 1) ? (1.f - jp) : jp;
                    float sc = 0.f, sp = 0.f, cp = 0.f, p_A = 0.f;
                    std::uint32_t cflags = 0u;
                    if (!sample_led_cylinder(e, p, u_s, u_phi, sc, sp, cp, cflags, p_A)) continue;

                    const LedTargetEval te = eval_led_target<true>(
                        e, sc, sp, cp, cflags, p, n_shade, geometric, wo, m, view);
                    if (!te.geom.valid) continue;

                    const float p_bsdf_A = use_bsdf
                        ? (te.bsdf_pdf * te.geom.cos_l / te.geom.d2)
                        : 0.f;
                    const float denom = n_cyl_f * p_A + n_bsdf_f * p_bsdf_A;
                    if (!(denom > 0.f && acg_svgf_cuda::gpu_isfinite(denom))) continue;
                    // Exact MIS-RIS weight: (m_e / n_e) * (p_hat / p_A) = p_hat / (n_e*p_A + n_bsdf*p_bsdf_A).
                    const float w_cand = te.p_hat / denom;
                    reservoir_update(r_init, static_cast<std::uint16_t>(e), sc, sp, cp,
                                     te.p_hat, cflags, w_cand, rng.next(), 0u);
                }
            }

            // Glossy BSDF candidate (exact 4-cylinder intersection & Balance Heuristic MIS against cylinder p_A).
            if (use_bsdf) {
                const float u_lobe = rng.next();
                const float u_dir1 = rng.next();
                const float u_dir2 = rng.next();
                const Vec wi_b = sample_direction_uv(
                    n_shade, wo, m.rough, view.specular_probability, u_lobe, u_dir1, u_dir2);
                const float cos_p_b = dot(n_shade, wi_b);
                if (cos_p_b > 0.f && dot(geometric, wi_b) > 0.f) {
                    Hit eh{};
                    eh.t = far_t;
                    eh.mat = Felt;
                    eh.id = -1;
                    intersect_edge_lamps<true>(Ray{origin, wi_b}, eps, eh);
                    if (eh.t < far_t && eh.mat == EdgeLamp && eh.id >= 0 && eh.id < 4) {
                        const int e_hit = eh.id;
                        const Vec q_hit = origin + wi_b * eh.t;
                        const Vec n_l = eh.normal;
                        const float cos_l_b = -dot(n_l, wi_b);
                        if (cos_l_b > 0.f) {
                            const bool along_z = (e_hit < 2);
                            const float sc = along_z ? q_hit.z : q_hit.x;
                            const float sp = n_l.y;
                            const float cp = along_z ? n_l.x : n_l.z;
                            const std::uint32_t cflags =
                                kResFlagValid | kResFlagBsdfCand | ((cp < 0.f) ? kResFlagNegCos : 0u);
                            const LedTargetEval te = eval_led_target<true>(
                                e_hit, sc, sp, cp, cflags, p, n_shade, geometric, wo, m, view);
                            if (te.geom.valid && te.bsdf_pdf > 0.f) {
                                const float p_bsdf_A = te.bsdf_pdf * te.geom.cos_l / te.geom.d2;
                                const float n_cyl_eff = (((sampled_led_mask >> e_hit) & 1u) != 0u)
                                    ? static_cast<float>(kRestirInitPerLed) : 0.f;
                                const float denom = n_cyl_eff * te.geom.p_A + p_bsdf_A;
                                if (denom > 0.f && acg_svgf_cuda::gpu_isfinite(denom)) {
                                    const float w_bsdf = te.p_hat / denom;
                                    reservoir_update(r_init, static_cast<std::uint16_t>(e_hit),
                                                     sc, sp, cp, te.p_hat, cflags, w_bsdf, rng.next(), 0u);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Canonical initial RIS represents M = 1 frame-sample; W = w_sum / p_hat already includes MIS 1/n_t.
        r_init.M = 1u;
        finalize_reservoir(r_init, /*divide_by_M=*/false);

        // 2. Prepare previous reservoir + 3-layer zero-ghosting wake guard.
        const std::uint8_t dis = disocclude ? disocclude[idx] : 0u;
        const std::uint8_t ewm = edge_wake_mask ? static_cast<std::uint8_t>(edge_wake_mask[idx] & 0x0Fu) : 0u;

        LedReservoir prev{};
        bool prev_usable = false;
        bool need_prev_vis_retest = false;
        float p_hat_prev = 0.f;
        Vec q_prev{};

        if (has_prev && prev_res != nullptr && (dis & acg_svgf::kDisGeoUncover) == 0u) {
            prev = prev_res[idx];
            if (prev.M > 0u && (prev.flags & kResFlagValid) != 0u && prev.light_id < 4u) {
                // Layer 3: kDisLighten clamps temporal confidence M_prev <= 2 so bright new samples dominate.
                std::uint16_t m_cap = static_cast<std::uint16_t>(kRestirTemporalMCap - 1u);
                if ((dis & acg_svgf::kDisLighten) != 0u && m_cap > kRestirLightenMCap) {
                    m_cap = kRestirLightenMCap;
                }
                if (prev.M > m_cap) prev.M = m_cap;
                prev_usable = true;

                if (prev.W > 0.f && acg_svgf_cuda::gpu_isfinite(prev.W)) {
                    const LedTargetEval te_p = eval_led_target<false>(
                        static_cast<int>(prev.light_id), prev.s_coord, prev.sin_phi, prev.cos_phi,
                        prev.flags, p, n_shade, geometric, wo, m, view);
                    if (te_p.geom.valid) {
                        p_hat_prev = te_p.p_hat;
                        q_prev = te_p.geom.q;
                        // Layer 2: kDisDarken or shadowed LED wake bit triggers 1 temporal visibility retest!
                        const bool wake_hit =
                            ((dis & (acg_svgf::kDisDarken | acg_svgf::kDisWakeMask)) != 0u) ||
                            (((ewm >> prev.light_id) & 1u) != 0u);
                        need_prev_vis_retest = wake_hit;
                    } else {
                        prev.W = 0.f;
                    }
                } else {
                    prev.W = 0.f;
                }
            }
        }

        // 3. Single syntactic visibility_to_led_smem call site for Pass 0 (initial candidate)
        //    and Pass 1 (optional temporal wake retest) -> zero register duplication in NVCC!
        Vec q_init{};
        bool need_init_vis = false;
        if (r_init.W > 0.f && (r_init.flags & kResFlagValid) != 0u && r_init.light_id < 4u) {
            const CylinderSampleGeom gi = eval_cylinder_sample_geom(r_init, p, n_shade, geometric);
            if (gi.valid) {
                q_init = gi.q;
                need_init_vis = true;
            } else {
                r_init.W = 0.f;
                r_init.w_sum = 0.f;
            }
        }

        for (int vpass = 0; vpass < 2; ++vpass) {
            const bool do_ray = (vpass == 0) ? need_init_vis : need_prev_vis_retest;
            if (!do_ray) continue;
            const Vec q_dst = (vpass == 0) ? q_init : q_prev;
            const int led_skip = (vpass == 0)
                ? static_cast<int>(r_init.light_id)
                : static_cast<int>(prev.light_id);
            const float vis = visibility_to_led_smem(origin, q_dst, bc, br, empty_balls, stage, led_skip);
            if (vpass == 0) {
                if (!(vis > 0.f)) {
                    r_init.W = 0.f;
                    r_init.w_sum = 0.f;
                } else {
                    r_init.W *= vis;
                }
            } else {
                if (!(vis > 0.f)) {
                    prev.W = 0.f;
                    p_hat_prev = 0.f;
                } else {
                    prev.W *= vis;
                }
            }
        }

        // 4. Temporal RIS merge (exact constant-domain static pixel merge: E[F(y*)*W*] = L_dir).
        LedReservoir r_out{};
        const float w_curr = (r_init.W > 0.f && r_init.p_hat > 0.f)
            ? (r_init.p_hat * r_init.W * static_cast<float>(r_init.M))
            : 0.f;
        reservoir_update(r_out, r_init, r_init.p_hat, w_curr, 0.f, r_init.M);
        r_out.flags = res_set_age(r_out.flags, 0u);

        if (prev_usable) {
            const float w_prev = (prev.W > 0.f && p_hat_prev > 0.f)
                ? (p_hat_prev * prev.W * static_cast<float>(prev.M))
                : 0.f;
            const bool picked_prev = reservoir_update(
                r_out, prev, p_hat_prev, w_prev, rng.next(), prev.M);
            if (picked_prev) {
                r_out.flags = res_set_age(r_out.flags, res_get_age(prev.flags) + 1u);
            }
        }

        if (r_out.M > kRestirTemporalMCap) r_out.M = kRestirTemporalMCap;
        finalize_reservoir(r_out, /*divide_by_M=*/true);

        if (out_temp_res) out_temp_res[idx] = r_out;
    }
}

// Mode 2 (RestirDI) Pass R2: Bitterli 2022 Defensive Pairwise MIS over k=4 spatial neighbors
// + 1 final visibility ray + LED direct radiance output + post-spatial reservoir writeback.
ACG_HD inline void restir_di_spatial_shade_pixel(
    int x, int y, int w, int h, float footprint, int stage,
    const Vec bc[16], const float br[16],
    const acg_scene_detail::Balls& empty_balls,
    const acg_svgf::GBufferPixel* gbuf,
    const std::uint8_t* led_owned,
    const std::uint8_t* disocclude,
    const std::uint8_t* edge_wake_mask,
    const StaticMatCache* mat_cache,
    const LedReservoir* temp_res,
    std::uint32_t frame_idx,
    std::uint32_t seed,
    float* out_led_direct,
    LedReservoir* out_curr_res) {
    using namespace acg_scene_detail;
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                            static_cast<std::size_t>(x);

    if constexpr (!phys_edge_lights_enabled) {
        (void)footprint; (void)stage; (void)bc; (void)br; (void)empty_balls; (void)gbuf;
        (void)led_owned; (void)disocclude; (void)edge_wake_mask; (void)mat_cache;
        (void)temp_res; (void)frame_idx; (void)seed;
        if (out_led_direct) {
            out_led_direct[3u * idx + 0u] = 0.f;
            out_led_direct[3u * idx + 1u] = 0.f;
            out_led_direct[3u * idx + 2u] = 0.f;
        }
        if (out_curr_res) out_curr_res[idx] = LedReservoir{};
        return;
    } else {
        if (stage != 2 || !gbuf || !led_owned || !mat_cache || !temp_res || led_owned[idx] == 0u) {
            if (out_led_direct) {
                out_led_direct[3u * idx + 0u] = 0.f;
                out_led_direct[3u * idx + 1u] = 0.f;
                out_led_direct[3u * idx + 2u] = 0.f;
            }
            if (out_curr_res) out_curr_res[idx] = LedReservoir{};
            return;
        }

        const acg_svgf::GBufferPixel& gp = gbuf[idx];
        const StaticMatCache mc = mat_cache[idx];
        if ((mc.flags & kMatFlagValid) == 0u) {
            if (out_led_direct) {
                out_led_direct[3u * idx + 0u] = 0.f;
                out_led_direct[3u * idx + 1u] = 0.f;
                out_led_direct[3u * idx + 2u] = 0.f;
            }
            if (out_curr_res) out_curr_res[idx] = LedReservoir{};
            return;
        }

        Vec p_c{}, wo_c{};
        reconstruct_world_point_wo(x, y, w, h, footprint, stage, gp.depth, gp.mesh_id, p_c, wo_c);
        const Vec g_c{gp.nx, gp.ny, gp.nz};
        const Vec origin_c = p_c + g_c * eps;
        Material mat_c{};
        Vec n_c{};
        unpack_static_mat_cache(mc, mat_c, n_c);
        const BrdfView view_c = prepare_brdf_view(mat_c, n_c, wo_c);

        const LedReservoir r_c = temp_res[idx];
        const std::uint8_t dis_c = disocclude ? disocclude[idx] : 0u;
        const std::uint8_t ewm_c = edge_wake_mask ? static_cast<std::uint8_t>(edge_wake_mask[idx] & 0x0Fu) : 0u;
        const bool in_wake = (ewm_c != 0u) ||
            ((dis_c & (acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeMask |
                       acg_svgf::kDisWakeEdgePen | acg_svgf::kDisDirMask)) != 0u);
        const float radius_px = in_wake ? kRestirSpatialRadiusWake : kRestirSpatialRadiusStatic;

        Rng rng{hash32((seed ^ 0x3c6ef372u) ^
                       (static_cast<std::uint32_t>(x) * 0x27d4eb2du) ^
                       hash32(static_cast<std::uint32_t>(y) * 0x165667b1u ^
                              (frame_idx * 0x9e3779b9u + 0xbb67ae85u)))};

        // Pass A: Identify up to k=4 valid spatial neighbors in stratified disk quadrants.
        // Keep indices in compile-time-unrolled 4-element scalar array (0B stack).
        int nb_x[kRestirSpatialNeighbors];
        int nb_y[kRestirSpatialNeighbors];
        int nb_valid[kRestirSpatialNeighbors];
        float M_nb_sum = 0.f;
        const float base_ang = (2.f * pi) * rng.next();

        #pragma unroll
        for (int k = 0; k < kRestirSpatialNeighbors; ++k) {
            nb_x[k] = -1;
            nb_y[k] = -1;
            nb_valid[k] = 0;
            const float ang = base_ang + (static_cast<float>(k) + rng.next()) * (0.5f * pi);
            const float rad = radius_px * sqrtf(0.15f + 0.85f * rng.next());
            const SinCos sc = fast_sincos_rad(ang);
            int nx = x + static_cast<int>(floorf(sc.c * rad + 0.5f));
            int ny = y + static_cast<int>(floorf(sc.s * rad + 0.5f));
            if (nx == x && ny == y) nx = (sc.c >= 0.f) ? (x + 1) : (x - 1);
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            const std::size_t ni = static_cast<std::size_t>(ny) * static_cast<std::size_t>(w) +
                                   static_cast<std::size_t>(nx);
            if (led_owned[ni] == 0u) continue;
            const acg_svgf::GBufferPixel& ng = gbuf[ni];
            if (ng.mesh_id != gp.mesh_id) continue;
            const float ndot = gp.nx * ng.nx + gp.ny * ng.ny + gp.nz * ng.nz;
            if (!(ndot >= kRestirSpatialNormalCosMin)) continue;
            if (fabsf(ng.depth - gp.depth) > kRestirSpatialDepthDiffMax) continue;
            if (edge_wake_mask != nullptr && (edge_wake_mask[ni] & 0x0Fu) != ewm_c) continue;
            const LedReservoir& nr = temp_res[ni];
            if (nr.M == 0u) continue;
            if ((mat_cache[ni].flags & kMatFlagValid) == 0u) continue;
            nb_x[k] = nx;
            nb_y[k] = ny;
            nb_valid[k] = 1;
            M_nb_sum += static_cast<float>(nr.M);
        }

        // Pass B: Bitterli 2022 Defensive Pairwise MIS streaming (one neighbor live at a time).
        const float M_c_f = static_cast<float>((r_c.M > 0u) ? r_c.M : 1u);
        const float M_tot = M_c_f + M_nb_sum;
        const bool rc_has_sample = ((r_c.flags & kResFlagValid) != 0u &&
                                    r_c.light_id < 4u && r_c.W > 0.f && r_c.p_hat > 0.f);

        LedReservoir r_out{};
        float mis_c = (M_nb_sum > 0.f) ? pairwise_mis_canonical_base(M_c_f, M_tot) : 1.f;

        if (M_nb_sum > 0.f) {
            #pragma unroll
            for (int k = 0; k < kRestirSpatialNeighbors; ++k) {
                if (!nb_valid[k]) continue;
                const int nx = nb_x[k];
                const int ny = nb_y[k];
                const std::size_t ni = static_cast<std::size_t>(ny) * static_cast<std::size_t>(w) +
                                       static_cast<std::size_t>(nx);
                const LedReservoir nr = temp_res[ni];
                const float M_i_f = static_cast<float>(nr.M);

                // Canonical target at neighbor's sample y_i (with exact balls+static visibility matching Pass R1
                // so Pairwise MIS never inherits static rail/cushion occlusion bias!).
                float p_hat_c_at_yi = 0.f;
                if ((nr.flags & kResFlagValid) != 0u && nr.light_id < 4u && nr.W > 0.f && nr.p_hat > 0.f) {
                    const LedTargetEval te_ci = eval_led_target<false>(
                        static_cast<int>(nr.light_id), nr.s_coord, nr.sin_phi, nr.cos_phi,
                        nr.flags, p_c, n_c, g_c, wo_c, mat_c, view_c);
                    if (te_ci.geom.valid &&
                        visibility_to_led_smem(origin_c, te_ci.geom.q, bc, br, empty_balls, stage, static_cast<int>(nr.light_id)) > 0.f) {
                        p_hat_c_at_yi = te_ci.p_hat;
                    }
                }

                // Neighbor's target at canonical's sample y_c (with exact balls+static visibility for
                // unbiased Bitterli 2022 Pairwise MIS — eliminates rail/cushion AND ball shadow darkening!).
                float p_hat_i_at_yc = 0.f;
                if (rc_has_sample) {
                    const acg_svgf::GBufferPixel& ng = gbuf[ni];
                    Vec p_i{}, wo_i{};
                    reconstruct_world_point_wo(nx, ny, w, h, footprint, stage, ng.depth, ng.mesh_id, p_i, wo_i);
                    const Vec g_i{ng.nx, ng.ny, ng.nz};
                    Material mat_i{};
                    Vec n_i{};
                    unpack_static_mat_cache(mat_cache[ni], mat_i, n_i);
                    const BrdfView view_i = prepare_brdf_view(mat_i, n_i, wo_i);
                    const LedTargetEval te_ic = eval_led_target<false>(
                        static_cast<int>(r_c.light_id), r_c.s_coord, r_c.sin_phi, r_c.cos_phi,
                        r_c.flags, p_i, n_i, g_i, wo_i, mat_i, view_i);
                    if (te_ic.geom.valid &&
                        visibility_to_led_smem(p_i + g_i * eps, te_ic.geom.q, bc, br, empty_balls, stage, static_cast<int>(r_c.light_id)) > 0.f) {
                        p_hat_i_at_yc = te_ic.p_hat;
                    }
                }

                float mis_i = 0.f, mis_c_delta = 0.f;
                pairwise_mis_weight(p_hat_c_at_yi, nr.p_hat, r_c.p_hat, p_hat_i_at_yc,
                                    M_c_f, M_i_f, M_nb_sum, M_tot, mis_i, mis_c_delta);
                mis_c += mis_c_delta;

                const float w_i = (p_hat_c_at_yi > 0.f && nr.W > 0.f)
                    ? (mis_i * p_hat_c_at_yi * nr.W)
                    : 0.f;
                reservoir_update(r_out, nr, p_hat_c_at_yi, w_i, rng.next(), nr.M);
            }
        }

        // Stream canonical pixel sample with Defensive Pairwise MIS weight mis_c.
        const float w_c = rc_has_sample ? (mis_c * r_c.p_hat * r_c.W) : 0.f;
        reservoir_update(r_out, r_c, r_c.p_hat, w_c, rng.next(), (r_c.M > 0u) ? r_c.M : 1u);

        // Because Defensive Pairwise MIS weights already satisfy mis_c + sum_i mis_i == 1,
        // unbiased contribution weight is W = w_sum / p_hat_c (NO division by M_tot!).
        finalize_reservoir(r_out, /*divide_by_M=*/false);

        // Cap stored temporal confidence for next frame (tighter cap inside shadow wakes).
        const std::uint16_t store_cap = in_wake ? kRestirWakeStoreMCap : kRestirTemporalMCap;
        if (r_out.M > store_cap) r_out.M = store_cap;
        if (r_out.M == 0u) r_out.M = 1u;

        // Pass C: Shoot 1 final visibility ray for winning sample y_final and shade!
        Vec L_out{0.f, 0.f, 0.f};
        if (r_out.W > 0.f && (r_out.flags & kResFlagValid) != 0u && r_out.light_id < 4u) {
            const LedTargetEval te_f = eval_led_target<false>(
                static_cast<int>(r_out.light_id), r_out.s_coord, r_out.sin_phi, r_out.cos_phi,
                r_out.flags, p_c, n_c, g_c, wo_c, mat_c, view_c);
            if (te_f.geom.valid) {
                const float vis = visibility_to_led_smem(
                    origin_c, te_f.geom.q, bc, br, empty_balls, stage, static_cast<int>(r_out.light_id));
                if (vis > 0.f) {
                    r_out.W *= vis;
                    r_out.p_hat = te_f.p_hat;
                    L_out = te_f.F * r_out.W;
                } else {
                    // Occluded at final shade: zero W before storing for next frame's temporal pass!
                    r_out.W = 0.f;
                    r_out.w_sum = 0.f;
                }
            } else {
                r_out.W = 0.f;
                r_out.w_sum = 0.f;
            }
        }

        if (out_led_direct) {
            out_led_direct[3u * idx + 0u] = (acg_svgf_cuda::gpu_isfinite(L_out.x) && L_out.x > 0.f) ? L_out.x : 0.f;
            out_led_direct[3u * idx + 1u] = (acg_svgf_cuda::gpu_isfinite(L_out.y) && L_out.y > 0.f) ? L_out.y : 0.f;
            out_led_direct[3u * idx + 2u] = (acg_svgf_cuda::gpu_isfinite(L_out.z) && L_out.z > 0.f) ? L_out.z : 0.f;
        }
        if (out_curr_res) out_curr_res[idx] = r_out;
    }
}

// ---- __grid_constant__ Kernel Launch Parameter Blocks ----

struct alignas(16) BakeStaticLedParams {
    StaticLedRadiance16* static_led = nullptr;
    std::uint8_t* static_vis_flag = nullptr;
    StaticMatCache* mat_cache = nullptr;
    int w = 0;
    int h = 0;
    int stage = 2;
    float footprint = 0.f;
    int dof_bake_spp = 0;
    std::uint8_t mis_supersample = 1u;
};
static_assert(std::is_trivially_copyable_v<BakeStaticLedParams> &&
              sizeof(BakeStaticLedParams) <= 4096,
              "BakeStaticLedParams must be trivially copyable and <= 4096 bytes");

struct alignas(16) BuildStaticMatParams {
    StaticMatCache* mat_cache = nullptr;
    int w = 0;
    int h = 0;
    int stage = 2;
    float footprint = 0.f;
};
static_assert(std::is_trivially_copyable_v<BuildStaticMatParams> &&
              sizeof(BuildStaticMatParams) <= 4096,
              "BuildStaticMatParams must be trivially copyable and <= 4096 bytes");

struct alignas(16) ComputeLedOwnedParams {
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::uint8_t* ball_halo = nullptr;
    const std::uint8_t* static_vis_flag = nullptr;
    std::uint8_t* out_led_owned = nullptr;
    int w = 0;
    int h = 0;
    int stage = 2;
    std::uint8_t relax_static_seams = 0u;
};
static_assert(std::is_trivially_copyable_v<ComputeLedOwnedParams> &&
              sizeof(ComputeLedOwnedParams) <= 4096,
              "ComputeLedOwnedParams must be trivially copyable and <= 4096 bytes");

struct alignas(16) AnalyticLedParams {
    const acg_scene_detail::Balls* balls = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::uint8_t* ball_halo = nullptr;
    const std::uint8_t* disocclude = nullptr;
    const std::uint8_t* edge_wake_mask = nullptr;
    const StaticLedRadiance16* static_led = nullptr;
    const std::uint8_t* static_vis_flag = nullptr;
    const StaticMatCache* mat_cache = nullptr;
    float* out_led_direct = nullptr;
    std::uint8_t* out_led_owned = nullptr;
    const std::uint8_t* in_led_owned = nullptr;
    int w = 0;
    int h = 0;
    int stage = 2;
    float footprint = 0.f;
    std::uint32_t frame_idx = 0u;
    std::uint32_t seed = 0x63d83595u;
    std::uint8_t relax_static_seams = 0u;
};
static_assert(std::is_trivially_copyable_v<AnalyticLedParams> &&
              sizeof(AnalyticLedParams) <= 4096,
              "AnalyticLedParams must be trivially copyable and <= 4096 bytes");

struct alignas(16) RestirInitTemporalParams {
    const acg_scene_detail::Balls* balls = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::uint8_t* ball_halo = nullptr;
    const std::uint8_t* disocclude = nullptr;
    const std::uint8_t* edge_wake_mask = nullptr;
    const StaticMatCache* mat_cache = nullptr;
    const LedReservoir* prev_res = nullptr;
    LedReservoir* out_temp_res = nullptr;
    std::uint8_t* out_led_owned = nullptr;
    int w = 0;
    int h = 0;
    int stage = 2;
    float footprint = 0.f;
    std::uint32_t frame_idx = 0u;
    std::uint32_t seed = 0x63d83595u;
    std::uint8_t has_prev = 0u;
    std::uint8_t relax_static_seams = 0u;
};
static_assert(std::is_trivially_copyable_v<RestirInitTemporalParams> &&
              sizeof(RestirInitTemporalParams) <= 4096,
              "RestirInitTemporalParams must be trivially copyable and <= 4096 bytes");

struct alignas(16) RestirSpatialShadeParams {
    const acg_scene_detail::Balls* balls = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::uint8_t* led_owned = nullptr;
    const std::uint8_t* disocclude = nullptr;
    const std::uint8_t* edge_wake_mask = nullptr;
    const StaticMatCache* mat_cache = nullptr;
    const LedReservoir* temp_res = nullptr;
    float* out_led_direct = nullptr;
    LedReservoir* out_curr_res = nullptr;
    int w = 0;
    int h = 0;
    int stage = 2;
    float footprint = 0.f;
    std::uint32_t frame_idx = 0u;
    std::uint32_t seed = 0x63d83595u;
};
static_assert(std::is_trivially_copyable_v<RestirSpatialShadeParams> &&
              sizeof(RestirSpatialShadeParams) <= 4096,
              "RestirSpatialShadeParams must be trivially copyable and <= 4096 bytes");

// ---- CUDA __global__ Kernels (Warp-Coherent 8x4 Tiles, __launch_bounds__(128, 4)) ----

#ifdef __CUDACC__

__global__ __launch_bounds__(128, 2)
void bake_static_led_kernel(const ACG_GRID_CONSTANT BakeStaticLedParams p) {
    alignas(acg_scene_detail::Balls) __shared__ unsigned char s_empty_balls_storage[sizeof(acg_scene_detail::Balls)];
    auto* s_empty_balls = reinterpret_cast<acg_scene_detail::Balls*>(s_empty_balls_storage);
    if (threadIdx.x == 0) {
        ::new (s_empty_balls_storage) acg_scene_detail::Balls{};
        init_empty_balls(*s_empty_balls);
    }
    __syncthreads();

    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= p.w || y >= p.h) return;

    bake_static_led_pixel(
        x, y, p.w, p.h, p.footprint, p.stage, *s_empty_balls,
        p.static_led, p.static_vis_flag, p.mat_cache,
        p.mis_supersample != 0u, p.dof_bake_spp);
}

__global__ __launch_bounds__(128, 2)
void build_static_mat_cache_kernel(const ACG_GRID_CONSTANT BuildStaticMatParams p) {
    alignas(acg_scene_detail::Balls) __shared__ unsigned char s_empty_balls_storage[sizeof(acg_scene_detail::Balls)];
    auto* s_empty_balls = reinterpret_cast<acg_scene_detail::Balls*>(s_empty_balls_storage);
    if (threadIdx.x == 0) {
        ::new (s_empty_balls_storage) acg_scene_detail::Balls{};
        init_empty_balls(*s_empty_balls);
    }
    __syncthreads();

    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= p.w || y >= p.h) return;

    build_static_mat_cache_pixel(x, y, p.w, p.h, p.footprint, p.stage, *s_empty_balls, p.mat_cache);
}

__global__ ACG_LAUNCH_BOUNDS(128, 4)
void compute_led_owned_kernel(const ACG_GRID_CONSTANT ComputeLedOwnedParams p) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= p.w || y >= p.h || !p.out_led_owned) return;
    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(p.w) +
                            static_cast<std::size_t>(x);
    if constexpr (!acg_scene_detail::phys_edge_lights_enabled) {
        p.out_led_owned[idx] = 0u;
    } else {
        std::uint8_t owned = 0u;
        if (p.stage == 2 && p.static_vis_flag != nullptr) {
            const bool pure_timber_dof = (p.static_vis_flag[idx] & kStaticVisPureTimber) != 0u;
            owned = is_led_owned_pixel(
                x, y, p.w, p.h, p.gbuf, p.ball_halo,
                p.relax_static_seams != 0u, pure_timber_dof);
        }
        p.out_led_owned[idx] = owned;
    }
}

template<bool PrecomputedOwned = false>
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void eval_led_analytic_kernel(const ACG_GRID_CONSTANT AnalyticLedParams p) {
    __shared__ Vec s_bc[16];
    __shared__ float s_br[16];
    if (threadIdx.x < 16) {
        const int s = static_cast<int>(threadIdx.x);
        if (p.balls != nullptr) {
            s_bc[s] = p.balls->c[s];
            s_br[s] = acg_scene_detail::ball_surface_radius(s, p.stage);
        } else {
            s_bc[s] = {0.f, -1000.f, 0.f};
            s_br[s] = 0.f;
        }
    }
    __syncthreads();

    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= p.w || y >= p.h) return;

    eval_led_analytic_pixel<PrecomputedOwned>(
        x, y, p.w, p.h, p.footprint, p.stage, s_bc, s_br,
        p.gbuf, p.ball_halo, p.disocclude, p.edge_wake_mask,
        p.static_led, p.static_vis_flag, p.mat_cache,
        p.frame_idx, p.seed, p.out_led_direct, p.out_led_owned,
        p.relax_static_seams != 0u, p.in_led_owned);
}

__global__ __launch_bounds__(128, 3)
void restir_di_init_temporal_kernel(const ACG_GRID_CONSTANT RestirInitTemporalParams p) {
    __shared__ Vec s_bc[16];
    __shared__ float s_br[16];
    alignas(acg_scene_detail::Balls) __shared__ unsigned char s_empty_balls_storage[sizeof(acg_scene_detail::Balls)];
    auto* s_empty_balls = reinterpret_cast<acg_scene_detail::Balls*>(s_empty_balls_storage);
    if (threadIdx.x < 16) {
        const int s = static_cast<int>(threadIdx.x);
        if (p.balls != nullptr) {
            s_bc[s] = p.balls->c[s];
            s_br[s] = acg_scene_detail::ball_surface_radius(s, p.stage);
        } else {
            s_bc[s] = {0.f, -1000.f, 0.f};
            s_br[s] = 0.f;
        }
    }
    if (threadIdx.x == 16) {
        ::new (s_empty_balls_storage) acg_scene_detail::Balls{};
        init_empty_balls(*s_empty_balls);
    }
    __syncthreads();

    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= p.w || y >= p.h) return;

    restir_di_init_temporal_pixel(
        x, y, p.w, p.h, p.footprint, p.stage, s_bc, s_br, *s_empty_balls,
        p.gbuf, p.ball_halo, p.disocclude, p.edge_wake_mask,
        p.mat_cache, p.prev_res, p.has_prev != 0u,
        p.frame_idx, p.seed, p.out_temp_res, p.out_led_owned,
        p.relax_static_seams != 0u);
}

__global__ __launch_bounds__(128, 3)
void restir_di_spatial_shade_kernel(const ACG_GRID_CONSTANT RestirSpatialShadeParams p) {
    __shared__ Vec s_bc[16];
    __shared__ float s_br[16];
    alignas(acg_scene_detail::Balls) __shared__ unsigned char s_empty_balls_storage[sizeof(acg_scene_detail::Balls)];
    auto* s_empty_balls = reinterpret_cast<acg_scene_detail::Balls*>(s_empty_balls_storage);
    if (threadIdx.x < 16) {
        const int s = static_cast<int>(threadIdx.x);
        if (p.balls != nullptr) {
            s_bc[s] = p.balls->c[s];
            s_br[s] = acg_scene_detail::ball_surface_radius(s, p.stage);
        } else {
            s_bc[s] = {0.f, -1000.f, 0.f};
            s_br[s] = 0.f;
        }
    }
    if (threadIdx.x == 16) {
        ::new (s_empty_balls_storage) acg_scene_detail::Balls{};
        init_empty_balls(*s_empty_balls);
    }
    __syncthreads();

    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= p.w || y >= p.h) return;

    restir_di_spatial_shade_pixel(
        x, y, p.w, p.h, p.footprint, p.stage, s_bc, s_br, *s_empty_balls,
        p.gbuf, p.led_owned, p.disocclude, p.edge_wake_mask,
        p.mat_cache, p.temp_res, p.frame_idx, p.seed,
        p.out_led_direct, p.out_curr_res);
}

#endif // __CUDACC__

// ---- Host / CUDA / CPU-EMU State Manager ----

class LedDirectState {
public:
#ifdef __CUDACC__
    using StreamHandle = cudaStream_t;
#else
    using StreamHandle = void*;
#endif

    LedDirectState() = default;
    LedDirectState(const LedDirectState&) = delete;
    LedDirectState& operator=(const LedDirectState&) = delete;
    ~LedDirectState() { release(); }

    void init(int w, int h, int stage = 2, float footprint = 0.f) {
        if (w <= 0 || h <= 0) {
            release();
            return;
        }
        const float eff_fp = (footprint > 0.f) ? footprint : acg_scene_detail::camera_pixel_width(w, h);
        const bool dim_changed = (w != w_ || h != h_);
        const bool cam_changed = dim_changed || (stage != stage_) || (fabsf(eff_fp - footprint_) > 1.e-9f);
        if (dim_changed) {
            release();
            w_ = w;
            h_ = h;
            n_ = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
            alloc_shared_buffers();
        }
        stage_ = stage;
        footprint_ = eff_fp;
        if (cam_changed) {
            invalidate_static();
        }
    }

    void invalidate_static() noexcept {
        static_analytic_baked_ = false;
        static_analytic_mis_ = true;
        static_analytic_dof_spp_ = 0;
        static_mat_baked_ = false;
        has_prev_restir_ = false;
    }

    void reset_temporal() noexcept {
        has_prev_restir_ = false;
    }

    void ensure_static_baked_async(
        Mode mode, StreamHandle stream = nullptr,
        bool mis_supersample = true, int dof_bake_spp = 0) {
        if (n_ == 0u || mode == Mode::Off) return;
        if (mode == Mode::AnalyticRatio) {
            ensure_analytic_buffers();
            const int eff_dof_spp = (dof_bake_spp > 1) ? dof_bake_spp : 0;
            if (static_analytic_baked_ &&
                static_analytic_mis_ == mis_supersample &&
                static_analytic_dof_spp_ == eff_dof_spp) {
                return;
            }
            launch_bake_static_led(stream, mis_supersample, eff_dof_spp);
            static_analytic_baked_ = true;
            static_analytic_mis_ = mis_supersample;
            static_analytic_dof_spp_ = eff_dof_spp;
            static_mat_baked_ = true;
        } else if (mode == Mode::RestirDI) {
            ensure_restir_buffers();
            if (static_mat_baked_) return;
            launch_build_static_mat(stream);
            static_mat_baked_ = true;
        }
    }

    void bake_static_async(
        StreamHandle stream = nullptr,
        bool mis_supersample = true,
        int dof_bake_spp = 0) {
        ensure_static_baked_async(Mode::AnalyticRatio, stream, mis_supersample, dof_bake_spp);
    }

    void compute_owned_async(
        const acg_svgf::GBufferPixel* d_gbuf,
        const std::uint8_t* d_ball_halo,
        StreamHandle stream = nullptr,
        bool relax_static_seams = false) {
        if (n_ == 0u || !d_gbuf) return;
        if (!static_analytic_baked_) {
            ensure_static_baked_async(Mode::AnalyticRatio, stream, true);
        }

        ComputeLedOwnedParams p{};
        p.gbuf = d_gbuf;
        p.ball_halo = d_ball_halo;
        p.static_vis_flag = (device_static_led() != nullptr) ? device_static_vis_flag() : nullptr;
        p.out_led_owned = device_led_owned();
        p.w = w_;
        p.h = h_;
        p.stage = stage_;
        p.relax_static_seams = relax_static_seams ? 1u : 0u;

#ifdef __CUDACC__
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy), 1u);
        compute_led_owned_kernel<<<grid, 128u, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "compute_led_owned_kernel");
#else
        (void)stream;
        if constexpr (!acg_scene_detail::phys_edge_lights_enabled) {
            if (p.out_led_owned) std::memset(p.out_led_owned, 0, n_ * sizeof(std::uint8_t));
        } else if (p.stage == 2 && p.static_vis_flag != nullptr) {
            compute_led_owned_mask(
                p.out_led_owned, w_, h_, p.gbuf, p.ball_halo,
                relax_static_seams, p.static_vis_flag);
        } else if (p.out_led_owned) {
            std::memset(p.out_led_owned, 0, n_ * sizeof(std::uint8_t));
        }
#endif
    }

    void run_analytic_async(
        const acg_scene_detail::Balls* d_balls,
        const acg_svgf::GBufferPixel* d_gbuf,
        const std::uint8_t* d_ball_halo,
        const std::uint8_t* d_disocclude,
        const std::uint8_t* d_edge_wake_mask,
        std::uint32_t frame_idx,
        std::uint32_t seed = 0x63d83595u,
        StreamHandle stream = nullptr,
        bool relax_static_seams = false,
        bool owned_precomputed = false) {
        if (n_ == 0u || !d_gbuf) return;
        if (!static_analytic_baked_) {
            ensure_static_baked_async(Mode::AnalyticRatio, stream, true);
        }

        AnalyticLedParams p{};
        p.balls = d_balls;
        p.gbuf = d_gbuf;
        p.ball_halo = d_ball_halo;
        p.disocclude = d_disocclude;
        p.edge_wake_mask = d_edge_wake_mask;
        p.static_led = device_static_led();
        p.static_vis_flag = device_static_vis_flag();
        p.mat_cache = device_mat_cache();
        p.out_led_direct = device_led_direct();
        p.out_led_owned = owned_precomputed ? nullptr : device_led_owned();
        p.in_led_owned = owned_precomputed ? device_led_owned() : nullptr;
        p.w = w_;
        p.h = h_;
        p.stage = stage_;
        p.footprint = footprint_;
        p.frame_idx = frame_idx;
        p.seed = seed;
        p.relax_static_seams = relax_static_seams ? 1u : 0u;

#ifdef __CUDACC__
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy), 1u);
        if (owned_precomputed) {
            eval_led_analytic_kernel<true><<<grid, 128u, 0, stream>>>(p);
        } else {
            eval_led_analytic_kernel<false><<<grid, 128u, 0, stream>>>(p);
        }
        cuda_check(cudaGetLastError(), "eval_led_analytic_kernel");
#else
        (void)stream;
        Vec bc[16]{};
        float br[16]{};
        fill_host_balls(d_balls, stage_, bc, br);
        for (int y = 0; y < h_; ++y) {
            for (int x = 0; x < w_; ++x) {
                if (owned_precomputed) {
                    eval_led_analytic_pixel<true>(
                        x, y, w_, h_, footprint_, stage_, bc, br,
                        p.gbuf, p.ball_halo, p.disocclude, p.edge_wake_mask,
                        p.static_led, p.static_vis_flag, p.mat_cache,
                        p.frame_idx, p.seed, p.out_led_direct, p.out_led_owned,
                        relax_static_seams, p.in_led_owned);
                } else {
                    eval_led_analytic_pixel<false>(
                        x, y, w_, h_, footprint_, stage_, bc, br,
                        p.gbuf, p.ball_halo, p.disocclude, p.edge_wake_mask,
                        p.static_led, p.static_vis_flag, p.mat_cache,
                        p.frame_idx, p.seed, p.out_led_direct, p.out_led_owned,
                        relax_static_seams, p.in_led_owned);
                }
            }
        }
#endif
    }

    void run_restir_async(
        const acg_scene_detail::Balls* d_balls,
        const acg_svgf::GBufferPixel* d_gbuf,
        const std::uint8_t* d_ball_halo,
        const std::uint8_t* d_disocclude,
        const std::uint8_t* d_edge_wake_mask,
        std::uint32_t frame_idx,
        std::uint32_t seed = 0x63d83595u,
        StreamHandle stream = nullptr,
        bool relax_static_seams = false) {
        if (n_ == 0u || !d_gbuf) return;
        ensure_static_baked_async(Mode::RestirDI, stream);

        // Two-buffer zero-race pipeline:
        //   Pass R1 reads d_res_a_ (prev post-spatial) -> writes d_res_b_ (temp) + d_led_owned_.
        //   Pass R2 reads d_res_b_ (temp)              -> writes d_res_a_ (curr post-spatial) + d_out_led_direct_.
        RestirInitTemporalParams p1{};
        p1.balls = d_balls;
        p1.gbuf = d_gbuf;
        p1.ball_halo = d_ball_halo;
        p1.disocclude = d_disocclude;
        p1.edge_wake_mask = d_edge_wake_mask;
        p1.mat_cache = device_mat_cache();
        p1.prev_res = res_a_ptr();
        p1.out_temp_res = res_b_ptr();
        p1.out_led_owned = device_led_owned();
        p1.w = w_;
        p1.h = h_;
        p1.stage = stage_;
        p1.footprint = footprint_;
        p1.frame_idx = frame_idx;
        p1.seed = seed;
        p1.has_prev = has_prev_restir_ ? 1u : 0u;
        p1.relax_static_seams = relax_static_seams ? 1u : 0u;

        RestirSpatialShadeParams p2{};
        p2.balls = d_balls;
        p2.gbuf = d_gbuf;
        p2.led_owned = device_led_owned();
        p2.disocclude = d_disocclude;
        p2.edge_wake_mask = d_edge_wake_mask;
        p2.mat_cache = device_mat_cache();
        p2.temp_res = res_b_ptr();
        p2.out_led_direct = device_led_direct();
        p2.out_curr_res = res_a_ptr();
        p2.w = w_;
        p2.h = h_;
        p2.stage = stage_;
        p2.footprint = footprint_;
        p2.frame_idx = frame_idx;
        p2.seed = seed;

#ifdef __CUDACC__
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy), 1u);
        restir_di_init_temporal_kernel<<<grid, 128u, 0, stream>>>(p1);
        cuda_check(cudaGetLastError(), "restir_di_init_temporal_kernel");
        restir_di_spatial_shade_kernel<<<grid, 128u, 0, stream>>>(p2);
        cuda_check(cudaGetLastError(), "restir_di_spatial_shade_kernel");
#else
        (void)stream;
        Vec bc[16]{};
        float br[16]{};
        fill_host_balls(d_balls, stage_, bc, br);
        acg_scene_detail::Balls empty_balls{};
        init_empty_balls(empty_balls);
        for (int y = 0; y < h_; ++y) {
            for (int x = 0; x < w_; ++x) {
                restir_di_init_temporal_pixel(
                    x, y, w_, h_, footprint_, stage_, bc, br, empty_balls,
                    p1.gbuf, p1.ball_halo, p1.disocclude, p1.edge_wake_mask,
                    p1.mat_cache, p1.prev_res, p1.has_prev != 0u,
                    p1.frame_idx, p1.seed, p1.out_temp_res, p1.out_led_owned,
                    relax_static_seams);
            }
        }
        for (int y = 0; y < h_; ++y) {
            for (int x = 0; x < w_; ++x) {
                restir_di_spatial_shade_pixel(
                    x, y, w_, h_, footprint_, stage_, bc, br, empty_balls,
                    p2.gbuf, p2.led_owned, p2.disocclude, p2.edge_wake_mask,
                    p2.mat_cache, p2.temp_res, p2.frame_idx, p2.seed,
                    p2.out_led_direct, p2.out_curr_res);
            }
        }
#endif
        has_prev_restir_ = true;
    }

    void release() noexcept {
#ifdef __CUDACC__
        free_ptr(d_out_led_direct_);
        free_ptr(d_led_owned_);
        free_ptr(d_mat_cache_);
        free_ptr(d_static_led_);
        free_ptr(d_static_vis_flag_);
        free_ptr(d_res_a_);
        free_ptr(d_res_b_);
#else
        h_out_led_direct_.clear();
        h_led_owned_.clear();
        h_mat_cache_.clear();
        h_static_led_.clear();
        h_static_vis_flag_.clear();
        h_res_a_.clear();
        h_res_b_.clear();
#endif
        w_ = 0;
        h_ = 0;
        n_ = 0u;
        stage_ = 2;
        footprint_ = 0.f;
        static_analytic_baked_ = false;
        static_analytic_mis_ = true;
        static_analytic_dof_spp_ = 0;
        static_mat_baked_ = false;
        has_prev_restir_ = false;
    }

    float* device_led_direct() const noexcept {
#ifdef __CUDACC__
        return d_out_led_direct_;
#else
        return h_out_led_direct_.empty() ? nullptr : const_cast<float*>(h_out_led_direct_.data());
#endif
    }

    std::uint8_t* device_led_owned() const noexcept {
#ifdef __CUDACC__
        return d_led_owned_;
#else
        return h_led_owned_.empty() ? nullptr : const_cast<std::uint8_t*>(h_led_owned_.data());
#endif
    }

    StaticMatCache* device_mat_cache() const noexcept {
#ifdef __CUDACC__
        return d_mat_cache_;
#else
        return h_mat_cache_.empty() ? nullptr : const_cast<StaticMatCache*>(h_mat_cache_.data());
#endif
    }

    StaticLedRadiance16* device_static_led() const noexcept {
#ifdef __CUDACC__
        return d_static_led_;
#else
        return h_static_led_.empty() ? nullptr : const_cast<StaticLedRadiance16*>(h_static_led_.data());
#endif
    }

    std::uint8_t* device_static_vis_flag() const noexcept {
#ifdef __CUDACC__
        return d_static_vis_flag_;
#else
        return h_static_vis_flag_.empty() ? nullptr : const_cast<std::uint8_t*>(h_static_vis_flag_.data());
#endif
    }

    const LedReservoir* device_reservoirs() const noexcept { return res_a_ptr(); }

    int width() const noexcept { return w_; }
    int height() const noexcept { return h_; }
    bool is_static_baked(Mode mode) const noexcept {
        if (mode == Mode::AnalyticRatio) return static_analytic_baked_;
        if (mode == Mode::RestirDI) return static_mat_baked_;
        return false;
    }

    int static_dof_bake_spp() const noexcept { return static_analytic_dof_spp_; }

private:
    int w_ = 0;
    int h_ = 0;
    std::size_t n_ = 0u;
    int stage_ = 2;
    float footprint_ = 0.f;
    bool static_analytic_baked_ = false;
    bool static_analytic_mis_ = true;
    int static_analytic_dof_spp_ = 0;
    bool static_mat_baked_ = false;
    bool has_prev_restir_ = false;

#ifdef __CUDACC__
    float* d_out_led_direct_ = nullptr;
    std::uint8_t* d_led_owned_ = nullptr;
    StaticMatCache* d_mat_cache_ = nullptr;
    StaticLedRadiance16* d_static_led_ = nullptr;
    std::uint8_t* d_static_vis_flag_ = nullptr;
    LedReservoir* d_res_a_ = nullptr;
    LedReservoir* d_res_b_ = nullptr;

    static void cuda_check(cudaError_t err, const char* op) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("acg_led_direct ") + op + ": " + cudaGetErrorString(err));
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

    LedReservoir* res_a_ptr() const noexcept { return d_res_a_; }
    LedReservoir* res_b_ptr() const noexcept { return d_res_b_; }

    void alloc_shared_buffers() {
        alloc_buf(d_out_led_direct_, n_ * 3u, "cudaMalloc(out_led_direct)");
        alloc_buf(d_led_owned_, n_, "cudaMalloc(led_owned)");
        alloc_buf(d_mat_cache_, n_, "cudaMalloc(mat_cache)");
    }

    void ensure_analytic_buffers() {
        alloc_buf(d_static_led_, n_, "cudaMalloc(static_led)");
        alloc_buf(d_static_vis_flag_, n_, "cudaMalloc(static_vis_flag)");
    }

    void ensure_restir_buffers() {
        alloc_buf(d_res_a_, n_, "cudaMalloc(res_a)");
        alloc_buf(d_res_b_, n_, "cudaMalloc(res_b)");
    }

    void launch_bake_static_led(StreamHandle stream, bool mis_supersample, int dof_bake_spp) {
        BakeStaticLedParams p{};
        p.static_led = d_static_led_;
        p.static_vis_flag = d_static_vis_flag_;
        p.mat_cache = d_mat_cache_;
        p.w = w_;
        p.h = h_;
        p.stage = stage_;
        p.footprint = footprint_;
        p.dof_bake_spp = dof_bake_spp;
        p.mis_supersample = mis_supersample ? 1u : 0u;
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy), 1u);
        bake_static_led_kernel<<<grid, 128u, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "bake_static_led_kernel");
    }

    void launch_build_static_mat(StreamHandle stream) {
        BuildStaticMatParams p{};
        p.mat_cache = d_mat_cache_;
        p.w = w_;
        p.h = h_;
        p.stage = stage_;
        p.footprint = footprint_;
        const acg_launch::TileGrid tg = acg_launch::acg_tile_grid(w_, h_);
        const dim3 grid(static_cast<unsigned>(tg.gx), static_cast<unsigned>(tg.gy), 1u);
        build_static_mat_cache_kernel<<<grid, 128u, 0, stream>>>(p);
        cuda_check(cudaGetLastError(), "build_static_mat_cache_kernel");
    }
#else
    std::vector<float> h_out_led_direct_;
    std::vector<std::uint8_t> h_led_owned_;
    std::vector<StaticMatCache> h_mat_cache_;
    std::vector<StaticLedRadiance16> h_static_led_;
    std::vector<std::uint8_t> h_static_vis_flag_;
    std::vector<LedReservoir> h_res_a_;
    std::vector<LedReservoir> h_res_b_;

    LedReservoir* res_a_ptr() const noexcept {
        return h_res_a_.empty() ? nullptr : const_cast<LedReservoir*>(h_res_a_.data());
    }
    LedReservoir* res_b_ptr() const noexcept {
        return h_res_b_.empty() ? nullptr : const_cast<LedReservoir*>(h_res_b_.data());
    }

    static void fill_host_balls(const acg_scene_detail::Balls* balls, int stage, Vec bc[16], float br[16]) {
        for (int s = 0; s < 16; ++s) {
            if (balls != nullptr) {
                bc[s] = balls->c[s];
                br[s] = acg_scene_detail::ball_surface_radius(s, stage);
            } else {
                bc[s] = {0.f, -1000.f, 0.f};
                br[s] = 0.f;
            }
        }
    }

    void alloc_shared_buffers() {
        h_out_led_direct_.assign(n_ * 3u, 0.f);
        h_led_owned_.assign(n_, 0u);
        h_mat_cache_.assign(n_, StaticMatCache{});
    }

    void ensure_analytic_buffers() {
        if (h_static_led_.size() != n_) h_static_led_.assign(n_, StaticLedRadiance16{});
        if (h_static_vis_flag_.size() != n_) h_static_vis_flag_.assign(n_, 0u);
    }

    void ensure_restir_buffers() {
        if (h_res_a_.size() != n_) h_res_a_.assign(n_, LedReservoir{});
        if (h_res_b_.size() != n_) h_res_b_.assign(n_, LedReservoir{});
    }

    void launch_bake_static_led(StreamHandle, bool mis_supersample, int dof_bake_spp) {
        acg_scene_detail::Balls empty_balls{};
        init_empty_balls(empty_balls);
        for (int y = 0; y < h_; ++y) {
            for (int x = 0; x < w_; ++x) {
                bake_static_led_pixel(
                    x, y, w_, h_, footprint_, stage_, empty_balls,
                    h_static_led_.data(), h_static_vis_flag_.data(), h_mat_cache_.data(),
                    mis_supersample, dof_bake_spp);
            }
        }
    }

    void launch_build_static_mat(StreamHandle) {
        acg_scene_detail::Balls empty_balls{};
        init_empty_balls(empty_balls);
        for (int y = 0; y < h_; ++y) {
            for (int x = 0; x < w_; ++x) {
                build_static_mat_cache_pixel(
                    x, y, w_, h_, footprint_, stage_, empty_balls, h_mat_cache_.data());
            }
        }
    }
#endif
};

} // namespace acg_led_direct

#endif // ACG_LED_DIRECT_CUDA_CUH_INCLUDED

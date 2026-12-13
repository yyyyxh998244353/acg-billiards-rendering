#ifndef ACG_LAUNCH_MAP_H_INCLUDED
#define ACG_LAUNCH_MAP_H_INCLUDED

// Pure host/device tile-launch mapping and __grid_constant__ frame parameter packing
// for CUDA H100 (sm_90) warp-coherent 8x4 pixel tiles inside 128-thread (16x8) blocks.
// Zero CUDA header dependencies so host C++17 unit tests can verify coverage & layout directly.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "scene.h"

namespace acg_svgf {
struct GBufferPixel;
}

#ifndef ACG_HD
#  if defined(__CUDACC__) || defined(__CUDA__)
#    define ACG_HD __host__ __device__
#  else
#    define ACG_HD
#  endif
#endif

// Guard __grid_constant__ strictly by NVCC toolchain version (identical on host & device passes;
// NEVER guard by __CUDA_ARCH__, which differs between host and device compilation passes).
#if defined(__NVCC__) && (__CUDACC_VER_MAJOR__ > 11 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7))
#  define ACG_GRID_CONSTANT __grid_constant__
#else
#  define ACG_GRID_CONSTANT
#endif

#ifdef __CUDACC__
#  define ACG_LAUNCH_BOUNDS(t, b) __launch_bounds__(t, b)
#else
#  define ACG_LAUNCH_BOUNDS(t, b)
#endif

namespace acg_launch {

constexpr int kTileBlockThreads = 128; // 4 warps/block -> >= 25% occupancy on H100 at 128 regs/thread.
constexpr int kTileBlockW = 16;
constexpr int kTileBlockH = 8;
constexpr int kWarpTileW = 8;
constexpr int kWarpTileH = 4;
constexpr int kMaxGridDimY = 65535;

struct TileGrid {
    int gx;
    int gy;
};

ACG_HD constexpr TileGrid acg_tile_grid(int w, int h) {
    return {(w > 0) ? ((w + kTileBlockW - 1) / kTileBlockW) : 0,
            (h > 0) ? ((h + kTileBlockH - 1) / kTileBlockH) : 0};
}

// Map 1D thread index tid in [0, 127] within block (bx, by) to a warp-coherent 8x4 pixel tile
// inside the block's 16x8 screen tile:
//   warp 0 -> [0..7]  x [0..3], warp 1 -> [8..15] x [0..3],
//   warp 2 -> [0..7]  x [4..7], warp 3 -> [8..15] x [4..7].
ACG_HD inline void acg_tile_pixel(int bx, int by, int tid, int& px, int& py) {
    const int lane = tid & 31, warp = tid >> 5;
    px = bx * 16 + ((warp & 1) << 3) + (lane & 7);
    py = by * 8  + ((warp >> 1) << 2) + (lane >> 3);
}

// Trivially-copyable, 16-byte aligned kernel launch parameter block passed by value with
// __grid_constant__ so all threads read frame metadata from constant memory without spilling.
struct alignas(16) CudaFrameParams {
    // Device buffers & scene pointers
    void* pixels = nullptr;      // RGB8* output buffer
    void* pilot_stats = nullptr; // float2* pilot luminance/variance buffer (CUDA-only)
    float* linear_hdr = nullptr; // 3-float/pixel HDR buffer for SVGF
    float* direct_hdr = nullptr; // optional 3-float/pixel static direct NEE buffer (ACG_SVGF_DIRECT_SPLIT=1..4)
    const acg_scene_detail::Balls* balls = nullptr;
    const float* shadow_cache = nullptr;
    const unsigned char* felt_preview_mask = nullptr;
    const int* adaptive_tile_spp = nullptr;
    const Vec* felt_values = nullptr;
    std::uint8_t* temporal_vis = nullptr;
    const acg_svgf::GBufferPixel* gbuf = nullptr;
    const std::uint8_t* ball_halo = nullptr;
    const std::uint8_t* disocclude = nullptr;
    std::size_t count = 0;

    // Frame dimensions & dispatch metadata
    int w = 0;
    int h = 0;
    int stage = 0;
    int spp = 0;
    unsigned poses = 1;
    std::uint32_t sample_seed = 0x63d83595u;
    float footprint = 0.f;
    int felt_w = 0;
    int felt_h = 0;

    // Sampling configuration scalars
    int local_spp = 0;
    int background_spp = 0;
    int glass_spp = 0;
    int bed_spp = 0;
    int glass_halo_spp = 0;
    int rail_spp = 0;
    int far_rail_spp = 0;
    int local_core_spp = 0;
    int felt_preview_even_spp = 4;
    int felt_preview_odd_spp = 2;
    int adaptive_tile_px = 16;
    int adaptive_tx = 0;
    int rt_adaptive = 0;
    int rt_glass_spp = 0;
    int rt_ball_spp = 0;
    int rt_static_ball_spp = 0;
    int dis_uncover_spp = 0;
    int dis_wake_spp = 0;
    std::uint32_t stbn_seed = 0x63d83595u;
    std::uint16_t stbn_frame = 0;
    std::uint8_t stbn = 0;
    std::uint8_t felt_preview_feather = 0;
    std::uint8_t far_rail_filter = 0;
    std::uint8_t random_light = 0;
    std::uint8_t local_sobol = 0;
    std::uint8_t rail_sobol = 0;
    std::uint8_t primary_sobol = 0;
    std::uint8_t felt_preview_sparse = 0;
    std::uint16_t rt_static_ball_mask = 0u;
    std::uint16_t rt_ball_spp_table[16]{};
    std::uint8_t has_rt_ball_spp_table = 0;
    std::uint8_t direct_all_static = 0;

    // Scene sub-structures
    acg_scene_detail::PenumbraGridView penumbra{};
    acg_scene_detail::PathControl path_control{};
    acg_scene_detail::TemporalShadowState temporal_state{};
};

static_assert(std::is_trivially_copyable_v<CudaFrameParams> &&
              sizeof(CudaFrameParams) % 16 == 0 &&
              sizeof(CudaFrameParams) <= 4096,
              "CudaFrameParams must be trivially copyable, 16-byte aligned, and <= 4096 bytes");

} // namespace acg_launch

#endif // ACG_LAUNCH_MAP_H_INCLUDED

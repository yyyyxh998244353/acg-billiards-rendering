// CPU:  g++ -O3 -std=c++17 -x c++ render.cu -o render_cpu
// H100: nvcc -O3 -std=c++17 -arch=sm_90 render.cu -o render
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <new>
#define RENDER_HD __host__ __device__
#else
#define RENDER_HD
#endif
#include "scene.h"
#ifdef __CUDACC__
#include "felt_pyramid.h"
#endif
using acg_scene_detail::BallBVH;
using acg_scene_detail::Balls;
static_assert(std::is_trivially_copyable<acg_scene_detail::PathControl>::value,
              "PathControl must stay trivially copyable for CUDA kernel arguments");
#include "sequence.h"
#include "interpolate.h"
#include "adaptive_sampling.h"
#include "svgf.h"
static_assert(acg_svgf::kDefaultGlassBallMask == static_cast<std::uint16_t>(acg_scene_detail::kGlassSlotMask),
              "svgf.h glass mask must stay synced with scene.h");
static_assert(acg_svgf::is_glass_mesh_id(101) == acg_scene_detail::is_glass_ball(1) &&
              acg_svgf::is_glass_mesh_id(106) == acg_scene_detail::is_glass_ball(6) &&
              acg_svgf::is_glass_mesh_id(109) == acg_scene_detail::is_glass_ball(9) &&
              acg_svgf::is_glass_mesh_id(114) == acg_scene_detail::is_glass_ball(14),
              "svgf.h is_glass_mesh_id must stay synced with scene.h");
#include "launch_map.h"
#include "pca_tile.h"
#ifndef __CUDACC__
#include "topic1_extras.h"
#endif
#ifdef __CUDACC__
#include "svgf_cuda.cuh"
#include "pca_tile_cuda.cuh"
#include "caustic_cuda.cuh"
#include "led_direct_cuda.cuh"
#include "walr_cuda.cuh"
#include "kpcn_sm90.cuh"
#include "neyman_cuda.cuh"
#endif

namespace {
using Clock = std::chrono::steady_clock;
#ifdef ACG_ANALYTIC_SHADOW
constexpr bool analytic_shadow=true;
#else
constexpr bool analytic_shadow=false;
#endif
using u32 = std::uint32_t;
constexpr u32 base_seed = 0x63d83595u;
struct RGB8 { unsigned char r, g, b; };
static_assert(sizeof(RGB8) == 3, "P6 needs packed RGB triplets");
#include "far_rail_filter.h"

RENDER_HD inline u32 mix_bits(u32 v) {
    v ^= v >> 16; v *= 0x7feb352du;
    v ^= v >> 15; v *= 0x846ca68bu;
    return v ^ (v >> 16);
}

struct RowSeed {
    u32 sample_key, path_key;
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
    u32 ball_candidates=0xffffu;
#endif
};

RENDER_HD inline RowSeed row_seed(int y,u32 sample_seed) {
    const auto row = static_cast<u32>(y);
    return {mix_bits(sample_seed ^ row), acg_scene_detail::hash32(row + 0x243f6a88u)};
}

struct Sampling {
    int local_spp=0,background_spp=0,glass_spp=0,bed_spp=0;
    int glass_halo_spp=0,rail_spp=0;
    int far_rail_spp=0;
    bool far_rail_filter=false;
    int local_core_spp=0;
    bool random_light=false;
    bool local_sobol=false,rail_sobol=false;
    bool primary_sobol=false;
    const unsigned char* felt_preview_mask=nullptr;
    int felt_preview_even_spp=4;
    int felt_preview_odd_spp=2;
    bool felt_preview_sparse=false;
    unsigned char felt_preview_feather=0;
    acg_scene_detail::PenumbraGridView penumbra{};
    acg_scene_detail::PrimaryBallTileGrid ball_tiles{};
    const int* adaptive_tile_spp=nullptr;
    int adaptive_tile_px=16, adaptive_tx=0;
    acg_scene_detail::PathControl path_control{};
    std::uint8_t stbn=0;
    u32 stbn_seed=base_seed;
    std::uint16_t stbn_frame=0;
    bool motion_interp=false;
};

RENDER_HD inline acg_scene_detail::FirstSample make_first_sample(
    bool random_light,int s,u32 light_key,bool sobol,const Sampling& sampling,int x,int y,
    u32 stbn_seed_override=0u,bool use_seed_override=false,
    std::uint16_t stbn_frame_override=0u,bool use_frame_override=false) {
    const u32 sample_id=random_light?~0u:static_cast<u32>(s);
    if(sampling.stbn && !random_light) {
        return {sample_id,use_seed_override?stbn_seed_override:sampling.stbn_seed,sobol,
                sampling.stbn,static_cast<std::uint16_t>(x&0xffff),static_cast<std::uint16_t>(y&0xffff),
                use_frame_override?stbn_frame_override:sampling.stbn_frame};
    }
    return {sample_id,light_key,sobol};
}

RENDER_HD constexpr bool in_rail_budget_band(float abs_x,float abs_z) {
    using namespace acg_scene_detail;
    constexpr float inner=.035f,outer=rail_width+.004f;
    return abs_x<=table_nose_x+outer && abs_z<=table_nose_z+outer &&
           (abs_x>table_nose_x+inner || abs_z>table_nose_z+inner);
}

struct FeltPreviewBounds {
    int left,right,top,bottom;
};

RENDER_HD constexpr bool felt_preview_anchor(int x,int y) {
    return ((x|y)&1)==0;
}

constexpr float felt_preview_x=1.10f,felt_preview_z=.48f,felt_sparse_reserve=.17f;
constexpr float table_bed_margin=.035f,ball_detail_radius=.080f;
constexpr float ball_detail_core_radius=.050f;
constexpr unsigned char felt_preview_edge=1,felt_preview_core=3;
[[maybe_unused]] constexpr unsigned char felt_preview_inner_edge=2;
constexpr int felt_min_width=308,felt_min_height=173,felt_max_dimension=8192;

// Bounds for mode 6's accepted sizes and snapshot centers. Reserve 1 mm
// for raster roundoff, including differences between host and device.
// Pixel pitch is max(1.73 / h, 3.08 / w), up to rounding.
constexpr float max_preview_pitch=
    acg_scene_detail::camera_pixel_width(felt_min_width,felt_min_height)+.000001f;
constexpr float max_preview_support=acg_scene_detail::camera_aperture+
    (.7072f+2.f*felt_max_dimension*0x1p-22f)*max_preview_pitch;
static_assert(max_preview_support<.02f);
static_assert(felt_preview_x+.001f+max_preview_support<
              acg_scene_detail::table_nose_x-table_bed_margin);
static_assert(felt_preview_z+.001f+
              (max_preview_support+acg_scene_detail::radius*acg_scene_detail::camera_sin)/
              acg_scene_detail::camera_cos<acg_scene_detail::table_nose_z-table_bed_margin);
static_assert((felt_sparse_reserve-.001f)*acg_scene_detail::camera_cos-
              acg_scene_detail::radius*acg_scene_detail::camera_sin>ball_detail_radius);
static_assert((felt_sparse_reserve-.001f)*acg_scene_detail::camera_cos-
              acg_scene_detail::radius*acg_scene_detail::camera_sin>
              acg_scene_detail::glass_screen_support(felt_max_dimension,felt_max_dimension,max_preview_pitch,false));
static_assert(acg_scene_detail::glass_screen_support(felt_max_dimension,felt_max_dimension,max_preview_pitch)<=
              acg_scene_detail::glass_screen_support(felt_max_dimension,felt_max_dimension,max_preview_pitch,false));

// Mark only central felt, reserving room for the selected stencil.
FeltPreviewBounds build_felt_preview_mask(unsigned char* mask,int w,int h,const Balls& balls,int border,
                                          int feather=0) {
    using namespace acg_scene_detail;
    const float pitch=camera_pixel_width(w,h);
    const auto index=[&](float coordinate,int size) {
        return int(clamp(ceilf(coordinate/pitch+.5f*size-.5f),float(border),float(size-border)));
    };
    const int left=index(-felt_preview_x,w),right=index(felt_preview_x,w);
    const int top=index(-felt_preview_z*camera_cos+radius*camera_sin,h);
    const int bottom=index(felt_preview_z*camera_cos+radius*camera_sin,h);
    std::fill_n(mask,size_t(w)*h,0);
    const auto lower=[&](int y,int x0,int x1,unsigned char value) {
        if(y<top || y>=bottom) return;
        x0=std::max(left,x0);
        x1=std::min(right,x1);
        for(int x=x0;x<x1;++x) {
            auto& label=mask[size_t(y)*w+x];
            label=std::min(label,value);
        }
    };
    for(int y=top;y<bottom;++y) {
        auto* row=mask+size_t(y)*w;
        const int vertical=1+std::min(y-top,bottom-1-y);
        const auto label=static_cast<unsigned char>(
            feather==0?felt_preview_edge:(vertical<=feather?vertical:felt_preview_core));
        std::fill(row+left,row+right,label);
        for(int layer=1;layer<=feather && layer<vertical;++layer) {
            const auto label=static_cast<unsigned char>(layer);
            lower(y,left,left+layer,label);
            lower(y,right-layer,right,label);
        }
    }
    const float reserve=border==4?felt_sparse_reserve:(border==2?.15f:.13f);
    for(Vec center:balls.c) {
        const float screen_z=camera_screen_z(center)+radius*camera_sin;
        const int top_hole=index(screen_z-reserve*camera_cos,h);
        const int bottom_hole=index(screen_z+reserve*camera_cos,h);
        const int left_hole=index(center.x-reserve,w);
        const int right_hole=index(center.x+reserve,w);
        if(left_hole==right_hole || top_hole==bottom_hole) continue;
        for(int layer=1;layer<=feather;++layer) {
            const auto label=static_cast<unsigned char>(layer);
            const int x0=left_hole-layer,x1=right_hole+layer;
            lower(top_hole-layer,x0,x1,label);
            lower(bottom_hole+layer-1,x0,x1,label);
            const int y0=std::max(top,top_hole-layer+1);
            const int y1=std::min(bottom,bottom_hole+layer-1);
            for(int y=y0;y<y1;++y) {
                lower(y,x0,x0+1,label);
                lower(y,x1-1,x1,label);
            }
        }
        const int x0=std::max(left,left_hole),x1=std::min(right,right_hole);
        if(x0>=x1) continue;
        for(int y=std::max(top,top_hole);y<std::min(bottom,bottom_hole);++y)
            std::fill(mask+size_t(y)*w+x0,mask+size_t(y)*w+x1,0);
    }
    return {left,right,top,bottom};
}

template<int EvenSamples,bool Corners>
void filter_felt_preview(RGB8* image,const unsigned char* mask,RGB8* scratch,int w,int h) {
    RGB8* previous=scratch;
    RGB8* current=scratch+w;
    std::copy_n(image,w,previous);
    for(int y=1;y<h-1;++y) {
        RGB8* row=image+size_t(y)*w;
        const auto* flags=mask+size_t(y)*w;
        std::copy_n(row,w,current);
        for(int x=1;x<w-1;++x) {
            if(!flags[x]) continue;
            const unsigned weight=((x^y)&1)?2:EvenSamples;
            constexpr unsigned neighbors=Corners?8:4;
            const auto channel=[&](auto component) {
                unsigned sum=weight*(current[x].*component)+current[x-1].*component+
                    current[x+1].*component+previous[x].*component+row[w+x].*component;
                if constexpr(Corners)
                    sum+=previous[x-1].*component+previous[x+1].*component+
                        row[w+x-1].*component+row[w+x+1].*component;
                const unsigned divisor=weight+neighbors;
                return static_cast<unsigned char>((sum+divisor/2)/divisor);
            };
            row[x]={channel(&RGB8::r),channel(&RGB8::g),channel(&RGB8::b)};
        }
        std::swap(previous,current);
    }
}

template<class T>
struct FeltSum { T r,g,b; };
using RGBSum=FeltSum<std::uint16_t>;
using LinearSum=FeltSum<std::uint32_t>;

constexpr unsigned felt_linear_scale=4096;
constexpr unsigned felt_linear_ceiling=512;
constexpr unsigned felt_anchor_weight=5;
// At most 25 anchors in the 9×9 window and five more before eviction.
static_assert((90ull+30*(felt_anchor_weight-1))*felt_linear_scale*felt_linear_ceiling<=UINT32_MAX);

const auto felt_linear_codes=[] {
    std::array<std::uint32_t,256> table{};
    for(unsigned i=0;i<255;++i) {
        const double s=i/255.0;
        const double tone=s<=.04045?s/12.92:std::pow((s+.055)/1.055,2.4);
        table[i]=static_cast<std::uint32_t>(tone/(1-tone)*felt_linear_scale+.5);
    }
    table[255]=felt_linear_ceiling*felt_linear_scale;
    return table;
}();

const auto felt_anchor_codes=[] {
    auto table=felt_linear_codes;
    for(auto& code:table) code*=felt_anchor_weight;
    return table;
}();

RENDER_HD inline unsigned char display_byte(float linear);

// The ring retains the horizontal sums until they leave the vertical window.
template<int Radius=2,bool Linear=false,bool Sparse=false,bool Feather=false>
void filter_felt_box(RGB8* image,const unsigned char* mask,
                     std::conditional_t<Linear,LinearSum,RGBSum>* scratch,int w,FeltPreviewBounds bounds,
                     int feather=1) {
    if(bounds.left>=bounds.right || bounds.top>=bounds.bottom) return;
    using Sum=std::conditional_t<Linear,LinearSum,RGBSum>;
    using Accumulator=decltype(Sum::r);
    constexpr int side=2*Radius+1, area=side*side;
    static_assert(!Sparse || (Linear && Radius==4));
    static_assert(!Feather || Sparse);
    constexpr unsigned extra_weight=felt_anchor_weight-1;
    constexpr int half=side/2, majority=half+1;
    constexpr float sparse_scale[]={
        1.f/((area+extra_weight*majority*majority)*felt_linear_scale),
        1.f/((area+extra_weight*majority*half)*felt_linear_scale),
        1.f/((area+extra_weight*half*half)*felt_linear_scale)
    };
    const auto decode=[](unsigned char channel,const std::uint32_t* codes)->unsigned {
        if constexpr(Linear) return codes[channel];
        return channel;
    };
    const auto encode=[](Accumulator sum)->unsigned char {
        if constexpr(Linear) return display_byte(float(sum)/(area*felt_linear_scale));
        return static_cast<unsigned char>((sum+area/2)/area);
    };
    Sum* vertical=scratch+side*size_t(w);
    std::fill(vertical+bounds.left,vertical+bounds.right,Sum{});
    const auto horizontal=[&](int y,bool replacing) {
        const RGB8* row=image+size_t(y)*w;
        Sum* sums=scratch+size_t(y%side)*w;
        const std::uint32_t* even=felt_linear_codes.data();
        const std::uint32_t* odd=even;
        if constexpr(Sparse) {
            if(felt_preview_anchor(0,y)) even=felt_anchor_codes.data();
        }
        unsigned red=0,green=0,blue=0;
        for(int x=bounds.left-Radius;x<=bounds.left+Radius;++x) {
            const auto* codes=x&1?odd:even;
            red+=decode(row[x].r,codes);
            green+=decode(row[x].g,codes);
            blue+=decode(row[x].b,codes);
        }
        for(int x=bounds.left;x<bounds.right;++x) {
            const Sum old=replacing?sums[x]:Sum{};
            Sum& total=vertical[x];
            total={static_cast<Accumulator>(total.r+red-old.r),
                   static_cast<Accumulator>(total.g+green-old.g),
                   static_cast<Accumulator>(total.b+blue-old.b)};
            sums[x]={static_cast<Accumulator>(red),static_cast<Accumulator>(green),
                     static_cast<Accumulator>(blue)};
            if(x+1==bounds.right) break;
            const int leaving=x-Radius,entering=x+Radius+1;
            const auto* outgoing=leaving&1?odd:even;
            const auto* incoming=leaving&1?even:odd;
            red=red-decode(row[leaving].r,outgoing)+decode(row[entering].r,incoming);
            green=green-decode(row[leaving].g,outgoing)+decode(row[entering].g,incoming);
            blue=blue-decode(row[leaving].b,outgoing)+decode(row[entering].b,incoming);
        }
    };
    for(int y=bounds.top-Radius;y<bounds.top+Radius;++y) horizontal(y,false);
    for(int y=bounds.top;y<bounds.bottom;++y) {
        horizontal(y+Radius,y!=bounds.top);
        RGB8* row=image+size_t(y)*w;
        const unsigned char* flags=mask+size_t(y)*w;
        for(int x=bounds.left;x<bounds.right;++x) {
            if(!flags[x]) continue;
            const auto sum=vertical[x];
            if constexpr(Sparse) {
                const float scale=sparse_scale[(x&1)+(y&1)];
                const auto channel=[&](unsigned sum_value,unsigned char raw) {
                    float linear=float(sum_value)*scale;
                    if constexpr(Feather) {
                        if(flags[x]<felt_preview_core) {
                            const float raw_linear=float(felt_linear_codes[raw])/felt_linear_scale;
                            if(feather==1) linear=.5f*(linear+raw_linear);
                            else {
                                constexpr float ramp[]={.577350269f,.816496581f}; // sqrt(1/3), sqrt(2/3)
                                const float weight=ramp[flags[x]-1];
                                linear=weight*linear+(1-weight)*raw_linear;
                            }
                        }
                    }
                    return display_byte(linear);
                };
                row[x]={channel(sum.r,row[x].r),channel(sum.g,row[x].g),channel(sum.b,row[x].b)};
            } else row[x]={encode(sum.r),encode(sum.g),encode(sum.b)};
        }
    }
}

#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
inline u32 ball_candidates_for_row(float z,const Balls& balls) {
    u32 candidates=0;
    for(unsigned i=0;i<16;++i) {
        if(fabsf(z-balls.c[i].z)<=ball_detail_radius)
            candidates|=1u<<i;
    }
    return candidates;
}
#endif

enum class BallNeighborhood { Outside, Outer, Core };

RENDER_HD inline BallNeighborhood ball_neighborhood(Vec point,const Balls& balls,bool split
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
                                     ,u32 candidates=0xffffu
#endif
                                     ) {
    const float dx=point.x,dz=point.z;
    if(dx<balls.box.a.x-ball_detail_radius || dx>balls.box.b.x+ball_detail_radius ||
       dz<balls.box.a.z-ball_detail_radius || dz>balls.box.b.z+ball_detail_radius)
        return BallNeighborhood::Outside;
    bool near=false;
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
    for(;candidates;candidates&=candidates-1) {
        const Vec c=balls.c[__builtin_ctz(candidates)];
#else
    for(Vec c:balls.c) {
#endif
        const float px=dx-c.x,pz=dz-c.z;
        const float distance2=px*px+pz*pz;
        if(distance2<ball_detail_radius*ball_detail_radius) {
            if(!split) return BallNeighborhood::Outer;
            if(distance2<ball_detail_core_radius*ball_detail_core_radius) return BallNeighborhood::Core;
            near=true;
        }
    }
    return near?BallNeighborhood::Outer:BallNeighborhood::Outside;
}

RENDER_HD inline float display_code(float t) {
    const float s = t <= 0.0031308f ? 12.92f * t : 1.055f * powf(t, 1.0f / 2.4f) - 0.055f;
    return 255.0f * s + 0.5f;
}

RENDER_HD inline unsigned char display_reference(float linear) {
    if (!(linear > 0.0f)) return 0;
    // Unit exposure, per-channel Reinhard, then the piecewise sRGB transfer.
    const float t = linear > 1.0f ? 1.0f - 1.0f / (1.0f + linear)
                                  : linear / (1.0f + linear);
    return static_cast<unsigned char>(display_code(t));
}

#if !defined(__CUDA_ARCH__) && (defined(ACG_HOST_COLOR_LUT) || (defined(__APPLE__) && defined(ACG_PACKED_ROOM)))
constexpr u32 first_color_bits = 111u << 23; // 2^-16, below the first code boundary.
constexpr u32 last_color_bits = 139u << 23; // 2^12, past the last code boundary.
constexpr int color_shift = 17; // 1792 bins x 4B = 7 KB L1D-resident exact-threshold LUT (112 cache lines).
constexpr u32 color_off_mask = (1u << color_shift) - 1u;
constexpr u32 color_thr_mask = (1u << (color_shift + 1)) - 1u;
constexpr u32 color_wiggle_bit = 0x00800000u; // Narrow non-monotone libm window [thr, thr + color_wiggle_span).
constexpr u32 color_slow_bit = 0x00400000u;   // Full-bin slow fallback (exotic libm or >1 transition in bin).
constexpr u32 color_wiggle_span = 16u;
constexpr int color_bins = (last_color_bits - first_color_bits) >> color_shift;

inline float color_from_bits(u32 bits) {
    float value;
    std::memcpy(&value,&bits,sizeof(value));
    return value;
}

struct LinearColorLut {
    // Packed 32-bit entry per bin:
    //   bits 24..31: base sRGB byte code k
    //   bit  23    : color_wiggle_bit (non-monotone window [thr, thr + color_wiggle_span))
    //   bit  22    : color_slow_bit (full-bin fallback to display_reference)
    //   bits  0..17: exact transition offset within bin (0..131071), or 131072 (1<<17) for constant bins
    std::array<u32, color_bins> entry;
};

const LinearColorLut linear_color_lut = [] {
    LinearColorLut lut{};
    constexpr float margin = 0x1p-12f; // In byte units (>100x float32 ULP at 255).
    auto code_at = [](u32 b) -> float {
        const float x = color_from_bits(b);
        const float t = x > 1.0f ? 1.0f - 1.0f / (1.0f + x) : x / (1.0f + x);
        return display_code(t);
    };
    struct Trans { u32 lo, hi, w_lo, w_hi; bool wiggle; };
    std::array<Trans, 255> tr{};
    u32 prev_lo = first_color_bits;
    for (int k = 0; k < 255; ++k) {
        const float target_lo = float(k + 1) - margin;
        const float target_hi = float(k + 1) + margin;
        u32 a = prev_lo, b = last_color_bits;
        while (a < b) {
            const u32 mid = a + ((b - a) >> 1);
            if (code_at(mid) >= target_lo) b = mid;
            else a = mid + 1;
        }
        const u32 lo = a > first_color_bits + 4u ? a - 4u : first_color_bits;
        a = lo; b = last_color_bits;
        while (a < b) {
            const u32 mid = a + ((b - a) >> 1);
            if (code_at(mid) > target_hi) b = mid;
            else a = mid + 1;
        }
        const u32 hi = b + 4u < last_color_bits ? b + 4u : last_color_bits;
        // Find tightest [w_lo, w_hi) outside which display_reference is strictly k (< w_lo) and k+1 (>= w_hi).
        u32 first_not_k = hi, last_not_k1 = lo;
        bool bad_val = false;
        for (u32 u = lo; u < hi; ++u) {
            const unsigned char v = display_reference(color_from_bits(u));
            if (v != static_cast<unsigned char>(k) && v != static_cast<unsigned char>(k + 1)) bad_val = true;
            if (v != static_cast<unsigned char>(k) && first_not_k == hi) first_not_k = u;
            if (v != static_cast<unsigned char>(k + 1)) last_not_k1 = u + 1;
        }
        const bool wiggle = bad_val || (first_not_k == hi) || (last_not_k1 > first_not_k);
        u32 w_lo = first_not_k;
        u32 w_hi = wiggle ? std::max(first_not_k + 1u, last_not_k1) : first_not_k;
        if (bad_val || first_not_k == hi) { w_lo = lo; w_hi = hi; }
        tr[k] = {lo, hi, w_lo, w_hi, wiggle};
        prev_lo = lo;
    }

    int k = 0;
    for (int i = 0; i < color_bins; ++i) {
        const u32 b0 = first_color_bits + (static_cast<u32>(i) << color_shift);
        const u32 b1 = b0 + color_off_mask;
        while (k < 255 && b0 >= tr[k].hi) ++k;
        if (k < 255 && b1 >= tr[k].lo) {
            const bool multi = (k + 1 < 255 && b1 >= tr[k + 1].lo);
            if (multi) {
                lut.entry[i] = (static_cast<u32>(k) << 24) | color_slow_bit;
            } else if (!tr[k].wiggle) {
                if (tr[k].w_lo > b1) lut.entry[i] = (static_cast<u32>(k) << 24) | (1u << color_shift);
                else if (tr[k].w_lo < b0) lut.entry[i] = (static_cast<u32>(k + 1) << 24) | (1u << color_shift);
                else lut.entry[i] = (static_cast<u32>(k) << 24) | (tr[k].w_lo - b0);
            } else {
                if (tr[k].w_lo > b1) lut.entry[i] = (static_cast<u32>(k) << 24) | (1u << color_shift);
                else if (tr[k].w_hi <= b0) lut.entry[i] = (static_cast<u32>(k + 1) << 24) | (1u << color_shift);
                else if (tr[k].w_lo >= b0 && tr[k].w_hi <= b1 + 1u &&
                         (tr[k].w_hi - tr[k].w_lo) <= color_wiggle_span) {
                    lut.entry[i] = (static_cast<u32>(k) << 24) | color_wiggle_bit | (tr[k].w_lo - b0);
                } else {
                    lut.entry[i] = (static_cast<u32>(k) << 24) | color_slow_bit;
                }
            }
        } else {
            lut.entry[i] = (static_cast<u32>(k) << 24) | (1u << color_shift);
        }
    }
    return lut;
}();
#endif

RENDER_HD inline unsigned char display_byte(float linear) {
#if !defined(__CUDA_ARCH__) && (defined(ACG_HOST_COLOR_LUT) || (defined(__APPLE__) && defined(ACG_PACKED_ROOM)))
    u32 bits;
    std::memcpy(&bits,&linear,sizeof(bits));
    const u32 delta = bits - first_color_bits;
    const u32 index = delta >> color_shift;
    if (__builtin_expect(index < static_cast<u32>(color_bins), 1)) {
        const u32 e = linear_color_lut.entry[index];
        const u32 off = delta & color_off_mask;
        const u32 thr = e & color_thr_mask;
        if (__builtin_expect((e & (color_wiggle_bit | color_slow_bit)) != 0u, 0)) {
            if ((e & color_slow_bit) != 0u || (off - thr) < color_wiggle_span) {
                return display_reference(linear);
            }
        }
        return static_cast<unsigned char>((e >> 24) + (off >= thr));
    }
    return (bits >= last_color_bits && bits <= 0x7f800000u) ? 255 : 0;
#else
    return display_reference(linear);
#endif
}

inline void display_bytes_row(const float* src, std::uint8_t* dst, int count) {
#if !defined(__CUDA_ARCH__) && (defined(ACG_HOST_COLOR_LUT) || (defined(__APPLE__) && defined(ACG_PACKED_ROOM))) && defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t fb = vdupq_n_u32(first_color_bits);
    const uint32x4_t off_m = vdupq_n_u32(color_off_mask);
    const uint32x4_t thr_m = vdupq_n_u32(color_thr_mask);
    const uint32x4_t span_v = vdupq_n_u32(color_wiggle_span);
    const uint32x4_t wig_v = vdupq_n_u32(color_wiggle_bit);
    const uint32x4_t slow_v = vdupq_n_u32(color_slow_bit);
    const u32* const tab = linear_color_lut.entry.data();
    int i = 0;
    for (; i + 7 < count; i += 8) {
        const uint32x4_t d0 = vsubq_u32(vreinterpretq_u32_f32(vld1q_f32(src + i)), fb);
        const uint32x4_t d1 = vsubq_u32(vreinterpretq_u32_f32(vld1q_f32(src + i + 4)), fb);
        const uint32x4_t i0 = vshrq_n_u32(d0, color_shift);
        const uint32x4_t i1 = vshrq_n_u32(d1, color_shift);
        if (__builtin_expect(vmaxvq_u32(vmaxq_u32(i0, i1)) < static_cast<u32>(color_bins), 1)) {
            const uint32x4_t e0 = {tab[vgetq_lane_u32(i0, 0)], tab[vgetq_lane_u32(i0, 1)],
                                   tab[vgetq_lane_u32(i0, 2)], tab[vgetq_lane_u32(i0, 3)]};
            const uint32x4_t e1 = {tab[vgetq_lane_u32(i1, 0)], tab[vgetq_lane_u32(i1, 1)],
                                   tab[vgetq_lane_u32(i1, 2)], tab[vgetq_lane_u32(i1, 3)]};
            const uint32x4_t o0 = vandq_u32(d0, off_m), t0 = vandq_u32(e0, thr_m);
            const uint32x4_t o1 = vandq_u32(d1, off_m), t1 = vandq_u32(e1, thr_m);
            const uint32x4_t w0 = vandq_u32(vcltq_u32(vsubq_u32(o0, t0), span_v), e0);
            const uint32x4_t w1 = vandq_u32(vcltq_u32(vsubq_u32(o1, t1), span_v), e1);
            const uint32x4_t bad = vorrq_u32(
                vandq_u32(vorrq_u32(w0, w1), wig_v),
                vandq_u32(vorrq_u32(e0, e1), slow_v));
            if (__builtin_expect(vmaxvq_u32(bad) == 0u, 1)) {
                const uint32x4_t c0 = vsubq_u32(vshrq_n_u32(e0, 24), vcgeq_u32(o0, t0));
                const uint32x4_t c1 = vsubq_u32(vshrq_n_u32(e1, 24), vcgeq_u32(o1, t1));
                const uint8x8_t c8 = vmovn_u16(vcombine_u16(vmovn_u32(c0), vmovn_u32(c1)));
                vst1_u8(dst + i, c8);
                continue;
            }
        }
        for (int k = 0; k < 8; ++k) dst[i + k] = display_byte(src[i + k]);
    }
    for (; i < count; ++i) dst[i] = display_byte(src[i]);
#else
    for (int i = 0; i < count; ++i) dst[i] = display_byte(src[i]);
#endif
}

#if defined(ACG_SVGF_NEON) && (defined(ACG_HOST_COLOR_LUT) || (defined(__APPLE__) && defined(ACG_PACKED_ROOM))) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
__attribute__((noinline))
inline void display_bytes_4_rgb_slow(float32x4_t r, float32x4_t g, float32x4_t b, std::uint8_t* dst) noexcept {
    alignas(16) float ar[4], ag[4], ab[4];
    vst1q_f32(ar, r);
    vst1q_f32(ag, g);
    vst1q_f32(ab, b);
    for (int k = 0; k < 4; ++k) {
        dst[3 * k + 0] = display_byte(ar[k]);
        dst[3 * k + 1] = display_byte(ag[k]);
        dst[3 * k + 2] = display_byte(ab[k]);
    }
}

inline void display_bytes_4_rgb(float32x4_t r, float32x4_t g, float32x4_t b, std::uint8_t* dst) noexcept {
    const uint32x4_t fb = vdupq_n_u32(first_color_bits);
    const uint32x4_t dr = vsubq_u32(vreinterpretq_u32_f32(r), fb);
    const uint32x4_t dg = vsubq_u32(vreinterpretq_u32_f32(g), fb);
    const uint32x4_t db = vsubq_u32(vreinterpretq_u32_f32(b), fb);
    const uint32x4_t ir = vshrq_n_u32(dr, color_shift);
    const uint32x4_t ig = vshrq_n_u32(dg, color_shift);
    const uint32x4_t ib = vshrq_n_u32(db, color_shift);
    const uint32x4_t max_i = vmaxq_u32(vmaxq_u32(ir, ig), ib);
    if (__builtin_expect(vmaxvq_u32(max_i) < static_cast<u32>(color_bins), 1)) {
        const u32* const tab = linear_color_lut.entry.data();
        const uint32x4_t er = {tab[vgetq_lane_u32(ir, 0)], tab[vgetq_lane_u32(ir, 1)],
                               tab[vgetq_lane_u32(ir, 2)], tab[vgetq_lane_u32(ir, 3)]};
        const uint32x4_t eg = {tab[vgetq_lane_u32(ig, 0)], tab[vgetq_lane_u32(ig, 1)],
                               tab[vgetq_lane_u32(ig, 2)], tab[vgetq_lane_u32(ig, 3)]};
        const uint32x4_t eb = {tab[vgetq_lane_u32(ib, 0)], tab[vgetq_lane_u32(ib, 1)],
                               tab[vgetq_lane_u32(ib, 2)], tab[vgetq_lane_u32(ib, 3)]};
        const uint32x4_t off_m = vdupq_n_u32(color_off_mask);
        const uint32x4_t thr_m = vdupq_n_u32(color_thr_mask);
        const uint32x4_t or_v = vandq_u32(dr, off_m), tr_v = vandq_u32(er, thr_m);
        const uint32x4_t og_v = vandq_u32(dg, off_m), tg_v = vandq_u32(eg, thr_m);
        const uint32x4_t ob_v = vandq_u32(db, off_m), tb_v = vandq_u32(eb, thr_m);
        const uint32x4_t span_v = vdupq_n_u32(color_wiggle_span);
        const uint32x4_t wig_v = vdupq_n_u32(color_wiggle_bit);
        const uint32x4_t slow_v = vdupq_n_u32(color_slow_bit);
        const uint32x4_t wr = vandq_u32(vcltq_u32(vsubq_u32(or_v, tr_v), span_v), er);
        const uint32x4_t wg = vandq_u32(vcltq_u32(vsubq_u32(og_v, tg_v), span_v), eg);
        const uint32x4_t wb = vandq_u32(vcltq_u32(vsubq_u32(ob_v, tb_v), span_v), eb);
        const uint32x4_t any_bad = vorrq_u32(
            vandq_u32(vorrq_u32(vorrq_u32(wr, wg), wb), wig_v),
            vandq_u32(vorrq_u32(vorrq_u32(er, eg), eb), slow_v));
        if (__builtin_expect(vmaxvq_u32(any_bad) == 0u, 1)) {
            const uint32x4_t cr = vsubq_u32(vshrq_n_u32(er, 24), vcgeq_u32(or_v, tr_v));
            const uint32x4_t cg = vsubq_u32(vshrq_n_u32(eg, 24), vcgeq_u32(og_v, tg_v));
            const uint32x4_t cb = vsubq_u32(vshrq_n_u32(eb, 24), vcgeq_u32(ob_v, tb_v));
            const uint8x8_t rg8 = vmovn_u16(vcombine_u16(vmovn_u32(cr), vmovn_u32(cg)));
            const uint8x8_t b8 = vmovn_u16(vcombine_u16(vmovn_u32(cb), vmovn_u32(cb)));
            const uint8x16_t rgb16 = vcombine_u8(rg8, b8);
            const uint8x16_t kIdx = {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 0, 0, 0, 0};
            const uint8x16_t packed = vqtbl1q_u8(rgb16, kIdx);
            const std::uint64_t lo8 = vgetq_lane_u64(vreinterpretq_u64_u8(packed), 0);
            const std::uint32_t hi4 = vgetq_lane_u32(vreinterpretq_u32_u8(packed), 2);
            std::memcpy(dst, &lo8, 8);
            std::memcpy(dst + 8, &hi4, 4);
            return;
        }
    }
    display_bytes_4_rgb_slow(r, g, b, dst);
}

struct DirectDisplayRgb8 {
    inline std::uint8_t operator()(float v) const noexcept { return display_byte(v); }
    inline void operator()(float32x4_t r, float32x4_t g, float32x4_t b, std::uint8_t* dst) const noexcept {
        display_bytes_4_rgb(r, g, b, dst);
    }
};
#endif

template<bool SinglePose=false,int FixedStage=-1,int FixedAnalytic=-1,bool AllowPrimaryGlass=true>
RENDER_HD inline RGB8 render_pixel(int x,int y,int w,int h,float footprint,int requested_stage,int spp,const Balls* balls,unsigned poses,
                                  RowSeed row,float cached,const Sampling& sampling,
                                  std::uint8_t* temporal_pixel_vis=nullptr,
                                  const acg_scene_detail::TemporalShadowState* temporal_state=nullptr,
                                  std::uint64_t* temporal_hits=nullptr,
                                  std::uint64_t* temporal_misses=nullptr,
                                  std::uint64_t* temporal_stores=nullptr,
                                  float* linear_out=nullptr,
                                  float* direct_out=nullptr,
                                  bool direct_all_static=false,
                                  bool direct_include_floor=false,
                                  bool direct_timber_bevel=false,
                                  bool direct_pockets_and_vert=false) {
    // No dependency on launch order, stage, spp budget or time. Matching pixels
    // share the same prefix of random samples in all comparison renders.
    using namespace acg_scene_detail;
    const int stage=FixedStage<0?requested_stage:FixedStage;
    const auto column = static_cast<u32>(x);
    const u32 first = mix_bits(row.sample_key ^ column);
    const u32 path_key = row.path_key ^ hash32(column + 0x9e3779b9u);
    bool sobol=sampling.primary_sobol;
    if(sampling.adaptive_tile_spp) {
        const int tx=x/sampling.adaptive_tile_px, ty=y/sampling.adaptive_tile_px;
        spp=sampling.adaptive_tile_spp[ty*sampling.adaptive_tx+tx];
    }
    const unsigned char felt_class=sampling.felt_preview_feather?
        sampling.felt_preview_mask[size_t(y)*w+x]:0;
    if(felt_class) {
        spp=felt_class<felt_preview_core?sampling.bed_spp:
            (felt_preview_anchor(x,y)?sampling.felt_preview_even_spp:sampling.felt_preview_odd_spp);
        sobol=true;
    } else if(sampling.local_spp || sampling.background_spp || sampling.rail_sobol ||
              sampling.glass_spp || sampling.bed_spp || sampling.rail_spp) {
        const Vec point=camera_plane(x+.5f,y+.5f,w,h,footprint);
        const Vec ball_point={point.x,0,point.z/camera_cos};
        BallNeighborhood neighborhood=BallNeighborhood::Outside;
        if(sampling.local_spp || sampling.bed_spp)
            neighborhood=ball_neighborhood(ball_point,*balls,sampling.local_core_spp!=0
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
                                           ,row.ball_candidates
#endif
                                           );
        const bool near_ball=neighborhood!=BallNeighborhood::Outside;
        if(sampling.local_spp && near_ball) {
            spp=neighborhood==BallNeighborhood::Core?sampling.local_core_spp:sampling.local_spp;
            sobol=sobol || sampling.local_sobol;
        } else if(sampling.background_spp || sampling.rail_sobol || sampling.bed_spp || sampling.rail_spp) {
            const float guard=rail_width+.010f+.7072f*footprint/camera_cos;
            constexpr float rail_projection=(radius-rail_bottom)*(camera_sin/camera_cos);
            const float abs_x=fabsf(point.x),abs_z=fabsf(ball_point.z);
            if(abs_x>table_nose_x+guard || abs_z>table_nose_z+guard+rail_projection) {
                if(sampling.background_spp) spp=sampling.background_spp;
            } else {
                // Include the felt strip that receives the cushion shadow.
                const bool near_rail=abs_x>table_nose_x-table_bed_margin || abs_z>table_nose_z-table_bed_margin;
                sobol=sobol || (sampling.rail_sobol && near_rail);
                if(sampling.rail_spp && in_rail_budget_band(abs_x,abs_z)) {
                    const bool far_rail=sampling.far_rail_spp && ball_point.z<0.f &&
                        abs_z-table_nose_z>=abs_x-table_nose_x;
                    spp=far_rail?sampling.far_rail_spp:sampling.rail_spp;
                }
                if(sampling.bed_spp && !near_ball && !near_rail) {
                    const float rounding=(float(w)+float(h))*0x1p-22f;
                    const float support=camera_aperture+(.7072f+rounding)*footprint;
                    const float bed_z=ball_point.z-radius*camera_sin/camera_cos;
                    // Keep jittered primary rays clear of the cushions and balls.
                    if(support<.02f && abs_x+support<table_nose_x-table_bed_margin &&
                       fabsf(bed_z)+support/camera_cos<table_nose_z-table_bed_margin) {
                        spp=sampling.bed_spp;
                        sobol=true;
                        if(sampling.felt_preview_mask && sampling.felt_preview_mask[size_t(y)*w+x]) {
                            const bool higher_spp=sampling.felt_preview_sparse?felt_preview_anchor(x,y):((x^y)&1)==0;
                            spp=higher_spp?sampling.felt_preview_even_spp:sampling.felt_preview_odd_spp;
                        }
                    }
                }
            }
        }
        if(sampling.glass_spp) {
            const float core=glass_screen_support(w,h,footprint);
            const float halo=sampling.glass_halo_spp?glass_screen_support(w,h,footprint,false):core;
            int glass_budget=0;
            for(int k=0;k<kGlassSlotCount;++k) {
                const int slot=glass_slot_at(k);
                const Vec center=balls->c[slot];
                const float dx=point.x-center.x,dz=point.z-camera_screen_z(center);
                const float distance2=dx*dx+dz*dz;
                if(distance2<=core*core) {
                    glass_budget=sampling.glass_spp;
                    break;
                }
                if(distance2<=halo*halo) glass_budget=sampling.glass_halo_spp;
            }
            if(glass_budget) {
                if(spp<glass_budget) spp=glass_budget;
                sobol=!sampling.random_light;
            }
        }
    }
    const u32 light_key=mix_bits(first^0x9e764389u);
    PenumbraHint penumbra_hint{};
    if (sampling.penumbra.cells) {
        penumbra_hint=lookup_penumbra_hint(sampling.penumbra,x,y);
        if constexpr (FixedAnalytic > 0)
            penumbra_hint.mode=static_cast<AnalyticMode>(FixedAnalytic);
    }
    if constexpr (SinglePose) {
        if (sampling.ball_tiles.masks)
            penumbra_hint.primary_ball_mask=lookup_primary_ball_mask(sampling.ball_tiles,x,y);
    }
    const TemporalCellMask* temporal_cell=(temporal_pixel_vis && temporal_state && temporal_state->active)
        ? lookup_temporal_cell(*temporal_state,x,y) : nullptr;
    const bool temporal_active=(temporal_pixel_vis && temporal_state && temporal_state->active);
    const TemporalShadowAccess empty_temporal{};
    float r = 0, g = 0, b = 0;
    float dr = 0, dg = 0, db = 0;
    for (int s = 0; s < spp; ++s) {
        const u32 seed = mix_bits(first + static_cast<u32>(s));
        Rng rng={hash32((seed?seed:base_seed)^path_key)};
        const FirstSample light=make_first_sample(sampling.random_light,s,light_key,sobol,sampling,x,y);
        const Ray ray=camera(x,y,w,h,stage,footprint,rng,light);
        TemporalShadowAccess temporal_access{};
        const TemporalShadowAccess& t_ref=(temporal_active && s < temporal_state->cached_spp)
            ? (temporal_access = {temporal_pixel_vis + static_cast<size_t>(s),
                                  temporal_state, temporal_cell, temporal_hits, temporal_misses, temporal_stores})
            : empty_temporal;
        const bool use_analytic=(FixedAnalytic==0)?false:(sampling.penumbra.mode!=AnalyticMode::Off);
        Vec vd{};
        Vec v{};
        if constexpr (!SinglePose) {
            if (sampling.motion_interp && poses >= 2u) {
                const float jitter = float(mix_bits(seed ^ 0xba7c19u) & 0xffffffu) * (1.f / 16777216.f);
                const float u = (float(s) + jitter) / float(spp);
                const float scaled = u * float(poses - 1u);
                unsigned p0 = static_cast<unsigned>(scaled);
                if (p0 >= poses - 1u) p0 = poses - 2u;
                const float alpha = scaled - float(p0);
                Balls interp_b{};
                interpolate_balls(interp_b, balls[p0], balls[p0 + 1u], alpha);
                v=trace_felt_pass<FeltPass::Full,FixedStage,AllowPrimaryGlass>(
                    ray,interp_b,stage,0.f,rng,use_analytic,cached,{},footprint,light,penumbra_hint,t_ref,
                    sampling.path_control,direct_out?&vd:nullptr,direct_all_static,direct_include_floor,
                    direct_timber_bevel,false,direct_pockets_and_vert);
            } else {
                const unsigned pose =
                    (static_cast<std::uint64_t>(mix_bits(seed ^ 0xba7c19u)) * poses) >> 32;
                v=trace_felt_pass<FeltPass::Full,FixedStage,AllowPrimaryGlass>(
                    ray,balls[pose],stage,0.f,rng,use_analytic,cached,{},footprint,light,penumbra_hint,t_ref,
                    sampling.path_control,direct_out?&vd:nullptr,direct_all_static,direct_include_floor,
                    direct_timber_bevel,false,direct_pockets_and_vert);
            }
        } else {
            v=trace_felt_pass<FeltPass::Full,FixedStage,AllowPrimaryGlass>(
                ray,balls[0],stage,0.f,rng,use_analytic,cached,{},footprint,light,penumbra_hint,t_ref,
                sampling.path_control,direct_out?&vd:nullptr,direct_all_static,direct_include_floor,
                direct_timber_bevel,false,direct_pockets_and_vert);
        }
        r += v.x; g += v.y; b += v.z;
        if (direct_out) { dr += vd.x; dg += vd.y; db += vd.z; }
    }
    const float inv = 1.0f / spp;
    if (linear_out) {
        if (direct_out) {
            float dd0 = dr * inv, dd1 = dg * inv, dd2 = db * inv;
            float in0 = (r - dr) * inv, in1 = (g - dg) * inv, in2 = (b - db) * inv;
            if (ACG_UNLIKELY(sampling.path_control.indirect_cv != 0)) {
                if (in0 < 0.f) { dd0 = fmaxf(0.f, r * inv); in0 = 0.f; }
                if (in1 < 0.f) { dd1 = fmaxf(0.f, g * inv); in1 = 0.f; }
                if (in2 < 0.f) { dd2 = fmaxf(0.f, b * inv); in2 = 0.f; }
            } else {
                in0 = fmaxf(0.f, in0);
                in1 = fmaxf(0.f, in1);
                in2 = fmaxf(0.f, in2);
            }
            if (ACG_UNLIKELY(sampling.path_control.analytic_area_cv != 0)) {
                if (dd0 < 0.f) { in0 = fmaxf(0.f, in0 + dd0); dd0 = 0.f; }
                if (dd1 < 0.f) { in1 = fmaxf(0.f, in1 + dd1); dd1 = 0.f; }
                if (dd2 < 0.f) { in2 = fmaxf(0.f, in2 + dd2); dd2 = 0.f; }
            }
            direct_out[0] = dd0;
            direct_out[1] = dd1;
            direct_out[2] = dd2;
            linear_out[0] = in0;
            linear_out[1] = in1;
            linear_out[2] = in2;
        } else {
            float or0 = r * inv, og0 = g * inv, ob0 = b * inv;
            if (ACG_UNLIKELY(sampling.path_control.indirect_cv != 0 || sampling.path_control.analytic_area_cv != 0)) {
                if (or0 < 0.f) or0 = 0.f;
                if (og0 < 0.f) og0 = 0.f;
                if (ob0 < 0.f) ob0 = 0.f;
            }
            linear_out[0] = or0;
            linear_out[1] = og0;
            linear_out[2] = ob0;
        }
        return {};
    }
    return {display_byte(r * inv), display_byte(g * inv), display_byte(b * inv)};
}

#ifndef __CUDACC__
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_PRIMARY_SLATE) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
static ACG_NOINLINE bool build_camera_slate4(
    const int pxs[4],int y,int w,int h,float footprint,float half_px,bool check_slate,
    acg_scene_detail::Rng rngs[4],const acg_scene_detail::FirstSample lights[4],
    acg_scene_detail::Ray rays[4],float depths[4],acg_scene_detail::FeltSlateEval fes[4]) {
    using namespace acg_scene_detail;
#if !defined(ACG_NO_AA) && !defined(ACG_PINHOLE) && !defined(ACG_LENS_LUT)
    float fxa[4], fya[4], ura[4], pha[4];
    for(int k=0;k<4;++k) {
        float jx, jy;
        if(lights[k].stbn && lights[k].sample<16u) {
            rngs[k].advance_pair();
            const uint32_t s=lights[k].sample;
            jx=float(((uint32_t(primary_prefix16_host.values[RasterX][s])<<24)+stbn_shift_u32(lights[k],int(RasterX)))>>8)*0x1p-24f;
            jy=float(((uint32_t(primary_prefix16_host.values[RasterY][s])<<24)+stbn_shift_u32(lights[k],int(RasterY)))>>8)*0x1p-24f;
        } else if(lights[k].sobol || (lights[k].stbn && lights[k].sample!=~0u)) {
            rngs[k].advance_pair();
            jx=primary_sobol(lights[k],RasterX);
            jy=primary_sobol(lights[k],RasterY);
        } else {
            jx=rngs[k].next();
            jy=rngs[k].next();
        }
        fxa[k]=float(pxs[k])+jx; fya[k]=float(y)+jy;
        ura[k]=rngs[k].next(); pha[k]=rngs[k].next();
    }
    return camera_stage2_batch4_slate(
        vld1q_f32(fxa),vld1q_f32(fya),vld1q_f32(ura),vld1q_f32(pha),
        w,h,footprint,half_px,check_slate,rays,depths,fes);
#else
    for(int k=0;k<4;++k) rays[k]=camera(pxs[k],y,w,h,2,footprint,rngs[k],lights[k]);
    if(!check_slate) return false;
    float pxa[4], pya[4], pza[4], fpa[4];
    for(int k=0;k<4;++k) {
        depths[k]=primary_slate_cross_depth_lazy(rays[k],eps,far_t);
        if(depths[k]<far_t) {
            const Vec pt=rays[k].o+rays[k].d*depths[k];
            pxa[k]=pt.x; pya[k]=pt.y; pza[k]=pt.z;
            fpa[k]=half_px/(-rays[k].d.y);
        } else return false;
    }
    eval_felt_slate4(vld1q_f32(pxa),vld1q_f32(pya),vld1q_f32(pza),vld1q_f32(fpa),fes);
    return true;
#endif
}
#endif

struct RenderRowCtx {
    int w = 0, h = 0, stage = 2, spp = 1;
    float footprint = 0.f;
    const acg_scene_detail::Balls* b0 = nullptr;
    const float* shadow_base = nullptr;
    const Sampling* sampling = nullptr;
    RGB8* pixels_base = nullptr;
    float* lin_base = nullptr;
    const acg_svgf::GBufferPixel* gb_base = nullptr;
    int rt_adaptive = 0;
    int rt_glass_spp = 0;
    const std::uint8_t* static_safe_base = nullptr;
    const acg_svgf::HistoryPixel* prev_hist_base = nullptr;
    int frame_parity = 0;
    const std::uint8_t* dis_base = nullptr;
    int dis_uncover_spp = 0, dis_wake_spp = 0;
    int rt_ball_spp = 0;
    const std::uint8_t* ball_halo_base = nullptr;
    int rt_static_ball_spp = 0;
    std::uint16_t rt_static_ball_mask = 0u;
    int rt_amortize_mode = 0;
    int amort_target4 = 0;
    std::uint16_t* amort_qmc_base = nullptr;
    float* dir_base = nullptr;
    const std::uint16_t* rt_ball_spp_table = nullptr;
    bool direct_all_static = false;
    bool direct_include_floor = false;
    bool direct_timber_bevel = false;
    bool direct_pockets_and_vert = false;
};

template<int FixedStage,bool SvGFOut,bool RtAdapt,bool SplitDirect=false>
static ACG_NOINLINE std::uint64_t render_row_fast(
    int y,int x_begin,int x_end,RowSeed seed,const RenderRowCtx& ctx) {
    using namespace acg_scene_detail;
    const int w=ctx.w, h=ctx.h, stage=ctx.stage, spp=ctx.spp;
    const bool direct_all_static=SplitDirect ? ctx.direct_all_static : false;
    const bool direct_include_floor=SplitDirect ? ctx.direct_include_floor : false;
    const bool direct_timber_bevel=SplitDirect ? ctx.direct_timber_bevel : false;
    const bool direct_pockets_and_vert=SplitDirect ? ctx.direct_pockets_and_vert : false;
    const float footprint=ctx.footprint;
    const Balls& b0=*ctx.b0;
    const Sampling& sampling=*ctx.sampling;
    const size_t offset=static_cast<size_t>(y)*static_cast<size_t>(w);
    const float* const shadows=ctx.shadow_base?(ctx.shadow_base+offset):nullptr;
    RGB8* const row=SvGFOut?nullptr:(ctx.pixels_base+offset);
    float* const lin_row=SvGFOut?(ctx.lin_base+3*offset):nullptr;
    const acg_svgf::GBufferPixel* const gb_row=(SvGFOut && ctx.gb_base)?(ctx.gb_base+offset):nullptr;
    float* const dir_row=(SvGFOut && SplitDirect && ctx.dir_base)?(ctx.dir_base+3*offset):nullptr;
    const int rt_adaptive=RtAdapt?ctx.rt_adaptive:0;
    const int rt_glass_spp=RtAdapt?ctx.rt_glass_spp:0;
    const std::uint8_t* const static_safe_row=(RtAdapt && SvGFOut && ctx.static_safe_base)?(ctx.static_safe_base+offset):nullptr;
    const acg_svgf::HistoryPixel* const prev_hist_row=(RtAdapt && SvGFOut && ctx.prev_hist_base)?(ctx.prev_hist_base+offset):nullptr;
    const int frame_parity=RtAdapt?ctx.frame_parity:0;
    const std::uint8_t* const dis_row=(RtAdapt && ctx.dis_base)?(ctx.dis_base+offset):nullptr;
    const int dis_uncover_spp=RtAdapt?ctx.dis_uncover_spp:0;
    const int dis_wake_spp=RtAdapt?ctx.dis_wake_spp:0;
    const int rt_ball_spp=RtAdapt?ctx.rt_ball_spp:0;
    const std::uint8_t* const ball_halo_row=(RtAdapt && ctx.ball_halo_base)?(ctx.ball_halo_base+offset):nullptr;
    const int rt_static_ball_spp=RtAdapt?ctx.rt_static_ball_spp:0;
    const std::uint16_t rt_static_ball_mask=RtAdapt?ctx.rt_static_ball_mask:0u;
    const int rt_amortize_mode=RtAdapt?ctx.rt_amortize_mode:0;
    const int amort_target4=RtAdapt?ctx.amort_target4:0;
    std::uint16_t* const amort_qmc_row=(RtAdapt && SvGFOut && ctx.amort_qmc_base)?(ctx.amort_qmc_base+offset):nullptr;
    const bool use_qmc_ovr=(RtAdapt && SvGFOut && amort_qmc_row!=nullptr);
    const std::uint16_t* const rt_ball_spp_table=RtAdapt?ctx.rt_ball_spp_table:nullptr;
    // Match build_svgf_static_gbuffer(): Felt -> 0, Lamp -> 31, other static Surface -> 1 + int(mat).
    constexpr std::int16_t svgf_mesh_felt = 0;
    constexpr std::int16_t svgf_mesh_timber = static_cast<std::int16_t>(1 + static_cast<int>(Timber));
    constexpr std::int16_t svgf_mesh_floor = static_cast<std::int16_t>(1 + static_cast<int>(Floor));
    constexpr std::int16_t svgf_mesh_cushion = static_cast<std::int16_t>(1 + static_cast<int>(CushionCloth));
    auto is_direct_split_gb = [&](const acg_svgf::GBufferPixel& gb) -> bool {
        return acg_scene_detail::is_direct_split_static_mesh_id(
            gb.mesh_id, gb.ny, direct_all_static, direct_include_floor,
            direct_timber_bevel, direct_pockets_and_vert);
    };
    (void)is_direct_split_gb;
    const bool has_pen=(sampling.penumbra.cells!=nullptr && sampling.penumbra.cell_px>0);
    const int pcell=has_pen?sampling.penumbra.cell_px:w;
    const uint16_t* const ball_tile_row=(sampling.ball_tiles.masks && y>=0 && (y>>3)<sampling.ball_tiles.gy)
        ? (sampling.ball_tiles.masks + static_cast<size_t>(y>>3)*static_cast<size_t>(sampling.ball_tiles.gx))
        : nullptr;
    const bool sobol=sampling.primary_sobol;
    const bool random_light=sampling.random_light;
    const bool use_analytic=(sampling.penumbra.mode!=AnalyticMode::Off);
    const PathControl path_control=sampling.path_control;
    const bool has_cv=(path_control.indirect_cv!=0);
    const bool has_area_cv=(path_control.analytic_area_cv!=0);
    (void)has_area_cv;
    const TemporalShadowAccess empty_temporal{};
    const float inv_spp=1.0f/spp;
    // Mode 1: 50% checkerboard skip from history_len >= 12; Mode 2: delayed 50% skip from history_len >= 20.
    // Mode 3: warmup-free 50% 4x1 micro-tile skip (h>=12) + per-pixel rendered-count QMC.
    // Mode 4: adaptive 2-tier 4x1 micro-tile skip (75% at h>=16 & rel_var<=0.15, else 50% at h>=12) + per-pixel QMC.
    // Mode 5: surface-aware 2-tier 4x1 micro-tile skip (Felt: 50% at h>=12, unocc Felt 75% at h>=14 & rvar<=0.15*m1^2+0.005;
    //         Non-Felt Timber/Cushion/Floor: 50% at h>=15, 75% at h>=20 & rel_var<=0.05) + per-pixel QMC.
    const float amort_hist_min=(rt_amortize_mode == 2) ? 20.f : 12.f;
    (void)amort_hist_min;
    (void)amort_target4;
    (void)amort_qmc_row;
    (void)use_qmc_ovr;
    (void)dir_row;
    (void)has_cv;
    const int xb=(x_begin<0)?0:x_begin;
    const int xe=(x_end<0 || x_end>w)?w:x_end;
    std::uint64_t samples_total=0;
    PenumbraHint ph{};
    for(int x0=xb;x0<xe;) {
        const int next_ball=ball_tile_row?((x0&~7)+8):xe;
        const int next_pen=has_pen?((x0/pcell)+1)*pcell:xe;
        const int x1=std::min(xe,std::min(next_ball,next_pen));
        if(has_pen) ph=lookup_penumbra_hint(sampling.penumbra,x0,y);
        if(ball_tile_row) ph.primary_ball_mask=ball_tile_row[x0>>3];
        const bool unocc_cell=(RtAdapt && rt_adaptive>0)?(ph.certified_cell && !ph.clipped_cell && ph.blocker_mask==0 && ph.contact_mask==0):false;
        int x=x0;
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_PRIMARY_SLATE) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
        if constexpr(FixedStage==2) {
            const float half_px=hi(.5f*footprint,0.f);
            const bool ball_free=(ph.primary_ball_mask==0u);
            auto emit_pixel=[&](int px,float r,float g,float b,float dr=0.f,float dg=0.f,float db=0.f) {
                if constexpr(SvGFOut) {
                    float* const dst=lin_row + 3*static_cast<size_t>(px);
                    if constexpr(SplitDirect) {
                        if(gb_row && is_direct_split_gb(gb_row[px])) {
                            float* const ddst=dir_row + 3*static_cast<size_t>(px);
                            float dd0=dr, dd1=dg, dd2=db;
                            float in0=r - dr, in1=g - dg, in2=b - db;
                            if(has_cv) {
                                if(in0<0.f) { dd0=std::max(0.f, r); in0=0.f; }
                                if(in1<0.f) { dd1=std::max(0.f, g); in1=0.f; }
                                if(in2<0.f) { dd2=std::max(0.f, b); in2=0.f; }
                            } else {
                                in0=std::max(0.f, in0);
                                in1=std::max(0.f, in1);
                                in2=std::max(0.f, in2);
                            }
                            if(ACG_UNLIKELY(has_area_cv)) {
                                if(dd0<0.f) { in0=std::max(0.f, in0 + dd0); dd0=0.f; }
                                if(dd1<0.f) { in1=std::max(0.f, in1 + dd1); dd1=0.f; }
                                if(dd2<0.f) { in2=std::max(0.f, in2 + dd2); dd2=0.f; }
                            }
                            ddst[0]=dd0; ddst[1]=dd1; ddst[2]=dd2;
                            dst[0]=in0; dst[1]=in1; dst[2]=in2;
                        } else {
                            if(has_cv || has_area_cv) {
                                r=std::max(0.f, r);
                                g=std::max(0.f, g);
                                b=std::max(0.f, b);
                            }
                            dst[0]=r; dst[1]=g; dst[2]=b;
                        }
                    } else {
                        if(has_cv || has_area_cv) {
                            r=std::max(0.f, r);
                            g=std::max(0.f, g);
                            b=std::max(0.f, b);
                        }
                        dst[0]=r; dst[1]=g; dst[2]=b;
                    }
                } else {
                    row[px]={display_byte(r), display_byte(g), display_byte(b)};
                }
            };
            int b1_x[4];
            Rng b1_rng[4];
            FirstSample b1_light[4];
            int n1=0;
            auto flush_b1_full=[&]() {
                Ray brays[4];
                float bdepths[4];
                FeltSlateEval fes[4];
                if(build_camera_slate4(b1_x,y,w,h,footprint,half_px,ball_free,b1_rng,b1_light,brays,bdepths,fes)) {
                    for(int k=0;k<4;++k) {
                        const int px=b1_x[k];
                        const float cv=shadows?shadows[px]:-1.f;
                        Vec vd{};
                        const Vec v=trace_primary_felt_precomputed(
                            brays[k],bdepths[k],fes[k],b0,0.f,b1_rng[k],use_analytic,cv,
                            footprint,b1_light[k],ph,empty_temporal,path_control,
                            SplitDirect ? &vd : nullptr,direct_include_floor);
                        emit_pixel(px,v.x,v.y,v.z,vd.x,vd.y,vd.z);
                    }
                } else {
                    for(int k=0;k<4;++k) {
                        const int px=b1_x[k];
                        const float cv=shadows?shadows[px]:-1.f;
                        Vec vd{};
                        const Vec v=trace_felt_pass<FeltPass::Full,2>(
                            brays[k],b0,2,0.f,b1_rng[k],use_analytic,cv,{},footprint,b1_light[k],ph,
                            empty_temporal,path_control,SplitDirect ? &vd : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                        emit_pixel(px,v.x,v.y,v.z,vd.x,vd.y,vd.z);
                    }
                }
                n1=0;
            };
            int b2_x[2];
            int b2_px4[4];
            Rng b2_rng[4];
            FirstSample b2_light[4];
            int n2=0;
            auto flush_b2_full=[&]() {
                Ray brays[4];
                float bdepths[4];
                FeltSlateEval fes[4];
                const float inv2=RtAdapt?(spp==2?inv_spp:0.5f):inv_spp;
                if(build_camera_slate4(b2_px4,y,w,h,footprint,half_px,ball_free,b2_rng,b2_light,brays,bdepths,fes)) {
                    for(int p=0;p<2;++p) {
                        const int px=b2_x[p];
                        const float cv=shadows?shadows[px]:-1.f;
                        Vec vd0{}, vd1{};
                        const Vec v0=trace_primary_felt_precomputed(
                            brays[2*p],bdepths[2*p],fes[2*p],b0,0.f,b2_rng[2*p],use_analytic,cv,
                            footprint,b2_light[2*p],ph,empty_temporal,path_control,
                            SplitDirect ? &vd0 : nullptr,direct_include_floor);
                        const Vec v1=trace_primary_felt_precomputed(
                            brays[2*p+1],bdepths[2*p+1],fes[2*p+1],b0,0.f,b2_rng[2*p+1],use_analytic,cv,
                            footprint,b2_light[2*p+1],ph,empty_temporal,path_control,
                            SplitDirect ? &vd1 : nullptr,direct_include_floor);
                        float r=0.f, g=0.f, b=0.f;
                        r+=v0.x; g+=v0.y; b+=v0.z;
                        r+=v1.x; g+=v1.y; b+=v1.z;
                        emit_pixel(px,r*inv2,g*inv2,b*inv2,(vd0.x+vd1.x)*inv2,(vd0.y+vd1.y)*inv2,(vd0.z+vd1.z)*inv2);
                    }
                } else {
                    for(int p=0;p<2;++p) {
                        const int px=b2_x[p];
                        const float cv=shadows?shadows[px]:-1.f;
                        Vec vd0{}, vd1{};
                        const Vec v0=trace_felt_pass<FeltPass::Full,2>(
                            brays[2*p],b0,2,0.f,b2_rng[2*p],use_analytic,cv,{},footprint,b2_light[2*p],ph,
                            empty_temporal,path_control,SplitDirect ? &vd0 : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                        const Vec v1=trace_felt_pass<FeltPass::Full,2>(
                            brays[2*p+1],b0,2,0.f,b2_rng[2*p+1],use_analytic,cv,{},footprint,b2_light[2*p+1],ph,
                            empty_temporal,path_control,SplitDirect ? &vd1 : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                        float r=0.f, g=0.f, b=0.f;
                        r+=v0.x; g+=v0.y; b+=v0.z;
                        r+=v1.x; g+=v1.y; b+=v1.z;
                        emit_pixel(px,r*inv2,g*inv2,b*inv2,(vd0.x+vd1.x)*inv2,(vd0.y+vd1.y)*inv2,(vd0.z+vd1.z)*inv2);
                    }
                }
                n2=0;
            };
            int amort_noskip_end=x;
            for(;x<x1;++x) {
                if constexpr(RtAdapt && SvGFOut) {
                    if(x>=amort_noskip_end && rt_amortize_mode>0 && static_safe_row && prev_hist_row) {
                        if(rt_amortize_mode>=3 && (x & 3)==0 && x+3<x1) {
                            const int st4=acg_svgf::rt_amortize_tile4_state(
                                x,y,rt_amortize_mode,frame_parity,amort_target4,
                                static_safe_row,prev_hist_row,dis_row,ball_halo_row,gb_row,unocc_cell);
                            if(st4>0) {
                                float* const dst=lin_row + 3*static_cast<size_t>(x);
                                dst[0]=-1.f; dst[1]=0.f; dst[2]=0.f;
                                dst[3]=-1.f; dst[4]=0.f; dst[5]=0.f;
                                dst[6]=-1.f; dst[7]=0.f; dst[8]=0.f;
                                dst[9]=-1.f; dst[10]=0.f; dst[11]=0.f;
                                x+=3;
                                continue;
                            }
                            if(st4==0) amort_noskip_end=x+4;
                        }
                        if(x>=amort_noskip_end) {
                            const std::uint8_t dis_flg_a=dis_row?dis_row[x]:0u;
                            const bool halo_a=(ball_halo_row!=nullptr && ball_halo_row[x]!=0u);
                            if(acg_svgf::rt_amortize_should_skip(x,y,rt_amortize_mode,frame_parity,amort_target4,amort_hist_min,
                                                                 static_safe_row,prev_hist_row,dis_flg_a,halo_a,gb_row,unocc_cell)) {
                                float* const dst=lin_row + 3*static_cast<size_t>(x);
                                dst[0]=-1.f; dst[1]=0.f; dst[2]=0.f;
                                continue;
                            }
                        }
                    }
                }
                const std::uint8_t dis_flg=dis_row?dis_row[x]:0u;
                const bool is_ball_halo=(ball_halo_row!=nullptr && ball_halo_row[x]!=0u);
                const std::uint16_t px_qmc_f=use_qmc_ovr ? (amort_qmc_row[x]++) : sampling.stbn_frame;
                int px_spp=spp;
                bool glass_or_ball=false;
                std::int16_t mid=0;
                bool is_glass_px=false;
                if constexpr(RtAdapt) {
                    const acg_svgf::GBufferPixel& gb=gb_row[x];
                    mid=gb.mesh_id;
                    is_glass_px=(gb.is_glass!=0);
                    if(rt_adaptive>0) {
                        bool edge_pen_block = false;
                        if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
                            edge_pen_block = ((dis_flg & acg_svgf::kDisWakeEdgePen) != 0u);
                        }
                        const bool low_var=(mid==svgf_mesh_floor) ||
                            (rt_adaptive<=2 && mid==svgf_mesh_felt && unocc_cell && !edge_pen_block) ||
                            (rt_adaptive==2 && !edge_pen_block && (mid==svgf_mesh_timber || mid==svgf_mesh_cushion));
                        if(low_var) px_spp=1;
                    }
                    if(dis_flg && !is_glass_px) {
                        if((dis_flg & acg_svgf::kDisGeoUncover) && dis_uncover_spp>px_spp)
                            px_spp=dis_uncover_spp;
                        if((dis_flg & acg_svgf::kDisWakeMask) && dis_wake_spp>px_spp)
                            px_spp=dis_wake_spp;
                    }
                    bool edge_strat_px = false;
                    if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
                        edge_strat_px = (mid >= 0 && mid < 100 && !is_glass_px &&
                            ((dis_flg & (acg_svgf::kDisWakeMask | acg_svgf::kDisWakeEdgePen)) != 0u));
                    }
                    glass_or_ball=edge_strat_px || (is_glass_px && rt_glass_spp>0) ||
                        (rt_ball_spp>0 && ((mid>=100 && !is_glass_px) || is_ball_halo));
                }
                if(!glass_or_ball && px_spp==1) {
                    if constexpr(RtAdapt) samples_total+=1u;
                    const auto col=static_cast<u32>(x);
                    const u32 fst=mix_bits(seed.sample_key ^ col);
                    const u32 pk=seed.path_key ^ hash32(col + 0x9e3779b9u);
                    const u32 lk=mix_bits(fst ^ 0x9e764389u);
                    const u32 ss=mix_bits(fst);
                    b1_x[n1]=x;
                    b1_rng[n1]={hash32((ss?ss:base_seed) ^ pk)};
                    b1_light[n1]=make_first_sample(random_light,0,lk,sobol,sampling,x,y,0u,false,px_qmc_f,use_qmc_ovr);
                    if(++n1==4) flush_b1_full();
                    continue;
                }
                if(!glass_or_ball && px_spp==2) {
                    if constexpr(RtAdapt) samples_total+=2u;
                    const auto col=static_cast<u32>(x);
                    const u32 fst=mix_bits(seed.sample_key ^ col);
                    const u32 pk=seed.path_key ^ hash32(col + 0x9e3779b9u);
                    const u32 lk=mix_bits(fst ^ 0x9e764389u);
                    const u32 s0=mix_bits(fst);
                    const u32 s1=mix_bits(fst + 1u);
                    const int base=n2*2;
                    b2_x[n2]=x;
                    b2_px4[base]=x; b2_px4[base+1]=x;
                    b2_rng[base]={hash32((s0?s0:base_seed) ^ pk)};
                    b2_rng[base+1]={hash32((s1?s1:base_seed) ^ pk)};
                    b2_light[base]=make_first_sample(random_light,0,lk,sobol,sampling,x,y,0u,false,px_qmc_f,use_qmc_ovr);
                    b2_light[base+1]=make_first_sample(random_light,1,lk,sobol,sampling,x,y,0u,false,px_qmc_f,use_qmc_ovr);
                    if(++n2==2) flush_b2_full();
                    continue;
                }
                bool px_sobol=sobol;
                PathControl px_pc=path_control;
                if constexpr(RtAdapt) {
                    if(is_glass_px && rt_glass_spp>0) {
                        const bool adj_g = (!is_glass_mesh_id(mid) && mid < 100 && rt_glass_spp > 32)
                            ? acg_svgf::is_adj_glass_ball(ctx.gb_base, x, y, w, h) : false;
                        int g_spp=(!is_glass_mesh_id(mid) && mid<100 && !adj_g && rt_glass_spp>32) ? 32 : rt_glass_spp;
                        if(rt_ball_spp_table && mid>=100 && mid<116) {
                            const int tbl=static_cast<int>(rt_ball_spp_table[mid-100]);
                            if(is_glass_mesh_id(mid)) {
                                if(tbl>0) g_spp=tbl;
                            } else if(tbl>g_spp) {
                                g_spp=tbl;
                            }
                        }
                        if(g_spp>px_spp) px_spp=g_spp;
                        if(!rt_ball_spp_table && rt_ball_spp>px_spp && mid>=100 && !is_glass_mesh_id(mid)) px_spp=rt_ball_spp;
                        px_sobol=!random_light;
                        px_pc=path_control;
                        px_pc.rr_start=3; px_pc.primary_nee=0; px_pc.indirect_nee=0; px_pc.flux_nee=0;
                        px_pc.edge_wake_strat=0; px_pc.edge_wake_mask=0;
                    } else if(rt_ball_spp>0 && ((mid>=100 && !is_glass_px) || is_ball_halo)) {
                        if(rt_ball_spp_table && mid>=100 && mid<116 && rt_ball_spp_table[mid-100]>0u) {
                            const int tbl=static_cast<int>(rt_ball_spp_table[mid-100]);
                            if(tbl>px_spp) px_spp=tbl;
                        } else if(rt_static_ball_spp>0 && mid>=100 && mid<116 && ((rt_static_ball_mask>>(mid-100))&1u)) {
                            if(rt_static_ball_spp>px_spp) px_spp=rt_static_ball_spp;
                        } else if(rt_ball_spp>px_spp) {
                            px_spp=rt_ball_spp;
                        }
                        px_sobol=!random_light;
                        px_pc=path_control;
                        px_pc.rr_start=static_cast<std::int8_t>(std::max<int>(path_control.rr_start,1));
                        px_pc.primary_nee=0; px_pc.indirect_nee=0; px_pc.flux_nee=0;
                        px_pc.edge_wake_strat=0; px_pc.edge_wake_mask=0;
                    }
                    if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
                        if (mid >= 0 && mid < 100 && !is_glass_px &&
                            ((dis_flg & (acg_svgf::kDisWakeMask | acg_svgf::kDisWakeEdgePen)) != 0u)) {
                            px_pc.edge_wake_strat = 2u;
                        } else if constexpr (acg_scene_detail::phys_edge_lights_enabled) {
                            if (rt_adaptive <= 2 &&
                                (mid == 0 || (mid > 0 && mid < 100 && !is_glass_px && gb_row[x].ny > 0.99f))) {
                                px_pc.edge_wake_strat = 3u;
                            }
                        }
                    }
                    samples_total+=static_cast<std::uint64_t>(px_spp);
                }
                const auto column=static_cast<u32>(x);
                const u32 first=mix_bits(seed.sample_key ^ column);
                const u32 path_key=seed.path_key ^ hash32(column + 0x9e3779b9u);
                const u32 light_key=mix_bits(first ^ 0x9e764389u);
                const float cached=shadows?shadows[x]:-1.f;
                float r=0.f, g=0.f, b=0.f;
                float dr=0.f, dg=0.f, db=0.f;
                int s=0;
                const int px4[4]={x,x,x,x};
                for(;s+3<px_spp;s+=4) {
                    Rng rngs[4];
                    FirstSample lights[4];
                    Ray rays[4];
                    float depths[4];
                    FeltSlateEval fes[4];
                    for(int k=0;k<4;++k) {
                        const u32 sseed=mix_bits(first + static_cast<u32>(s+k));
                        rngs[k]={hash32((sseed?sseed:base_seed) ^ path_key)};
                        lights[k]=make_first_sample(random_light,s+k,light_key,px_sobol,sampling,x,y,0u,false,px_qmc_f,use_qmc_ovr);
                    }
                    if(build_camera_slate4(px4,y,w,h,footprint,half_px,ball_free,rngs,lights,rays,depths,fes)) {
                        for(int k=0;k<4;++k) {
                            Vec vd{};
                            const Vec v=trace_primary_felt_precomputed(
                                rays[k],depths[k],fes[k],b0,0.f,rngs[k],use_analytic,cached,
                                footprint,lights[k],ph,empty_temporal,px_pc,SplitDirect ? &vd : nullptr,direct_include_floor);
                            r+=v.x; g+=v.y; b+=v.z;
                            if constexpr(SplitDirect) { dr+=vd.x; dg+=vd.y; db+=vd.z; }
                        }
                    } else {
                        for(int k=0;k<4;++k) {
                            Vec vd{};
                            const Vec v=trace_felt_pass<FeltPass::Full,2>(
                                rays[k],b0,2,0.f,rngs[k],use_analytic,cached,{},footprint,lights[k],ph,
                                empty_temporal,px_pc,SplitDirect ? &vd : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                            r+=v.x; g+=v.y; b+=v.z;
                            if constexpr(SplitDirect) { dr+=vd.x; dg+=vd.y; db+=vd.z; }
                        }
                    }
                }
                for(;s<px_spp;++s) {
                    const u32 sseed=mix_bits(first + static_cast<u32>(s));
                    Rng rng={hash32((sseed?sseed:base_seed) ^ path_key)};
                    const FirstSample light=make_first_sample(random_light,s,light_key,px_sobol,sampling,x,y,0u,false,px_qmc_f,use_qmc_ovr);
                    const Ray ray=camera(x,y,w,h,2,footprint,rng,light);
                    Vec vd{};
                    const Vec v=trace_felt_pass<FeltPass::Full,2>(
                        ray,b0,2,0.f,rng,use_analytic,cached,{},footprint,light,ph,
                        empty_temporal,px_pc,SplitDirect ? &vd : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                    r+=v.x; g+=v.y; b+=v.z;
                    if constexpr(SplitDirect) { dr+=vd.x; dg+=vd.y; db+=vd.z; }
                }
                const float inv=RtAdapt?(px_spp==spp?inv_spp:(px_spp==1?1.0f:1.0f/px_spp)):inv_spp;
                emit_pixel(x,r*inv,g*inv,b*inv,dr*inv,dg*inv,db*inv);
            }
            if(n1) {
                for(int k=0;k<n1;++k) {
                    const int px=b1_x[k];
                    const float cv=shadows?shadows[px]:-1.f;
                    const Ray r1=camera(px,y,w,h,2,footprint,b1_rng[k],b1_light[k]);
                    Vec vd{};
                    const Vec v=trace_felt_pass<FeltPass::Full,2>(
                        r1,b0,2,0.f,b1_rng[k],use_analytic,cv,{},footprint,b1_light[k],ph,
                        empty_temporal,path_control,SplitDirect ? &vd : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                    emit_pixel(px,v.x,v.y,v.z,vd.x,vd.y,vd.z);
                }
            }
            if(n2) {
                const int px=b2_x[0];
                const float cv=shadows?shadows[px]:-1.f;
                const Ray r0=camera(px,y,w,h,2,footprint,b2_rng[0],b2_light[0]);
                Vec vd0{}, vd1{};
                const Vec v0=trace_felt_pass<FeltPass::Full,2>(
                    r0,b0,2,0.f,b2_rng[0],use_analytic,cv,{},footprint,b2_light[0],ph,
                    empty_temporal,path_control,SplitDirect ? &vd0 : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                const Ray r1=camera(px,y,w,h,2,footprint,b2_rng[1],b2_light[1]);
                const Vec v1=trace_felt_pass<FeltPass::Full,2>(
                    r1,b0,2,0.f,b2_rng[1],use_analytic,cv,{},footprint,b2_light[1],ph,
                    empty_temporal,path_control,SplitDirect ? &vd1 : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                float r=0.f, g=0.f, b=0.f;
                r+=v0.x; g+=v0.y; b+=v0.z;
                r+=v1.x; g+=v1.y; b+=v1.z;
                const float inv2=RtAdapt?(spp==2?inv_spp:0.5f):inv_spp;
                emit_pixel(px,r*inv2,g*inv2,b*inv2,(vd0.x+vd1.x)*inv2,(vd0.y+vd1.y)*inv2,(vd0.z+vd1.z)*inv2);
            }
        }
#endif
        int amort_noskip_end=x;
        for(;x<x1;++x) {
            if constexpr(RtAdapt && SvGFOut) {
                if(x>=amort_noskip_end && rt_amortize_mode>0 && static_safe_row && prev_hist_row) {
                    if(rt_amortize_mode>=3 && (x & 3)==0 && x+3<x1) {
                        const int st4=acg_svgf::rt_amortize_tile4_state(
                            x,y,rt_amortize_mode,frame_parity,amort_target4,
                            static_safe_row,prev_hist_row,dis_row,ball_halo_row,gb_row,unocc_cell);
                        if(st4>0) {
                            float* const dst=lin_row + 3*static_cast<size_t>(x);
                            dst[0]=-1.f; dst[1]=0.f; dst[2]=0.f;
                            dst[3]=-1.f; dst[4]=0.f; dst[5]=0.f;
                            dst[6]=-1.f; dst[7]=0.f; dst[8]=0.f;
                            dst[9]=-1.f; dst[10]=0.f; dst[11]=0.f;
                            x+=3;
                            continue;
                        }
                        if(st4==0) amort_noskip_end=x+4;
                    }
                    if(x>=amort_noskip_end) {
                        const std::uint8_t dis_flg_a=dis_row?dis_row[x]:0u;
                        const bool halo_a=(ball_halo_row!=nullptr && ball_halo_row[x]!=0u);
                        if(acg_svgf::rt_amortize_should_skip(x,y,rt_amortize_mode,frame_parity,amort_target4,amort_hist_min,
                                                             static_safe_row,prev_hist_row,dis_flg_a,halo_a,gb_row,unocc_cell)) {
                            float* const dst=lin_row + 3*static_cast<size_t>(x);
                            dst[0]=-1.f;
                            dst[1]=0.f;
                            dst[2]=0.f;
                            continue;
                        }
                    }
                }
            }
            const std::uint8_t dis_flg=dis_row?dis_row[x]:0u;
            const bool is_ball_halo=(ball_halo_row!=nullptr && ball_halo_row[x]!=0u);
            const std::uint16_t px_qmc_f=use_qmc_ovr ? (amort_qmc_row[x]++) : sampling.stbn_frame;
            int px_spp=spp;
            bool px_sobol=sobol;
            PathControl px_pc=path_control;
            if constexpr(RtAdapt) {
                const acg_svgf::GBufferPixel& gb=gb_row[x];
                const std::int16_t mid=gb.mesh_id;
                if(rt_adaptive>0) {
                    bool edge_pen_block = false;
                    if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
                        edge_pen_block = ((dis_flg & acg_svgf::kDisWakeEdgePen) != 0u);
                    }
                    const bool low_var=(mid==svgf_mesh_floor) ||
                        (rt_adaptive<=2 && mid==svgf_mesh_felt && unocc_cell && !edge_pen_block) ||
                        (rt_adaptive==2 && !edge_pen_block && (mid==svgf_mesh_timber || mid==svgf_mesh_cushion));
                    if(low_var) px_spp=1;
                }
                if(dis_flg && !gb.is_glass) {
                    if((dis_flg & acg_svgf::kDisGeoUncover) && dis_uncover_spp>px_spp)
                        px_spp=dis_uncover_spp;
                    if((dis_flg & acg_svgf::kDisWakeMask) && dis_wake_spp>px_spp)
                        px_spp=dis_wake_spp;
                }
                if(gb.is_glass && rt_glass_spp>0) {
                    const bool adj_g = (!is_glass_mesh_id(mid) && mid < 100 && rt_glass_spp > 32)
                        ? acg_svgf::is_adj_glass_ball(ctx.gb_base, x, y, w, h) : false;
                    int g_spp=(!is_glass_mesh_id(mid) && mid<100 && !adj_g && rt_glass_spp>32) ? 32 : rt_glass_spp;
                    if(rt_ball_spp_table && mid>=100 && mid<116) {
                        const int tbl=static_cast<int>(rt_ball_spp_table[mid-100]);
                        if(is_glass_mesh_id(mid)) {
                            if(tbl>0) g_spp=tbl;
                        } else if(tbl>g_spp) {
                            g_spp=tbl;
                        }
                    }
                    if(g_spp>px_spp) px_spp=g_spp;
                    if(!rt_ball_spp_table && rt_ball_spp>px_spp && mid>=100 && !is_glass_mesh_id(mid)) px_spp=rt_ball_spp;
                    px_sobol=!random_light;
                    px_pc=path_control;
                    px_pc.rr_start=3; px_pc.primary_nee=0; px_pc.indirect_nee=0; px_pc.flux_nee=0;
                    px_pc.edge_wake_strat=0; px_pc.edge_wake_mask=0;
                } else if(rt_ball_spp>0 && ((mid>=100 && !gb.is_glass) || is_ball_halo)) {
                    if(rt_ball_spp_table && mid>=100 && mid<116 && rt_ball_spp_table[mid-100]>0u) {
                        const int tbl=static_cast<int>(rt_ball_spp_table[mid-100]);
                        if(tbl>px_spp) px_spp=tbl;
                    } else if(rt_static_ball_spp>0 && mid>=100 && mid<116 && ((rt_static_ball_mask>>(mid-100))&1u)) {
                        if(rt_static_ball_spp>px_spp) px_spp=rt_static_ball_spp;
                    } else if(rt_ball_spp>px_spp) {
                        px_spp=rt_ball_spp;
                    }
                    px_sobol=!random_light;
                    px_pc=path_control;
                    px_pc.rr_start=static_cast<std::int8_t>(std::max<int>(path_control.rr_start,1));
                    px_pc.primary_nee=0; px_pc.indirect_nee=0; px_pc.flux_nee=0;
                    px_pc.edge_wake_strat=0; px_pc.edge_wake_mask=0;
                }
                if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
                    if (mid >= 0 && mid < 100 && !gb.is_glass &&
                        ((dis_flg & (acg_svgf::kDisWakeMask | acg_svgf::kDisWakeEdgePen)) != 0u)) {
                        px_pc.edge_wake_strat = 2u;
                    } else if constexpr (acg_scene_detail::phys_edge_lights_enabled) {
                        if (rt_adaptive <= 2 &&
                            (mid == 0 || (mid > 0 && mid < 100 && !gb.is_glass && gb.ny > 0.99f))) {
                            px_pc.edge_wake_strat = 3u;
                        }
                    }
                }
                samples_total+=static_cast<std::uint64_t>(px_spp);
            }
            const auto column=static_cast<u32>(x);
            const u32 first=mix_bits(seed.sample_key ^ column);
            const u32 path_key=seed.path_key ^ hash32(column + 0x9e3779b9u);
            const u32 light_key=mix_bits(first ^ 0x9e764389u);
            const float cached=shadows?shadows[x]:-1.f;
            float r=0, g=0, b=0;
            float dr=0, dg=0, db=0;
            for(int s=0;s<px_spp;++s) {
                const u32 sseed=mix_bits(first + static_cast<u32>(s));
                Rng rng={hash32((sseed?sseed:base_seed) ^ path_key)};
                const FirstSample light=make_first_sample(random_light,s,light_key,px_sobol,sampling,x,y,0u,false,px_qmc_f,use_qmc_ovr);
                const Ray ray=camera(x,y,w,h,stage,footprint,rng,light);
                Vec vd{};
                const Vec v=trace_felt_pass<FeltPass::Full,FixedStage>(
                    ray,b0,stage,0.f,rng,use_analytic,cached,{},footprint,light,ph,
                    empty_temporal,px_pc,SplitDirect ? &vd : nullptr,direct_all_static,direct_include_floor,direct_timber_bevel,false,direct_pockets_and_vert);
                r+=v.x; g+=v.y; b+=v.z;
                if constexpr(SplitDirect) { dr+=vd.x; dg+=vd.y; db+=vd.z; }
            }
            const float inv=RtAdapt?(px_spp==spp?inv_spp:(px_spp==1?1.0f:1.0f/px_spp)):inv_spp;
            if constexpr(SvGFOut) {
                float* const dst=lin_row + 3*static_cast<size_t>(x);
                if constexpr(SplitDirect) {
                    if(gb_row && is_direct_split_gb(gb_row[x])) {
                        float* const ddst=dir_row + 3*static_cast<size_t>(x);
                        float dd0=dr*inv, dd1=dg*inv, dd2=db*inv;
                        float in0=(r - dr)*inv, in1=(g - dg)*inv, in2=(b - db)*inv;
                        if(ACG_UNLIKELY(has_cv)) {
                            if(in0<0.f) { dd0=std::max(0.f, r*inv); in0=0.f; }
                            if(in1<0.f) { dd1=std::max(0.f, g*inv); in1=0.f; }
                            if(in2<0.f) { dd2=std::max(0.f, b*inv); in2=0.f; }
                        } else {
                            in0=std::max(0.f, in0);
                            in1=std::max(0.f, in1);
                            in2=std::max(0.f, in2);
                        }
                        if(ACG_UNLIKELY(has_area_cv)) {
                            if(dd0<0.f) { in0=std::max(0.f, in0 + dd0); dd0=0.f; }
                            if(dd1<0.f) { in1=std::max(0.f, in1 + dd1); dd1=0.f; }
                            if(dd2<0.f) { in2=std::max(0.f, in2 + dd2); dd2=0.f; }
                        }
                        ddst[0]=dd0; ddst[1]=dd1; ddst[2]=dd2;
                        dst[0]=in0; dst[1]=in1; dst[2]=in2;
                    } else {
                        float or0=r*inv, og0=g*inv, ob0=b*inv;
                        if(ACG_UNLIKELY(has_cv || has_area_cv)) {
                            if(or0<0.f) or0=0.f;
                            if(og0<0.f) og0=0.f;
                            if(ob0<0.f) ob0=0.f;
                        }
                        dst[0]=or0; dst[1]=og0; dst[2]=ob0;
                    }
                } else {
                    float or0=r*inv, og0=g*inv, ob0=b*inv;
                    if(ACG_UNLIKELY(has_cv || has_area_cv)) {
                        if(or0<0.f) or0=0.f;
                        if(og0<0.f) og0=0.f;
                        if(ob0<0.f) ob0=0.f;
                    }
                    dst[0]=or0;
                    dst[1]=og0;
                    dst[2]=ob0;
                }
            } else {
                row[x]={display_byte(r*inv), display_byte(g*inv), display_byte(b*inv)};
            }
        }
        x0=x1;
    }
    return samples_total;
}
#endif

#ifdef __CUDACC__
using acg_felt::Grid;
static_assert(ball_detail_radius < acg_felt::contact_pad, "The local sampler needs the full path outside the felt cache.");

// Zero-ABI device constant for Wave-22 Neyman warp-tile amortization alignment.
static __device__ __constant__ int d_neyman_amort_align = 0;

__device__ inline float cuda_linear_to_display_unit(float linear) {
    if (!(linear > 0.0f) || !isfinite(linear)) return 0.0f;
    const float t = linear > 1.0f ? 1.0f - 1.0f / (1.0f + linear) : linear / (1.0f + linear);
    return t <= 0.0031308f ? 12.92f * t : 1.055f * powf(t, 1.0f / 2.4f) - 0.055f;
}

inline acg_launch::CudaFrameParams make_cuda_frame_params(
    RGB8* pixels, float2* pilot_stats, float* linear_hdr,
    size_t count, int w, int h, float footprint, int stage, int spp,
    const Balls* device_balls, unsigned poses, u32 sample_seed,
    const float* cache, const Sampling& sampling, Grid felt = {},
    std::uint8_t* temporal_vis = nullptr,
    const acg_scene_detail::TemporalShadowState& temporal_state = {},
    const acg_svgf::GBufferPixel* gbuf = nullptr,
    const std::uint8_t* ball_halo = nullptr,
    int rt_adaptive = 0, int rt_glass_spp = 0, int rt_ball_spp = 0,
    const std::uint8_t* disocclude = nullptr,
    int dis_uncover_spp = 0, int dis_wake_spp = 0,
    int rt_static_ball_spp = 0, std::uint16_t rt_static_ball_mask = 0u,
    float* direct_hdr = nullptr,
    const std::uint16_t* rt_ball_spp_table = nullptr,
    bool direct_all_static = false,
    const std::uint8_t* static_safe = nullptr,
    const acg_svgf::HistoryPixel* prev_hist = nullptr,
    std::uint16_t* amort_qmc_cnt = nullptr,
    int rt_amortize_mode = 0, int amort_target4 = 0, int amort_frame_parity = 0, float amort_hist_min = 4.f,
    const std::uint16_t* primary_ball_tiles = nullptr, int primary_ball_gx = 0, int primary_ball_gy = 0,
    const int* dis_budget_dev = nullptr,
    acg_launch::CudaHotSample* hot_samples = nullptr,
    unsigned long long* hot_count = nullptr,
    unsigned int* hot_cursor = nullptr,
    std::uint32_t hot_capacity = 0,
    int split_spp_thresh = 0,
    acg_launch::CudaHotSample* glass_samples = nullptr,
    unsigned long long* glass_count = nullptr,
    unsigned int* glass_cursor = nullptr,
    std::uint32_t glass_capacity = 0,
    const std::uint8_t* pca_pixel_role = nullptr,
    const std::uint32_t* pca_fallback_pixels = nullptr,
    const unsigned int* pca_fallback_count = nullptr,
    unsigned int* pca_fallback_cursor = nullptr,
    int pca_anchor_spp = 0,
    std::uint32_t pca_fallback_cap = 0u,
    bool direct_include_floor = false,
    const std::uint8_t* edge_wake_mask = nullptr,
    unsigned int* split_overflow_count = nullptr,
    bool pca_anchor_edge_all = false,
    const std::uint8_t* led_owned = nullptr,
    bool ball_inee = false,
    int led_direct_mode = 0,
    const std::uint8_t* pca_tile_converged = nullptr,
    const std::int16_t* pca_grid_tile_id = nullptr,
    int pca_tile_px = 0,
    int pca_grid_nx = 0,
    int pca_grid_ny = 0,
    const std::uint8_t* neyman_tile_pass1_spp = nullptr,
    const std::uint8_t* neyman_px_hot_spp = nullptr,
    int neyman_tile_nx = 0,
    bool direct_timber_bevel = false,
    bool split_ball_spec = false,
    bool direct_pockets_and_vert = false,
    int ball_rr_start = 0) {
    acg_launch::CudaFrameParams fp{};
    fp.pixels = pixels;
    fp.pilot_stats = pilot_stats;
    fp.linear_hdr = linear_hdr;
    fp.direct_hdr = direct_hdr;
    fp.balls = device_balls;
    fp.shadow_cache = cache;
    fp.felt_preview_mask = sampling.felt_preview_mask;
    fp.adaptive_tile_spp = sampling.adaptive_tile_spp;
    fp.felt_values = felt.values;
    fp.temporal_vis = temporal_vis;
    fp.gbuf = gbuf;
    fp.ball_halo = ball_halo;
    fp.disocclude = disocclude;
    fp.static_safe = static_safe;
    fp.prev_hist = prev_hist;
    fp.amort_qmc_cnt = amort_qmc_cnt;
    fp.primary_ball_tiles = primary_ball_tiles;
    fp.dis_budget_dev = dis_budget_dev;
    fp.hot_samples = hot_samples;
    fp.hot_count = hot_count;
    fp.hot_cursor = hot_cursor;
    fp.glass_samples = glass_samples;
    fp.glass_count = glass_count;
    fp.glass_cursor = glass_cursor;
    fp.split_overflow_count = split_overflow_count;
    fp.edge_wake_mask = edge_wake_mask;
    fp.pca_pixel_role = pca_pixel_role;
    fp.pca_fallback_pixels = pca_fallback_pixels;
    fp.pca_fallback_count = pca_fallback_count;
    fp.pca_fallback_cursor = pca_fallback_cursor;
    fp.led_owned = led_owned;
    fp.neyman_tile_pass1_spp = neyman_tile_pass1_spp;
    fp.neyman_px_hot_spp = neyman_px_hot_spp;
    fp.pca_tile_converged = pca_tile_converged;
    fp.pca_grid_tile_id = pca_grid_tile_id;
    fp.count = count;
    fp.w = w;
    fp.h = h;
    fp.stage = stage;
    fp.spp = spp;
    fp.poses = poses;
    fp.sample_seed = sample_seed;
    fp.footprint = footprint;
    fp.felt_w = felt.width;
    fp.felt_h = felt.height;
    fp.local_spp = sampling.local_spp;
    fp.background_spp = sampling.background_spp;
    fp.glass_spp = sampling.glass_spp;
    fp.bed_spp = sampling.bed_spp;
    fp.glass_halo_spp = sampling.glass_halo_spp;
    fp.rail_spp = sampling.rail_spp;
    fp.far_rail_spp = sampling.far_rail_spp;
    fp.local_core_spp = sampling.local_core_spp;
    fp.felt_preview_even_spp = sampling.felt_preview_even_spp;
    fp.felt_preview_odd_spp = sampling.felt_preview_odd_spp;
    fp.adaptive_tile_px = sampling.adaptive_tile_px;
    fp.adaptive_tx = sampling.adaptive_tx;
    fp.rt_adaptive = rt_adaptive;
    fp.rt_glass_spp = rt_glass_spp;
    fp.rt_ball_spp = rt_ball_spp;
    fp.rt_static_ball_spp = rt_static_ball_spp;
    fp.rt_static_ball_mask = rt_static_ball_mask;
    if (rt_ball_spp_table) {
        for (int b = 0; b < 16; ++b) fp.rt_ball_spp_table[b] = rt_ball_spp_table[b];
        fp.has_rt_ball_spp_table = 1u;
    }
    fp.direct_all_static = direct_all_static ? 1u : 0u;
    fp.direct_include_floor = direct_include_floor ? 1u : 0u;
    fp.motion_interp = sampling.motion_interp ? 1u : 0u;
    fp.primary_ball_gx = primary_ball_gx;
    fp.primary_ball_gy = primary_ball_gy;
    fp.rt_amortize_mode = rt_amortize_mode;
    fp.amort_target4 = amort_target4;
    fp.amort_frame_parity = amort_frame_parity;
    fp.amort_hist_min = amort_hist_min;
    fp.split_spp_thresh = split_spp_thresh;
    fp.hot_capacity = hot_capacity;
    fp.glass_capacity = glass_capacity;
    fp.pca_anchor_spp = pca_anchor_spp;
    fp.pca_fallback_cap = pca_fallback_cap;
    fp.pca_anchor_edge_all = pca_anchor_edge_all ? 1u : 0u;
    fp.ball_inee = ball_inee ? 1u : 0u;
    fp.led_direct_mode = static_cast<std::uint8_t>((led_direct_mode < 0) ? 0 : (led_direct_mode > 2 ? 2 : led_direct_mode));
    fp.neyman_tile_nx = neyman_tile_nx;
    fp.direct_timber_bevel = direct_timber_bevel ? 1u : 0u;
    fp.split_ball_spec = split_ball_spec ? 1u : 0u;
    fp.direct_pockets_and_vert = direct_pockets_and_vert ? 1u : 0u;
    fp.ball_rr_start = static_cast<std::uint8_t>((ball_rr_start < 0) ? 0 : (ball_rr_start > 3 ? 3 : ball_rr_start));
    fp.pca_tile_px = pca_tile_px;
    fp.pca_grid_nx = pca_grid_nx;
    fp.pca_grid_ny = pca_grid_ny;
    fp.dis_uncover_spp = dis_uncover_spp;
    fp.dis_wake_spp = dis_wake_spp;
    fp.stbn_seed = sampling.stbn_seed;
    fp.stbn_frame = sampling.stbn_frame;
    fp.stbn = sampling.stbn;
    fp.felt_preview_feather = sampling.felt_preview_feather;
    fp.far_rail_filter = sampling.far_rail_filter ? 1u : 0u;
    fp.random_light = sampling.random_light ? 1u : 0u;
    fp.local_sobol = sampling.local_sobol ? 1u : 0u;
    fp.rail_sobol = sampling.rail_sobol ? 1u : 0u;
    fp.primary_sobol = sampling.primary_sobol ? 1u : 0u;
    fp.felt_preview_sparse = sampling.felt_preview_sparse ? 1u : 0u;
    fp.penumbra = sampling.penumbra;
    fp.path_control = sampling.path_control;
    fp.temporal_state = temporal_state;
    return fp;
}

__device__ inline Sampling unpack_cuda_sampling(const acg_launch::CudaFrameParams& fp) {
    Sampling s{};
    s.local_spp = fp.local_spp;
    s.background_spp = fp.background_spp;
    s.glass_spp = fp.glass_spp;
    s.bed_spp = fp.bed_spp;
    s.glass_halo_spp = fp.glass_halo_spp;
    s.rail_spp = fp.rail_spp;
    s.far_rail_spp = fp.far_rail_spp;
    s.far_rail_filter = fp.far_rail_filter != 0u;
    s.local_core_spp = fp.local_core_spp;
    s.random_light = fp.random_light != 0u;
    s.local_sobol = fp.local_sobol != 0u;
    s.rail_sobol = fp.rail_sobol != 0u;
    s.primary_sobol = fp.primary_sobol != 0u;
    s.felt_preview_mask = fp.felt_preview_mask;
    s.felt_preview_even_spp = fp.felt_preview_even_spp;
    s.felt_preview_odd_spp = fp.felt_preview_odd_spp;
    s.felt_preview_sparse = fp.felt_preview_sparse != 0u;
    s.felt_preview_feather = fp.felt_preview_feather;
    s.penumbra = fp.penumbra;
    s.ball_tiles = {fp.primary_ball_tiles, fp.primary_ball_gx, fp.primary_ball_gy};
    s.adaptive_tile_spp = fp.adaptive_tile_spp;
    s.adaptive_tile_px = fp.adaptive_tile_px;
    s.adaptive_tx = fp.adaptive_tx;
    s.path_control = fp.path_control;
    s.stbn = fp.stbn;
    s.stbn_seed = fp.stbn_seed;
    s.stbn_frame = fp.stbn_frame;
    s.motion_interp = fp.motion_interp != 0u;
    return s;
}

// Empirically optimal Hopper sm_90 launch bounds (i5 H100 PCIe sweep across 128r/168r/255r & 32t/64t):
// - Split realtime kernels (Pass1/P2_Hot/P2_Glass): 255r (8 warps/SM) minimizes spills & wins C3/C4/1080p/S2/S3.
// - Monolithic raw kernel (C0_Raw / pilot): 168r (12 warps/SM) wins by hiding latency under higher intrinsic live state.
#ifndef ACG_CUDA_MIN_BLOCKS
#define ACG_CUDA_MIN_BLOCKS 2
#endif
#ifndef ACG_CUDA_PASS1_MIN_BLOCKS
#define ACG_CUDA_PASS1_MIN_BLOCKS ACG_CUDA_MIN_BLOCKS
#endif
#ifndef ACG_CUDA_HOT_BLOCK_THREADS
#define ACG_CUDA_HOT_BLOCK_THREADS 128
#endif
#ifndef ACG_CUDA_HOT_MIN_BLOCKS
#define ACG_CUDA_HOT_MIN_BLOCKS ACG_CUDA_MIN_BLOCKS
#endif
#ifndef ACG_CUDA_GLASS_BLOCK_THREADS
#define ACG_CUDA_GLASS_BLOCK_THREADS 64
#endif
#ifndef ACG_CUDA_GLASS_MIN_BLOCKS
#define ACG_CUDA_GLASS_MIN_BLOCKS 4
#endif
#ifndef ACG_CUDA_RAW_MIN_BLOCKS
#define ACG_CUDA_RAW_MIN_BLOCKS 3
#endif
static_assert(acg_launch::kTileBlockThreads == 128,
              "acg_tile_pixel_amort requires 128 threads (4 warps) per CTA.");
static_assert(ACG_CUDA_HOT_BLOCK_THREADS >= 32 && ACG_CUDA_HOT_BLOCK_THREADS <= 1024 &&
              (ACG_CUDA_HOT_BLOCK_THREADS % 32) == 0,
              "ACG_CUDA_HOT_BLOCK_THREADS must be a multiple of 32 in [32, 1024].");
static_assert(ACG_CUDA_GLASS_BLOCK_THREADS >= 32 && ACG_CUDA_GLASS_BLOCK_THREADS <= 1024 &&
              (ACG_CUDA_GLASS_BLOCK_THREADS % 32) == 0,
              "ACG_CUDA_GLASS_BLOCK_THREADS must be a multiple of 32 in [32, 1024].");
static_assert(ACG_CUDA_PASS1_MIN_BLOCKS >= 1 && acg_launch::kTileBlockThreads * ACG_CUDA_PASS1_MIN_BLOCKS <= 2048,
              "ACG_CUDA_PASS1_MIN_BLOCKS exceeds SM max resident threads (2048).");
static_assert(ACG_CUDA_HOT_MIN_BLOCKS >= 1 && ACG_CUDA_HOT_BLOCK_THREADS * ACG_CUDA_HOT_MIN_BLOCKS <= 2048,
              "ACG_CUDA_HOT_BLOCK_THREADS * ACG_CUDA_HOT_MIN_BLOCKS exceeds SM max resident threads (2048).");
static_assert(ACG_CUDA_GLASS_MIN_BLOCKS >= 1 && ACG_CUDA_GLASS_BLOCK_THREADS * ACG_CUDA_GLASS_MIN_BLOCKS <= 2048,
              "ACG_CUDA_GLASS_BLOCK_THREADS * ACG_CUDA_GLASS_MIN_BLOCKS exceeds SM max resident threads (2048).");
static_assert(ACG_CUDA_RAW_MIN_BLOCKS >= 1 && acg_launch::kTileBlockThreads * ACG_CUDA_RAW_MIN_BLOCKS <= 2048,
              "ACG_CUDA_RAW_MIN_BLOCKS exceeds SM max resident threads (2048).");

__global__ ACG_LAUNCH_BOUNDS(128, ACG_CUDA_RAW_MIN_BLOCKS)
void pilot_pixel_stats(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp) {
    using namespace acg_scene_detail;
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= fp.w || y >= fp.h) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(fp.w) + static_cast<size_t>(x);
    const Sampling sampling = unpack_cuda_sampling(fp);
    const RowSeed row = row_seed(y, fp.sample_seed);
    const auto column = static_cast<u32>(x);
    const u32 first = mix_bits(row.sample_key ^ column);
    const u32 path_key = row.path_key ^ hash32(column + 0x9e3779b9u);
    const u32 light_key = mix_bits(first ^ 0x9e764389u);
    const PenumbraHint penumbra_hint = lookup_penumbra_hint(sampling.penumbra, x, y);
    float mr = 0.f, mg = 0.f, mb = 0.f, m2 = 0.f, luma_sum = 0.f;
    for (int s = 0; s < fp.spp; ++s) {
        const u32 seed = mix_bits(first + static_cast<u32>(s));
        Rng rng = {hash32((seed ? seed : base_seed) ^ path_key)};
        const FirstSample light = make_first_sample(
            sampling.random_light, s, light_key, sampling.primary_sobol,
            sampling, x, y, mix_bits(sampling.stbn_seed ^ 0x51a7c3d9u), true);
        const Ray ray = camera(x, y, fp.w, fp.h, fp.stage, fp.footprint, rng, light);
        const Vec v = trace_felt_pass<FeltPass::Full, 2>(
            ray, fp.balls[0], fp.stage, 0.f, rng, sampling.penumbra.mode != AnalyticMode::Off,
            fp.shadow_cache ? fp.shadow_cache[i] : -1.f, {},
            fp.footprint, light, penumbra_hint, {}, sampling.path_control);
        const float dr = cuda_linear_to_display_unit(v.x);
        const float dg = cuda_linear_to_display_unit(v.y);
        const float db = cuda_linear_to_display_unit(v.z);
        luma_sum += 0.2126f * dr + 0.7152f * dg + 0.0722f * db;
        const float k = static_cast<float>(s + 1);
        const float xr = dr - mr, xg = dg - mg, xb = db - mb;
        mr += xr / k; mg += xg / k; mb += xb / k;
        m2 += xr * (dr - mr) + xg * (dg - mg) + xb * (db - mb);
    }
    const float var = fp.spp > 1 ? m2 / static_cast<float>(fp.spp - 1) : 0.f;
    auto* const out_stats = static_cast<float2*>(fp.pilot_stats);
    out_stats[i] = make_float2(luma_sum / static_cast<float>(fp.spp), var);
}

__global__ void sample_felt_anchors(Vec* values,int nx,int ny,int w,int h,float pixel_width,int spp,u32 seed,const Balls* balls,
                                    bool random_light) {
    using namespace acg_scene_detail;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nx*ny) return;
    Vec p;
    if(!acg_felt::anchor((i%nx)*acg_felt::pitch,(i/nx)*acg_felt::pitch,w,h,pixel_width,*balls,p)) {
        values[i]=acg_felt::invalid;
        return;
    }
    const Ray ray={p-camera_guide({},2).d*(camera_height/camera_cos),camera_guide({},2).d};
    const u32 key=mix_bits(seed^mix_bits(static_cast<u32>(i)^0x4d2a1e67u));
    Vec sum{};
    for(int s=0;s<spp;++s) {
        Rng rng={mix_bits(key+static_cast<u32>(s))};
        const FirstSample light={random_light?~0u:static_cast<u32>(s),mix_bits(key^0x9e764389u)};
        sum=sum+trace_felt_pass<FeltPass::Basis>(ray,*balls,2,0.f,rng,false,-1.f,{},pixel_width,light);
    }
    const Vec v=sum*(1.f/spp);
    values[i]=(v.x>=0 && isfinite(v.x) && isfinite(v.y) && isfinite(v.z))?v:acg_felt::invalid;
}

__global__ void coarsen_felt(Vec* values,int nx,int ny,Grid fine) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<nx*ny) values[i]=acg_felt::coarse_node(fine,i%nx,i/nx);
}

__global__ void blend_felt(Vec* values,int nx,int ny,Grid coarse) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<nx*ny) values[i]=acg_felt::blend_node(values[i],coarse,i%nx,i/nx);
}

__device__ inline RGB8 render_felt_pixel(int x,int y,int w,int h,float pixel_width,int spp,const Balls& balls,
                                        RowSeed row,Vec irradiance,bool random_light) {
    using namespace acg_scene_detail;
    const auto column=static_cast<u32>(x);
    const u32 first=mix_bits(row.sample_key^column);
    const u32 path_key=row.path_key^hash32(column+0x9e3779b9u);
    const u32 light_key=mix_bits(first^0x9e764389u);
    Vec sum{};
    for(int s=0;s<spp;++s) {
        const u32 seed=mix_bits(first+static_cast<u32>(s));
        Rng rng={hash32((seed?seed:base_seed)^path_key)};
        const Ray ray=camera(x,y,w,h,2,pixel_width,rng);
        const FirstSample light={random_light?~0u:static_cast<u32>(s),light_key};
        sum=sum+trace_felt_pass<FeltPass::Residual>(ray,balls,2,0.f,rng,false,-1.f,irradiance,pixel_width,light);
    }
    const float inv=1.f/spp;
    return {display_byte(sum.x*inv),display_byte(sum.y*inv),display_byte(sum.z*inv)};
}

enum class PixelPass { Full, Felt, Fallback };

constexpr unsigned threads = acg_launch::kTileBlockThreads;
static_assert(threads == 128 && threads >= BallBVH::node_count);
static_assert(acg_felt::pitch % acg_launch::kWarpTileW == 0 &&
              acg_felt::pitch % acg_launch::kWarpTileH == 0 &&
              acg_launch::kTileBlockW % acg_felt::pitch == 0 &&
              acg_launch::kTileBlockH % acg_felt::pitch == 0,
              "Each 8x4 CUDA warp tile must stay within one felt cell.");

// Cooperative block-wide SharedPose loader: replaces serial thread-0 Balls copy with coalesced
// 32-bit parallel copy across all threads in the CTA (zero behavioral change, faster prologue).
__device__ __forceinline__ const Balls* load_shared_pose_coop(
    const Balls* src, BallBVH& block_tree, unsigned char* pose_storage) {
    static_assert(std::is_trivially_copyable_v<Balls>, "Balls must be trivially copyable for cooperative staging");
    static_assert((sizeof(Balls) % sizeof(std::uint32_t)) == 0u, "Balls size must be 4-byte aligned");
    const bool has_tree = (src->tree != nullptr);
    if (has_tree) {
        for (unsigned node = threadIdx.x; node < BallBVH::node_count; node += blockDim.x) {
            block_tree.box[node] = src->tree->box[node];
            block_tree.tag[node] = src->tree->tag[node];
        }
    }
    const auto* const src_words = reinterpret_cast<const std::uint32_t*>(src);
    auto* const dst_words = reinterpret_cast<std::uint32_t*>(pose_storage);
    constexpr unsigned kWords = static_cast<unsigned>(sizeof(Balls) / sizeof(std::uint32_t));
    for (unsigned w = threadIdx.x; w < kWords; w += blockDim.x) {
        dst_words[w] = src_words[w];
    }
    __syncthreads();
    auto* const pose = reinterpret_cast<Balls*>(pose_storage);
    if (threadIdx.x == 0u) {
#ifdef ACG_PACKED_ROOM
        if (has_tree) block_tree.packed_safe = src->tree->packed_safe;
#endif
        pose->tree = has_tree ? &block_tree : nullptr;
    }
    __syncthreads();
    return pose;
}

template<bool SharedPose, PixelPass Pass = PixelPass::Full, bool PcaActive = false>
__global__ ACG_LAUNCH_BOUNDS(128, ACG_CUDA_RAW_MIN_BLOCKS)
void render_pixels(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp) {
    const Balls* device_balls = fp.balls;
    if constexpr (SharedPose) {
        // The shared-pose launches always receive exactly one pose.
        // All 128 threads participate before any out-of-bounds early return.
        __shared__ BallBVH block_tree;
        alignas(Balls) __shared__ unsigned char pose_storage[sizeof(Balls)];
        device_balls = load_shared_pose_coop(device_balls, block_tree, pose_storage);
    }
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                               static_cast<int>(threadIdx.x), x, y);
    if (x >= fp.w || y >= fp.h) return;
    const size_t i = static_cast<size_t>(y) * static_cast<size_t>(fp.w) + static_cast<size_t>(x);
    auto* const pixels = static_cast<RGB8*>(fp.pixels);
    if constexpr (Pass == PixelPass::Full) {
        std::uint8_t pca_role = acg_pca::kRoleNormal;
        if constexpr (PcaActive) {
            pca_role = fp.pca_pixel_role[i];
            if (pca_role == acg_pca::kRolePendingInterior) return;
        }
        const bool pca_is_anchor = PcaActive && (pca_role == acg_pca::kRoleAnchor);
        Sampling sampling = unpack_cuda_sampling(fp);
        bool unocc_cell = false;
        if (fp.rt_adaptive > 0 && sampling.penumbra.cells) {
            const acg_scene_detail::PenumbraHint ph =
                acg_scene_detail::lookup_penumbra_hint(sampling.penumbra, x, y);
            unocc_cell = (ph.certified_cell && !ph.clipped_cell && ph.blocker_mask == 0 && ph.contact_mask == 0);
        }
        const std::uint8_t dis_flg = fp.disocclude != nullptr ? fp.disocclude[i] : static_cast<std::uint8_t>(0u);
        const bool is_ball_halo = fp.ball_halo != nullptr && fp.ball_halo[i] != 0u;
        if (!pca_is_anchor && fp.rt_amortize_mode > 0 && fp.linear_hdr != nullptr && fp.static_safe != nullptr && fp.prev_hist != nullptr) {
            const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(fp.w);
            if (acg_svgf::rt_amortize_should_skip(
                    x, y, fp.rt_amortize_mode, fp.amort_frame_parity, fp.amort_target4, fp.amort_hist_min,
                    fp.static_safe + row_off, fp.prev_hist + row_off,
                    dis_flg, is_ball_halo,
                    fp.gbuf ? (fp.gbuf + row_off) : nullptr, unocc_cell)) {
                fp.linear_hdr[3 * i + 0] = -1.f;
                fp.linear_hdr[3 * i + 1] = 0.f;
                fp.linear_hdr[3 * i + 2] = 0.f;
                return;
            }
            if (fp.amort_qmc_cnt && fp.static_safe[i] == 1u) {
                const std::uint16_t qcnt = fp.amort_qmc_cnt[i];
                sampling.stbn_frame = qcnt;
                fp.amort_qmc_cnt[i] = static_cast<std::uint16_t>(qcnt + 1u);
            }
        }
        const int d_unc = fp.dis_budget_dev ? fp.dis_budget_dev[0] : fp.dis_uncover_spp;
        const int d_wake = fp.dis_budget_dev ? fp.dis_budget_dev[1] : fp.dis_wake_spp;
        int px_spp = fp.spp;
        if (fp.gbuf != nullptr && (fp.rt_adaptive > 0 || fp.rt_glass_spp > 0 || fp.rt_ball_spp > 0 ||
                                   fp.has_rt_ball_spp_table != 0u ||
                                   (fp.disocclude != nullptr && (d_unc > 0 || d_wake > 0)))) {
            bool px_sobol = sampling.primary_sobol;
            acg_scene_detail::PathControl px_pc = sampling.path_control;
            const bool adj_g = (fp.gbuf[i].is_glass != 0u && fp.gbuf[i].mesh_id < 100 && fp.rt_glass_spp > 32)
                ? acg_svgf_cuda::gpu_is_adj_glass_ball(fp.gbuf, x, y, fp.w, fp.h) : false;
            acg_svgf_cuda::gpu_rt_adaptive_budget(
                fp.gbuf[i],
                is_ball_halo,
                unocc_cell,
                fp.spp, fp.rt_adaptive, fp.rt_glass_spp, fp.rt_ball_spp,
                sampling.random_light, sampling.primary_sobol, sampling.path_control,
                px_spp, px_sobol, px_pc,
                dis_flg, d_unc, d_wake,
                fp.rt_static_ball_spp, fp.rt_static_ball_mask,
                fp.has_rt_ball_spp_table ? fp.rt_ball_spp_table : nullptr,
                fp.edge_wake_mask ? fp.edge_wake_mask[i] : static_cast<std::uint8_t>(0u),
                fp.ball_inee != 0u,
                static_cast<int>(fp.ball_rr_start),
                adj_g);
            sampling.primary_sobol = px_sobol;
            sampling.path_control = px_pc;
        }
        if (fp.led_owned && fp.led_owned[i] != 0u) {
            sampling.path_control.skip_d0_edge_led = 1u;
        }
        if constexpr (PcaActive) {
            if (pca_role == acg_pca::kRoleAnchor) {
                px_spp = fp.pca_anchor_spp;
                if (fp.pca_tile_converged && fp.pca_grid_tile_id && fp.pca_tile_px > 0) {
                    const int tid = acg_pca::lookup_tile_id(
                        fp.pca_grid_tile_id, fp.pca_grid_nx, fp.pca_grid_ny, fp.pca_tile_px, x, y);
                    if (tid >= 0) px_spp = acg_pca::decayed_anchor_spp(px_spp, fp.pca_tile_converged[tid]);
                }
                if (fp.pca_anchor_edge_all != 0u) {
                    sampling.path_control.edge_wake_strat = 0u;
                    sampling.path_control.edge_wake_mask = 0u;
                }
            }
        }
        const size_t tstride = fp.temporal_state.active
            ? static_cast<size_t>(fp.temporal_state.cached_spp) : 0;
        const bool direct_all_static = (fp.direct_all_static != 0u);
        const bool direct_include_floor = (fp.direct_include_floor != 0u);
        const bool direct_timber_bevel = (fp.direct_timber_bevel != 0u);
        const bool direct_pockets_and_vert = (fp.direct_pockets_and_vert != 0u);
        float* direct_out = nullptr;
        if (fp.direct_hdr && fp.gbuf) {
            const acg_svgf::GBufferPixel& gb = fp.gbuf[i];
            if (acg_scene_detail::is_direct_split_static_mesh_id(
                    gb.mesh_id, gb.ny, direct_all_static, direct_include_floor,
                    direct_timber_bevel, direct_pockets_and_vert)) {
                direct_out = fp.direct_hdr + 3 * i;
            }
        }
        const RGB8 px = render_pixel<SharedPose>(
            x, y, fp.w, fp.h, fp.footprint, fp.stage, px_spp,
            device_balls, fp.poses, row_seed(y, fp.sample_seed),
            fp.shadow_cache ? fp.shadow_cache[i] : -1.f,
            sampling,
            (fp.temporal_vis && tstride) ? (fp.temporal_vis + i * tstride) : nullptr,
            fp.temporal_state.active ? &fp.temporal_state : nullptr,
            nullptr, nullptr, nullptr,
            fp.linear_hdr ? (fp.linear_hdr + 3 * i) : nullptr,
            direct_out,
            direct_all_static,
            direct_include_floor,
            direct_timber_bevel,
            direct_pockets_and_vert);
        if (!fp.linear_hdr) pixels[i] = px;
    } else {
        // Each 8x4 warp stays strictly inside one acg_felt::pitch cell.
        const Grid felt{fp.felt_values, fp.felt_w, fp.felt_h};
        if constexpr (Pass == PixelPass::Felt) {
            const Vec irradiance = acg_felt::bilinear(felt, x, y, acg_felt::pitch);
            if (irradiance.x >= 0)
                pixels[i] = render_felt_pixel(
                    x, y, fp.w, fp.h, fp.footprint, fp.spp, *device_balls,
                    row_seed(y, fp.sample_seed), irradiance, fp.random_light != 0u);
        } else if (!acg_felt::valid_cell(felt, x, y, acg_felt::pitch)) {
            const Sampling sampling = unpack_cuda_sampling(fp);
            pixels[i] = render_pixel<SharedPose>(
                x, y, fp.w, fp.h, fp.footprint, fp.stage, fp.spp,
                device_balls, fp.poses, row_seed(y, fp.sample_seed), -1.f, sampling);
        }
    }
}

// Spin-free warp-aggregated 64-bit queue reservation: collapses up to 32 active lanes into a
// single hardware atomicAdd (eliminating L2 atomicCAS contention serialization and 32-bit wraparound).
__device__ inline unsigned long long device_warp_atomic_add_u64(
    unsigned long long* cnt, std::uint32_t need) {
    const unsigned mask = __activemask();
    const unsigned lane = threadIdx.x & 31u;
    const unsigned leader = static_cast<unsigned>(__ffs(mask) - 1);
    const std::uint32_t leader_need = __shfl_sync(mask, need, leader);
    unsigned long long warp_total = 0ull;
    unsigned long long lane_off = 0ull;
    if (__all_sync(mask, need == leader_need)) {
        const unsigned rank = __popc(mask & ((1u << lane) - 1u));
        const unsigned active_cnt = __popc(mask);
        warp_total = static_cast<unsigned long long>(active_cnt) * static_cast<unsigned long long>(leader_need);
        lane_off = static_cast<unsigned long long>(rank) * static_cast<unsigned long long>(leader_need);
    } else {
        unsigned m = mask;
        while (m) {
            const unsigned src = static_cast<unsigned>(__ffs(m) - 1);
            const std::uint32_t v = __shfl_sync(mask, need, src);
            if (src < lane) lane_off += static_cast<unsigned long long>(v);
            warp_total += static_cast<unsigned long long>(v);
            m &= (m - 1u);
        }
    }
    unsigned long long warp_base = 0ull;
    if (lane == leader) {
        warp_base = atomicAdd(cnt, warp_total);
    }
    warp_base = __shfl_sync(mask, warp_base, leader);
    return warp_base + lane_off;
}

// Two-pass sample-split GPU path tracing (ACG_CUDA_SAMPLE_SPLIT=1):
// Pass 1 traces uniform low-spp non-glass pixels (AllowPrimaryGlass=false for zero glass
// register pressure & warp divergence) with warp-convergent amortization tiling while
// compacting high-spp/glass/ball/wake samples into fp.hot_samples.
// Pass 2 distributes every hot sample (x, y, s) across all SMs with zero host synchronization.
__device__ inline acg_scene_detail::FirstSample make_cuda_first_sample(
    const acg_launch::CudaFrameParams& fp, int s, u32 light_key, bool sobol, int x, int y,
    std::uint16_t stbn_frame) {
    const bool random_light = (fp.random_light != 0u);
    const u32 sample_id = random_light ? ~0u : static_cast<u32>(s);
    if (fp.stbn && !random_light) {
        return {sample_id, fp.stbn_seed, sobol, fp.stbn,
                static_cast<std::uint16_t>(x & 0xffff), static_cast<std::uint16_t>(y & 0xffff),
                stbn_frame};
    }
    return {sample_id, light_key, sobol};
}

// Slim Pass-1 / PCA-fallback device pixel tracer reading frame metadata directly from __grid_constant__
// (eliminates Sampling struct copy, ball_neighborhood, felt_preview, temporal, display_byte dead code).
constexpr int kSplitStage = 2;

template<bool SharedPose>
__device__ inline void device_trace_split_pixel(
    const acg_launch::CudaFrameParams& fp, const Balls* device_balls,
    int x, int y, size_t i, int px_spp, bool sobol, acg_scene_detail::PathControl px_pc,
    std::uint16_t stbn_frame, bool has_direct, bool split_ball_spec = false) {
    using namespace acg_scene_detail;
    if (!fp.linear_hdr || px_spp <= 0) return;
    // Accumulate samples directly in L1-cached linear_hdr/direct_hdr instead of holding 6 live FP32
    // accumulators + 64-bit direct_out + 4 flag regs across trace_felt_pass (cuts Pass1 register spills).
    for (int s = 0; s < px_spp; ++s) {
        PenumbraHint penumbra_hint{};
        if (fp.penumbra.cells) penumbra_hint = lookup_penumbra_hint(fp.penumbra, x, y);
        if constexpr (SharedPose) {
            if (fp.primary_ball_tiles) {
                const PrimaryBallTileGrid bt{fp.primary_ball_tiles, fp.primary_ball_gx, fp.primary_ball_gy};
                penumbra_hint.primary_ball_mask = lookup_primary_ball_mask(bt, x, y);
            }
        }
        const RowSeed row = row_seed(y, fp.sample_seed);
        const auto column = static_cast<u32>(x);
        const u32 first = mix_bits(row.sample_key ^ column);
        const u32 path_key = row.path_key ^ hash32(column + 0x9e3779b9u);
        const u32 light_key = mix_bits(first ^ 0x9e764389u);
        const u32 seed = mix_bits(first + static_cast<u32>(s));
        Rng rng = {hash32((seed ? seed : base_seed) ^ path_key)};
        const FirstSample light = make_cuda_first_sample(fp, s, light_key, sobol, x, y, stbn_frame);
        // Compile-time kSplitStage matches render_pixel<true, 2> projection/FMA codegen (host enforces stage==2).
        const Ray ray = camera(x, y, fp.w, fp.h, kSplitStage, fp.footprint, rng, light);
        const float cached = fp.shadow_cache ? fp.shadow_cache[i] : -1.f;
        const bool use_analytic = (fp.penumbra.mode != AnalyticMode::Off);
        const TemporalShadowAccess empty_temporal{};
        Vec vd{};
        const Vec v = trace_felt_pass<FeltPass::Full, kSplitStage, false>(
            ray, *device_balls, kSplitStage, 0.f, rng, use_analytic, cached, {}, fp.footprint, light,
            penumbra_hint, empty_temporal, px_pc, has_direct ? &vd : nullptr,
            fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
            fp.direct_timber_bevel != 0u, split_ball_spec, fp.direct_pockets_and_vert != 0u);
        float* const lin_s = fp.linear_hdr + 3 * i;
        if (has_direct) {
            float* const dir_s = fp.direct_hdr + 3 * i;
            const bool preserve_total = (px_pc.indirect_cv != 0);
            const float lx = preserve_total ? v.x : (v.x - vd.x);
            const float ly = preserve_total ? v.y : (v.y - vd.y);
            const float lz = preserve_total ? v.z : (v.z - vd.z);
            if (s == 0) {
                dir_s[0] = vd.x; dir_s[1] = vd.y; dir_s[2] = vd.z;
                lin_s[0] = lx;   lin_s[1] = ly;   lin_s[2] = lz;
            } else {
                dir_s[0] += vd.x; dir_s[1] += vd.y; dir_s[2] += vd.z;
                lin_s[0] += lx;   lin_s[1] += ly;   lin_s[2] += lz;
            }
        } else {
            if (s == 0) {
                lin_s[0] = v.x; lin_s[1] = v.y; lin_s[2] = v.z;
            } else {
                lin_s[0] += v.x; lin_s[1] += v.y; lin_s[2] += v.z;
            }
        }
    }
    const float inv = (px_spp == 1) ? 1.f : (1.f / static_cast<float>(px_spp));
    float* const linear_out = fp.linear_hdr + 3 * i;
    if (has_direct) {
        float* const direct_out = fp.direct_hdr + 3 * i;
        float dd0, dd1, dd2, in0, in1, in2;
        if (ACG_UNLIKELY(px_pc.indirect_cv != 0)) {
            const float tot0 = linear_out[0], tot1 = linear_out[1], tot2 = linear_out[2];
            const float dir0 = direct_out[0], dir1 = direct_out[1], dir2 = direct_out[2];
            dd0 = dir0 * inv; dd1 = dir1 * inv; dd2 = dir2 * inv;
            in0 = (tot0 - dir0) * inv; in1 = (tot1 - dir1) * inv; in2 = (tot2 - dir2) * inv;
            if (in0 < 0.f) { dd0 = fmaxf(0.f, tot0 * inv); in0 = 0.f; }
            if (in1 < 0.f) { dd1 = fmaxf(0.f, tot1 * inv); in1 = 0.f; }
            if (in2 < 0.f) { dd2 = fmaxf(0.f, tot2 * inv); in2 = 0.f; }
        } else {
            dd0 = direct_out[0] * inv; dd1 = direct_out[1] * inv; dd2 = direct_out[2] * inv;
            in0 = fmaxf(0.f, linear_out[0] * inv);
            in1 = fmaxf(0.f, linear_out[1] * inv);
            in2 = fmaxf(0.f, linear_out[2] * inv);
        }
        if (ACG_UNLIKELY(px_pc.analytic_area_cv != 0)) {
            if (dd0 < 0.f) { in0 = fmaxf(0.f, in0 + dd0); dd0 = 0.f; }
            if (dd1 < 0.f) { in1 = fmaxf(0.f, in1 + dd1); dd1 = 0.f; }
            if (dd2 < 0.f) { in2 = fmaxf(0.f, in2 + dd2); dd2 = 0.f; }
        }
        direct_out[0] = dd0; direct_out[1] = dd1; direct_out[2] = dd2;
        linear_out[0] = in0; linear_out[1] = in1; linear_out[2] = in2;
    } else {
        float or0 = linear_out[0] * inv, og0 = linear_out[1] * inv, ob0 = linear_out[2] * inv;
        if (ACG_UNLIKELY(px_pc.indirect_cv != 0 || px_pc.analytic_area_cv != 0)) {
            if (or0 < 0.f) or0 = 0.f;
            if (og0 < 0.f) og0 = 0.f;
            if (ob0 < 0.f) ob0 = 0.f;
        }
        linear_out[0] = or0; linear_out[1] = og0; linear_out[2] = ob0;
    }
}

template<bool SharedPose, bool PcaActive>
__device__ __forceinline__ void process_split_fast_pixel(
    const acg_launch::CudaFrameParams& fp, const Balls* device_balls,
    int x, int y, size_t i, bool pca_is_anchor, bool unocc_cell, std::uint8_t dis_flg, bool is_ball_halo) {
    const int d_unc = fp.dis_budget_dev ? fp.dis_budget_dev[0] : fp.dis_uncover_spp;
    const int d_wake = fp.dis_budget_dev ? fp.dis_budget_dev[1] : fp.dis_wake_spp;
    int px_spp = fp.spp;
    bool px_sobol = (fp.primary_sobol != 0u);
    acg_scene_detail::PathControl px_pc = fp.path_control;
    if (fp.gbuf != nullptr && (fp.rt_adaptive > 0 || fp.rt_glass_spp > 0 || fp.rt_ball_spp > 0 ||
                               fp.has_rt_ball_spp_table != 0u ||
                               (fp.disocclude != nullptr && (d_unc > 0 || d_wake > 0)))) {
        const bool adj_g = (fp.gbuf[i].is_glass != 0u && fp.gbuf[i].mesh_id < 100 && fp.rt_glass_spp > 32)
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
            adj_g);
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
    if constexpr (PcaActive) {
        if (pca_is_anchor) {
            px_spp = fp.pca_anchor_spp;
            if (fp.pca_tile_converged && fp.pca_grid_tile_id && fp.pca_tile_px > 0) {
                const int tid = acg_pca::lookup_tile_id(
                    fp.pca_grid_tile_id, fp.pca_grid_nx, fp.pca_grid_ny, fp.pca_tile_px, x, y);
                if (tid >= 0) px_spp = acg_pca::decayed_anchor_spp(px_spp, fp.pca_tile_converged[tid]);
            }
            if (fp.pca_anchor_edge_all != 0u) {
                px_pc.edge_wake_strat = 0u;
                px_pc.edge_wake_mask = 0u;
            }
        }
    }
    const bool direct_all_static = (fp.direct_all_static != 0u);
    const bool direct_include_floor = (fp.direct_include_floor != 0u);
    const bool direct_timber_bevel = (fp.direct_timber_bevel != 0u);
    const bool direct_pockets_and_vert = (fp.direct_pockets_and_vert != 0u);
    const bool split_ball_spec = (fp.split_ball_spec != 0u);
    float* direct_out = nullptr;
    bool px_split_ball_spec = false;
    bool is_glass = false;
    if (fp.gbuf) {
        const acg_svgf::GBufferPixel& gb = fp.gbuf[i];
        is_glass = !pca_is_anchor && ((gb.is_glass != 0u) || acg_scene_detail::is_glass_mesh_id(gb.mesh_id));
        if (fp.direct_hdr) {
            if (acg_scene_detail::is_direct_split_static_mesh_id(
                    gb.mesh_id, gb.ny, direct_all_static, direct_include_floor,
                    direct_timber_bevel, direct_pockets_and_vert)) {
                direct_out = fp.direct_hdr + 3 * i;
            } else if (split_ball_spec && gb.mesh_id >= 100 && gb.is_glass == 0u && gb.demodulate != 0u) {
                direct_out = fp.direct_hdr + 3 * i;
                px_split_ball_spec = true;
            }
        }
    }
    // Conservatively route AA/DoF glass-boundary pixels to the glass pass even when ACG_RT_GLASS_HALO=0.
    if (!is_glass && !pca_is_anchor && fp.stage == 2 && fp.footprint > 0.f) {
        const float inv_fp = 1.f / fp.footprint;
        const float px_c = static_cast<float>(x) + 0.5f;
        const float py_c = static_cast<float>(y) + 0.5f;
        const float half_w = 0.5f * static_cast<float>(fp.w);
        const float half_h = 0.5f * static_cast<float>(fp.h);
        for (int k = 0; k < acg_scene_detail::kGlassSlotCount; ++k) {
            const int gslot = acg_scene_detail::glass_slot_at(k);
            const Vec gc = device_balls->c[gslot];
            const float gr = acg_scene_detail::ball_surface_radius(gslot, 2);
            if (gc.y + gr <= 0.f) continue;
            const float gcx = gc.x * inv_fp + half_w;
            const float gcy = acg_scene_detail::camera_screen_z(gc) * inv_fp + half_h;
            const float r_pad = gr * inv_fp + 3.5f;
            const float dx = px_c - gcx, dy = py_c - gcy;
            if (dx * dx + dy * dy <= r_pad * r_pad) {
                is_glass = true;
                break;
            }
        }
    }
    const bool can_encode_hot = (x >= 0 && x <= 65535 && y >= 0 && y <= 65535 &&
                                 px_spp > 0 && px_spp <= 65535);
    const bool is_hot_opaque = (!is_glass) && (px_spp > fp.split_spp_thresh);
    bool overflow_from_split = false;
    if (can_encode_hot && is_glass && fp.linear_hdr && fp.glass_samples && fp.glass_count) {
        const std::uint32_t need = static_cast<std::uint32_t>(px_spp);
        const unsigned long long base = device_warp_atomic_add_u64(fp.glass_count, need);
        const unsigned long long cap = static_cast<unsigned long long>(fp.glass_capacity);
        if (base + static_cast<unsigned long long>(need) <= cap) {
            fp.linear_hdr[3 * i + 0] = 0.f;
            fp.linear_hdr[3 * i + 1] = 0.f;
            fp.linear_hdr[3 * i + 2] = 0.f;
            if (direct_out) {
                direct_out[0] = 0.f;
                direct_out[1] = 0.f;
                direct_out[2] = 0.f;
            }
            const std::uint32_t b32 = static_cast<std::uint32_t>(base);
            for (int s = 0; s < px_spp; ++s) {
                fp.glass_samples[b32 + static_cast<std::uint32_t>(s)] = {
                    static_cast<std::uint16_t>(x),
                    static_cast<std::uint16_t>(y),
                    static_cast<std::uint16_t>(s),
                    static_cast<std::uint16_t>(px_spp)};
            }
            return;
        }
        if (base < cap) {
            for (std::uint32_t k = static_cast<std::uint32_t>(base); k < fp.glass_capacity; ++k) {
                fp.glass_samples[k] = {0u, 0u, 0u, 0u};
            }
        }
        if (fp.split_overflow_count) atomicAdd(&fp.split_overflow_count[0], 1u);
        overflow_from_split = true;
    } else if (can_encode_hot && is_hot_opaque && fp.linear_hdr && fp.hot_samples && fp.hot_count) {
        const std::uint32_t need = static_cast<std::uint32_t>(px_spp);
        const unsigned long long base = device_warp_atomic_add_u64(fp.hot_count, need);
        const unsigned long long cap = static_cast<unsigned long long>(fp.hot_capacity);
        if (base + static_cast<unsigned long long>(need) <= cap) {
            fp.linear_hdr[3 * i + 0] = 0.f;
            fp.linear_hdr[3 * i + 1] = 0.f;
            fp.linear_hdr[3 * i + 2] = 0.f;
            if (direct_out) {
                direct_out[0] = 0.f;
                direct_out[1] = 0.f;
                direct_out[2] = 0.f;
            }
            const std::uint32_t b32 = static_cast<std::uint32_t>(base);
            for (int s = 0; s < px_spp; ++s) {
                fp.hot_samples[b32 + static_cast<std::uint32_t>(s)] = {
                    static_cast<std::uint16_t>(x),
                    static_cast<std::uint16_t>(y),
                    static_cast<std::uint16_t>(s),
                    static_cast<std::uint16_t>(px_spp)};
            }
            return;
        }
        if (base < cap) {
            for (std::uint32_t k = static_cast<std::uint32_t>(base); k < fp.hot_capacity; ++k) {
                fp.hot_samples[k] = {0u, 0u, 0u, 0u};
            }
        }
        if (fp.split_overflow_count) atomicAdd(&fp.split_overflow_count[1], 1u);
        overflow_from_split = true;
    }
    std::uint16_t px_stbn_frame = fp.stbn_frame;
    if (!overflow_from_split && !pca_is_anchor && fp.rt_amortize_mode > 0 && fp.amort_qmc_cnt && fp.static_safe && fp.static_safe[i] == 1u) {
        const std::uint16_t qcnt = fp.amort_qmc_cnt[i];
        px_stbn_frame = qcnt;
        fp.amort_qmc_cnt[i] = static_cast<std::uint16_t>(qcnt + 1u);
    }
    device_trace_split_pixel<SharedPose>(
        fp, device_balls, x, y, i, px_spp, px_sobol, px_pc,
        px_stbn_frame, direct_out != nullptr, px_split_ball_spec);
}

template<bool SharedPose, bool PcaActive = false>
__global__ ACG_LAUNCH_BOUNDS(128, ACG_CUDA_PASS1_MIN_BLOCKS)
void render_pixels_split_fast(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp) {
    int x = 0, y = 0;
    if (fp.rt_amortize_mode >= 3) {
        acg_launch::acg_tile_pixel_amort(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                         static_cast<int>(threadIdx.x), x, y);
    } else {
        acg_launch::acg_tile_pixel(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                   static_cast<int>(threadIdx.x), x, y);
    }
    bool active = (x < fp.w && y < fp.h);
    size_t i = 0;
    std::uint8_t pca_role = acg_pca::kRoleNormal;
    bool unocc_cell = false;
    std::uint8_t dis_flg = 0u;
    bool is_ball_halo = false;
    if (active) {
        i = static_cast<size_t>(y) * static_cast<size_t>(fp.w) + static_cast<size_t>(x);
        if constexpr (PcaActive) {
            pca_role = fp.pca_pixel_role[i];
            if (pca_role == acg_pca::kRolePendingInterior) active = false;
        }
    }
    const bool pca_is_anchor = PcaActive && (pca_role == acg_pca::kRoleAnchor);
    if (active) {
        if (fp.rt_adaptive > 0 && fp.penumbra.cells) {
            const acg_scene_detail::PenumbraHint ph =
                acg_scene_detail::lookup_penumbra_hint(fp.penumbra, x, y);
            unocc_cell = (ph.certified_cell && !ph.clipped_cell && ph.blocker_mask == 0 && ph.contact_mask == 0);
        }
        dis_flg = fp.disocclude != nullptr ? fp.disocclude[i] : static_cast<std::uint8_t>(0u);
        is_ball_halo = fp.ball_halo != nullptr && fp.ball_halo[i] != 0u;
        if (!pca_is_anchor && fp.rt_amortize_mode > 0 && fp.linear_hdr != nullptr && fp.static_safe != nullptr && fp.prev_hist != nullptr) {
            const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(fp.w);
            if (acg_svgf::rt_amortize_should_skip(
                    x, y, fp.rt_amortize_mode, fp.amort_frame_parity, fp.amort_target4, fp.amort_hist_min,
                    fp.static_safe + row_off, fp.prev_hist + row_off,
                    dis_flg, is_ball_halo,
                    fp.gbuf ? (fp.gbuf + row_off) : nullptr, unocc_cell)) {
                fp.linear_hdr[3 * i + 0] = -1.f;
                fp.linear_hdr[3 * i + 1] = 0.f;
                fp.linear_hdr[3 * i + 2] = 0.f;
                active = false;
            }
        }
    }
    if (!__syncthreads_or(active)) return;
    const Balls* device_balls = fp.balls;
    if constexpr (SharedPose) {
        __shared__ BallBVH block_tree;
        alignas(Balls) __shared__ unsigned char pose_storage[sizeof(Balls)];
        device_balls = load_shared_pose_coop(device_balls, block_tree, pose_storage);
    }
    if (!active) return;
    process_split_fast_pixel<SharedPose, PcaActive>(
        fp, device_balls, x, y, i, pca_is_anchor, unocc_cell, dis_flg, is_ball_halo);
}

template<bool SharedPose, bool IsGlassPass = true>
__global__ ACG_LAUNCH_BOUNDS(IsGlassPass ? ACG_CUDA_GLASS_BLOCK_THREADS : ACG_CUDA_HOT_BLOCK_THREADS,
                             IsGlassPass ? ACG_CUDA_GLASS_MIN_BLOCKS : ACG_CUDA_HOT_MIN_BLOCKS)
void render_hot_samples(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp) {
    static_assert(ACG_CUDA_HOT_BLOCK_THREADS > 0 && (ACG_CUDA_HOT_BLOCK_THREADS % 32) == 0,
                  "ACG_CUDA_HOT_BLOCK_THREADS must be a positive multiple of 32 for warp work-stealing");
    static_assert(ACG_CUDA_GLASS_BLOCK_THREADS > 0 && (ACG_CUDA_GLASS_BLOCK_THREADS % 32) == 0,
                  "ACG_CUDA_GLASS_BLOCK_THREADS must be a positive multiple of 32 for warp work-stealing");
    const unsigned long long* const cnt_ptr = IsGlassPass ? fp.glass_count : fp.hot_count;
    unsigned int* const cur_ptr = IsGlassPass ? fp.glass_cursor : fp.hot_cursor;
    const acg_launch::CudaHotSample* const buf_ptr = IsGlassPass ? fp.glass_samples : fp.hot_samples;
    const std::uint32_t cap = IsGlassPass ? fp.glass_capacity : fp.hot_capacity;
    if (!cnt_ptr || !cur_ptr || !buf_ptr || !fp.linear_hdr) return;
    const unsigned long long raw_total = *cnt_ptr;
    const std::uint32_t total = (raw_total < static_cast<unsigned long long>(cap))
        ? static_cast<std::uint32_t>(raw_total) : cap;
    if (total == 0u) return;
    const std::uint32_t num_warps = ((total - 1u) >> 5) + 1u;
    if (static_cast<std::uint32_t>(blockIdx.x) >= num_warps) return;

    const Balls* device_balls = fp.balls;
    if constexpr (SharedPose) {
        __shared__ BallBVH block_tree;
        alignas(Balls) __shared__ unsigned char pose_storage[sizeof(Balls)];
        device_balls = load_shared_pose_coop(device_balls, block_tree, pose_storage);
    }

    using namespace acg_scene_detail;
    const unsigned int lane_ws = threadIdx.x & 31u;
    const int d_unc = fp.dis_budget_dev ? fp.dis_budget_dev[0] : fp.dis_uncover_spp;
    const int d_wake = fp.dis_budget_dev ? fp.dis_budget_dev[1] : fp.dis_wake_spp;
    // so __match_any_sync atomic reduction stays intact, cursor cannot wrap 32-bit, and 114-SM tail
    // imbalance disappears. All 32 lanes unconditionally reconverge at loop footer (ITS deadlock-free).
    for (;;) {
        unsigned int ticket = 0u;
        if (lane_ws == 0u) ticket = atomicAdd(cur_ptr, 1u);
        ticket = __shfl_sync(0xffffffffu, ticket, 0);
        if (ticket >= num_warps) break;
        const std::uint32_t idx = (ticket << 5) + lane_ws;
        if (idx < total) {
        const acg_launch::CudaHotSample hs = buf_ptr[idx];
        if (hs.total_spp != 0u) {
        const int x = static_cast<int>(hs.x);
        const int y = static_cast<int>(hs.y);
        const int s = static_cast<int>(hs.s);
        const int px_spp_total = static_cast<int>(hs.total_spp);
        const size_t i = static_cast<size_t>(y) * static_cast<size_t>(fp.w) + static_cast<size_t>(x);

        PenumbraHint penumbra_hint{};
        bool unocc_cell = false;
        if (fp.penumbra.cells) {
            penumbra_hint = lookup_penumbra_hint(fp.penumbra, x, y);
            if (fp.rt_adaptive > 0) {
                unocc_cell = (penumbra_hint.certified_cell && !penumbra_hint.clipped_cell &&
                              penumbra_hint.blocker_mask == 0 && penumbra_hint.contact_mask == 0);
            }
        }
        if constexpr (SharedPose) {
            if (fp.primary_ball_tiles) {
                const PrimaryBallTileGrid bt{fp.primary_ball_tiles, fp.primary_ball_gx, fp.primary_ball_gy};
                penumbra_hint.primary_ball_mask = lookup_primary_ball_mask(bt, x, y);
            }
        }
        const std::uint8_t dis_flg = fp.disocclude != nullptr ? fp.disocclude[i] : static_cast<std::uint8_t>(0u);
        const bool is_ball_halo = fp.ball_halo != nullptr && fp.ball_halo[i] != 0u;
        int dummy_spp = fp.spp;
        bool sobol = (fp.primary_sobol != 0u);
        PathControl px_pc = fp.path_control;
        if (fp.gbuf != nullptr) {
            const bool adj_g = (fp.gbuf[i].is_glass != 0u && fp.gbuf[i].mesh_id < 100 && fp.rt_glass_spp > 32)
                ? acg_svgf_cuda::gpu_is_adj_glass_ball(fp.gbuf, x, y, fp.w, fp.h) : false;
            acg_svgf_cuda::gpu_rt_adaptive_budget(
                fp.gbuf[i], is_ball_halo, unocc_cell,
                fp.spp, fp.rt_adaptive, fp.rt_glass_spp, fp.rt_ball_spp,
                fp.random_light != 0u, fp.primary_sobol != 0u, fp.path_control,
                dummy_spp, sobol, px_pc,
                dis_flg, d_unc, d_wake,
                fp.rt_static_ball_spp, fp.rt_static_ball_mask,
                fp.has_rt_ball_spp_table ? fp.rt_ball_spp_table : nullptr,
                fp.edge_wake_mask ? fp.edge_wake_mask[i] : static_cast<std::uint8_t>(0u),
                fp.ball_inee != 0u,
                static_cast<int>(fp.ball_rr_start),
                adj_g);
        }
        if (fp.led_owned && fp.led_owned[i] != 0u) {
            px_pc.skip_d0_edge_led = 1u;
        }
        if constexpr (!IsGlassPass) {
            if (fp.pca_anchor_edge_all != 0u && fp.pca_pixel_role != nullptr &&
                fp.pca_pixel_role[i] == acg_pca::kRoleAnchor) {
                px_pc.edge_wake_strat = 0u;
                px_pc.edge_wake_mask = 0u;
            }
        }
        bool has_direct = false;
        bool px_split_ball_spec = false;
        if (fp.direct_hdr && fp.gbuf) {
            const acg_svgf::GBufferPixel& gb = fp.gbuf[i];
            if (acg_scene_detail::is_direct_split_static_mesh_id(
                    gb.mesh_id, gb.ny, fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
                    fp.direct_timber_bevel != 0u, fp.direct_pockets_and_vert != 0u)) {
                has_direct = true;
            } else if (!IsGlassPass && fp.split_ball_spec != 0u && gb.mesh_id >= 100 && gb.is_glass == 0u && gb.demodulate != 0u) {
                has_direct = true;
                px_split_ball_spec = true;
            }
        }
        const RowSeed row = row_seed(y, fp.sample_seed);
        const auto column = static_cast<u32>(x);
        const u32 first = mix_bits(row.sample_key ^ column);
        const u32 path_key = row.path_key ^ hash32(column + 0x9e3779b9u);
        const u32 light_key = mix_bits(first ^ 0x9e764389u);
        const u32 seed = mix_bits(first + static_cast<u32>(s));
        Rng rng = {hash32((seed ? seed : base_seed) ^ path_key)};
        const FirstSample light = make_cuda_first_sample(fp, s, light_key, sobol, x, y, fp.stbn_frame);
        const Ray ray = camera(x, y, fp.w, fp.h, kSplitStage, fp.footprint, rng, light);
        const bool use_analytic = (fp.penumbra.mode != AnalyticMode::Off);
        const TemporalShadowAccess empty_temporal{};
        Vec vd{};
        const Vec v = trace_felt_pass<FeltPass::Full, kSplitStage, IsGlassPass>(
            ray, *device_balls, kSplitStage, 0.f, rng, use_analytic,
            fp.shadow_cache ? fp.shadow_cache[i] : -1.f, {}, fp.footprint, light,
            penumbra_hint, empty_temporal, px_pc, has_direct ? &vd : nullptr,
            fp.direct_all_static != 0u, fp.direct_include_floor != 0u,
            fp.direct_timber_bevel != 0u, px_split_ball_spec, fp.direct_pockets_and_vert != 0u);
        float* const direct_out = has_direct ? (fp.direct_hdr + 3 * i) : nullptr;
        const float inv = 1.f / static_cast<float>(px_spp_total);
        float add_lx = (direct_out ? (v.x - vd.x) : v.x) * inv;
        float add_ly = (direct_out ? (v.y - vd.y) : v.y) * inv;
        float add_lz = (direct_out ? (v.z - vd.z) : v.z) * inv;
        float add_dx = direct_out ? (vd.x * inv) : 0.f;
        float add_dy = direct_out ? (vd.y * inv) : 0.f;
        float add_dz = direct_out ? (vd.z * inv) : 0.f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        // Warp-match reduction collapses up to 32 serialized L2 atomics (e.g. 64-spp Glass runs)
        // into 1 atomicAdd per unique pixel per warp in registers.
        const unsigned active_mask = __activemask();
        const unsigned peer_mask = __match_any_sync(active_mask, static_cast<unsigned long long>(i));
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const int leader = __ffs(static_cast<int>(peer_mask)) - 1;
        const int peer_cnt = __popc(peer_mask);
        const unsigned expected_mask = (peer_cnt == 32)
            ? 0xffffffffu
            : (((1u << peer_cnt) - 1u) << leader);
        const bool can_reduce = (peer_cnt > 1) && (peer_mask == expected_mask);
        if (__any_sync(active_mask, can_reduce)) {
            float rl_x = add_lx, rl_y = add_ly, rl_z = add_lz;
            float rd_x = add_dx, rd_y = add_dy, rd_z = add_dz;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float sl_x = __shfl_down_sync(active_mask, rl_x, off);
                const float sl_y = __shfl_down_sync(active_mask, rl_y, off);
                const float sl_z = __shfl_down_sync(active_mask, rl_z, off);
                const float sd_x = __shfl_down_sync(active_mask, rd_x, off);
                const float sd_y = __shfl_down_sync(active_mask, rd_y, off);
                const float sd_z = __shfl_down_sync(active_mask, rd_z, off);
                if (can_reduce && (lane + off < 32) && ((peer_mask >> (lane + off)) & 1u)) {
                    rl_x += sl_x; rl_y += sl_y; rl_z += sl_z;
                    rd_x += sd_x; rd_y += sd_y; rd_z += sd_z;
                }
            }
            if (can_reduce) {
                add_lx = rl_x; add_ly = rl_y; add_lz = rl_z;
                add_dx = rd_x; add_dy = rd_y; add_dz = rd_z;
            }
        }
        if (!can_reduce || lane == leader) {
            if (direct_out) {
                atomicAdd(&direct_out[0], add_dx);
                atomicAdd(&direct_out[1], add_dy);
                atomicAdd(&direct_out[2], add_dz);
            }
            atomicAdd(&fp.linear_hdr[3 * i + 0], add_lx);
            atomicAdd(&fp.linear_hdr[3 * i + 1], add_ly);
            atomicAdd(&fp.linear_hdr[3 * i + 2], add_lz);
        }
#else
        if (direct_out) {
            // Preserve unbiased negative-residual CV contributions across samples before SVGF demod clamp.
            atomicAdd(&direct_out[0], add_dx);
            atomicAdd(&direct_out[1], add_dy);
            atomicAdd(&direct_out[2], add_dz);
        }
        atomicAdd(&fp.linear_hdr[3 * i + 0], add_lx);
        atomicAdd(&fp.linear_hdr[3 * i + 1], add_ly);
        atomicAdd(&fp.linear_hdr[3 * i + 2], add_lz);
#endif
        }
        }
    }
}

// Reconcile per-pixel control-variate residuals and clamp negative radiance once all samples
// of each Pass-2 pixel have finished accumulating, matching render_pixel() exactly and preventing
// negative CV pixels from colliding with SVGF's raw_r < 0 (-1.f) amortization-skip sentinel.
template<bool IsGlassPass>
__global__ void finalize_hot_samples_cv(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp) {
    const unsigned long long* const cnt_ptr = IsGlassPass ? fp.glass_count : fp.hot_count;
    const acg_launch::CudaHotSample* const buf_ptr = IsGlassPass ? fp.glass_samples : fp.hot_samples;
    const std::uint32_t cap = IsGlassPass ? fp.glass_capacity : fp.hot_capacity;
    if (!cnt_ptr || !buf_ptr || !fp.linear_hdr) return;
    const unsigned long long raw_total = *cnt_ptr;
    const std::uint32_t total = (raw_total < static_cast<unsigned long long>(cap))
        ? static_cast<std::uint32_t>(raw_total) : cap;
    if (total == 0u) return;
    const unsigned long long block_first =
        static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x);
    if (block_first >= static_cast<unsigned long long>(total)) return;
    const bool direct_all_static = (fp.direct_all_static != 0u);
    const bool direct_include_floor = (fp.direct_include_floor != 0u);
    const bool direct_timber_bevel = (fp.direct_timber_bevel != 0u);
    const bool direct_pockets_and_vert = (fp.direct_pockets_and_vert != 0u);
    const bool split_ball_spec = (fp.split_ball_spec != 0u);
    const int indirect_cv = fp.path_control.indirect_cv;
    const int analytic_area_cv = fp.path_control.analytic_area_cv;
    const std::uint32_t tid = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint32_t stride = static_cast<std::uint32_t>(gridDim.x) * blockDim.x;
    for (std::uint32_t idx = tid; idx < total; idx += stride) {
        const acg_launch::CudaHotSample hs = buf_ptr[idx];
        if (hs.total_spp == 0u || hs.s != 0u) continue;
        const size_t i = static_cast<size_t>(hs.y) * static_cast<size_t>(fp.w) + static_cast<size_t>(hs.x);
        float* direct_out = nullptr;
        if (fp.direct_hdr && fp.gbuf) {
            const acg_svgf::GBufferPixel& gb = fp.gbuf[i];
            if (acg_scene_detail::is_direct_split_static_mesh_id(
                    gb.mesh_id, gb.ny, direct_all_static, direct_include_floor,
                    direct_timber_bevel, direct_pockets_and_vert) ||
                (!IsGlassPass && split_ball_spec && gb.mesh_id >= 100 && gb.is_glass == 0u && gb.demodulate != 0u)) {
                direct_out = fp.direct_hdr + 3 * i;
            }
        }
        float* const lin = fp.linear_hdr + 3 * i;
        if (direct_out) {
            float dd0 = direct_out[0], dd1 = direct_out[1], dd2 = direct_out[2];
            float in0 = lin[0], in1 = lin[1], in2 = lin[2];
            if (indirect_cv != 0) {
                if (in0 < 0.f) { dd0 = fmaxf(0.f, dd0 + in0); in0 = 0.f; }
                if (in1 < 0.f) { dd1 = fmaxf(0.f, dd1 + in1); in1 = 0.f; }
                if (in2 < 0.f) { dd2 = fmaxf(0.f, dd2 + in2); in2 = 0.f; }
            } else {
                in0 = fmaxf(0.f, in0);
                in1 = fmaxf(0.f, in1);
                in2 = fmaxf(0.f, in2);
            }
            if (analytic_area_cv != 0) {
                if (dd0 < 0.f) { in0 = fmaxf(0.f, in0 + dd0); dd0 = 0.f; }
                if (dd1 < 0.f) { in1 = fmaxf(0.f, in1 + dd1); dd1 = 0.f; }
                if (dd2 < 0.f) { in2 = fmaxf(0.f, in2 + dd2); dd2 = 0.f; }
            }
            direct_out[0] = dd0; direct_out[1] = dd1; direct_out[2] = dd2;
            lin[0] = in0; lin[1] = in1; lin[2] = in2;
        } else {
            lin[0] = fmaxf(0.f, lin[0]);
            lin[1] = fmaxf(0.f, lin[1]);
            lin[2] = fmaxf(0.f, lin[2]);
        }
    }
}

#include "wavefront_cuda.cuh"

// Persistent zero-host-sync Pass-3 fallback kernel for Online Local-Light PCA (ACG_PCA_ONLINE=1).
// Traces ONLY non-anchor interior pixels belonging to tiles rejected by Pass-2 residual gating.
// All fallback tiles are strictly pure interior Felt tiles (zero ball/glass overlap), so
// AllowPrimaryGlass=false keeps register usage minimal and warp coherence high.
template<bool SharedPose>
__global__ ACG_LAUNCH_BOUNDS(128, ACG_CUDA_PASS1_MIN_BLOCKS)
void render_pca_fallback_pixels(const ACG_GRID_CONSTANT acg_launch::CudaFrameParams fp) {
    static_assert(acg_launch::kTileBlockThreads > 0 && (acg_launch::kTileBlockThreads % 32) == 0,
                  "kTileBlockThreads must be a positive multiple of 32 for warp work-stealing");
    unsigned int* const cur_ptr = fp.pca_fallback_cursor;
    if (!fp.pca_fallback_count || !cur_ptr || !fp.pca_fallback_pixels || !fp.linear_hdr) return;
    const unsigned int raw_total = *fp.pca_fallback_count;
    const std::uint32_t total = (raw_total < fp.pca_fallback_cap) ? raw_total : fp.pca_fallback_cap;
    if (total == 0u) return;
    const std::uint32_t num_warps = ((total - 1u) >> 5) + 1u;
    if (static_cast<std::uint32_t>(blockIdx.x) >= num_warps) return;

    const Balls* device_balls = fp.balls;
    if constexpr (SharedPose) {
        __shared__ BallBVH block_tree;
        alignas(Balls) __shared__ unsigned char pose_storage[sizeof(Balls)];
        device_balls = load_shared_pose_coop(device_balls, block_tree, pose_storage);
    }

    const unsigned int lane_ws = threadIdx.x & 31u;
    const int d_unc = fp.dis_budget_dev ? fp.dis_budget_dev[0] : fp.dis_uncover_spp;
    const int d_wake = fp.dis_budget_dev ? fp.dis_budget_dev[1] : fp.dis_wake_spp;
    const bool direct_all_static = (fp.direct_all_static != 0u);
    const bool direct_include_floor = (fp.direct_include_floor != 0u);
    const bool direct_timber_bevel = (fp.direct_timber_bevel != 0u);
    const bool direct_pockets_and_vert = (fp.direct_pockets_and_vert != 0u);

    // Note: gpu_pca_solve_and_reconstruct_kernel already pre-filtered rt_amortize_should_skip
    // pixels (writing -1.f sentinel directly), so every compacted entry here is an active pixel.
    for (;;) {
        unsigned int ticket = 0u;
        if (lane_ws == 0u) ticket = atomicAdd(cur_ptr, 1u);
        ticket = __shfl_sync(0xffffffffu, ticket, 0);
        if (ticket >= num_warps) break;
        const std::uint32_t idx = (ticket << 5) + lane_ws;
        if (idx < total) {
        const std::uint32_t packed = fp.pca_fallback_pixels[idx];
        const int x = static_cast<int>(packed & 0xffffu);
        const int y = static_cast<int>(packed >> 16);
        if (x < fp.w && y < fp.h) {
        const size_t i = static_cast<size_t>(y) * static_cast<size_t>(fp.w) + static_cast<size_t>(x);

        bool unocc_cell = false;
        if (fp.rt_adaptive > 0 && fp.penumbra.cells) {
            const acg_scene_detail::PenumbraHint ph =
                acg_scene_detail::lookup_penumbra_hint(fp.penumbra, x, y);
            unocc_cell = (ph.certified_cell && !ph.clipped_cell && ph.blocker_mask == 0 && ph.contact_mask == 0);
        }
        const std::uint8_t dis_flg = fp.disocclude != nullptr ? fp.disocclude[i] : static_cast<std::uint8_t>(0u);
        const bool is_ball_halo = fp.ball_halo != nullptr && fp.ball_halo[i] != 0u;
        std::uint16_t px_stbn_frame = fp.stbn_frame;
        if (fp.rt_amortize_mode > 0 && fp.static_safe != nullptr && fp.prev_hist != nullptr &&
            fp.amort_qmc_cnt && fp.static_safe[i] == 1u) {
            const std::uint16_t qcnt = fp.amort_qmc_cnt[i];
            px_stbn_frame = qcnt;
            fp.amort_qmc_cnt[i] = static_cast<std::uint16_t>(qcnt + 1u);
        }
        int px_spp = fp.spp;
        bool px_sobol = (fp.primary_sobol != 0u);
        acg_scene_detail::PathControl px_pc = fp.path_control;
        if (fp.gbuf != nullptr && (fp.rt_adaptive > 0 || fp.rt_glass_spp > 0 || fp.rt_ball_spp > 0 ||
                                   fp.has_rt_ball_spp_table != 0u ||
                                   (fp.disocclude != nullptr && (d_unc > 0 || d_wake > 0)))) {
            const bool adj_g = (fp.gbuf[i].is_glass != 0u && fp.gbuf[i].mesh_id < 100 && fp.rt_glass_spp > 32)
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
                adj_g);
        }
        if (fp.led_owned && fp.led_owned[i] != 0u) {
            px_pc.skip_d0_edge_led = 1u;
        }
        bool has_direct = false;
        if (fp.direct_hdr && fp.gbuf) {
            const acg_svgf::GBufferPixel& gb = fp.gbuf[i];
            if (acg_scene_detail::is_direct_split_static_mesh_id(
                    gb.mesh_id, gb.ny, direct_all_static, direct_include_floor,
                    direct_timber_bevel, direct_pockets_and_vert))
                has_direct = true;
        }
        device_trace_split_pixel<SharedPose>(
            fp, device_balls, x, y, i, px_spp, px_sobol, px_pc,
            px_stbn_frame, has_direct, false);
        }
        }
    }
}

// Merge decoupled depth-0 4-LED direct illumination (ACG_LED_DIRECT_MODE=1|2) into direct_hdr
// (or linear_hdr when direct-split is off) AFTER Pass1/P2_Hot/P2_Glass/PCA-Solve/PcaFb finish
// and BEFORE SVGF/tonemap. Preserves SVGF -1.f amortization skip sentinels (0% double-counting).
__global__ ACG_LAUNCH_BOUNDS(128, 4)
void merge_led_direct_kernel(
    int w, int h,
    const acg_svgf::GBufferPixel* __restrict__ gbuf,
    const std::uint8_t* __restrict__ led_owned,
    const float* __restrict__ led_direct,
    float* __restrict__ linear_hdr,
    float* __restrict__ direct_hdr,
    bool direct_all_static,
    bool direct_include_floor,
    bool direct_timber_bevel = false,
    bool direct_pockets_and_vert = false) {
    int x = 0, y = 0;
    acg_launch::acg_tile_pixel(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), x, y);
    if (x >= w || y >= h) return;
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
    if (!led_owned || led_owned[i] == 0u || !led_direct || !linear_hdr) return;
    // Negative linear_hdr.r is SVGF's -1.f amortization skip sentinel: SVGF reuses BOTH
    // prev_hist and prev_direct_hist for skipped pixels, so we must not overwrite or add.
    if (linear_hdr[3 * i + 0] < 0.f) return;
    const float lr = led_direct[3 * i + 0];
    const float lg = led_direct[3 * i + 1];
    const float lb = led_direct[3 * i + 2];
    bool add_to_direct = false;
    if (direct_hdr && gbuf) {
        const acg_svgf::GBufferPixel& gb = gbuf[i];
        add_to_direct = acg_scene_detail::is_direct_split_static_mesh_id(
            gb.mesh_id, gb.ny, direct_all_static, direct_include_floor,
            direct_timber_bevel, direct_pockets_and_vert);
    }
    float* dst = add_to_direct ? (direct_hdr + 3 * i) : (linear_hdr + 3 * i);
    dst[0] += lr;
    dst[1] += lg;
    dst[2] += lb;
}

__global__ void update_penumbra_balls_gpu_kernel(
    acg_scene_detail::PenumbraCell* cells, int gx, int gy,
    const Balls* device_balls, bool need_full_mask, bool classify_edge_balls,
    int w, int h_px, int cell_px, float pitch,
    bool save_prev, std::uint8_t* prev_unocc, std::uint16_t* prev_blocker) {
    __shared__ acg_scene_detail::PenumbraBallPrep s_prep;
    if (threadIdx.x < 16u) {
        acg_scene_detail::prep_penumbra_ball_slot(
            s_prep, static_cast<int>(threadIdx.x), *device_balls, acg_scene_detail::soft_lamp);
    }
    __syncthreads();
    const int total = gx * gy;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    acg_scene_detail::PenumbraCell cell = cells[idx];
    if (save_prev) {
        if (prev_unocc) {
            prev_unocc[idx] = static_cast<std::uint8_t>(
                ((cell.valid_rect && cell.static_clear && cell.blocker_mask == 0 && cell.contact_mask == 0) ? 1u : 0u) |
                ((cell.edge_ball_clear != 0) ? 2u : 0u));
        }
        if (prev_blocker) prev_blocker[idx] = cell.blocker_mask;
    }
    acg_scene_detail::update_penumbra_cell_balls(
        cell, idx, gx, s_prep, acg_scene_detail::soft_lamp,
        need_full_mask, classify_edge_balls, w, h_px, cell_px, pitch);
    cells[idx] = cell;
}

__global__ void build_primary_ball_tile_mask_gpu_kernel(
    std::uint16_t* masks, int w, int h, float pitch, int stage, const Balls* device_balls) {
    using namespace acg_scene_detail;
    __shared__ double s_cx[16], s_sy[16], s_sup2[16];
    __shared__ std::uint8_t s_nonfin[16];
    if (threadIdx.x < 16u) {
        const int slot = static_cast<int>(threadIdx.x);
        const Vec c = device_balls->c[slot];
        const float round_pad = (float(w) + float(h)) * 0x1p-21f * pitch;
        constexpr float denom_min = camera_height - radius - camera_aperture;
        if (!(isfinite(c.x) && isfinite(c.y) && isfinite(c.z))) {
            s_nonfin[slot] = 1u;
            s_cx[slot] = 0.0; s_sy[slot] = 0.0; s_sup2[slot] = 0.0;
        } else {
            const float r_i = hi(radius, ball_surface_radius(slot, stage));
            const float sy = (stage == 2) ? camera_screen_z(c) : c.z;
            float aperture_pad = 0.f;
            if (stage != 0) {
                const float max_one_minus_u = (fabsf(c.y - radius) + r_i) / denom_min;
                aperture_pad = max_one_minus_u * camera_aperture;
            }
            const float dir_err = (fabsf(c.y - camera_height) + r_i) * 1.e-5f;
            const float support = r_i + aperture_pad + round_pad + dir_err + 0.0005f;
            const float inv_pitch = 1.f / pitch;
            const float cx_px = c.x * inv_pitch + 0.5f * float(w);
            const float cy_px = sy * inv_pitch + 0.5f * float(h);
            const float rad_px = support * inv_pitch;
            if (!(isfinite(sy) && isfinite(support) && isfinite(cx_px) && isfinite(cy_px) && isfinite(rad_px))) {
                s_nonfin[slot] = 1u;
                s_cx[slot] = 0.0; s_sy[slot] = 0.0; s_sup2[slot] = 0.0;
            } else {
                s_nonfin[slot] = 0u;
                s_cx[slot] = double(c.x);
                s_sy[slot] = double(sy);
                s_sup2[slot] = double(support) * double(support);
            }
        }
    }
    __syncthreads();
    const int gx = (w + 7) >> 3;
    const int gy = (h + 7) >> 3;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= gx * gy) return;
    const int tx = idx % gx;
    const int ty = idx / gx;
    const double half_w = 0.5 * double(float(w));
    const double half_h = 0.5 * double(float(h));
    const int px0 = tx << 3, px1 = (px0 + 8 < w) ? (px0 + 8) : w;
    const int py0 = ty << 3, py1 = (py0 + 8 < h) ? (py0 + 8) : h;
    const double rx0 = (double(px0) - half_w) * double(pitch);
    const double rx1 = (double(px1) - half_w) * double(pitch);
    const double rz0 = (double(py0) - half_h) * double(pitch);
    const double rz1 = (double(py1) - half_h) * double(pitch);
    std::uint16_t mask = 0u;
    for (int slot = 0; slot < 16; ++slot) {
        if (s_nonfin[slot]) {
            mask |= static_cast<std::uint16_t>(1u << slot);
            continue;
        }
        const double sy = s_sy[slot];
        const double dz = sy < rz0 ? (rz0 - sy) : (sy > rz1 ? (sy - rz1) : 0.0);
        const double dz2 = dz * dz;
        const double sup2 = s_sup2[slot];
        if (dz2 > sup2) continue;
        const double cx = s_cx[slot];
        const double dx = cx < rx0 ? (rx0 - cx) : (cx > rx1 ? (cx - rx1) : 0.0);
        if (dx * dx + dz2 <= sup2) mask |= static_cast<std::uint16_t>(1u << slot);
    }
    masks[idx] = mask;
}

__global__ void eval_glass_core_direct_kernel(
    int w, int h, float footprint, int stage,
    const Balls* balls, const acg_svgf::GBufferPixel* gbuf,
    bool direct_all_static, float* out_rgb, bool direct_include_floor = false,
    bool direct_timber_bevel = false, bool direct_pockets_and_vert = false) {
    __shared__ BallBVH block_tree;
    alignas(Balls) __shared__ unsigned char pose_storage[sizeof(Balls)];
    __shared__ const Balls* block_pose;
    const unsigned ltid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned lstride = blockDim.x * blockDim.y;
    const bool has_tree = (balls->tree != nullptr);
    if (has_tree) {
        for (unsigned node = ltid; node < BallBVH::node_count; node += lstride) {
            block_tree.box[node] = balls->tree->box[node];
            block_tree.tag[node] = balls->tree->tag[node];
        }
    }
    if (ltid == 0u) {
#ifdef ACG_PACKED_ROOM
        if (has_tree) block_tree.packed_safe = balls->tree->packed_safe;
#endif
        auto* pose = ::new (pose_storage) Balls(*balls);
        pose->tree = has_tree ? &block_tree : nullptr;
        block_pose = pose;
    }
    __syncthreads();
    const int x = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int y = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    if (x >= w || y >= h) return;
    const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
    const acg_svgf::GBufferPixel gp = gbuf[i];
    const Vec v = acg_scene_detail::eval_glass_core_direct_static_pixel(
        x, y, w, h, footprint, stage, *block_pose, gp.mesh_id, gp.ny, gp.depth,
        direct_all_static, direct_include_floor, direct_timber_bevel, direct_pockets_and_vert);
    out_rgb[3 * i + 0] = v.x;
    out_rgb[3 * i + 1] = v.y;
    out_rgb[3 * i + 2] = v.z;
}

void check(cudaError_t e, const char* operation) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(e));
}
#define CUDA_CHECK(call) check((call), #call)

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    CudaEventGuard() = default;
    ~CudaEventGuard() { reset(); }
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;
    void create() {
        reset();
        CUDA_CHECK(cudaEventCreate(&ev));
    }
    void create_notiming() {
        reset();
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
    void reset() noexcept {
        if (ev) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    operator cudaEvent_t() const noexcept { return ev; }
};

struct CudaStreamGuard {
    cudaStream_t st = nullptr;
    CudaStreamGuard() = default;
    ~CudaStreamGuard() { reset(); }
    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
    void create_nonblocking() {
        reset();
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    }
    void reset() noexcept {
        if (st) {
            (void)cudaStreamDestroy(st);
            st = nullptr;
        }
    }
    operator cudaStream_t() const noexcept { return st; }
};

template<class T>
struct CudaBuffer {
    T* ptr = nullptr;
    CudaBuffer() = default;
    ~CudaBuffer() { reset(); }
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;
    void alloc(size_t n) {
        reset();
        if (n > 0) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    }
    void reset() noexcept {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }
    T* get() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

template<class T>
struct CudaPinnedBuffer {
    T* ptr = nullptr;
    CudaPinnedBuffer() = default;
    ~CudaPinnedBuffer() { reset(); }
    CudaPinnedBuffer(const CudaPinnedBuffer&) = delete;
    CudaPinnedBuffer& operator=(const CudaPinnedBuffer&) = delete;
    void alloc(size_t n) {
        reset();
        if (n > 0) CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), n * sizeof(T), cudaHostAllocDefault));
    }
    void reset() noexcept {
        if (ptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
        }
    }
    T* get() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};
#endif

// Zero-copy POSIX shared-memory ring producer for `--live-pipe` (ACG_LIVE_SHM_NAME).
// Maps the consumer-created ring buffer; on CUDA registers it as pinned host memory so
// cudaMemcpyAsync DMAs straight from the GPU framebuffer into SHM with zero extra memcpy.
struct LiveShmRing {
    unsigned char* base = nullptr;
    std::size_t total_bytes = 0u;
    std::size_t slot_bytes = 0u;
    std::uint32_t slots = 0u;
    bool cuda_registered = false;

    void open_from_env(std::size_t frame_bytes) {
#ifndef _WIN32
        const char* raw_name = std::getenv("ACG_LIVE_SHM_NAME");
        if (!raw_name || !*raw_name) return;
        std::string name(raw_name);
        if (name[0] != '/') name.insert(name.begin(), '/');
        std::uint32_t n_slots = 3u;
        if (const char* s_env = std::getenv("ACG_LIVE_SHM_SLOTS")) {
            char* end = nullptr;
            errno = 0;
            const unsigned long parsed = std::strtoul(s_env, &end, 10);
            if (errno == 0 && end != s_env && *end == '\0' && parsed >= 1ul && parsed <= 64ul) {
                n_slots = static_cast<std::uint32_t>(parsed);
            }
        }
        std::size_t s_bytes = frame_bytes;
        if (const char* sb_env = std::getenv("ACG_LIVE_SHM_SLOT_BYTES")) {
            char* end = nullptr;
            errno = 0;
            const unsigned long long parsed = std::strtoull(sb_env, &end, 10);
            if (errno == 0 && end != sb_env && *end == '\0' && parsed > 0ull) {
                s_bytes = static_cast<std::size_t>(parsed);
            }
        }
        if (frame_bytes == 0u || frame_bytes > s_bytes) {
            std::cerr << "live-pipe: SHM slot_bytes (" << s_bytes
                      << ") < frame bytes (" << frame_bytes << "); falling back to stdout pipe\n";
            return;
        }
        if (s_bytes > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(n_slots)) {
            return;
        }
        const std::size_t tot = s_bytes * static_cast<std::size_t>(n_slots);
        const int fd = ::shm_open(name.c_str(), O_RDWR, 0600);
        if (fd < 0) {
            std::cerr << "live-pipe: shm_open(" << name << ") failed (errno=" << errno
                      << "); falling back to stdout pipe\n";
            return;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0 ||
            static_cast<std::uint64_t>(st.st_size) < static_cast<std::uint64_t>(tot)) {
            std::cerr << "live-pipe: SHM size (" << static_cast<long long>(st.st_size)
                      << ") < required (" << tot << "); falling back to stdout pipe\n";
            ::close(fd);
            return;
        }
#ifdef __linux__
        if (tot > static_cast<std::size_t>(std::numeric_limits<off_t>::max())) {
            std::cerr << "live-pipe: SHM size (" << tot
                      << ") exceeds off_t limit; falling back to stdout pipe\n";
            ::close(fd);
            return;
        }
        const int fa_rc = ::posix_fallocate(fd, 0, static_cast<off_t>(tot));
        if (fa_rc != 0) {
            std::cerr << "live-pipe: posix_fallocate(" << name << ", " << tot
                      << ") failed (rc=" << fa_rc << "); falling back to stdout pipe\n";
            ::close(fd);
            return;
        }
#endif
        void* mapped = ::mmap(nullptr, tot, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED || mapped == nullptr) {
            std::cerr << "live-pipe: mmap(" << name << ") failed (errno=" << errno
                      << "); falling back to stdout pipe\n";
            return;
        }
        base = static_cast<unsigned char*>(mapped);
        total_bytes = tot;
        slot_bytes = s_bytes;
        slots = n_slots;
#ifdef __CUDACC__
        const cudaError_t reg_err = cudaHostRegister(base, total_bytes, cudaHostRegisterDefault);
        if (reg_err == cudaSuccess) {
            cuda_registered = true;
        } else {
            (void)cudaGetLastError();
            cuda_registered = false;
        }
#endif
        std::cerr << "live-pipe: POSIX SHM active name=" << name
                  << " slots=" << slots << " slot_bytes=" << slot_bytes
                  << " cuda_pinned=" << (cuda_registered ? 1 : 0) << '\n';
#else
        (void)frame_bytes;
#endif
    }

    bool active_for(std::size_t frame_bytes) const noexcept {
        return base != nullptr && slots > 0u && frame_bytes <= slot_bytes;
    }

    std::uint32_t slot_index(std::uint32_t frame_id) const noexcept {
        return (slots > 0u) ? (frame_id % slots) : 0u;
    }

    unsigned char* slot_ptr(std::uint32_t slot) const noexcept {
        return base + static_cast<std::size_t>(slot) * slot_bytes;
    }

    void close() noexcept {
#ifndef _WIN32
        if (base) {
#ifdef __CUDACC__
            if (cuda_registered) {
                (void)cudaHostUnregister(base);
                cuda_registered = false;
            }
#endif
            (void)::munmap(base, total_bytes);
            base = nullptr;
            total_bytes = 0u;
            slot_bytes = 0u;
            slots = 0u;
        }
#endif
    }

    ~LiveShmRing() { close(); }
    LiveShmRing() = default;
    LiveShmRing(const LiveShmRing&) = delete;
    LiveShmRing& operator=(const LiveShmRing&) = delete;
};

int integer(const char* text, int low, int high, const char* name) {
    int v;
    const char* end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, v);
    if (result.ec != std::errc{} || result.ptr != end || v < low || v > high)
        throw std::invalid_argument(std::string("invalid ") + name + ": " + text);
    return v;
}

float nonnegative_float(const char* text, const char* name) {
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(v) || v < 0.f)
        throw std::invalid_argument(std::string("invalid ") + name + ": " + text);
    return v;
}

float scene_time(const char* text) {
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(v))
        throw std::invalid_argument(std::string("invalid time: ") + text);
    return v;
}

struct Receiver : acg_interpolate::Guide { Vec point; };

constexpr float contact_distance=.13f;
static_assert(2*acg_scene_detail::radius*acg_scene_detail::radius < contact_distance*contact_distance);

// The guide point lies on y=0. place_balls() fixes every center at y=radius.
inline Receiver probe_receiver(acg_scene_detail::Ray ray,const Balls& balls,const acg_scene_detail::Box& contact_bounds,
                               Vec inverse,int stage) {
    using namespace acg_scene_detail;
    Receiver guide{};
    const float slate_depth=-ray.o.y*inverse.y;
    const Vec point=camera_receiver(ray);
    guide.point=point;
    // The contact check also excludes every possible ball hit on this ray.
    if(point.x>=contact_bounds.a.x && point.x<=contact_bounds.b.x &&
       point.z>=contact_bounds.a.z && point.z<=contact_bounds.b.z) {
        for(const Vec center:balls.c) {
            const Vec offset=point-center;
            if(dot(offset,offset)<contact_distance*contact_distance) return guide;
        }
    }
    float depth=slate_depth;
    if(!(stage!=2 && overhead_slate_clear && fabsf(point.x)<table_clear_x && fabsf(point.z)<table_clear_z)) {
        const float limit=slate_depth+2*eps;
#if !defined(__CUDA_ARCH__)
        const bool interior=inside_room(ray.o,inverse,limit);
#else
        constexpr bool interior=false;
#endif
        Hit hit;
        if(!intersect_with_inverse(ray,inverse,balls,stage,eps,limit,hit,interior) ||
           hit.mat!=Felt || hit.normal.y!=1 || fabsf(hit.t-slate_depth)>eps) return guide;
        depth=hit.t;
    }
    return {{true,0,Felt,depth,{0,1,0}},point};
}

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void build_svgf_static_gbuffer(acg_svgf::GBufferPixel* gbuf, int w, int h, float footprint, int stage,
                               int spec_demod = 0) {
    using namespace acg_scene_detail;
    const Balls dummy_balls{};
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            acg_svgf::GBufferPixel gp{};
            const Ray ray = camera_guide(camera_plane(x + 0.5f, y + 0.5f, w, h, footprint), stage);
            Hit hit;
            if (!intersect_primary_static(ray, stage, eps, far_t, hit)) {
                gbuf[idx] = gp;
                continue;
            }
            const Vec p = ray.o + ray.d * hit.t;
            const Vec wo = -ray.d;
            const float ncos = dot(wo, hit.normal);
            const Vec geom = ncos > 0.f ? hit.normal : -hit.normal;
            gp.nx = geom.x; gp.ny = geom.y; gp.nz = geom.z;
            gp.depth = hit.t;
            auto compute_albedo = [&](const Hit& ch, Vec cp, float fp) -> Vec {
                if (spec_demod <= 0) {
                    return material(ch, cp, dummy_balls, 0.f, stage, fp, 0.f).diffuse;
                }
                if (spec_demod == 1) {
                    const Material m = material(ch, cp, dummy_balls, 0.f, stage, fp, 0.f);
                    return m.diffuse + m.f0;
                }
                Vec acc{0.f, 0.f, 0.f};
                int cnt = 0;
                constexpr float offs[2] = {0.25f, 0.75f};
                for (int sy = 0; sy < 2; ++sy) {
                    for (int sx = 0; sx < 2; ++sx) {
                        const Ray sr = camera_guide(camera_plane(x + offs[sx], y + offs[sy], w, h, footprint), stage);
                        Hit sh;
                        if (intersect_primary_static(sr, stage, eps, far_t, sh) && sh.mat == ch.mat) {
                            const Material sm = material(sh, sr.o + sr.d * sh.t, dummy_balls, 0.f, stage, fp, 0.f);
                            acc = acc + sm.diffuse + sm.f0;
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) return acc * (1.f / static_cast<float>(cnt));
                const Material m = material(ch, cp, dummy_balls, 0.f, stage, fp, 0.f);
                return m.diffuse + m.f0;
            };
            if (hit.mat == Felt) {
                gp.mesh_id = 0;
                const float fp = (0.5f * footprint) / hi(0.20f, fabsf(ncos));
                const Vec a = compute_albedo(hit, p, fp);
                gp.ar = hi(a.x, 0.02f);
                gp.ag = hi(a.y, 0.02f);
                gp.ab = hi(a.z, 0.02f);
                gp.demodulate = 1u;
            } else if (hit.mat == Lamp) {
                gp.mesh_id = 31;
                gp.demodulate = 0u;
            } else if (hit.mat == EdgeLamp) {
                gp.mesh_id = 29;
                gp.demodulate = 0u;
            } else {
                gp.mesh_id = static_cast<std::int16_t>(1 + static_cast<int>(hit.mat));
                const bool diffuse_surface = (hit.mat == CushionCloth || hit.mat == Timber ||
                                              hit.mat == Wall || hit.mat == Floor ||
                                              hit.mat == Ceiling || hit.mat == Leather || hit.mat == Ebony);
                if (diffuse_surface) {
                    const float fp = (0.5f * footprint) / hi(0.20f, fabsf(ncos));
                    const Vec a = compute_albedo(hit, p, fp);
                    gp.ar = hi(a.x, 0.02f);
                    gp.ag = hi(a.y, 0.02f);
                    gp.ab = hi(a.z, 0.02f);
                    gp.demodulate = 1u;
                }
            }
            gbuf[idx] = gp;
        }
    }
    if constexpr (phys_edge_lights_enabled) {
        if (stage == 2 && w > 0 && h > 0) {
            // Isolate 1-px AA/DoF halo around physical EdgeLamp cylinders (mesh_id == 30, demodulate = 0)
            // so partial EdgeLamp camera hits never get divided by dark rail/pocket albedo or bleed 80-nit
            // white irradiance into adjacent Timber/Pocket/Cushion pixels during SVGF a-trous filtering.
            const size_t np = static_cast<size_t>(w) * static_cast<size_t>(h);
            std::vector<std::uint8_t> is_el(np, 0u);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    if (gbuf[idx].mesh_id == 29) {
                        is_el[idx] = 1u;
                    }
                }
            }
            for (int y = 0; y < h; ++y) {
                const int y0 = y > 0 ? y - 1 : 0;
                const int y1 = y + 1 < h ? y + 1 : h - 1;
                for (int x = 0; x < w; ++x) {
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                    if (is_el[idx] || gbuf[idx].mesh_id == 0 || gbuf[idx].mesh_id < 0) continue;
                    const int x0 = x > 0 ? x - 1 : 0;
                    const int x1 = x + 1 < w ? x + 1 : w - 1;
                    bool adj_el = false;
                    for (int ny = y0; ny <= y1 && !adj_el; ++ny) {
                        const size_t ro = static_cast<size_t>(ny) * static_cast<size_t>(w);
                        for (int nx = x0; nx <= x1; ++nx) {
                            if (is_el[ro + static_cast<size_t>(nx)]) { adj_el = true; break; }
                        }
                    }
                    if (adj_el) {
                        gbuf[idx].mesh_id = 30;
                        gbuf[idx].demodulate = 0u;
                        gbuf[idx].ar = 1.f;
                        gbuf[idx].ag = 1.f;
                        gbuf[idx].ab = 1.f;
                    }
                }
            }
        }
    }
}

using acg_svgf::BallStampRect;
using acg_svgf::DisoccludeDirtyRects;

[[maybe_unused]] void stamp_svgf_balls(acg_svgf::GBufferPixel* gbuf, const acg_svgf::GBufferPixel* static_gbuf,
                      int w, int h, float footprint, const Balls& balls, int stage,
                      BallStampRect prev_rects[16], bool& has_prev_rects,
                      int glass_halo = 0,
                      std::uint8_t* dis = nullptr,
                      DisoccludeDirtyRects* dis_dirty = nullptr,
                      size_t* out_uncover_count = nullptr,
                      int ball_halo = 0,
                      std::uint8_t* ball_halo_mask = nullptr,
                      BallStampRect* prev_ball_halo_rects = nullptr,
                      int store_ball_albedo = 0,
                      float ball_time = 0.f) {
    using namespace acg_scene_detail;
    const bool had_prev = has_prev_rects;
    BallStampRect old_prev_rects[16]{};
    if (out_uncover_count) *out_uncover_count = 0;
    if (dis && dis_dirty) {
        dis_dirty->clear_mask(dis, w, h);
        dis_dirty->reset();
    }
    if (ball_halo_mask && prev_ball_halo_rects) {
        for (int slot = 0; slot < 16; ++slot) {
            const BallStampRect& rc = prev_ball_halo_rects[slot];
            if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
            const size_t span = static_cast<size_t>(rc.x1 - rc.x0 + 1);
            for (int y = rc.y0; y <= rc.y1; ++y)
                std::memset(ball_halo_mask + static_cast<size_t>(y) * w + rc.x0, 0, span);
            prev_ball_halo_rects[slot] = {};
        }
    }
    if (!had_prev) {
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp parallel for schedule(static)
#endif
        for (int y = 0; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            std::memcpy(gbuf + row, static_gbuf + row, static_cast<size_t>(w) * sizeof(acg_svgf::GBufferPixel));
        }
    } else {
        if (dis) std::memcpy(old_prev_rects, prev_rects, sizeof(old_prev_rects));
        // Invariant G0: restore all previous ball rects before stamping any current ball.
        acg_svgf::disocclude_restore_rects(gbuf, static_gbuf, w, prev_rects, dis);
    }
    const float inv_fp = 1.f / footprint;
    bool glass_stamped[kGlassSlotCount]{};
    bool opaque_stamped[16]{};
    for (int slot = 0; slot < 16; ++slot) {
        const Vec c = balls.c[slot];
        const float r_surf = ball_surface_radius(slot, stage);
        const float cx_px = c.x * inv_fp + 0.5f * float(w);
        const float cz_w = (stage == 2) ? camera_screen_z(c) : c.z;
        const float cy_px = cz_w * inv_fp + 0.5f * float(h);
        const float rad_px = r_surf * inv_fp + 2.f;
        const int x0 = std::max(0, int(std::floor(cx_px - rad_px)));
        const int x1 = std::min(w - 1, int(std::ceil(cx_px + rad_px)));
        const int y0 = std::max(0, int(std::floor(cy_px - rad_px)));
        const int y1 = std::min(h - 1, int(std::ceil(cy_px + rad_px)));
        prev_rects[slot] = {x0, x1, y0, y1};
        const std::uint8_t glass = (stage == 2 && is_glass_ball(slot)) ? 1u : 0u;
        for (int y = y0; y <= y1; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            for (int x = x0; x <= x1; ++x) {
                acg_svgf::GBufferPixel& gp = gbuf[row + x];
                const Ray ray = camera_guide(camera_plane(x + 0.5f, y + 0.5f, w, h, footprint), stage);
                const float tmax = (gp.mesh_id < 0) ? far_t
                    : (gp.mesh_id < 100 ? std::nextafter(gp.depth, far_t) : gp.depth);
                float t_ball;
                if (!sphere_t(ray, c, r_surf, eps, tmax, t_ball)) continue;
                const Vec n = unit((ray.o - c) + ray.d * t_ball);
                const Vec geom = dot(-ray.d, n) > 0.f ? n : -n;
                gp.nx = geom.x; gp.ny = geom.y; gp.nz = geom.z;
                gp.depth = t_ball;
                std::uint8_t ball_demod = 0u;
                if (store_ball_albedo > 0 && !glass) {
                    Hit bh{};
                    bh.mat = Ball;
                    bh.id = slot;
                    bh.normal = n;
                    const float bfp = lo(.30f, footprint / radius);
                    const Material bm = material_ball(bh, balls, ball_time, stage, bfp);
                    if (store_ball_albedo >= 3) {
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
                        const float min_alb = (store_ball_albedo >= 2 && peak(bm.diffuse) > 0.10f) ? 0.08f : 0.02f;
                        gp.ar = hi(ba.x, min_alb);
                        gp.ag = hi(ba.y, min_alb);
                        gp.ab = hi(ba.z, min_alb);
                        if (store_ball_albedo >= 2 && peak(bm.diffuse) > 0.10f) ball_demod = 1u;
                    }
                } else {
                    gp.ar = 1.f; gp.ag = 1.f; gp.ab = 1.f;
                }
                gp.mesh_id = static_cast<std::int16_t>(100 + slot);
                gp.demodulate = ball_demod;
                gp.is_glass = glass;
                if (glass) {
                    const int gi = glass_slot_index(slot);
                    if (gi >= 0) glass_stamped[gi] = true;
                } else opaque_stamped[slot] = true;
            }
        }
    }
    if (stage == 2 && glass_halo > 0) {
        for (int k = 0; k < kGlassSlotCount; ++k) {
            if (!glass_stamped[k]) continue;
            const int slot = glass_slot_at(k);
            const Vec c = balls.c[slot];
            const float r_surf = ball_surface_radius(slot, stage);
            const float cx_px = c.x * inv_fp + 0.5f * float(w);
            const float cy_px = camera_screen_z(c) * inv_fp + 0.5f * float(h);
            const float r_halo = r_surf * inv_fp + float(glass_halo);
            const float r_halo2 = r_halo * r_halo;
            const int hx0 = std::max(0, int(std::floor(cx_px - r_halo - 1.f)));
            const int hx1 = std::min(w - 1, int(std::ceil(cx_px + r_halo + 1.f)));
            const int hy0 = std::max(0, int(std::floor(cy_px - r_halo - 1.f)));
            const int hy1 = std::min(h - 1, int(std::ceil(cy_px + r_halo + 1.f)));
            if (hx0 > hx1 || hy0 > hy1) continue;
            if (prev_rects[slot].x0 > prev_rects[slot].x1 || prev_rects[slot].y0 > prev_rects[slot].y1) {
                prev_rects[slot] = {hx0, hx1, hy0, hy1};
            } else {
                prev_rects[slot].x0 = std::min(prev_rects[slot].x0, hx0);
                prev_rects[slot].x1 = std::max(prev_rects[slot].x1, hx1);
                prev_rects[slot].y0 = std::min(prev_rects[slot].y0, hy0);
                prev_rects[slot].y1 = std::max(prev_rects[slot].y1, hy1);
            }
            for (int y = hy0; y <= hy1; ++y) {
                const float dy = (y + 0.5f) - cy_px;
                const float dy2 = dy * dy;
                if (dy2 > r_halo2) continue;
                const size_t row = static_cast<size_t>(y) * w;
                for (int x = hx0; x <= hx1; ++x) {
                    const float dx = (x + 0.5f) - cx_px;
                    if (dx * dx + dy2 <= r_halo2) gbuf[row + x].is_glass = 1u;
                }
            }
        }
    }
    if (stage == 2 && ball_halo > 0 && ball_halo_mask) {
        for (int slot = 0; slot < 16; ++slot) {
            if (!opaque_stamped[slot]) continue;
            const Vec c = balls.c[slot];
            const float r_surf = ball_surface_radius(slot, stage);
            const float cx_px = c.x * inv_fp + 0.5f * float(w);
            const float cy_px = camera_screen_z(c) * inv_fp + 0.5f * float(h);
            const float r_halo = r_surf * inv_fp + float(ball_halo);
            const float r_halo2 = r_halo * r_halo;
            const int hx0 = std::max(0, int(std::floor(cx_px - r_halo - 1.f)));
            const int hx1 = std::min(w - 1, int(std::ceil(cx_px + r_halo + 1.f)));
            const int hy0 = std::max(0, int(std::floor(cy_px - r_halo - 1.f)));
            const int hy1 = std::min(h - 1, int(std::ceil(cy_px + r_halo + 1.f)));
            if (hx0 > hx1 || hy0 > hy1) continue;
            if (prev_ball_halo_rects) prev_ball_halo_rects[slot] = {hx0, hx1, hy0, hy1};
            for (int y = hy0; y <= hy1; ++y) {
                const float dy = (y + 0.5f) - cy_px;
                const float dy2 = dy * dy;
                if (dy2 > r_halo2) continue;
                const size_t row = static_cast<size_t>(y) * w;
                for (int x = hx0; x <= hx1; ++x) {
                    const float dx = (x + 0.5f) - cx_px;
                    if (dx * dx + dy2 <= r_halo2) {
                        const acg_svgf::GBufferPixel& gp = gbuf[row + x];
                        if (gp.mesh_id < 100 && !gp.is_glass) ball_halo_mask[row + x] = 1u;
                    }
                }
            }
        }
    }
    if (dis && had_prev) {
        const size_t uncover_cnt = acg_svgf::disocclude_classify_rects(
            gbuf, w, old_prev_rects, prev_rects, dis, dis_dirty);
        if (out_uncover_count) *out_uncover_count = uncover_cnt;
    }
    has_prev_rects = true;
}

#ifndef __CUDACC__
struct CpuMovingBallWake {
    float cpx, cpz, ccx, ccz;
    float pax0, pax1, paz0, paz1;
    float cax0, cax1, caz0, caz1;
    int sx0, sx1, sy0, sy1;
    bool need_fill;
    bool on_table;
};

// Shared row-level LHF edge-light shadow wake evaluator (single source for both CPU wake builders).
inline size_t eval_edge_light_wake_row(
    int y, float qz_felt, size_t row, int w, int h, float footprint, float inv_fp, float half_w,
    const CpuMovingBallWake* moving, int n_moving,
    const acg_svgf::GBufferPixel* gbuf, std::uint8_t* dis, std::uint8_t* static_safe) {
    using namespace acg_scene_detail;
    if constexpr (edge_light_gain <= 0.f) {
        (void)y; (void)qz_felt; (void)row; (void)w; (void)h; (void)footprint; (void)inv_fp; (void)half_w;
        (void)moving; (void)n_moving; (void)gbuf; (void)dis; (void)static_safe;
        return 0;
    } else {
        constexpr float R = radius;
        constexpr float L_edge = rail_top + 0.05f;
        constexpr float kBoundX = rail_x + rail_half_width;
        constexpr float kBoundZ = rail_z + rail_half_width;
        constexpr float kMaxZShift = (camera_sin / camera_cos) * rail_top + 0.002f;
        constexpr std::int16_t kMidCushion = static_cast<std::int16_t>(1 + static_cast<int>(CushionCloth));
        constexpr std::int16_t kMidTimber  = static_cast<std::int16_t>(1 + static_cast<int>(Timber));
        struct RowEdgePair { int e; int b; float x0, x1; };
        RowEdgePair pairs[64];
        int npairs = 0;
        float r_wx0 = kBoundX + 1.f, r_wx1 = -kBoundX - 1.f;
        for (int e = 0; e < 4; ++e) {
            for (int b = 0; b < n_moving; ++b) {
                const CpuMovingBallWake& mb = moving[b];
                if (!mb.on_table || y < mb.sy0 || y > mb.sy1) continue;
                const acg_svgf::EdgeLightBallBox bx = acg_svgf::compute_edge_light_ball_box(
                    e, mb.cpx, mb.cpz, mb.ccx, mb.ccz, R,
                    rail_x, rail_z, L_edge, edge_line_half_x, edge_line_half_z,
                    kBoundX, kBoundZ);
                if (!bx.valid || (qz_felt + kMaxZShift) < bx.z0 || qz_felt > bx.z1) continue;
                pairs[npairs++] = {e, b, bx.x0, bx.x1};
                if (bx.x0 < r_wx0) r_wx0 = bx.x0;
                if (bx.x1 > r_wx1) r_wx1 = bx.x1;
            }
        }
        if (npairs <= 0 || !(r_wx0 <= r_wx1)) return 0;
        size_t added_wake = 0;
        const float half_h = 0.5f * float(h);
        const float rz = (float(y) + 0.5f - half_h) * footprint;
        const float inv_cos = 1.f / camera_cos;
        const int ex0 = std::max(0, int(std::floor(r_wx0 * inv_fp + half_w - 1.5f)));
        const int ex1 = std::min(w - 1, int(std::ceil(r_wx1 * inv_fp + half_w + 0.5f)));
        for (int x = ex0; x <= ex1; ++x) {
            const size_t i = row + static_cast<size_t>(x);
            const acg_svgf::GBufferPixel& gp = gbuf[i];
            const std::int16_t mid = gp.mesh_id;
            if (!(mid == 0 || mid == kMidCushion || (mid == kMidTimber && gp.ny > 0.99f))) continue;
            const float qx = (float(x) + 0.5f - half_w) * footprint;
            const float qy = (mid == 0) ? 0.f : (camera_height - camera_cos * gp.depth);
            const float qz = (mid == 0) ? qz_felt
                : ((rz + camera_sin * (camera_height - R)) * inv_cos - camera_sin * gp.depth);
            acg_svgf::EdgeLightWakeEval ev = acg_svgf::init_edge_light_wake_eval(
                qx, qz, rail_x, rail_z, L_edge, edge_line_half_x, edge_line_half_z,
                edge_light_gain, main_light_gain, qy,
                (mid == 0) ? 0.f : gp.nx,
                (mid == 0) ? 1.f : gp.ny,
                (mid == 0) ? 0.f : gp.nz);
            for (int p = 0; p < npairs; ++p) {
                const RowEdgePair& rp = pairs[p];
                if (qx < rp.x0 || qx > rp.x1) continue;
                const CpuMovingBallWake& mb = moving[rp.b];
                acg_svgf::accum_edge_light_wake_one(
                    ev, rp.e, qx, qz, mb.cpx, mb.cpz, mb.ccx, mb.ccz, R,
                    rail_x, rail_z, L_edge, edge_line_half_x, edge_line_half_z, qy);
            }
            const std::uint8_t ebits = acg_svgf::finalize_edge_light_wake_bits(ev);
            if (ebits != 0u) {
                const std::uint8_t prev_d = dis[i];
                if ((ebits & acg_svgf::kDisWakeMask) != 0u &&
                    (prev_d & (acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeMask)) == 0u && !gp.is_glass) {
                    ++added_wake;
                }
                dis[i] = static_cast<std::uint8_t>(prev_d | ebits);
                if (static_safe) static_safe[i] = 0u;
            }
        }
        return added_wake;
    }
}

[[maybe_unused]] size_t build_svgf_shadow_wake(std::uint8_t* dis, DisoccludeDirtyRects& dis_dirty,
                              const acg_svgf::GBufferPixel* gbuf,
                              std::uint8_t* static_safe,
                              int w, int h, float footprint,
                              const Balls& prev_balls, const Balls& curr_balls,
                              int stage) {
    using namespace acg_scene_detail;
    if (stage != 2) return 0;
    constexpr float R = radius;
    constexpr float L_area = light_y;
    constexpr float lx0 = -light_hx, lx1 = light_hx;
    constexpr float lz0 = light_z - light_hz, lz1 = light_z + light_hz;
    constexpr float k_area = (2.f * R) / (L_area - 2.f * R);
    constexpr float L_pt = point_light_position.y;
    constexpr float px_pt = point_light_position.x, pz_pt = point_light_position.z;
    constexpr float k_pt = (2.f * R) / (L_pt - 2.f * R);
    // Exact conservative interior bounds where occluded_by_lamp_fast({qx, eps, qz}, point_light_position) is always true.
    constexpr float dy_pt = L_pt - eps;
    constexpr float t_lamp = L_area - eps;
    constexpr bool has_lamp_occ_slab = (L_pt > L_area + 4.f * eps);
    constexpr float inv_occ_a = has_lamp_occ_slab ? (1.f / (dy_pt - t_lamp)) : 0.f;
    constexpr float hx_in = light_hx - 0.001f;
    constexpr float hz_in = light_hz - 0.001f;
    constexpr float occ_qx_lo = (-hx_in * dy_pt - t_lamp * px_pt) * inv_occ_a + 1.e-4f;
    constexpr float occ_qx_hi = ( hx_in * dy_pt - t_lamp * px_pt) * inv_occ_a - 1.e-4f;
    constexpr float occ_qz_lo = light_z + (-hz_in * dy_pt - t_lamp * (pz_pt - light_z)) * inv_occ_a + 1.e-4f;
    constexpr float occ_qz_hi = light_z + ( hz_in * dy_pt - t_lamp * (pz_pt - light_z)) * inv_occ_a - 1.e-4f;

    const float inv_fp = 1.f / footprint;
    const float half_w = 0.5f * float(w);
    const float half_h = 0.5f * float(h);
    const float inv_cos = 1.f / camera_cos;

    CpuMovingBallWake moving[16]{};
    int n_moving = 0;
    int min_y = h, max_y = -1;
    size_t scan_px = 0;

    for (int slot = 0; slot < 16; ++slot) {
        const Vec cp = prev_balls.c[slot];
        const Vec cc = curr_balls.c[slot];
        const float dcx = cc.x - cp.x, dcz = cc.z - cp.z;
        if (dcx * dcx + dcz * dcz < 1.e-12f) continue;

        const float pax0 = (cp.x - R) + std::min(0.f, k_area * (cp.x - R - lx1));
        const float pax1 = (cp.x + R) + std::max(0.f, k_area * (cp.x + R - lx0));
        const float paz0 = (cp.z - R) + std::min(0.f, k_area * (cp.z - R - lz1));
        const float paz1 = (cp.z + R) + std::max(0.f, k_area * (cp.z + R - lz0));
        const float cax0 = (cc.x - R) + std::min(0.f, k_area * (cc.x - R - lx1));
        const float cax1 = (cc.x + R) + std::max(0.f, k_area * (cc.x + R - lx0));
        const float caz0 = (cc.z - R) + std::min(0.f, k_area * (cc.z - R - lz1));
        const float caz1 = (cc.z + R) + std::max(0.f, k_area * (cc.z + R - lz0));

        float qx0 = std::min(pax0, cax0), qx1 = std::max(pax1, cax1);
        float qz0 = std::min(paz0, caz0), qz1 = std::max(paz1, caz1);

        const float pbx0 = (cp.x - R) + std::min(0.f, k_pt * (cp.x - R - px_pt));
        const float pbx1 = (cp.x + R) + std::max(0.f, k_pt * (cp.x + R - px_pt));
        const float pbz0 = (cp.z - R) + std::min(0.f, k_pt * (cp.z - R - pz_pt));
        const float pbz1 = (cp.z + R) + std::max(0.f, k_pt * (cp.z + R - pz_pt));
        const float cbx0 = (cc.x - R) + std::min(0.f, k_pt * (cc.x - R - px_pt));
        const float cbx1 = (cc.x + R) + std::max(0.f, k_pt * (cc.x + R - px_pt));
        const float cbz0 = (cc.z - R) + std::min(0.f, k_pt * (cc.z - R - pz_pt));
        const float cbz1 = (cc.z + R) + std::max(0.f, k_pt * (cc.z + R - pz_pt));
        const float bx0 = std::min(pbx0, cbx0), bx1 = std::max(pbx1, cbx1);
        const float bz0 = std::min(pbz0, cbz0), bz1 = std::max(pbz1, cbz1);
        const bool need_fill = !(has_lamp_occ_slab &&
                                 bx0 > occ_qx_lo && bx1 < occ_qx_hi &&
                                 bz0 > occ_qz_lo && bz1 < occ_qz_hi);
        if (need_fill) {
            qx0 = std::min(qx0, bx0); qx1 = std::max(qx1, bx1);
            qz0 = std::min(qz0, bz0); qz1 = std::max(qz1, bz1);
        }
        const bool on_table = (std::fabs(cp.y - R) <= 1.e-3f && std::fabs(cc.y - R) <= 1.e-3f);
        if constexpr (edge_light_gain > 0.f) {
            if (on_table) {
                acg_svgf::expand_edge_light_wake_bounds(
                    cp.x, cp.z, cc.x, cc.z, R,
                    rail_x, rail_z, rail_top + 0.05f, edge_line_half_x, edge_line_half_z,
                    rail_x + rail_half_width, rail_z + rail_half_width,
                    qx0, qx1, qz0, qz1);
            }
        }

        const int sx0 = std::max(0, int(std::floor(qx0 * inv_fp + half_w - 1.5f)));
        const int sx1 = std::min(w - 1, int(std::ceil(qx1 * inv_fp + half_w + 0.5f)));
        const float sy0_y = (edge_light_gain > 0.f && on_table) ? (R - rail_top) : R;
        const int sy0 = std::max(0, int(std::floor((qz0 * camera_cos + camera_sin * sy0_y) * inv_fp + half_h - 1.5f)));
        const int sy1 = std::min(h - 1, int(std::ceil((qz1 * camera_cos + camera_sin * R) * inv_fp + half_h + 0.5f)));
        if (sx0 > sx1 || sy0 > sy1) continue;
        dis_dirty.push({sx0, sx1, sy0, sy1});
        moving[n_moving++] = {cp.x, cp.z, cc.x, cc.z,
                              pax0, pax1, paz0, paz1,
                              cax0, cax1, caz0, caz1,
                              sx0, sx1, sy0, sy1, need_fill, on_table};
        min_y = std::min(min_y, sy0);
        max_y = std::max(max_y, sy1);
        scan_px += static_cast<size_t>(sx1 - sx0 + 1) * static_cast<size_t>(sy1 - sy0 + 1);
    }
    if (n_moving == 0 || min_y > max_y) return 0;
    (void)scan_px;

    size_t wake_only_count = 0;
#if defined(_OPENMP) && !defined(__CUDACC__)
    #pragma omp parallel for schedule(dynamic, 8) reduction(+:wake_only_count) if(scan_px >= 4096)
#endif
    for (int y = min_y; y <= max_y; ++y) {
        const float qz = ((float(y) + 0.5f - half_h) * footprint - camera_sin * R) * inv_cos;
        const size_t row = static_cast<size_t>(y) * w;
        const float uz_pt = pz_pt - qz;
        for (int b = 0; b < n_moving; ++b) {
            const CpuMovingBallWake& mb = moving[b];
            if (y < mb.sy0 || y > mb.sy1) continue;
            const bool pz_in = (qz >= mb.paz0 && qz <= mb.paz1);
            const bool cz_in = (qz >= mb.caz0 && qz <= mb.caz1);
            if (!pz_in && !cz_in && !mb.need_fill) continue;
            const float mzp = mb.cpz - qz, mzc = mb.ccz - qz;
            for (int x = mb.sx0; x <= mb.sx1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                // gbuf[i].mesh_id == 0 iff static_gbuf[i].mesh_id == 0 (Felt) and not covered by a ball (< 100).
                if (gbuf[i].mesh_id != 0) continue;
                const float qx = (float(x) + 0.5f - half_w) * footprint;

                acg_svgf::AreaShadowStatus sp{}, sc{};
                if (pz_in && qx >= mb.pax0 && qx <= mb.pax1)
                    sp = acg_svgf::eval_area_shadow_rect(qx, qz, mb.cpx, mb.cpz, R, lx0, lx1, lz0, lz1, L_area);
                if (cz_in && qx >= mb.cax0 && qx <= mb.cax1)
                    sc = acg_svgf::eval_area_shadow_rect(qx, qz, mb.ccx, mb.ccz, R, lx0, lx1, lz0, lz1, L_area);
                const bool wake_area = (sp.out || sc.out) && !(sp.umb && sc.umb);

                bool wake_fill = false;
                bool fill_prev = false;
                if (mb.need_fill && !occluded_by_lamp_fast({qx, eps, qz}, point_light_position)) {
                    const float ux_pt = px_pt - qx;
                    const float mxp = mb.cpx - qx, mxc = mb.ccx - qx;
                    fill_prev = acg_svgf::eval_shadow_quad(mxp, mzp, ux_pt, uz_pt, R, L_pt,
                                                           mxp * mxp + mzp * mzp - R * R) >= 0.f;
                    const bool fill_curr = acg_svgf::eval_shadow_quad(mxc, mzc, ux_pt, uz_pt, R, L_pt,
                                                                      mxc * mxc + mzc * mzc - R * R) >= 0.f;
                    wake_fill = (fill_prev != fill_curr);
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
                        const float qnp = acg_svgf::eval_area_shadow_nearest_q(qx, qz, mb.cpx, mb.cpz, R, lx0, lx1, lz0, lz1, L_area);
                        const float qnc = acg_svgf::eval_area_shadow_nearest_q(qx, qz, mb.ccx, mb.ccz, R, lx0, lx1, lz0, lz1, L_area);
                        bits |= (qnc < qnp) ? acg_svgf::kDisLighten : acg_svgf::kDisDarken;
                    }
                }
                if (wake_fill) {
                    bits |= acg_svgf::kDisWakeFill;
                    bits |= fill_prev ? acg_svgf::kDisLighten : acg_svgf::kDisDarken;
                }
                const std::uint8_t prev_d = dis[i];
                if ((prev_d & (acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeMask)) == 0u && !gbuf[i].is_glass) {
                    ++wake_only_count;
                }
                dis[i] = static_cast<std::uint8_t>(prev_d | bits);
                if (static_safe) static_safe[i] = 0u;
            }
        }
        if constexpr (edge_light_gain > 0.f) {
            wake_only_count += eval_edge_light_wake_row(
                y, qz, row, w, h, footprint, inv_fp, half_w, moving, n_moving, gbuf, dis, static_safe);
        }
    }
    return wake_only_count;
}
#endif

void build_svgf_static_base_safe(std::uint8_t* base_safe, const acg_svgf::GBufferPixel* static_gbuf,
                                 int w, int h, float footprint,
                                 const acg_scene_detail::PenumbraCell* penumbra = nullptr,
                                 int pen_gx = 0, int pen_gy = 0, int pen_cell_px = 0,
                                 bool penumbra_clip = false) {
    using namespace acg_scene_detail;
    const bool check_clipped = (penumbra != nullptr && pen_cell_px > 0 && pen_gx > 0 && pen_gy > 0 && penumbra_clip);
    const float aperture_pad = camera_aperture / camera_cos + 0.002f;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
        const int cy = check_clipped ? (y / pen_cell_px) : 0;
        const bool cy_ok = check_clipped && cy >= 0 && cy < pen_gy;
        for (int x = 0; x < w; ++x) {
            const size_t i = row_off + static_cast<size_t>(x);
            const acg_svgf::GBufferPixel& gb = static_gbuf[i];
            if (gb.mesh_id >= 0 && gb.mesh_id < 100 && !gb.is_glass) {
                if (gb.mesh_id != 0) {
                    base_safe[i] = 1u;
                } else if (cy_ok) {
                    const int cx = x / pen_cell_px;
                    if (cx < pen_gx) {
                        const PenumbraCell& pc = penumbra[static_cast<size_t>(cy) * pen_gx + static_cast<size_t>(cx)];
                        if (pc.clipped) {
                            const Vec p00 = camera_receiver(camera_guide(camera_plane(float(x), float(y), w, h, footprint), 2));
                            const Vec p11 = camera_receiver(camera_guide(camera_plane(float(x + 1), float(y + 1), w, h, footprint), 2));
                            const bool inside = isfinite(p00.x) && isfinite(p00.z) && isfinite(p11.x) && isfinite(p11.z) &&
                                (lo(p00.x, p11.x) - aperture_pad >= pc.rx0) &&
                                (hi(p00.x, p11.x) + aperture_pad <= pc.rx1) &&
                                (lo(p00.z, p11.z) - aperture_pad >= pc.rz0) &&
                                (hi(p00.z, p11.z) + aperture_pad <= pc.rz1);
                            base_safe[i] = inside ? 2u : 3u;
                        } else if (!pc.static_clear) {
                            base_safe[i] = 3u;
                        } else {
                            base_safe[i] = 2u;
                        }
                    } else {
                        base_safe[i] = 2u;
                    }
                } else {
                    base_safe[i] = 2u;
                }
            } else {
                base_safe[i] = 0u;
            }
        }
    }
}

#ifdef __CUDACC__
[[maybe_unused]] void build_svgf_static_safe(std::uint8_t* out, const std::uint8_t* base_safe,
                            const acg_svgf::GBufferPixel* gbuf,
                            const std::int16_t* prev_mesh_id, int w, int h,
                            const BallStampRect prev_rects[16], const BallStampRect cur_rects[16],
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
                            const BallStampRect* ball_halo_rects = nullptr,
                            const bool* ball_glass_flag = nullptr) {
    acg_svgf_cuda::build_static_safe_host(
        out, base_safe, gbuf, prev_mesh_id, w, h,
        prev_rects, cur_rects, ball_dx, ball_dy,
        cur_penumbra, prev_penumbra_unocc, pen_gx, pen_gy, pen_cell_px,
        has_prev, penumbra_clip, svgf_static_penumbra, prev_blocker_mask,
        moving_ball_mask, ball_halo_mask, do_wake, wake_on_table_mask,
        stage, ball_halo_rects, ball_glass_flag);
}
#endif

#ifndef __CUDACC__
struct GbufferCpuScratch {
    std::vector<std::uint8_t> row_mask;
    std::vector<int> stamp_rows;
    std::vector<int> phase2_rows;
    std::vector<std::uint8_t> phase2_flags;
    std::vector<std::uint8_t> cur_cell_unocc;
    std::vector<std::uint8_t> prev_cell_unocc;
    std::vector<std::uint8_t> changed_cell;
    std::vector<std::uint8_t> changed_cell_row;
    std::vector<std::uint16_t> prev_blocker_mask;
    BallStampRect prev_safe_rects[128]{};
    int prev_safe_rect_count = 0;
    bool prev_safe_overflow = false;
    bool safe_valid = false;
    bool prev_has_pen = false;
    bool prev_penumbra_clip = false;
    int prev_static_penumbra = 0;
    bool prev_do_wake = false;
    int prev_w = 0, prev_h = 0, prev_gx = 0, prev_gy = 0, prev_cpx = 0;
    bool has_prev_blocker_mask = false;
    bool blocker_penumbra_clip = false;
    int blocker_w = 0, blocker_h = 0, blocker_gx = 0, blocker_gy = 0, blocker_cpx = 0;

    void reset_safe_dirty() {
        prev_safe_rect_count = 0;
        prev_safe_overflow = false;
    }
    void push_safe_dirty(const BallStampRect& rc) {
        if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
        if (prev_safe_rect_count >= 128) {
            prev_safe_overflow = true;
            return;
        }
        prev_safe_rects[prev_safe_rect_count++] = rc;
    }
};

// Single-OpenMP-region fused CPU G-buffer update:
//   Phase 1 (parallel per dirty row): clear dis/ball_halo + restore prev ball rects + stamp current balls.
//   Phase 2 (parallel per dirty row): glass/ball halos + disocclude classify + incremental NEON static_safe + shadow wake.
// Strictly bit-for-bit identical to sequential stamp_svgf_balls + build_svgf_static_safe + build_svgf_shadow_wake.
void update_svgf_gbuffer_cpu(
    acg_svgf::GBufferPixel* gbuf, const acg_svgf::GBufferPixel* static_gbuf,
    int w, int h, float footprint,
    const Balls& curr_balls, const Balls& prev_balls, bool has_prev_balls, int stage,
    BallStampRect prev_rects[16], bool& has_prev_rects,
    BallStampRect out_dirty_rects[32], int& out_dirty_count, bool& out_have_dirty,
    int glass_halo, int ball_halo,
    std::uint8_t* ball_halo_mask, BallStampRect prev_ball_halo_rects[16],
    std::uint8_t* dis, DisoccludeDirtyRects* dis_dirty, int rt_disocclude,
    size_t& out_uncover_count, size_t& out_wake_count,
    bool do_static_safe, std::uint8_t* static_safe, const std::uint8_t* base_safe,
    const std::int16_t* prev_mesh_id, const float ball_dx[16], const float ball_dy[16],
    const acg_scene_detail::PenumbraCell* cur_penumbra, const std::uint8_t* prev_penumbra_unocc,
    int pen_gx, int pen_gy, int pen_cell_px, bool safe_has_prev,
    GbufferCpuScratch& scratch, bool penumbra_clip = false,
    int svgf_static_penumbra = 0,
    int store_ball_albedo = 0,
    float ball_time = 0.f) {
    using namespace acg_scene_detail;
    out_uncover_count = 0;
    out_wake_count = 0;
    if (w <= 0 || h <= 0) {
        has_prev_rects = true;
        return;
    }
    const bool had_prev = has_prev_rects;
    BallStampRect old_prev_rects[16]{};
    if (had_prev) std::memcpy(old_prev_rects, prev_rects, sizeof(old_prev_rects));

    DisoccludeDirtyRects old_dis_dirty{};
    const bool clear_dis = (dis != nullptr && dis_dirty != nullptr);
    if (clear_dis) {
        old_dis_dirty = *dis_dirty;
        dis_dirty->reset();
    }
    BallStampRect old_ball_halo_rects[16]{};
    const bool clear_ball_halo = (ball_halo_mask != nullptr && prev_ball_halo_rects != nullptr);
    if (clear_ball_halo) {
        std::memcpy(old_ball_halo_rects, prev_ball_halo_rects, sizeof(old_ball_halo_rects));
        for (int s = 0; s < 16; ++s) prev_ball_halo_rects[s] = {};
    }

    const float inv_fp = 1.f / footprint;
    const float half_w = 0.5f * float(w);
    const float half_h = 0.5f * float(h);
    BallStampRect curr_rects[16]{};
    float ball_r_surf[16]{};
    std::uint8_t ball_glass_flag[16]{};
    for (int slot = 0; slot < 16; ++slot) {
        const Vec c = curr_balls.c[slot];
        const float r_surf = ball_surface_radius(slot, stage);
        ball_r_surf[slot] = r_surf;
        const float cx_px = c.x * inv_fp + half_w;
        const float cz_w = (stage == 2) ? camera_screen_z(c) : c.z;
        const float cy_px = cz_w * inv_fp + half_h;
        const float rad_px = r_surf * inv_fp + 2.f;
        const int x0 = std::max(0, int(std::floor(cx_px - rad_px)));
        const int x1 = std::min(w - 1, int(std::ceil(cx_px + rad_px)));
        const int y0 = std::max(0, int(std::floor(cy_px - rad_px)));
        const int y1 = std::min(h - 1, int(std::ceil(cy_px + rad_px)));
        curr_rects[slot] = {x0, x1, y0, y1};
        ball_glass_flag[slot] = (stage == 2 && is_glass_ball(slot)) ? 1u : 0u;
    }

    // Prepare shadow wake descriptors (independent of gbuf, depends only on prev_balls/curr_balls).
    constexpr float R = radius;
    constexpr float L_area = light_y;
    constexpr float lx0 = -light_hx, lx1 = light_hx;
    constexpr float lz0 = light_z - light_hz, lz1 = light_z + light_hz;
    constexpr float k_area = (2.f * R) / (L_area - 2.f * R);
    constexpr float L_pt = point_light_position.y;
    constexpr float px_pt = point_light_position.x, pz_pt = point_light_position.z;
    constexpr float k_pt = (2.f * R) / (L_pt - 2.f * R);
    constexpr float dy_pt = L_pt - eps;
    constexpr float t_lamp = L_area - eps;
    constexpr bool has_lamp_occ_slab = (L_pt > L_area + 4.f * eps);
    constexpr float inv_occ_a = has_lamp_occ_slab ? (1.f / (dy_pt - t_lamp)) : 0.f;
    constexpr float hx_in = light_hx - 0.001f;
    constexpr float hz_in = light_hz - 0.001f;
    constexpr float occ_qx_lo = (-hx_in * dy_pt - t_lamp * px_pt) * inv_occ_a + 1.e-4f;
    constexpr float occ_qx_hi = ( hx_in * dy_pt - t_lamp * px_pt) * inv_occ_a - 1.e-4f;
    constexpr float occ_qz_lo = light_z + (-hz_in * dy_pt - t_lamp * (pz_pt - light_z)) * inv_occ_a + 1.e-4f;
    constexpr float occ_qz_hi = light_z + ( hz_in * dy_pt - t_lamp * (pz_pt - light_z)) * inv_occ_a - 1.e-4f;
    const float inv_cos = 1.f / camera_cos;

    CpuMovingBallWake moving[16]{};
    int n_moving = 0;
    std::uint16_t wake_on_table_mask = 0u;
    const bool do_wake = (rt_disocclude >= 2 && has_prev_balls && stage == 2 && dis != nullptr);
    if (do_wake) {
        for (int slot = 0; slot < 16; ++slot) {
            const Vec cp = prev_balls.c[slot];
            const Vec cc = curr_balls.c[slot];
            const float dcx = cc.x - cp.x, dcz = cc.z - cp.z;
            if (dcx * dcx + dcz * dcz < 1.e-12f) continue;
            const float pax0 = (cp.x - R) + std::min(0.f, k_area * (cp.x - R - lx1));
            const float pax1 = (cp.x + R) + std::max(0.f, k_area * (cp.x + R - lx0));
            const float paz0 = (cp.z - R) + std::min(0.f, k_area * (cp.z - R - lz1));
            const float paz1 = (cp.z + R) + std::max(0.f, k_area * (cp.z + R - lz0));
            const float cax0 = (cc.x - R) + std::min(0.f, k_area * (cc.x - R - lx1));
            const float cax1 = (cc.x + R) + std::max(0.f, k_area * (cc.x + R - lx0));
            const float caz0 = (cc.z - R) + std::min(0.f, k_area * (cc.z - R - lz1));
            const float caz1 = (cc.z + R) + std::max(0.f, k_area * (cc.z + R - lz0));
            float qx0 = std::min(pax0, cax0), qx1 = std::max(pax1, cax1);
            float qz0 = std::min(paz0, caz0), qz1 = std::max(paz1, caz1);
            const float pbx0 = (cp.x - R) + std::min(0.f, k_pt * (cp.x - R - px_pt));
            const float pbx1 = (cp.x + R) + std::max(0.f, k_pt * (cp.x + R - px_pt));
            const float pbz0 = (cp.z - R) + std::min(0.f, k_pt * (cp.z - R - pz_pt));
            const float pbz1 = (cp.z + R) + std::max(0.f, k_pt * (cp.z + R - pz_pt));
            const float cbx0 = (cc.x - R) + std::min(0.f, k_pt * (cc.x - R - px_pt));
            const float cbx1 = (cc.x + R) + std::max(0.f, k_pt * (cc.x + R - px_pt));
            const float cbz0 = (cc.z - R) + std::min(0.f, k_pt * (cc.z - R - pz_pt));
            const float cbz1 = (cc.z + R) + std::max(0.f, k_pt * (cc.z + R - pz_pt));
            const float bx0 = std::min(pbx0, cbx0), bx1 = std::max(pbx1, cbx1);
            const float bz0 = std::min(pbz0, cbz0), bz1 = std::max(pbz1, cbz1);
            const bool need_fill = !(has_lamp_occ_slab &&
                                     bx0 > occ_qx_lo && bx1 < occ_qx_hi &&
                                     bz0 > occ_qz_lo && bz1 < occ_qz_hi);
            if (need_fill) {
                qx0 = std::min(qx0, bx0); qx1 = std::max(qx1, bx1);
                qz0 = std::min(qz0, bz0); qz1 = std::max(qz1, bz1);
            }
            const bool on_table = (std::fabs(cp.y - R) <= 1.e-3f && std::fabs(cc.y - R) <= 1.e-3f);
            if constexpr (edge_light_gain > 0.f) {
                if (on_table) {
                    acg_svgf::expand_edge_light_wake_bounds(
                        cp.x, cp.z, cc.x, cc.z, R,
                        rail_x, rail_z, rail_top + 0.05f, edge_line_half_x, edge_line_half_z,
                        rail_x + rail_half_width, rail_z + rail_half_width,
                        qx0, qx1, qz0, qz1);
                }
            }
            const float sy0_y = (edge_light_gain > 0.f && on_table) ? (R - rail_top) : R;
            const int sx0 = std::max(0, int(std::floor(qx0 * inv_fp + half_w - 1.5f)));
            const int sx1 = std::min(w - 1, int(std::ceil(qx1 * inv_fp + half_w + 0.5f)));
            const int sy0 = std::max(0, int(std::floor((qz0 * camera_cos + camera_sin * sy0_y) * inv_fp + half_h - 1.5f)));
            const int sy1 = std::min(h - 1, int(std::ceil((qz1 * camera_cos + camera_sin * R) * inv_fp + half_h + 0.5f)));
            if (sx0 > sx1 || sy0 > sy1) continue;
            if (on_table) {
                wake_on_table_mask |= static_cast<std::uint16_t>(1u << slot);
            }
            moving[n_moving++] = {cp.x, cp.z, cc.x, cc.z,
                                  pax0, pax1, paz0, paz1,
                                  cax0, cax1, caz0, caz1,
                                  sx0, sx1, sy0, sy1, need_fill, on_table};
        }
    }

    // Collect compact list of Phase-1 rows.
    if (scratch.row_mask.size() < static_cast<size_t>(h)) {
        scratch.row_mask.assign(static_cast<size_t>(h), 0u);
        scratch.stamp_rows.resize(static_cast<size_t>(h));
        scratch.phase2_rows.resize(static_cast<size_t>(h));
        scratch.phase2_flags.resize(static_cast<size_t>(h));
    }
    std::uint8_t* const rmask = scratch.row_mask.data();
    int nstamp_rows = 0;
    const bool phase1_all_rows = (!had_prev) || (clear_dis && old_dis_dirty.overflow);
    if (phase1_all_rows) {
        for (int y = 0; y < h; ++y) scratch.stamp_rows[static_cast<size_t>(y)] = y;
        nstamp_rows = h;
    } else {
        auto mark_rect_p1 = [&](const BallStampRect& rc) {
            if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
            const int y0 = std::max(0, rc.y0), y1 = std::min(h - 1, rc.y1);
            for (int y = y0; y <= y1; ++y) rmask[y] = 1u;
        };
        if (clear_dis) {
            for (int k = 0; k < old_dis_dirty.count; ++k) mark_rect_p1(old_dis_dirty.rects[k]);
        }
        if (clear_ball_halo) {
            for (int s = 0; s < 16; ++s) mark_rect_p1(old_ball_halo_rects[s]);
        }
        for (int s = 0; s < 16; ++s) {
            mark_rect_p1(old_prev_rects[s]);
            mark_rect_p1(curr_rects[s]);
        }
        for (int y = 0; y < h; ++y) {
            if (rmask[y]) {
                rmask[y] = 0u;
                scratch.stamp_rows[static_cast<size_t>(nstamp_rows++)] = y;
            }
        }
    }

    // Precompute halo geometry descriptors (needed after Phase 1 stamped mask is known).
    struct HaloDesc {
        float cx_px, cy_px, r_halo2;
        BallStampRect rc;
        bool valid;
    };
    HaloDesc glass_halo_desc[kGlassSlotCount]{};
    if (stage == 2 && glass_halo > 0) {
        for (int k = 0; k < kGlassSlotCount; ++k) {
            const int slot = glass_slot_at(k);
            const Vec c = curr_balls.c[slot];
            const float cx_px = c.x * inv_fp + half_w;
            const float cy_px = camera_screen_z(c) * inv_fp + half_h;
            const float r_halo = ball_r_surf[slot] * inv_fp + float(glass_halo);
            const int hx0 = std::max(0, int(std::floor(cx_px - r_halo - 1.f)));
            const int hx1 = std::min(w - 1, int(std::ceil(cx_px + r_halo + 1.f)));
            const int hy0 = std::max(0, int(std::floor(cy_px - r_halo - 1.f)));
            const int hy1 = std::min(h - 1, int(std::ceil(cy_px + r_halo + 1.f)));
            glass_halo_desc[k] = {cx_px, cy_px, r_halo * r_halo, {hx0, hx1, hy0, hy1}, (hx0 <= hx1 && hy0 <= hy1)};
        }
    }
    HaloDesc ball_halo_desc[16]{};
    if (stage == 2 && ball_halo > 0 && ball_halo_mask) {
        for (int slot = 0; slot < 16; ++slot) {
            const Vec c = curr_balls.c[slot];
            const float cx_px = c.x * inv_fp + half_w;
            const float cy_px = camera_screen_z(c) * inv_fp + half_h;
            const float r_halo = ball_r_surf[slot] * inv_fp + float(ball_halo);
            const int hx0 = std::max(0, int(std::floor(cx_px - r_halo - 1.f)));
            const int hx1 = std::min(w - 1, int(std::ceil(cx_px + r_halo + 1.f)));
            const int hy0 = std::max(0, int(std::floor(cy_px - r_halo - 1.f)));
            const int hy1 = std::min(h - 1, int(std::ceil(cy_px + r_halo + 1.f)));
            ball_halo_desc[slot] = {cx_px, cy_px, r_halo * r_halo, {hx0, hx1, hy0, hy1}, (hx0 <= hx1 && hy0 <= hy1)};
        }
    }

    // Shared state across Phase 1 and Phase 2 inside the single OpenMP region.
    std::atomic<std::uint32_t> g_stamped_mask{0u};
    std::atomic<size_t> g_uncover_cnt{0};
    std::atomic<size_t> g_wake_cnt{0};
    bool glass_stamped[kGlassSlotCount]{};
    bool opaque_stamped[16]{};
    const bool has_pen = (cur_penumbra != nullptr && prev_penumbra_unocc != nullptr &&
                          pen_cell_px > 0 && pen_gx > 0 && pen_gy > 0);
    const bool safe_active = do_static_safe && safe_has_prev && (prev_mesh_id != nullptr);
    bool safe_can_inc = false;
    BallStampRect cur_dil_rects[16]{};
    BallStampRect cur_dil_inner[16]{};
    std::uint8_t cur_dil_full_clear[16]{};
    int cur_dil_cnt = 0;
    BallStampRect cur_scrub_rects[32]{};
    int cur_scrub_cnt = 0;
    BallStampRect cur_halo_scrub_rects[16]{};
    int cur_halo_scrub_cnt = 0;
    BallStampRect old_safe_rects[128]{};
    int old_safe_cnt = 0;
    int nphase2_rows = 0;
    std::uint16_t moving_ball_mask = 0u;
    if (!has_prev_balls) {
        moving_ball_mask = 0xFFFFu;
    } else if (svgf_static_penumbra) {
        for (int s = 0; s < 16; ++s) {
            const Vec d = curr_balls.c[s] - prev_balls.c[s];
            const float len2 = d.x * d.x + d.y * d.y + d.z * d.z;
            if (!(len2 <= 1.e-8f)) moving_ball_mask |= static_cast<std::uint16_t>(1u << s);
        }
    }

    auto fill_safe_span = [](std::uint8_t* dst, const std::uint8_t* src, int sx0, int sx1, std::uint8_t mode) {
        int x = sx0;
#ifdef ACG_SVGF_NEON
        const uint8x16_t one16 = vdupq_n_u8(1u);
        if (mode == 3u) {
            const uint8x16_t two16 = vdupq_n_u8(2u);
            for (; x + 15 < sx1; x += 16) {
                const uint8x16_t v = vld1q_u8(src + x);
                vst1q_u8(dst + x, vandq_u8(v, vcleq_u8(v, two16)));
            }
        } else if (mode == 2u) {
            for (; x + 15 < sx1; x += 16) {
                vst1q_u8(dst + x, vminq_u8(vld1q_u8(src + x), one16));
            }
        } else if (mode == 1u) {
            for (; x + 15 < sx1; x += 16) {
                const uint8x16_t v = vld1q_u8(src + x);
                vst1q_u8(dst + x, vandq_u8(vcleq_u8(vsubq_u8(v, one16), one16), one16));
            }
        } else {
            for (; x + 15 < sx1; x += 16) {
                vst1q_u8(dst + x, vandq_u8(vceqq_u8(vld1q_u8(src + x), one16), one16));
            }
        }
#endif
        if (mode == 3u) {
            for (; x < sx1; ++x) dst[x] = (src[x] <= 2u) ? src[x] : 0u;
        } else if (mode == 2u) {
            for (; x < sx1; ++x) dst[x] = (src[x] != 0u) ? 1u : 0u;
        } else if (mode == 1u) {
            for (; x < sx1; ++x) dst[x] = (src[x] == 1u || src[x] == 2u) ? 1u : 0u;
        } else {
            for (; x < sx1; ++x) dst[x] = (src[x] == 1u) ? 1u : 0u;
        }
    };

#if defined(_OPENMP) && !defined(__CUDACC__)
    #pragma omp parallel
#endif
    {
        // ---- Phase 1: Parallel per-row clear, restore, and ball stamping ----
        std::uint32_t l_stamped = 0u;
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(dynamic, 2) nowait
#endif
        for (int ri = 0; ri < nstamp_rows; ++ri) {
            const int y = scratch.stamp_rows[static_cast<size_t>(ri)];
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
            if (!had_prev) {
                std::memcpy(gbuf + row, static_gbuf + row,
                            static_cast<size_t>(w) * sizeof(acg_svgf::GBufferPixel));
            } else {
                if (clear_dis) {
                    if (old_dis_dirty.overflow) {
                        std::memset(dis + row, 0, static_cast<size_t>(w));
                    } else {
                        for (int k = 0; k < old_dis_dirty.count; ++k) {
                            const BallStampRect& rc = old_dis_dirty.rects[k];
                            if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                            std::memset(dis + row + static_cast<size_t>(rc.x0), 0,
                                        static_cast<size_t>(rc.x1 - rc.x0 + 1));
                        }
                    }
                }
                if (clear_ball_halo) {
                    for (int s = 0; s < 16; ++s) {
                        const BallStampRect& rc = old_ball_halo_rects[s];
                        if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                        std::memset(ball_halo_mask + row + static_cast<size_t>(rc.x0), 0,
                                    static_cast<size_t>(rc.x1 - rc.x0 + 1));
                    }
                }
                // Invariant G0: restore all previous ball rects on row y before stamping any current ball.
                for (int slot = 0; slot < 16; ++slot) {
                    const BallStampRect& rc = old_prev_rects[slot];
                    if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                    const int span = rc.x1 - rc.x0 + 1;
                    const size_t off = row + static_cast<size_t>(rc.x0);
                    if (dis) {
                        for (int k = 0; k < span; ++k) {
                            const std::int16_t pm = gbuf[off + static_cast<size_t>(k)].mesh_id;
                            if (pm >= 100 && pm < 116)
                                dis[off + static_cast<size_t>(k)] =
                                    static_cast<std::uint8_t>(0x80u | static_cast<unsigned>(pm - 100));
                        }
                    }
                    std::memcpy(gbuf + off, static_gbuf + off,
                                static_cast<size_t>(span) * sizeof(acg_svgf::GBufferPixel));
                }
            }
            for (int slot = 0; slot < 16; ++slot) {
                const BallStampRect& rc = curr_rects[slot];
                if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                const Vec c = curr_balls.c[slot];
                const float r_surf = ball_r_surf[slot];
                const std::uint8_t glass = ball_glass_flag[slot];
                for (int x = rc.x0; x <= rc.x1; ++x) {
                    acg_svgf::GBufferPixel& gp = gbuf[row + static_cast<size_t>(x)];
                    const Ray ray = camera_guide(camera_plane(x + 0.5f, y + 0.5f, w, h, footprint), stage);
                    const float tmax = (gp.mesh_id < 0) ? far_t
                        : (gp.mesh_id < 100 ? std::nextafter(gp.depth, far_t) : gp.depth);
                    float t_ball;
                    if (!sphere_t(ray, c, r_surf, eps, tmax, t_ball)) continue;
                    const Vec n = unit((ray.o - c) + ray.d * t_ball);
                    const Vec geom = dot(-ray.d, n) > 0.f ? n : -n;
                    gp.nx = geom.x; gp.ny = geom.y; gp.nz = geom.z;
                    gp.depth = t_ball;
                    std::uint8_t ball_demod = 0u;
                    if (store_ball_albedo > 0 && !glass) {
                        Hit bh{};
                        bh.mat = Ball;
                        bh.id = slot;
                        bh.normal = n;
                        const float bfp = lo(.30f, footprint / radius);
                        const Material bm = material_ball(bh, curr_balls, ball_time, stage, bfp);
                        if (store_ball_albedo >= 3) {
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
                            const float min_alb = (store_ball_albedo >= 2 && peak(bm.diffuse) > 0.10f) ? 0.08f : 0.02f;
                            gp.ar = hi(ba.x, min_alb);
                            gp.ag = hi(ba.y, min_alb);
                            gp.ab = hi(ba.z, min_alb);
                            if (store_ball_albedo >= 2 && peak(bm.diffuse) > 0.10f) ball_demod = 1u;
                        }
                    } else {
                        gp.ar = 1.f; gp.ag = 1.f; gp.ab = 1.f;
                    }
                    gp.mesh_id = static_cast<std::int16_t>(100 + slot);
                    gp.demodulate = ball_demod;
                    gp.is_glass = glass;
                    if (glass) {
                        const int gi = glass_slot_index(slot);
                        if (gi >= 0) l_stamped |= (1u << (16 + gi));
                    } else l_stamped |= (1u << slot);
                }
            }
        }
        if (l_stamped) g_stamped_mask.fetch_or(l_stamped, std::memory_order_relaxed);
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp barrier
        #pragma omp single
#endif
        {
            const std::uint32_t sm = g_stamped_mask.load(std::memory_order_relaxed);
            for (int k = 0; k < kGlassSlotCount; ++k) glass_stamped[k] = (sm & (1u << (16 + k))) != 0u;
            for (int s = 0; s < 16; ++s) {
                opaque_stamped[s] = (sm & (1u << s)) != 0u;
                prev_rects[s] = curr_rects[s];
            }
            if (stage == 2 && glass_halo > 0) {
                for (int k = 0; k < kGlassSlotCount; ++k) {
                    if (!glass_stamped[k] || !glass_halo_desc[k].valid) continue;
                    const int slot = glass_slot_at(k);
                    const BallStampRect& hr = glass_halo_desc[k].rc;
                    if (prev_rects[slot].x0 > prev_rects[slot].x1 || prev_rects[slot].y0 > prev_rects[slot].y1) {
                        prev_rects[slot] = hr;
                    } else {
                        prev_rects[slot].x0 = std::min(prev_rects[slot].x0, hr.x0);
                        prev_rects[slot].x1 = std::max(prev_rects[slot].x1, hr.x1);
                        prev_rects[slot].y0 = std::min(prev_rects[slot].y0, hr.y0);
                        prev_rects[slot].y1 = std::max(prev_rects[slot].y1, hr.y1);
                    }
                }
            }
            if (stage == 2 && ball_halo > 0 && ball_halo_mask && prev_ball_halo_rects) {
                for (int s = 0; s < 16; ++s) {
                    if (opaque_stamped[s] && ball_halo_desc[s].valid) {
                        prev_ball_halo_rects[s] = ball_halo_desc[s].rc;
                    }
                }
            }
            if (had_prev) {
                out_dirty_count = 0;
                for (int b = 0; b < 16; ++b) {
                    const BallStampRect& r = old_prev_rects[b];
                    if (r.x0 <= r.x1 && r.y0 <= r.y1) out_dirty_rects[out_dirty_count++] = r;
                }
                for (int b = 0; b < 16; ++b) {
                    const BallStampRect& r = prev_rects[b];
                    if (r.x0 <= r.x1 && r.y0 <= r.y1) out_dirty_rects[out_dirty_count++] = r;
                }
                out_have_dirty = (out_dirty_count > 0);
            }
            if (dis && had_prev && dis_dirty) {
                for (int s = 0; s < 16; ++s) dis_dirty->push(old_prev_rects[s]);
                for (int s = 0; s < 16; ++s) dis_dirty->push(prev_rects[s]);
            }
            if (do_wake && dis_dirty) {
                for (int b = 0; b < n_moving; ++b) {
                    dis_dirty->push({moving[b].sx0, moving[b].sx1, moving[b].sy0, moving[b].sy1});
                }
            }

            // Prepare incremental or full static_safe metadata + Phase 2 row list.
            bool phase2_all_rows = false;
            if (!do_static_safe) {
                scratch.safe_valid = false;
                scratch.reset_safe_dirty();
            } else {
                if (!safe_active) {
                    phase2_all_rows = true;
                    scratch.safe_valid = false;
                    scratch.reset_safe_dirty();
                } else {
                    safe_can_inc = scratch.safe_valid && !scratch.prev_safe_overflow &&
                                   scratch.prev_has_pen == has_pen &&
                                   scratch.prev_penumbra_clip == penumbra_clip &&
                                   scratch.prev_static_penumbra == svgf_static_penumbra &&
                                   (svgf_static_penumbra < 2 || scratch.prev_do_wake == do_wake) &&
                                   scratch.prev_w == w && scratch.prev_h == h &&
                                   (!has_pen || (scratch.prev_gx == pen_gx && scratch.prev_gy == pen_gy &&
                                                 scratch.prev_cpx == pen_cell_px));
                    if (has_pen) {
                        const size_t nc = static_cast<size_t>(pen_gx) * static_cast<size_t>(pen_gy);
                        if (scratch.cur_cell_unocc.size() != nc) scratch.cur_cell_unocc.resize(nc);
                        if (scratch.changed_cell.size() != nc) scratch.changed_cell.resize(nc);
                        if (scratch.changed_cell_row.size() != static_cast<size_t>(pen_gy))
                            scratch.changed_cell_row.resize(static_cast<size_t>(pen_gy));
                        const bool prev_blocker_valid = svgf_static_penumbra && has_prev_balls &&
                            scratch.has_prev_blocker_mask &&
                            scratch.prev_blocker_mask.size() == nc &&
                            scratch.blocker_w == w && scratch.blocker_h == h &&
                            scratch.blocker_gx == pen_gx && scratch.blocker_gy == pen_gy &&
                            scratch.blocker_cpx == pen_cell_px &&
                            scratch.blocker_penumbra_clip == penumbra_clip;
                        auto eval_cell_mode = [&](size_t ci) -> std::uint8_t {
                            const acg_scene_detail::PenumbraCell& pc = cur_penumbra[ci];
                            const std::uint8_t prev_bits = prev_penumbra_unocc[ci];
                            if (penumbra_clip && pc.edge_ball_clear != 0 && (prev_bits & 2u) != 0u) return 2u;
                            if (pc.valid_rect != 0 && pc.static_clear != 0 &&
                                (penumbra_clip || pc.clipped == 0) &&
                                pc.blocker_mask == 0 && pc.contact_mask == 0 &&
                                (prev_bits & 1u) != 0u) return 1u;
                            if (prev_blocker_valid &&
                                pc.valid_rect != 0 && pc.static_clear != 0 &&
                                ((svgf_static_penumbra >= 2 && penumbra_clip) || pc.clipped == 0) &&
                                pc.blocker_mask != 0u) {
                                if (svgf_static_penumbra >= 2 && do_wake) {
                                    // Under do_wake, Phase 2e clears exact moving-ball shadow pixels to 0u for
                                    // on-table opaque moving balls (excluding refractive glass balls), so cells
                                    // whose remaining blockers are unchanged and stationary stay clamp-free (mode 3).
                                    constexpr std::uint16_t kGlassMask =
                                        static_cast<std::uint16_t>(kGlassSlotMask);
                                    const std::uint16_t wake_mov = static_cast<std::uint16_t>(
                                        moving_ball_mask & wake_on_table_mask & ~kGlassMask);
                                    const std::uint16_t non_wake_mov = static_cast<std::uint16_t>(moving_ball_mask & ~wake_mov);
                                    const std::uint16_t sm = static_cast<std::uint16_t>(~wake_mov);
                                    const std::uint16_t cur_s = static_cast<std::uint16_t>(pc.blocker_mask & sm);
                                    const std::uint16_t prv_s = static_cast<std::uint16_t>(scratch.prev_blocker_mask[ci] & sm);
                                    if (cur_s != 0u && cur_s == prv_s && ((cur_s & non_wake_mov) == 0u)) return 3u;
                                } else if (pc.blocker_mask == scratch.prev_blocker_mask[ci] &&
                                           ((pc.blocker_mask & moving_ball_mask) == 0u)) {
                                    return 3u;
                                }
                            }
                            return 0u;
                        };
                        if (!safe_can_inc) {
                            for (size_t ci = 0; ci < nc; ++ci) {
                                scratch.cur_cell_unocc[ci] = eval_cell_mode(ci);
                            }
                        } else {
                            for (int cy = 0; cy < pen_gy; ++cy) {
                                const size_t crow = static_cast<size_t>(cy) * static_cast<size_t>(pen_gx);
                                std::uint8_t any = 0u;
                                for (int cx = 0; cx < pen_gx; ++cx) {
                                    const size_t ci = crow + static_cast<size_t>(cx);
                                    const std::uint8_t u = eval_cell_mode(ci);
                                    scratch.cur_cell_unocc[ci] = u;
                                    const std::uint8_t ch = static_cast<std::uint8_t>(u != scratch.prev_cell_unocc[ci]);
                                    scratch.changed_cell[ci] = ch;
                                    any |= ch;
                                }
                                scratch.changed_cell_row[static_cast<size_t>(cy)] = any;
                            }
                        }
                    }
                    if (!safe_can_inc) {
                        phase2_all_rows = true;
                    } else {
                        old_safe_cnt = scratch.prev_safe_rect_count;
                        for (int k = 0; k < old_safe_cnt; ++k) old_safe_rects[k] = scratch.prev_safe_rects[k];
                    }
                    scratch.reset_safe_dirty();
                    for (int b = 0; b < 16; ++b) {
                        const BallStampRect& pr = old_prev_rects[b];
                        const BallStampRect& cr = prev_rects[b];
                        const bool pv = (pr.x0 <= pr.x1 && pr.y0 <= pr.y1);
                        const bool cv = (cr.x0 <= cr.x1 && cr.y0 <= cr.y1);
                        if (!pv && !cv) continue;
                        if (!(std::isfinite(ball_dx[b]) && std::isfinite(ball_dy[b])) ||
                            std::fabs(ball_dx[b]) + std::fabs(ball_dy[b]) > 0.05f) {
                            const int ux0 = (pv && cv) ? std::min(pr.x0, cr.x0) : (pv ? pr.x0 : cr.x0);
                            const int ux1 = (pv && cv) ? std::max(pr.x1, cr.x1) : (pv ? pr.x1 : cr.x1);
                            const int uy0 = (pv && cv) ? std::min(pr.y0, cr.y0) : (pv ? pr.y0 : cr.y0);
                            const int uy1 = (pv && cv) ? std::max(pr.y1, cr.y1) : (pv ? pr.y1 : cr.y1);
                            const int b_dilate = acg_scene_detail::moving_ball_static_safe_dilate_px(b, stage, w, h);
                            const int sx0 = std::max(0, ux0 - b_dilate);
                            const int sx1 = std::min(w - 1, ux1 + b_dilate);
                            const int sy0 = std::max(0, uy0 - b_dilate);
                            const int sy1 = std::min(h - 1, uy1 + b_dilate);
                            if (sx0 <= sx1 && sy0 <= sy1) {
                                const BallStampRect dr{sx0, sx1, sy0, sy1};
                                cur_dil_rects[cur_dil_cnt] = dr;
                                cur_dil_full_clear[cur_dil_cnt] =
                                    (ball_glass_flag[b] || (((wake_on_table_mask >> b) & 1u) == 0u)) ? 1u : 0u;
                                constexpr int kOpaqueInnerDilate = 6;
                                cur_dil_inner[cur_dil_cnt] = {
                                    std::max(0, ux0 - kOpaqueInnerDilate), std::min(w - 1, ux1 + kOpaqueInnerDilate),
                                    std::max(0, uy0 - kOpaqueInnerDilate), std::min(h - 1, uy1 + kOpaqueInnerDilate)
                                };
                                ++cur_dil_cnt;
                                scratch.push_safe_dirty(dr);
                            }
                        } else {
                            if (pv) {
                                const BallStampRect r{std::max(0, pr.x0), std::min(w - 1, pr.x1),
                                                      std::max(0, pr.y0), std::min(h - 1, pr.y1)};
                                if (r.x0 <= r.x1 && r.y0 <= r.y1) {
                                    cur_scrub_rects[cur_scrub_cnt++] = r;
                                    scratch.push_safe_dirty(r);
                                }
                            }
                            if (cv) {
                                const BallStampRect r{std::max(0, cr.x0), std::min(w - 1, cr.x1),
                                                      std::max(0, cr.y0), std::min(h - 1, cr.y1)};
                                if (r.x0 <= r.x1 && r.y0 <= r.y1) {
                                    cur_scrub_rects[cur_scrub_cnt++] = r;
                                    scratch.push_safe_dirty(r);
                                }
                            }
                        }
                    }
                    if (svgf_static_penumbra && stage == 2 && ball_halo > 0 && ball_halo_mask) {
                        for (int s = 0; s < 16; ++s) {
                            if (opaque_stamped[s] && ball_halo_desc[s].valid) {
                                if (svgf_static_penumbra >= 2 && ((moving_ball_mask >> s) & 1u) == 0u) continue;
                                const BallStampRect& hr = ball_halo_desc[s].rc;
                                cur_halo_scrub_rects[cur_halo_scrub_cnt++] = hr;
                                scratch.push_safe_dirty(hr);
                            }
                        }
                    }
                    if (do_wake) {
                        for (int b = 0; b < n_moving; ++b) {
                            scratch.push_safe_dirty({moving[b].sx0, moving[b].sx1, moving[b].sy0, moving[b].sy1});
                        }
                    }
                }
            }

            // Per-row Phase 2 bit flags so each row skips untouched sub-steps cleanly.
            constexpr std::uint8_t kP2GlassHalo  = 1u << 0;
            constexpr std::uint8_t kP2BallHalo   = 1u << 1;
            constexpr std::uint8_t kP2Classify   = 1u << 2;
            constexpr std::uint8_t kP2SafeChg    = 1u << 3;
            constexpr std::uint8_t kP2SafeOld    = 1u << 4;
            constexpr std::uint8_t kP2SafeDil    = 1u << 5;
            constexpr std::uint8_t kP2SafeScrub  = 1u << 6;
            constexpr std::uint8_t kP2Wake       = 1u << 7;
            auto mark_rect_p2 = [&](const BallStampRect& rc, std::uint8_t bit) {
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) return;
                const int y0 = std::max(0, rc.y0), y1 = std::min(h - 1, rc.y1);
                for (int y = y0; y <= y1; ++y) rmask[y] |= bit;
            };
            if (stage == 2 && glass_halo > 0) {
                for (int k = 0; k < kGlassSlotCount; ++k) {
                    if (glass_stamped[k] && glass_halo_desc[k].valid) mark_rect_p2(glass_halo_desc[k].rc, kP2GlassHalo);
                }
            }
            if (stage == 2 && ball_halo > 0 && ball_halo_mask) {
                for (int s = 0; s < 16; ++s) {
                    if (opaque_stamped[s] && ball_halo_desc[s].valid) mark_rect_p2(ball_halo_desc[s].rc, kP2BallHalo);
                }
            }
            if (dis && had_prev) {
                for (int s = 0; s < 16; ++s) {
                    mark_rect_p2(old_prev_rects[s], kP2Classify);
                    mark_rect_p2(prev_rects[s], kP2Classify);
                }
            }
            if (safe_active) {
                if (safe_can_inc) {
                    if (has_pen) {
                        for (int cy = 0; cy < pen_gy; ++cy) {
                            if (!scratch.changed_cell_row[static_cast<size_t>(cy)]) continue;
                            const int y0 = cy * pen_cell_px;
                            const int y1 = std::min(h - 1, y0 + pen_cell_px - 1);
                            for (int y = y0; y <= y1; ++y) rmask[y] |= kP2SafeChg;
                        }
                    }
                    for (int k = 0; k < old_safe_cnt; ++k) mark_rect_p2(old_safe_rects[k], kP2SafeOld);
                }
                for (int k = 0; k < cur_dil_cnt; ++k) mark_rect_p2(cur_dil_rects[k], kP2SafeDil);
                for (int k = 0; k < cur_scrub_cnt; ++k) mark_rect_p2(cur_scrub_rects[k], kP2SafeScrub);
                for (int k = 0; k < cur_halo_scrub_cnt; ++k) mark_rect_p2(cur_halo_scrub_rects[k], kP2SafeScrub);
            }
            if (do_wake && n_moving > 0) {
                for (int b = 0; b < n_moving; ++b) {
                    for (int y = moving[b].sy0; y <= moving[b].sy1; ++y) rmask[y] |= kP2Wake;
                }
            }
            if (phase2_all_rows) {
                for (int y = 0; y < h; ++y) {
                    scratch.phase2_rows[static_cast<size_t>(y)] = y;
                    scratch.phase2_flags[static_cast<size_t>(y)] = rmask[y];
                    rmask[y] = 0u;
                }
                nphase2_rows = h;
            } else {
                for (int y = 0; y < h; ++y) {
                    const std::uint8_t m = rmask[y];
                    if (m) {
                        rmask[y] = 0u;
                        scratch.phase2_rows[static_cast<size_t>(nphase2_rows)] = y;
                        scratch.phase2_flags[static_cast<size_t>(nphase2_rows)] = m;
                        ++nphase2_rows;
                    }
                }
            }
        }

        // ---- Phase 2: Parallel per-row halos, classify, incremental NEON static_safe, shadow wake ----
        constexpr std::uint8_t kP2GlassHalo  = 1u << 0;
        constexpr std::uint8_t kP2BallHalo   = 1u << 1;
        constexpr std::uint8_t kP2Classify   = 1u << 2;
        constexpr std::uint8_t kP2SafeChg    = 1u << 3;
        constexpr std::uint8_t kP2SafeOld    = 1u << 4;
        constexpr std::uint8_t kP2SafeDil    = 1u << 5;
        constexpr std::uint8_t kP2SafeScrub  = 1u << 6;
        constexpr std::uint8_t kP2Wake       = 1u << 7;
        size_t l_uncover = 0, l_wake = 0;
        const std::uint8_t* const cur_unocc_ptr = has_pen ? scratch.cur_cell_unocc.data() : nullptr;
        const std::uint8_t* const chg_cell_ptr = has_pen ? scratch.changed_cell.data() : nullptr;
#if defined(_OPENMP) && !defined(__CUDACC__)
        #pragma omp for schedule(dynamic, 2) nowait
#endif
        for (int ri = 0; ri < nphase2_rows; ++ri) {
            const int y = scratch.phase2_rows[static_cast<size_t>(ri)];
            const std::uint8_t p2f = scratch.phase2_flags[static_cast<size_t>(ri)];
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);

            // 2a. Glass halo
            if (p2f & kP2GlassHalo) {
                for (int k = 0; k < kGlassSlotCount; ++k) {
                    if (!glass_stamped[k] || !glass_halo_desc[k].valid) continue;
                    const HaloDesc& hd = glass_halo_desc[k];
                    if (y < hd.rc.y0 || y > hd.rc.y1) continue;
                    const float dy = (y + 0.5f) - hd.cy_px;
                    const float dy2 = dy * dy;
                    if (dy2 > hd.r_halo2) continue;
                    for (int x = hd.rc.x0; x <= hd.rc.x1; ++x) {
                        const float dx = (x + 0.5f) - hd.cx_px;
                        if (dx * dx + dy2 <= hd.r_halo2) gbuf[row + static_cast<size_t>(x)].is_glass = 1u;
                    }
                }
            }

            // 2b. Ball halo
            if (p2f & kP2BallHalo) {
                for (int s = 0; s < 16; ++s) {
                    if (!opaque_stamped[s] || !ball_halo_desc[s].valid) continue;
                    const HaloDesc& hd = ball_halo_desc[s];
                    if (y < hd.rc.y0 || y > hd.rc.y1) continue;
                    const float dy = (y + 0.5f) - hd.cy_px;
                    const float dy2 = dy * dy;
                    if (dy2 > hd.r_halo2) continue;
                    for (int x = hd.rc.x0; x <= hd.rc.x1; ++x) {
                        const float dx = (x + 0.5f) - hd.cx_px;
                        if (dx * dx + dy2 <= hd.r_halo2) {
                            const acg_svgf::GBufferPixel& gp = gbuf[row + static_cast<size_t>(x)];
                            if (gp.mesh_id < 100 && !gp.is_glass) ball_halo_mask[row + static_cast<size_t>(x)] = 1u;
                        }
                    }
                }
            }

            // 2c. Disocclude classify (exact row slice of disocclude_classify_rects)
            if (p2f & kP2Classify) {
                auto classify_row_rect = [&](const BallStampRect& rc) {
                    if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) return;
                    for (int x = rc.x0; x <= rc.x1; ++x) {
                        const size_t px = row + static_cast<size_t>(x);
                        const std::uint8_t d = dis[px];
                        if (d & 0x40u) continue;
                        const int prev_slot = (d & 0x80u) ? static_cast<int>(d & 0x0Fu) : -1;
                        const acg_svgf::GBufferPixel& gp = gbuf[px];
                        const std::int16_t cur_mid = gp.mesh_id;
                        std::uint8_t res = 0u;
                        if (prev_slot >= 0 && cur_mid < 100) {
                            res = acg_svgf::kDisGeoUncover;
                            if (!gp.is_glass) ++l_uncover;
                        } else if (cur_mid >= 100 && (prev_slot < 0 || cur_mid != 100 + prev_slot)) {
                            res = acg_svgf::kDisGeoChange;
                        }
                        dis[px] = static_cast<std::uint8_t>(0x40u | res);
                    }
                };
                auto strip_row_rect = [&](const BallStampRect& rc) {
                    if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) return;
                    for (int x = rc.x0; x <= rc.x1; ++x) {
                        dis[row + static_cast<size_t>(x)] &= static_cast<std::uint8_t>(~0x40u);
                    }
                };
                if (!clear_dis) {
                    for (int s = 0; s < 16; ++s) strip_row_rect(old_prev_rects[s]);
                    for (int s = 0; s < 16; ++s) strip_row_rect(prev_rects[s]);
                }
                for (int s = 0; s < 16; ++s) classify_row_rect(old_prev_rects[s]);
                for (int s = 0; s < 16; ++s) classify_row_rect(prev_rects[s]);
                for (int s = 0; s < 16; ++s) strip_row_rect(old_prev_rects[s]);
                for (int s = 0; s < 16; ++s) strip_row_rect(prev_rects[s]);
            }

            // 2d. Static safe (incremental NEON in steady state, full NEON on cold/fallback frames)
            if (do_static_safe) {
                std::uint8_t* const dst = static_safe + row;
                if (!safe_active) {
                    std::memset(dst, 0, static_cast<size_t>(w));
                } else if (!safe_can_inc || (p2f & (kP2SafeChg | kP2SafeOld | kP2SafeDil | kP2SafeScrub))) {
                    const std::uint8_t* const src = base_safe + row;
                    const int cy = has_pen ? (y / pen_cell_px) : 0;
                    const bool cy_ok = has_pen && (cy >= 0 && cy < pen_gy);
                    const size_t cell_row = cy_ok ? (static_cast<size_t>(cy) * static_cast<size_t>(pen_gx)) : 0;
                    if (!safe_can_inc) {
                        if (has_pen) {
                            for (int cx = 0; cx < pen_gx; ++cx) {
                                const int x0 = cx * pen_cell_px;
                                if (x0 >= w) break;
                                const int x1 = (x0 + pen_cell_px < w) ? (x0 + pen_cell_px) : w;
                                const std::uint8_t mode = cy_ok ? cur_unocc_ptr[cell_row + static_cast<size_t>(cx)] : 0u;
                                fill_safe_span(dst, src, x0, x1, mode);
                            }
                        } else {
                            fill_safe_span(dst, src, 0, w, 0u);
                        }
                    } else {
                        if ((p2f & kP2SafeChg) && cy_ok) {
                            for (int cx = 0; cx < pen_gx; ++cx) {
                                const size_t ci = cell_row + static_cast<size_t>(cx);
                                if (!chg_cell_ptr[ci]) continue;
                                const int x0 = cx * pen_cell_px;
                                if (x0 >= w) break;
                                const int x1 = (x0 + pen_cell_px < w) ? (x0 + pen_cell_px) : w;
                                fill_safe_span(dst, src, x0, x1, cur_unocc_ptr[ci]);
                            }
                        }
                        if (p2f & kP2SafeOld) {
                            for (int k = 0; k < old_safe_cnt; ++k) {
                                const BallStampRect& rc = old_safe_rects[k];
                                if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                                const int rx0 = std::max(0, rc.x0), rx1 = std::min(w - 1, rc.x1);
                                if (has_pen) {
                                    const int cx0 = rx0 / pen_cell_px;
                                    const int cx1 = std::min(pen_gx - 1, rx1 / pen_cell_px);
                                    for (int cx = cx0; cx <= cx1; ++cx) {
                                        const int sx0 = std::max(rx0, cx * pen_cell_px);
                                        const int sx1 = std::min(rx1 + 1, std::min(w, (cx + 1) * pen_cell_px));
                                        const std::uint8_t mode = cy_ok ? cur_unocc_ptr[cell_row + static_cast<size_t>(cx)] : 0u;
                                        fill_safe_span(dst, src, sx0, sx1, mode);
                                    }
                                } else {
                                    fill_safe_span(dst, src, rx0, rx1 + 1, 0u);
                                }
                            }
                        }
                    }
                    if (p2f & kP2SafeDil) {
                        for (int k = 0; k < cur_dil_cnt; ++k) {
                            const BallStampRect& rc = cur_dil_rects[k];
                            if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                            if (svgf_static_penumbra >= 2 && do_wake && !cur_dil_full_clear[k]) {
                                // Opaque moving ball with exact pixel-level Phase-2e shadow wake:
                                // clear full static_safe inside inner 6px contact ring, downgrade unoccluded Felt
                                // 1u->2u in outer 6..36px ring (keeps L0+L1 active against glossy-bounce fireflies
                                // and disables amortization skip while preserving clamp-free EMA), and keep
                                // CushionCloth/Timber/static-penumbra 2u intact so curved cushions keep tight L0
                                // variance scaling and L1 skip without over-blur bias.
                                const BallStampRect& irc = cur_dil_inner[k];
                                const bool y_in = (y >= irc.y0 && y <= irc.y1);
                                for (int x = rc.x0; x <= rc.x1; ++x) {
                                    if (y_in && x >= irc.x0 && x <= irc.x1) {
                                        dst[x] = 0u;
                                    } else if (gbuf[row + static_cast<size_t>(x)].mesh_id == 0 && dst[x] == 1u) {
                                        dst[x] = 2u;
                                    }
                                }
                            } else {
                                std::memset(dst + rc.x0, 0, static_cast<size_t>(rc.x1 - rc.x0 + 1));
                            }
                        }
                    }
                    if (p2f & kP2SafeScrub) {
                        for (int k = 0; k < cur_scrub_cnt; ++k) {
                            const BallStampRect& rc = cur_scrub_rects[k];
                            if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                            for (int x = rc.x0; x <= rc.x1; ++x) {
                                const size_t i = row + static_cast<size_t>(x);
                                const acg_svgf::GBufferPixel& gb = gbuf[i];
                                if (gb.mesh_id < 0 || gb.mesh_id >= 100 || gb.is_glass ||
                                    prev_mesh_id[i] != gb.mesh_id ||
                                    (svgf_static_penumbra && dis && dis[i] != 0u && dst[x] == 2u)) {
                                    dst[x] = 0u;
                                }
                            }
                        }
                        if (svgf_static_penumbra && ball_halo_mask) {
                            for (int k = 0; k < cur_halo_scrub_cnt; ++k) {
                                const BallStampRect& rc = cur_halo_scrub_rects[k];
                                if (y < rc.y0 || y > rc.y1 || rc.x0 > rc.x1) continue;
                                for (int x = rc.x0; x <= rc.x1; ++x) {
                                    if (ball_halo_mask[row + static_cast<size_t>(x)] != 0u && dst[x] == 2u) {
                                        dst[x] = 0u;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 2e. Moving-ball shadow wake
            if (p2f & kP2Wake) {
                const float qz = ((float(y) + 0.5f - half_h) * footprint - camera_sin * R) * inv_cos;
                const float uz_pt = pz_pt - qz;
                for (int b = 0; b < n_moving; ++b) {
                    const CpuMovingBallWake& mb = moving[b];
                    if (y < mb.sy0 || y > mb.sy1) continue;
                    const bool pz_in = (qz >= mb.paz0 && qz <= mb.paz1);
                    const bool cz_in = (qz >= mb.caz0 && qz <= mb.caz1);
                    if (!pz_in && !cz_in && !mb.need_fill) continue;
                    const float mzp = mb.cpz - qz, mzc = mb.ccz - qz;
                    for (int x = mb.sx0; x <= mb.sx1; ++x) {
                        const size_t i = row + static_cast<size_t>(x);
                        if (gbuf[i].mesh_id != 0) continue;
                        const float qx = (float(x) + 0.5f - half_w) * footprint;
                        acg_svgf::AreaShadowStatus sp{}, sc{};
                        if (pz_in && qx >= mb.pax0 && qx <= mb.pax1)
                            sp = acg_svgf::eval_area_shadow_rect(qx, qz, mb.cpx, mb.cpz, R, lx0, lx1, lz0, lz1, L_area);
                        if (cz_in && qx >= mb.cax0 && qx <= mb.cax1)
                            sc = acg_svgf::eval_area_shadow_rect(qx, qz, mb.ccx, mb.ccz, R, lx0, lx1, lz0, lz1, L_area);
                        const bool wake_area = (sp.out || sc.out) && !(sp.umb && sc.umb);
                        bool wake_fill = false;
                        bool fill_prev = false;
                        if (mb.need_fill && !occluded_by_lamp_fast({qx, eps, qz}, point_light_position)) {
                            const float ux_pt = px_pt - qx;
                            const float mxp = mb.cpx - qx, mxc = mb.ccx - qx;
                            fill_prev = acg_svgf::eval_shadow_quad(mxp, mzp, ux_pt, uz_pt, R, L_pt,
                                                                   mxp * mxp + mzp * mzp - R * R) >= 0.f;
                            const bool fill_curr = acg_svgf::eval_shadow_quad(mxc, mzc, ux_pt, uz_pt, R, L_pt,
                                                                              mxc * mxc + mzc * mzc - R * R) >= 0.f;
                            wake_fill = (fill_prev != fill_curr);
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
                                const float qnp = acg_svgf::eval_area_shadow_nearest_q(qx, qz, mb.cpx, mb.cpz, R, lx0, lx1, lz0, lz1, L_area);
                                const float qnc = acg_svgf::eval_area_shadow_nearest_q(qx, qz, mb.ccx, mb.ccz, R, lx0, lx1, lz0, lz1, L_area);
                                bits |= (qnc < qnp) ? acg_svgf::kDisLighten : acg_svgf::kDisDarken;
                            }
                        }
                        if (wake_fill) {
                            bits |= acg_svgf::kDisWakeFill;
                            bits |= fill_prev ? acg_svgf::kDisLighten : acg_svgf::kDisDarken;
                        }
                        const std::uint8_t prev_d = dis[i];
                        if ((prev_d & (acg_svgf::kDisGeoUncover | acg_svgf::kDisWakeMask)) == 0u && !gbuf[i].is_glass) {
                            ++l_wake;
                        }
                        dis[i] = static_cast<std::uint8_t>(prev_d | bits);
                        if (do_static_safe && static_safe) static_safe[i] = 0u;
                    }
                }
                if constexpr (edge_light_gain > 0.f) {
                    l_wake += eval_edge_light_wake_row(
                        y, qz, row, w, h, footprint, inv_fp, half_w, moving, n_moving,
                        gbuf, dis, do_static_safe ? static_safe : nullptr);
                }
            }
        }
        if (l_uncover) g_uncover_cnt.fetch_add(l_uncover, std::memory_order_relaxed);
        if (l_wake)    g_wake_cnt.fetch_add(l_wake, std::memory_order_relaxed);
    }

    has_prev_rects = true;
    out_uncover_count = g_uncover_cnt.load(std::memory_order_relaxed);
    out_wake_count = g_wake_cnt.load(std::memory_order_relaxed);
    if (do_static_safe && has_pen && svgf_static_penumbra) {
        const size_t nc = static_cast<size_t>(pen_gx) * static_cast<size_t>(pen_gy);
        if (scratch.prev_blocker_mask.size() != nc) scratch.prev_blocker_mask.resize(nc);
        for (size_t ci = 0; ci < nc; ++ci) {
            scratch.prev_blocker_mask[ci] = cur_penumbra[ci].blocker_mask;
        }
        scratch.has_prev_blocker_mask = true;
        scratch.blocker_w = w; scratch.blocker_h = h;
        scratch.blocker_gx = pen_gx; scratch.blocker_gy = pen_gy; scratch.blocker_cpx = pen_cell_px;
        scratch.blocker_penumbra_clip = penumbra_clip;
    } else {
        scratch.has_prev_blocker_mask = false;
    }
    if (do_static_safe && safe_active) {
        if (has_pen) scratch.prev_cell_unocc.swap(scratch.cur_cell_unocc);
        scratch.safe_valid = true;
        scratch.prev_has_pen = has_pen;
        scratch.prev_penumbra_clip = penumbra_clip;
        scratch.prev_static_penumbra = svgf_static_penumbra;
        scratch.prev_do_wake = do_wake;
        scratch.prev_w = w; scratch.prev_h = h;
        scratch.prev_gx = pen_gx; scratch.prev_gy = pen_gy; scratch.prev_cpx = pen_cell_px;
    }
}
#endif
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::strcmp(argv[1], "--print-build-info") == 0) {
#ifdef __CUDACC__
        const char* const build_backend = "cuda";
#  ifdef ACG_CUDA_ARCH_STR
        const char* const cuda_arch = ACG_CUDA_ARCH_STR;
#  else
        const char* const cuda_arch = "cuda";
#  endif
#  ifdef ACG_CUDA_MIN_BLOCKS
        constexpr int cuda_min_blocks = ACG_CUDA_MIN_BLOCKS;
        constexpr int cuda_pass1_min_blocks = ACG_CUDA_PASS1_MIN_BLOCKS;
        constexpr int cuda_hot_block = ACG_CUDA_HOT_BLOCK_THREADS;
        constexpr int cuda_hot_min_blocks = ACG_CUDA_HOT_MIN_BLOCKS;
        constexpr int cuda_glass_block = ACG_CUDA_GLASS_BLOCK_THREADS;
        constexpr int cuda_glass_min_blocks = ACG_CUDA_GLASS_MIN_BLOCKS;
        constexpr int cuda_raw_min_blocks = ACG_CUDA_RAW_MIN_BLOCKS;
#  else
        constexpr int cuda_min_blocks = 0;
        constexpr int cuda_pass1_min_blocks = 0;
        constexpr int cuda_hot_block = 0;
        constexpr int cuda_hot_min_blocks = 0;
        constexpr int cuda_glass_block = 0;
        constexpr int cuda_glass_min_blocks = 0;
        constexpr int cuda_raw_min_blocks = 0;
#  endif
#  if defined(ACG_CUDA_FAST_MATH) && ACG_CUDA_FAST_MATH
        constexpr bool fast_math = true;
#  else
        constexpr bool fast_math = false;
#  endif
#else
        const char* const build_backend = "cpu";
        const char* const cuda_arch = "cpu";
        constexpr int cuda_min_blocks = 0;
        constexpr int cuda_pass1_min_blocks = 0;
        constexpr int cuda_hot_block = 0;
        constexpr int cuda_hot_min_blocks = 0;
        constexpr int cuda_glass_block = 0;
        constexpr int cuda_glass_min_blocks = 0;
        constexpr int cuda_raw_min_blocks = 0;
#  ifdef __FAST_MATH__
        constexpr bool fast_math = true;
#  else
        constexpr bool fast_math = false;
#  endif
#endif
#if defined(_OPENMP)
        const bool has_openmp = true;
#else
        const bool has_openmp = false;
#endif
#ifdef ACG_GIT_SHA
        const char* const build_git_sha = ACG_GIT_SHA;
#else
        const char* const build_git_sha = "unknown";
#endif
#if defined(ACG_GIT_DIRTY) && ACG_GIT_DIRTY
        constexpr bool build_git_dirty = true;
#else
        constexpr bool build_git_dirty = false;
#endif
        const bool is_lhf_scene =
            (acg_scene_detail::ball_radius_scale != 1.0f) ||
            (acg_scene_detail::kGlassSlotCount != 2) ||
            (acg_scene_detail::edge_light_gain > 0.f) ||
            (acg_scene_detail::main_light_gain != 1.0f) ||
            (acg_scene_detail::felt_background_gain != 1.0f);
        const char* const table_mode =
            (acg_scene_detail::ball_radius_scale == 1.0f) ? "pocketed" : "box";
        std::cout << "{\"backend\":\"" << build_backend << "\""
                  << ",\"openmp\":" << (has_openmp ? "true" : "false")
                  << ",\"cuda_arch\":\"" << cuda_arch << "\""
                  << ",\"cuda_min_blocks\":" << cuda_min_blocks
                  << ",\"cuda_pass1_min_blocks\":" << cuda_pass1_min_blocks
                  << ",\"cuda_hot_block\":" << cuda_hot_block
                  << ",\"cuda_hot_min_blocks\":" << cuda_hot_min_blocks
                  << ",\"cuda_glass_block\":" << cuda_glass_block
                  << ",\"cuda_glass_min_blocks\":" << cuda_glass_min_blocks
                  << ",\"cuda_raw_min_blocks\":" << cuda_raw_min_blocks
                  << ",\"fast_math\":" << (fast_math ? "true" : "false")
                  << ",\"git_sha\":\"" << build_git_sha << "\""
                  << ",\"git_dirty\":" << (build_git_dirty ? "true" : "false")
                  << ",\"scene\":\"" << (is_lhf_scene ? "lhf" : "canonical") << "\""
                  << ",\"table_mode\":\"" << table_mode << "\""
                  << std::fixed << std::setprecision(7)
                  << ",\"ball_radius_m\":" << acg_scene_detail::radius
                  << ",\"nominal_radius_m\":" << acg_scene_detail::nominal_radius
                  << std::setprecision(4)
                  << ",\"ball_scale\":" << acg_scene_detail::ball_radius_scale
                  << ",\"glass_slots\":[";
        for (int k = 0; k < acg_scene_detail::kGlassSlotCount; ++k) {
            if (k > 0) std::cout << ',';
            std::cout << acg_scene_detail::glass_slot_at(k);
        }
        std::cout << "],\"main_light_gain\":" << acg_scene_detail::main_light_gain
                  << ",\"edge_light_gain\":" << acg_scene_detail::edge_light_gain
                  << ",\"felt_bg_gain\":" << acg_scene_detail::felt_background_gain
                  << ",\"glass_core_slot\":" << acg_scene_detail::glass_core_light_slot
                  << ",\"glass_core_gain\":" << acg_scene_detail::glass_core_light_gain
                  << ",\"pbr_final\":" << (acg_scene_detail::pbr_final_enabled ? "true" : "false")
                  << ",\"phys_edge_lights\":" << (acg_scene_detail::phys_edge_lights_enabled ? "true" : "false")
                  << ",\"felt_micro_weave\":" << (acg_scene_detail::felt_micro_weave_enabled ? "true" : "false")
                  << ",\"has_quats\":true"
                  << "}\n";
        return 0;
    }
    const bool live_pipe_mode = (argc == 5 && std::strcmp(argv[1], "--live-pipe") == 0);
    if (live_pipe_mode) {
        // Avoid double-copying 2.76-6.22 MB RGB frames through glibc's default 4-8 KB stdout buffer.
        (void)std::setvbuf(stdout, nullptr, _IONBF, 0);
    }
    if (!live_pipe_mode && (argc < 8 || argc > 71)) {
        std::cerr << "Usage: " << argv[0] << " stage(0..2) width height spp output.ppm time snapshot.txt [shutter_snapshot.txt ...]\n"
                  << "       " << argv[0] << " --live-pipe width height spp\n"
                  << "       " << argv[0] << " --print-build-info\n";
        return 2;
    }
    const int imax = std::numeric_limits<int>::max();
    const int stage = live_pipe_mode ? 2 : integer(argv[1], 0, 2, "stage");
    const int w = integer(argv[2], 1, imax, "width"), h = integer(argv[3], 1, imax, "height");
    const float footprint=acg_scene_detail::camera_pixel_width(w,h);
    const int base_spp = integer(argv[4], 1, imax, "spp");
    int spp = base_spp;
    const float time = live_pipe_mode ? 0.f : scene_time(argv[6]);
    const char* seed_env=std::getenv("ACG_SAMPLE_SEED");
    const u32 sample_seed=seed_env?static_cast<u32>(integer(seed_env,0,imax,"sample seed")):base_seed;
    const bool sequence_mode=!live_pipe_mode && argc==8 && std::strcmp(argv[5],"--sequence")==0;
    const char* timing=std::getenv("ACG_TIMING_ONLY");
    const bool timing_only=live_pipe_mode || (timing && std::strcmp(timing,"1")==0);
    bool cuda_timing=false;
    if(const char* ct=std::getenv("ACG_CUDA_TIMING"))
        cuda_timing=integer(ct,0,1,"CUDA timing breakdown")!=0;
#ifndef __CUDACC__
    (void)cuda_timing;
#endif
    const auto frames=sequence_mode?sequence::read_manifest(argv[7]):std::vector<sequence::Frame>{};
    float balls[64 * 32];
    const unsigned poses=(live_pipe_mode || sequence_mode)?1u:static_cast<unsigned>(argc-7);
    Sampling sampling;
    if(const char* mi=std::getenv("ACG_MOTION_INTERP"))
        sampling.motion_interp=integer(mi,0,1,"continuous shutter motion interpolation")!=0;
    int cuda_sample_split=0;
    if(const char* css=std::getenv("ACG_CUDA_SAMPLE_SPLIT"))
        cuda_sample_split=integer(css,0,1,"CUDA sample-split two-pass path tracing");
    int split_stats=0;
    if(const char* s=std::getenv("ACG_SPLIT_STATS"))
        split_stats=integer(s,0,1,"sample-split queue usage and overflow telemetry");
#ifndef __CUDACC__
    (void)cuda_sample_split;
    (void)split_stats;
#endif
    if(const char* s=std::getenv("ACG_LOCAL_SPP")) sampling.local_spp=integer(s,spp,imax,"ball-neighborhood spp");
    if(const char* s=std::getenv("ACG_LOCAL_CORE_SPP")) {
        if(!sampling.local_spp) throw std::runtime_error("ACG_LOCAL_CORE_SPP requires ACG_LOCAL_SPP");
        const int core=integer(s,sampling.local_spp,imax,"ball-neighborhood core spp");
        if(core>sampling.local_spp) sampling.local_core_spp=core;
    }
    if(const char* s=std::getenv("ACG_GLASS_SPP")) {
        if(stage!=2 || poses!=1)
            throw std::runtime_error("ACG_GLASS_SPP requires single-pose stage 2");
        sampling.glass_spp=integer(s,spp,imax,"glass-neighborhood spp");
    }
    if(const char* s=std::getenv("ACG_GLASS_HALO_SPP")) {
#ifndef ACG_TIGHT_GLASS_FOOTPRINT
        (void)s;
        throw std::runtime_error("ACG_GLASS_HALO_SPP requires a build with ACG_TIGHT_GLASS_FOOTPRINT");
#else
        if(!sampling.glass_spp) throw std::runtime_error("ACG_GLASS_HALO_SPP requires ACG_GLASS_SPP");
        sampling.glass_halo_spp=integer(s,spp,sampling.glass_spp,"glass outer-ring spp");
#endif
    }
    if(const char* s=std::getenv("ACG_BACKGROUND_SPP")) {
        if(stage!=2) throw std::runtime_error("ACG_BACKGROUND_SPP requires stage 2");
        sampling.background_spp=integer(s,1,spp,"background spp");
    }
    if(const char* s=std::getenv("ACG_RAIL_SPP")) {
        if(stage!=2) throw std::runtime_error("ACG_RAIL_SPP requires stage 2");
        sampling.rail_spp=integer(s,spp,imax,"rail-band spp");
    }
    if(const char* s=std::getenv("ACG_FAR_RAIL_SPP")) {
        if(!sampling.rail_spp)
            throw std::runtime_error("ACG_FAR_RAIL_SPP requires ACG_RAIL_SPP");
        const int far=integer(s,sampling.rail_spp,imax,"far rail spp");
        if(far>sampling.rail_spp) sampling.far_rail_spp=far;
    }
    if(const char* s=std::getenv("ACG_FAR_RAIL_FILTER")) {
        sampling.far_rail_filter=integer(s,0,1,"far rail filter")!=0;
        if(sampling.far_rail_filter && (stage!=2 || poses!=1 || !sampling.far_rail_spp))
            throw std::runtime_error("ACG_FAR_RAIL_FILTER requires single-pose stage 2 with ACG_FAR_RAIL_SPP");
    }
    if(const char* s=std::getenv("ACG_RANDOM_LIGHT")) sampling.random_light=integer(s,0,1,"random first light")!=0;
    if(const char* s=std::getenv("ACG_PRIMARY_SOBOL")) sampling.primary_sobol=integer(s,0,1,"primary Sobol")!=0;
    if(sampling.primary_sobol && (stage!=2 || poses!=1 || sampling.random_light || std::getenv("ACG_FELT_CACHE")))
        throw std::runtime_error("ACG_PRIMARY_SOBOL requires single-pose stage 2, low-discrepancy light and no felt cache");
    if(const char* s=std::getenv("ACG_LOCAL_SOBOL")) sampling.local_sobol=integer(s,0,1,"local Sobol")!=0;
    if(const char* s=std::getenv("ACG_RAIL_SOBOL")) sampling.rail_sobol=integer(s,0,1,"rail Sobol")!=0;
    if(sampling.rail_sobol && (stage!=2 || poses!=1 || sampling.random_light))
        throw std::runtime_error("ACG_RAIL_SOBOL requires single-pose stage 2 and low-discrepancy light");
    if(sampling.local_sobol && !sampling.local_spp)
        throw std::runtime_error("ACG_LOCAL_SOBOL requires ACG_LOCAL_SPP");
    if(sampling.random_light && sampling.local_sobol)
        throw std::runtime_error("ACG_LOCAL_SOBOL and ACG_RANDOM_LIGHT are mutually exclusive");
    if(sampling.local_spp && (stage!=2 || poses!=1))
        throw std::runtime_error("The ball-neighborhood sampler requires single-pose stage 2");
    if(const char* s=std::getenv("ACG_BED_SPP")) {
        if(stage!=2 || poses!=1 || sampling.random_light || std::getenv("ACG_FELT_CACHE"))
            throw std::runtime_error("ACG_BED_SPP requires single-pose stage 2 with low-discrepancy light and no felt cache");
        sampling.bed_spp=integer(s,1,spp,"table-bed Sobol spp");
    }
    int filter_preview=0;
    if(const char* s=std::getenv("ACG_FELT_PREVIEW_FILTER")) {
        filter_preview=integer(s,0,7,"felt preview filter");
        if(filter_preview && (sampling.bed_spp!=4 || w<felt_min_width || h<felt_min_height ||
                              w>felt_max_dimension || h>felt_max_dimension))
            throw std::runtime_error("ACG_FELT_PREVIEW_FILTER requires ACG_BED_SPP=4, width 308..8192 and height 173..8192");
        if(filter_preview>=4) {
            sampling.felt_preview_odd_spp=1;
            sampling.felt_preview_even_spp=2;
            sampling.felt_preview_sparse=filter_preview>=5;
            if(filter_preview>=6) {
                // One nanometre covers float rounding at the inclusive 5 mm cutoff.
                constexpr float ramp_limit=.005f+1.e-9f;
                const bool wide=filter_preview==7 && 2*footprint<=ramp_limit;
                sampling.felt_preview_feather=wide?2:1;
            }
        } else if(filter_preview>=2) sampling.felt_preview_even_spp=5-filter_preview;
    }
    acg_scene_detail::AnalyticMode analytic_mode=analytic_shadow?
        acg_scene_detail::AnalyticMode::All:acg_scene_detail::AnalyticMode::Off;
    if(const char* am=std::getenv("ACG_ANALYTIC_MODE")) {
        if(std::strcmp(am,"off")==0) analytic_mode=acg_scene_detail::AnalyticMode::Off;
        else if(std::strcmp(am,"all")==0) analytic_mode=acg_scene_detail::AnalyticMode::All;
        else if(std::strcmp(am,"penumbra")==0) analytic_mode=acg_scene_detail::AnalyticMode::Penumbra;
        else if(std::strcmp(am,"hybrid")==0) analytic_mode=acg_scene_detail::AnalyticMode::Hybrid;
        else throw std::runtime_error("ACG_ANALYTIC_MODE must be off, all, penumbra or hybrid");
    }
    int penumbra_cell_px=8;
    if(const char* pg=std::getenv("ACG_PENUMBRA_GRID")) {
        if(analytic_mode==acg_scene_detail::AnalyticMode::Off)
            throw std::runtime_error("ACG_PENUMBRA_GRID requires ACG_ANALYTIC_MODE!=off");
        penumbra_cell_px=integer(pg,2,64,"penumbra grid cell size");
    }
    bool penumbra_clip=false;
    if(const char* pc=std::getenv("ACG_PENUMBRA_CLIP")) {
        penumbra_clip=integer(pc,0,1,"penumbra clipped felt interior certification")!=0;
        if(penumbra_clip && (stage!=2 || poses!=1))
            throw std::runtime_error("ACG_PENUMBRA_CLIP requires single-pose stage 2");
    }
    const bool log_penumbra_grid=stage==2 && poses==1 && analytic_mode!=acg_scene_detail::AnalyticMode::Off;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
    const bool use_penumbra_grid=stage==2 && poses==1 &&
        (analytic_mode!=acg_scene_detail::AnalyticMode::Off ||
         (w>=64 && h>=64 && !std::getenv("ACG_FELT_CACHE") && !std::getenv("ACG_TEMPORAL_SHADOW_WINDOW")));
#else
    const bool use_penumbra_grid=log_penumbra_grid;
#endif
    if((analytic_mode==acg_scene_detail::AnalyticMode::Penumbra ||
        analytic_mode==acg_scene_detail::AnalyticMode::Hybrid) && (stage!=2 || poses!=1))
        throw std::runtime_error("ACG_ANALYTIC_MODE=penumbra|hybrid requires single-pose stage 2");
    sampling.penumbra.mode=analytic_mode;
    sampling.penumbra.cell_px=penumbra_cell_px;
    acg_adaptive::Mode adaptive_mode=acg_adaptive::Mode::Off;
    if(const char* am=std::getenv("ACG_ADAPTIVE_MODE")) {
        if(std::strcmp(am,"off")==0) adaptive_mode=acg_adaptive::Mode::Off;
        else if(std::strcmp(am,"luminance")==0) adaptive_mode=acg_adaptive::Mode::Luminance;
        else if(std::strcmp(am,"variance")==0) adaptive_mode=acg_adaptive::Mode::Variance;
        else throw std::runtime_error("ACG_ADAPTIVE_MODE must be off, luminance or variance");
    }
    int adaptive_pilot_spp=2;
    int adaptive_tile_px=16;
    const char* adaptive_dump=std::getenv("ACG_ADAPTIVE_DUMP");
    if(const char* ps=std::getenv("ACG_ADAPTIVE_PILOT_SPP")) {
        if(adaptive_mode==acg_adaptive::Mode::Off)
            throw std::runtime_error("ACG_ADAPTIVE_PILOT_SPP requires ACG_ADAPTIVE_MODE=luminance|variance");
        adaptive_pilot_spp=integer(ps,2,imax,"adaptive pilot spp");
    }
    if(const char* ts=std::getenv("ACG_ADAPTIVE_TILE")) {
        if(adaptive_mode==acg_adaptive::Mode::Off)
            throw std::runtime_error("ACG_ADAPTIVE_TILE requires ACG_ADAPTIVE_MODE=luminance|variance");
        adaptive_tile_px=integer(ts,4,64,"adaptive tile size");
    }
    if(adaptive_mode!=acg_adaptive::Mode::Off) {
        if(stage!=2 || poses!=1)
            throw std::runtime_error("ACG_ADAPTIVE_MODE requires single-pose stage 2");
        if(spp<=adaptive_pilot_spp)
            throw std::runtime_error("ACG_ADAPTIVE_MODE requires spp > ACG_ADAPTIVE_PILOT_SPP");
        if(sampling.local_spp || sampling.background_spp || sampling.glass_spp || sampling.bed_spp ||
           sampling.rail_spp || sampling.rail_sobol || filter_preview || std::getenv("ACG_FELT_CACHE"))
            throw std::runtime_error("ACG_ADAPTIVE_MODE cannot be combined with static region budgets, rail Sobol, or felt cache");
    }
    const int adaptive_tx=(w+adaptive_tile_px-1)/adaptive_tile_px;
    const int adaptive_ty=(h+adaptive_tile_px-1)/adaptive_tile_px;
    sampling.adaptive_tile_px=adaptive_tile_px;
    sampling.adaptive_tx=adaptive_tx;
    int temporal_window=1;
    bool temporal_batch=false;
    bool temporal_seed_rotate=false;
    if(const char* tw=std::getenv("ACG_TEMPORAL_SHADOW_WINDOW"))
        temporal_window=integer(tw,1,256,"temporal shadow reuse window");
    if(const char* tb=std::getenv("ACG_TEMPORAL_SHADOW_BATCH"))
        temporal_batch=integer(tb,0,1,"temporal shadow batch mode")!=0;
    if(const char* tr=std::getenv("ACG_TEMPORAL_SEED_ROTATE"))
        temporal_seed_rotate=integer(tr,0,1,"temporal seed rotation")!=0;
    if(temporal_batch && temporal_window<=1)
        throw std::runtime_error("ACG_TEMPORAL_SHADOW_BATCH requires ACG_TEMPORAL_SHADOW_WINDOW > 1");
    if(temporal_window>1) {
        if(stage!=2 || poses!=1 || std::getenv("ACG_FELT_CACHE"))
            throw std::runtime_error("ACG_TEMPORAL_SHADOW_WINDOW requires single-pose stage 2 and no felt cache");
        if(sampling.local_sobol || sampling.glass_spp || sampling.bed_spp || filter_preview ||
           (sampling.rail_sobol && sampling.local_spp))
            throw std::runtime_error("ACG_TEMPORAL_SHADOW_WINDOW cannot be combined with pose-dependent Sobol switching");
    }
    const int temporal_cached_spp=temporal_window>1?std::min(spp,32):0;
    const size_t temporal_pixel_stride=static_cast<size_t>(temporal_cached_spp);
    constexpr int temporal_cell_px=8;
    int svgf_mode=0;
    int svgf_levels=4;
    int svgf_kernel=5;
    int svgf_fp16=0;
    int svgf_separable=0;
    int svgf_step_base=2;
    int svgf_static_cap=0;
    int svgf_static_penumbra=0;
    float svgf_static_alpha_min=0.05f;
    int svgf_glass_temporal=0;
    int svgf_ball_temporal=0;
    int svgf_ball_reproj=0;
    int svgf_adaptive_levels=0;
    int svgf_direct_split=0;
    int svgf_spec_demod=0;
    int svgf_wake_ff=0;
    int rt_adaptive=0;
    int rt_amortize=0;
    int rt_disocclude=0;
    int rt_wake_spp=0;
    int rt_glass_spp=0;
    int rt_glass_halo=0;
    int rt_ball_spp=0;
    int rt_ball_halo=0;
    int rt_static_ball_spp=0;
    int rt_ball_adapt=0;
    if(const char* sv=std::getenv("ACG_SVGF"))
        svgf_mode=integer(sv,0,2,"SVGF denoising mode");
    if(const char* sl=std::getenv("ACG_SVGF_LEVELS")) {
        if(!svgf_mode) throw std::runtime_error("ACG_SVGF_LEVELS requires ACG_SVGF=1|2");
        svgf_levels=integer(sl,0,5,"SVGF a-trous levels");
    }
    if(const char* sk=std::getenv("ACG_SVGF_KERNEL")) {
        if(!svgf_mode) throw std::runtime_error("ACG_SVGF_KERNEL requires ACG_SVGF=1|2");
        svgf_kernel=integer(sk,3,5,"SVGF a-trous kernel size");
        if(svgf_kernel!=3 && svgf_kernel!=5)
            throw std::runtime_error("ACG_SVGF_KERNEL must be 3 or 5");
    }
    if(const char* sf=std::getenv("ACG_SVGF_FP16")) {
        if(!svgf_mode) throw std::runtime_error("ACG_SVGF_FP16 requires ACG_SVGF=1|2");
        svgf_fp16=integer(sf,0,1,"SVGF FP16 a-trous buffers");
    }
    bool svgf_separable_set=false;
    if(const char* ss=std::getenv("ACG_SVGF_SEPARABLE")) {
        if(!svgf_mode) throw std::runtime_error("ACG_SVGF_SEPARABLE requires ACG_SVGF=1|2");
        svgf_separable=integer(ss,0,1,"SVGF separable a-trous mode");
        svgf_separable_set=true;
    }
    if(const char* sb=std::getenv("ACG_SVGF_STEP_BASE")) {
        if(!svgf_mode) throw std::runtime_error("ACG_SVGF_STEP_BASE requires ACG_SVGF=1|2");
        svgf_step_base=integer(sb,2,3,"SVGF a-trous step base");
    }
    if(const char* sc=std::getenv("ACG_SVGF_STATIC_CAP")) {
        svgf_static_cap=integer(sc,0,1,"SVGF static clamp bypass");
        if(svgf_static_cap && svgf_mode!=2)
            throw std::runtime_error("ACG_SVGF_STATIC_CAP requires ACG_SVGF=2");
    }
    if(const char* sp=std::getenv("ACG_SVGF_STATIC_PENUMBRA")) {
        svgf_static_penumbra=integer(sp,0,5,"SVGF static penumbra clamp bypass");
        if(svgf_static_penumbra && (svgf_mode!=2 || !svgf_static_cap))
            throw std::runtime_error("ACG_SVGF_STATIC_PENUMBRA requires ACG_SVGF=2 and ACG_SVGF_STATIC_CAP=1");
    }
    if(const char* sam=std::getenv("ACG_SVGF_STATIC_ALPHA_MIN")) {
        if(!svgf_static_cap)
            throw std::runtime_error("ACG_SVGF_STATIC_ALPHA_MIN requires ACG_SVGF_STATIC_CAP=1");
        svgf_static_alpha_min=nonnegative_float(sam,"SVGF static alpha floor");
        if(svgf_static_alpha_min<0.005f || svgf_static_alpha_min>0.20f)
            throw std::runtime_error("ACG_SVGF_STATIC_ALPHA_MIN must be in [0.005, 0.20]");
    }
    if(const char* gt=std::getenv("ACG_SVGF_GLASS_TEMPORAL")) {
        svgf_glass_temporal=integer(gt,0,1,"SVGF glass temporal accumulation");
        if(svgf_glass_temporal && svgf_mode!=2)
            throw std::runtime_error("ACG_SVGF_GLASS_TEMPORAL requires ACG_SVGF=2");
    }
    if(const char* bt=std::getenv("ACG_SVGF_BALL_TEMPORAL")) {
        svgf_ball_temporal=integer(bt,0,1,"SVGF opaque ball temporal accumulation");
        if(svgf_ball_temporal && svgf_mode!=2)
            throw std::runtime_error("ACG_SVGF_BALL_TEMPORAL requires ACG_SVGF=2");
    }
    if(const char* br=std::getenv("ACG_SVGF_BALL_REPROJ")) {
        svgf_ball_reproj=integer(br,0,9,"SVGF moving ball/glass temporal reprojection");
        if(svgf_ball_reproj && (svgf_mode!=2 || (!svgf_ball_temporal && !svgf_glass_temporal)))
            throw std::runtime_error("ACG_SVGF_BALL_REPROJ requires ACG_SVGF=2 and ACG_SVGF_BALL_TEMPORAL=1 or ACG_SVGF_GLASS_TEMPORAL=1");
    }
    if(const char* al=std::getenv("ACG_SVGF_ADAPTIVE_LEVELS")) {
        svgf_adaptive_levels=integer(al,0,6,"SVGF adaptive a-trous level bypass");
        if(svgf_adaptive_levels && !svgf_mode)
            throw std::runtime_error("ACG_SVGF_ADAPTIVE_LEVELS requires ACG_SVGF=1|2");
    }
    if(const char* ds=std::getenv("ACG_SVGF_DIRECT_SPLIT")) {
        svgf_direct_split=integer(ds,0,7,"SVGF direct/indirect split");
        if(svgf_direct_split && !svgf_mode)
            throw std::runtime_error("ACG_SVGF_DIRECT_SPLIT requires ACG_SVGF=1|2");
    }
    if(const char* sd=std::getenv("ACG_SVGF_SPEC_DEMOD")) {
        svgf_spec_demod=integer(sd,0,2,"SVGF specular-safe static G-buffer demodulation");
        if(svgf_spec_demod && !svgf_mode)
            throw std::runtime_error("ACG_SVGF_SPEC_DEMOD requires ACG_SVGF=1|2");
    }
    int svgf_ball_rim_guard = 0;
    int svgf_op_ff = 0;
    int svgf_ball_qreproj = 0;
    int ball_micro_tight = 0;
    [[maybe_unused]] float neyman_kpcn_var = 0.f;
#ifdef __CUDACC__
    int kpcn_guard = static_cast<int>(
        acg_kpcn::kKpcn2GuardGeom | acg_kpcn::kKpcn2GuardCrossScene |
        acg_kpcn::kKpcn2GuardSymSig | acg_kpcn::kKpcn2GuardRimBidir |
        acg_kpcn::kKpcn2GuardChroma);
#else
    [[maybe_unused]] int kpcn_guard = 59;
#endif
    [[maybe_unused]] int svgf_short_hist_guard = 0;
    [[maybe_unused]] int neyman_amort_align = 0;
    [[maybe_unused]] int ball_rr_start = 0;
    if(const char* wf=std::getenv("ACG_SVGF_WAKE_FF")) {
        svgf_wake_ff=integer(wf,0,1,"SVGF Felt wake firefly & variance clamp");
        if(svgf_wake_ff && !svgf_mode)
            throw std::runtime_error("ACG_SVGF_WAKE_FF requires ACG_SVGF=1|2");
    }
    if(const char* s=std::getenv("ACG_SVGF_BALL_RIM_GUARD")) {
        svgf_ball_rim_guard=integer(s,0,1,"SVGF ball-adjacent Felt rim firefly guard & g_halo clamp");
    }
    if(const char* s=std::getenv("ACG_SVGF_OP_FF")) {
        svgf_op_ff=integer(s,0,1,"SVGF decoupled opaque-ball 3x3 firefly clamp");
    }
    if(const char* s=std::getenv("ACG_SVGF_BALL_QREPROJ")) {
        svgf_ball_qreproj=integer(s,0,1,"SVGF rolling dielectric albedo-mismatch & quaternion reprojection");
    }
    if(const char* s=std::getenv("ACG_BALL_MICRO_TIGHT")) {
        ball_micro_tight=integer(s,0,1,"tighten medium-rough conductor micro-filter scale");
    }
    if(const char* s=std::getenv("ACG_NEYMAN_KPCN_VAR")) {
        neyman_kpcn_var=nonnegative_float(s,"Neyman post-KPCN2 variance feedback weight");
        if(neyman_kpcn_var > 1.0f)
            throw std::runtime_error("ACG_NEYMAN_KPCN_VAR must be in [0.0, 1.0]");
    }
    if(const char* s=std::getenv("ACG_KPCN_GUARD")) {
        kpcn_guard=integer(s,0,63,"KPCN2 guard bitmask (1=geom/rim, 2=cross-scene/noDS, 4=write-var, 8=sym-sig, 16=rim-bidir, 32=chroma)");
    }
    if(const char* s=std::getenv("ACG_SVGF_SHORT_HIST_GUARD")) {
        svgf_short_hist_guard=integer(s,0,1,"SVGF Pass-3 variance-only short_hist on Felt with 4-cardinal ball-silhouette isolation");
    }
    if(const char* s=std::getenv("ACG_BALL_RR_START")) {
        ball_rr_start=integer(s,0,3,"opaque ball RR start depth override (0=legacy max(base,1), 1..3=fixed depth)");
    }
    if(const char* s=std::getenv("ACG_NEYMAN_AMORT_ALIGN")) {
        neyman_amort_align=integer(s,0,1,"align Neyman warp-tiles with amortized Pass-1 grid");
    }
    if(const char* rta=std::getenv("ACG_RT_ADAPTIVE")) {
        rt_adaptive=integer(rta,0,3,"real-time G-buffer adaptive mode");
        if(rt_adaptive) {
            if(!svgf_mode) throw std::runtime_error("ACG_RT_ADAPTIVE requires ACG_SVGF=1|2");
            if(adaptive_mode!=acg_adaptive::Mode::Off || temporal_window>1 ||
               sampling.local_spp || sampling.background_spp || sampling.rail_sobol ||
               sampling.glass_spp || sampling.bed_spp || sampling.rail_spp ||
               sampling.felt_preview_feather)
                throw std::runtime_error("ACG_RT_ADAPTIVE cannot be combined with pilot adaptive, temporal shadow, or per-region SPP overrides");
        }
    }
    if(const char* rtam=std::getenv("ACG_RT_AMORTIZE")) {
        rt_amortize=integer(rtam,0,5,"real-time amortized static sampling");
        if(rt_amortize && (!rt_adaptive || !svgf_static_cap))
            throw std::runtime_error("ACG_RT_AMORTIZE requires ACG_RT_ADAPTIVE=1..3 and ACG_SVGF_STATIC_CAP=1");
    }
    if(const char* rtd=std::getenv("ACG_RT_DISOCCLUDE")) {
        rt_disocclude=integer(rtd,0,2,"real-time disocclusion and shadow-wake mode");
        if(rt_disocclude) {
            if(!svgf_mode) throw std::runtime_error("ACG_RT_DISOCCLUDE requires ACG_SVGF=1|2");
            if(adaptive_mode!=acg_adaptive::Mode::Off || temporal_window>1 ||
               sampling.local_spp || sampling.background_spp || sampling.rail_sobol ||
               sampling.glass_spp || sampling.bed_spp || sampling.rail_spp ||
               sampling.felt_preview_feather)
                throw std::runtime_error("ACG_RT_DISOCCLUDE cannot be combined with pilot adaptive, temporal shadow, or per-region SPP overrides");
        }
    }
    if(const char* rtws=std::getenv("ACG_RT_WAKE_SPP")) {
        rt_wake_spp=integer(rtws,0,16,"real-time shadow-wake spp override");
        if(rt_wake_spp>0 && rt_disocclude!=2)
            throw std::runtime_error("ACG_RT_WAKE_SPP requires ACG_RT_DISOCCLUDE=2");
    }
    if(const char* rtgs=std::getenv("ACG_RT_GLASS_SPP")) {
        if(!rt_adaptive) throw std::runtime_error("ACG_RT_GLASS_SPP requires ACG_RT_ADAPTIVE=1..3");
        rt_glass_spp=integer(rtgs,0,256,"real-time glass spp");
    } else if(rt_adaptive) {
        rt_glass_spp=16;
    }
    if(const char* rtgh=std::getenv("ACG_RT_GLASS_HALO")) {
        if(!rt_adaptive) throw std::runtime_error("ACG_RT_GLASS_HALO requires ACG_RT_ADAPTIVE=1..3");
        const int parsed=integer(rtgh,0,2,"real-time glass halo pixels");
        if(parsed>0 && rt_glass_spp<=0)
            throw std::runtime_error("ACG_RT_GLASS_HALO requires ACG_RT_GLASS_SPP > 0");
        rt_glass_halo=parsed;
    }
    if(const char* rtbs=std::getenv("ACG_RT_BALL_SPP")) {
        if(!rt_adaptive) throw std::runtime_error("ACG_RT_BALL_SPP requires ACG_RT_ADAPTIVE=1..3");
        rt_ball_spp=integer(rtbs,0,64,"real-time opaque ball spp");
    }
    if(const char* rtbh=std::getenv("ACG_RT_BALL_HALO")) {
        if(!rt_adaptive) throw std::runtime_error("ACG_RT_BALL_HALO requires ACG_RT_ADAPTIVE=1..3");
        const int parsed=integer(rtbh,0,2,"real-time opaque ball halo pixels");
        if(parsed>0 && rt_ball_spp<=0)
            throw std::runtime_error("ACG_RT_BALL_HALO requires ACG_RT_BALL_SPP > 0");
        rt_ball_halo=parsed;
    }
    if(const char* rtsbs=std::getenv("ACG_RT_STATIC_BALL_SPP")) {
        rt_static_ball_spp=integer(rtsbs,0,16,"real-time stationary opaque ball spp");
        if(rt_static_ball_spp && (!rt_adaptive || rt_ball_spp<=0 || !svgf_ball_temporal))
            throw std::runtime_error("ACG_RT_STATIC_BALL_SPP requires ACG_RT_ADAPTIVE=1..3, ACG_RT_BALL_SPP > 0, and ACG_SVGF_BALL_TEMPORAL=1");
        if(rt_static_ball_spp && rt_static_ball_spp>rt_ball_spp)
            throw std::runtime_error("ACG_RT_STATIC_BALL_SPP cannot exceed ACG_RT_BALL_SPP");
    }
    if(const char* rtba=std::getenv("ACG_RT_BALL_ADAPT")) {
        rt_ball_adapt=integer(rtba,0,4,"real-time velocity-adaptive ball/glass spp reallocation");
        if(rt_ball_adapt && (!rt_adaptive || svgf_mode!=2 || (rt_ball_spp<=0 && rt_glass_spp<=0) ||
                             (!svgf_ball_temporal && !svgf_glass_temporal)))
            throw std::runtime_error("ACG_RT_BALL_ADAPT requires ACG_RT_ADAPTIVE=1..3, ACG_SVGF=2, ACG_RT_BALL_SPP or ACG_RT_GLASS_SPP > 0, and ACG_SVGF_BALL_TEMPORAL=1 or ACG_SVGF_GLASS_TEMPORAL=1");
    }
    if(svgf_mode) {
        if(stage!=2 || poses!=1 || filter_preview || sampling.far_rail_filter || std::getenv("ACG_FELT_CACHE"))
            throw std::runtime_error("ACG_SVGF requires single-pose stage 2 without preview/rail filters or felt cache");
    }
    int cuda_svgf=0;
    if(const char* csv=std::getenv("ACG_CUDA_SVGF")) {
        cuda_svgf=integer(csv,0,1,"CUDA GPU-resident SVGF");
    }
#ifdef __CUDACC__
    else if(live_pipe_mode && svgf_mode) {
        // In --live-pipe mode on CUDA binaries, auto-enable GPU-resident SVGF & sample split
        // when unset so live_server.py works identically on CPU and CUDA builds.
        cuda_svgf = 1;
        if (!std::getenv("ACG_CUDA_SAMPLE_SPLIT") && stage == 2 && poses == 1 &&
            !std::getenv("ACG_FELT_CACHE") && w <= 65535 && h <= 65535 && spp <= 65535) {
            cuda_sample_split = 1;
        }
    }
#endif
    if(cuda_svgf) {
#ifndef __CUDACC__
        throw std::runtime_error("ACG_CUDA_SVGF requires CUDA");
#else
        if(!svgf_mode)
            throw std::runtime_error("ACG_CUDA_SVGF requires ACG_SVGF=1|2");
        if(rt_ball_adapt > 4 || svgf_ball_reproj > 9 || svgf_adaptive_levels > 6 || svgf_direct_split > 7 || svgf_static_penumbra > 5)
            throw std::runtime_error("ACG_CUDA_SVGF does not support requested out-of-range SVGF feature levels");
        if(rt_disocclude && svgf_mode!=2)
            throw std::runtime_error("ACG_RT_DISOCCLUDE on CUDA requires ACG_SVGF=2 and ACG_CUDA_SVGF=1");
        if(svgf_separable_set && svgf_separable==0)
            throw std::runtime_error("ACG_CUDA_SVGF=1 only supports separable a-trous (omit ACG_SVGF_SEPARABLE or set ACG_SVGF_SEPARABLE=1)");
#endif
    }
#ifdef __CUDACC__
    if(rt_disocclude && !cuda_svgf)
        throw std::runtime_error("ACG_RT_DISOCCLUDE on CUDA requires ACG_CUDA_SVGF=1 and ACG_SVGF=2");
    if(rt_ball_adapt && !cuda_svgf)
        throw std::runtime_error("ACG_RT_BALL_ADAPT on CUDA requires ACG_CUDA_SVGF=1");
    if(rt_amortize && !cuda_svgf)
        throw std::runtime_error("ACG_RT_AMORTIZE on CUDA requires ACG_CUDA_SVGF=1");
    if(svgf_direct_split && !cuda_svgf)
        throw std::runtime_error("ACG_SVGF_DIRECT_SPLIT on CUDA requires ACG_CUDA_SVGF=1");
#endif
#ifndef __CUDACC__
    (void)cuda_svgf;
    (void)svgf_separable_set;
#endif
    if(const char* rr=std::getenv("ACG_RR_START"))
        sampling.path_control.rr_start=static_cast<std::int8_t>(integer(rr,0,3,"Russian roulette start depth"));
    if(const char* rrm=std::getenv("ACG_RR_MODE"))
        sampling.path_control.rr_mode=static_cast<std::uint8_t>(integer(rrm,0,6,"Russian roulette mode"));
    if(const char* inee=std::getenv("ACG_INDIRECT_NEE")) {
        sampling.path_control.indirect_nee=static_cast<std::int8_t>(integer(inee,0,2,"indirect NEE mode"));
        if(sampling.path_control.indirect_nee && stage!=2)
            throw std::runtime_error("ACG_INDIRECT_NEE requires stage 2");
    }
    if(const char* pnee=std::getenv("ACG_PRIMARY_NEE")) {
        sampling.path_control.primary_nee=static_cast<std::int8_t>(integer(pnee,0,2,"primary NEE mode"));
        if(sampling.path_control.primary_nee && stage!=2)
            throw std::runtime_error("ACG_PRIMARY_NEE requires stage 2");
    }
    if(const char* gsplit=std::getenv("ACG_GLASS_SPLIT")) {
        sampling.path_control.glass_split=static_cast<std::int8_t>(integer(gsplit,0,5,"glass Fresnel split mode"));
        if(sampling.path_control.glass_split && stage!=2)
            throw std::runtime_error("ACG_GLASS_SPLIT requires stage 2");
#ifdef ACG_NO_REFRACTION
        if(sampling.path_control.glass_split)
            throw std::runtime_error("ACG_GLASS_SPLIT requires refraction");
#endif
    }
    int caustics_enabled = 0;
    int caustic_photons = 262144;
    int caustic_secondary = 0;
    int owen_sobol = 0;
    int ball_inee = 0;
    if (const char* cm = std::getenv("ACG_CAUSTICS")) {
        caustics_enabled = integer(cm, 0, 1, "planar refractive caustic photon map");
        if (caustics_enabled) {
#ifndef __CUDACC__
            throw std::runtime_error("ACG_CAUSTICS requires CUDA");
#elif defined(ACG_NO_REFRACTION)
            throw std::runtime_error("ACG_CAUSTICS requires refraction");
#else
            if (stage != 2 || poses != 1)
                throw std::runtime_error("ACG_CAUSTICS requires single-pose stage 2");
            if (svgf_mode && !cuda_svgf)
                throw std::runtime_error("ACG_CAUSTICS with ACG_SVGF requires ACG_CUDA_SVGF=1");
#endif
            sampling.path_control.caustic_suppress = 1u;
        }
    }
    if (const char* cp = std::getenv("ACG_CAUSTIC_PHOTONS")) {
        caustic_photons = integer(cp, 1024, 4194304, "caustic photon count");
    }
    if (const char* cs = std::getenv("ACG_CAUSTIC_SECONDARY")) {
        caustic_secondary = integer(cs, 0, 3, "secondary Felt caustic lookup, metallic & outer-Fresnel caustics");
        if (caustic_secondary && !caustics_enabled)
            throw std::runtime_error("ACG_CAUSTIC_SECONDARY requires ACG_CAUSTICS=1");
    }
    if (const char* os = std::getenv("ACG_OWEN_SOBOL")) {
        owen_sobol = integer(os, 0, 1, "Burley Owen-Sobol depth-2 glass & LED stratification");
    }
    if (const char* bi = std::getenv("ACG_BALL_INEE")) {
        ball_inee = integer(bi, 0, 1, "keep indirect_nee on glass/ball hot passes");
    }
    if (const char* ebpn = std::getenv("ACG_EDGE_BOUNCE_PN")) {
        sampling.path_control.edge_bounce_pn = static_cast<std::uint8_t>(
            integer(ebpn, 0, 1, "all-bounce normal-weighted physical LED NEE") & 1);
    }
    int wavefront_mode = 0;
    int wf_timing = 0;
    if (const char* wfm = std::getenv("ACG_WAVEFRONT")) {
        wavefront_mode = integer(wfm, 0, 1, "CUDA multi-stage wavefront path tracer");
        if (wavefront_mode) {
#ifndef __CUDACC__
            throw std::runtime_error("ACG_WAVEFRONT requires CUDA");
#endif
        }
    }
    if (const char* wft = std::getenv("ACG_WF_TIMING")) {
        wf_timing = integer(wft, 0, 1, "wavefront per-stage CUDA event timing");
    }
#ifndef __CUDACC__
    (void)wavefront_mode;
    (void)wf_timing;
#endif
    int led_direct_mode = 0;
    if (const char* ldm = std::getenv("ACG_LED_DIRECT_MODE")) {
        led_direct_mode = integer(ldm, 0, 2, "decoupled depth-0 4-LED direct engine");
        if (led_direct_mode) {
#ifndef __CUDACC__
            throw std::runtime_error("ACG_LED_DIRECT_MODE requires CUDA");
#else
            if (stage != 2 || poses != 1)
                throw std::runtime_error("ACG_LED_DIRECT_MODE requires single-pose stage 2");
            if (!acg_scene_detail::phys_edge_lights_enabled) {
                std::cerr << "note: ACG_LED_DIRECT_MODE ignored because physical edge LEDs are disabled in this build\n";
                led_direct_mode = 0;
            } else if (led_direct_mode == 2) {
                std::cerr << "note: ACG_LED_DIRECT_MODE=2 (experimental ReSTIR DI) has known dynamic temporal mismatch under motion; use mode=1 (S1) for real-time rendering\n";
            }
#endif
        }
    }
    int led_seam_relax = 0;
    int led_bake_mis = 1;
    int led_dof_bake = 0;
    if (const char* lsr = std::getenv("ACG_LED_SEAM_RELAX")) {
        led_seam_relax = integer(lsr, 0, 1, "LED-Direct static seam relaxation");
        if (led_seam_relax) {
            if (!acg_scene_detail::phys_edge_lights_enabled) {
                led_seam_relax = 0;
            } else if (!led_direct_mode) {
                throw std::runtime_error("ACG_LED_SEAM_RELAX requires ACG_LED_DIRECT_MODE=1|2");
            }
        }
    }
    if (const char* lbm = std::getenv("ACG_LED_BAKE_MIS")) {
        led_bake_mis = integer(lbm, 0, 1, "LED-Direct 2x2 AA + 32x4 + GGX MIS static bake");
    }
    if (const char* ldb = std::getenv("ACG_LED_DOF_BAKE")) {
        led_dof_bake = integer(ldb, 0, 32, "LED-Direct 4D thin-lens DoF static bake samples (0=legacy 2x2 pinhole, 2..32=DoF)");
        if (led_dof_bake == 1)
            throw std::runtime_error("ACG_LED_DOF_BAKE must be 0 (legacy 2x2 pinhole) or 2..32");
    }
    int neyman_enabled = 0;
    float neyman_budget = -1.f;
    if (const char* ny = std::getenv("ACG_NEYMAN")) {
        neyman_enabled = integer(ny, 0, 1, "display-space variance-guided Neyman sample reallocation");
        if (neyman_enabled) {
#ifndef __CUDACC__
            throw std::runtime_error("ACG_NEYMAN requires CUDA");
#else
            if (!cuda_svgf || !cuda_sample_split)
                throw std::runtime_error("ACG_NEYMAN requires ACG_CUDA_SVGF=1 and ACG_CUDA_SAMPLE_SPLIT=1");
#endif
        }
    }
    if (const char* nyb = std::getenv("ACG_NEYMAN_BUDGET")) {
        neyman_budget = nonnegative_float(nyb, "Neyman target static sample budget ratio");
        if (neyman_budget < 0.35f || neyman_budget > 2.5f)
            throw std::runtime_error("ACG_NEYMAN_BUDGET must be in [0.35, 2.5]");
    }
    int walr_enabled = 0;
    int walr_led = 1;
    int ball_ridge = -1;
    int kpcn_enabled = 0;
    int kpcn_dump_pre = 0;
    const char* kpcn_dump_dir = std::getenv("ACG_KPCN_DUMP_DIR");
    if (const char* kds = std::getenv("ACG_KPCN_DUMP_STAGE")) {
        if (std::strcmp(kds, "pre") == 0) kpcn_dump_pre = 1;
        else if (std::strcmp(kds, "post") == 0) kpcn_dump_pre = 0;
        else throw std::runtime_error("ACG_KPCN_DUMP_STAGE must be 'pre' or 'post'");
    }
    if (const char* s = std::getenv("ACG_WALR")) {
        walr_enabled = integer(s, 0, 1, "WALR-Lite edge-aware local linear ridge denoiser");
        if (walr_enabled) {
#ifndef __CUDACC__
            throw std::runtime_error("ACG_WALR requires CUDA");
#else
            if (!cuda_svgf) throw std::runtime_error("ACG_WALR requires ACG_CUDA_SVGF=1 and ACG_SVGF=1|2");
#endif
        }
    }
    if (const char* s = std::getenv("ACG_WALR_LED")) {
        walr_led = integer(s, 0, 1, "WALR-Lite 4-bar LED irradiance regression feature");
    }
    if (const char* s = std::getenv("ACG_BALL_RIDGE")) {
        ball_ridge = integer(s, 0, 1, "opaque-ball R-tangent ridge micro-filter");
        if (ball_ridge) {
#ifndef __CUDACC__
            throw std::runtime_error("ACG_BALL_RIDGE requires CUDA");
#else
            if (!cuda_svgf) throw std::runtime_error("ACG_BALL_RIDGE requires ACG_CUDA_SVGF=1 and ACG_SVGF=1|2");
#endif
        }
    } else {
        ball_ridge = walr_enabled;
    }
    if (const char* s = std::getenv("ACG_KPCN")) {
        kpcn_enabled = integer(s, 0, 2, "Hopper sm_90 TensorCore KPCN (1=post-SVGF V1, 2=pre-SVGF V2)");
        if (kpcn_enabled) {
#ifndef __CUDACC__
            throw std::runtime_error("ACG_KPCN requires CUDA");
#else
            if (!cuda_svgf) throw std::runtime_error("ACG_KPCN requires ACG_CUDA_SVGF=1 and ACG_SVGF=1|2");
#endif
        }
    }
    acg_scene_detail::host_sec_caustic = {nullptr, caustic_secondary, owen_sobol};
#ifndef __CUDACC__
    (void)caustic_photons;
    (void)caustic_secondary;
    (void)ball_inee;
    (void)led_direct_mode;
    (void)led_seam_relax;
    (void)led_bake_mis;
    (void)led_dof_bake;
    (void)neyman_enabled;
    (void)neyman_amort_align;
    (void)neyman_budget;
    (void)walr_enabled;
    (void)walr_led;
    (void)ball_ridge;
    (void)kpcn_enabled;
    (void)kpcn_dump_pre;
    (void)kpcn_dump_dir;
#endif
    if(const char* astr=std::getenv("ACG_AREA_STRATIFY")) {
        sampling.path_control.area_stratify=static_cast<std::int8_t>(integer(astr,0,1,"area-light stratified antithetic pairing"));
        if(sampling.path_control.area_stratify && stage!=2)
            throw std::runtime_error("ACG_AREA_STRATIFY requires stage 2");
    }
    if(const char* fnee=std::getenv("ACG_FLUX_NEE")) {
        sampling.path_control.flux_nee=static_cast<std::uint8_t>(integer(fnee,0,1,"flux-proportional NEE light selection") & 1);
        if(sampling.path_control.flux_nee && stage!=2)
            throw std::runtime_error("ACG_FLUX_NEE requires stage 2");
    }
    if(const char* uas=std::getenv("ACG_UNOCC_AREA_SPP")) {
        const int v=integer(uas,0,4,"unoccluded area-light samples");
        if(v!=0 && v!=2 && v!=4)
            throw std::runtime_error("ACG_UNOCC_AREA_SPP must be 0, 2, or 4");
        if(v && stage!=2)
            throw std::runtime_error("ACG_UNOCC_AREA_SPP requires stage 2");
        sampling.path_control.unocc_area_spp=static_cast<std::int8_t>(v);
    }
    if(const char* utim=std::getenv("ACG_UNOCC_TIMBER")) {
        const int v=integer(utim,0,6,"unoccluded Timber rail-top area-light mode");
        if(v && stage!=2)
            throw std::runtime_error("ACG_UNOCC_TIMBER requires stage 2");
        sampling.path_control.unocc_timber=static_cast<std::uint8_t>(v & 7);
    }
    if(const char* ucush=std::getenv("ACG_UNOCC_CUSHION")) {
        const int v=integer(ucush,0,2,"unoccluded CushionCloth area-light mode");
        if(v && stage!=2)
            throw std::runtime_error("ACG_UNOCC_CUSHION requires stage 2");
        sampling.path_control.unocc_cushion=static_cast<std::uint8_t>(v & 3);
    }
    if(const char* aacv=std::getenv("ACG_ANALYTIC_AREA_CV")) {
        const int v=integer(aacv,0,2,"analytic Stokes area-light control variate");
        if(v && stage!=2)
            throw std::runtime_error("ACG_ANALYTIC_AREA_CV requires stage 2");
        sampling.path_control.analytic_area_cv=static_cast<std::uint8_t>(v & 3);
    }
    if(const char* uflr=std::getenv("ACG_UNOCC_FLOOR")) {
        const int v=integer(uflr,0,2,"certified Floor umbra/clipped area-light mode");
        if(v && stage!=2)
            throw std::runtime_error("ACG_UNOCC_FLOOR requires stage 2");
        sampling.path_control.unocc_floor=static_cast<std::uint8_t>(v & 3);
    }
    if(const char* icv=std::getenv("ACG_INDIRECT_CV")) {
        const int v=integer(icv,0,2,"static-room indirect radiance control variate");
#ifdef __CUDACC__
        if(v) throw std::runtime_error("ACG_INDIRECT_CV is currently CPU-only");
#endif
        if(v && stage!=2)
            throw std::runtime_error("ACG_INDIRECT_CV requires stage 2");
        sampling.path_control.indirect_cv=static_cast<std::uint8_t>(v & 3);
    }
    if(const char* flu=std::getenv("ACG_FLOOR_LED_UMBRA")) {
        const int v=integer(flu,0,1,"floor LED umbra analytical skip");
        sampling.path_control.floor_led_umbra=static_cast<std::uint8_t>(v & 1);
    }
    if(const char* anstr=std::getenv("ACG_ANALYTIC_STRATIFY")) {
        const int v=integer(anstr,0,1,"analytic area-light z-slice stratification");
        if(v && stage!=2)
            throw std::runtime_error("ACG_ANALYTIC_STRATIFY requires stage 2");
        sampling.path_control.analytic_stratify=static_cast<std::uint8_t>(v);
    }
    if(const char* st=std::getenv("ACG_STBN")) {
        sampling.stbn=static_cast<std::uint8_t>(integer(st,0,1,"spatiotemporal blue-noise dithering"));
        if(sampling.stbn && (sampling.random_light || std::getenv("ACG_FELT_CACHE")))
            throw std::runtime_error("ACG_STBN cannot be combined with ACG_RANDOM_LIGHT or ACG_FELT_CACHE");
    }
    if(const char* bst=std::getenv("ACG_BOUNCE_STBN")) {
        const int v=integer(bst,0,1,"bounce-1 spatiotemporal blue-noise QMC");
        if(v && stage!=2)
            throw std::runtime_error("ACG_BOUNCE_STBN requires stage 2");
        if(v && !sampling.stbn)
            throw std::runtime_error("ACG_BOUNCE_STBN requires ACG_STBN=1");
        sampling.path_control.bounce_stbn=static_cast<std::uint8_t>(v);
    }
    sampling.stbn_seed=mix_bits(sample_seed);
    const char* felt_setting=std::getenv("ACG_FELT_CACHE");
    const char* felt_local=std::getenv("ACG_FELT_LOCAL_SPP");
    if(felt_local && !felt_setting) throw std::runtime_error("ACG_FELT_LOCAL_SPP requires ACG_FELT_CACHE");
#ifndef __CUDACC__
    if(felt_setting) throw std::runtime_error("ACG_FELT_CACHE requires CUDA");
#else
    const int requested_anchors=felt_setting?integer(felt_setting,1,imax,"felt anchor spp"):0;
    const int felt_spp=felt_local?integer(felt_local,1,spp,"local felt spp"):std::max(1,spp/2);
    if(requested_anchors && (stage!=2 || poses!=1 || w>8192 || h>8192 ||
                             analytic_mode!=acg_scene_detail::AnalyticMode::Off ||
                             std::getenv("ACG_INTERPOLATE")))
        throw std::runtime_error("ACG_FELT_CACHE requires single-pose stage 2, dimensions <=8192 and no shadow cache");
    const int anchor_spp=acg_scene_detail::overhead_slate_clear && !acg_scene_detail::surface_relief_enabled?
                         requested_anchors:0;
    if(requested_anchors && !anchor_spp)
        std::cerr << "Felt pyramid disabled: it requires a certified slate and flat shading normals.\n";
    if(caustics_enabled && anchor_spp != 0)
        throw std::runtime_error("ACG_CAUSTICS cannot be combined with ACG_FELT_CACHE");
    if(cuda_sample_split && (!cuda_svgf || poses != 1 || stage != 2 || anchor_spp != 0 ||
                             w > 65535 || h > 65535 || spp > 65535))
        throw std::runtime_error("ACG_CUDA_SAMPLE_SPLIT=1 requires ACG_CUDA_SVGF=1, single-pose stage 2 without felt pyramid, and w,h,spp <= 65535");
    if(cuda_sample_split && (sampling.local_spp || sampling.background_spp || sampling.glass_spp ||
                             sampling.bed_spp || sampling.rail_spp || sampling.rail_sobol ||
                             filter_preview || adaptive_mode != acg_adaptive::Mode::Off ||
                             temporal_window > 1)) {
        std::cerr << "note: disabling ACG_CUDA_SAMPLE_SPLIT because legacy offline sampling/filter/temporal flags are enabled\n";
        cuda_sample_split = 0;
    }
#endif
    const char* query=std::getenv("ACG_BVH");
    const bool refit=query && std::strcmp(query,"refit")==0;
    const bool auto_bvh=query && std::strcmp(query,"auto")==0;
    const bool use_tree=refit || auto_bvh || (query && std::strcmp(query,"rebuild")==0);
    if(query && !use_tree && std::strcmp(query,"scan")!=0)
        throw std::runtime_error("ACG_BVH must be scan, rebuild, refit or auto");
    float bvh_overlap_threshold=0.30f;
    if(const char* thresh=std::getenv("ACG_BVH_OVERLAP_THRESHOLD")) {
        if(!auto_bvh)
            throw std::runtime_error("ACG_BVH_OVERLAP_THRESHOLD requires ACG_BVH=auto");
        bvh_overlap_threshold=nonnegative_float(thresh,"bvh overlap threshold");
    }
    bool bvh_sah=false;
    if(const char* sah_env=std::getenv("ACG_BVH_SAH")) {
        bvh_sah=integer(sah_env,0,1,"BVH SAH builder")!=0;
        if(bvh_sah && !use_tree)
            throw std::runtime_error("ACG_BVH_SAH requires ACG_BVH=rebuild, refit, or auto");
    }
#ifndef __CUDACC__
    acg_extras::ExtrasConfig extras_cfg{};
    if(const char* s=std::getenv("ACG_CAMERA_VIEW")) extras_cfg.camera_view=integer(s,0,6,"camera view preset");
    if(const char* s=std::getenv("ACG_DOF_PINHOLE")) extras_cfg.dof_pinhole=integer(s,0,1,"perspective pinhole")!=0;
    if(const char* s=std::getenv("ACG_DOF_APERTURE")) {
        extras_cfg.dof_aperture=nonnegative_float(s,"perspective DoF aperture");
        if(extras_cfg.dof_aperture>0.15f) throw std::runtime_error("ACG_DOF_APERTURE must be <= 0.15 m");
    }
    if(const char* s=std::getenv("ACG_EXTRAS_NO_AA")) extras_cfg.no_aa=integer(s,0,1,"extras no-AA")!=0;
    if(const char* s=std::getenv("ACG_EXTRAS_OPAQUE_MASK")) extras_cfg.opaque_mask=integer(s,0,1,"extras opaque mask")!=0;
    if(const char* s=std::getenv("ACG_EXTRAS_FLAT")) extras_cfg.flat_surfaces=integer(s,0,1,"extras flat surfaces")!=0;
    if(const char* s=std::getenv("ACG_EXTRAS_NO_REFRACT")) extras_cfg.no_refract=integer(s,0,1,"extras no refraction")!=0;
    if(const char* s=std::getenv("ACG_LIGHT_MASK")) extras_cfg.light_mask=integer(s,1,3,"light mask (1=pt,2=area,3=both)");
    if(const char* s=std::getenv("ACG_PRINCIPLED")) extras_cfg.principled=integer(s,0,1,"Disney Principled BSDF");
    if(const char* s=std::getenv("ACG_MIPMAP")) extras_cfg.mipmap=integer(s,0,2,"adaptive mipmap (1=trilinear,2=LOD heatmap)");
    if(const char* s=std::getenv("ACG_MIPMAP_L0")) extras_cfg.mipmap_l0=integer(s,0,1,"mipmap Level-0 aliasing control");
    if(const char* s=std::getenv("ACG_MIS_ABLATE")) extras_cfg.mis_ablate=integer(s,0,2,"MIS ablation (0=MIS,1=BSDF,2=NEE)");
    if(const char* s=std::getenv("ACG_VOL_HOMO")) extras_cfg.vol_homo=integer(s,0,1,"homogeneous volume");
    if(const char* s=std::getenv("ACG_VOL_INHOMO")) extras_cfg.vol_inhomo=integer(s,0,1,"inhomogeneous volume");
    if(const char* s=std::getenv("ACG_SSS")) extras_cfg.sss=integer(s,0,2,"random-walk SSS (1=RGB,2=mono)");
    if(const char* s=std::getenv("ACG_DISPERSION")) extras_cfg.dispersion=integer(s,0,1,"Cauchy chromatic dispersion");
    if(const char* s=std::getenv("ACG_HDR_ENV")) extras_cfg.hdr_env=integer(s,0,2,"HDR environment skybox (1=CDF IS,2=BSDF)");
    if(const char* s=std::getenv("ACG_TOON")) extras_cfg.toon=integer(s,0,1,"cartoon cel-shading");
    if(extras_cfg.vol_homo && extras_cfg.vol_inhomo)
        throw std::runtime_error("ACG_VOL_HOMO and ACG_VOL_INHOMO are mutually exclusive");
    if(extras_cfg.any_enabled() && (svgf_mode || filter_preview || sampling.far_rail_filter ||
                                    adaptive_mode!=acg_adaptive::Mode::Off || temporal_window>1 ||
                                    std::getenv("ACG_INTERPOLATE")))
        throw std::runtime_error("Topic 1 extras switches cannot be combined with SVGF/preview/adaptive/temporal/interpolate flags");
#else
    auto env_nonzero=[](const char* name,double def_val=0.0) {
        const char* s=std::getenv(name);
        return s && *s && std::strtod(s,nullptr)!=def_val;
    };
    if(env_nonzero("ACG_CAMERA_VIEW") || env_nonzero("ACG_PRINCIPLED") || env_nonzero("ACG_MIPMAP") ||
       env_nonzero("ACG_MIPMAP_L0") || env_nonzero("ACG_MIS_ABLATE") || env_nonzero("ACG_VOL_HOMO") ||
       env_nonzero("ACG_VOL_INHOMO") || env_nonzero("ACG_SSS") || env_nonzero("ACG_DISPERSION") ||
       env_nonzero("ACG_HDR_ENV") || env_nonzero("ACG_TOON") || env_nonzero("ACG_LIGHT_MASK",3) ||
       env_nonzero("ACG_DOF_PINHOLE") || env_nonzero("ACG_DOF_APERTURE") || env_nonzero("ACG_EXTRAS_NO_AA") ||
       env_nonzero("ACG_EXTRAS_OPAQUE_MASK") || env_nonzero("ACG_EXTRAS_FLAT") || env_nonzero("ACG_EXTRAS_NO_REFRACT"))
        throw std::runtime_error("Topic 1 extras switches require CPU build");
#endif
    acg_pca::Options pca_opt{};
    if(const char* s=std::getenv("ACG_PCA_ONLINE"))
        pca_opt.enabled=integer(s,0,1,"online local-light PCA felt reconstruction");
    if(const char* s=std::getenv("ACG_PCA_TILE_PX")) {
        const int v=integer(s,0,128,"PCA tile size in pixels");
        if(v!=0 && v<8) throw std::runtime_error("ACG_PCA_TILE_PX must be 0 (auto) or in [8, 128]");
        pca_opt.tile_px=v;
    }
    if(const char* s=std::getenv("ACG_PCA_K"))
        pca_opt.k=integer(s,1,acg_pca::kMaxK,"PCA basis rank K");
    if(const char* s=std::getenv("ACG_PCA_TH"))
        pca_opt.threshold=nonnegative_float(s,"PCA residual gate threshold");
    pca_opt.total_threshold=acg_scene_detail::phys_edge_lights_enabled ? 0.20f : 0.f;
    if(const char* s=std::getenv("ACG_PCA_TOT_TH")) {
        const float v=nonnegative_float(s,"PCA dual-channel total residual gate threshold");
        if(v>1.f) throw std::runtime_error("ACG_PCA_TOT_TH must be in [0, 1]");
        pca_opt.total_threshold=v;
    }
    if(const char* s=std::getenv("ACG_PCA_TRIM"))
        pca_opt.trim=integer(s,-1,8,"PCA robust Trim-k count");
    if(const char* s=std::getenv("ACG_PCA_PLUS"))
        pca_opt.pca_plus=integer(s,0,1,"Empirical-Bayes PCA++ mode");
    if(const char* s=std::getenv("ACG_PCA_UNPEEL"))
        pca_opt.unpeel_outer_felt=integer(s,0,1,"PCA outer-Felt tile unpeeling")!=0;
    int pca_decay=(pca_opt.pca_plus>=1)?1:0;
    if(const char* s=std::getenv("ACG_PCA_DECAY"))
        pca_decay=integer(s,0,1,"PCA++ converged anchor SPP decay");
    if(const char* s=std::getenv("ACG_PCA_INDIRECT_ONLY")) {
        pca_opt.indirect_only=integer(s,0,1,"PCA indirect-only reconstruction")!=0;
        if(pca_opt.indirect_only && svgf_direct_split!=0)
            throw std::runtime_error("ACG_PCA_INDIRECT_ONLY=1 cannot be combined with ACG_SVGF_DIRECT_SPLIT!=0 (accepted interior PCA pixels would omit direct_hdr)");
    }
    if(const char* s=std::getenv("ACG_PCA_INNOV_TH"))
        pca_opt.innov_thresh=nonnegative_float(s,"PCA++ Kalman innovation threshold");
    if(const char* s=std::getenv("ACG_PCA_EB_LAM_MIN"))
        pca_opt.eb_lam_min=nonnegative_float(s,"PCA++ Empirical-Bayes minimum ridge lambda");
    if(const char* s=std::getenv("ACG_PCA_GATE")) {
        if(std::strcmp(s,"press")==0) pca_opt.gate=acg_pca::GateMode::Press;
        else if(std::strcmp(s,"insample")==0) pca_opt.gate=acg_pca::GateMode::InSample;
        else throw std::runtime_error("ACG_PCA_GATE must be press or insample");
    }
    if(const char* s=std::getenv("ACG_PCA_GUARD"))
        pca_opt.guard=integer(s,0,1,"PCA geometric caustic/wake guard");
    if(const char* s=std::getenv("ACG_PCA_LAMBDA")) {
        pca_opt.lambda_rel=nonnegative_float(s,"PCA relative ridge lambda");
        if(!(pca_opt.lambda_rel>0.f)) throw std::runtime_error("ACG_PCA_LAMBDA must be > 0");
    }
    if(const char* s=std::getenv("ACG_PCA_ANCHOR_SPP"))
        pca_opt.anchor_spp=integer(s,0,256,"PCA anchor sample count");
    int pca_anchor_edge_all=acg_scene_detail::phys_edge_lights_enabled ? 1 : 0;
    if(const char* s=std::getenv("ACG_PCA_ANCHOR_EDGE_ALL"))
        pca_anchor_edge_all=integer(s,0,1,"PCA anchor deterministic all-4 edge LEDs");
    if(const char* s=std::getenv("ACG_PCA_FORCE_MODE"))
        pca_opt.force_mode=integer(s,0,2,"PCA gate force mode (0=normal,1=reject,2=accept)");
    if(const char* s=std::getenv("ACG_PCA_CACHE_DIR"))
        pca_opt.cache_dir=s;
    if(pca_opt.enabled) {
        if(stage!=2 || poses!=1 || w>65535 || h>65535 ||
           static_cast<std::uint64_t>(w)*static_cast<std::uint64_t>(h) > std::numeric_limits<std::uint32_t>::max() ||
           filter_preview || sampling.far_rail_filter ||
           std::getenv("ACG_FELT_CACHE") || adaptive_mode!=acg_adaptive::Mode::Off ||
           temporal_window>1 || std::getenv("ACG_INTERPOLATE") ||
           sampling.local_spp || sampling.background_spp || sampling.glass_spp ||
           sampling.bed_spp || sampling.rail_spp || sampling.rail_sobol)
            throw std::runtime_error("ACG_PCA_ONLINE requires single-pose stage 2, dimensions <= 65535 (w*h <= 2^32-1), and no preview/rail/felt-cache/adaptive/temporal/interpolate/per-region-SPP flags");
#ifndef __CUDACC__
        if(extras_cfg.any_enabled())
            throw std::runtime_error("ACG_PCA_ONLINE cannot be combined with Topic 1 extras switches");
#endif
    }
    if(neyman_enabled && pca_opt.enabled)
        throw std::runtime_error("ACG_NEYMAN=1 cannot be combined with ACG_PCA_ONLINE=1");
    acg_pca::PcaTileBasis pca_basis;
    bool pca_cache_hit=false;
    double pca_basis_ms=0.0;
    bool pca_active=false;
    if(pca_opt.enabled) {
        pca_active=pca_basis.build_or_load(w,h,pca_opt,pca_cache_hit,pca_basis_ms);
        if(!live_pipe_mode) {
            std::cerr << "pca_basis=1 active=" << (pca_active?1:0)
                      << " tiles=" << pca_basis.num_tiles()
                      << " tile_px=" << pca_basis.tile_px
                      << " K=" << pca_basis.K
                      << " cache_hit=" << (pca_cache_hit?1:0)
                      << " basis_ms=" << std::fixed << std::setprecision(2) << pca_basis_ms << '\n';
        }
    }
#ifndef __CUDACC__
    std::vector<std::uint8_t> pca_tile_state;
    std::vector<std::uint8_t> pca_pixel_role;
    acg_pca::OnlinePcaRuntime cpu_pca_runtime;
    std::vector<std::int16_t> cpu_pca_grid_tile_id;
    if (pca_active && pca_opt.pca_plus >= 1) {
        cpu_pca_runtime.allocate(pca_basis.num_tiles());
        if (pca_basis.grid_nx > 0 && pca_basis.grid_ny > 0) {
            cpu_pca_grid_tile_id.assign(
                static_cast<std::size_t>(pca_basis.grid_nx) * static_cast<std::size_t>(pca_basis.grid_ny),
                static_cast<std::int16_t>(-1));
            for (int tid = 0; tid < pca_basis.num_tiles(); ++tid) {
                const acg_pca::TileCoord tc = pca_basis.tiles[static_cast<std::size_t>(tid)];
                if (tc.tx >= 0 && tc.tx < pca_basis.grid_nx && tc.ty >= 0 && tc.ty < pca_basis.grid_ny) {
                    cpu_pca_grid_tile_id[static_cast<std::size_t>(tc.ty) * pca_basis.grid_nx + tc.tx] =
                        static_cast<std::int16_t>(tid);
                }
            }
        }
    }
#endif
    BallBVH trees[64];
    const std::uint64_t count64 = static_cast<std::uint64_t>(w) * h;
    if (count64 > std::numeric_limits<size_t>::max() / sizeof(RGB8) ||
        count64 > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(RGB8))
        throw std::length_error("image byte count exceeds platform limit");
    const size_t count = static_cast<size_t>(count64), bytes = count * sizeof(RGB8);
#ifdef __CUDACC__
    CudaPinnedBuffer<RGB8> image;
    image.alloc(count);
#else
    std::unique_ptr<RGB8[]> image(new RGB8[count]);
#endif
    LiveShmRing live_shm;
    std::unique_ptr<unsigned char[]> preview_mask;
    std::unique_ptr<RGB8[]> preview_scratch;
    std::unique_ptr<RGBSum[]> box_scratch;
    std::unique_ptr<LinearSum[]> linear_scratch;
    if(filter_preview) {
        preview_mask.reset(new unsigned char[count]);
        if(filter_preview>=4) linear_scratch.reset(new LinearSum[10*size_t(w)]);
        else if(filter_preview==3) box_scratch.reset(new RGBSum[6*size_t(w)]);
        else preview_scratch.reset(new RGB8[2*size_t(w)]);
        sampling.felt_preview_mask=preview_mask.get();
    }
    const FarRailFilter far_rail_filter=sampling.far_rail_filter?
        make_far_rail_filter(w,h,footprint):FarRailFilter{};
    if(sampling.far_rail_filter && !far_rail_filter.span_count)
        throw std::runtime_error("ACG_FAR_RAIL_FILTER found no certified far-rail span");
    std::vector<float> cache;
    std::vector<acg_scene_detail::PenumbraCell> penumbra_cells;
    const int primary_ball_gx=(w+7)>>3, primary_ball_gy=(h+7)>>3;
    std::vector<uint16_t> primary_ball_tiles;
    if(poses==1) primary_ball_tiles.resize(static_cast<size_t>(primary_ball_gx)*static_cast<size_t>(primary_ball_gy),0xffffu);
    std::vector<acg_adaptive::TileStats> adaptive_tiles;
    std::vector<int> adaptive_tile_spp;
    if(adaptive_mode!=acg_adaptive::Mode::Off) {
        adaptive_tiles.resize(size_t(adaptive_tx)*adaptive_ty);
        adaptive_tile_spp.resize(size_t(adaptive_tx)*adaptive_ty,spp-adaptive_pilot_spp);
        sampling.adaptive_tile_spp=adaptive_tile_spp.data();
    }
    std::vector<std::uint8_t> temporal_vis;
    std::vector<acg_scene_detail::TemporalCellMask> temporal_cells;
    acg_scene_detail::TemporalShadowState temporal_state{};
    Balls temporal_base_balls{};
    std::vector<float> svgf_linear;
    std::vector<float> svgf_direct;
    std::vector<float> svgf_core_direct;
    std::vector<acg_svgf::GBufferPixel> svgf_gbuf, svgf_static_gbuf;
    std::vector<std::uint8_t> svgf_static_safe, svgf_static_base_safe;
    std::vector<std::uint8_t> svgf_prev_penumbra_unocc;
    std::vector<std::uint8_t> svgf_disocclude;
#ifndef __CUDACC__
    DisoccludeDirtyRects svgf_dis_dirty{};
#endif
    std::vector<std::uint8_t> svgf_ball_halo;
    BallStampRect svgf_prev_ball_halo_rects[16]{};
#ifndef __CUDACC__
    GbufferCpuScratch svgf_gbuf_scratch{};
#ifdef _OPENMP
    struct RenderWorkItem { int y, x0, x1, weight; };
    std::vector<int> lpt_row_weight(static_cast<size_t>(h));
    std::vector<int> lpt_row_bg(static_cast<size_t>(h));
    std::vector<std::uint8_t> lpt_row_has_glass(static_cast<size_t>(h));
    std::vector<std::uint32_t> lpt_prev_row_us(static_cast<size_t>(h), 0u);
    std::vector<RenderWorkItem> lpt_work_items;
    std::vector<RenderWorkItem> lpt_work_sorted;
    std::vector<std::uint32_t> lpt_item_us;
    lpt_work_items.reserve(static_cast<size_t>(h) * 4);
    lpt_work_sorted.reserve(static_cast<size_t>(h) * 4);
    lpt_item_us.reserve(static_cast<size_t>(h) * 4);
    bool lpt_have_prev_cost = false;
#endif
#endif
    std::ostringstream cerr_line;
    acg_svgf::FilterState svgf_state;
    Balls svgf_prev_balls{};
    bool svgf_have_prev=false;
    bool svgf_have_static_gbuf=false;
    BallStampRect svgf_prev_ball_rects[16]{};
    bool svgf_have_prev_ball_rects=false;
    bool svgf_have_prev_penumbra=false;
    std::uint8_t cached_ball_mat_class[16]{};
    float cached_ball_micro_scale[16]{};
    bool cached_ball_mat_valid=false;
    int cached_ball_mat_stage=-1;
    float cached_ball_mat_footprint=-1.f;
    float cached_ball_mat_time=-1.f;
    bool cached_ball_mat_from_snapshot=false;
    int cached_ball_mat_micro_tight=-1;
    if(svgf_mode) {
#ifdef __CUDACC__
        if(!cuda_svgf) svgf_linear.resize(count*3);
#else
        svgf_linear.resize(count*3);
        if(svgf_direct_split) svgf_direct.assign(count*3,0.f);
        if constexpr (acg_scene_detail::glass_core_light_enabled) {
            if(svgf_direct_split) svgf_core_direct.assign(count*3,0.f);
        }
#endif
        svgf_gbuf.resize(count);
        svgf_static_gbuf.resize(count);
        if(svgf_static_cap) {
            svgf_static_safe.assign(count,0u);
            svgf_static_base_safe.resize(count);
        }
        if(rt_disocclude) {
#ifdef __CUDACC__
            if(!cuda_svgf) svgf_disocclude.assign(count,0u);
#else
            svgf_disocclude.assign(count,0u);
#endif
        }
        if(rt_adaptive && rt_ball_spp>0 && rt_ball_halo>0) {
            svgf_ball_halo.assign(count,0u);
        }
#ifdef __CUDACC__
        if(!cuda_svgf) svgf_state.reset(w,h);
#else
        svgf_state.reset(w,h);
#endif
    } else if(caustics_enabled || led_direct_mode > 0) {
        svgf_gbuf.resize(count);
        svgf_static_gbuf.resize(count);
    }
#ifndef __CUDACC__
    if(pca_active && svgf_linear.empty()) svgf_linear.resize(count*3);
#endif
    if(temporal_window>1) {
        temporal_state.cell_px=temporal_cell_px;
        temporal_state.gx=(w+temporal_cell_px-1)/temporal_cell_px;
        temporal_state.gy=(h+temporal_cell_px-1)/temporal_cell_px;
        temporal_cells.resize(static_cast<size_t>(temporal_state.gx)*temporal_state.gy);
        acg_scene_detail::init_temporal_cells(temporal_cells.data(),w,h,temporal_cell_px,footprint);
        temporal_state.cells=temporal_cells.data();
#ifndef __CUDACC__
        temporal_vis.assign(count*temporal_pixel_stride,0u);
#endif
    }
    if(use_penumbra_grid) {
        sampling.penumbra.gx=(w+penumbra_cell_px-1)/penumbra_cell_px;
        sampling.penumbra.gy=(h+penumbra_cell_px-1)/penumbra_cell_px;
        penumbra_cells.resize(size_t(sampling.penumbra.gx)*sampling.penumbra.gy);
        acg_scene_detail::init_penumbra_static(penumbra_cells.data(),w,h,penumbra_cell_px,footprint,
                                               acg_scene_detail::soft_lamp,penumbra_clip);
        sampling.penumbra.cells=penumbra_cells.data();
        if(svgf_static_cap) svgf_prev_penumbra_unocc.assign(penumbra_cells.size(),0u);
    }
#if !defined(__CUDACC__) && !defined(__CUDA_ARCH__)
    std::unique_ptr<acg_scene_detail::IndirectCvTable> indirect_cv_table;
    acg_scene_detail::ScopedIndirectCvTable indirect_cv_guard;
    if(sampling.path_control.indirect_cv>0) {
        const auto cv_start=Clock::now();
        indirect_cv_table.reset(new acg_scene_detail::IndirectCvTable{});
        acg_scene_detail::build_indirect_cv_table(*indirect_cv_table);
        indirect_cv_guard.bind(indirect_cv_table.get());
        std::cerr << "indirect_cv=" << int(sampling.path_control.indirect_cv)
                  << " bins=" << acg_scene_detail::IndirectCvTable::kBins
                  << " cells=" << acg_scene_detail::IndirectCvTable::kTotalCells
                  << " build_ms=" << std::fixed << std::setprecision(2) << elapsed_ms(cv_start) << '\n';
    }
#endif
#ifdef __CUDACC__
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cerr << "CUDA device 0: " << prop.name << " (sm_" << prop.major << prop.minor << ")\n";
    const acg_launch::TileGrid tile_grid = acg_launch::acg_tile_grid(w, h);
    if (tile_grid.gy > acg_launch::kMaxGridDimY)
        throw std::length_error("image height exceeds CUDA 2D grid limit");
    const dim3 tile_block(acg_launch::kTileBlockThreads);
    const dim3 tile_grid_dim(static_cast<unsigned>(tile_grid.gx), static_cast<unsigned>(tile_grid.gy));
    const acg_launch::TileGrid amort_tile_grid = acg_launch::acg_tile_grid_amort(w, h);
    if (amort_tile_grid.gy > acg_launch::kMaxGridDimY)
        throw std::length_error("image height exceeds CUDA amortized 2D grid limit");
    const dim3 amort_grid_dim(static_cast<unsigned>(amort_tile_grid.gx), static_cast<unsigned>(amort_tile_grid.gy));
    CudaPinnedBuffer<BallBVH> pinned_trees;
    CudaPinnedBuffer<Balls> pinned_balls;
    if (use_tree) pinned_trees.alloc(poses);
    pinned_balls.alloc(poses);
    CudaBuffer<BallBVH> device_trees;
    CudaBuffer<float> device_cache;
    CudaBuffer<Balls> device_balls;
    CudaBuffer<unsigned char> device_preview_mask;
    CudaBuffer<acg_scene_detail::PenumbraCell> device_penumbra;
    CudaBuffer<float2> device_pilot_stats;
    CudaBuffer<int> device_adaptive_spp;
    std::vector<float2> host_pilot_stats;
    CudaBuffer<std::uint8_t> device_temporal_vis;
    CudaBuffer<acg_scene_detail::TemporalCellMask> device_temporal_cells;
    CudaBuffer<float> device_linear_hdr;
    CudaBuffer<float> device_direct_hdr;
    CudaBuffer<float> device_core_direct;
    CudaBuffer<float> device_caustic_hdr;
    acg_caustic::CudaCausticState cuda_caustic_state;
    CudaBuffer<acg_svgf::GBufferPixel> device_gbuf;
    CudaBuffer<std::uint8_t> device_static_safe;
    CudaBuffer<std::uint8_t> device_ball_halo;
    CudaBuffer<std::uint16_t> device_primary_ball_tiles;
    CudaBuffer<std::uint16_t> device_amort_qmc_cnt;
    CudaBuffer<std::uint8_t> device_base_safe;
    CudaBuffer<std::uint8_t> device_prev_penumbra_unocc;
    CudaBuffer<std::uint16_t> device_prev_blocker_mask;
    CudaBuffer<acg_svgf::GBufferPixel> device_static_gbuf;
    // Separate 128B L2 cache lines prevent cross-stream atomic false sharing between Pass1, P2_Hot & P2_Glass.
    struct alignas(128) SplitQueueCounters {
        unsigned long long hot_count;
        unsigned int hot_cursor;
        alignas(128) unsigned long long glass_count;
        unsigned int glass_cursor;
        alignas(128) unsigned int overflow_count[2]; // [0]=glass, [1]=hot
    };
    CudaBuffer<acg_launch::CudaHotSample> device_hot_samples;
    CudaBuffer<acg_launch::CudaHotSample> device_glass_samples;
    CudaBuffer<SplitQueueCounters> device_split_counters;
    CudaPinnedBuffer<SplitQueueCounters> pinned_split_counters;
    std::uint32_t hot_sample_capacity = 0u;
    std::uint32_t glass_sample_capacity = 0u;
    acg_svgf_cuda::CudaSvgfState cuda_svgf_state;
    std::vector<std::int16_t> svgf_host_prev_mesh_id;
    std::vector<std::uint16_t> svgf_prev_blocker_mask;
    bool svgf_have_prev_blocker_mask = false;
    bool cuda_gbuf_uploaded = false;
    bool cuda_base_safe_uploaded = false;
    bool cuda_static_gbuf_uploaded = false;
    bool cuda_penumbra_static_uploaded = false;
    const bool use_gpu_penumbra = use_penumbra_grid && poses == 1 && (!svgf_mode || cuda_svgf);
    const bool use_gpu_ball_tiles = (poses == 1 && !primary_ball_tiles.empty());
    if(poses==1 && !primary_ball_tiles.empty()) {
        device_primary_ball_tiles.alloc(primary_ball_tiles.size());
    }
    if(cuda_svgf && rt_amortize>=3 && temporal_seed_rotate && sampling.stbn && !sampling.random_light) {
        device_amort_qmc_cnt.alloc(count);
        CUDA_CHECK(cudaMemset(device_amort_qmc_cnt.get(), 0, count * sizeof(std::uint16_t)));
    }
    const bool wf_ball_spec_split = (cuda_svgf != 0 && cuda_sample_split != 0 && svgf_ball_reproj == 8 && svgf_ball_temporal != 0 && svgf_direct_split > 0);
    const bool wf_has_offline_region_spp =
        (sampling.local_spp != 0 || sampling.local_core_spp != 0 || sampling.local_sobol ||
         sampling.background_spp != 0 || sampling.rail_sobol || sampling.glass_spp != 0 ||
         sampling.glass_halo_spp != 0 || sampling.bed_spp != 0 || sampling.rail_spp != 0 ||
         sampling.far_rail_spp != 0 || sampling.far_rail_filter);
#if defined(ACG_NO_REFRACTION)
    constexpr bool wf_refraction_ok = false;
#else
    constexpr bool wf_refraction_ok = true;
#endif
    const bool wavefront_active = wf_refraction_ok && (wavefront_mode > 0) && (poses == 1) && (stage == 2) &&
        (w > 0 && h > 0 && w <= 65535 && h <= 65535 &&
         static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) <= 10485760ull &&
         spp > 0 && std::max({spp, rt_ball_spp, rt_glass_spp, rt_static_ball_spp, rt_wake_spp}) <= 65535) &&
        !pca_active && !wf_ball_spec_split && !wf_has_offline_region_spp &&
        anchor_spp == 0 && temporal_window <= 1 &&
        adaptive_mode == acg_adaptive::Mode::Off && !filter_preview &&
        sampling.path_control.rr_start <= 3 && ball_rr_start <= 3;
    if(cuda_sample_split && !wavefront_active) {
        // Compute a strict geometric upper bound on per-frame glass samples so Pass 1 can never
        // overflow glass_samples and silently degrade a glass pixel to the opaque Pass-1 tracer.
        // If extreme resolution*SPP exceeds kMaxSplitSamples (or 16-bit CudaHotSample::total_spp),
        // fall back cleanly to the monolithic glass-capable render_pixels<true> kernel.
        constexpr std::size_t kMaxSplitSamples = 16777216u;
        const int ghalo_cap = (rt_adaptive && rt_glass_spp > 0) ? rt_glass_halo : 0;
        const std::size_t max_glass_spp_bound = static_cast<std::size_t>(std::max({
            1, spp, rt_glass_spp, rt_ball_spp, rt_wake_spp, 4, live_pipe_mode ? 256 : 1}));
        double max_glass_px_bound = 0.0;
        for (int k = 0; k < acg_scene_detail::kGlassSlotCount; ++k) {
            const int gslot = acg_scene_detail::glass_slot_at(k);
            const double gr = static_cast<double>(acg_scene_detail::ball_surface_radius(gslot, 2));
            const double r_px = (footprint > 0.f ? (gr / static_cast<double>(footprint)) : 0.0) +
                                std::max(3.5, static_cast<double>(ghalo_cap)) + 2.0;
            const double side = 2.0 * r_px + 2.0;
            max_glass_px_bound += side * side;
        }
        const std::size_t max_glass_px = std::min<std::size_t>(
            count, static_cast<std::size_t>(std::ceil(max_glass_px_bound)));
        const bool glass_fits = (max_glass_spp_bound <= 65535u) &&
                                (max_glass_px == 0u || max_glass_spp_bound <= kMaxSplitSamples / max_glass_px);
        if (!glass_fits) {
            std::cerr << "note: disabling ACG_CUDA_SAMPLE_SPLIT because worst-case glass samples exceed queue capacity\n";
            cuda_sample_split = 0;
        } else {
            const std::size_t max_hot_spp_bound = static_cast<std::size_t>(std::max({
                4, spp, rt_ball_spp, rt_wake_spp}));
            const std::size_t hot_mult = std::max<std::size_t>(4u, std::min<std::size_t>(max_hot_spp_bound, 16u));
            const std::size_t cap64 = (count > kMaxSplitSamples / hot_mult)
                ? kMaxSplitSamples
                : std::max<std::size_t>(524288u, count * hot_mult);
            hot_sample_capacity = static_cast<std::uint32_t>(std::min<std::size_t>(cap64, kMaxSplitSamples));
            device_hot_samples.alloc(hot_sample_capacity);
            const std::size_t glass_need = max_glass_px * max_glass_spp_bound;
            const std::size_t gcap_spp_mult = std::max<std::size_t>(1u, (max_glass_spp_bound + 7u) / 8u);
            const std::size_t gcap_mult = std::max<std::size_t>(
                (acg_scene_detail::kGlassSlotCount > 2)
                    ? static_cast<std::size_t>((acg_scene_detail::kGlassSlotCount + 1) / 2)
                    : 1u,
                gcap_spp_mult);
            const std::size_t gcap64 = (count > kMaxSplitSamples / gcap_mult)
                ? kMaxSplitSamples
                : std::max<std::size_t>({262144u, count * gcap_mult, glass_need});
            glass_sample_capacity = static_cast<std::uint32_t>(std::min<std::size_t>(gcap64, kMaxSplitSamples));
            device_glass_samples.alloc(glass_sample_capacity);
            device_split_counters.alloc(1);
            pinned_split_counters.alloc(1);
        }
    }
    // Maximize L1 cache carveout (~228 KB on sm_90) for tracing kernels whose SharedPose SMEM is only ~1 KB,
    // keeping per-thread local stack/spill working sets resident inside L1 instead of thrashing to L2.
    {
        auto set_max_l1 = [](const void* fn) {
            const cudaError_t err = cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxL1);
            if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) {
                (void)cudaGetLastError();
            } else if (err != cudaSuccess) {
                CUDA_CHECK(err);
            }
        };
        set_max_l1(reinterpret_cast<const void*>(render_pixels_split_fast<true, false>));
        set_max_l1(reinterpret_cast<const void*>(render_pixels_split_fast<true, true>));
        set_max_l1(reinterpret_cast<const void*>(render_hot_samples<true, true>));
        set_max_l1(reinterpret_cast<const void*>(render_hot_samples<true, false>));
        set_max_l1(reinterpret_cast<const void*>(render_pixels<true>));
        set_max_l1(reinterpret_cast<const void*>(render_pixels<true, PixelPass::Full, true>));
        set_max_l1(reinterpret_cast<const void*>(render_pixels<true, PixelPass::Felt>));
        set_max_l1(reinterpret_cast<const void*>(render_pixels<true, PixelPass::Fallback>));
        set_max_l1(reinterpret_cast<const void*>(render_pixels<false>));
        set_max_l1(reinterpret_cast<const void*>(render_pca_fallback_pixels<true>));
        set_max_l1(reinterpret_cast<const void*>(acg_pca_cuda::gpu_pca_classify_tiles_kernel));
        set_max_l1(reinterpret_cast<const void*>(acg_caustic::caustic_photon_trace_kernel));
    }
    if(svgf_mode || pca_active || caustics_enabled || led_direct_mode > 0 || wavefront_active)
        device_linear_hdr.alloc(count*3);
    acg_wf::CudaWavefrontState cuda_wf_state;
    if (wavefront_active) {
        cuda_wf_state.ensure(w, h, prop.multiProcessorCount, spp);
        if (wf_timing) cuda_wf_state.enable_timing();
    }
    acg_pca_cuda::CudaPcaState cuda_pca_state;
    if(pca_active) cuda_pca_state.upload(pca_basis, pca_opt.pca_plus >= 1);
    acg_led_direct::LedDirectState cuda_led_direct;
    if(led_direct_mode > 0) {
        cuda_led_direct.init(w, h, stage, footprint);
        cuda_led_direct.ensure_static_baked_async(
            led_direct_mode == 1 ? acg_led_direct::Mode::AnalyticRatio : acg_led_direct::Mode::RestirDI,
            0, led_bake_mis != 0, led_dof_bake);
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
    {
        const int h_neyman_amort_align = (neyman_amort_align != 0 && rt_amortize >= 3) ? 1 : 0;
        CUDA_CHECK(cudaMemcpyToSymbol(d_neyman_amort_align, &h_neyman_amort_align, sizeof(h_neyman_amort_align)));
    }
    const bool neyman_active = (neyman_enabled != 0) && (cuda_svgf != 0) && (cuda_sample_split != 0 || wavefront_active) && !pca_active && (spp <= 4);
    acg_neyman::CudaNeymanState cuda_neyman_state;
    if (neyman_active) {
        cuda_neyman_state.ensure(w, h);
        const float init_ny_budget = (neyman_budget > 0.f) ? neyman_budget : (spp >= 3 ? 0.90f : 0.85f);
        cuda_neyman_state.reset_async(0, init_ny_budget);
    }
    acg_kpcn::CudaKpcnState cuda_kpcn_state;
    if(kpcn_enabled == 1) {
        cuda_kpcn_state.reset(w, h, 0);
        std::string kerr;
        if (!cuda_kpcn_state.load_weights_from_env("ACG_KPCN_WEIGHTS", &kerr, 0)) {
            throw std::runtime_error("ACG_KPCN_WEIGHTS load failed: " + kerr);
        }
        if (!live_pipe_mode) {
            std::cerr << "kpcn=1 weights=" << (cuda_kpcn_state.weights_loaded_from_file() ? "file" : "analytic_default") << '\n';
        }
    } else if (kpcn_enabled == 2) {
        std::string kerr;
        if (!cuda_kpcn_state.load_v2_weights_from_env("ACG_KPCN_WEIGHTS", &kerr, 0)) {
            throw std::runtime_error("ACG_KPCN_WEIGHTS (KPCN2) load failed: " + kerr);
        }
        if (!live_pipe_mode) {
            std::cerr << "kpcn=2 weights=" << (cuda_kpcn_state.v2_weights_loaded_from_file() ? "file" : "trained_default") << '\n';
        }
    }
    if(cuda_svgf && svgf_direct_split) {
        device_direct_hdr.alloc(count*3);
        CUDA_CHECK(cudaMemset(device_direct_hdr.get(), 0, count*3*sizeof(float)));
        if constexpr (acg_scene_detail::glass_core_light_enabled) {
            device_core_direct.alloc(count*3);
            CUDA_CHECK(cudaMemset(device_core_direct.get(), 0, count*3*sizeof(float)));
        }
    }
    if(caustics_enabled && cuda_svgf && !device_core_direct) {
        device_caustic_hdr.alloc(count*3);
        CUDA_CHECK(cudaMemset(device_caustic_hdr.get(), 0, count*3*sizeof(float)));
    }
    if(use_penumbra_grid && svgf_static_cap && svgf_static_penumbra)
        svgf_prev_blocker_mask.assign(penumbra_cells.size(), 0u);
    if(cuda_svgf) {
        cuda_svgf_state.reset(w, h, svgf_fp16!=0);
        device_static_gbuf.alloc(count);
        if(svgf_static_cap) {
            device_static_safe.alloc(count);
            device_base_safe.alloc(count);
            if(use_penumbra_grid) {
                device_prev_penumbra_unocc.alloc(penumbra_cells.size());
                if(svgf_static_penumbra) device_prev_blocker_mask.alloc(penumbra_cells.size());
            }
        }
    }
    if(cuda_svgf || rt_adaptive || caustics_enabled || led_direct_mode > 0) {
        device_gbuf.alloc(count);
        if(rt_adaptive && rt_ball_spp>0 && rt_ball_halo>0)
            device_ball_halo.alloc(count);
    }
    if(temporal_window>1) {
        device_temporal_vis.alloc(count*temporal_pixel_stride);
        device_temporal_cells.alloc(temporal_cells.size());
        temporal_state.cells=device_temporal_cells.get();
    }
    if(adaptive_mode!=acg_adaptive::Mode::Off) {
        device_pilot_stats.alloc(count);
        device_adaptive_spp.alloc(adaptive_tile_spp.size());
        host_pilot_stats.resize(count);
        sampling.adaptive_tile_spp=device_adaptive_spp.get();
    }
    if(use_penumbra_grid) {
        device_penumbra.alloc(penumbra_cells.size());
        sampling.penumbra.cells=device_penumbra.get();
    }
    if(filter_preview) {
        device_preview_mask.alloc(count);
        sampling.felt_preview_mask=device_preview_mask.get();
    }
    device_balls.alloc(poses);
    CudaBuffer<RGB8> device;
    device.alloc(count);
    CudaEventGuard begin, end;
    begin.create();
    end.create();
    CudaEventGuard ev_upload_begin, ev_upload_end, ev_pilot_begin, ev_pilot_end;
    CudaEventGuard ev_dis_begin, ev_dis_end, ev_split_mid, ev_glass_done;
    CudaEventGuard ev_glass_begin, ev_hot_end, ev_pca_cls_begin, ev_pca_cls_end, ev_pca_solve_begin, ev_pca_solve_end, ev_pca_fb_end;
    CudaEventGuard ev_caustic_begin, ev_caustic_end, ev_balls_uploaded, ev_caustic_done;
    CudaEventGuard ev_led_begin, ev_led_end, ev_led_merge_begin, ev_led_merge_end;
    CudaEventGuard ev_led_ready, ev_led_done;
    CudaEventGuard ev_neyman_begin, ev_neyman_end;
    CudaEventGuard ev_kpcn_begin, ev_kpcn_end;
    CudaEventGuard ev_svgf_begin, ev_svgf_end, ev_d2h_begin, ev_d2h_end;
    if (cuda_timing) {
        ev_d2h_begin.create();
        ev_d2h_end.create();
        if (caustics_enabled) {
            ev_caustic_begin.create();
            ev_caustic_end.create();
        }
        if (led_direct_mode > 0) {
            ev_led_begin.create();
            ev_led_end.create();
            if (!cuda_svgf) {
                ev_led_merge_begin.create();
                ev_led_merge_end.create();
            }
        }
        if (neyman_active) {
            ev_neyman_begin.create();
            ev_neyman_end.create();
        }
        if (kpcn_enabled) {
            ev_kpcn_begin.create();
            ev_kpcn_end.create();
        }
    }
    CudaStreamGuard stream_glass;
    if (cuda_sample_split || wavefront_active) {
        if (cuda_timing && cuda_sample_split && !wavefront_active) {
            ev_split_mid.create();
            ev_glass_done.create();
        } else {
            ev_split_mid.create_notiming();
            ev_glass_done.create_notiming();
        }
        stream_glass.create_nonblocking();
        if (caustics_enabled) {
            ev_balls_uploaded.create_notiming();
            ev_caustic_done.create_notiming();
        }
        if (wavefront_active && led_direct_mode == 1) {
            ev_led_ready.create_notiming();
            ev_led_done.create_notiming();
        }
    }
    if (cuda_timing) {
        ev_upload_begin.create();
        ev_upload_end.create();
        if (cuda_sample_split && !wavefront_active) {
            ev_glass_begin.create();
            ev_hot_end.create();
        }
        if (pca_active) {
            ev_pca_cls_begin.create();
            ev_pca_cls_end.create();
            ev_pca_solve_begin.create();
            ev_pca_solve_end.create();
            ev_pca_fb_end.create();
        }
        if (adaptive_mode != acg_adaptive::Mode::Off) {
            ev_pilot_begin.create();
            ev_pilot_end.create();
        }
    }
    if (cuda_svgf) {
        ev_svgf_begin.create();
        ev_svgf_end.create();
        if (rt_disocclude > 0) {
            ev_dis_begin.create();
            ev_dis_end.create();
        }
    }
    CudaBuffer<Vec> fine, coarse;
    const int nx=(w-1)/acg_felt::pitch+1,ny=(h-1)/acg_felt::pitch+1;
    const int cx=(nx+1)/2,cy=(ny+1)/2;
    CudaEventGuard felt_end;
    if(anchor_spp) {
        fine.alloc(size_t(nx)*ny);
        coarse.alloc(size_t(cx)*cy);
        felt_end.create();
    }
    // Declared last so exception unwinding drains stream 0 & stream_glass before ANY device/pinned buffer or stream frees.
    struct CudaStreamSyncOnExit {
        const CudaStreamGuard* glass_stream = nullptr;
        ~CudaStreamSyncOnExit() {
            (void)cudaStreamSynchronize(0);
            if (glass_stream && glass_stream->st) (void)cudaStreamSynchronize(glass_stream->st);
        }
    } cuda_sync_guard{&stream_glass};
#else
    std::vector<std::uint16_t> amort_qmc_cnt;
    if(rt_amortize>=3 && temporal_seed_rotate && sampling.stbn && !sampling.random_light && svgf_mode)
        amort_qmc_cnt.assign(static_cast<size_t>(w)*static_cast<size_t>(h), 0u);
#endif
    if (live_pipe_mode) {
        live_shm.open_from_env(bytes);
    }
    for(size_t frame=0; live_pipe_mode || frame<(sequence_mode?frames.size():1); ++frame) {
    std::uint32_t live_frame_id = static_cast<std::uint32_t>(frame);
    std::uint64_t live_pose_ts_ns = 0ull;
    bool live_has_xyz = false;
    bool live_has_quats = false;
    bool live_reset_history = false;
    float live_balls_xyz[48]{};
    float live_balls_quats[64]{};
    if (live_pipe_mode) {
        std::uint8_t req_buf[220];
        const size_t got = std::fread(req_buf, 1, sizeof(req_buf), stdin);
        if (got == 0) break;
        if (got != sizeof(req_buf))
            throw std::runtime_error("live-pipe: truncated request header (" + std::to_string(got) + "/220 bytes)");
        std::uint32_t magic = 0u, req_flags = 0u, req_stage = 0u, req_spp = 0u;
        std::memcpy(&magic,           req_buf + 0,  4);
        std::memcpy(&live_frame_id,   req_buf + 4,  4);
        std::memcpy(&req_flags,       req_buf + 8,  4);
        std::memcpy(&live_pose_ts_ns, req_buf + 12, 8);
        std::memcpy(&req_stage,       req_buf + 20, 4);
        std::memcpy(&req_spp,         req_buf + 24, 4);
        std::memcpy(live_balls_xyz,   req_buf + 28, 192);
        if (magic != 0x41434751u)
            throw std::runtime_error("live-pipe: invalid magic");
        if (req_stage != 2u)
            throw std::runtime_error("live-pipe: unsupported stage " + std::to_string(req_stage) + " (expected 2)");
        if (req_spp > 256u)
            throw std::runtime_error("live-pipe: spp_override out of range (0..256)");
        live_reset_history = (req_flags & 1u) != 0u;
        live_has_xyz = (req_flags & 2u) != 0u;
        live_has_quats = (req_flags & 4u) != 0u;
        if (live_has_quats) {
            const size_t qgot = std::fread(live_balls_quats, 1, sizeof(live_balls_quats), stdin);
            if (qgot != sizeof(live_balls_quats))
                throw std::runtime_error("live-pipe: truncated quaternion payload (" + std::to_string(qgot) + "/256 bytes)");
            for (int qk = 0; qk < 64; ++qk) {
                if (!std::isfinite(live_balls_quats[qk]))
                    throw std::runtime_error("live-pipe: non-finite quaternion element at " + std::to_string(qk));
            }
        }
        for (int b = 0; b < 16; ++b) {
            if (!std::isfinite(live_balls_xyz[3 * b + 0]) ||
                !std::isfinite(live_balls_xyz[3 * b + 2]) ||
                (live_has_xyz && !std::isfinite(live_balls_xyz[3 * b + 1]))) {
                throw std::runtime_error("live-pipe: non-finite ball coordinate at slot " + std::to_string(b));
            }
        }
        spp = (req_spp > 0u) ? static_cast<int>(req_spp) : base_spp;
        if (live_reset_history) {
            svgf_have_prev = false;
            svgf_have_prev_ball_rects = false;
            svgf_have_prev_penumbra = false;
            if (!svgf_ball_halo.empty()) std::fill(svgf_ball_halo.begin(), svgf_ball_halo.end(), 0u);
            for (int b = 0; b < 16; ++b) svgf_prev_ball_halo_rects[b] = {};
#ifdef __CUDACC__
            svgf_have_prev_blocker_mask = false;
            if (pca_active) cuda_pca_state.reset_history_async(0);
            if (led_direct_mode > 0) cuda_led_direct.reset_temporal();
            if (neyman_active) {
                const float reset_ny_budget = (neyman_budget > 0.f) ? neyman_budget : (spp >= 3 ? 0.90f : 0.85f);
                cuda_neyman_state.reset_async(0, reset_ny_budget);
            }
            if (kpcn_enabled) cuda_kpcn_state.reset_history();
            if (cuda_svgf) {
                cuda_svgf_state.reset(w, h, svgf_fp16 != 0);
                std::fill(svgf_host_prev_mesh_id.begin(), svgf_host_prev_mesh_id.end(), static_cast<std::int16_t>(-1));
                if (device_ball_halo)
                    CUDA_CHECK(cudaMemsetAsync(device_ball_halo.get(), 0, count * sizeof(std::uint8_t), 0));
                if (device_amort_qmc_cnt)
                    CUDA_CHECK(cudaMemsetAsync(device_amort_qmc_cnt.get(), 0, count * sizeof(std::uint16_t), 0));
            } else if (svgf_mode) {
                svgf_state.reset(w, h);
            }
#else
            if (pca_active) cpu_pca_runtime.reset_history();
            if (svgf_mode) svgf_state.reset(w, h);
            if (!amort_qmc_cnt.empty()) std::fill(amort_qmc_cnt.begin(), amort_qmc_cnt.end(), 0u);
#ifdef _OPENMP
            lpt_have_prev_cost = false;
#endif
#endif
        }
    }
    const bool use_live_shm = live_pipe_mode && live_shm.active_for(bytes);
    const std::uint32_t live_shm_slot = use_live_shm ? live_shm.slot_index(live_frame_id) : 0u;
#ifdef __CUDACC__
    const bool direct_cuda_to_shm = use_live_shm && live_shm.cuda_registered &&
        !(svgf_mode && !cuda_svgf) && (filter_preview == 0) && !sampling.far_rail_filter;
#else
    constexpr bool direct_cuda_to_shm = false;
#endif
    const u32 frame_seed=temporal_seed_rotate
        ? mix_bits(sample_seed ^ static_cast<u32>((temporal_window>1 ? (frame/static_cast<size_t>(temporal_window)) : frame) * 0x9e3779b9u))
        : sample_seed;
    sampling.stbn_frame=temporal_seed_rotate
        ? static_cast<std::uint16_t>((temporal_window>1 ? (frame/static_cast<size_t>(temporal_window)) : frame)&0xffffu)
        : 0u;
    if (!live_pipe_mode) {
        for(unsigned i=0;i<poses;++i) {
            const auto data=sequence::load_snapshot(sequence_mode?frames[frame].snapshot_path:std::filesystem::path(argv[7+i]));
            std::copy(data.begin(),data.end(),balls+32*i);
        }
    }
    const auto total_start = Clock::now();
    Balls prepared[64];
#ifdef ACG_PACKED_ROOM
    acg_scene_detail::PackedBalls packed_balls[64];
#endif
    double bvh_decide_ms=0.0;
    float bvh_overlap_before=0.f,bvh_overlap_after=0.f;
    unsigned bvh_rebuilds=0;
    for(unsigned i=0;i<poses;++i) {
        auto& state=prepared[i];
        if (live_pipe_mode) {
            if (live_has_xyz) {
                acg_scene_detail::place_balls_xyz(state, live_balls_xyz);
            } else {
                float pos2[32];
                for (int b = 0; b < 16; ++b) { pos2[2*b] = live_balls_xyz[3*b]; pos2[2*b+1] = live_balls_xyz[3*b+2]; }
                place_balls(state, time, pos2);
            }
            if (live_has_quats) {
                acg_scene_detail::set_ball_quats(state, live_balls_quats);
            }
        } else {
            place_balls(state,time,balls+32*i);
        }
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
        if(stage==2) acg_scene_detail::certify_glass_exits(state);
#endif
        if(!use_tree) {
#ifdef ACG_PACKED_ROOM
            acg_scene_detail::prepare_packed_balls(state,packed_balls[i]);
#endif
            continue;
        }
        if(!live_reset_history && (i || frame) && (refit || auto_bvh)) {
            // A sequence has one pose. Refit its existing tree in place.
            // Shutter poses share topology, but refit overwrites every bound.
            if(i) std::copy_n(trees[i-1].tag,BallBVH::node_count,trees[i].tag);
            if(auto_bvh) {
                refit_ball_bvh(trees[i],state);
                const auto decide_start=Clock::now();
                const float overlap=acg_scene_detail::bvh_sibling_overlap(trees[i]).overlap_ratio;
                const bool need_rebuild=!(overlap<=bvh_overlap_threshold);
                bvh_decide_ms+=elapsed_ms(decide_start);
                bvh_overlap_before=overlap;
                if(need_rebuild) {
                    if(bvh_sah) acg_scene_detail::build_ball_bvh_sah(trees[i],state);
                    else build_ball_bvh(trees[i],state);
                    ++bvh_rebuilds;
                }
            } else refit_ball_bvh(trees[i],state);
        } else {
            if(bvh_sah) acg_scene_detail::build_ball_bvh_sah(trees[i],state);
            else build_ball_bvh(trees[i],state);
            if(auto_bvh) ++bvh_rebuilds;
        }
        state.tree=trees+i;
    }
    if(poses==1 && !primary_ball_tiles.empty()) {
#ifdef __CUDACC__
        if(!use_gpu_ball_tiles) {
            acg_scene_detail::build_primary_ball_tile_mask(
                primary_ball_tiles.data(),w,h,footprint,stage,prepared[0]);
        }
#else
        acg_scene_detail::build_primary_ball_tile_mask(
            primary_ball_tiles.data(),w,h,footprint,stage,prepared[0]);
#endif
        sampling.ball_tiles={primary_ball_tiles.data(),primary_ball_gx,primary_ball_gy};
    } else {
        sampling.ball_tiles={};
    }
    FeltPreviewBounds preview_bounds{};
    if(filter_preview)
        preview_bounds=build_felt_preview_mask(preview_mask.get(),w,h,prepared[0],
                                               filter_preview>=4?4:(filter_preview==3?2:1),
                                               sampling.felt_preview_feather);
    double penumbra_ms=0.0;
    acg_scene_detail::PenumbraStats penumbra_stats{};
    if(use_penumbra_grid) {
#ifdef __CUDACC__
        if(!use_gpu_penumbra)
#endif
        {
            const auto pen_start=Clock::now();
            penumbra_stats=acg_scene_detail::update_penumbra_balls(
                penumbra_cells.data(),sampling.penumbra.gx,sampling.penumbra.gy,prepared[0],
                acg_scene_detail::soft_lamp,
                analytic_mode!=acg_scene_detail::AnalyticMode::Off || svgf_static_penumbra!=0,
                penumbra_clip && svgf_static_cap!=0,w,h,penumbra_cell_px,footprint);
            penumbra_ms=elapsed_ms(pen_start);
        }
    }
    double batch_prep_ms=0.0;
    const size_t temporal_epoch_offset=temporal_window>1?(frame%static_cast<size_t>(temporal_window)):0;
    if(temporal_window>1) {
        if(temporal_epoch_offset==0) {
            temporal_base_balls=prepared[0];
            acg_scene_detail::temporal_shadow_begin_epoch(temporal_state,temporal_base_balls,temporal_cached_spp);
#ifndef __CUDACC__
            std::memset(temporal_vis.data(),0,temporal_vis.size());
#endif
            if(temporal_batch && sequence_mode) {
                const auto bstart=Clock::now();
                const size_t batch_end=std::min(frames.size(),frame+static_cast<size_t>(temporal_window));
                for(size_t bf=frame+1;bf<batch_end;++bf) {
                    const auto bdata=sequence::load_snapshot(frames[bf].snapshot_path);
                    Balls future_balls{};
                    place_balls(future_balls,time,bdata.data());
                    acg_scene_detail::temporal_shadow_extend_motion(temporal_state,temporal_base_balls,future_balls);
                }
                acg_scene_detail::update_temporal_cells(temporal_cells.data(),temporal_state.gx,temporal_state.gy,temporal_state);
                batch_prep_ms=elapsed_ms(bstart);
            }
        } else {
            temporal_state.store_frame=false;
            if(!temporal_batch) {
                acg_scene_detail::temporal_shadow_extend_motion(temporal_state,temporal_base_balls,prepared[0]);
                acg_scene_detail::update_temporal_cells(temporal_cells.data(),temporal_state.gx,temporal_state.gy,temporal_state);
            }
        }
    }
    const double prepare_ms=elapsed_ms(total_start);
    if (!live_pipe_mode || frame == 0) {
        cerr_line.str("");
        cerr_line.clear();
        cerr_line << "balls=" << (query?query:"scan") << " prepare_ms=" << prepare_ms;
        if(auto_bvh) {
            bvh_overlap_after=acg_scene_detail::bvh_sibling_overlap(trees[poses-1]).overlap_ratio;
            if(!frame && poses==1) bvh_overlap_before=bvh_overlap_after;
            cerr_line << " bvh_decide_ms=" << bvh_decide_ms
                      << " bvh_overlap_before=" << bvh_overlap_before
                      << " bvh_overlap_after=" << bvh_overlap_after
                      << " bvh_rebuilds=" << bvh_rebuilds;
        }
        if(log_penumbra_grid) {
#ifdef __CUDACC__
            if(use_gpu_penumbra) {
                cerr_line << " penumbra_gpu=1";
            } else
#endif
            {
                cerr_line << " penumbra_ms=" << penumbra_ms
                          << " penumbra_cells=" << penumbra_stats.penumbra_cells
                          << " unoccluded_cells=" << penumbra_stats.unoccluded_cells
                          << " fallback_cells=" << penumbra_stats.fallback_cells;
            }
        }
        cerr_line << '\n';
        std::cerr << cerr_line.str();
    }
    const auto cache_start=Clock::now();
    if(const char* setting=std::getenv("ACG_INTERPOLATE"); setting && poses==1) {
        using namespace acg_scene_detail;
        using namespace acg_interpolate;
        const Balls& state=prepared[0];
        Settings config;
        config.spacing=integer(setting,1,64,"interpolation grid spacing");
        cache.assign(count,-1.f);
        const Vec guide_inverse=invdir(camera_guide({},stage).d);
        const Box contact_bounds={state.box.a-grey(contact_distance),state.box.b+grey(contact_distance)};
        auto guide=[&](int x,int y) noexcept {
            const Vec point=camera_plane(x+.5f,y+.5f,w,h,footprint);
            return probe_receiver(camera_guide(point,stage),state,contact_bounds,guide_inverse,stage);
        };
        auto exact=[&](int,int,const Receiver& g) noexcept {
            if(!g.smooth_diffuse) return 0.f;
            return visibility_to_light(g.point+Vec{0,eps,0},point_light_position,state,stage);
        };
        const auto stat=fixed_grid<false,true>(w,h,config,guide,exact,[&](int x,int y,const Receiver&,float value,Source) noexcept {
            cache[size_t(y)*w+x]=value;
        });
        std::cerr << "interpolated=" << stat.interpolated << " pixels=" << count
                  << " cache_ms=" << elapsed_ms(cache_start) << '\n';
    }
    const double cache_ms=elapsed_ms(cache_start);
    float svgf_ball_dx[16]{}, svgf_ball_dy[16]{};
    BallStampRect svgf_gbuf_dirty_rects[32]{};
    int svgf_gbuf_dirty_count=0;
    bool svgf_have_gbuf_dirty=false;
    if(svgf_mode && svgf_have_prev) {
        for(int b=0;b<16;++b) {
            svgf_ball_dx[b]=(prepared[0].c[b].x-svgf_prev_balls.c[b].x)/footprint;
            svgf_ball_dy[b]=((prepared[0].c[b].z-svgf_prev_balls.c[b].z)*acg_scene_detail::camera_cos)/footprint;
        }
    }
    [[maybe_unused]] std::uint8_t svgf_ball_mat_class[16]{};
    float svgf_ball_micro_scale[16]{};
    bool have_ball_mat_class=false;
    if(svgf_mode && ((rt_ball_adapt>=4 && svgf_have_prev) || (svgf_ball_temporal && (svgf_ball_reproj>=5 || svgf_ball_qreproj!=0)))) {
        const float bfp=acg_scene_detail::lo(.30f,footprint/acg_scene_detail::radius);
        // For stage==2 (ball_finishes.h), conductor flags and 6-probe antipodal mean roughness
        // depend only on (slot, stage, bfp, time, from_snapshot, ball_micro_tight) with wide margin
        // from the 0.20/0.40 thresholds. Bypass cache on stage!=2 or live_reset_history.
        if(stage!=2 || live_reset_history ||
           !cached_ball_mat_valid ||
           cached_ball_mat_stage!=stage ||
           cached_ball_mat_footprint!=bfp ||
           cached_ball_mat_time!=time ||
           cached_ball_mat_from_snapshot!=prepared[0].from_snapshot ||
           cached_ball_mat_micro_tight!=ball_micro_tight) {
            constexpr Vec kProbeNormals[6]={
                {1.f,0.f,0.f},{-1.f,0.f,0.f},{0.f,1.f,0.f},{0.f,-1.f,0.f},{0.f,0.f,1.f},{0.f,0.f,-1.f}
            };
            const float med_cond_scale = ball_micro_tight ? 0.40f : 0.80f;
            for(int b=0;b<16;++b) {
                if(stage==2 && acg_scene_detail::is_glass_ball(b)) {
                    cached_ball_mat_class[b]=255u;
                    cached_ball_micro_scale[b]=-1.f;
                    continue;
                }
                acg_scene_detail::Hit bh{};
                bh.mat=acg_scene_detail::Ball;
                bh.id=b;
                float rough_sum=0.f;
                bool is_cond=true;
                for(int k=0;k<6;++k) {
                    bh.normal=kProbeNormals[k];
                    const acg_scene_detail::Material bm=acg_scene_detail::material_ball(bh,prepared[0],time,stage,bfp);
                    if(acg_scene_detail::dot(bm.diffuse,bm.diffuse)>=1.e-4f) is_cond=false;
                    rough_sum+=bm.rough;
                }
                const float mean_rough=rough_sum*(1.f/6.f);
                // Smooth conductors (<=0.20): class 3, micro 0.25; rough conductors: class 2, micro 0.80;
                // glossy dielectrics (<0.40): class 1, micro 1.0; matte dielectrics (>=0.40): class 0, micro 1.0.
                cached_ball_mat_class[b]=static_cast<std::uint8_t>(is_cond ? (mean_rough<0.20f?3u:2u) : (mean_rough>=0.40f?0u:1u));
                cached_ball_micro_scale[b]=is_cond?(mean_rough<0.20f?0.25f:med_cond_scale):1.f;
            }
            cached_ball_mat_valid=true;
            cached_ball_mat_stage=stage;
            cached_ball_mat_footprint=bfp;
            cached_ball_mat_time=time;
            cached_ball_mat_from_snapshot=prepared[0].from_snapshot;
            cached_ball_mat_micro_tight=ball_micro_tight;
        }
        std::memcpy(svgf_ball_mat_class, cached_ball_mat_class, sizeof(svgf_ball_mat_class));
        std::memcpy(svgf_ball_micro_scale, cached_ball_micro_scale, sizeof(svgf_ball_micro_scale));
        have_ball_mat_class=true;
    }
#ifdef __CUDACC__
    const int active_glass_halo = (rt_adaptive && rt_glass_spp > 0) ? rt_glass_halo : 0;
    const int active_ball_halo = (rt_adaptive && rt_ball_spp > 0) ? rt_ball_halo : 0;
    const bool need_device_gbuf = (cuda_svgf != 0) || (rt_adaptive != 0) || (caustics_enabled != 0) || (led_direct_mode > 0);
    const bool use_gpu_rt_adaptive =
        (rt_adaptive != 0 && (spp > 1 || rt_glass_spp > 0 || rt_ball_spp > 0)) ||
        (rt_disocclude > 0);
    double gbuffer_ms = 0.0;
    [[maybe_unused]] size_t dis_uncover_cnt = 0, dis_wake_cnt = 0;
    [[maybe_unused]] acg_svgf::DisoccludeBudget dis_budget{};
    float dis_gpu_ms = 0.f;
    acg_svgf_cuda::DirtyRectPlan gbuf_dirty{};
    acg_svgf_cuda::GpuStampGbufParams gpu_stamp_params{};
    bool run_gpu_stamp_gbuf = false;
    acg_svgf_cuda::GpuStaticSafeParams gpu_ss_params{};
    bool run_gpu_static_safe = false;
    if (need_device_gbuf) {
        const auto gb_start = Clock::now();
        if (!svgf_have_static_gbuf) {
            build_svgf_static_gbuffer(svgf_static_gbuf.data(), w, h, footprint, stage, svgf_spec_demod);
            if (svgf_static_cap)
                build_svgf_static_base_safe(
                    svgf_static_base_safe.data(), svgf_static_gbuf.data(), w, h, footprint,
                    use_penumbra_grid ? penumbra_cells.data() : nullptr,
                    sampling.penumbra.gx, sampling.penumbra.gy, sampling.penumbra.cell_px, penumbra_clip);
            svgf_have_static_gbuf = true;
        }
        BallStampRect prev_rects_copy[16]{};
        BallStampRect prev_halo_rects_copy[16]{};
        const bool had_prev_rects = svgf_have_prev_ball_rects;
        if (had_prev_rects) {
            std::memcpy(prev_rects_copy, svgf_prev_ball_rects, sizeof(prev_rects_copy));
            std::memcpy(prev_halo_rects_copy, svgf_prev_ball_halo_rects, sizeof(prev_halo_rects_copy));
        }
        if (cuda_svgf) {
            const int gpu_ball_albedo_mode =
                (cuda_sample_split && svgf_ball_reproj == 8 && svgf_ball_temporal && svgf_direct_split > 0) ? 3
                : ((svgf_ball_reproj == 7 || svgf_ball_reproj == 8) ? 2 : (svgf_ball_reproj >= 5 ? 1 : 0));
            gpu_stamp_params = acg_svgf_cuda::build_gpu_stamp_gbuf_params(
                device_gbuf.get(), device_static_gbuf.get(), device_balls.get(),
                prepared[0], w, h, footprint, stage,
                prev_rects_copy, svgf_prev_ball_rects, had_prev_rects,
                active_glass_halo, active_ball_halo,
                active_ball_halo ? device_ball_halo.get() : nullptr,
                active_ball_halo ? prev_halo_rects_copy : nullptr,
                active_ball_halo ? svgf_prev_ball_halo_rects : nullptr,
                gpu_ball_albedo_mode, time);
            svgf_have_prev_ball_rects = true;
            run_gpu_stamp_gbuf = true;
        } else {
            stamp_svgf_balls(svgf_gbuf.data(), svgf_static_gbuf.data(), w, h, footprint, prepared[0], stage,
                             svgf_prev_ball_rects, svgf_have_prev_ball_rects, active_glass_halo,
                             nullptr, nullptr, nullptr,
                             active_ball_halo,
                             active_ball_halo ? svgf_ball_halo.data() : nullptr,
                             active_ball_halo ? svgf_prev_ball_halo_rects : nullptr,
                             ((svgf_ball_reproj == 7 || svgf_ball_reproj == 8) ? 2 : (svgf_ball_reproj >= 5 ? 1 : 0)), time);
            gbuf_dirty = acg_svgf_cuda::build_dirty_gbuffer_rects(
                w, h, prev_rects_copy, svgf_prev_ball_rects, 16,
                !cuda_gbuf_uploaded || !had_prev_rects);
        }
        if (!cuda_svgf && had_prev_rects) {
            svgf_gbuf_dirty_count = 0;
            for (int b = 0; b < 16; ++b) {
                const BallStampRect& r = prev_rects_copy[b];
                if (r.x0 <= r.x1 && r.y0 <= r.y1) svgf_gbuf_dirty_rects[svgf_gbuf_dirty_count++] = r;
            }
            for (int b = 0; b < 16; ++b) {
                const BallStampRect& r = svgf_prev_ball_rects[b];
                if (r.x0 <= r.x1 && r.y0 <= r.y1) svgf_gbuf_dirty_rects[svgf_gbuf_dirty_count++] = r;
            }
            svgf_have_gbuf_dirty = (svgf_gbuf_dirty_count > 0);
        }
        if (svgf_static_cap) {
            const bool st_has_prev = cuda_svgf ? cuda_svgf_state.has_prev() : svgf_state.has_prev();
            std::uint16_t moving_ball_mask = 0u;
            if (!svgf_have_prev) {
                moving_ball_mask = 0xFFFFu;
            } else if (svgf_static_penumbra) {
                for (int s = 0; s < 16; ++s) {
                    const float dx = prepared[0].c[s].x - svgf_prev_balls.c[s].x;
                    const float dy = prepared[0].c[s].y - svgf_prev_balls.c[s].y;
                    const float dz = prepared[0].c[s].z - svgf_prev_balls.c[s].z;
                    const float len2 = dx * dx + dy * dy + dz * dz;
                    if (!(len2 <= 1.e-8f)) moving_ball_mask |= static_cast<std::uint16_t>(1u << s);
                }
            }
            const bool do_wake = (cuda_svgf != 0) && (rt_disocclude >= 2) &&
                                 svgf_have_prev && st_has_prev && (stage == 2);
            std::uint16_t wake_on_table_mask = 0u;
            if (do_wake && svgf_static_penumbra >= 2) {
                float prev_c[16][3], curr_c[16][3], ball_r[16];
                for (int b = 0; b < 16; ++b) {
                    prev_c[b][0] = svgf_prev_balls.c[b].x;
                    prev_c[b][1] = svgf_prev_balls.c[b].y;
                    prev_c[b][2] = svgf_prev_balls.c[b].z;
                    curr_c[b][0] = prepared[0].c[b].x;
                    curr_c[b][1] = prepared[0].c[b].y;
                    curr_c[b][2] = prepared[0].c[b].z;
                    ball_r[b] = acg_scene_detail::radius;
                }
                wake_on_table_mask = acg_svgf_cuda::compute_wake_on_table_mask(
                    w, h, footprint, stage, rt_disocclude, true,
                    prev_c, curr_c, ball_r,
                    acg_scene_detail::soft_lamp, acg_scene_detail::point_light_position);
            }
            if (cuda_svgf) {
                gpu_ss_params = acg_svgf_cuda::build_gpu_static_safe_params(
                    device_static_safe.get(), device_base_safe.get(), device_gbuf.get(),
                    cuda_svgf_state.prev_mesh_id(), w, h,
                    prev_rects_copy, svgf_prev_ball_rects, svgf_ball_dx, svgf_ball_dy,
                    use_penumbra_grid ? device_penumbra.get() : nullptr,
                    (use_penumbra_grid && svgf_have_prev_penumbra) ? device_prev_penumbra_unocc.get() : nullptr,
                    sampling.penumbra.gx, sampling.penumbra.gy, sampling.penumbra.cell_px,
                    frame > 0 && svgf_have_prev && had_prev_rects && st_has_prev, penumbra_clip,
                    svgf_static_penumbra,
                    (use_penumbra_grid && svgf_static_penumbra && svgf_have_prev_blocker_mask &&
                     svgf_prev_blocker_mask.size() == penumbra_cells.size())
                        ? device_prev_blocker_mask.get() : nullptr,
                    moving_ball_mask,
                    active_ball_halo ? device_ball_halo.get() : nullptr,
                    do_wake, wake_on_table_mask, stage,
                    active_ball_halo ? svgf_prev_ball_halo_rects : nullptr);
                run_gpu_static_safe = true;
            } else {
                build_svgf_static_safe(
                    svgf_static_safe.data(), svgf_static_base_safe.data(), svgf_gbuf.data(),
                    svgf_state.prev_mesh_id(), w, h,
                    prev_rects_copy, svgf_prev_ball_rects, svgf_ball_dx, svgf_ball_dy,
                    use_penumbra_grid ? penumbra_cells.data() : nullptr,
                    (use_penumbra_grid && svgf_have_prev_penumbra) ? svgf_prev_penumbra_unocc.data() : nullptr,
                    sampling.penumbra.gx, sampling.penumbra.gy, sampling.penumbra.cell_px,
                    frame > 0 && svgf_have_prev && had_prev_rects && st_has_prev, penumbra_clip,
                    svgf_static_penumbra,
                    (use_penumbra_grid && svgf_static_penumbra && svgf_have_prev_blocker_mask &&
                     svgf_prev_blocker_mask.size() == penumbra_cells.size())
                        ? svgf_prev_blocker_mask.data() : nullptr,
                    moving_ball_mask,
                    active_ball_halo ? svgf_ball_halo.data() : nullptr,
                    do_wake, wake_on_table_mask, stage,
                    active_ball_halo ? svgf_prev_ball_halo_rects : nullptr);
            }
        }
        gbuffer_ms = elapsed_ms(gb_start);
    }
    const auto upload_start=Clock::now();
    if(use_tree && !device_trees) device_trees.alloc(poses);
    if(!cache.empty() && !device_cache) device_cache.alloc(count);
    if(cuda_timing) CUDA_CHECK(cudaEventRecord(ev_upload_begin));
    if(use_tree) {
        std::memcpy(pinned_trees.get(), trees, poses * sizeof(BallBVH));
        CUDA_CHECK(cudaMemcpyAsync(device_trees.get(), pinned_trees.get(),
                                   poses * sizeof(BallBVH), cudaMemcpyHostToDevice, 0));
    }
    for(unsigned i=0;i<poses;++i) {
        pinned_balls.get()[i] = prepared[i];
        pinned_balls.get()[i].tree = use_tree ? (device_trees.get() + i) : nullptr;
    }
    CUDA_CHECK(cudaMemcpyAsync(device_balls.get(), pinned_balls.get(),
                               poses * sizeof(Balls), cudaMemcpyHostToDevice, 0));
    if (wavefront_active) {
        cuda_wf_state.upload_pose_async(prepared[0], use_tree ? &trees[0] : nullptr, 0);
    }
    bool caustics_async_launched = false;
    if (caustics_enabled && stream_glass && anchor_spp == 0) {
        // Overlap caustic photon tracing + 5-tap separable blur (~0.47ms @ 1M) on stream_glass
        // concurrently with penumbra/gbuf/static_safe/disocclude/led_direct/neyman (~0.9ms) on stream 0!
        CUDA_CHECK(cudaEventRecord(ev_balls_uploaded, 0));
        CUDA_CHECK(cudaStreamWaitEvent(stream_glass, ev_balls_uploaded, 0));
        if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_caustic_begin, stream_glass));
        cuda_caustic_state.trace_and_filter_async(
            device_balls.get(), prepared[0], caustic_photons, 0x51a7c31du, stream_glass, caustic_secondary, time);
        CUDA_CHECK(cudaGetLastError());
        if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_caustic_end, stream_glass));
        CUDA_CHECK(cudaEventRecord(ev_caustic_done, stream_glass));
        caustics_async_launched = true;
    }
    if(filter_preview)
        CUDA_CHECK(cudaMemcpy(device_preview_mask.get(),preview_mask.get(),count,cudaMemcpyHostToDevice));
    if(use_penumbra_grid) {
        if(use_gpu_penumbra) {
            if(!cuda_penumbra_static_uploaded) {
                CUDA_CHECK(cudaMemcpyAsync(device_penumbra.get(), penumbra_cells.data(),
                                           penumbra_cells.size() * sizeof(acg_scene_detail::PenumbraCell),
                                           cudaMemcpyHostToDevice, 0));
                cuda_penumbra_static_uploaded = true;
            }
            const std::size_t ncells = static_cast<std::size_t>(sampling.penumbra.gx) * static_cast<std::size_t>(sampling.penumbra.gy);
            if (ncells > 0u) {
                const unsigned pblocks = static_cast<unsigned>((ncells + 127u) / 128u);
                const bool save_prev_pen = svgf_static_cap && svgf_have_prev_penumbra;
                update_penumbra_balls_gpu_kernel<<<pblocks, 128u, 0, 0>>>(
                    device_penumbra.get(), sampling.penumbra.gx, sampling.penumbra.gy,
                    device_balls.get(),
                    analytic_mode != acg_scene_detail::AnalyticMode::Off || svgf_static_penumbra != 0,
                    penumbra_clip && svgf_static_cap != 0,
                    w, h, penumbra_cell_px, footprint,
                    save_prev_pen,
                    save_prev_pen ? device_prev_penumbra_unocc.get() : nullptr,
                    (save_prev_pen && svgf_static_penumbra) ? device_prev_blocker_mask.get() : nullptr);
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(device_penumbra.get(),penumbra_cells.data(),
                                       penumbra_cells.size()*sizeof(acg_scene_detail::PenumbraCell),
                                       cudaMemcpyHostToDevice, 0));
        }
    }
    if(poses==1 && device_primary_ball_tiles) {
        if(use_gpu_ball_tiles) {
            const std::size_t ntiles = static_cast<std::size_t>(primary_ball_gx) * static_cast<std::size_t>(primary_ball_gy);
            if (ntiles > 0u) {
                const unsigned btblocks = static_cast<unsigned>((ntiles + 127u) / 128u);
                build_primary_ball_tile_mask_gpu_kernel<<<btblocks, 128u, 0, 0>>>(
                    device_primary_ball_tiles.get(), w, h, footprint, stage, device_balls.get());
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(device_primary_ball_tiles.get(),primary_ball_tiles.data(),
                                       primary_ball_tiles.size()*sizeof(std::uint16_t),
                                       cudaMemcpyHostToDevice, 0));
        }
    }
    if(temporal_window>1 && (!temporal_state.store_frame || temporal_batch))
        CUDA_CHECK(cudaMemcpy(device_temporal_cells.get(),temporal_cells.data(),
                              temporal_cells.size()*sizeof(acg_scene_detail::TemporalCellMask),
                              cudaMemcpyHostToDevice));
    if(!cache.empty())
        CUDA_CHECK(cudaMemcpy(device_cache.get(),cache.data(),count*sizeof(float),cudaMemcpyHostToDevice));
    if(need_device_gbuf) {
        if(run_gpu_stamp_gbuf) {
            if(!cuda_static_gbuf_uploaded) {
                CUDA_CHECK(cudaMemcpyAsync(device_static_gbuf.get(), svgf_static_gbuf.data(),
                                           count * sizeof(acg_svgf::GBufferPixel), cudaMemcpyHostToDevice, 0));
                if(active_ball_halo)
                    CUDA_CHECK(cudaMemsetAsync(device_ball_halo.get(), 0, count * sizeof(std::uint8_t), 0));
                cuda_static_gbuf_uploaded = true;
            }
            acg_svgf_cuda::gpu_stamp_gbuf_kernel<0><<<tile_grid_dim, tile_block>>>(gpu_stamp_params);
            CUDA_CHECK(cudaGetLastError());
            cuda_gbuf_uploaded = true;
        } else {
            CUDA_CHECK(acg_svgf_cuda::upload_dirty_gbuffer_cuda(
                device_gbuf.get(), svgf_gbuf.data(), w, h, gbuf_dirty, 0));
            cuda_gbuf_uploaded = true;
            if(active_ball_halo)
                CUDA_CHECK(cudaMemcpyAsync(device_ball_halo.get(), svgf_ball_halo.data(),
                                           count * sizeof(std::uint8_t), cudaMemcpyHostToDevice, 0));
        }
        if(run_gpu_static_safe) {
            if(!cuda_base_safe_uploaded) {
                CUDA_CHECK(cudaMemcpyAsync(device_base_safe.get(), svgf_static_base_safe.data(),
                                           count * sizeof(std::uint8_t), cudaMemcpyHostToDevice, 0));
                cuda_base_safe_uploaded = true;
            }
            if(use_penumbra_grid && !use_gpu_penumbra && svgf_have_prev_penumbra) {
                CUDA_CHECK(cudaMemcpyAsync(device_prev_penumbra_unocc.get(), svgf_prev_penumbra_unocc.data(),
                                           svgf_prev_penumbra_unocc.size() * sizeof(std::uint8_t),
                                           cudaMemcpyHostToDevice, 0));
                if(svgf_static_penumbra && svgf_have_prev_blocker_mask &&
                   svgf_prev_blocker_mask.size() == penumbra_cells.size()) {
                    CUDA_CHECK(cudaMemcpyAsync(device_prev_blocker_mask.get(), svgf_prev_blocker_mask.data(),
                                               svgf_prev_blocker_mask.size() * sizeof(std::uint16_t),
                                               cudaMemcpyHostToDevice, 0));
                }
            }
            acg_svgf_cuda::gpu_build_static_safe_kernel<0><<<tile_grid_dim, tile_block>>>(gpu_ss_params);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if(cuda_timing) CUDA_CHECK(cudaEventRecord(ev_upload_end));
    const double upload_ms=elapsed_ms(upload_start);
    const bool has_prev_dis = (cuda_svgf != 0) && svgf_have_prev && cuda_svgf_state.has_prev();
    if (cuda_svgf && rt_disocclude > 0) {
        float prev_c[16][3], curr_c[16][3], ball_r[16];
        for (int b = 0; b < 16; ++b) {
            prev_c[b][0] = svgf_prev_balls.c[b].x;
            prev_c[b][1] = svgf_prev_balls.c[b].y;
            prev_c[b][2] = svgf_prev_balls.c[b].z;
            curr_c[b][0] = prepared[0].c[b].x;
            curr_c[b][1] = prepared[0].c[b].y;
            curr_c[b][2] = prepared[0].c[b].z;
            ball_r[b] = acg_scene_detail::radius;
        }
        cuda_svgf_state.classify_disocclude_async(
            device_gbuf.get(), footprint, stage, rt_disocclude, svgf_have_prev,
            prev_c, curr_c, ball_r,
            acg_scene_detail::soft_lamp, acg_scene_detail::point_light_position,
            svgf_static_cap ? device_static_safe.get() : nullptr,
            spp, rt_wake_spp,
            0, ev_dis_begin, ev_dis_end);
        (void)dis_uncover_cnt;
        (void)dis_wake_cnt;
        (void)dis_budget;
    }
    double pilot_ms=0.0, alloc_ms=0.0;
    float pilot_gpu_ms=0.f;
    acg_adaptive::AllocationSummary adaptive_summary{};
    if(adaptive_mode!=acg_adaptive::Mode::Off) {
        const auto pilot_start=Clock::now();
        const u32 pilot_seed=mix_bits(frame_seed^0x51a7c3d9u);
        const acg_launch::CudaFrameParams pilot_fp = make_cuda_frame_params(
            device.get(), device_pilot_stats.get(), nullptr, count, w, h, footprint, stage,
            adaptive_pilot_spp, device_balls.get(), poses, pilot_seed, device_cache.get(), sampling);
        if(cuda_timing) CUDA_CHECK(cudaEventRecord(ev_pilot_begin));
        pilot_pixel_stats<<<tile_grid_dim, tile_block>>>(pilot_fp);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(host_pilot_stats.data(),device_pilot_stats.get(),count*sizeof(float2),cudaMemcpyDeviceToHost));
        if(cuda_timing) {
            CUDA_CHECK(cudaEventRecord(ev_pilot_end));
            CUDA_CHECK(cudaEventSynchronize(ev_pilot_end));
            CUDA_CHECK(cudaEventElapsedTime(&pilot_gpu_ms, ev_pilot_begin, ev_pilot_end));
        }
        pilot_ms=elapsed_ms(pilot_start);
        const auto alloc_start=Clock::now();
        for(int ty=0;ty<adaptive_ty;++ty) {
            const int y0=ty*adaptive_tile_px, y1=std::min(h,y0+adaptive_tile_px);
            for(int tx=0;tx<adaptive_tx;++tx) {
                const int x0=tx*adaptive_tile_px, x1=std::min(w,x0+adaptive_tile_px);
                double lsum=0.0, vsum=0.0;
                int npix=0;
                for(int y=y0;y<y1;++y) for(int x=x0;x<x1;++x) {
                    const float2 st=host_pilot_stats[size_t(y)*w+x];
                    lsum+=st.x; vsum+=st.y; ++npix;
                }
                auto& tile=adaptive_tiles[size_t(ty)*adaptive_tx+tx];
                tile={npix?lsum/npix:0.0,npix?vsum/npix:0.0,npix,0};
            }
        }
        adaptive_summary=acg_adaptive::allocate_tile_spp(adaptive_tiles,adaptive_mode,spp,adaptive_pilot_spp);
        for(size_t i=0;i<adaptive_tiles.size();++i) adaptive_tile_spp[i]=adaptive_tiles[i].allocated_spp;
        CUDA_CHECK(cudaMemcpy(device_adaptive_spp.get(),adaptive_tile_spp.data(),
                              adaptive_tile_spp.size()*sizeof(int),cudaMemcpyHostToDevice));
        alloc_ms=elapsed_ms(alloc_start);
        if(adaptive_dump && *adaptive_dump) {
            const std::string dump_path=sequence_mode?(std::string(adaptive_dump)+".f"+std::to_string(frame)+".csv"):std::string(adaptive_dump);
            acg_adaptive::dump_tile_csv(dump_path,adaptive_tx,adaptive_ty,adaptive_tile_px,w,h,adaptive_tiles);
        }
        std::cerr << "adaptive=" << (adaptive_mode==acg_adaptive::Mode::Luminance?"luminance":"variance")
                  << " pilot_spp=" << adaptive_pilot_spp << " tile_px=" << adaptive_tile_px
                  << " pilot_ms=" << pilot_ms << " alloc_ms=" << alloc_ms
                  << " min_spp=" << adaptive_summary.min_spp << " max_spp=" << adaptive_summary.max_spp
                  << " avg_total_spp=" << adaptive_summary.avg_total_spp << '\n';
    }
    int cuda_glass_cap[2] = {0, 0};
    int cuda_glass_cap_extra[2] = {0, 0};
    int cuda_ball_cap[16]{};
    std::uint16_t rt_static_ball_mask = 0u;
    std::uint16_t cuda_rt_ball_spp_table[16]{};
    const std::uint16_t* cuda_rt_ball_spp_table_ptr = nullptr;
    if (svgf_mode && (svgf_glass_temporal || svgf_ball_temporal) &&
        (cuda_svgf || (rt_static_ball_spp > 0 && svgf_ball_temporal && svgf_have_prev))) {
        float curr_c[16][3], prev_c[16][3];
        for (int b = 0; b < 16; ++b) {
            curr_c[b][0] = prepared[0].c[b].x;
            curr_c[b][1] = prepared[0].c[b].y;
            curr_c[b][2] = prepared[0].c[b].z;
            prev_c[b][0] = svgf_prev_balls.c[b].x;
            prev_c[b][1] = svgf_prev_balls.c[b].y;
            prev_c[b][2] = svgf_prev_balls.c[b].z;
        }
        if (cuda_svgf && svgf_glass_temporal) {
            acg_svgf::compute_glass_temporal_caps(
                cuda_glass_cap, curr_c, prev_c, svgf_have_prev, footprint,
                8, 0.015f, 10.f * acg_scene_detail::radius, svgf_ball_reproj == 8);
            if constexpr (acg_svgf::kHasExtraGlassBalls) {
                acg_svgf::compute_extra_glass_temporal_caps(
                    cuda_glass_cap_extra, curr_c, prev_c, svgf_have_prev, footprint,
                    8, 0.015f, 10.f * acg_scene_detail::radius, svgf_ball_reproj == 8);
            }
        }
        if (svgf_ball_temporal) {
            acg_svgf::compute_ball_temporal_caps(
                cuda_ball_cap, curr_c, prev_c, svgf_have_prev, footprint,
                svgf_ball_reproj >= 1 ? 16 : 8, 0.015f, 2.5f * acg_scene_detail::radius,
                svgf_ball_reproj >= 5 ? 8.0f * acg_scene_detail::radius
                    : (svgf_ball_reproj >= 3 ? 6.0f * acg_scene_detail::radius : 0.f));
            if (rt_static_ball_spp > 0 && svgf_have_prev) {
                for (int b = 0; b < 16; ++b) {
                    if (!acg_scene_detail::is_glass_ball(b) && cuda_ball_cap[b] >= 8)
                        rt_static_ball_mask |= static_cast<std::uint16_t>(1u << b);
                }
            }
        }
    }
    if (cuda_svgf && svgf_have_prev && rt_ball_adapt > 0) {
        const std::uint16_t rt_glass_mask = (stage == 2)
            ? static_cast<std::uint16_t>(acg_scene_detail::kGlassSlotMask)
            : 0u;
        int rt_glass_cap4[4] = {8, 8, 8, 8};
        if constexpr (acg_svgf::kHasExtraGlassBalls) {
            // Ascending slot order matching compute_rt_ball_spp_table: slots {1, 6, 9, 14}.
            rt_glass_cap4[0] = cuda_glass_cap_extra[0];
            rt_glass_cap4[1] = cuda_glass_cap[0];
            rt_glass_cap4[2] = cuda_glass_cap[1];
            rt_glass_cap4[3] = cuda_glass_cap_extra[1];
        } else {
            rt_glass_cap4[0] = cuda_glass_cap[0];
            rt_glass_cap4[1] = cuda_glass_cap[1];
        }
        acg_svgf::compute_rt_ball_spp_table(
            cuda_rt_ball_spp_table, svgf_ball_dx, svgf_ball_dy,
            svgf_ball_temporal ? cuda_ball_cap : nullptr,
            svgf_have_prev, rt_ball_adapt, spp,
            rt_ball_spp, rt_static_ball_spp, rt_glass_spp,
            svgf_ball_temporal != 0, svgf_ball_reproj, rt_glass_mask,
            have_ball_mat_class ? svgf_ball_mat_class : nullptr,
            svgf_glass_temporal ? rt_glass_cap4 : nullptr);
        cuda_rt_ball_spp_table_ptr = cuda_rt_ball_spp_table;
    }
    CUDA_CHECK(cudaEventRecord(begin));
    if(temporal_window>1 && temporal_state.store_frame)
        CUDA_CHECK(cudaMemset(device_temporal_vis.get(),0,count*temporal_pixel_stride));
    bool caustic_felt_shaded_async = false;
    bool led_analytic_async_launched = false;
    bool ran_separate_led_merge = false;
    if(anchor_spp) {
        const Grid fine_grid={fine.get(),nx,ny},coarse_grid={coarse.get(),cx,cy};
        const unsigned fine_blocks=(nx*ny+threads-1)/threads;
        sample_felt_anchors<<<fine_blocks,threads>>>(fine.get(),nx,ny,w,h,footprint,anchor_spp,frame_seed,device_balls.get(),sampling.random_light);
        CUDA_CHECK(cudaGetLastError());
        coarsen_felt<<<(cx*cy+threads-1)/threads,threads>>>(coarse.get(),cx,cy,fine_grid);
        CUDA_CHECK(cudaGetLastError());
        blend_felt<<<fine_blocks,threads>>>(fine.get(),nx,ny,coarse_grid);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(felt_end));
        const acg_launch::CudaFrameParams felt_fp = make_cuda_frame_params(
            device.get(), nullptr, nullptr, count, w, h, footprint, stage, felt_spp,
            device_balls.get(), poses, frame_seed, nullptr, sampling, fine_grid);
        const acg_launch::CudaFrameParams fallback_fp = make_cuda_frame_params(
            device.get(), nullptr, nullptr, count, w, h, footprint, stage, spp,
            device_balls.get(), poses, frame_seed, nullptr, sampling, fine_grid);
        // Separate the two paths so their shaders don't spill into a single
        // oversized kernel. Every pixel belongs to exactly one dispatch.
        if(use_tree) {
            render_pixels<true,PixelPass::Felt><<<tile_grid_dim,tile_block>>>(felt_fp);
            CUDA_CHECK(cudaGetLastError());
            render_pixels<true,PixelPass::Fallback><<<tile_grid_dim,tile_block>>>(fallback_fp);
        } else {
            render_pixels<false,PixelPass::Felt><<<tile_grid_dim,tile_block>>>(felt_fp);
            CUDA_CHECK(cudaGetLastError());
            render_pixels<false,PixelPass::Fallback><<<tile_grid_dim,tile_block>>>(fallback_fp);
        }
    } else {
        const int cuda_frame_parity = static_cast<int>((rt_amortize == 2 ? (frame >> 1) : frame) & 1u);
        const int cuda_amort_target4 = static_cast<int>(((frame & 1u) << 1) | ((frame >> 1) & 1u));
        const float cuda_amort_hist_min = (rt_amortize == 2) ? 20.f : 12.f;
        // Trace base static pixels (<= min(spp, 4)) directly in Pass-1 registers without atomic
        // hot_samples queue contention; only elevated pixels (balls/wakes > split_thresh) & glass split.
        const int neyman_max_tile_spp = (spp >= 3) ? std::min(spp, 4) : 2;
        const int split_thresh = neyman_active ? neyman_max_tile_spp : ((spp <= 1) ? 1 : std::min(spp, 4));
        const int pca_eff_anchor_spp = pca_active ? acg_pca::effective_anchor_spp(pca_opt, spp, svgf_mode) : 0;
        if (pca_active) {
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_pca_cls_begin, 0));
            cuda_pca_state.classify_async(
                prepared[0],
                (svgf_mode && svgf_have_prev) ? &svgf_prev_balls : nullptr,
                pca_opt.guard,
                (cuda_svgf && rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.disocclude_data() : nullptr,
                0,
                pca_opt.pca_plus,
                live_reset_history);
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_pca_cls_end, 0));
        }
        if (caustics_enabled) {
            if (!caustics_async_launched) {
                if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_caustic_begin, 0));
                cuda_caustic_state.trace_and_filter_async(
                    device_balls.get(), prepared[0], caustic_photons, 0x51a7c31du, 0, caustic_secondary, time);
                CUDA_CHECK(cudaGetLastError());
                if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_caustic_end, 0));
            }
            acg_caustic::CudaCausticState::sync_secondary_view_async(
                cuda_caustic_state.last_has_entries ? cuda_caustic_state.d_map : nullptr,
                caustic_secondary, owen_sobol, 0);
        } else if (owen_sobol != 0 || frame == 0) {
            acg_caustic::CudaCausticState::sync_secondary_view_async(nullptr, 0, owen_sobol, 0);
        }
        if (led_direct_mode > 0) {
            const std::uint8_t* const ld_halo = (use_gpu_rt_adaptive && active_ball_halo) ? device_ball_halo.get() : nullptr;
            const std::uint8_t* const ld_dis = (cuda_svgf && rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.disocclude_data() : nullptr;
            const std::uint8_t* const ld_ewake = (cuda_svgf && rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.edge_wake_mask_data() : nullptr;
            const bool overlap_led_analytic = wavefront_active && (led_direct_mode == 1) &&
                stream_glass && ev_led_ready && ev_led_done &&
                cuda_led_direct.is_static_baked(acg_led_direct::Mode::AnalyticRatio);
            if (overlap_led_analytic) {
                // Compute led_owned (~0.03 ms) on Stream 0 so neyman & wavefront proceed immediately,
                // then overlap eval_led_analytic_kernel (~0.51 ms) on stream_glass concurrently with wavefront!
                cuda_led_direct.compute_owned_async(
                    device_gbuf.get(), ld_halo, 0, led_seam_relax != 0);
                CUDA_CHECK(cudaEventRecord(ev_led_ready, 0));
                CUDA_CHECK(cudaStreamWaitEvent(stream_glass, ev_led_ready, 0));
                if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_led_begin, stream_glass));
                cuda_led_direct.run_analytic_async(
                    device_balls.get(), device_gbuf.get(), ld_halo, ld_dis, ld_ewake,
                    static_cast<std::uint32_t>(frame), frame_seed, stream_glass,
                    led_seam_relax != 0, /*owned_precomputed=*/true);
                if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_led_end, stream_glass));
                CUDA_CHECK(cudaEventRecord(ev_led_done, stream_glass));
                led_analytic_async_launched = true;
            } else {
                if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_led_begin, 0));
                if (led_direct_mode == 1) {
                    cuda_led_direct.run_analytic_async(
                        device_balls.get(), device_gbuf.get(), ld_halo, ld_dis, ld_ewake,
                        static_cast<std::uint32_t>(frame), frame_seed, 0, led_seam_relax != 0);
                } else {
                    cuda_led_direct.run_restir_async(
                        device_balls.get(), device_gbuf.get(), ld_halo, ld_dis, ld_ewake,
                        static_cast<std::uint32_t>(frame), frame_seed, 0, led_seam_relax != 0);
                }
                if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_led_end, 0));
            }
        }
        const int eff_rt_amortize = (cuda_svgf && rt_amortize && (has_prev_dis || cuda_svgf_state.has_prev())) ? rt_amortize : 0;
        acg_neyman::NeymanPlanView neyman_view{};
        if (neyman_active) {
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_neyman_begin, 0));
            acg_neyman::NeymanParams np{};
            np.gbuf = device_gbuf.get();
            np.prev_hist = cuda_svgf_state.prev_history();
            np.prev_direct_hist = (svgf_direct_split > 0 && cuda_svgf_state.has_prev())
                ? cuda_svgf_state.direct_history() : nullptr;
            np.disocclude = (rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.disocclude_data() : nullptr;
            np.led_owned = (led_direct_mode > 0) ? cuda_led_direct.device_led_owned() : nullptr;
            np.static_safe = svgf_static_cap ? device_static_safe.get() : nullptr;
            np.dis_budget_dev = (rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.disocclude_budget_device() : nullptr;
            np.w = w;
            np.h = h;
            np.base_spp = spp;
            np.max_tile_spp = neyman_max_tile_spp;
            np.max_hot_spp = (spp >= 3) ? 8 : 6;
            np.target_budget_ratio = (neyman_budget > 0.f) ? neyman_budget : (spp >= 3 ? 0.90f : 0.85f);
            np.has_prev = cuda_svgf_state.has_prev() ? 1u : 0u;
            np.fix_spp3_cliff = 1u;
            np.amort_align = (neyman_amort_align != 0 && eff_rt_amortize >= 3) ? 1u : 0u;
            if (neyman_kpcn_var > 0.f && kpcn_enabled == 2 && cuda_svgf_state.has_prev()) {
                np.kpcn_var = cuda_svgf_state.prev_var_pong();
                np.kpcn_var_weight = neyman_kpcn_var;
            }
            neyman_view = cuda_neyman_state.plan_async(np, 0);
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_neyman_end, 0));
        }
        const bool use_ball_spec_split = (cuda_svgf != 0 && cuda_sample_split != 0 && svgf_ball_reproj == 8 && svgf_ball_temporal != 0 && svgf_direct_split > 0);
        char* const split_ctr_bytes = (cuda_sample_split && !wavefront_active)
            ? reinterpret_cast<char*>(device_split_counters.get()) : nullptr;
        const bool use_pca_decay = pca_active && (pca_opt.pca_plus >= 1) && (pca_decay != 0) &&
            (cuda_pca_state.d_tile_converged != nullptr) && (cuda_pca_state.d_grid_tile_id != nullptr);
        const acg_launch::CudaFrameParams frame_fp = make_cuda_frame_params(
            device.get(), nullptr, device_linear_hdr.get(), count, w, h, footprint, stage, spp,
            device_balls.get(), poses, frame_seed, device_cache.get(), sampling, {},
            device_temporal_vis.get(), temporal_state,
            (use_gpu_rt_adaptive || (cuda_svgf && svgf_direct_split) || led_direct_mode > 0) ? device_gbuf.get() : nullptr,
            (use_gpu_rt_adaptive && active_ball_halo) ? device_ball_halo.get() : nullptr,
            use_gpu_rt_adaptive ? rt_adaptive : 0,
            use_gpu_rt_adaptive ? rt_glass_spp : 0,
            use_gpu_rt_adaptive ? rt_ball_spp : 0,
            (cuda_svgf && rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.disocclude_data() : nullptr,
            0, 0,
            use_gpu_rt_adaptive ? rt_static_ball_spp : 0,
            use_gpu_rt_adaptive ? rt_static_ball_mask : static_cast<std::uint16_t>(0u),
            (cuda_svgf && svgf_direct_split) ? device_direct_hdr.get() : nullptr,
            use_gpu_rt_adaptive ? cuda_rt_ball_spp_table_ptr : nullptr,
            (cuda_svgf && svgf_direct_split >= 3),
            (cuda_svgf && rt_amortize && svgf_static_cap) ? device_static_safe.get() : nullptr,
            (cuda_svgf && rt_amortize) ? cuda_svgf_state.prev_history() : nullptr,
            device_amort_qmc_cnt.get(),
            eff_rt_amortize,
            cuda_amort_target4, cuda_frame_parity, cuda_amort_hist_min,
            (poses == 1 && device_primary_ball_tiles) ? device_primary_ball_tiles.get() : nullptr,
            (poses == 1 && device_primary_ball_tiles) ? primary_ball_gx : 0,
            (poses == 1 && device_primary_ball_tiles) ? primary_ball_gy : 0,
            (cuda_svgf && rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.disocclude_budget_device() : nullptr,
            cuda_sample_split ? device_hot_samples.get() : nullptr,
            split_ctr_bytes ? reinterpret_cast<unsigned long long*>(split_ctr_bytes + offsetof(SplitQueueCounters, hot_count)) : nullptr,
            split_ctr_bytes ? reinterpret_cast<unsigned int*>(split_ctr_bytes + offsetof(SplitQueueCounters, hot_cursor)) : nullptr,
            cuda_sample_split ? hot_sample_capacity : 0u,
            (cuda_sample_split || wavefront_active) ? split_thresh : 0,
            cuda_sample_split ? device_glass_samples.get() : nullptr,
            split_ctr_bytes ? reinterpret_cast<unsigned long long*>(split_ctr_bytes + offsetof(SplitQueueCounters, glass_count)) : nullptr,
            split_ctr_bytes ? reinterpret_cast<unsigned int*>(split_ctr_bytes + offsetof(SplitQueueCounters, glass_cursor)) : nullptr,
            cuda_sample_split ? glass_sample_capacity : 0u,
            pca_active ? cuda_pca_state.d_pixel_role : nullptr,
            pca_active ? cuda_pca_state.d_fallback_pixels : nullptr,
            pca_active ? cuda_pca_state.d_fallback_count : nullptr,
            pca_active ? cuda_pca_state.d_fallback_cursor : nullptr,
            pca_eff_anchor_spp,
            pca_active ? cuda_pca_state.fallback_cap : 0u,
            (cuda_svgf && svgf_direct_split >= 5),
            (cuda_svgf && rt_disocclude > 0 && has_prev_dis) ? cuda_svgf_state.edge_wake_mask_data() : nullptr,
            split_ctr_bytes ? reinterpret_cast<unsigned int*>(split_ctr_bytes + offsetof(SplitQueueCounters, overflow_count)) : nullptr,
            pca_anchor_edge_all != 0,
            (led_direct_mode > 0) ? cuda_led_direct.device_led_owned() : nullptr,
            ball_inee != 0,
            led_direct_mode,
            use_pca_decay ? cuda_pca_state.d_tile_converged : nullptr,
            use_pca_decay ? cuda_pca_state.d_grid_tile_id : nullptr,
            use_pca_decay ? cuda_pca_state.tile_px : 0,
            use_pca_decay ? cuda_pca_state.grid_nx : 0,
            use_pca_decay ? cuda_pca_state.grid_ny : 0,
            neyman_active ? neyman_view.tile_pass1_spp : nullptr,
            neyman_active ? neyman_view.px_hot_spp : nullptr,
            neyman_active ? neyman_view.tile_nx : 0,
            (cuda_svgf && svgf_direct_split >= 6),
            use_ball_spec_split,
            (cuda_svgf && svgf_direct_split >= 7),
            ball_rr_start);
        if (caustics_async_launched && !wavefront_active) {
            // Ensure caustic photon map is ready before path tracing secondary queries (already done behind led+neyman).
            CUDA_CHECK(cudaStreamWaitEvent(0, ev_caustic_done, 0));
        }
        if (wavefront_active) {
            const dim3 wf_grid_dim = (frame_fp.rt_amortize_mode >= 3) ? amort_grid_dim : tile_grid_dim;
            if (caustics_enabled && cuda_svgf && !acg_scene_detail::glass_core_light_enabled &&
                device_caustic_hdr.get() != nullptr) {
                CUDA_CHECK(cudaEventRecord(ev_split_mid, 0));
                CUDA_CHECK(cudaStreamWaitEvent(stream_glass, ev_split_mid, 0));
                cuda_caustic_state.shade_felt_async(
                    w, h, footprint, device_gbuf.get(), device_caustic_hdr.get(), false, svgf_spec_demod > 0, stream_glass);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(ev_glass_done, stream_glass));
                caustic_felt_shaded_async = true;
            }
            int wf_spp_hint = std::max({spp, rt_ball_spp, rt_glass_spp, rt_static_ball_spp, rt_wake_spp, 4});
            if (use_gpu_rt_adaptive && cuda_rt_ball_spp_table_ptr) {
                for (int b = 0; b < 16; ++b) {
                    wf_spp_hint = std::max(wf_spp_hint, static_cast<int>(cuda_rt_ball_spp_table_ptr[b]));
                }
            }
            if (neyman_active) {
                wf_spp_hint = std::max({wf_spp_hint, neyman_max_tile_spp, (spp >= 3) ? 8 : 6});
            }
            cuda_wf_state.ensure(w, h, prop.multiProcessorCount, frame_fp.spp);
            cuda_wf_state.trace_frame_async(
                frame_fp, wf_grid_dim, tile_block,
                wf_spp_hint, 0,
                caustics_async_launched ? static_cast<cudaEvent_t>(ev_caustic_done) : nullptr);
            CUDA_CHECK(cudaGetLastError());
        } else if (cuda_sample_split) {
            CUDA_CHECK(cudaMemsetAsync(device_split_counters.get(), 0, sizeof(SplitQueueCounters), 0));
            constexpr unsigned hot_block_threads = static_cast<unsigned>(ACG_CUDA_HOT_BLOCK_THREADS);
            const dim3 hot_block(hot_block_threads);
            const unsigned hot_blocks = static_cast<unsigned>(std::max(
                1, prop.multiProcessorCount * ACG_CUDA_HOT_MIN_BLOCKS));
            constexpr unsigned glass_block_threads = static_cast<unsigned>(ACG_CUDA_GLASS_BLOCK_THREADS);
            const dim3 glass_block(glass_block_threads);
            const unsigned glass_blocks = static_cast<unsigned>(std::max(
                1, prop.multiProcessorCount * ACG_CUDA_GLASS_MIN_BLOCKS));
            const dim3 split_grid_dim = (frame_fp.rt_amortize_mode >= 3) ? amort_grid_dim : tile_grid_dim;
            if (pca_active)
                render_pixels_split_fast<true, true><<<split_grid_dim, tile_block>>>(frame_fp);
            else
                render_pixels_split_fast<true, false><<<split_grid_dim, tile_block>>>(frame_fp);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_split_mid, 0));
            CUDA_CHECK(cudaStreamWaitEvent(stream_glass, ev_split_mid, 0));
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_glass_begin, stream_glass));
            render_hot_samples<true, true><<<glass_blocks, glass_block, 0, stream_glass>>>(frame_fp);
            CUDA_CHECK(cudaGetLastError());
            finalize_hot_samples_cv<true><<<glass_blocks, glass_block, 0, stream_glass>>>(frame_fp);
            CUDA_CHECK(cudaGetLastError());
            if (caustics_enabled && cuda_svgf && !acg_scene_detail::glass_core_light_enabled &&
                device_caustic_hdr.get() != nullptr) {
                // Caustic map + gbuf are already ready before Pass1; shade Felt caustics on stream_glass
                // concurrently with P2_Hot on stream 0 (eliminates serial post-end GPU gap).
                cuda_caustic_state.shade_felt_async(
                    w, h, footprint, device_gbuf.get(), device_caustic_hdr.get(), false, svgf_spec_demod > 0, stream_glass);
                CUDA_CHECK(cudaGetLastError());
                caustic_felt_shaded_async = true;
            }
            CUDA_CHECK(cudaEventRecord(ev_glass_done, stream_glass));
            render_hot_samples<true, false><<<hot_blocks, hot_block, 0, 0>>>(frame_fp);
            CUDA_CHECK(cudaGetLastError());
            finalize_hot_samples_cv<false><<<hot_blocks, hot_block, 0, 0>>>(frame_fp);
            CUDA_CHECK(cudaGetLastError());
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_hot_end, 0));
        } else {
            if (pca_active)
                render_pixels<true, PixelPass::Full, true><<<tile_grid_dim, tile_block>>>(frame_fp);
            else if (poses == 1)
                render_pixels<true><<<tile_grid_dim, tile_block>>>(frame_fp);
            else
                render_pixels<false><<<tile_grid_dim, tile_block>>>(frame_fp);
        }
        if (pca_active) {
            // Candidate PCA tiles are strictly disjoint from P2_Glass pixels (kRoleAnchor/kRolePendingInterior
            // never enqueue to glass_samples), so PCA solve + fallback overlap concurrently with stream_glass!
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_pca_solve_begin, 0));
            cuda_pca_state.solve_and_reconstruct_async(
                pca_opt, svgf_mode,
                device_linear_hdr.get(),
                (cuda_svgf && svgf_direct_split) ? device_direct_hdr.get() : nullptr,
                &frame_fp, 0, pca_opt.total_threshold, live_reset_history);
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_pca_solve_end, 0));
            const unsigned fb_blocks = static_cast<unsigned>(std::max(
                1, prop.multiProcessorCount * ACG_CUDA_PASS1_MIN_BLOCKS));
            render_pca_fallback_pixels<true><<<fb_blocks, tile_block, 0, 0>>>(frame_fp);
            CUDA_CHECK(cudaGetLastError());
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_pca_fb_end, 0));
        }
        if (wavefront_active) {
            // ev_glass_done is recorded after ev_led_done on the same stream_glass, so waiting on it subsumes ev_led_done.
            if (caustic_felt_shaded_async) {
                CUDA_CHECK(cudaStreamWaitEvent(0, ev_glass_done, 0));
            } else if (led_analytic_async_launched) {
                CUDA_CHECK(cudaStreamWaitEvent(0, ev_led_done, 0));
            }
        } else if (cuda_sample_split) {
            CUDA_CHECK(cudaStreamWaitEvent(0, ev_glass_done, 0));
        }
        const bool fuse_led_merge_in_svgf = (led_direct_mode > 0 && cuda_svgf != 0);
        if (led_direct_mode > 0 && !fuse_led_merge_in_svgf) {
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_led_merge_begin, 0));
            merge_led_direct_kernel<<<tile_grid_dim, tile_block, 0, 0>>>(
                w, h, device_gbuf.get(),
                cuda_led_direct.device_led_owned(),
                cuda_led_direct.device_led_direct(),
                device_linear_hdr.get(),
                nullptr, false, false, false, false);
            CUDA_CHECK(cudaGetLastError());
            if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_led_merge_end, 0));
            ran_separate_led_merge = true;
        }
        if (caustics_enabled && !svgf_mode) {
            cuda_caustic_state.shade_felt_async(
                w, h, footprint, device_gbuf.get(), device_linear_hdr.get(), true, svgf_spec_demod > 0, 0);
            CUDA_CHECK(cudaGetLastError());
        }
        if ((wavefront_active || pca_active || caustics_enabled || led_direct_mode > 0) && !svgf_mode) {
            const unsigned tm_blocks = static_cast<unsigned>((count + 255u) / 256u);
            acg_pca_cuda::gpu_tonemap_linear_to_rgb8_kernel<<<tm_blocks, 256u, 0, 0>>>(
                device_linear_hdr.get(), reinterpret_cast<unsigned char*>(device.get()), count);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(end));
    float svgf_gpu_ms = 0.f;
    float caustic_gpu_ms = 0.f;
    if (cuda_svgf) {
        const std::uint32_t cuda_adaptive_lvl1_mask =
            acg_svgf_cuda::gpu_adaptive_lvl1_mask(svgf_adaptive_levels);
        constexpr std::uint32_t kCudaAdaptiveLvl0Mask = acg_svgf_cuda::kGpuAdaptiveLvl0MaskBase;
        acg_svgf_cuda::GpuSvgfExtOptions gpu_ext{};
        gpu_ext.glass_temporal = (svgf_glass_temporal != 0);
        gpu_ext.glass_temporal_cap[0] = cuda_glass_cap[0];
        gpu_ext.glass_temporal_cap[1] = cuda_glass_cap[1];
        gpu_ext.glass_temporal_cap_extra[0] = cuda_glass_cap_extra[0];
        gpu_ext.glass_temporal_cap_extra[1] = cuda_glass_cap_extra[1];
        gpu_ext.ball_temporal = (svgf_ball_temporal != 0);
        if (svgf_ball_temporal) {
            std::memcpy(gpu_ext.ball_temporal_cap, cuda_ball_cap, sizeof(cuda_ball_cap));
            if (svgf_ball_reproj >= 5) {
                std::memcpy(gpu_ext.ball_micro_scale, svgf_ball_micro_scale, sizeof(gpu_ext.ball_micro_scale));
            }
        }
        gpu_ext.ball_reproj = svgf_ball_reproj;
        gpu_ext.adaptive_levels = svgf_adaptive_levels;
        gpu_ext.adaptive_lvl1_mask = cuda_adaptive_lvl1_mask;
        gpu_ext.adaptive_lvl0_mask = kCudaAdaptiveLvl0Mask;
        gpu_ext.rt_disocclude = rt_disocclude;
        gpu_ext.disocclude = (rt_disocclude >= 2 && has_prev_dis) ? cuda_svgf_state.disocclude_data() : nullptr;
        gpu_ext.direct_rgb = svgf_direct_split ? device_direct_hdr.get() : nullptr;
        gpu_ext.direct_split_mode = svgf_direct_split;
        gpu_ext.disocclude_has_wake = (rt_disocclude >= 2);
        gpu_ext.direct_split_mask = (svgf_direct_split >= 7)
            ? acg_svgf_cuda::kGpuDirectSplitMaskFull
            : ((svgf_direct_split >= 5)
                ? acg_svgf_cuda::kGpuDirectSplitMaskWithFloor
                : acg_svgf_cuda::kGpuDirectSplitMaskDefault);
        gpu_ext.direct_split_timber_top_only = static_cast<std::uint8_t>(
            (svgf_direct_split >= 7) ? 0u : ((svgf_direct_split >= 6) ? 2u : 1u));
        gpu_ext.wake_ff_tight = static_cast<std::uint8_t>(svgf_wake_ff ? 1u : 0u);
        gpu_ext.ball_rim_ff_guard = static_cast<std::uint8_t>(svgf_ball_rim_guard ? 1u : 0u);
        gpu_ext.op_ball_ff = static_cast<std::uint8_t>(svgf_op_ff ? 1u : 0u);
        gpu_ext.ball_qreproj = static_cast<std::uint8_t>(svgf_ball_qreproj ? 1u : 0u);
        gpu_ext.short_hist_guard = static_cast<std::uint8_t>(svgf_short_hist_guard ? 1u : 0u);
        if (led_direct_mode > 0 && cuda_svgf != 0) {
            gpu_ext.led_owned = cuda_led_direct.device_led_owned();
            gpu_ext.led_direct = cuda_led_direct.device_led_direct();
        }
        gpu_ext.skip_smooth_var = (kpcn_enabled == 2);
        if (have_ball_mat_class) {
            std::memcpy(gpu_ext.ball_mat_class, svgf_ball_mat_class, sizeof(gpu_ext.ball_mat_class));
        }
        if (svgf_have_prev && prepared[0].has_quats && svgf_prev_balls.has_quats) {
            std::memcpy(gpu_ext.ball_prev_q, svgf_prev_balls.q, sizeof(gpu_ext.ball_prev_q));
            std::memcpy(gpu_ext.ball_curr_q, prepared[0].q, sizeof(gpu_ext.ball_curr_q));
            gpu_ext.has_ball_quats = 1u;
        }
        if (svgf_static_penumbra >= 3 || svgf_ball_reproj == 8 || svgf_ball_qreproj != 0) {
            const float inv_fp = 1.f / footprint;
            const float half_w = 0.5f * static_cast<float>(w);
            const float half_h = 0.5f * static_cast<float>(h);
            std::uint16_t on_table_mask = 0u;
            for (int b = 0; b < 16; ++b) {
                const Vec c = prepared[0].c[b];
                gpu_ext.ball_scr_cx[b] = c.x * inv_fp + half_w;
                const float cz_w = (stage == 2) ? acg_scene_detail::camera_screen_z(c) : c.z;
                gpu_ext.ball_scr_cy[b] = cz_w * inv_fp + half_h;
                const float fz_w = (stage == 2) ? acg_scene_detail::camera_screen_z(Vec{c.x, 0.f, c.z}) : c.z;
                gpu_ext.ball_felt_cy[b] = fz_w * inv_fp + half_h;
                gpu_ext.ball_scr_r[b] = acg_scene_detail::ball_surface_radius(b, stage) * inv_fp;
                if (svgf_have_prev &&
                    std::fabs(c.y - acg_scene_detail::radius) <= 1.e-3f &&
                    std::fabs(svgf_prev_balls.c[b].y - acg_scene_detail::radius) <= 1.e-3f) {
                    on_table_mask = static_cast<std::uint16_t>(on_table_mask | (1u << b));
                }
            }
            if (svgf_static_penumbra >= 3) {
                gpu_ext.static_penumbra_mode = svgf_static_penumbra;
            }
            gpu_ext.ball_on_table_mask = on_table_mask;
        }

        if constexpr (acg_scene_detail::glass_core_light_enabled) {
            if (svgf_direct_split && device_core_direct.get() != nullptr) {
                const dim3 cblk(16, 16);
                const dim3 cgrd((w + 15) / 16, (h + 15) / 16);
                eval_glass_core_direct_kernel<<<cgrd, cblk>>>(
                    w, h, footprint, stage,
                    device_balls.get(), device_gbuf.get(),
                    svgf_direct_split >= 3, device_core_direct.get(),
                    svgf_direct_split >= 5, svgf_direct_split >= 6, svgf_direct_split >= 7);
                CUDA_CHECK(cudaGetLastError());
                gpu_ext.additive_rgb = device_core_direct.get();
            }
        }
        if (caustics_enabled) {
            if (caustic_felt_shaded_async &&
                (gpu_ext.additive_rgb == nullptr || gpu_ext.additive_rgb == device_caustic_hdr.get()) &&
                device_caustic_hdr.get() != nullptr) {
                gpu_ext.additive_rgb = device_caustic_hdr.get();
            } else if (gpu_ext.additive_rgb == device_core_direct.get() && device_core_direct.get() != nullptr) {
                cuda_caustic_state.shade_felt_async(
                    w, h, footprint, device_gbuf.get(), device_core_direct.get(), true, svgf_spec_demod > 0, 0);
                CUDA_CHECK(cudaGetLastError());
            } else if (device_caustic_hdr.get() != nullptr) {
                cuda_caustic_state.shade_felt_async(
                    w, h, footprint, device_gbuf.get(), device_caustic_hdr.get(), false, svgf_spec_demod > 0, 0);
                gpu_ext.additive_rgb = device_caustic_hdr.get();
                CUDA_CHECK(cudaGetLastError());
            }
        }
        CUDA_CHECK(cudaEventRecord(ev_svgf_begin));
        const bool want_kpcn_dump = (kpcn_dump_dir != nullptr && *kpcn_dump_dir != '\0');
        if (walr_enabled == 0 && ball_ridge == 0 && kpcn_enabled == 0 && !want_kpcn_dump) {
            cuda_svgf_state.process(
                device_linear_hdr.get(), device_gbuf.get(),
                svgf_ball_dx, svgf_ball_dy,
                svgf_mode, svgf_levels, svgf_kernel,
                svgf_fp16 != 0, svgf_step_base,
                svgf_static_cap ? device_static_safe.get() : nullptr,
                svgf_static_alpha_min, 0, reinterpret_cast<unsigned char*>(device.get()),
                gpu_ext);
        } else {
            auto dump_kdmp_frame = [&](const acg_svgf_cuda::CudaSvgfParams& sp, bool is_fp16, cudaStream_t st) {
                CUDA_CHECK(cudaStreamSynchronize(st));
                const std::size_t np = static_cast<std::size_t>(sp.w) * static_cast<std::size_t>(sp.h);
                std::vector<float> h_irrad(3u * np, 0.f);
                if (is_fp16) {
                    std::vector<acg_svgf_cuda::GpuColor16> h16(np);
                    CUDA_CHECK(cudaMemcpy(h16.data(), sp.src_col, np * sizeof(acg_svgf_cuda::GpuColor16), cudaMemcpyDeviceToHost));
                    for (std::size_t k = 0; k < np; ++k) {
                        const acg_svgf::AtrousColor c = acg_svgf_cuda::unpack_gpu_color(h16[k]);
                        h_irrad[3 * k + 0] = c.r; h_irrad[3 * k + 1] = c.g; h_irrad[3 * k + 2] = c.b;
                    }
                } else {
                    std::vector<acg_svgf::AtrousColor> h32(np);
                    CUDA_CHECK(cudaMemcpy(h32.data(), sp.src_col, np * sizeof(acg_svgf::AtrousColor), cudaMemcpyDeviceToHost));
                    for (std::size_t k = 0; k < np; ++k) {
                        h_irrad[3 * k + 0] = h32[k].r; h_irrad[3 * k + 1] = h32[k].g; h_irrad[3 * k + 2] = h32[k].b;
                    }
                }
                std::vector<float> h_var(np, 0.f);
                if (sp.src_var) CUDA_CHECK(cudaMemcpy(h_var.data(), sp.src_var, np * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<acg_svgf::HistoryPixel> h_hist(np);
                if (sp.next_hist) CUDA_CHECK(cudaMemcpy(h_hist.data(), sp.next_hist, np * sizeof(acg_svgf::HistoryPixel), cudaMemcpyDeviceToHost));
                std::vector<float> h_hlen(np, 0.f);
                for (std::size_t k = 0; k < np; ++k) h_hlen[k] = h_hist[k].history_len;
                std::vector<acg_svgf::GBufferPixel> h_gb(np);
                CUDA_CHECK(cudaMemcpy(h_gb.data(), sp.gbuf, np * sizeof(acg_svgf::GBufferPixel), cudaMemcpyDeviceToHost));
                std::vector<float> h_dir(3u * np, 0.f);
                if (sp.direct_hist) {
                    std::vector<acg_svgf::DirectHist> h_dh(np);
                    CUDA_CHECK(cudaMemcpy(h_dh.data(), sp.direct_hist, np * sizeof(acg_svgf::DirectHist), cudaMemcpyDeviceToHost));
                    for (std::size_t k = 0; k < np; ++k) {
                        if (acg_svgf_cuda::gpu_is_direct_px(h_gb[k].mesh_id, h_gb[k].ny, h_dh.data(), sp.direct_mid_mask, sp.direct_timber_top_only)) {
                            h_dir[3 * k + 0] = h_dh[k].r; h_dir[3 * k + 1] = h_dh[k].g; h_dir[3 * k + 2] = h_dh[k].b;
                        }
                    }
                }
                std::vector<float> h_add(3u * np, 0.f);
                if (sp.additive_rgb) CUDA_CHECK(cudaMemcpy(h_add.data(), sp.additive_rgb, 3u * np * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<float> h_alb(3u * np, 0.f), h_nrm(3u * np, 0.f), h_dep(np, 0.f);
                std::vector<std::int16_t> h_mid(np, -1);
                std::vector<std::uint8_t> h_gls(np, 0u), h_dem(np, 0u), h_dis(np, 0u);
                if (sp.disocclude) CUDA_CHECK(cudaMemcpy(h_dis.data(), sp.disocclude, np, cudaMemcpyDeviceToHost));
                std::vector<std::uint8_t> h_ss;
                const bool has_ss = (sp.static_safe != nullptr);
                if (has_ss) {
                    h_ss.resize(np, 0u);
                    CUDA_CHECK(cudaMemcpy(h_ss.data(), sp.static_safe, np, cudaMemcpyDeviceToHost));
                }
                for (std::size_t k = 0; k < np; ++k) {
                    h_alb[3 * k + 0] = h_gb[k].ar; h_alb[3 * k + 1] = h_gb[k].ag; h_alb[3 * k + 2] = h_gb[k].ab;
                    h_nrm[3 * k + 0] = h_gb[k].nx; h_nrm[3 * k + 1] = h_gb[k].ny; h_nrm[3 * k + 2] = h_gb[k].nz;
                    h_dep[k] = h_gb[k].depth;
                    h_mid[k] = h_gb[k].mesh_id;
                    h_gls[k] = h_gb[k].is_glass;
                    h_dem[k] = h_gb[k].demodulate;
                }
                char fname[64];
                std::snprintf(fname, sizeof(fname), "kpcn_f%04zu.bin", frame);
                std::filesystem::path ddir(kpcn_dump_dir);
                std::filesystem::create_directories(ddir);
                std::filesystem::path dpath = ddir / fname;
                std::ofstream ofs(dpath, std::ios::binary | std::ios::trunc);
                if (!ofs) throw std::runtime_error("failed opening KPCN dump: " + dpath.string());
                const std::uint32_t hdr[4] = {
                    0x4B444D50u, static_cast<std::uint32_t>(sp.w), static_cast<std::uint32_t>(sp.h),
                    has_ss ? 1u : 0u};
                ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                ofs.write(reinterpret_cast<const char*>(h_irrad.data()), static_cast<std::streamsize>(h_irrad.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_var.data()), static_cast<std::streamsize>(h_var.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_hlen.data()), static_cast<std::streamsize>(h_hlen.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_dir.data()), static_cast<std::streamsize>(h_dir.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_add.data()), static_cast<std::streamsize>(h_add.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_alb.data()), static_cast<std::streamsize>(h_alb.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_nrm.data()), static_cast<std::streamsize>(h_nrm.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_dep.data()), static_cast<std::streamsize>(h_dep.size() * sizeof(float)));
                ofs.write(reinterpret_cast<const char*>(h_mid.data()), static_cast<std::streamsize>(h_mid.size() * sizeof(std::int16_t)));
                ofs.write(reinterpret_cast<const char*>(h_gls.data()), static_cast<std::streamsize>(h_gls.size()));
                ofs.write(reinterpret_cast<const char*>(h_dem.data()), static_cast<std::streamsize>(h_dem.size()));
                ofs.write(reinterpret_cast<const char*>(h_dis.data()), static_cast<std::streamsize>(h_dis.size()));
                if (has_ss) {
                    ofs.write(reinterpret_cast<const char*>(h_ss.data()), static_cast<std::streamsize>(h_ss.size()));
                }
                if (!ofs.good()) throw std::runtime_error("failed writing KPCN dump: " + dpath.string());
            };
            auto spatial_fn = [&](const acg_svgf_cuda::CudaSvgfParams& sp, bool is_fp16, bool& did_remod, cudaStream_t st) -> bool {
                if (want_kpcn_dump && kpcn_dump_pre) {
                    dump_kdmp_frame(sp, is_fp16, st);
                }
                if (kpcn_enabled == 2) {
                    const bool fuse_remod = (ball_ridge == 0) && !(want_kpcn_dump && !kpcn_dump_pre);
                    if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_kpcn_begin, st));
                    const std::uint8_t is_s1_canon = acg_scene_detail::phys_edge_lights_enabled ? 0u : 1u;
                    const std::uint8_t eff_kpcn_guard = static_cast<std::uint8_t>(
                        kpcn_guard | ((neyman_kpcn_var > 0.f && neyman_active) ? acg_kpcn::kKpcn2WriteFinalVar : 0u));
                    cuda_kpcn_state.process_v2(sp, is_fp16, fuse_remod, st,
                        eff_kpcn_guard, is_s1_canon);
                    cuda_svgf_state.mark_prev_var_pong_valid(
                        !fuse_remod || ((eff_kpcn_guard & acg_kpcn::kKpcn2WriteFinalVar) != 0u));
                    if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_kpcn_end, st));
                    did_remod = fuse_remod;
                    return true;
                }
                if (!walr_enabled) return false;
                const bool fuse_remod = (kpcn_enabled == 0) && !(want_kpcn_dump && !kpcn_dump_pre);
                acg_walr::WalrLiteParams wp = acg_walr::make_walr_lite_params_from_svgf(
                    sp, 1, walr_led != 0, stage, footprint, ball_ridge != 0, prepared[0].from_snapshot);
                wp.skip_mask = (svgf_adaptive_levels >= 2) ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u);
                const std::uint8_t step3_skip = (svgf_adaptive_levels >= 1) ? static_cast<std::uint8_t>(0x10u) : static_cast<std::uint8_t>(0u);
                if (is_fp16) {
                    CUDA_CHECK(acg_walr::launch_walr_lite_two_pass_cuda<true>(wp, st, step3_skip, fuse_remod));
                } else {
                    CUDA_CHECK(acg_walr::launch_walr_lite_two_pass_cuda<false>(wp, st, step3_skip, fuse_remod));
                }
                did_remod = fuse_remod;
                return true;
            };
            auto post_fn = [&](const acg_svgf_cuda::CudaSvgfParams& sp, bool is_fp16, bool& did_remod, cudaStream_t st) {
                if (want_kpcn_dump && !kpcn_dump_pre) {
                    dump_kdmp_frame(sp, is_fp16, st);
                }
                if (kpcn_enabled == 1) {
                    acg_kpcn::KpcnFrameInputs kin{};
                    if (is_fp16) {
                        kin.irrad16 = static_cast<const acg_svgf_cuda::GpuColor16*>(sp.src_col);
                        kin.out_irrad16 = static_cast<acg_svgf_cuda::GpuColor16*>(sp.src_col);
                    } else {
                        kin.irrad32 = static_cast<const acg_svgf::AtrousColor*>(sp.src_col);
                        kin.out_irrad32 = static_cast<acg_svgf::AtrousColor*>(sp.src_col);
                    }
                    kin.gbuf = sp.gbuf;
                    kin.hist = sp.next_hist;
                    kin.var_luma = sp.src_var;
                    kin.direct_hist = sp.direct_hist;
                    kin.disocclude = sp.disocclude;
                    kin.direct_mid_mask = sp.direct_mid_mask;
                    kin.direct_timber_top_only = sp.direct_timber_top_only;
                    kin.use_fp16_albedo = is_fp16;
                    if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_kpcn_begin, st));
                    cuda_kpcn_state.process(kin, st);
                    if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_kpcn_end, st));
                }
                if (ball_ridge != 0 && !did_remod) {
                    const acg_walr::WalrLiteParams wp = acg_walr::make_walr_lite_params_from_svgf(
                        sp, 1, false, stage, footprint, true, prepared[0].from_snapshot);
                    if (is_fp16) {
                        CUDA_CHECK(acg_walr::launch_walr_remod_cuda<true>(wp, st));
                    } else {
                        CUDA_CHECK(acg_walr::launch_walr_remod_cuda<false>(wp, st));
                    }
                    did_remod = true;
                }
            };
            cuda_svgf_state.process_custom(
                device_linear_hdr.get(), device_gbuf.get(),
                svgf_ball_dx, svgf_ball_dy,
                svgf_mode, svgf_levels, svgf_kernel,
                svgf_fp16 != 0, svgf_step_base,
                svgf_static_cap ? device_static_safe.get() : nullptr,
                svgf_static_alpha_min, 0, reinterpret_cast<unsigned char*>(device.get()),
                gpu_ext, spatial_fn, post_fn);
        }
        CUDA_CHECK(cudaEventRecord(ev_svgf_end));
    }
    // Single-sync D2H pipeline: enqueue D2H copy on stream 0 before synchronizing once so the GPU
    // transitions directly from SVGF/tracing into copy without a host wakeup round-trip in between.
    if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_d2h_begin));
    if(svgf_mode && !cuda_svgf)
        CUDA_CHECK(cudaMemcpyAsync(svgf_linear.data(), device_linear_hdr.get(), count*3*sizeof(float), cudaMemcpyDeviceToHost, 0));
    else if (direct_cuda_to_shm)
        CUDA_CHECK(cudaMemcpyAsync(live_shm.slot_ptr(live_shm_slot), device.get(), bytes, cudaMemcpyDeviceToHost, 0));
    else
        CUDA_CHECK(cudaMemcpyAsync(image.get(), device.get(), bytes, cudaMemcpyDeviceToHost, 0));
    if (cuda_timing) CUDA_CHECK(cudaEventRecord(ev_d2h_end));
    if (cuda_sample_split && !wavefront_active && pinned_split_counters) {
        CUDA_CHECK(cudaMemcpyAsync(pinned_split_counters.get(), device_split_counters.get(),
                                   sizeof(SplitQueueCounters), cudaMemcpyDeviceToHost, 0));
    }
    CUDA_CHECK(cudaStreamSynchronize(0));
    if (wavefront_active) {
        const std::uint32_t wf_ov = cuda_wf_state.readback_overflow_mask();
        if (wf_ov != 0u) {
            std::cerr << "WARNING: wavefront queue overflow on frame=" << frame
                      << " mask=0x" << std::hex << wf_ov << std::dec << '\n';
        }
        if (wf_timing) {
            const acg_wf::WavefrontStageTiming wt = cuda_wf_state.collect_timing();
            std::cerr << "wf_timing=1 frame=" << frame
                      << std::fixed << std::setprecision(3)
                      << " gen=" << wt.gen_ms
                      << " isect0=" << wt.isect_d0_ms
                      << " glass0=" << wt.glass_d0_ms
                      << " fast0=" << wt.fast_d0_ms
                      << " pen0=" << wt.pen_d0_ms
                      << " opq0=" << wt.opaque_d0_ms
                      << " sh0=" << wt.shadow_d0_ms
                      << " b_isect=" << wt.bnc_isect_ms
                      << " b_glass=" << wt.bnc_glass_ms
                      << " b_opq=" << wt.bnc_opaque_ms
                      << " b_sh=" << wt.bnc_shadow_ms
                      << " clamp=" << wt.clamp_ms
                      << " sum=" << (wt.gen_ms + wt.isect_d0_ms + wt.glass_d0_ms + wt.fast_d0_ms + wt.pen_d0_ms +
                                     wt.opaque_d0_ms + wt.shadow_d0_ms +
                                     wt.bnc_isect_ms + wt.bnc_glass_ms + wt.bnc_opaque_ms + wt.bnc_shadow_ms + wt.clamp_ms)
                      << '\n';
        }
    }
    if (cuda_sample_split && !wavefront_active && pinned_split_counters) {
        const SplitQueueCounters& sc = *pinned_split_counters.get();
        const unsigned int ov_glass = sc.overflow_count[0];
        const unsigned int ov_hot = sc.overflow_count[1];
        if (ov_glass > 0u || ov_hot > 0u) {
            std::cerr << "WARNING: sample-split queue overflow on frame=" << frame
                      << " glass=" << sc.glass_count << "/" << glass_sample_capacity
                      << " (overflow_px=" << ov_glass << ")"
                      << " hot=" << sc.hot_count << "/" << hot_sample_capacity
                      << " (overflow_px=" << ov_hot << "); traced inline in Pass-1\n";
        }
        if (split_stats && (!live_pipe_mode || frame == 0 || (frame % 60 == 0))) {
            std::cerr << "split_stats=1 frame=" << frame
                      << " glass_used=" << sc.glass_count << "/" << glass_sample_capacity
                      << " hot_used=" << sc.hot_count << "/" << hot_sample_capacity
                      << " glass_overflow=" << ov_glass
                      << " hot_overflow=" << ov_hot
                      << '\n';
        }
    }
    float gpu_d2h_ms = 0.f;
    if (cuda_timing) CUDA_CHECK(cudaEventElapsedTime(&gpu_d2h_ms, ev_d2h_begin, ev_d2h_end));
    const double d2h_ms = static_cast<double>(gpu_d2h_ms);
    if (cuda_svgf) {
        CUDA_CHECK(cudaEventElapsedTime(&svgf_gpu_ms, ev_svgf_begin, ev_svgf_end));
        if (rt_disocclude > 0) {
            CUDA_CHECK(cudaEventElapsedTime(&dis_gpu_ms, ev_dis_begin, ev_dis_end));
        }
    }
    float led_gpu_ms = 0.f, led_merge_gpu_ms = 0.f, neyman_gpu_ms = 0.f, kpcn_gpu_ms = 0.f;
    if (cuda_timing) {
        if (caustics_enabled) {
            CUDA_CHECK(cudaEventElapsedTime(&caustic_gpu_ms, ev_caustic_begin, ev_caustic_end));
        }
        if (led_direct_mode > 0) {
            CUDA_CHECK(cudaEventElapsedTime(&led_gpu_ms, ev_led_begin, ev_led_end));
            if (ran_separate_led_merge && ev_led_merge_begin && ev_led_merge_end)
                CUDA_CHECK(cudaEventElapsedTime(&led_merge_gpu_ms, ev_led_merge_begin, ev_led_merge_end));
        }
        if (neyman_active) {
            CUDA_CHECK(cudaEventElapsedTime(&neyman_gpu_ms, ev_neyman_begin, ev_neyman_end));
        }
        if (kpcn_enabled && cuda_svgf) {
            CUDA_CHECK(cudaEventElapsedTime(&kpcn_gpu_ms, ev_kpcn_begin, ev_kpcn_end));
        }
    }
    float render_gpu_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&render_gpu_ms, begin, end));
    // Caustic & LED-Direct execute on stream_glass overlapped with upload/prep/depth-0, so do not double-add them to render_ms.
    const float caustic_extra_ms = 0.f;
    float render_ms = dis_gpu_ms + render_gpu_ms + caustic_extra_ms + svgf_gpu_ms + static_cast<float>(pilot_ms + alloc_ms);
    if(anchor_spp) {
        float felt_ms;
        CUDA_CHECK(cudaEventElapsedTime(&felt_ms,begin,felt_end));
        std::cerr << "felt_pyramid_ms=" << felt_ms << " pixel_ms=" << render_ms-felt_ms << '\n';
    }
    if(pca_active && (!live_pipe_mode || frame == 0)) {
        int pca_cand = 0, pca_acc = 0, pca_fb = 0;
        unsigned int pca_fb_px = 0u;
        cuda_pca_state.readback_stats(pca_cand, pca_acc, pca_fb, pca_fb_px);
        const double acc_rate = pca_cand > 0 ? double(pca_acc) / double(pca_cand) : 0.0;
        std::cerr << "pca_online=1 frame=" << frame
                  << " tiles=" << pca_basis.num_tiles()
                  << " cand=" << pca_cand
                  << " acc=" << pca_acc
                  << " fb=" << pca_fb
                  << " acc_rate=" << std::fixed << std::setprecision(4) << acc_rate
                  << " fb_px=" << pca_fb_px
                  << " K=" << pca_basis.K
                  << " tile_px=" << pca_basis.tile_px
                  << " trim=" << pca_opt.trim
                  << " gate=" << (pca_opt.gate == acg_pca::GateMode::Press ? "press" : "insample")
                  << " guard=" << pca_opt.guard
                  << " th=" << std::setprecision(3) << acg_pca::effective_threshold(pca_opt, svgf_mode)
                  << " tot_th=" << pca_opt.total_threshold
                  << " anchor_spp=" << acg_pca::effective_anchor_spp(pca_opt, spp, svgf_mode)
                  << '\n';
    }
    if(cuda_timing) {
        float gpu_upload_ms = 0.f, pass1_ms = 0.f, pass2_ms = 0.f;
        float p2_glass_ms = 0.f, p2_hot_ms = 0.f;
        float pca_cls_ms = 0.f, pca_solve_ms = 0.f, pca_fb_ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_upload_ms, ev_upload_begin, ev_upload_end));
        if (cuda_sample_split && !wavefront_active) {
            CUDA_CHECK(cudaEventElapsedTime(&pass1_ms, begin, ev_split_mid));
            CUDA_CHECK(cudaEventElapsedTime(&pass2_ms, ev_split_mid, end));
            CUDA_CHECK(cudaEventElapsedTime(&p2_glass_ms, ev_glass_begin, ev_glass_done));
            CUDA_CHECK(cudaEventElapsedTime(&p2_hot_ms, ev_split_mid, ev_hot_end));
        }
        if (pca_active) {
            CUDA_CHECK(cudaEventElapsedTime(&pca_cls_ms, ev_pca_cls_begin, ev_pca_cls_end));
            CUDA_CHECK(cudaEventElapsedTime(&pca_solve_ms, ev_pca_solve_begin, ev_pca_solve_end));
            CUDA_CHECK(cudaEventElapsedTime(&pca_fb_ms, ev_pca_solve_end, ev_pca_fb_end));
        }
        std::cerr << "cuda_timing=1 frame=" << frame
                  << std::fixed << std::setprecision(3)
                  << " upload_ms=" << gpu_upload_ms
                  << " pilot_ms=" << pilot_gpu_ms
                  << " disocclude_ms=" << dis_gpu_ms
                  << " kernel_ms=" << render_gpu_ms;
        if (cuda_sample_split && !wavefront_active) {
            std::cerr << " pass1_ms=" << pass1_ms << " pass2_ms=" << pass2_ms
                      << " p2_glass_ms=" << p2_glass_ms << " p2_hot_ms=" << p2_hot_ms;
        }
        if (pca_active) {
            std::cerr << " pca_cls_ms=" << pca_cls_ms
                      << " pca_solve_ms=" << pca_solve_ms
                      << " pca_fb_ms=" << pca_fb_ms;
        }
        if (caustics_enabled) {
            std::cerr << " caustic_ms=" << caustic_gpu_ms;
        }
        if (led_direct_mode > 0) {
            std::cerr << " led_ms=" << led_gpu_ms << " led_merge_ms=" << led_merge_gpu_ms;
        }
        if (neyman_active) {
            std::cerr << " neyman_ms=" << neyman_gpu_ms;
        }
        if (kpcn_enabled && cuda_svgf) {
            std::cerr << " kpcn_ms=" << kpcn_gpu_ms;
        }
        std::cerr << " svgf_ms=" << svgf_gpu_ms
                  << " render_ms=" << render_ms
                  << " d2h_ms=" << gpu_d2h_ms
                  << " total_gpu_ms=" << (gpu_upload_ms + pilot_gpu_ms + dis_gpu_ms + render_gpu_ms + caustic_extra_ms + svgf_gpu_ms + gpu_d2h_ms)
                  << '\n';
    }
    constexpr const char* backend = "cuda";
#else
    constexpr double upload_ms=0;
    const bool use_rt_adaptive = (rt_adaptive && (spp > 1 || rt_glass_spp > 0 || rt_ball_spp > 0 || rt_amortize)) || (rt_disocclude > 0);
    const int active_glass_halo = (rt_adaptive && rt_glass_spp > 0) ? rt_glass_halo : 0;
    const int active_ball_halo = (rt_adaptive && rt_ball_spp > 0) ? rt_ball_halo : 0;
    double gbuffer_ms=0.0;
    size_t dis_uncover_cnt=0, dis_wake_cnt=0;
    acg_svgf::DisoccludeBudget dis_budget{};
    if(svgf_mode) {
        const auto gb_start=Clock::now();
        if(!svgf_have_static_gbuf) {
            build_svgf_static_gbuffer(svgf_static_gbuf.data(),w,h,footprint,stage,svgf_spec_demod);
            if(svgf_static_cap)
                build_svgf_static_base_safe(
                    svgf_static_base_safe.data(),svgf_static_gbuf.data(),w,h,footprint,
                    use_penumbra_grid?penumbra_cells.data():nullptr,
                    sampling.penumbra.gx,sampling.penumbra.gy,sampling.penumbra.cell_px,penumbra_clip);
            svgf_have_static_gbuf=true;
        }
        update_svgf_gbuffer_cpu(
            svgf_gbuf.data(), svgf_static_gbuf.data(),
            w, h, footprint,
            prepared[0], svgf_prev_balls, svgf_have_prev, stage,
            svgf_prev_ball_rects, svgf_have_prev_ball_rects,
            svgf_gbuf_dirty_rects, svgf_gbuf_dirty_count, svgf_have_gbuf_dirty,
            active_glass_halo, active_ball_halo,
            active_ball_halo ? svgf_ball_halo.data() : nullptr,
            active_ball_halo ? svgf_prev_ball_halo_rects : nullptr,
            rt_disocclude ? svgf_disocclude.data() : nullptr,
            rt_disocclude ? &svgf_dis_dirty : nullptr, rt_disocclude,
            dis_uncover_cnt, dis_wake_cnt,
            svgf_static_cap != 0,
            svgf_static_cap ? svgf_static_safe.data() : nullptr,
            svgf_static_cap ? svgf_static_base_safe.data() : nullptr,
            svgf_state.prev_mesh_id(), svgf_ball_dx, svgf_ball_dy,
            use_penumbra_grid ? penumbra_cells.data() : nullptr,
            (use_penumbra_grid && svgf_have_prev_penumbra) ? svgf_prev_penumbra_unocc.data() : nullptr,
            sampling.penumbra.gx, sampling.penumbra.gy, sampling.penumbra.cell_px,
            frame > 0 && svgf_have_prev && svgf_have_prev_ball_rects && svgf_state.has_prev(),
            svgf_gbuf_scratch, penumbra_clip, svgf_static_penumbra,
            ((svgf_ball_reproj == 7 || svgf_ball_reproj == 8) ? 2 : (svgf_ball_reproj >= 5 ? 1 : 0)), time);
        if(rt_disocclude) {
            dis_budget=acg_svgf::compute_disocclude_budget(
                rt_disocclude,spp,count,dis_uncover_cnt,dis_wake_cnt,rt_wake_spp);
        }
        gbuffer_ms=elapsed_ms(gb_start);
    }
    std::uint16_t rt_static_ball_mask=0u;
    std::uint16_t rt_ball_spp_table_buf[16]{};
    const std::uint16_t* rt_ball_spp_table_ptr=nullptr;
    if(svgf_mode && svgf_have_prev &&
       ((rt_static_ball_spp>0 && svgf_ball_temporal) || rt_ball_adapt>0)) {
        int pre_ball_cap[16]{};
        if(svgf_ball_temporal) {
            float curr_c[16][3], prev_c[16][3];
            for(int b=0;b<16;++b) {
                curr_c[b][0]=prepared[0].c[b].x;
                curr_c[b][1]=prepared[0].c[b].y;
                curr_c[b][2]=prepared[0].c[b].z;
                prev_c[b][0]=svgf_prev_balls.c[b].x;
                prev_c[b][1]=svgf_prev_balls.c[b].y;
                prev_c[b][2]=svgf_prev_balls.c[b].z;
            }
            acg_svgf::compute_ball_temporal_caps(
                pre_ball_cap,curr_c,prev_c,svgf_have_prev,footprint,
                svgf_ball_reproj>=1?16:8,0.015f,2.5f*acg_scene_detail::radius,
                svgf_ball_reproj>=5?8.0f*acg_scene_detail::radius
                    :(svgf_ball_reproj>=3?6.0f*acg_scene_detail::radius:0.f));
            if(rt_static_ball_spp>0) {
                for(int b=0;b<16;++b) {
                    if(!acg_scene_detail::is_glass_ball(b) && pre_ball_cap[b]>=8)
                        rt_static_ball_mask|=static_cast<std::uint16_t>(1u<<b);
                }
            }
        }
        if(rt_ball_adapt>0) {
            const std::uint16_t rt_glass_mask=(stage==2)
                ? static_cast<std::uint16_t>(acg_scene_detail::kGlassSlotMask)
                : 0u;
            acg_svgf::compute_rt_ball_spp_table(
                rt_ball_spp_table_buf,svgf_ball_dx,svgf_ball_dy,
                svgf_ball_temporal?pre_ball_cap:nullptr,
                svgf_have_prev,rt_ball_adapt,spp,
                rt_ball_spp,rt_static_ball_spp,rt_glass_spp,
                svgf_ball_temporal!=0,svgf_ball_reproj,rt_glass_mask,
                have_ball_mat_class?svgf_ball_mat_class:nullptr);
            rt_ball_spp_table_ptr=rt_ball_spp_table_buf;
        }
    }
    const auto render_start = Clock::now();
#ifdef ACG_COUNT_TRAVERSAL
    acg_scene_detail::ball_counters={};
#endif
    RGB8* const pixels = image.get();
    const float* const shadow_cache = cache.empty()?nullptr:cache.data();
    double pilot_ms=0.0, alloc_ms=0.0;
    if(adaptive_mode!=acg_adaptive::Mode::Off) {
        using namespace acg_scene_detail;
        const auto pilot_start=Clock::now();
        const u32 pilot_seed=mix_bits(frame_seed^0x51a7c3d9u);
        const int total_tiles=adaptive_tx*adaptive_ty;
#ifdef _OPENMP
        #pragma omp parallel for schedule(guided, 1)
#endif
        for(int tid=0;tid<total_tiles;++tid) {
            const int tx=tid%adaptive_tx, ty=tid/adaptive_tx;
            const int x0=tx*adaptive_tile_px, x1=std::min(w,x0+adaptive_tile_px);
            const int y0=ty*adaptive_tile_px, y1=std::min(h,y0+adaptive_tile_px);
            double luma_tile=0.0, var_tile=0.0;
            int npix=0;
            for(int y=y0;y<y1;++y) {
                const RowSeed rseed=row_seed(y,pilot_seed);
                const float* const shadows=shadow_cache?shadow_cache+size_t(y)*w:nullptr;
                for(int x=x0;x<x1;++x) {
                    const auto column=static_cast<u32>(x);
                    const u32 first=mix_bits(rseed.sample_key^column);
                    const u32 path_key=rseed.path_key^hash32(column+0x9e3779b9u);
                    const u32 light_key=mix_bits(first^0x9e764389u);
                    PenumbraHint penumbra_hint=lookup_penumbra_hint(sampling.penumbra,x,y);
                    if(sampling.ball_tiles.masks)
                        penumbra_hint.primary_ball_mask=lookup_primary_ball_mask(sampling.ball_tiles,x,y);
                    const float cached_v=shadows?shadows[x]:-1.f;
                    float mr=0.f, mg=0.f, mb=0.f, m2=0.f, lsum=0.f;
                    for(int s=0;s<adaptive_pilot_spp;++s) {
                        const u32 seed=mix_bits(first+static_cast<u32>(s));
                        Rng rng={hash32((seed?seed:base_seed)^path_key)};
                        const FirstSample light=make_first_sample(sampling.random_light,s,light_key,sampling.primary_sobol,
                                                                  sampling,x,y,mix_bits(sampling.stbn_seed^0x51a7c3d9u),true);
                        const Ray ray=camera(x,y,w,h,stage,footprint,rng,light);
                        const Vec v=trace_felt_pass<FeltPass::Full,2>(
                            ray,prepared[0],stage,0.f,rng,analytic_mode!=AnalyticMode::Off,cached_v,{},footprint,
                            light,penumbra_hint,{},sampling.path_control);
                        const float dr=acg_adaptive::linear_to_display_unit(v.x);
                        const float dg=acg_adaptive::linear_to_display_unit(v.y);
                        const float db=acg_adaptive::linear_to_display_unit(v.z);
                        lsum+=acg_adaptive::display_luma(dr,dg,db);
                        const float k=static_cast<float>(s+1);
                        const float xr=dr-mr, xg=dg-mg, xb=db-mb;
                        mr+=xr/k; mg+=xg/k; mb+=xb/k;
                        m2+=xr*(dr-mr)+xg*(dg-mg)+xb*(db-mb);
                    }
                    luma_tile+=double(lsum)/double(adaptive_pilot_spp);
                    var_tile+=adaptive_pilot_spp>1?double(m2)/double(adaptive_pilot_spp-1):0.0;
                    ++npix;
                }
            }
            adaptive_tiles[size_t(tid)]={npix?luma_tile/npix:0.0,npix?var_tile/npix:0.0,npix,0};
        }
        pilot_ms=elapsed_ms(pilot_start);
        const auto alloc_start=Clock::now();
        const auto summary=acg_adaptive::allocate_tile_spp(adaptive_tiles,adaptive_mode,spp,adaptive_pilot_spp);
        for(size_t i=0;i<adaptive_tiles.size();++i) adaptive_tile_spp[i]=adaptive_tiles[i].allocated_spp;
        alloc_ms=elapsed_ms(alloc_start);
        if(adaptive_dump && *adaptive_dump) {
            const std::string dump_path=sequence_mode?(std::string(adaptive_dump)+".f"+std::to_string(frame)+".csv"):std::string(adaptive_dump);
            acg_adaptive::dump_tile_csv(dump_path,adaptive_tx,adaptive_ty,adaptive_tile_px,w,h,adaptive_tiles);
        }
        std::cerr << "adaptive=" << (adaptive_mode==acg_adaptive::Mode::Luminance?"luminance":"variance")
                  << " pilot_spp=" << adaptive_pilot_spp << " tile_px=" << adaptive_tile_px
                  << " pilot_ms=" << pilot_ms << " alloc_ms=" << alloc_ms
                  << " min_spp=" << summary.min_spp << " max_spp=" << summary.max_spp
                  << " avg_total_spp=" << summary.avg_total_spp << '\n';
    }
    const bool simple_budget = !sampling.adaptive_tile_spp && !sampling.felt_preview_feather &&
        !sampling.local_spp && !sampling.background_spp && !sampling.rail_sobol &&
        !sampling.glass_spp && !sampling.bed_spp && !sampling.rail_spp;
#ifdef _OPENMP
    bool use_lpt_work = false;
    if (!pca_active && !extras_cfg.any_enabled() && omp_get_max_threads() > 1 && h >= 32) {
        constexpr int kLptMaxBucket = 511;
        std::fill(lpt_row_weight.begin(), lpt_row_weight.end(), 0);
        std::fill(lpt_row_bg.begin(), lpt_row_bg.end(), 0);
        std::fill(lpt_row_has_glass.begin(), lpt_row_has_glass.end(), 0u);
        int ball_w[16]{};
        bool ball_is_glass[16]{};
        bool ball_is_hot[16]{};
        std::uint8_t ball_hot_tier[16]{};
        constexpr uint16_t kGlassMask =
            static_cast<uint16_t>(acg_scene_detail::kGlassSlotMask);
        uint16_t hot_ball_mask = (stage == 2) ? kGlassMask : 0u;
        if (svgf_have_prev_ball_rects) {
            for (int b = 0; b < 16; ++b) {
                const BallStampRect& rc = svgf_prev_ball_rects[b];
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                const int y0 = std::max(0, rc.y0);
                const int y1 = std::min(h - 1, rc.y1);
                const bool is_g = acg_scene_detail::is_glass_ball(b);
                ball_is_glass[b] = (stage == 2 && is_g);
                int eff_spp = spp;
                if (rt_ball_spp_table_ptr && rt_ball_spp_table_ptr[b] > 0u) {
                    eff_spp = static_cast<int>(rt_ball_spp_table_ptr[b]);
                } else if (ball_is_glass[b] && rt_glass_spp > 0) {
                    eff_spp = rt_glass_spp;
                } else if (!is_g && rt_static_ball_spp > 0 && ((rt_static_ball_mask >> b) & 1u)) {
                    eff_spp = rt_static_ball_spp;
                } else if (!is_g && rt_ball_spp > 0) {
                    eff_spp = rt_ball_spp;
                }
                int base_w = ball_is_glass[b] ? 32 : 8;
                if (rt_ball_spp_table_ptr) {
                    const int ref_spp = is_g ? rt_glass_spp : rt_ball_spp;
                    const int tbl_spp = static_cast<int>(rt_ball_spp_table_ptr[b]);
                    if (ref_spp > 0 && tbl_spp > 0) {
                        base_w = std::max(2, (base_w * tbl_spp + (ref_spp >> 1)) / ref_spp);
                        if (!ball_is_glass[b] && tbl_spp > base_w) base_w = tbl_spp;
                    }
                } else if (!ball_is_glass[b] && eff_spp > 8) {
                    base_w = eff_spp;
                }
                ball_is_hot[b] = ball_is_glass[b] || (stage == 2 && (eff_spp >= 16 || base_w >= 16));
                ball_hot_tier[b] = (!ball_is_glass[b] && stage == 2)
                    ? static_cast<std::uint8_t>(eff_spp >= 32 ? 2u : (eff_spp >= 24 ? 1u : 0u))
                    : 0u;
                if (ball_is_hot[b]) hot_ball_mask |= static_cast<uint16_t>(1u << b);
                ball_w[b] = base_w;
                const int ym = (y0 + y1) >> 1;
                const int half_h = std::max(1, (y1 - y0 + 1) >> 1);
                const std::uint8_t row_tag = ball_is_glass[b] ? 1u : (ball_is_hot[b] ? 2u : 0u);
                for (int y = y0; y <= y1; ++y) {
                    const int dy = std::abs(y - ym);
                    const int bonus = (base_w * (half_h - dy)) / (2 * half_h);
                    lpt_row_weight[static_cast<size_t>(y)] += base_w + bonus;
                    if (row_tag) lpt_row_has_glass[static_cast<size_t>(y)] |= row_tag;
                }
            }
        } else if (sampling.ball_tiles.masks && sampling.ball_tiles.gx > 0 && sampling.ball_tiles.gy > 0) {
            if (stage == 2 && rt_ball_spp_table_ptr) {
                for (int b = 0; b < 16; ++b) {
                    if (rt_ball_spp_table_ptr[b] >= 16u) hot_ball_mask |= static_cast<uint16_t>(1u << b);
                }
            }
            for (int ty = 0; ty < sampling.ball_tiles.gy; ++ty) {
                const uint16_t* const trow =
                    sampling.ball_tiles.masks + static_cast<size_t>(ty) * static_cast<size_t>(sampling.ball_tiles.gx);
                uint16_t row_or = 0u;
                int ball_tiles = 0;
                int glass_tiles = 0;
                int hot_opq_tiles = 0;
                for (int tx = 0; tx < sampling.ball_tiles.gx; ++tx) {
                    const uint16_t m = trow[tx];
                    if (m) {
                        row_or |= m;
                        ++ball_tiles;
                        if (stage == 2 && (m & kGlassMask)) ++glass_tiles;
                        else if (stage == 2 && (m & hot_ball_mask)) ++hot_opq_tiles;
                    }
                }
                if (!row_or) continue;
                const int add = glass_tiles * 16 + hot_opq_tiles * 8 + ball_tiles * 3;
                const int y0 = ty << 3;
                const int y1 = std::min(h, y0 + 8);
                const std::uint8_t row_tag = static_cast<std::uint8_t>((glass_tiles > 0 ? 1u : 0u) | (hot_opq_tiles > 0 ? 2u : 0u));
                for (int y = y0; y < y1; ++y) {
                    lpt_row_weight[static_cast<size_t>(y)] += add;
                    if (row_tag) lpt_row_has_glass[static_cast<size_t>(y)] |= row_tag;
                }
            }
        }
        if (rt_disocclude && !svgf_dis_dirty.overflow) {
            for (int k = 0; k < svgf_dis_dirty.count; ++k) {
                const BallStampRect& rc = svgf_dis_dirty.rects[k];
                if (rc.x0 > rc.x1 || rc.y0 > rc.y1) continue;
                const int y0 = std::max(0, rc.y0);
                const int y1 = std::min(h - 1, rc.y1);
                const int add = std::max(2, (rc.x1 - rc.x0 + 1) >> 4);
                for (int y = y0; y <= y1; ++y) {
                    lpt_row_weight[static_cast<size_t>(y)] += add;
                    lpt_row_bg[static_cast<size_t>(y)] += add;
                }
            }
        }
        if (use_penumbra_grid && sampling.penumbra.cells && sampling.penumbra.cell_px > 0) {
            const int pgx = sampling.penumbra.gx, pgy = sampling.penumbra.gy, pcp = sampling.penumbra.cell_px;
            for (int cy = 0; cy < pgy; ++cy) {
                const acg_scene_detail::PenumbraCell* const crow =
                    sampling.penumbra.cells + static_cast<size_t>(cy) * static_cast<size_t>(pgx);
                int pen_score = 0;
                for (int cx = 0; cx < pgx; ++cx) {
                    const acg_scene_detail::PenumbraCell& c = crow[cx];
                    if (c.blocker_mask || c.contact_mask) pen_score += 2;
                    else if (!(c.static_clear && c.valid_rect) || c.clipped) pen_score += 1;
                }
                const int add = std::min(32, pen_score >> 2);
                if (!add) continue;
                const int y0 = cy * pcp;
                const int y1 = std::min(h, y0 + pcp);
                for (int y = y0; y < y1; ++y) {
                    lpt_row_weight[static_cast<size_t>(y)] += add;
                    lpt_row_bg[static_cast<size_t>(y)] += add;
                }
            }
        }
        std::uint32_t max_us = 0u;
        if (lpt_have_prev_cost) {
            for (int y = 0; y < h; ++y) {
                const std::uint32_t v = lpt_prev_row_us[static_cast<size_t>(y)];
                if (v > max_us) max_us = v;
            }
            if (max_us > 0u) {
                for (int y = 0; y < h; ++y) {
                    const int y0 = y > 2 ? y - 2 : 0;
                    const int y1 = y + 2 < h ? y + 2 : h - 1;
                    std::uint32_t peak = 0u;
                    for (int ny = y0; ny <= y1; ++ny) {
                        const std::uint32_t v = lpt_prev_row_us[static_cast<size_t>(ny)];
                        if (v > peak) peak = v;
                    }
                    int meas = static_cast<int>((static_cast<std::uint64_t>(peak) * 384u) / max_us);
                    if (meas < 64) meas &= ~7;
                    const int heur = std::min(127, lpt_row_weight[static_cast<size_t>(y)]);
                    lpt_row_weight[static_cast<size_t>(y)] = meas + heur;
                }
            }
        }
        // Align horizontal strip boundaries to lcm(8, penumbra.cell_px) so every strip
        // matches exact unsplit [x0, x1) tile spans (strictly 0-byte identical).
        int strip_align = 8;
        bool can_split = (w >= 128) &&
            (sampling.ball_tiles.masks != nullptr || (use_penumbra_grid && sampling.penumbra.cells != nullptr));
        if (use_penumbra_grid && sampling.penumbra.cells && sampling.penumbra.cell_px > 0) {
            const int pc = sampling.penumbra.cell_px;
            int a = 8, b = pc;
            while (b) { const int t = a % b; a = b; b = t; }
            const int lcm = (8 / a) * pc;
            if (lcm > 0 && lcm <= 64) strip_align = lcm;
            else can_split = false;
        }
        if (w < 2 * strip_align) can_split = false;
        const int glass_step = ((std::max(strip_align, 32) + strip_align - 1) / strip_align) * strip_align;
        const int hot_step = glass_step;
        const int ultra_step = ((std::max(strip_align, 16) + strip_align - 1) / strip_align) * strip_align;

        lpt_work_items.clear();
        for (int y = 0; y < h; ++y) {
            int row_wt = lpt_row_weight[static_cast<size_t>(y)];
            if (row_wt < 0) row_wt = 0;
            else if (row_wt > kLptMaxBucket) row_wt = kLptMaxBucket;
            const std::uint8_t hot_flags = lpt_row_has_glass[static_cast<size_t>(y)];
            const bool has_glass = (hot_flags & 1u) != 0u;
            const bool has_hot = (hot_flags != 0u);
            if (!can_split || (!has_hot && row_wt < 128)) {
                lpt_work_items.push_back({y, 0, w, row_wt});
                continue;
            }
            int cuts[64];
            int ncuts = 0;
            auto add_cut = [&](int cx) {
                if (cx > 0 && cx < w && ncuts < 62) cuts[ncuts++] = cx;
            };
            cuts[ncuts++] = 0;
            cuts[ncuts++] = w;
            const int n_coarse = (row_wt >= 192) ? 8 : ((has_glass || row_wt >= 128) ? 4 : 2);
            const int coarse_step = std::max(strip_align, ((w / n_coarse) / strip_align) * strip_align);
            for (int cx = coarse_step; cx < w; cx += coarse_step) add_cut(cx);
            if (has_hot && stage == 2) {
                if (svgf_have_prev_ball_rects) {
                    for (int b = 0; b < 16; ++b) {
                        if (!ball_is_hot[b]) continue;
                        const BallStampRect& rc = svgf_prev_ball_rects[b];
                        if (rc.x0 > rc.x1 || y < rc.y0 || y > rc.y1) continue;
                        const int ax0 = (std::max(0, rc.x0) / strip_align) * strip_align;
                        const int ax1 = std::min(w, ((std::min(w - 1, rc.x1) / strip_align) + 1) * strip_align);
                        const int step = ball_is_glass[b] ? glass_step
                            : (ball_hot_tier[b] >= 2u ? strip_align
                               : (ball_hot_tier[b] == 1u ? ultra_step : hot_step));
                        for (int cx = ax0; cx <= ax1; cx += step) add_cut(cx);
                        add_cut(ax1);
                    }
                } else if (sampling.ball_tiles.masks && (y >> 3) < sampling.ball_tiles.gy) {
                    const uint16_t* const trow =
                        sampling.ball_tiles.masks + static_cast<size_t>(y >> 3) * static_cast<size_t>(sampling.ball_tiles.gx);
                    for (int tx = 0; tx < sampling.ball_tiles.gx; ++tx) {
                        const uint16_t m = trow[tx];
                        if (!(m & hot_ball_mask)) continue;
                        const int step = (m & kGlassMask) ? glass_step : hot_step;
                        const int gx0 = ((tx << 3) / strip_align) * strip_align;
                        const int gx1 = std::min(w, gx0 + step);
                        add_cut(gx0);
                        add_cut(gx1);
                    }
                }
            }
            // Insertion sort + deduplicate tiny cut array
            for (int i = 1; i < ncuts; ++i) {
                const int key = cuts[i];
                int j = i - 1;
                while (j >= 0 && cuts[j] > key) { cuts[j + 1] = cuts[j]; --j; }
                cuts[j + 1] = key;
            }
            int ucuts = 1;
            for (int i = 1; i < ncuts; ++i) {
                if (cuts[i] != cuts[ucuts - 1]) cuts[ucuts++] = cuts[i];
            }
            const int bg_wt = std::min(32, lpt_row_bg[static_cast<size_t>(y)]);
            const int meas_wt = (max_us > 0u)
                ? static_cast<int>((static_cast<std::uint64_t>(lpt_prev_row_us[static_cast<size_t>(y)]) * 192u) / max_us)
                : 0;
            for (int i = 0; i + 1 < ucuts; ++i) {
                const int sx0 = cuts[i], sx1 = cuts[i + 1];
                const int sw_px = sx1 - sx0;
                int sw = std::max(1, ((bg_wt + (meas_wt >> 1)) * sw_px + (w >> 1)) / w);
                bool strip_hot = false;
                if (svgf_have_prev_ball_rects) {
                    for (int b = 0; b < 16; ++b) {
                        const BallStampRect& rc = svgf_prev_ball_rects[b];
                        if (rc.x0 > rc.x1 || y < rc.y0 || y > rc.y1) continue;
                        const int ov0 = std::max(sx0, rc.x0);
                        const int ov1 = std::min(sx1, rc.x1 + 1);
                        if (ov1 <= ov0) continue;
                        const int ov = ov1 - ov0;
                        strip_hot = true;
                        if (ball_is_glass[b]) {
                            sw += std::min(384, std::max(128, (ball_w[b] * ov * 3) >> 1));
                        } else if (ball_is_hot[b]) {
                            sw += std::min(320, std::max(96, (ball_w[b] * ov * 3) >> 2));
                        } else {
                            sw += std::min(256, std::max(24, (ball_w[b] * ov) >> 1));
                        }
                    }
                } else if (sampling.ball_tiles.masks && (y >> 3) < sampling.ball_tiles.gy) {
                    const uint16_t* const trow =
                        sampling.ball_tiles.masks + static_cast<size_t>(y >> 3) * static_cast<size_t>(sampling.ball_tiles.gx);
                    const int tx0 = sx0 >> 3;
                    const int tx1 = std::min(sampling.ball_tiles.gx, (sx1 + 7) >> 3);
                    int bt = 0, gt = 0;
                    for (int tx = tx0; tx < tx1; ++tx) {
                        const uint16_t m = trow[tx];
                        if (m) {
                            ++bt;
                            if (stage == 2 && (m & kGlassMask)) ++gt;
                        }
                    }
                    if (bt > 0) {
                        strip_hot = true;
                        sw += gt * 96 + bt * 16;
                    }
                }
                if (rt_disocclude && !svgf_dis_dirty.overflow) {
                    for (int k = 0; k < svgf_dis_dirty.count; ++k) {
                        const BallStampRect& rc = svgf_dis_dirty.rects[k];
                        if (rc.x0 > rc.x1 || y < rc.y0 || y > rc.y1) continue;
                        const int ov0 = std::max(sx0, rc.x0);
                        const int ov1 = std::min(sx1, rc.x1 + 1);
                        if (ov1 > ov0) {
                            strip_hot = true;
                            sw += std::max(4, (ov1 - ov0) >> 2);
                        }
                    }
                }
                if (strip_hot && meas_wt > 0) sw += (meas_wt >> 1);
                if (sw < 0) sw = 0;
                else if (sw > kLptMaxBucket) sw = kLptMaxBucket;
                lpt_work_items.push_back({y, sx0, sx1, sw});
            }
        }
        int bucket_cnt[kLptMaxBucket + 1]{};
        for (const RenderWorkItem& it : lpt_work_items) ++bucket_cnt[it.weight];
        int pos = 0;
        int bucket_off[kLptMaxBucket + 1];
        for (int b = kLptMaxBucket; b >= 0; --b) {
            bucket_off[b] = pos;
            pos += bucket_cnt[b];
        }
        lpt_work_sorted.resize(lpt_work_items.size());
        for (const RenderWorkItem& it : lpt_work_items) {
            lpt_work_sorted[static_cast<size_t>(bucket_off[it.weight]++)] = it;
        }
        lpt_item_us.assign(lpt_work_sorted.size(), 0u);
        use_lpt_work = true;
    }
#endif
    std::uint64_t t_hits=0, t_misses=0, t_stores=0;
    std::uint64_t rt_adapt_samples=0;
    const auto render_rows = [&](auto single_pose,auto fixed_stage) {
        constexpr bool single = decltype(single_pose)::value;
        constexpr int specialized_stage=decltype(fixed_stage)::value;
        std::uint8_t* const tvis_base=temporal_window>1?temporal_vis.data():nullptr;
        const acg_scene_detail::TemporalShadowState* const tstate_ptr=temporal_window>1?&temporal_state:nullptr;
#ifdef _OPENMP
        const int n_work = use_lpt_work ? static_cast<int>(lpt_work_sorted.size()) : h;
#else
        const int n_work = h;
#endif
        if constexpr (single) {
            if (use_rt_adaptive && simple_budget && !tvis_base && svgf_mode) {
                const auto& b0 = prepared[0];
                const acg_svgf::HistoryPixel* const prev_hist_base =
                    rt_amortize ? svgf_state.prev_history() : nullptr;
                const std::uint8_t* const static_safe_base =
                    (rt_amortize && prev_hist_base) ? svgf_static_safe.data() : nullptr;
                const std::uint8_t* const dis_base =
                    rt_disocclude ? svgf_disocclude.data() : nullptr;
                const std::uint8_t* const ball_halo_base =
                    active_ball_halo ? svgf_ball_halo.data() : nullptr;
                // Mode 1: period-2 parity (h>=12; 0-byte exact legacy).
                // Mode 2: paired-frame period-4 parity ((frame >> 1) & 1, h>=20; 0-byte exact legacy).
                // Mode 3: warmup-free 50% 4x1 micro-tile checkerboard (h>=12) + per-pixel rendered-count QMC.
                // Mode 4: adaptive 2-tier 50%/75% 4x1 micro-tile stagger (h>=16 & rel_var<=0.15 -> 75% bit-reversed
                //         phase, else h>=12 -> 50% fallback) + per-pixel rendered-count QMC.
                // Mode 5: surface-aware 2-tier 4x1 micro-tile stagger (unocc Felt: h>=12/14 & rvar<=0.15*m1^2+0.005;
                //         clipped Felt: h>=12/20; Non-Felt: h>=15/20 & rel_var<=0.05) + per-pixel rendered-count QMC.
                const int frame_parity = static_cast<int>((rt_amortize == 2 ? (frame >> 1) : frame) & 1u);
                const int amort_target4 = static_cast<int>(((frame & 1u) << 1) | ((frame >> 1) & 1u));
                std::uint16_t* const amort_qmc_base = amort_qmc_cnt.empty() ? nullptr : amort_qmc_cnt.data();
                RenderRowCtx rctx{};
                rctx.w = w; rctx.h = h; rctx.stage = stage; rctx.spp = spp;
                rctx.footprint = footprint;
                rctx.b0 = &b0;
                rctx.shadow_base = shadow_cache;
                rctx.sampling = &sampling;
                rctx.lin_base = svgf_linear.data();
                rctx.gb_base = svgf_gbuf.data();
                rctx.rt_adaptive = rt_adaptive;
                rctx.rt_glass_spp = rt_glass_spp;
                rctx.static_safe_base = static_safe_base;
                rctx.prev_hist_base = prev_hist_base;
                rctx.frame_parity = frame_parity;
                rctx.dis_base = dis_base;
                rctx.dis_uncover_spp = dis_budget.uncover_spp;
                rctx.dis_wake_spp = dis_budget.wake_spp;
                rctx.rt_ball_spp = rt_ball_spp;
                rctx.ball_halo_base = ball_halo_base;
                rctx.rt_static_ball_spp = rt_static_ball_spp;
                rctx.rt_static_ball_mask = rt_static_ball_mask;
                rctx.rt_amortize_mode = rt_amortize;
                rctx.amort_target4 = amort_target4;
                rctx.amort_qmc_base = amort_qmc_base;
                rctx.dir_base = svgf_direct_split ? svgf_direct.data() : nullptr;
                rctx.rt_ball_spp_table = rt_ball_spp_table_ptr;
                rctx.direct_all_static = (svgf_direct_split >= 3);
                rctx.direct_include_floor = (svgf_direct_split >= 5);
                rctx.direct_timber_bevel = (svgf_direct_split >= 6);
                rctx.direct_pockets_and_vert = (svgf_direct_split >= 7);
#ifdef _OPENMP
                const bool measure_lpt = use_lpt_work && (!lpt_have_prev_cost || frame <= 2 || (frame & 7u) == 0u);
                // 2D LPT strip order launches heavy glass/ball strips first on Super cores; dynamic,1 eliminates tail stragglers.
                #pragma omp parallel for schedule(dynamic, 1) reduction(+:rt_adapt_samples)
#endif
                for (int wi = 0; wi < n_work; ++wi) {
#ifdef _OPENMP
                    const int y = use_lpt_work ? lpt_work_sorted[static_cast<size_t>(wi)].y : wi;
                    const int x0 = use_lpt_work ? lpt_work_sorted[static_cast<size_t>(wi)].x0 : 0;
                    const int x1 = use_lpt_work ? lpt_work_sorted[static_cast<size_t>(wi)].x1 : w;
                    const auto row_t0 = measure_lpt ? Clock::now() : Clock::time_point{};
#else
                    const int y = wi, x0 = 0, x1 = w;
#endif
                    const RowSeed seed = row_seed(y, frame_seed);
                    if (svgf_direct_split) {
                        rt_adapt_samples += render_row_fast<specialized_stage, true, true, true>(
                            y, x0, x1, seed, rctx);
                    } else {
                        rt_adapt_samples += render_row_fast<specialized_stage, true, true, false>(
                            y, x0, x1, seed, rctx);
                    }
#ifdef _OPENMP
                    if (measure_lpt) {
                        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - row_t0).count();
                        lpt_item_us[static_cast<size_t>(wi)] =
                            static_cast<std::uint32_t>(us < 1 ? 1 : (us > 1000000 ? 1000000 : us));
                    }
#endif
                }
                return;
            }
        }
        RenderRowCtx rctx{};
        if constexpr (single) {
            rctx.w = w; rctx.h = h; rctx.stage = stage; rctx.spp = spp;
            rctx.footprint = footprint;
            rctx.b0 = &prepared[0];
            rctx.shadow_base = shadow_cache;
            rctx.sampling = &sampling;
            rctx.pixels_base = pixels;
            rctx.lin_base = svgf_mode ? svgf_linear.data() : nullptr;
            rctx.gb_base = (svgf_mode && svgf_direct_split) ? svgf_gbuf.data() : nullptr;
            rctx.dir_base = (svgf_mode && svgf_direct_split) ? svgf_direct.data() : nullptr;
            rctx.direct_all_static = (svgf_direct_split >= 3);
            rctx.direct_include_floor = (svgf_direct_split >= 5);
            rctx.direct_timber_bevel = (svgf_direct_split >= 6);
            rctx.direct_pockets_and_vert = (svgf_direct_split >= 7);
        }
#ifdef _OPENMP
        // 2D LPT strip order + dynamic,1 balances heavy ball/glass rows without chunking stragglers.
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:t_hits,t_misses,t_stores)
#endif
        for (int wi = 0; wi < n_work; ++wi) {
#ifdef _OPENMP
            const int y = use_lpt_work ? lpt_work_sorted[static_cast<size_t>(wi)].y : wi;
            const int x0 = use_lpt_work ? lpt_work_sorted[static_cast<size_t>(wi)].x0 : 0;
            const int x1 = use_lpt_work ? lpt_work_sorted[static_cast<size_t>(wi)].x1 : w;
            const auto row_t0 = use_lpt_work ? Clock::now() : Clock::time_point{};
#else
            const int y = wi, x0 = 0, x1 = w;
#endif
            const size_t offset = static_cast<size_t>(y) * w;
            RGB8* const row = pixels + offset;
            const float* const shadows = shadow_cache?shadow_cache + offset:nullptr;
            RowSeed seed = row_seed(y,frame_seed);
#if defined(__GNUC__) || defined(__clang__)
            if(sampling.local_spp || sampling.bed_spp) {
                using namespace acg_scene_detail;
                const float row_z=camera_plane(0,y+.5f,w,h,footprint).z/camera_cos;
                seed.ball_candidates=ball_candidates_for_row(row_z,prepared[0]);
            }
#endif
            if constexpr (single) {
                if (simple_budget && !tvis_base) {
                    if (svgf_mode) {
                        if (svgf_direct_split) {
                            (void)render_row_fast<specialized_stage, true, false, true>(
                                y, x0, x1, seed, rctx);
                        } else {
                            (void)render_row_fast<specialized_stage, true, false, false>(
                                y, x0, x1, seed, rctx);
                        }
                    } else {
                        (void)render_row_fast<specialized_stage, false, false, false>(
                            y, x0, x1, seed, rctx);
                    }
#ifdef _OPENMP
                    if (use_lpt_work) {
                        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - row_t0).count();
                        lpt_item_us[static_cast<size_t>(wi)] =
                            static_cast<std::uint32_t>(us < 1 ? 1 : (us > 1000000 ? 1000000 : us));
                    }
#endif
                    continue;
                }
            }
            if (svgf_mode) {
                float* const lin_row = svgf_linear.data() + 3 * offset;
                float* const dir_row = svgf_direct_split ? (svgf_direct.data() + 3 * offset) : nullptr;
                const bool direct_all_static = (svgf_direct_split >= 3);
                const bool direct_include_floor = (svgf_direct_split >= 5);
                const bool direct_timber_bevel = (svgf_direct_split >= 6);
                const bool direct_pockets_and_vert = (svgf_direct_split >= 7);
                for (int x = x0; x < x1; ++x) {
                    float* dir_out = nullptr;
                    if (dir_row) {
                        const acg_svgf::GBufferPixel& cgb = svgf_gbuf[offset + static_cast<size_t>(x)];
                        if (acg_scene_detail::is_direct_split_static_mesh_id(
                                cgb.mesh_id, cgb.ny, direct_all_static, direct_include_floor,
                                direct_timber_bevel, direct_pockets_and_vert)) {
                            dir_out = dir_row + 3 * static_cast<size_t>(x);
                        }
                    }
                    (void)render_pixel<single,specialized_stage>(x,y,w,h,footprint,stage,spp,prepared,poses,seed,
                                                                  shadows?shadows[x]:-1.f,sampling,
                                                                  tvis_base?(tvis_base+(offset+static_cast<size_t>(x))*temporal_pixel_stride):nullptr,
                                                                  tstate_ptr,
                                                                  tstate_ptr?&t_hits:nullptr,
                                                                  tstate_ptr?&t_misses:nullptr,
                                                                  tstate_ptr?&t_stores:nullptr,
                                                                  lin_row + 3 * static_cast<size_t>(x),
                                                                  dir_out,
                                                                  direct_all_static,
                                                                  direct_include_floor,
                                                                  direct_timber_bevel,
                                                                  direct_pockets_and_vert);
                }
            } else {
                for (int x = x0; x < x1; ++x)
                    row[x] = render_pixel<single,specialized_stage>(x,y,w,h,footprint,stage,spp,prepared,poses,seed,
                                                                  shadows?shadows[x]:-1.f,sampling,
                                                                  tvis_base?(tvis_base+(offset+static_cast<size_t>(x))*temporal_pixel_stride):nullptr,
                                                                  tstate_ptr,
                                                                  tstate_ptr?&t_hits:nullptr,
                                                                  tstate_ptr?&t_misses:nullptr,
                                                                  tstate_ptr?&t_stores:nullptr,
                                                                  nullptr);
            }
#ifdef _OPENMP
            if (use_lpt_work) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - row_t0).count();
                lpt_item_us[static_cast<size_t>(wi)] =
                    static_cast<std::uint32_t>(us < 1 ? 1 : (us > 1000000 ? 1000000 : us));
            }
#endif
        }
    };
    using DynamicStage=std::integral_constant<int,-1>;
    if(extras_cfg.any_enabled()) {
        if(extras_cfg.mipmap || extras_cfg.mipmap_l0) (void)acg_extras::shared_mipmap();
        if(extras_cfg.dispersion) (void)acg_extras::shared_spectral_table();
        if(extras_cfg.hdr_env) (void)acg_extras::shared_hdr_env();
        std::vector<Vec> extras_lin(extras_cfg.toon ? count : 0u);
        std::vector<acg_extras::ToonGBuf> extras_toon(extras_cfg.toon ? count : 0u);
        acg_extras::ExtrasConfig toon_guide_cfg = extras_cfg;
        toon_guide_cfg.no_aa = true;
        toon_guide_cfg.dof_pinhole = true;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4)
#endif
        for(int y=0;y<h;++y) {
            const size_t offset=static_cast<size_t>(y)*static_cast<size_t>(w);
            RGB8* const row=pixels+offset;
            const RowSeed rseed=row_seed(y,frame_seed);
            for(int x=0;x<w;++x) {
                const auto column=static_cast<u32>(x);
                const u32 first=mix_bits(rseed.sample_key^column);
                const u32 path_key=rseed.path_key^acg_scene_detail::hash32(column+0x9e3779b9u);
                if(extras_cfg.toon) {
                    acg_scene_detail::Rng grng={acg_scene_detail::hash32((first?first:base_seed)^path_key)};
                    float gpa=0.f;
                    const acg_scene_detail::Ray gray=acg_extras::sample_extras_camera(
                        x,y,w,h,footprint,stage,toon_guide_cfg,grng,gpa);
                    extras_toon[offset+static_cast<size_t>(x)]=acg_extras::capture_toon_gbuf(
                        gray,prepared[0],stage,footprint,gpa,toon_guide_cfg,grng);
                }
                float r=0.f,g=0.f,b=0.f;
                for(int s=0;s<spp;++s) {
                    const u32 seed=mix_bits(first+static_cast<u32>(s));
                    acg_scene_detail::Rng rng={acg_scene_detail::hash32((seed?seed:base_seed)^path_key)};
                    float pa=0.f;
                    const acg_scene_detail::Ray ray=acg_extras::sample_extras_camera(
                        x,y,w,h,footprint,stage,extras_cfg,rng,pa);
                    Vec v{};
                    if (sampling.motion_interp && poses >= 2u) {
                        const float jitter = float(mix_bits(seed ^ 0xba7c19u) & 0xffffffu) * (1.f / 16777216.f);
                        const float u = (float(s) + jitter) / float(spp);
                        const float scaled = u * float(poses - 1u);
                        unsigned p0 = static_cast<unsigned>(scaled);
                        if (p0 >= poses - 1u) p0 = poses - 2u;
                        const float alpha = scaled - float(p0);
                        Balls interp_b{};
                        acg_scene_detail::interpolate_balls(interp_b, prepared[p0], prepared[p0 + 1u], alpha);
                        v=acg_extras::trace_extended(ray,interp_b,stage,footprint,pa,extras_cfg,rng,s,spp,nullptr);
                    } else {
                        const unsigned pose=(poses==1u)?0u:
                            static_cast<unsigned>((static_cast<std::uint64_t>(mix_bits(seed^0xba7c19u))*poses)>>32);
                        v=acg_extras::trace_extended(ray,prepared[pose],stage,footprint,pa,extras_cfg,rng,s,spp,nullptr);
                    }
                    r+=v.x; g+=v.y; b+=v.z;
                }
                const float inv=1.f/float(spp);
                if(extras_cfg.toon) {
                    extras_lin[offset+static_cast<size_t>(x)]={r*inv,g*inv,b*inv};
                } else {
                    row[x]={display_byte(r*inv),display_byte(g*inv),display_byte(b*inv)};
                }
            }
        }
        if(extras_cfg.toon) {
            std::vector<Vec> toon_out;
            acg_extras::apply_toon_stylization(w,h,extras_lin,extras_toon,toon_out);
            for(size_t i=0;i<count;++i) {
                pixels[i]={display_byte(toon_out[i].x),display_byte(toon_out[i].y),display_byte(toon_out[i].z)};
            }
        }
    } else if (pca_active) {
        int pca_cand = 0, pca_acc = 0, pca_fb = 0;
        const int pca_eff_anchor_spp = acg_pca::effective_anchor_spp(pca_opt, spp, svgf_mode);
        const auto pca_t0 = Clock::now();
        pca_basis.classify_frame(
            prepared[0],
            (svgf_mode && svgf_have_prev) ? &svgf_prev_balls : nullptr,
            pca_opt.guard,
            (svgf_mode && rt_disocclude > 0) ? svgf_disocclude.data() : nullptr,
            pca_tile_state, pca_pixel_role, pca_cand,
            (pca_opt.pca_plus >= 1) ? &cpu_pca_runtime : nullptr,
            live_reset_history);
        const double pca_cls_ms = elapsed_ms(pca_t0);

        const acg_svgf::HistoryPixel* const prev_hist_base =
            (svgf_mode && rt_amortize) ? svgf_state.prev_history() : nullptr;
        const std::uint8_t* const static_safe_base =
            (svgf_mode && rt_amortize && prev_hist_base) ? svgf_static_safe.data() : nullptr;
        const std::uint8_t* const dis_base =
            (svgf_mode && rt_disocclude) ? svgf_disocclude.data() : nullptr;
        const std::uint8_t* const ball_halo_base =
            (svgf_mode && active_ball_halo) ? svgf_ball_halo.data() : nullptr;
        std::uint16_t* const amort_qmc_base = amort_qmc_cnt.empty() ? nullptr : amort_qmc_cnt.data();
        const int frame_parity = static_cast<int>((rt_amortize == 2 ? (frame >> 1) : frame) & 1u);
        const int amort_target4 = static_cast<int>(((frame & 1u) << 1) | ((frame >> 1) & 1u));
        const float amort_hist_min = (rt_amortize == 2) ? 20.f : 12.f;
        const bool direct_all_static = (svgf_mode && svgf_direct_split >= 3);
        const bool has_direct_split = (svgf_mode && svgf_direct_split != 0);
        constexpr std::int16_t kMeshFelt = 0;
        constexpr std::int16_t kMeshFloor = static_cast<std::int16_t>(1 + static_cast<int>(acg_scene_detail::Floor));
        constexpr std::int16_t kMeshTimber = static_cast<std::int16_t>(1 + static_cast<int>(acg_scene_detail::Timber));
        constexpr std::int16_t kMeshCushion = static_cast<std::int16_t>(1 + static_cast<int>(acg_scene_detail::CushionCloth));

        auto trace_cpu_pca_pixel = [&](int x, int y, const RowSeed& seed, bool is_anchor, std::uint64_t& samp_acc) {
            const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
            const size_t idx = row_off + static_cast<size_t>(x);
            Sampling px_sampling = sampling;
            bool unocc_cell = false;
            if (svgf_mode && rt_adaptive > 0 && sampling.penumbra.cells) {
                const acg_scene_detail::PenumbraHint ph =
                    acg_scene_detail::lookup_penumbra_hint(sampling.penumbra, x, y);
                unocc_cell = (ph.certified_cell && !ph.clipped_cell && ph.blocker_mask == 0 && ph.contact_mask == 0);
            }
            const std::uint8_t dis_flg = dis_base ? dis_base[idx] : static_cast<std::uint8_t>(0u);
            const bool is_ball_halo = (ball_halo_base != nullptr && ball_halo_base[idx] != 0u);
            if (!is_anchor && svgf_mode && rt_amortize > 0 && static_safe_base && prev_hist_base) {
                if (acg_svgf::rt_amortize_should_skip(
                        x, y, rt_amortize, frame_parity, amort_target4, amort_hist_min,
                        static_safe_base + row_off, prev_hist_base + row_off,
                        dis_flg, is_ball_halo,
                        svgf_gbuf.data() + row_off, unocc_cell)) {
                    svgf_linear[3 * idx + 0] = -1.f;
                    svgf_linear[3 * idx + 1] = 0.f;
                    svgf_linear[3 * idx + 2] = 0.f;
                    return;
                }
                if (amort_qmc_base && static_safe_base[idx] == 1u) {
                    px_sampling.stbn_frame = amort_qmc_base[idx]++;
                }
            }
            int px_spp = spp;
            if (is_anchor) {
                px_spp = pca_eff_anchor_spp;
                if (pca_opt.pca_plus >= 1 && pca_decay != 0 &&
                    !cpu_pca_grid_tile_id.empty() && !cpu_pca_runtime.tile_converged.empty()) {
                    const int tid = acg_pca::lookup_tile_id(
                        cpu_pca_grid_tile_id.data(), pca_basis.grid_nx, pca_basis.grid_ny, pca_basis.tile_px, x, y);
                    if (tid >= 0) px_spp = acg_pca::decayed_anchor_spp(px_spp, cpu_pca_runtime.tile_converged[static_cast<size_t>(tid)]);
                }
                if (pca_anchor_edge_all) {
                    px_sampling.path_control.edge_wake_strat = 0u;
                    px_sampling.path_control.edge_wake_mask = 0u;
                }
            } else if (svgf_mode && use_rt_adaptive) {
                const acg_svgf::GBufferPixel& gb = svgf_gbuf[idx];
                const std::int16_t mid = gb.mesh_id;
                if (rt_adaptive > 0) {
                    bool edge_pen_block = false;
                    if constexpr (acg_scene_detail::edge_light_gain > 0.f) {
                        edge_pen_block = ((dis_flg & acg_svgf::kDisWakeEdgePen) != 0u);
                    }
                    const bool low_var = (mid == kMeshFloor) ||
                        (rt_adaptive <= 2 && mid == kMeshFelt && unocc_cell && !edge_pen_block) ||
                        (rt_adaptive == 2 && (mid == kMeshTimber || mid == kMeshCushion));
                    if (low_var) px_spp = 1;
                }
                if (dis_flg && !gb.is_glass) {
                    if ((dis_flg & acg_svgf::kDisGeoUncover) && dis_budget.uncover_spp > px_spp)
                        px_spp = dis_budget.uncover_spp;
                    if ((dis_flg & acg_svgf::kDisWakeMask) && dis_budget.wake_spp > px_spp)
                        px_spp = dis_budget.wake_spp;
                }
                if (gb.is_glass && rt_glass_spp > 0) {
                    int g_spp = rt_glass_spp;
                    if (rt_ball_spp_table_ptr && mid >= 100 && mid < 116) {
                        const int tbl = static_cast<int>(rt_ball_spp_table_ptr[mid - 100]);
                        if (acg_scene_detail::is_glass_mesh_id(mid)) {
                            if (tbl > 0) g_spp = tbl;
                        } else if (tbl > g_spp) {
                            g_spp = tbl;
                        }
                    }
                    if (g_spp > px_spp) px_spp = g_spp;
                    if (!rt_ball_spp_table_ptr && rt_ball_spp > px_spp && mid >= 100 && !acg_scene_detail::is_glass_mesh_id(mid))
                        px_spp = rt_ball_spp;
                    px_sampling.primary_sobol = !sampling.random_light;
                    px_sampling.path_control = sampling.path_control;
                    px_sampling.path_control.rr_start = 3;
                    px_sampling.path_control.primary_nee = 0;
                    px_sampling.path_control.indirect_nee = 0;
                    px_sampling.path_control.flux_nee = 0;
                    px_sampling.path_control.edge_wake_strat = 0;
                    px_sampling.path_control.edge_wake_mask = 0;
                } else if (rt_ball_spp > 0 && ((mid >= 100 && !gb.is_glass) || is_ball_halo)) {
                    if (rt_ball_spp_table_ptr && mid >= 100 && mid < 116 && rt_ball_spp_table_ptr[mid - 100] > 0u) {
                        const int tbl = static_cast<int>(rt_ball_spp_table_ptr[mid - 100]);
                        if (tbl > px_spp) px_spp = tbl;
                    } else if (rt_static_ball_spp > 0 && mid >= 100 && mid < 116 && ((rt_static_ball_mask >> (mid - 100)) & 1u)) {
                        if (rt_static_ball_spp > px_spp) px_spp = rt_static_ball_spp;
                    } else if (rt_ball_spp > px_spp) {
                        px_spp = rt_ball_spp;
                    }
                    px_sampling.primary_sobol = !sampling.random_light;
                    px_sampling.path_control = sampling.path_control;
                    px_sampling.path_control.rr_start = (ball_rr_start > 0 && mid >= 100 && !gb.is_glass)
                        ? static_cast<std::int8_t>(std::clamp(ball_rr_start, 1, 127))
                        : static_cast<std::int8_t>(std::max<int>(sampling.path_control.rr_start, 1));
                    px_sampling.path_control.primary_nee = 0;
                    px_sampling.path_control.indirect_nee = 0;
                    px_sampling.path_control.flux_nee = 0;
                    px_sampling.path_control.edge_wake_strat = 0;
                    px_sampling.path_control.edge_wake_mask = 0;
                }
            }
            samp_acc += static_cast<std::uint64_t>(px_spp);
            const bool direct_include_floor = (svgf_direct_split >= 5);
            const bool direct_timber_bevel = (svgf_direct_split >= 6);
            const bool direct_pockets_and_vert = (svgf_direct_split >= 7);
            float* dir_out = nullptr;
            if (has_direct_split) {
                const acg_svgf::GBufferPixel& gb = svgf_gbuf[idx];
                if (acg_scene_detail::is_direct_split_static_mesh_id(
                        gb.mesh_id, gb.ny, direct_all_static, direct_include_floor,
                        direct_timber_bevel, direct_pockets_and_vert)) {
                    dir_out = svgf_direct.data() + 3 * idx;
                }
            }
            (void)render_pixel<true, 2>(
                x, y, w, h, footprint, stage, px_spp, prepared, 1u, seed, -1.f, px_sampling,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                svgf_linear.data() + 3 * idx, dir_out, direct_all_static, direct_include_floor,
                direct_timber_bevel, direct_pockets_and_vert);
        };

        // Pass 1: Trace non-candidate pixels + candidate tile anchors (skipping pending interiors).
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 2) reduction(+:rt_adapt_samples)
#endif
        for (int y = 0; y < h; ++y) {
            const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
            const RowSeed seed = row_seed(y, frame_seed);
            for (int x = 0; x < w; ++x) {
                const std::uint8_t role = pca_pixel_role[row_off + static_cast<size_t>(x)];
                if (role == acg_pca::kRolePendingInterior) continue;
                trace_cpu_pca_pixel(x, y, seed, role == acg_pca::kRoleAnchor, rt_adapt_samples);
            }
        }

        // Pass 2: Parallel online ridge/PRESS/Trim-k solve + tile reconstruction.
        const auto pca_t1 = Clock::now();
        pca_basis.solve_and_reconstruct_cpu(
            pca_opt, svgf_mode,
            svgf_linear.data(),
            has_direct_split ? svgf_direct.data() : nullptr,
            pca_tile_state, pca_acc, pca_fb, pca_opt.total_threshold,
            (pca_opt.pca_plus >= 1) ? &cpu_pca_runtime : nullptr,
            (svgf_mode && svgf_static_cap) ? svgf_static_safe.data() : nullptr,
            (svgf_mode && rt_disocclude > 0) ? svgf_disocclude.data() : nullptr,
            live_reset_history);
        const double pca_solve_ms = elapsed_ms(pca_t1);

        // Pass 3: Trace ONLY non-anchor pixels of rejected fallback tiles.
        const auto pca_t2 = Clock::now();
        std::vector<int> fb_tiles;
        fb_tiles.reserve(static_cast<size_t>(pca_fb));
        for (int tid = 0; tid < pca_basis.num_tiles(); ++tid) {
            if (pca_tile_state[tid] == acg_pca::kTileFallback) fb_tiles.push_back(tid);
        }
        std::uint64_t pca_fb_px = 0;
        if (!fb_tiles.empty()) {
            const int tpx = pca_basis.tile_px;
            const int n_fb_rows = static_cast<int>(fb_tiles.size()) * tpx;
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 4) reduction(+:rt_adapt_samples, pca_fb_px)
#endif
            for (int ri = 0; ri < n_fb_rows; ++ri) {
                const int tid = fb_tiles[static_cast<size_t>(ri / tpx)];
                const int ly = ri % tpx;
                const acg_pca::TileCoord tc = pca_basis.tiles[static_cast<size_t>(tid)];
                const int y = tc.y0 + ly;
                const RowSeed seed = row_seed(y, frame_seed);
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
                for (int lx = 0; lx < tpx; ++lx) {
                    const int x = tc.x0 + lx;
                    if (pca_pixel_role[row_off + static_cast<size_t>(x)] != acg_pca::kRolePendingInterior) continue;
                    trace_cpu_pca_pixel(x, y, seed, false, rt_adapt_samples);
                    ++pca_fb_px;
                }
            }
        }
        const double pca_fb_ms = elapsed_ms(pca_t2);

        if (!svgf_mode) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int y = 0; y < h; ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
                display_bytes_row(
                    svgf_linear.data() + 3 * row_off,
                    reinterpret_cast<std::uint8_t*>(pixels + row_off),
                    3 * w);
            }
        }
        if (!live_pipe_mode || frame == 0) {
            const double acc_rate = pca_cand > 0 ? double(pca_acc) / double(pca_cand) : 0.0;
            std::cerr << "pca_online=1 frame=" << frame
                      << " tiles=" << pca_basis.num_tiles()
                      << " cand=" << pca_cand
                      << " acc=" << pca_acc
                      << " fb=" << pca_fb
                      << " acc_rate=" << std::fixed << std::setprecision(4) << acc_rate
                      << " fb_px=" << pca_fb_px
                      << " K=" << pca_basis.K
                      << " tile_px=" << pca_basis.tile_px
                      << " trim=" << pca_opt.trim
                      << " gate=" << (pca_opt.gate == acg_pca::GateMode::Press ? "press" : "insample")
                      << " guard=" << pca_opt.guard
                      << " th=" << std::setprecision(3) << acg_pca::effective_threshold(pca_opt, svgf_mode)
                      << " tot_th=" << pca_opt.total_threshold
                      << " anchor_spp=" << pca_eff_anchor_spp
                      << " cls_ms=" << pca_cls_ms
                      << " solve_ms=" << pca_solve_ms
                      << " fb_ms=" << pca_fb_ms
                      << '\n';
        }
    } else {
        if(stage==2 && poses==1) render_rows(std::true_type{},std::integral_constant<int,2>{});
        else if(poses==1) render_rows(std::true_type{},DynamicStage{});
        else render_rows(std::false_type{},DynamicStage{});
    }
#ifdef _OPENMP
    if (use_lpt_work && (!lpt_have_prev_cost || frame <= 2 || (frame & 7u) == 0u)) {
        std::fill(lpt_prev_row_us.begin(), lpt_prev_row_us.end(), 0u);
        for (size_t wi = 0; wi < lpt_work_sorted.size(); ++wi) {
            const int y = lpt_work_sorted[wi].y;
            const std::uint32_t add = lpt_item_us[wi];
            std::uint32_t& slot = lpt_prev_row_us[static_cast<size_t>(y)];
            slot = (slot + add > 1000000u) ? 1000000u : (slot + add);
        }
        lpt_have_prev_cost = true;
    }
#endif
    const double render_ms = elapsed_ms(render_start), d2h_ms = 0.0;
    if(temporal_window>1) {
        int moved=0;
        for(unsigned m=temporal_state.moved_mask;m;m&=m-1) ++moved;
        const std::uint64_t queries=t_hits+t_misses;
        const double rate=queries?double(t_hits)/double(queries):0.0;
        std::cerr << "temporal_shadow=1 window=" << temporal_window
                  << " batch=" << int(temporal_batch)
                  << " epoch_offset=" << temporal_epoch_offset
                  << " moved_balls=" << moved
                  << " reuse_hits=" << t_hits
                  << " reuse_misses=" << t_misses
                  << " stores=" << t_stores
                  << " hit_rate=" << std::fixed << std::setprecision(4) << rate
                  << " batch_prep_ms=" << std::setprecision(3) << batch_prep_ms << '\n';
    }
#ifdef ACG_COUNT_TRAVERSAL
    const auto& counters=acg_scene_detail::ball_counters;
    std::cerr << "traversal," << frame << ',' << counters.rays << ','
              << counters.boxes << ',' << counters.spheres << '\n';
#endif
    constexpr const char* backend = "cpu";
#endif
    if(filter_preview==1)
        filter_felt_preview<4,false>(image.get(),preview_mask.get(),preview_scratch.get(),w,h);
    else if(filter_preview==2)
        filter_felt_preview<3,true>(image.get(),preview_mask.get(),preview_scratch.get(),w,h);
    else if(filter_preview==3)
        filter_felt_box(image.get(),preview_mask.get(),box_scratch.get(),w,preview_bounds);
    else if(filter_preview==4)
        filter_felt_box<4,true>(image.get(),preview_mask.get(),linear_scratch.get(),w,preview_bounds);
    else if(filter_preview==5)
        filter_felt_box<4,true,true>(image.get(),preview_mask.get(),linear_scratch.get(),w,preview_bounds);
    else if(filter_preview>=6)
        filter_felt_box<4,true,true,true>(image.get(),preview_mask.get(),linear_scratch.get(),w,
                                        preview_bounds,sampling.felt_preview_feather);
    const auto far_filter_start=Clock::now();
    if(sampling.far_rail_filter)
        smooth_far_rail(image.get(),w,h,footprint,prepared[0],far_rail_filter);
    const double far_filter_ms=elapsed_ms(far_filter_start);
    double live_svgf_ms=0.0;
    if(svgf_mode) {
#ifdef __CUDACC__
        if(cuda_svgf) {
            live_svgf_ms = static_cast<double>(svgf_gpu_ms);
            svgf_prev_balls=prepared[0];
            svgf_have_prev=true;
            if(svgf_static_cap && use_penumbra_grid) {
                if(!use_gpu_penumbra) {
                    const size_t ncells=penumbra_cells.size();
                    for(size_t ci=0;ci<ncells;++ci) {
                        const auto& c=penumbra_cells[ci];
                        svgf_prev_penumbra_unocc[ci]=static_cast<std::uint8_t>(
                            ((c.valid_rect && c.static_clear && c.blocker_mask==0 && c.contact_mask==0)?1u:0u) |
                            ((c.edge_ball_clear!=0)?2u:0u));
                        if(svgf_static_penumbra && ci<svgf_prev_blocker_mask.size()) svgf_prev_blocker_mask[ci]=c.blocker_mask;
                    }
                }
                svgf_have_prev_penumbra=true;
                if(svgf_static_penumbra && !svgf_prev_blocker_mask.empty()) svgf_have_prev_blocker_mask=true;
            }
            if (!live_pipe_mode || frame == 0) {
            std::cerr << "svgf=" << svgf_mode << " cuda_svgf=1 levels=" << cuda_svgf_state.last_a_trous_levels()
                      << " kernel=" << svgf_kernel;
            if(svgf_fp16) std::cerr << " fp16=1";
            std::cerr << " separable=1";
            if(svgf_step_base!=2) std::cerr << " step_base=" << svgf_step_base;
            std::cerr << " gbuffer_ms=" << std::fixed << std::setprecision(3) << gbuffer_ms
                      << " svgf_ms=" << svgf_gpu_ms
                      << " dirty_rects=" << gbuf_dirty.count
                      << " dirty_px=" << gbuf_dirty.total_pixels;
            if(svgf_static_cap) {
                std::cerr << " static_cap=1";
                if(svgf_static_penumbra) std::cerr << " static_penumbra=" << svgf_static_penumbra;
                if(svgf_static_alpha_min!=0.05f) std::cerr << " static_alpha_min=" << svgf_static_alpha_min;
            }
            if(svgf_adaptive_levels) std::cerr << " adaptive_levels=" << (svgf_levels>0?svgf_adaptive_levels:0);
            if(svgf_direct_split) std::cerr << " direct_split=" << svgf_direct_split;
            if(svgf_spec_demod) std::cerr << " spec_demod=" << svgf_spec_demod;
            if(svgf_wake_ff) std::cerr << " wake_ff=1";
            if(neyman_active) std::cerr << " neyman=1";
            if(kpcn_enabled) std::cerr << " kpcn=" << kpcn_enabled;
            if(svgf_glass_temporal) std::cerr << " glass_temp=" << cuda_glass_cap[0] << ',' << cuda_glass_cap[1];
            if(svgf_ball_temporal) {
                int stat_balls=0;
                for(int b=0;b<16;++b) {
                    if(!acg_scene_detail::is_glass_ball(b) && cuda_ball_cap[b]>1)
                        ++stat_balls;
                }
                std::cerr << " ball_temp=" << stat_balls;
            }
            if(svgf_ball_reproj) std::cerr << " ball_reproj=" << svgf_ball_reproj;
            if(rt_adaptive) {
                std::cerr << " rt_adaptive=" << rt_adaptive
                          << " rt_glass_spp=" << rt_glass_spp
                          << " rt_glass_halo=" << active_glass_halo;
                if(rt_ball_spp) std::cerr << " rt_ball_spp=" << rt_ball_spp;
                if(rt_static_ball_spp) std::cerr << " rt_static_ball_spp=" << rt_static_ball_spp;
                if(rt_ball_adapt) std::cerr << " rt_ball_adapt=" << rt_ball_adapt;
                if(active_ball_halo) std::cerr << " rt_ball_halo=" << active_ball_halo;
                if(rt_amortize) std::cerr << " rt_amortize=" << rt_amortize;
                if(cuda_sample_split) std::cerr << " cuda_sample_split=1";
            }
            if(rt_disocclude) {
                std::cerr << " rt_disocclude=" << rt_disocclude
                          << " dis_ms=" << dis_gpu_ms;
            }
            std::cerr << '\n';
            }
        } else
#endif
        {
#ifdef __CUDACC__
            if(!need_device_gbuf) {
                const auto gb_start=Clock::now();
                if(!svgf_have_static_gbuf) {
                    build_svgf_static_gbuffer(svgf_static_gbuf.data(),w,h,footprint,stage,svgf_spec_demod);
                    if(svgf_static_cap)
                        build_svgf_static_base_safe(
                            svgf_static_base_safe.data(),svgf_static_gbuf.data(),w,h,footprint,
                            use_penumbra_grid?penumbra_cells.data():nullptr,
                            sampling.penumbra.gx,sampling.penumbra.gy,sampling.penumbra.cell_px,penumbra_clip);
                    svgf_have_static_gbuf=true;
                }
                BallStampRect prev_rects_copy[16];
                const bool had_prev_rects=svgf_have_prev_ball_rects;
                if(had_prev_rects)
                    std::memcpy(prev_rects_copy,svgf_prev_ball_rects,sizeof(prev_rects_copy));
                stamp_svgf_balls(svgf_gbuf.data(),svgf_static_gbuf.data(),w,h,footprint,prepared[0],stage,
                                 svgf_prev_ball_rects,svgf_have_prev_ball_rects,0,
                                 nullptr,nullptr,nullptr,0,nullptr,nullptr,
                                 ((svgf_ball_reproj==7 || svgf_ball_reproj==8)?2:(svgf_ball_reproj>=5?1:0)),time);
                if(had_prev_rects) {
                    svgf_gbuf_dirty_count=0;
                    for(int b=0;b<16;++b) {
                        const BallStampRect& r=prev_rects_copy[b];
                        if(r.x0<=r.x1 && r.y0<=r.y1) svgf_gbuf_dirty_rects[svgf_gbuf_dirty_count++]=r;
                    }
                    for(int b=0;b<16;++b) {
                        const BallStampRect& r=svgf_prev_ball_rects[b];
                        if(r.x0<=r.x1 && r.y0<=r.y1) svgf_gbuf_dirty_rects[svgf_gbuf_dirty_count++]=r;
                    }
                    svgf_have_gbuf_dirty=(svgf_gbuf_dirty_count>0);
                }
                if(svgf_static_cap) {
                    std::uint16_t moving_ball_mask = 0u;
                    if (!svgf_have_prev) {
                        moving_ball_mask = 0xFFFFu;
                    } else if (svgf_static_penumbra) {
                        for (int s = 0; s < 16; ++s) {
                            const float dx = prepared[0].c[s].x - svgf_prev_balls.c[s].x;
                            const float dy = prepared[0].c[s].y - svgf_prev_balls.c[s].y;
                            const float dz = prepared[0].c[s].z - svgf_prev_balls.c[s].z;
                            const float len2 = dx * dx + dy * dy + dz * dz;
                            if (!(len2 <= 1.e-8f)) moving_ball_mask |= static_cast<std::uint16_t>(1u << s);
                        }
                    }
                    build_svgf_static_safe(
                        svgf_static_safe.data(),svgf_static_base_safe.data(),svgf_gbuf.data(),
                        svgf_state.prev_mesh_id(),w,h,
                        prev_rects_copy,svgf_prev_ball_rects,svgf_ball_dx,svgf_ball_dy,
                        use_penumbra_grid?penumbra_cells.data():nullptr,
                        (use_penumbra_grid && svgf_have_prev_penumbra)?svgf_prev_penumbra_unocc.data():nullptr,
                        sampling.penumbra.gx,sampling.penumbra.gy,sampling.penumbra.cell_px,
                        frame>0 && svgf_have_prev && had_prev_rects && svgf_state.has_prev(), penumbra_clip,
                        svgf_static_penumbra,
                        (use_penumbra_grid && svgf_static_penumbra && svgf_have_prev_blocker_mask &&
                         svgf_prev_blocker_mask.size() == penumbra_cells.size())
                            ? svgf_prev_blocker_mask.data() : nullptr,
                        moving_ball_mask, nullptr, false, 0u, stage, nullptr);
                }
                gbuffer_ms=elapsed_ms(gb_start);
            }
#endif
            const auto sv_start=Clock::now();
            int svgf_glass_cap[2]={0,0};
            int svgf_glass_cap_extra[2]={0,0};
            int svgf_ball_cap[16]{};
            if(svgf_glass_temporal || svgf_ball_temporal) {
                float curr_c[16][3], prev_c[16][3];
                for(int b=0;b<16;++b) {
                    curr_c[b][0]=prepared[0].c[b].x;
                    curr_c[b][1]=prepared[0].c[b].y;
                    curr_c[b][2]=prepared[0].c[b].z;
                    prev_c[b][0]=svgf_prev_balls.c[b].x;
                    prev_c[b][1]=svgf_prev_balls.c[b].y;
                    prev_c[b][2]=svgf_prev_balls.c[b].z;
                }
                if(svgf_glass_temporal) {
                    acg_svgf::compute_glass_temporal_caps(
                        svgf_glass_cap,curr_c,prev_c,svgf_have_prev,footprint,
                        8,0.015f,10.f*acg_scene_detail::radius,svgf_ball_reproj==8);
                    if constexpr (acg_svgf::kHasExtraGlassBalls) {
                        acg_svgf::compute_extra_glass_temporal_caps(
                            svgf_glass_cap_extra,curr_c,prev_c,svgf_have_prev,footprint,
                            8,0.015f,10.f*acg_scene_detail::radius,svgf_ball_reproj==8);
                    }
                }
                if(svgf_ball_temporal) {
                    acg_svgf::compute_ball_temporal_caps(
                        svgf_ball_cap,curr_c,prev_c,svgf_have_prev,footprint,
                        svgf_ball_reproj>=1?16:8,0.015f,2.5f*acg_scene_detail::radius,
                        svgf_ball_reproj>=5?8.0f*acg_scene_detail::radius
                            :(svgf_ball_reproj>=3?6.0f*acg_scene_detail::radius:0.f));
                }
            }
            const std::uint32_t kAdaptiveLvl1Mask =
                (1u << 0) | (1u << (1 + static_cast<int>(acg_scene_detail::CushionCloth))) |
                ((svgf_adaptive_levels >= 3)
                    ? (1u << (1 + static_cast<int>(acg_scene_detail::Timber)))
                    : 0u) |
                ((svgf_adaptive_levels >= 4 && svgf_adaptive_levels < 6)
                    ? (1u << (1 + static_cast<int>(acg_scene_detail::Floor)))
                    : 0u);
            constexpr std::uint32_t kAdaptiveLvl0Mask = (1u << 0);
            const std::uint32_t kDirectSplitMask =
                (1u << 0) |
                (1u << (1 + static_cast<int>(acg_scene_detail::Timber))) |
                (1u << (1 + static_cast<int>(acg_scene_detail::CushionCloth))) |
                ((svgf_direct_split >= 5) ? (1u << (1 + static_cast<int>(acg_scene_detail::Floor))) : 0u) |
                ((svgf_direct_split >= 7) ? ((1u << (1 + static_cast<int>(acg_scene_detail::Leather))) |
                                             (1u << (1 + static_cast<int>(acg_scene_detail::Ebony)))) : 0u);
            acg_svgf::Options sv_opts{
                svgf_fp16!=0, svgf_separable!=0, svgf_step_base,
                svgf_static_cap?svgf_static_safe.data():nullptr, svgf_static_alpha_min,
                (rt_disocclude>=2)?svgf_disocclude.data():nullptr,
                svgf_glass_temporal!=0, {svgf_glass_cap[0], svgf_glass_cap[1]},
                svgf_have_gbuf_dirty?svgf_gbuf_dirty_rects:nullptr,
                svgf_have_gbuf_dirty?svgf_gbuf_dirty_count:0,
                svgf_ball_temporal!=0, {},
                svgf_adaptive_levels, kAdaptiveLvl1Mask, kAdaptiveLvl0Mask,
                svgf_ball_reproj,
                svgf_direct_split ? svgf_direct.data() : nullptr,
                svgf_direct_split,
                rt_disocclude>=2,
                kDirectSplitMask,
                static_cast<std::uint8_t>((svgf_direct_split >= 7) ? 0u : ((svgf_direct_split >= 6) ? 2u : 1u))
            };
            sv_opts.ball_rim_ff_guard = static_cast<std::uint8_t>(svgf_ball_rim_guard ? 1u : 0u);
            sv_opts.op_ball_ff = static_cast<std::uint8_t>(svgf_op_ff ? 1u : 0u);
            sv_opts.ball_qreproj = static_cast<std::uint8_t>(svgf_ball_qreproj ? 1u : 0u);
            sv_opts.short_hist_guard = static_cast<std::uint8_t>(svgf_short_hist_guard ? 1u : 0u);
            if (have_ball_mat_class) {
                std::memcpy(sv_opts.ball_mat_class, svgf_ball_mat_class, sizeof(sv_opts.ball_mat_class));
            }
            if (svgf_have_prev && prepared[0].has_quats && svgf_prev_balls.has_quats) {
                std::memcpy(sv_opts.ball_prev_q, svgf_prev_balls.q, sizeof(sv_opts.ball_prev_q));
                std::memcpy(sv_opts.ball_curr_q, prepared[0].q, sizeof(sv_opts.ball_curr_q));
                sv_opts.has_ball_quats = 1u;
            }
            if(svgf_glass_temporal) {
                sv_opts.glass_temporal_cap_extra[0]=svgf_glass_cap_extra[0];
                sv_opts.glass_temporal_cap_extra[1]=svgf_glass_cap_extra[1];
            }
            if(svgf_ball_temporal) {
                std::memcpy(sv_opts.ball_temporal_cap,svgf_ball_cap,sizeof(svgf_ball_cap));
                if(svgf_ball_reproj>=5 && have_ball_mat_class) {
                    std::memcpy(sv_opts.ball_micro_scale,svgf_ball_micro_scale,sizeof(svgf_ball_micro_scale));
                }
            }
            float svgf_scr_cx[16]{}, svgf_scr_cy[16]{}, svgf_felt_cy[16]{}, svgf_scr_r[16]{};
            if(svgf_static_penumbra>=3 || svgf_ball_qreproj!=0) {
                const float inv_fp=1.f/footprint;
                const float half_w=0.5f*float(w);
                const float half_h=0.5f*float(h);
                std::uint16_t on_table_mask=0u;
                for(int b=0;b<16;++b) {
                    const Vec c=prepared[0].c[b];
                    svgf_scr_cx[b]=c.x*inv_fp+half_w;
                    const float cz_w=(stage==2)?acg_scene_detail::camera_screen_z(c):c.z;
                    svgf_scr_cy[b]=cz_w*inv_fp+half_h;
                    const float fz_w=(stage==2)?acg_scene_detail::camera_screen_z(Vec{c.x,0.f,c.z}):c.z;
                    svgf_felt_cy[b]=fz_w*inv_fp+half_h;
                    svgf_scr_r[b]=acg_scene_detail::ball_surface_radius(b,stage)*inv_fp;
                    if(svgf_have_prev &&
                       std::fabs(c.y-acg_scene_detail::radius)<=1.e-3f &&
                       std::fabs(svgf_prev_balls.c[b].y-acg_scene_detail::radius)<=1.e-3f) {
                        on_table_mask=static_cast<std::uint16_t>(on_table_mask | (1u<<b));
                    }
                }
                sv_opts.static_penumbra_mode=svgf_static_penumbra;
                sv_opts.ball_scr_cx=svgf_scr_cx;
                sv_opts.ball_scr_cy=svgf_scr_cy;
                sv_opts.ball_felt_cy=svgf_felt_cy;
                sv_opts.ball_scr_r=svgf_scr_r;
                sv_opts.ball_on_table_mask=on_table_mask;
            }
            if constexpr (acg_scene_detail::glass_core_light_enabled) {
                if (svgf_direct_split && !svgf_core_direct.empty()) {
                    const bool das = (svgf_direct_split >= 3);
                    const Balls& cur_b = prepared[0];
                    const acg_svgf::GBufferPixel* const gb_ptr = svgf_gbuf.data();
                    float* const cd_ptr = svgf_core_direct.data();
#if defined(_OPENMP) && !defined(__CUDACC__)
                    #pragma omp parallel for schedule(static)
#endif
                    for (int y = 0; y < h; ++y) {
                        const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
                        for (int x = 0; x < w; ++x) {
                            const size_t i = row_off + static_cast<size_t>(x);
                            const Vec v = acg_scene_detail::eval_glass_core_direct_static_pixel(
                                x, y, w, h, footprint, stage, cur_b, gb_ptr[i].mesh_id, gb_ptr[i].ny, gb_ptr[i].depth,
                                das, svgf_direct_split >= 5, svgf_direct_split >= 6, svgf_direct_split >= 7);
                            cd_ptr[3 * i + 0] = v.x;
                            cd_ptr[3 * i + 1] = v.y;
                            cd_ptr[3 * i + 2] = v.z;
                        }
                    }
                    sv_opts.additive_rgb = cd_ptr;
                }
            }
            static_assert(sizeof(RGB8) == 3 && alignof(RGB8) == 1, "P6 needs packed 1-byte aligned RGB triplets");
            // 8-wide L1D-hot row tonemap avoids NEON register spills inside run_v_row (faster than inline
            // 4-pixel RGB direct store across L0/L1/L2 while Rgb8RemodSink still supports kDirectNeon functors).
            const acg_svgf::Stats sv_stats=svgf_state.process_to_rgb8(
                svgf_linear.data(),
                reinterpret_cast<std::uint8_t*>(image.get()),
                [](const float* src, std::uint8_t* dst, int n) noexcept { display_bytes_row(src, dst, n); },
                svgf_gbuf.data(),svgf_ball_dx,svgf_ball_dy,
                svgf_mode,svgf_levels,svgf_kernel,sv_opts);
            const double svgf_ms=elapsed_ms(sv_start);
            live_svgf_ms=svgf_ms;
            svgf_prev_balls=prepared[0];
            svgf_have_prev=true;
            if(svgf_static_cap && use_penumbra_grid) {
                const size_t ncells=penumbra_cells.size();
                for(size_t ci=0;ci<ncells;++ci) {
                    const auto& c=penumbra_cells[ci];
                    svgf_prev_penumbra_unocc[ci]=static_cast<std::uint8_t>(
                        ((c.valid_rect && c.static_clear && c.blocker_mask==0 && c.contact_mask==0)?1u:0u) |
                        ((c.edge_ball_clear!=0)?2u:0u));
#ifdef __CUDACC__
                    if(svgf_static_penumbra && ci<svgf_prev_blocker_mask.size()) svgf_prev_blocker_mask[ci]=c.blocker_mask;
#endif
                }
                svgf_have_prev_penumbra=true;
#ifdef __CUDACC__
                if(svgf_static_penumbra && !svgf_prev_blocker_mask.empty()) svgf_have_prev_blocker_mask=true;
#endif
            }
            if (!live_pipe_mode || frame == 0) {
                cerr_line.str("");
                cerr_line.clear();
                cerr_line << "svgf=" << svgf_mode << " levels=" << sv_stats.a_trous_levels
                          << " kernel=" << sv_stats.kernel_size;
                if(svgf_fp16) cerr_line << " fp16=" << (sv_stats.used_fp16?1:0);
                if(svgf_separable) cerr_line << " separable=1";
                if(svgf_step_base!=2) cerr_line << " step_base=" << sv_stats.step_base;
                cerr_line << " gbuffer_ms=" << std::fixed << std::setprecision(3) << gbuffer_ms
                          << " svgf_ms=" << svgf_ms
                          << " accept_rate=" << std::setprecision(4) << sv_stats.accept_rate
                          << " clamp_rate=" << sv_stats.clamp_rate;
                if(svgf_static_cap) {
                    cerr_line << " static_cap=1";
                    if(svgf_static_penumbra) cerr_line << " static_penumbra=" << svgf_static_penumbra;
                    if(svgf_static_alpha_min!=0.05f) cerr_line << " static_alpha_min=" << svgf_static_alpha_min;
                }
                if(svgf_adaptive_levels) cerr_line << " adaptive_levels=" << sv_stats.adaptive_levels;
                if(svgf_direct_split) cerr_line << " direct_split=" << svgf_direct_split;
                if(svgf_spec_demod) cerr_line << " spec_demod=" << svgf_spec_demod;
                if(svgf_glass_temporal) cerr_line << " glass_temp=" << svgf_glass_cap[0] << ',' << svgf_glass_cap[1];
                if(svgf_ball_temporal) {
                    int stat_balls=0;
                    for(int b=0;b<16;++b) {
                        if(!acg_scene_detail::is_glass_ball(b) && svgf_ball_cap[b]>1)
                            ++stat_balls;
                    }
                    cerr_line << " ball_temp=" << stat_balls;
                }
                if(svgf_ball_reproj) cerr_line << " ball_reproj=" << svgf_ball_reproj;
#ifndef __CUDACC__
                if(use_rt_adaptive && count>0) {
                    cerr_line << " rt_adaptive=" << rt_adaptive
                              << " avg_spp=" << std::setprecision(3) << (double(rt_adapt_samples)/double(count))
                              << " rt_glass_spp=" << rt_glass_spp
                              << " rt_glass_halo=" << active_glass_halo;
                    if(rt_ball_spp) cerr_line << " rt_ball_spp=" << rt_ball_spp;
                    if(rt_static_ball_spp) cerr_line << " rt_static_ball_spp=" << rt_static_ball_spp;
                    if(rt_ball_adapt) cerr_line << " rt_ball_adapt=" << rt_ball_adapt;
                    if(active_ball_halo) cerr_line << " rt_ball_halo=" << active_ball_halo;
                    if(rt_amortize) cerr_line << " rt_amortize=" << rt_amortize;
                    if(rt_disocclude) {
                        cerr_line << " rt_disocclude=" << rt_disocclude
                                  << " dis_uncover=" << dis_uncover_cnt
                                  << " dis_wake=" << dis_wake_cnt;
                        if(rt_wake_spp) cerr_line << " rt_wake_spp=" << dis_budget.wake_spp;
                    }
                }
#else
                if(rt_adaptive) {
                    cerr_line << " rt_adaptive=" << rt_adaptive
                              << " rt_glass_spp=" << rt_glass_spp
                              << " rt_glass_halo=" << active_glass_halo;
                    if(rt_ball_spp) cerr_line << " rt_ball_spp=" << rt_ball_spp;
                    if(rt_static_ball_spp) cerr_line << " rt_static_ball_spp=" << rt_static_ball_spp;
                    if(active_ball_halo) cerr_line << " rt_ball_halo=" << active_ball_halo;
                }
#endif
                cerr_line << '\n';
                std::cerr << cerr_line.str();
            }
        }
    }
    double io_ms=0;
    if(!timing_only) {
        const auto io_start = Clock::now();
        std::ofstream out(sequence_mode?frames[frame].output_path:std::filesystem::path(argv[5]),std::ios::binary);
        out << "P6\n" << w << ' ' << h << "\n255\n";
        out.write(reinterpret_cast<const char*>(image.get()), static_cast<std::streamsize>(bytes));
        out.close();
        if (!out) throw std::runtime_error("failed writing output image");
        io_ms=elapsed_ms(io_start);
    }
    const double total_ms=elapsed_ms(total_start);
    if (live_pipe_mode) {
        const std::uint32_t rw = static_cast<std::uint32_t>(w);
        const std::uint32_t rh = static_cast<std::uint32_t>(h);
#ifdef __CUDACC__
        const float r_ms = cuda_svgf
            ? std::max(0.0f, static_cast<float>(render_ms) - svgf_gpu_ms)
            : static_cast<float>(render_ms);
#else
        const float r_ms = static_cast<float>(render_ms);
#endif
        const float s_ms = static_cast<float>(live_svgf_ms);
        const float t_ms = static_cast<float>(total_ms);
        if (use_live_shm) {
            if (!direct_cuda_to_shm) {
                std::memcpy(live_shm.slot_ptr(live_shm_slot), image.get(), bytes);
            }
            std::uint8_t hdr[40];
            const std::uint32_t resp_magic = 0x41434753u; // 'ACGS'
            std::memcpy(hdr + 0,  &resp_magic,      4);
            std::memcpy(hdr + 4,  &live_frame_id,   4);
            std::memcpy(hdr + 8,  &rw,              4);
            std::memcpy(hdr + 12, &rh,              4);
            std::memcpy(hdr + 16, &live_pose_ts_ns, 8);
            std::memcpy(hdr + 24, &r_ms,            4);
            std::memcpy(hdr + 28, &s_ms,            4);
            std::memcpy(hdr + 32, &t_ms,            4);
            std::memcpy(hdr + 36, &live_shm_slot,   4);
            if (std::fwrite(hdr, 1, sizeof(hdr), stdout) != sizeof(hdr) ||
                std::fflush(stdout) != 0) {
                break;
            }
            continue;
        }
        std::uint8_t hdr[36];
        const std::uint32_t resp_magic = 0x41434752u;
        std::memcpy(hdr + 0,  &resp_magic,      4);
        std::memcpy(hdr + 4,  &live_frame_id,   4);
        std::memcpy(hdr + 8,  &rw,              4);
        std::memcpy(hdr + 12, &rh,              4);
        std::memcpy(hdr + 16, &live_pose_ts_ns, 8);
        std::memcpy(hdr + 24, &r_ms,            4);
        std::memcpy(hdr + 28, &s_ms,            4);
        std::memcpy(hdr + 32, &t_ms,            4);
        if (std::fwrite(hdr, 1, sizeof(hdr), stdout) != sizeof(hdr) ||
            std::fwrite(image.get(), 1, bytes, stdout) != bytes ||
            std::fflush(stdout) != 0) {
            break;
        }
        continue;
    }
    // render_ms includes every CUDA sampling, reconstruction and tonemapping pass.
    // Frame wall time excludes manifest/snapshot parsing and persistent device setup.
    if(frame==0) std::cout << "backend,stage,width,height,spp,time,base_seed,render_ms,d2h_wall_ms,ppm_wall_ms,total_wall_ms,frame,prepare_ms,cache_ms,upload_ms,far_rail_filter,far_rail_filter_ms\n";
    std::cout
              << backend << ',' << stage << ',' << w << ',' << h << ',' << spp << ',' << std::setprecision(9)
              << time << ',' << sample_seed << ',' << std::fixed << std::setprecision(3) << render_ms << ','
              << d2h_ms << ',' << io_ms << ',' << total_ms << ',' << frame << ',' << prepare_ms << ',' << cache_ms << ',' << upload_ms
              << ',' << int(sampling.far_rail_filter) << ',' << far_filter_ms << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "render: " << e.what() << '\n';
    return 1;
}

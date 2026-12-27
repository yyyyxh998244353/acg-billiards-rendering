#ifndef ACG_SCENE_H_INCLUDED
#define ACG_SCENE_H_INCLUDED

#include <math.h>
#include <stdint.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__) && !defined(__CUDA__)
#include <arm_neon.h>
#include <array>
#include <cstring>
#include <limits>
#define ACG_PACKED_ROOM 1
#endif

#ifndef ACG_HD
#  if defined(__CUDACC__) || defined(__CUDA__)
#    define ACG_HD __host__ __device__
#  else
#    define ACG_HD
#  endif
#endif

#if !defined(__CUDACC__) && !defined(__CUDA__) && !defined(ACG_NO_FAST_HOTPATH)
#define ACG_RAY_REF const Ray&
#else
#define ACG_RAY_REF Ray
#endif

#ifndef ACG_NOINLINE
#  if defined(__CUDACC__) || defined(__CUDA__)
#    define ACG_NOINLINE __noinline__
#  elif defined(__GNUC__) || defined(__clang__)
#    define ACG_NOINLINE __attribute__((noinline))
#  elif defined(_MSC_VER)
#    define ACG_NOINLINE __declspec(noinline)
#  else
#    define ACG_NOINLINE
#  endif
#endif
// CPU-only noinline: keeps CPU code layout 0-byte identical while letting NVCC inline
// hot inner-loop leaves on CUDA to eliminate per-call ABI register spills to local memory.
#ifndef ACG_CPU_NOINLINE
#  if defined(__CUDACC__) || defined(__CUDA__)
#    define ACG_CPU_NOINLINE
#  else
#    define ACG_CPU_NOINLINE ACG_NOINLINE
#  endif
#endif

#ifndef ACG_ALWAYS_INLINE
#  if defined(__CUDACC__) || defined(__CUDA__)
#    define ACG_ALWAYS_INLINE __forceinline__
#  elif defined(__GNUC__) || defined(__clang__)
#    define ACG_ALWAYS_INLINE __attribute__((always_inline)) inline
#  elif defined(_MSC_VER)
#    define ACG_ALWAYS_INLINE __forceinline
#  else
#    define ACG_ALWAYS_INLINE inline
#  endif
#endif

#ifndef ACG_UNLIKELY
#  if defined(__GNUC__) || defined(__clang__)
#    define ACG_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  else
#    define ACG_UNLIKELY(x) (x)
#  endif
#endif

#ifndef ACG_LIKELY
#  if defined(__GNUC__) || defined(__clang__)
#    define ACG_LIKELY(x) __builtin_expect(!!(x), 1)
#  else
#    define ACG_LIKELY(x) (x)
#  endif
#endif

struct Vec { float x, y, z; };

// Compile-time scene profile selection (default 0 = canonical Wave-10 9-ft official scene;
// 1 = Final 4-glass + 4-edge-lamp showcase profile).
// ACG_PBR_FINAL defaults to 1 under ACG_SCENE_LHF=1 (physical cylindrical edge lamps with
// exact MIS, Toksvig micro-weave felt, matched felt albedo, 1.0x pocketed ball scale) and
// 0 under ACG_SCENE_LHF=0 (Canonical S1 stays 0-byte identical). Pass -DACG_PBR_FINAL=0
// with -DACG_SCENE_LHF=1 to reproduce legacy Wave-15 LHF bit-for-bit.
#ifndef ACG_SCENE_LHF
#  define ACG_SCENE_LHF 0
#endif
#ifndef ACG_PBR_FINAL
#  if ACG_SCENE_LHF
#    define ACG_PBR_FINAL 1
#  else
#    define ACG_PBR_FINAL 0
#  endif
#endif
#ifndef ACG_BALL_RADIUS_SCALE
#  if ACG_SCENE_LHF && !ACG_PBR_FINAL
#    define ACG_BALL_RADIUS_SCALE 1.5f
#  else
#    define ACG_BALL_RADIUS_SCALE 1.0f
#  endif
#endif
#ifndef ACG_EXTRA_GLASS_BALLS
#  if ACG_SCENE_LHF
#    define ACG_EXTRA_GLASS_BALLS 1
#  else
#    define ACG_EXTRA_GLASS_BALLS 0
#  endif
#endif
#ifndef ACG_MAIN_LIGHT_GAIN
#  if ACG_SCENE_LHF && ACG_PBR_FINAL
#    define ACG_MAIN_LIGHT_GAIN 0.42f
#  elif ACG_SCENE_LHF
#    define ACG_MAIN_LIGHT_GAIN 0.21f
#  else
#    define ACG_MAIN_LIGHT_GAIN 1.0f
#  endif
#endif
#ifndef ACG_EDGE_LIGHT_GAIN
#  if ACG_SCENE_LHF
#    define ACG_EDGE_LIGHT_GAIN 1.50f
#  else
#    define ACG_EDGE_LIGHT_GAIN 0.0f
#  endif
#endif
#ifndef ACG_FELT_BG_GAIN
#  if ACG_SCENE_LHF && !ACG_PBR_FINAL
#    define ACG_FELT_BG_GAIN 2.0f
#  else
#    define ACG_FELT_BG_GAIN 1.0f
#  endif
#endif
#ifndef ACG_PHYS_EDGE_LIGHTS
#  if ACG_PBR_FINAL
#    define ACG_PHYS_EDGE_LIGHTS 1
#  else
#    define ACG_PHYS_EDGE_LIGHTS 0
#  endif
#endif
#ifndef ACG_FELT_MICRO_WEAVE
#  if ACG_PBR_FINAL
#    define ACG_FELT_MICRO_WEAVE 1
#  else
#    define ACG_FELT_MICRO_WEAVE 0
#  endif
#endif
// Opt-in v17 artistic showcase (adapted from Haifeng Liu's PR #9 a0fd7ef):
// luminous core (0.22*R) + center point light inside a transparent glass ball.
// Defaults to 0.0f so Canonical (ACG_SCENE_LHF=0) and default LHF (ACG_SCENE_LHF=1)
// remain 0-byte identical via compile-time `if constexpr (glass_core_light_enabled)`.
// Pass -DACG_SCENE_LHF=1 -DACG_GLASS_CORE_GAIN=0.22f to enable Haifeng's v17 scene.
#ifndef ACG_GLASS_CORE_SLOT
#  define ACG_GLASS_CORE_SLOT 1
#endif
#ifndef ACG_GLASS_CORE_GAIN
#  define ACG_GLASS_CORE_GAIN 0.0f
#endif

namespace acg_scene_detail {
constexpr float pi = 3.14159265358979323846f;
constexpr float nominal_radius = .028575f; // standard 2.25-in pool ball radius (metres)
constexpr float ball_radius_scale = float(ACG_BALL_RADIUS_SCALE);
constexpr float radius = (ball_radius_scale == 1.0f) ? nominal_radius : (nominal_radius * ball_radius_scale); // metres; world Y is up
constexpr float main_light_gain = float(ACG_MAIN_LIGHT_GAIN);
constexpr float edge_light_gain = float(ACG_EDGE_LIGHT_GAIN);
constexpr float felt_background_gain = float(ACG_FELT_BG_GAIN);
constexpr bool pbr_final_enabled = (ACG_PBR_FINAL != 0);
constexpr bool phys_edge_lights_enabled = (ACG_PHYS_EDGE_LIGHTS != 0) && (edge_light_gain > 0.f);
constexpr bool felt_micro_weave_enabled = (ACG_FELT_MICRO_WEAVE != 0);
constexpr int glass_core_light_slot = int(ACG_GLASS_CORE_SLOT);
constexpr float glass_core_light_gain = float(ACG_GLASS_CORE_GAIN);
constexpr bool glass_core_light_enabled =
    (glass_core_light_gain > 0.f) && (glass_core_light_slot >= 0) && (glass_core_light_slot < 16);
constexpr float eps = .000012f;
constexpr float far_t = 1.e19f;
constexpr float camera_sin=.207911691f,camera_cos=.978147601f; // 12 degrees from overhead.

ACG_HD constexpr Vec grey(float a) { return {a,a,a}; }
ACG_HD constexpr Vec operator+(Vec a, Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
ACG_HD constexpr Vec operator-(Vec a, Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
ACG_HD constexpr Vec operator-(Vec a) { return {-a.x,-a.y,-a.z}; }
ACG_HD constexpr Vec operator*(Vec a, float s) { return {a.x*s,a.y*s,a.z*s}; }
ACG_HD constexpr Vec operator*(Vec a, Vec b) { return {a.x*b.x,a.y*b.y,a.z*b.z}; }
ACG_HD constexpr float dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
ACG_HD constexpr Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
ACG_HD constexpr float lo(float a,float b) { return a<b?a:b; }
ACG_HD constexpr float hi(float a,float b) { return a>b?a:b; }
ACG_HD constexpr float clamp(float x,float a,float b) { return lo(hi(x,a),b); }
ACG_HD constexpr float peak(Vec v) { return hi(v.x,hi(v.y,v.z)); }
ACG_HD constexpr float axis(Vec a,int i) { return i==0?a.x:(i==1?a.y:a.z); }
ACG_HD inline Vec unit(Vec a) { return a*(1.f/sqrtf(dot(a,a))); }
ACG_HD constexpr Vec mix(Vec a,Vec b,float f) { return a*(1-f)+b*f; }
ACG_HD inline float fract(float x) { return x-floorf(x); }
// Full binary32-precision inline sin/cos on host CPU (avoiding libm dylib call
// overhead) and hardware SFU __sincosf on CUDA. Disable with -DACG_NO_INLINE_TRIG.
struct SinCos { float s, c; };
#if defined(__CUDA_ARCH__)
ACG_HD inline SinCos fast_sincos_rad(float phase) {
    SinCos out;
    __sincosf(phase, &out.s, &out.c);
    return out;
}
ACG_HD inline float fast_sin_rad(float phase) { return __sinf(phase); }
ACG_HD inline SinCos fast_sincos_turn(float turn) { return fast_sincos_rad((2.f * pi) * turn); }
#elif defined(ACG_NO_INLINE_TRIG)
inline SinCos fast_sincos_rad(float phase) { return {sinf(phase), cosf(phase)}; }
inline float fast_sin_rad(float phase) { return sinf(phase); }
inline SinCos fast_sincos_turn(float turn) {
    const float ang = (2.f * pi) * turn;
    return {sinf(ang), cosf(ang)};
}
#else
inline SinCos eval_sincos_quadrant(float x, int q) {
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x2_t x2 = vdup_n_f32(x * x);
    static constexpr float kC[8] = {
        2.75573192e-6f,  2.48015873e-5f,
       -1.98412698e-4f, -1.38888889e-3f,
        8.33333333e-3f,  4.16666667e-2f,
       -1.66666667e-1f, -0.5f
    };
    float32x2_t p = vfma_f32(vld1_f32(kC + 2), x2, vld1_f32(kC + 0));
    p = vfma_f32(vld1_f32(kC + 4), x2, p);
    p = vfma_f32(vld1_f32(kC + 6), x2, p);
    p = vfma_f32(vdup_n_f32(1.f), x2, p);
    const float s = x * vget_lane_f32(p, 0);
    const float c = vget_lane_f32(p, 1);
#else
    const float x2 = x * x;
    // Degree-9/8 polynomials on [-pi/4, pi/4]: max error < 1e-9 (beyond binary32).
    const float s = x * (1.f + x2 * (-1.66666667e-1f + x2 * (8.33333333e-3f +
                    x2 * (-1.98412698e-4f + x2 * 2.75573192e-6f))));
    const float c = 1.f + x2 * (-0.5f + x2 * (4.16666667e-2f +
                    x2 * (-1.38888889e-3f + x2 * 2.48015873e-5f)));
#endif
    const float sv = (q & 1) ? c : s;
    const float cv = (q & 1) ? -s : c;
    return (q & 2) ? SinCos{-sv, -cv} : SinCos{sv, cv};
}
inline SinCos fast_sincos_rad_bounded(float phase) {
    // 3-step Cody-Waite reduction modulo pi/2, exact to < 0.5 ULP up to |phase| = 16384.
    const float y = phase * 0.63661977236758134f;
    const int q = static_cast<int>(y + (y >= 0.f ? 0.5f : -0.5f));
    const float kf = static_cast<float>(q);
    constexpr float pi2_hi  = 1.5703125f;          // 0x1.92p+0 (exact 11-bit product for |k|<=8192)
    constexpr float pi2_mid = 4.837512969970703e-4f; // 0x1.fb4p-12
    constexpr float pi2_lo  = 7.549789948768648e-8f;
    const float x = ((phase - kf * pi2_hi) - kf * pi2_mid) - kf * pi2_lo;
    return eval_sincos_quadrant(x, q);
}
inline float fast_sin_rad_bounded(float phase) {
    return fast_sincos_rad_bounded(phase).s;
}
inline SinCos fast_sincos_rad(float phase) {
    if (fabsf(phase) > 16384.f) return {sinf(phase), cosf(phase)};
    return fast_sincos_rad_bounded(phase);
}
inline float fast_sin_rad(float phase) {
    return fast_sincos_rad(phase).s;
}
inline SinCos fast_sincos_turn(float turn) {
    // turn in [0, 1): exact quadrant reduction without large-angle Cody-Waite.
    const float t = 4.f * turn;
    const int q = static_cast<int>(t + 0.5f);
    const float x = (t - static_cast<float>(q)) * 1.5707963267948966f;
    return eval_sincos_quadrant(x, q);
}
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
struct SinCos4 { float32x4_t s, c; };
inline SinCos4 fast_sincos_rad_bounded4(float32x4_t phase) {
    // 4-wide ARM64 NEON 3-step Cody-Waite reduction modulo pi/2 (< 0.5 ULP for |phase| <= 16384).
    const float32x4_t y = vmulq_n_f32(phase, 0.63661977236758134f);
    const float32x4_t kf = vrndaq_f32(y);
    const int32x4_t q = vcvtq_s32_f32(kf);
    float32x4_t x = vfmsq_n_f32(phase, kf, 1.5703125f);
    x = vfmsq_n_f32(x, kf, 4.837512969970703e-4f);
    x = vfmsq_n_f32(x, kf, 7.549789948768648e-8f);
    const float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t ps = vfmaq_f32(vdupq_n_f32(-1.98412698e-4f), x2, vdupq_n_f32(2.75573192e-6f));
    ps = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), x2, ps);
    ps = vfmaq_f32(vdupq_n_f32(-1.66666667e-1f), x2, ps);
    const float32x4_t s = vfmaq_f32(x, vmulq_f32(x, x2), ps);
    float32x4_t pc = vfmaq_f32(vdupq_n_f32(-1.38888889e-3f), x2, vdupq_n_f32(2.48015873e-5f));
    pc = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), x2, pc);
    pc = vfmaq_f32(vdupq_n_f32(-0.5f), x2, pc);
    const float32x4_t c = vfmaq_f32(vdupq_n_f32(1.f), x2, pc);
    const uint32x4_t q_u = vreinterpretq_u32_s32(q);
    const uint32x4_t odd = vtstq_u32(q_u, vdupq_n_u32(1u));
    const float32x4_t sv = vbslq_f32(odd, c, s);
    const float32x4_t cv = vbslq_f32(odd, vnegq_f32(s), c);
    const uint32x4_t sign_flip = vshlq_n_u32(vandq_u32(q_u, vdupq_n_u32(2u)), 30);
    return {vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sv), sign_flip)),
            vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cv), sign_flip))};
}
#endif
#endif
ACG_HD inline Vec rotate(Vec v,Vec u,float a) {
    const SinCos sc=fast_sincos_rad(a);
    return v*sc.c+cross(u,v)*sc.s+u*(dot(u,v)*(1-sc.c));
}
ACG_HD inline uint32_t hash32(uint32_t a) {
    a^=a>>16; a*=0x7feb352du; a^=a>>15; a*=0x846ca68bu; return a^(a>>16);
}
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
inline uint32x4_t hash32x4(uint32x4_t a) {
    a=veorq_u32(a,vshrq_n_u32(a,16));
    a=vmulq_u32(a,vdupq_n_u32(0x7feb352du));
    a=veorq_u32(a,vshrq_n_u32(a,15));
    a=vmulq_u32(a,vdupq_n_u32(0x846ca68bu));
    return veorq_u32(a,vshrq_n_u32(a,16));
}
#endif
struct Rng {
    uint32_t s;
    static constexpr uint32_t multiplier=747796405u,increment=2891336453u;
    ACG_HD void advance() { s=s*multiplier+increment; }
    ACG_HD void advance_pair() {
        // Compose the two affine transitions modulo 2^32.
        s=s*(multiplier*multiplier)+increment*(multiplier+1u);
    }
    ACG_HD void advance_triple() {
        s=s*(multiplier*multiplier*multiplier)+increment*(multiplier*multiplier+multiplier+1u);
    }
    ACG_HD float next() {
        // PCG RXS-M-XS; use exactly 24 bits so conversion cannot round to 1.
        advance();
        uint32_t b=((s>>((s>>28u)+4u))^s)*277803737u;
        return float(((b>>22u)^b)>>8u)*0x1p-24f;
    }
};

#include "primary_sampling.h"

struct Ray { Vec o,d; };
struct Box { Vec a,b; };
ACG_HD constexpr Box unite(Box a,Box b) {
    return {{lo(a.a.x,b.a.x),lo(a.a.y,b.a.y),lo(a.a.z,b.a.z)},
            {hi(a.b.x,b.b.x),hi(a.b.y,b.b.y),hi(a.b.z,b.b.z)}};
}
ACG_HD inline float recip(float f) { return copysignf(1.f/hi(fabsf(f),1.e-20f),f); }
ACG_HD ACG_ALWAYS_INLINE Vec invdir(Vec d) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t v={d.x,d.y,d.z,1.f};
    const float32x4_t den=vmaxnmq_f32(vabsq_f32(v),vdupq_n_f32(1.e-20f));
    const float32x4_t q=vdivq_f32(vdupq_n_f32(1.f),den);
    const uint32x4_t sign_bit=vdupq_n_u32(0x80000000u);
    const float32x4_t r=vreinterpretq_f32_u32(
        vbslq_u32(sign_bit,vreinterpretq_u32_f32(v),vreinterpretq_u32_f32(q)));
    return {vgetq_lane_f32(r,0),vgetq_lane_f32(r,1),vgetq_lane_f32(r,2)};
#else
    return {recip(d.x),recip(d.y),recip(d.z)};
#endif
}
ACG_HD inline bool overlaps(Box b,Ray r,Vec inv,float t0,float t1) {
    Vec l=(b.a-r.o)*inv,h=(b.b-r.o)*inv;
    return hi(t0,hi(lo(l.x,h.x),hi(lo(l.y,h.y),lo(l.z,h.z)))) <=
           lo(t1,lo(hi(l.x,h.x),lo(hi(l.y,h.y),hi(l.z,h.z))));
}
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
// NEON 4-lane AABB overlap. Requires finite box, ro, inv, t0, t1 with no overflow/0*inf/NaN
// (satisfied whenever packed_full_ray(ro, inv) holds and t0/t1 are non-NaN).
inline bool overlaps_finite(Box b,Vec ro,Vec inv,float t0,float t1) {
    const float32x4_t o={ro.x,ro.y,ro.z,ro.z};
    const float32x4_t iv={inv.x,inv.y,inv.z,inv.z};
    const float32x4_t ba={b.a.x,b.a.y,b.a.z,b.a.z};
    const float32x4_t bb={b.b.x,b.b.y,b.b.z,b.b.z};
    const float32x4_t l=vmulq_f32(vsubq_f32(ba,o),iv);
    const float32x4_t h=vmulq_f32(vsubq_f32(bb,o),iv);
    const float enter=hi(t0,vmaxnmvq_f32(vminnmq_f32(l,h)));
    const float exit=lo(t1,vminnmvq_f32(vmaxnmq_f32(l,h)));
    return enter<=exit;
}
#endif

enum Surface { Felt, Timber, Brass, Ebony, Leather, Floor, Wall, Ceiling, Grille, Ball, Lamp, CushionCloth, EdgeLamp };
enum Shape { Block, BoredBlock, CushionX, CushionZ, Well, Screen, RailX, RailZ };
ACG_HD constexpr bool uses_box_span(Shape shape) {
    return shape!=Screen;
}
struct Prim { Box box; Shape shape; Surface mat; int side; };
constexpr int static_scene_capacity=96;
#ifdef ACG_PACKED_ROOM
static_assert(static_scene_capacity<=UINT8_MAX,"Static BVH indices must fit in one byte");
struct Node {
    Box box{};
    uint8_t first=0,count=0,escape=0;
    ACG_HD constexpr Node()=default;
    ACG_HD constexpr Node(Box box,int first,int count,int escape)
        :box(box),first(static_cast<uint8_t>(first)),count(static_cast<uint8_t>(count)),
         escape(static_cast<uint8_t>(escape)) {}
};
#else
struct Node { Box box; int first,count,escape; };
#endif
// A small, immutable preorder BVH. Construction/sorting happen at compile time,
// not once per thread or per frame. Escape indices make traversal stackless.
struct StaticScene {
    Prim p[static_scene_capacity]; Node n[static_scene_capacity]; int size,nodes;
    ACG_HD constexpr void add(Vec a,Vec b,Surface m,Shape s=Block,int side=0) {
        p[size++]={{a,b},s,m,side};
    }
    template<int LeafSize>
    ACG_HD constexpr void build(int first,int count) {
        static_assert(LeafSize>=1 && LeafSize<=3,"Invalid static BVH leaf size");
        int k=nodes++; Box box=p[first].box;
        for(int i=1;i<count;++i) box=unite(box,p[first+i].box);
        n[k]={box,first,count,k+1};
        if(count<=LeafSize) return;
        if(count<=3) {
            // Refine ordinary leaves in the existing order to preserve hit ties.
            // Shapes that bypass the primitive slab test need the original leaf bounds.
            for(int i=first;i<first+count;++i)
                if(!uses_box_span(p[i].shape)) return;
        } else {
            Box cb={(p[first].box.a+p[first].box.b)*.5f,(p[first].box.a+p[first].box.b)*.5f};
            for(int i=1;i<count;++i) {
                Vec c=(p[first+i].box.a+p[first+i].box.b)*.5f; cb=unite(cb,{c,c});
            }
            Vec d=cb.b-cb.a; int ax=d.x>d.y?0:1; if(d.z>axis(d,ax)) ax=2;
            for(int i=first+1;i<first+count;++i) {
                Prim v=p[i]; float c=axis(v.box.a+v.box.b,ax); int j=i;
                while(j>first && axis(p[j-1].box.a+p[j-1].box.b,ax)>c) { p[j]=p[j-1]; --j; }
                p[j]=v;
            }
        }
        n[k].count=0;
        build<LeafSize>(first,count/2);
        build<LeafSize>(first+count/2,count-count/2);
        n[k].escape=nodes;
    }
};
constexpr float table_nose_x=1.270f,table_nose_z=.635f;
// 9 ft Gold Crown envelope: the gap between the two nose lines is unchanged.
constexpr float rail_top=.04445f,rail_width=.186f,cushion_width=.052f,featherstrip=.050f;
constexpr float rail_bottom=-.115f,rail_outer_bevel=.009f;
constexpr float rail_half_width=(rail_width-featherstrip)*.5f;
constexpr float rail_x=table_nose_x+featherstrip+rail_half_width;
constexpr float rail_z=table_nose_z+featherstrip+rail_half_width;
// Rail-midpoint linear LED bar constants (used by physical cylindrical emitters, MIS, caustics & wake).
constexpr float edge_line_half_z = .12f;
constexpr float edge_line_half_x = .12f;
constexpr float edge_light_y = rail_top + .05f;
constexpr float edge_lamp_r = .009f; // 18 mm diameter physical emissive cylinder
ACG_HD constexpr Vec edge_light_color() {
    return {1.f, .93f, .82f};
}
// Exact radiometric luminance matching legacy 1D line radiant intensity per unit length (gain / L = 2*r*L_e).
ACG_HD constexpr Vec edge_lamp_radiance() {
    static_assert(edge_line_half_x == edge_line_half_z, "edge_lamp_radiance assumes equal side/end bar lengths");
    return edge_light_color() * (edge_light_gain / (2.f * edge_lamp_r * (2.f * edge_line_half_x)));
}
constexpr float pocket_x=1.287f,pocket_z=.652f,side_pocket_z=.686f,bore=.076f,pocket_tilt=.32f;
constexpr float pocket_bound=.100f; // Covers the two corner jaw tips as well as the rear curve.
constexpr float pocket_mouth_y=rail_top,pocket_throat=.056f,pocket_bevel=.025f;
constexpr float pocket_slope=(bore-pocket_throat)/pocket_bevel;
constexpr float pocket_seam=pocket_mouth_y-pocket_bevel;
// The visible liner narrows in two sections below the slate, rather than
// putting a vertical cylinder behind the mouth's small top bevel.
constexpr float pocket_floor_y=-.155f,pocket_floor_radius=.040f;
constexpr float pocket_neck_y=-.030f,pocket_neck_radius=.047f;
constexpr float pocket_lower_slope=(pocket_neck_radius-pocket_floor_radius)/(pocket_neck_y-pocket_floor_y);
constexpr float pocket_upper_slope=(pocket_throat-pocket_neck_radius)/(pocket_seam-pocket_neck_y);
constexpr float pocket_top=rail_top;
constexpr float cushion_nose_y=.635f*(2*nominal_radius),cushion_nose_round=.004f;
constexpr float cushion_shoulder=.0025f;
constexpr float cushion_rise=(rail_top-cushion_nose_y-cushion_shoulder)/featherstrip;
constexpr float side_mouth_half=.064f,corner_jaw_setback=.082f;
constexpr float cushion_bound_span=.642f;
constexpr float table_clear_x=1.20f,table_clear_z=.55f;
constexpr int glass_ball_slot=6,amber_ball_slot=9;
#if ACG_EXTRA_GLASS_BALLS
constexpr int clear_ball_slot_a=1,clear_ball_slot_b=14;
constexpr int kGlassSlotCount=4;
constexpr int kGlassSlots[kGlassSlotCount]={clear_ball_slot_a,glass_ball_slot,amber_ball_slot,clear_ball_slot_b};
constexpr uint32_t kGlassSlotMask=(1u<<clear_ball_slot_a)|(1u<<glass_ball_slot)|(1u<<amber_ball_slot)|(1u<<clear_ball_slot_b);
ACG_HD constexpr int glass_slot_at(int k) {
    return k==0 ? clear_ball_slot_a :
           k==1 ? glass_ball_slot :
           k==2 ? amber_ball_slot : clear_ball_slot_b;
}
ACG_HD constexpr bool is_glass_ball(int slot) {
    return slot==glass_ball_slot || slot==amber_ball_slot ||
           slot==clear_ball_slot_a || slot==clear_ball_slot_b;
}
ACG_HD constexpr int glass_slot_index(int slot) {
    return slot==clear_ball_slot_a ? 0 :
           slot==glass_ball_slot   ? 1 :
           slot==amber_ball_slot   ? 2 :
           slot==clear_ball_slot_b ? 3 : -1;
}
ACG_HD constexpr float glass_ior(int slot) {
    return (slot==clear_ball_slot_a || slot==clear_ball_slot_b)?1.45f:
           (slot==amber_ball_slot?1.47f:1.52f);
}
ACG_HD constexpr Vec glass_absorption(int slot) {
    return (slot==clear_ball_slot_a || slot==clear_ball_slot_b)?Vec{.06f,.04f,.06f}:
           (slot==amber_ball_slot?Vec{.18f,6.f,45.f}:Vec{.35f,.12f,.28f});
}
#else
constexpr int kGlassSlotCount=2;
constexpr int kGlassSlots[kGlassSlotCount]={glass_ball_slot,amber_ball_slot};
constexpr uint32_t kGlassSlotMask=(1u<<glass_ball_slot)|(1u<<amber_ball_slot);
ACG_HD constexpr int glass_slot_at(int k) {
    return k==0 ? glass_ball_slot : amber_ball_slot;
}
ACG_HD constexpr bool is_glass_ball(int slot) {
    return slot==glass_ball_slot || slot==amber_ball_slot;
}
ACG_HD constexpr int glass_slot_index(int slot) {
    return slot==glass_ball_slot ? 0 : (slot==amber_ball_slot ? 1 : -1);
}
ACG_HD constexpr float glass_ior(int slot) {
    return slot==amber_ball_slot?1.47f:1.52f;
}
ACG_HD constexpr Vec glass_absorption(int slot) {
    return slot==amber_ball_slot?Vec{.18f,6.f,45.f}:Vec{.35f,.12f,.28f};
}
#endif
ACG_HD constexpr bool is_glass_mesh_id(int mid) {
    return mid>=100 && mid<116 && is_glass_ball(mid-100);
}
#ifdef ACG_GLASS_SHORT_ABSORPTION
constexpr float glass_short_absorption_limit=.0625f;
static_assert(2*nominal_radius<glass_short_absorption_limit);
static_assert(peak(glass_absorption(glass_ball_slot))*glass_short_absorption_limit<.025f);
static_assert(glass_absorption(amber_ball_slot).x*glass_short_absorption_limit<.025f);
#endif
ACG_HD ACG_CPU_NOINLINE inline Vec glass_attenuation(int slot,float distance) {
    const Vec absorption=glass_absorption(slot);
#ifdef ACG_GLASS_SHORT_ABSORPTION
    if(distance>=0.f && distance<=glass_short_absorption_limit) {
        // Clear-glass channels and amber red have exponent magnitude below .025.
        const auto short_exp=[](float x) { return 1.f+x*(1.f+x*(.5f+x*(1.f/6.f))); };
        const float red=short_exp(-absorption.x*distance);
        if(slot==amber_ball_slot)
            return {red,expf(-absorption.y*distance),expf(-absorption.z*distance)};
        return {red,short_exp(-absorption.y*distance),short_exp(-absorption.z*distance)};
    }
#endif
    return {expf(-absorption.x*distance),expf(-absorption.y*distance),expf(-absorption.z*distance)};
}
// Keep a numerical interface gap at the slate. Slot 6 retains its legacy
// radius in the diagnostic stages. Physics and broad phase use the nominal radius.
ACG_HD constexpr float ball_surface_radius(int slot,int stage) {
    return (slot==glass_ball_slot || (stage==2 && is_glass_ball(slot)))?radius-4*eps:radius;
}
#ifdef ACG_FLAT_SURFACES
constexpr bool surface_relief_enabled=false;
#else
constexpr bool surface_relief_enabled=true;
#endif
template<int LeafSize=3>
ACG_HD constexpr StaticScene make_room() {
    StaticScene s={};
    s.add({-3.6f,-.85f,-2.65f},{3.6f,-.82f,3.65f},Floor);
    s.add({-3.63f,-.85f,-2.68f},{-3.6f,2.55f,3.65f},Wall);
    s.add({3.6f,-.85f,-2.68f},{3.63f,2.55f,3.65f},Wall);
    s.add({-3.6f,-.85f,-2.68f},{3.6f,2.55f,-2.65f},Wall);
    s.add({-3.6f,-.85f,3.65f},{3.6f,2.55f,3.68f},Wall);
    s.add({-3.63f,2.55f,-2.68f},{3.63f,2.58f,3.68f},Ceiling);
    // Flat slate, rails, cushions and six bored pockets.
    s.add({-1.35f,-.11f,-.716f},{1.35f,0,.716f},Felt,BoredBlock);
    for(int side=-1;side<=1;side+=2) {
        const float z=side*rail_z,x=side*rail_x;
        constexpr float extent_x=rail_x+rail_half_width,extent_z=rail_z+rail_half_width;
        s.add({-extent_x,rail_bottom,z-rail_half_width},{extent_x,rail_top,z+rail_half_width},Timber,RailX,side);
        s.add({x-rail_half_width,rail_bottom,-extent_z},{x+rail_half_width,rail_top,extent_z},Timber,RailZ,side);
        const float qz=side*table_nose_z,qx=side*table_nose_x;
        const float az=qz+side*cushion_width,ax=qx+side*cushion_width;
        for(int half=-1;half<=1;half+=2) {
            float cx=half*.638f;
            s.add({cx-cushion_bound_span,0,lo(qz,az)},
                  {cx+cushion_bound_span,rail_top,hi(qz,az)},CushionCloth,CushionX,side);
        }
        s.add({lo(qx,ax),0,-cushion_bound_span},{hi(qx,ax),rail_top,cushion_bound_span},CushionCloth,CushionZ,side);
        for(int k=-1;k<=1;++k) {
            float cx=k*pocket_x,cz=side*(k?pocket_z:side_pocket_z);
            s.add({cx-pocket_bound,pocket_floor_y,cz-pocket_bound},
                  {cx+pocket_bound,pocket_top,cz+pocket_bound},Leather,Well);
        }
    }
    s.add({.635f,.118f,-.744f},{.957f,.266f,-.743f},Grille,Screen,2);
    s.build<LeafSize>(0,s.size); return s;
}
static constexpr StaticScene host_room=make_room<1>();

constexpr float room_min_x=-3.6f, room_max_x=3.6f;
constexpr float room_min_y=-.82f, room_max_y=2.55f;
constexpr float room_min_z=-2.65f, room_max_z=3.65f;
constexpr Box room_interior={{room_min_x,room_min_y,room_min_z},{room_max_x,room_max_y,room_max_z}};

ACG_HD constexpr bool outside_room(Box box) {
    return box.b.x<=room_min_x || box.a.x>=room_max_x ||
           box.b.y<=room_min_y || box.a.y>=room_max_y ||
           box.b.z<=room_min_z || box.a.z>=room_max_z;
}

ACG_HD constexpr bool strictly_inside_room(Box box) {
    return box.a.x>room_min_x && box.b.x<room_max_x &&
           box.a.y>room_min_y && box.b.y<room_max_y &&
           box.a.z>room_min_z && box.b.z<room_max_z;
}

// Compile-time partition of StaticScene into:
//   1) 6 flush outer room walls/floor/ceiling (exact O(1) interior box exit),
//   2) at most one floating Screen strictly above pocket_top,
//   3) opaque table geometry with box.b.y <= pocket_top.
// Kept trivially constructible (no default member initializers) for CUDA __constant__ safety.
struct RoomDecomposition {
    bool valid;
    bool has_screen;
    bool has_table;
    Prim screen;
    Box table_box;
    float interior_max_y;
    // Primitive order indices in StaticScene::p[] for exact corner tie-breaking:
    // 0: -X wall, 1: +X wall, 2: -Y floor, 3: +Y ceiling, 4: -Z wall, 5: +Z wall.
    int face_rank[6];
};

ACG_HD constexpr RoomDecomposition analyze_room(const StaticScene& s) {
    RoomDecomposition d={false,false,false,{},{},room_min_y,{-1,-1,-1,-1,-1,-1}};
    for(int i=0;i<s.size;++i) {
        const Prim& p=s.p[i];
        const Box b=p.box;
        if(p.shape==Block && outside_room(b)) {
            if(p.side!=0) return {};
            int face=-1;
            const bool span_x=b.a.x<=room_min_x && b.b.x>=room_max_x;
            const bool span_y=b.a.y<=room_min_y && b.b.y>=room_max_y;
            const bool span_z=b.a.z<=room_min_z && b.b.z>=room_max_z;
            if(b.b.x==room_min_x && b.a.x<b.b.x && span_y && span_z && p.mat==Wall) face=0;
            else if(b.a.x==room_max_x && b.a.x<b.b.x && span_y && span_z && p.mat==Wall) face=1;
            else if(b.b.y==room_min_y && b.a.y<b.b.y && span_x && span_z && p.mat==Floor) face=2;
            else if(b.a.y==room_max_y && b.a.y<b.b.y && span_x && span_z && p.mat==Ceiling) face=3;
            else if(b.b.z==room_min_z && b.a.z<b.b.z && span_x && span_y && p.mat==Wall) face=4;
            else if(b.a.z==room_max_z && b.a.z<b.b.z && span_x && span_y && p.mat==Wall) face=5;
            if(face<0 || d.face_rank[face]>=0) return {};
            d.face_rank[face]=i;
        } else if(p.shape==Screen) {
            if(d.has_screen || p.mat!=Grille || p.side!=2) return {};
            if(!strictly_inside_room(b) || !(b.a.y>pocket_top)) return {};
            d.has_screen=true;
            d.screen=p;
            d.interior_max_y=hi(d.interior_max_y,b.b.y);
        } else {
            if(!uses_box_span(p.shape) || p.side==2 || b.b.y>pocket_top || !strictly_inside_room(b))
                return {};
            d.table_box=d.has_table?unite(d.table_box,b):b;
            d.has_table=true;
            d.interior_max_y=hi(d.interior_max_y,b.b.y);
        }
    }
    for(int f=0;f<6;++f) if(d.face_rank[f]<0) return {};
    d.valid=true;
    return d;
}

static constexpr RoomDecomposition host_room_decomp=analyze_room(host_room);
static constexpr bool room_decomp_valid=host_room_decomp.valid;
static constexpr bool room_has_screen=host_room_decomp.has_screen;
static constexpr bool room_has_table=host_room_decomp.has_table;
static constexpr float room_interior_max_y=host_room_decomp.interior_max_y;
static constexpr float room_screen_min_y=host_room_decomp.has_screen?host_room_decomp.screen.box.a.y:far_t;

// Group surviving leaves by surface area without changing their bounds or order.
// Kept trivially constructible for CUDA __constant__ safety.
struct OrderedTree {
    Node n[sizeof(host_room.n)/sizeof(Node)];
    int size;

    ACG_HD static constexpr float half_area(Box box) {
        const Vec extent=box.b-box.a;
        return extent.x*extent.y+extent.x*extent.z+extent.y*extent.z;
    }

    ACG_HD constexpr void build(const Node* leaves,int count) {
        const int entry=size++;
        if(count==1) {
            n[entry]=leaves[0];
            n[entry].escape=size;
            return;
        }
        Box suffix[static_scene_capacity]{};
        suffix[count-1]=leaves[count-1].box;
        for(int i=count-2;i>=0;--i)
            suffix[i]=unite(leaves[i].box,suffix[i+1]);
        Box prefix=leaves[0].box;
        int split=1;
        float best=half_area(prefix)+(count-1)*half_area(suffix[1]);
        for(int i=2;i<count;++i) {
            prefix=unite(prefix,leaves[i-1].box);
            const float cost=i*half_area(prefix)+(count-i)*half_area(suffix[i]);
            if(cost<best) { best=cost; split=i; }
        }
        build(leaves,split);
        build(leaves+split,count-split);
        n[entry]={suffix[0],0,0,size};
    }
};

ACG_HD constexpr bool is_table_excluded(const Prim& p) {
    return p.shape==Screen || (p.shape==Block && outside_room(p.box));
}

ACG_HD constexpr OrderedTree make_table_tree(const StaticScene& src) {
    Node leaves[static_scene_capacity]{};
    int count=0;
    for(int i=0;i<src.nodes;++i) {
        const Node& leaf=src.n[i];
        if(!leaf.count) continue;
        int j=leaf.first;
        const int end=leaf.first+leaf.count;
        while(j<end) {
            while(j<end && is_table_excluded(src.p[j])) ++j;
            const int start=j;
            while(j<end && !is_table_excluded(src.p[j])) ++j;
            if(j>start) {
                Box b=src.p[start].box;
                for(int k=start+1;k<j;++k) b=unite(b,src.p[k].box);
                leaves[count++]={b,start,j-start,0};
            }
        }
    }
    OrderedTree tree={};
    if(count) tree.build(leaves,count);
    return tree;
}

static constexpr OrderedTree host_table_tree=make_table_tree(host_room);

ACG_HD inline bool inside_slab(float origin,float inverse,float lo_b,float hi_b,float limit) {
    return origin>lo_b && origin<hi_b && limit<((inverse>0?hi_b:lo_b)-origin)*inverse;
}

ACG_HD inline bool inside_room(Vec origin,Vec inverse,float limit) {
    // Use the same signed reciprocal and slab arithmetic as intersection.
    return inside_slab(origin.x,inverse.x,room_min_x,room_max_x,limit) &&
           inside_slab(origin.y,inverse.y,room_min_y,room_max_y,limit) &&
           inside_slab(origin.z,inverse.z,room_min_z,room_max_z,limit);
}

ACG_HD inline bool inside_room_point(Vec p) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t v={p.x,p.y,p.z,0.f};
    const float32x4_t lo_b={room_min_x,room_min_y,room_min_z,-1.f};
    const float32x4_t hi_b={room_max_x,room_max_y,room_max_z,1.f};
    return vminvq_u32(vandq_u32(vcgtq_f32(v,lo_b),vcltq_f32(v,hi_b)))!=0u;
#else
    return p.x>room_min_x && p.x<room_max_x &&
           p.y>room_min_y && p.y<room_max_y &&
           p.z>room_min_z && p.z<room_max_z;
#endif
}

ACG_HD inline bool inside_room_point_inset(Vec p,float margin) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t v={p.x,p.y,p.z,0.f};
    const float32x4_t lo_b={room_min_x+margin,room_min_y+margin,room_min_z+margin,-1.f};
    const float32x4_t hi_b={room_max_x-margin,room_max_y-margin,room_max_z-margin,1.f};
    return vminvq_u32(vandq_u32(vcgtq_f32(v,lo_b),vcltq_f32(v,hi_b)))!=0u;
#else
    return p.x>room_min_x+margin && p.x<room_max_x-margin &&
           p.y>room_min_y+margin && p.y<room_max_y-margin &&
           p.z>room_min_z+margin && p.z<room_max_z-margin;
#endif
}

// Certify that every interior primitive extending above the slate (up to pocket_top)
// lies outside a given XZ rectangle.
constexpr bool rect_clear_above_slate(float x0,float x1,float z0,float z1) {
    for(int i=0;i<host_room.size;++i) {
        const Prim& p=host_room.p[i];
        if(!uses_box_span(p.shape) || (p.shape==Block && outside_room(p.box))) continue;
        const Box b=p.box;
        if(b.b.y<=0 || b.b.y>pocket_top) continue;
        if(b.a.x<x1 && b.b.x>x0 && b.a.z<z1 && b.b.z>z0) return false;
    }
    return true;
}
constexpr bool table_center_is_clear() {
    return rect_clear_above_slate(-table_clear_x,table_clear_x,-table_clear_z,table_clear_z);
}
static constexpr bool table_center_clear=table_center_is_clear();

// Compile-time certified cross-shaped clear interior above the slate (1 mm inset from cushions & pockets):
//   Rect 0: [-clear_cross_x0, +clear_cross_x0] x [-clear_cross_z0, +clear_cross_z0]
//   Rect 1: [+clear_cross_side_x, +clear_cross_corner_x] x [-clear_cross_z1, +clear_cross_z1]
//   Rect 2: [-clear_cross_corner_x, -clear_cross_side_x] x [-clear_cross_z1, +clear_cross_z1]
constexpr float clear_cross_x0=table_nose_x-.001f;
constexpr float clear_cross_z0=pocket_z-pocket_bound-.001f;
constexpr float clear_cross_side_x=pocket_bound+.001f;
constexpr float clear_cross_corner_x=pocket_x-pocket_bound-.001f;
constexpr float clear_cross_z1=table_nose_z-.001f;
static constexpr bool table_cross_clear=
    rect_clear_above_slate(-clear_cross_x0,clear_cross_x0,-clear_cross_z0,clear_cross_z0) &&
    rect_clear_above_slate( clear_cross_side_x, clear_cross_corner_x,-clear_cross_z1,clear_cross_z1) &&
    rect_clear_above_slate(-clear_cross_corner_x,-clear_cross_side_x,-clear_cross_z1,clear_cross_z1);

// Compile-time certified 3D open playing-field cavity strictly above slate (y > 0) and strictly
// below the floating Screen (y < 0.117f < 0.118f) and hanging Lamp: ZERO static primitives
// (table, cushions, rails, pockets, walls, floor, ceiling, screen) intersect any of the 3 convex
// sub-boxes. Any segment whose endpoints share one convex sub-box is provably static-free.
constexpr float open_play_max_y = 0.117f;
constexpr bool box_clear_of_all_static(float x0, float x1, float y0, float y1, float z0, float z1) {
    for (int i = 0; i < host_room.size; ++i) {
        const Box b = host_room.p[i].box;
        if (b.a.x < x1 && b.b.x > x0 && b.a.y < y1 && b.b.y > y0 && b.a.z < z1 && b.b.z > z0)
            return false;
    }
    return true;
}
static constexpr bool open_play_cavity_clear =
    box_clear_of_all_static(-clear_cross_x0, clear_cross_x0, 0.f, open_play_max_y, -clear_cross_z0, clear_cross_z0) &&
    box_clear_of_all_static( clear_cross_side_x,  clear_cross_corner_x, 0.f, open_play_max_y, -clear_cross_z1, clear_cross_z1) &&
    box_clear_of_all_static(-clear_cross_corner_x, -clear_cross_side_x, 0.f, open_play_max_y, -clear_cross_z1, clear_cross_z1);
static_assert(open_play_cavity_clear, "Open playing-field cavity must be free of all static primitives");

ACG_HD ACG_ALWAYS_INLINE bool segment_in_open_play_cavity(Vec a, Vec b) {
    if constexpr (!open_play_cavity_clear) return false;
    if (!(a.y > 0.f && b.y > 0.f && a.y < open_play_max_y && b.y < open_play_max_y)) return false;
    if (fabsf(a.x) < clear_cross_x0 && fabsf(b.x) < clear_cross_x0 &&
        fabsf(a.z) < clear_cross_z0 && fabsf(b.z) < clear_cross_z0)
        return true;
    if (fabsf(a.z) < clear_cross_z1 && fabsf(b.z) < clear_cross_z1) {
        if (a.x > clear_cross_side_x && a.x < clear_cross_corner_x &&
            b.x > clear_cross_side_x && b.x < clear_cross_corner_x)
            return true;
        if (a.x < -clear_cross_side_x && a.x > -clear_cross_corner_x &&
            b.x < -clear_cross_side_x && b.x > -clear_cross_corner_x)
            return true;
    }
    return false;
}

ACG_HD ACG_ALWAYS_INLINE bool clears_table_center(Vec origin,Vec inverse,float limit) {
    if constexpr(table_cross_clear) {
        if(!(origin.y>=0 && inverse.y>0)) return false;
        const float below_rails=lo(limit,(pocket_top-origin.y)*inverse.y);
        return inside_slab(origin.x,inverse.x,-clear_cross_x0,clear_cross_x0,below_rails) &&
               inside_slab(origin.z,inverse.z,-clear_cross_z0,clear_cross_z0,below_rails);
    }
    if constexpr(!table_center_clear) return false;
    if(!(origin.y>=0 && inverse.y>0)) return false;
    const float below_rails=lo(limit,(pocket_top-origin.y)*inverse.y);
    return inside_slab(origin.x,inverse.x,-table_clear_x,table_clear_x,below_rails) &&
           inside_slab(origin.z,inverse.z,-table_clear_z,table_clear_z,below_rails);
}

ACG_HD ACG_ALWAYS_INLINE bool clears_table_cross(Vec origin,Vec inverse,float limit) {
    if constexpr(!table_cross_clear) return clears_table_center(origin,inverse,limit);
    if(!(origin.y>=0 && inverse.y>0)) return false;
    const float below_rails=lo(limit,(pocket_top-origin.y)*inverse.y);
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x2_t o2={origin.x,origin.z};
    const float32x2_t iv2={inverse.x,inverse.z};
    const float32x2_t hi2={clear_cross_x0,clear_cross_z0};
    const float32x2_t lo2={-clear_cross_x0,-clear_cross_z0};
    const float32x2_t bnd=vbsl_f32(vcgt_f32(iv2,vdup_n_f32(0.f)),hi2,lo2);
    const float32x2_t tex=vmul_f32(vsub_f32(bnd,o2),iv2);
    const uint32x2_t ok=vand_u32(vclt_f32(vabs_f32(o2),hi2),vcgt_f32(tex,vdup_n_f32(below_rails)));
    if(vget_lane_u64(vreinterpret_u64_u32(ok),0)==~0ull) return true;
#else
    if(inside_slab(origin.x,inverse.x,-clear_cross_x0,clear_cross_x0,below_rails) &&
       inside_slab(origin.z,inverse.z,-clear_cross_z0,clear_cross_z0,below_rails))
        return true;
#endif
    const float ax=fabsf(origin.x);
    if(fabsf(origin.z)<clear_cross_z1 && ax>clear_cross_side_x && ax<clear_cross_corner_x) {
        if(!inside_slab(origin.z,inverse.z,-clear_cross_z1,clear_cross_z1,below_rails))
            return false;
        return origin.x>0.f
            ? inside_slab(origin.x,inverse.x, clear_cross_side_x, clear_cross_corner_x,below_rails)
            : inside_slab(origin.x,inverse.x,-clear_cross_corner_x,-clear_cross_side_x,below_rails);
    }
    return false;
}

#if !defined(__CUDA_ARCH__)
constexpr OrderedTree make_interior_tree() {
    Node leaves[host_room.size]{};
    int count=0;
    for(int i=0;i<host_room.nodes;++i) {
        const Node& leaf=host_room.n[i];
        for(int j=leaf.first;j<leaf.first+leaf.count;++j) {
            const Prim& prim=host_room.p[j];
            if(prim.shape!=Block || !outside_room(prim.box)) {
                leaves[count++]=leaf;
                break;
            }
        }
    }
    OrderedTree tree{};
    if(count) tree.build(leaves,count);
    return tree;
}

static constexpr OrderedTree interior_tree=make_interior_tree();

#ifdef ACG_PACKED_ROOM
constexpr int packed_index_bits=7;
constexpr uint32_t packed_index_mask=(1u<<packed_index_bits)-1;
static_assert(static_scene_capacity<=packed_index_mask,"Packed BVH indices must fit in seven bits");
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float)==sizeof(uint32_t),
              "Packed BVH metadata requires IEEE binary32");
struct alignas(32) PackedNode {
    float lower[4],upper[4];
};
static_assert(sizeof(PackedNode)==32);

template<int Count>
constexpr std::array<PackedNode,Count> pack_tree(const Node* source) {
    std::array<PackedNode,Count> tree{};
    for(int i=0;i<Count;++i) {
        const Node& node=source[i];
        const Box box=node.box;
        const uint32_t indices=uint32_t(node.first) | (uint32_t(node.count)<<packed_index_bits) |
                               (uint32_t(node.escape)<<(2*packed_index_bits));
        // Integers in [2^23, 2^24) have this payload in their binary32 fraction.
        // The packed slab test uses the spare lane for ray interval bounds.
        const float metadata=static_cast<float>((1u<<23)+indices);
        tree[i]={{box.a.x,box.a.y,box.a.z,metadata},{box.b.x,box.b.y,box.b.z,0.f}};
    }
    return tree;
}

// Input is the binary preorder from OrderedTree::build. Promote a child
// when its estimated acceptance rate makes testing its two children cheaper.
constexpr OrderedTree promote_children(const OrderedTree& source) {
    OrderedTree result{};
    const auto emit=[&](const auto& self,int index,float parent_area)->void {
        const Node& n=source.n[index];
        const float area=OrderedTree::half_area(n.box);
        const bool keep=index==0 || n.count || area<=.5f*parent_area;
        const int entry=result.size;
        if(keep) result.n[result.size++]=n;
        if(!n.count) {
            const int left=index+1;
            const float inherited=keep?area:parent_area;
            self(self,left,inherited);
            self(self,source.n[left].escape,inherited);
        }
        if(keep) result.n[entry].escape=result.size;
    };
    if(source.size) emit(emit,0,0);
    return result;
}

static constexpr OrderedTree wide_interior=promote_children(interior_tree);
static constexpr auto packed_interior=pack_tree<wide_interior.size>(wide_interior.n);
static constexpr OrderedTree wide_table=promote_children(host_table_tree);
static constexpr auto packed_table=pack_tree<wide_table.size>(wide_table.n);
#if !defined(ACG_NO_FAST_HOTPATH)
inline uint32x4_t slab_hit4_xz(const float* ax,const float* az,
                               const float* bx,const float* bz,
                               float32x4_t ox,float32x4_t oz,
                               float32x4_t ix,float32x4_t iz,
                               float32x4_t t0v,float32x4_t t1v) {
    const float32x4_t lx=vmulq_f32(vsubq_f32(vld1q_f32(ax),ox),ix);
    const float32x4_t hx=vmulq_f32(vsubq_f32(vld1q_f32(bx),ox),ix);
    const float32x4_t lz=vmulq_f32(vsubq_f32(vld1q_f32(az),oz),iz);
    const float32x4_t hz=vmulq_f32(vsubq_f32(vld1q_f32(bz),oz),iz);
    const float32x4_t tmin=vmaxq_f32(t0v,vmaxq_f32(vminq_f32(lx,hx),vminq_f32(lz,hz)));
    const float32x4_t tmax=vminq_f32(t1v,vminq_f32(vmaxq_f32(lx,hx),vmaxq_f32(lz,hz)));
    return vcleq_f32(tmin,tmax);
}

inline uint32_t slab_mask4_xz(const float* ax,const float* az,
                              const float* bx,const float* bz,
                              float32x4_t ox,float32x4_t oz,
                              float32x4_t ix,float32x4_t iz,
                              float32x4_t t0v,float32x4_t t1v) {
    const uint32x4_t bits={1,2,4,8};
    return vaddvq_u32(vandq_u32(slab_hit4_xz(ax,az,bx,bz,ox,oz,ix,iz,t0v,t1v),bits));
}

inline uint32_t slab_mask8_xz(const float* ax,const float* az,
                              const float* bx,const float* bz,
                              float32x4_t ox,float32x4_t oz,
                              float32x4_t ix,float32x4_t iz,
                              float32x4_t t0v,float32x4_t t1v) {
    const uint32x4_t b0={1u,2u,4u,8u}, b1={16u,32u,64u,128u};
    return vaddvq_u32(vorrq_u32(
        vandq_u32(slab_hit4_xz(ax,az,bx,bz,ox,oz,ix,iz,t0v,t1v),b0),
        vandq_u32(slab_hit4_xz(ax+4,az+4,bx+4,bz+4,ox,oz,ix,iz,t0v,t1v),b1)));
}
#endif
static constexpr OrderedTree grouped_room=[] {
    Node leaves[host_room.size]{};
    int count=0;
    for(int i=0;i<host_room.nodes;++i)
        if(host_room.n[i].count) leaves[count++]=host_room.n[i];
    OrderedTree tree{};
    if(count) tree.build(leaves,count);
    return tree;
}();
static constexpr OrderedTree wide_room=promote_children(grouped_room);
static constexpr auto packed_room=pack_tree<wide_room.size>(wide_room.n);
static constexpr auto above_rail_leaves=[] {
    struct LeafList {
        Node leaves[host_room.size]{};
        int count=0;
    } result;
    const auto excluded=[](int index) {
        const Prim& p=host_room.p[index];
        return uses_box_span(p.shape) &&
               (p.box.b.y<=pocket_top || (p.shape==Block && outside_room(p.box)));
    };
    for(int i=0;i<host_room.nodes;++i) {
        Node leaf=host_room.n[i];
        while(leaf.count && excluded(leaf.first)) { ++leaf.first; --leaf.count; }
        while(leaf.count && excluded(leaf.first+leaf.count-1)) --leaf.count;
        if(!leaf.count) continue;
        // Preserve the original gate for shapes that bypass the primitive slab test.
        leaf.escape=result.count+1;
        result.leaves[result.count++]=leaf;
    }
    return result;
}();
static constexpr auto packed_above_rails=
    pack_tree<above_rail_leaves.count>(above_rail_leaves.leaves);

// The scene bounds and the ray caps keep |(bound - origin) * inverse| below FLT_MAX.
constexpr Box packed_root=host_room.n[0].box;
static_assert(packed_root.a.x>=-0x1p59f && packed_root.a.y>=-0x1p59f && packed_root.a.z>=-0x1p59f &&
              packed_root.b.x<=0x1p59f && packed_root.b.y<=0x1p59f && packed_root.b.z<=0x1p59f,
              "Room bounds exceed the packed slab range");

inline bool packed_inv_ray(Vec inverse) {
#if !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t v={inverse.x,inverse.y,inverse.z,0.f};
    const float32x4_t b={0x1p67f,0x1p67f,0x1p67f,1.f};
    return vminvq_u32(vcaleq_f32(v,b))!=0u;
#else
    return fabsf(inverse.x)<=0x1p67f && fabsf(inverse.y)<=0x1p67f && fabsf(inverse.z)<=0x1p67f;
#endif
}

static_assert(room_min_x>=-0x1p60f && room_max_x<=0x1p60f &&
              room_min_y>=-0x1p60f && room_max_y<=0x1p60f &&
              room_min_z>=-0x1p60f && room_max_z<=0x1p60f,
              "Interior room points must satisfy packed_full_ray origin bounds");

inline bool packed_full_ray(Vec origin,Vec inverse) {
#if !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t v0={origin.x,origin.y,origin.z,inverse.x};
    const float32x4_t b0={0x1p60f,0x1p60f,0x1p60f,0x1p67f};
    const float32x4_t v1={inverse.y,inverse.z,0.f,0.f};
    const float32x4_t b1={0x1p67f,0x1p67f,1.f,1.f};
    return vminvq_u32(vandq_u32(vcaleq_f32(v0,b0),vcaleq_f32(v1,b1)))!=0u;
#else
    return fabsf(origin.x)<=0x1p60f && fabsf(origin.y)<=0x1p60f && fabsf(origin.z)<=0x1p60f &&
           fabsf(inverse.x)<=0x1p67f && fabsf(inverse.y)<=0x1p67f && fabsf(inverse.z)<=0x1p67f;
#endif
}

struct PackedSlabs {
    float32x4_t origin,inverse;

    PackedSlabs(Vec ray_origin,Vec reciprocal,float t0)
        :origin{ray_origin.x,ray_origin.y,ray_origin.z,-t0},
         inverse{reciprocal.x,reciprocal.y,reciprocal.z,1.f} {}

    inline bool operator()(const PackedNode& node,float t1) const {
        const float32x4_t a=vmulq_f32(vsubq_f32(vld1q_f32(node.lower),origin),inverse);
        const float32x4_t b=vmulq_f32(vsubq_f32(vld1q_f32(node.upper),origin),inverse);
        // In lane four, b is t0 and a is t0 plus nonnegative metadata.
        // The minimum is t0. The maximum is replaced with the live upper limit.
        const float32x4_t low=vminq_f32(a,b);
        const float32x4_t high=vsetq_lane_f32(t1,vmaxq_f32(a,b),3);
        return vmaxnmvq_f32(low)<=vminnmvq_f32(high);
    }
};
#endif
#endif
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
// Shape-grouped table filter (Slate -> 4 Rails -> 6 Cushions -> 6 Wells)
// with compile-time shared-Y-interval certification and prim_idx tie-breaking (ARM64 NEON).
struct alignas(16) PackedTable4 {
    int slate_idx = -1;
    int rail_count = 0, cushion_count = 0, well_count = 0;
    uint32_t rail_mask = 0, cushion_mask = 0, well_mask = 0;
    bool valid = false;
    float slate_by = 0.f;
    float rail_ay = 0.f, rail_by = 0.f;
    float cush_ay = 0.f, cush_by = 0.f;
    float well_ay = 0.f, well_by = 0.f;
    int rail_idx[4]{};
    int cushion_idx[8]{};
    int well_idx[8]{};
    float rail_ax[4]{}, rail_az[4]{}, rail_bx[4]{}, rail_bz[4]{};
    float cush_ax[8]{}, cush_az[8]{}, cush_bx[8]{}, cush_bz[8]{};
    float well_ax[8]{}, well_az[8]{}, well_bx[8]{}, well_bz[8]{};
};

constexpr PackedTable4 make_packed_table4(const StaticScene& s) {
    PackedTable4 t{};
    for(int i=0;i<s.size;++i) {
        const Prim& p=s.p[i];
        if(p.shape==Screen || (p.shape==Block && outside_room(p.box))) continue;
        if(p.side==2) return {};
        const Box b=p.box;
        if(p.shape==BoredBlock) {
            if(t.slate_idx>=0 || !(b.a.y<b.b.y)) return {};
            t.slate_idx=i;
            t.slate_by=b.b.y;
        } else if(p.shape==RailX || p.shape==RailZ) {
            if(t.rail_count>=4) return {};
            const int k=t.rail_count++;
            if(k==0) { t.rail_ay=b.a.y; t.rail_by=b.b.y; }
            else if(b.a.y!=t.rail_ay || b.b.y!=t.rail_by) return {};
            t.rail_idx[k]=i;
            t.rail_ax[k]=b.a.x; t.rail_az[k]=b.a.z;
            t.rail_bx[k]=b.b.x; t.rail_bz[k]=b.b.z;
        } else if(p.shape==CushionX || p.shape==CushionZ) {
            if(t.cushion_count>=8) return {};
            const int k=t.cushion_count++;
            if(k==0) { t.cush_ay=b.a.y; t.cush_by=b.b.y; }
            else if(b.a.y!=t.cush_ay || b.b.y!=t.cush_by) return {};
            t.cushion_idx[k]=i;
            t.cush_ax[k]=b.a.x; t.cush_az[k]=b.a.z;
            t.cush_bx[k]=b.b.x; t.cush_bz[k]=b.b.z;
        } else if(p.shape==Well) {
            if(t.well_count>=8) return {};
            const int k=t.well_count++;
            if(k==0) { t.well_ay=b.a.y; t.well_by=b.b.y; }
            else if(b.a.y!=t.well_ay || b.b.y!=t.well_by) return {};
            t.well_idx[k]=i;
            t.well_ax[k]=b.a.x; t.well_az[k]=b.a.z;
            t.well_bx[k]=b.b.x; t.well_bz[k]=b.b.z;
        } else {
            return {};
        }
    }
    if((t.cushion_count && t.cush_by!=t.rail_by) || (t.well_count && t.well_by!=t.rail_by)) return {};
    t.rail_mask=t.rail_count?((1u<<t.rail_count)-1u):0u;
    t.cushion_mask=t.cushion_count?((1u<<t.cushion_count)-1u):0u;
    t.well_mask=t.well_count?((1u<<t.well_count)-1u):0u;
    t.valid=(t.slate_idx>=0 && t.rail_count>0);
    return t;
}

static constexpr PackedTable4 host_packed_table4=make_packed_table4(host_room);
#endif
#if defined(__CUDACC__) || defined(__CUDA__)
static __device__ __constant__ const StaticScene device_room=make_room();
static __device__ __constant__ const RoomDecomposition device_room_decomp=analyze_room(make_room());
static __device__ __constant__ const OrderedTree device_table_tree=make_table_tree(make_room());
#endif
ACG_HD inline const StaticScene& room() {
#if defined(__CUDA_ARCH__)
    return device_room;
#else
    return host_room;
#endif
}
ACG_HD inline const RoomDecomposition& room_decomposition() {
#if defined(__CUDA_ARCH__)
    return device_room_decomp;
#else
    return host_room_decomp;
#endif
}
ACG_HD inline const OrderedTree& table_bvh() {
#if defined(__CUDA_ARCH__)
    return device_table_tree;
#else
    return host_table_tree;
#endif
}

// Slot 0 is the cue ball. The other slots run down the rows of a touching
// equilateral rack. Each row fans into a separate lane; trajectories are
// scripted (not a physics simulation) and finish inside the cushion noses.
ACG_HD inline Vec resting(int slot,int &row,int &col) {
    row=0; col=slot-1;
    if(slot==0) return {-.99f,radius,-.007f};
    while(col>row) { col-=row+1; ++row; }
    return {.31f+1.732051f*radius*row,radius,radius*(2*col-row)};
}
ACG_HD inline float ease_out(float t) { float a=1-clamp(t,0,1); return 1-a*a; }
constexpr float contact_t=1.12f, cue_contact=.31f-2*radius;
ACG_HD inline Vec cue_at_contact() { return {cue_contact,radius,0}; }
struct BallBVH;
#ifdef ACG_PACKED_ROOM
struct alignas(16) PackedBalls { float x[16],z[16]; };
#endif
struct Balls {
    Vec c[16];
    float q[16][4]{}; // optional unit orientation quaternions (qw, qx, qy, qz), world Y-up
    Box box;
    const BallBVH* tree=nullptr;
    bool from_snapshot=false;
    bool has_quats=false;
    bool inside_room=false;
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
    unsigned glass_exit_mask=0;
#endif
#ifdef ACG_PACKED_ROOM
    const PackedBalls* packed=nullptr;
#endif
};
ACG_HD inline Vec quat_rot(const float q[4], Vec v) {
    const Vec u{q[1], q[2], q[3]};
    const Vec t = cross(u, v) * 2.f;
    return v + t * q[0] + cross(u, t);
}
ACG_HD inline Vec quat_rot_inv(const float q[4], Vec v) {
    const Vec u{-q[1], -q[2], -q[3]};
    const Vec t = cross(u, v) * 2.f;
    return v + t * q[0] + cross(u, t);
}
ACG_HD inline void set_ball_quats(Balls& balls, const float* q64) {
    if (!q64) { balls.has_quats = false; return; }
    for (int i = 0; i < 16; ++i) {
        const float w = q64[4 * i + 0], x = q64[4 * i + 1], y = q64[4 * i + 2], z = q64[4 * i + 3];
        const float n2 = w * w + x * x + y * y + z * z;
        if (n2 > 1e-12f && isfinite(n2)) {
            const float inv = 1.f / sqrtf(n2);
            balls.q[i][0] = w * inv;
            balls.q[i][1] = x * inv;
            balls.q[i][2] = y * inv;
            balls.q[i][3] = z * inv;
        } else {
            balls.q[i][0] = 1.f; balls.q[i][1] = 0.f; balls.q[i][2] = 0.f; balls.q[i][3] = 0.f;
        }
    }
    balls.has_quats = true;
}
ACG_HD inline bool inside_room_box(Box b) {
    return b.a.x>room_min_x && b.b.x<room_max_x && b.a.x<=b.b.x &&
           b.a.y>room_min_y && b.b.y<room_max_y && b.a.y<=b.b.y &&
           b.a.z>room_min_z && b.b.z<room_max_z && b.a.z<=b.b.z;
}
ACG_HD inline void sync_ball_bounds(Balls& balls) {
    balls.box={balls.c[0],balls.c[0]};
    for(int i=1;i<16;++i) balls.box=unite(balls.box,{balls.c[i],balls.c[i]});
    balls.box.a=balls.box.a-grey(radius+eps);
    balls.box.b=balls.box.b+grey(radius+eps);
    balls.inside_room=inside_room_box(balls.box);
}
ACG_HD inline void place_balls_xyz(Balls &balls,const float *xyz48) {
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
    balls.glass_exit_mask=0;
#endif
#ifdef ACG_PACKED_ROOM
    balls.packed=nullptr;
#endif
    balls.from_snapshot=true;
    balls.has_quats=false;
    for(int i=0;i<16;++i) {
        balls.c[i]={xyz48[3*i],xyz48[3*i+1],xyz48[3*i+2]};
    }
    sync_ball_bounds(balls);
}
ACG_HD inline void interpolate_balls(Balls &out,const Balls &a,const Balls &b,float alpha) {
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
    out.glass_exit_mask=0;
#endif
#ifdef ACG_PACKED_ROOM
    out.packed=nullptr;
#endif
    out.tree=nullptr;
    out.from_snapshot=true;
    out.has_quats=a.has_quats && b.has_quats;
    const float w0=1.f-alpha;
    for(int i=0;i<16;++i) {
        out.c[i]={a.c[i].x*w0+b.c[i].x*alpha,
                  a.c[i].y*w0+b.c[i].y*alpha,
                  a.c[i].z*w0+b.c[i].z*alpha};
        if(out.has_quats) {
            const float d = a.q[i][0]*b.q[i][0] + a.q[i][1]*b.q[i][1] +
                            a.q[i][2]*b.q[i][2] + a.q[i][3]*b.q[i][3];
            const float sb = (d < 0.f) ? -alpha : alpha;
            const float qw = a.q[i][0]*w0 + b.q[i][0]*sb;
            const float qx = a.q[i][1]*w0 + b.q[i][1]*sb;
            const float qy = a.q[i][2]*w0 + b.q[i][2]*sb;
            const float qz = a.q[i][3]*w0 + b.q[i][3]*sb;
            const float n2 = qw*qw + qx*qx + qy*qy + qz*qz;
            if (n2 > 1e-12f && isfinite(n2)) {
                const float inv = 1.f / sqrtf(n2);
                out.q[i][0] = qw*inv; out.q[i][1] = qx*inv; out.q[i][2] = qy*inv; out.q[i][3] = qz*inv;
            } else {
                out.q[i][0] = 1.f; out.q[i][1] = 0.f; out.q[i][2] = 0.f; out.q[i][3] = 0.f;
            }
        }
    }
    sync_ball_bounds(out);
}
ACG_HD inline void place_balls(Balls &balls,float t,const float *positions) {
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
    balls.glass_exit_mask=0;
#endif
#ifdef ACG_PACKED_ROOM
    balls.packed=nullptr;
#endif
    balls.from_snapshot=positions!=nullptr;
    balls.has_quats=false;
    if(positions) {
        for(int i=0;i<16;++i) {
            Vec p={positions[2*i],radius,positions[2*i+1]};
            balls.c[i]=p;
            if(i==0) balls.box={p,p}; else balls.box=unite(balls.box,{p,p});
        }
        balls.box.a=balls.box.a-grey(radius+eps); balls.box.b=balls.box.b+grey(radius+eps);
        balls.inside_room=inside_room_box(balls.box);
        return;
    }
    float spread=ease_out((t-contact_t)/2.85f),late=ease_out((t-3.97f)/1.45f);
    for(int i=0;i<16;++i) {
        int row,col; Vec p=resting(i,row,col);
        if(i==0) {
            if(t<=contact_t) p=mix(p,cue_at_contact(),clamp((t-.50f)/(contact_t-.50f),0,1));
            else p=mix(cue_at_contact(),{-1.03f,radius,.34f},spread);
        } else if(t>contact_t) {
            float rank=float(2*col-row);
            Vec end={-.78f+.435f*row+.044f*rank,radius,
                     .124f*rank+.050f*sinf(2.41f*i)};
            p=mix(p,end,spread);
            if(i==1 || i==12 || i==7) { p.x+=late*(i==1?-.108f:.093f); p.z+=late*.032f; }
        }
        balls.c[i]=p;
        if(i==0) balls.box={p,p}; else balls.box=unite(balls.box,{p,p});
    }
    balls.box.a=balls.box.a-grey(radius+eps); balls.box.b=balls.box.b+grey(radius+eps);
    balls.inside_room=inside_room_box(balls.box);
}
struct Hit { float t; Vec normal; Surface mat; int id; };
ACG_HD inline void record(Hit &h,float t,Vec n,Surface mat,int id=-1) { h={t,n,mat,id}; }
ACG_HD inline bool sphere_t(Ray r,Vec c,float rad,float tmin,float tmax,float &t) {
    Vec oc=c-r.o; float proj=dot(oc,r.d);
    // Perpendicular-distance form avoids subtracting room-scale squared
    // distances when resolving millimetre-wide silhouettes.
    Vec perp=oc-r.d*proj; float q=rad*rad-dot(perp,perp);
    if(q<0) return false;
    float root=sqrtf(q); t=proj-root; if(t<=tmin) t=proj+root;
    return t>tmin && t<tmax;
}
#ifdef ACG_COUNT_TRAVERSAL
#if defined(__CUDACC__) || defined(_OPENMP)
#error ACG_COUNT_TRAVERSAL requires a serial CPU build
#endif
struct BallCounters { uint64_t rays=0, boxes=0, spheres=0; };
inline BallCounters ball_counters;
#endif
#include "ball_bvh.h"

constexpr float max_overhead_lateral_speed=.01f;
constexpr float min_overhead_downward_speed=.99f;

#ifdef ACG_PACKED_ROOM
inline void prepare_packed_balls(Balls& balls,PackedBalls& packed) {
    for(int i=0;i<16;++i) {
        const Vec c=balls.c[i];
        if(!(fabsf(c.x)<=4 && c.y==radius && fabsf(c.z)<=4)) {
            balls.packed=nullptr;
            return;
        }
        packed.x[i]=c.x;
        packed.z[i]=c.z;
    }
    balls.packed=&packed;
}

inline bool packed_ball_ray(Ray r) {
#if !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t v0={r.o.x,r.o.y,r.o.z,r.d.x};
    const float32x4_t b0={8.f,8.f,8.f,1.001f};
    const float32x4_t v1={r.d.y,r.d.z,0.f,0.f};
    const float32x4_t b1={1.001f,1.001f,1.f,1.f};
    return vminvq_u32(vandq_u32(vcaleq_f32(v0,b0),vcaleq_f32(v1,b1)))!=0u;
#else
    return fabsf(r.o.x)<=8 && fabsf(r.o.y)<=8 && fabsf(r.o.z)<=8 &&
           fabsf(r.d.x)<=1.001f && fabsf(r.d.y)<=1.001f && fabsf(r.d.z)<=1.001f;
#endif
}

inline uint32_t packed_ball_candidates(const PackedBalls& packed,Ray r,float t0,float t1) {
    const float dy_s=radius-r.o.y;
    const float32x4_t dy=vdupq_n_f32(dy_s);
    const float32x4_t dy_rdy=vdupq_n_f32(dy_s*r.d.y);
    const float32x4_t ox=vdupq_n_f32(r.o.x), oz=vdupq_n_f32(r.o.z);
    // Each center-to-origin component is at most 12 m, and direction components
    // are at most 1.001. The 1 mm margin covers FMA round-off in the filter.
    // The original sphere test resolves hits and their distances.
    constexpr float padded=radius+.001f;
    const float32x4_t limit=vdupq_n_f32(padded*padded);
    const float32x4_t min_proj=vdupq_n_f32(t0-padded);
    const float32x4_t max_proj=vdupq_n_f32(t1+padded);
#if !defined(ACG_NO_FAST_HOTPATH)
    auto group_hit=[&](int i) -> uint32x4_t {
        const float32x4_t dx=vsubq_f32(vld1q_f32(packed.x+i),ox);
        const float32x4_t dz=vsubq_f32(vld1q_f32(packed.z+i),oz);
        const float32x4_t proj=vfmaq_n_f32(vfmaq_n_f32(dy_rdy,dx,r.d.x),dz,r.d.z);
        const float32x4_t px=vfmsq_n_f32(dx,proj,r.d.x);
        const float32x4_t py=vfmsq_n_f32(dy,proj,r.d.y);
        const float32x4_t pz=vfmsq_n_f32(dz,proj,r.d.z);
        const float32x4_t dist2=vfmaq_f32(vfmaq_f32(vmulq_f32(px,px),py,py),pz,pz);
        const uint32x4_t in_range=vandq_u32(vcgeq_f32(proj,min_proj),vcleq_f32(proj,max_proj));
        return vandq_u32(vcleq_f32(dist2,limit),in_range);
    };
    const uint32x4_t b0={1u,2u,4u,8u}, b1={16u,32u,64u,128u},
                     b2={256u,512u,1024u,2048u}, b3={4096u,8192u,16384u,32768u};
    const uint32x4_t m01=vorrq_u32(vandq_u32(group_hit(0),b0),vandq_u32(group_hit(4),b1));
    const uint32x4_t m23=vorrq_u32(vandq_u32(group_hit(8),b2),vandq_u32(group_hit(12),b3));
    return vaddvq_u32(vorrq_u32(m01,m23));
#else
    const uint32x4_t lane_bits={1,2,4,8};
    uint32_t slots=0;
    for(int i=0;i<16;i+=4) {
        const float32x4_t dx=vsubq_f32(vld1q_f32(packed.x+i),ox);
        const float32x4_t dz=vsubq_f32(vld1q_f32(packed.z+i),oz);
        const float32x4_t proj=vfmaq_n_f32(vfmaq_n_f32(dy_rdy,dx,r.d.x),dz,r.d.z);
        const float32x4_t px=vfmsq_n_f32(dx,proj,r.d.x);
        const float32x4_t py=vfmsq_n_f32(dy,proj,r.d.y);
        const float32x4_t pz=vfmsq_n_f32(dz,proj,r.d.z);
        const float32x4_t dist2=vfmaq_f32(vfmaq_f32(vmulq_f32(px,px),py,py),pz,pz);
        const uint32x4_t in_range=vandq_u32(vcgeq_f32(proj,min_proj),vcleq_f32(proj,max_proj));
        const uint32x4_t hit=vandq_u32(vcleq_f32(dist2,limit),in_range);
        slots|=vaddvq_u32(vandq_u32(hit,lane_bits))<<i;
    }
    return slots;
#endif
}

// For the slate shortcut's rays, moving the perpendicular residual to the
// ball-center plane adds at most radius*|dx/dy| (or radius*|dz/dy|) per axis.
// Reserve the rest of the padding for floating-point roundoff.
inline uint32_t packed_overhead_candidates(const PackedBalls& packed,Ray ray,float inverse_y) {
    const float mid=(radius-ray.o.y)*inverse_y;
    const float32x4_t x=vdupq_n_f32(ray.o.x+ray.d.x*mid),z=vdupq_n_f32(ray.o.z+ray.d.z*mid);
    static_assert(radius*max_overhead_lateral_speed/min_overhead_downward_speed < .0005f);
    const float32x4_t limit=vdupq_n_f32(radius+.001f);
#if !defined(ACG_NO_FAST_HOTPATH)
    auto gmask=[&](int i) -> uint32x4_t {
        const float32x4_t dx=vsubq_f32(vld1q_f32(packed.x+i),x);
        const float32x4_t dz=vsubq_f32(vld1q_f32(packed.z+i),z);
        return vandq_u32(vcaleq_f32(dx,limit),vcaleq_f32(dz,limit));
    };
    const uint32x4_t b0={1u,2u,4u,8u}, b1={16u,32u,64u,128u},
                     b2={256u,512u,1024u,2048u}, b3={4096u,8192u,16384u,32768u};
    const uint32x4_t m01=vorrq_u32(vandq_u32(gmask(0),b0),vandq_u32(gmask(4),b1));
    const uint32x4_t m23=vorrq_u32(vandq_u32(gmask(8),b2),vandq_u32(gmask(12),b3));
    return vaddvq_u32(vorrq_u32(m01,m23));
#else
    const uint32x4_t lane_bits={1,2,4,8};
    uint32_t slots=0;
    for(int i=0;i<16;i+=4) {
        const float32x4_t dx=vsubq_f32(vld1q_f32(packed.x+i),x);
        const float32x4_t dz=vsubq_f32(vld1q_f32(packed.z+i),z);
        const uint32x4_t mask=vandq_u32(vcaleq_f32(dx,limit),vcaleq_f32(dz,limit));
        slots|=vaddvq_u32(vandq_u32(mask,lane_bits))<<i;
    }
    return slots;
#endif
}
#endif

template<bool NeedNormal=true>
ACG_HD inline void intersect_ball_slot(const Balls& balls,Ray r,int slot,int stage,float t0,Hit &h) {
#ifdef ACG_COUNT_TRAVERSAL
    ++ball_counters.spheres;
#endif
    float t;
    if(sphere_t(r,balls.c[slot],ball_surface_radius(slot,stage),t0,h.t,t))
        record(h,t,NeedNormal?unit((r.o-balls.c[slot])+r.d*t):Vec{},Ball,slot);
}

struct PocketFrame { Vec center,out,across; float mouth,shelf,half_mouth,flare; };

ACG_HD constexpr PocketFrame pocket_frame(bool corner,float sx,float sz) {
    constexpr float diagonal=.7071067812f;
    if(corner)
        return {{sx*pocket_x,0,sz*pocket_z},{sx*diagonal,0,sz*diagonal},{sx*diagonal,0,-sz*diagonal},
                (table_nose_x+table_nose_z-corner_jaw_setback)*diagonal,.028f,corner_jaw_setback*diagonal,.18f};
    return {{0,0,sz*side_pocket_z},{0,0,sz},{1,0,0},table_nose_z,.004f,side_mouth_half,.25f};
}

ACG_HD inline float pocket_distance2(Vec point,const PocketFrame& frame) {
    const Vec delta=point-frame.center+frame.out*(pocket_tilt*hi(0.f,point.y));
    return delta.x*delta.x+delta.z*delta.z;
}

ACG_HD inline PocketFrame pocket_at(Vec point) {
    return pocket_frame(fabsf(point.x)>pocket_x*.5f,point.x<0?-1.f:1.f,point.z<0?-1.f:1.f);
}
ACG_HD inline float pocket_opening(float y) {
    if(y<pocket_neck_y)
        return pocket_floor_radius+pocket_lower_slope*hi(0.f,y-pocket_floor_y);
    if(y<pocket_seam)
        return pocket_neck_radius+pocket_upper_slope*(y-pocket_neck_y);
    return pocket_throat+pocket_slope*clamp(y-pocket_seam,0.f,pocket_bevel);
}

ACG_HD inline float pocket_distance_to_slot2(Vec point,const PocketFrame& frame) {
    const Vec local=point-frame.center;
    const float u=dot(local,frame.across),v=hi(0.f,dot(local,frame.out)+pocket_tilt*point.y);
    return u*u+v*v;
}
ACG_HD ACG_NOINLINE inline bool pocket_cutout_detail(Vec point,bool corner) {
    const PocketFrame frame=pocket_frame(corner,point.x<0?-1.f:1.f,point.z<0?-1.f:1.f);
    const float r=pocket_opening(point.y),depth=dot(point,frame.out)-frame.mouth;
    if(point.y<=0) return depth>=frame.shelf && pocket_distance2(point,frame)<r*r;
    return depth>=0 && fabsf(dot(point-frame.center,frame.across))<frame.half_mouth+frame.flare*depth &&
        pocket_distance_to_slot2(point,frame)<r*r;
}
ACG_HD ACG_ALWAYS_INLINE bool pocket_cutout(Vec point) {
    const float x=fabsf(point.x),z=fabsf(point.z);
    const bool corner=x>pocket_x*.5f;
    if(fabsf(x-(corner?pocket_x:0.f))>pocket_bound ||
       fabsf(z-(corner?pocket_z:side_pocket_z))>pocket_bound) return false;
    return pocket_cutout_detail(point,corner);
}
ACG_HD constexpr Vec basis_axis(int k,float s) {
    return k==0?Vec{s,0,0}:k==1?Vec{0,s,0}:Vec{0,0,s};
}
struct Span { float a,b; Vec na,nb; };
struct BoxCrossings { Vec near,far; float entry,exit; };
ACG_HD inline BoxCrossings box_crossings(Box b,Ray r,Vec inv) {
    const Vec p=(b.a-r.o)*inv,q=(b.b-r.o)*inv;
    const Vec l={lo(p.x,q.x),lo(p.y,q.y),lo(p.z,q.z)},u={hi(p.x,q.x),hi(p.y,q.y),hi(p.z,q.z)};
    return {l,u,hi(l.z,hi(l.x,l.y)),lo(u.z,lo(u.x,u.y))};
}
ACG_HD inline bool span_rejected(const BoxCrossings& c,float t0,float t1) {
    return c.exit<c.entry || c.exit<=t0 || c.entry>=t1;
}
template<bool Exit>
ACG_HD inline Vec box_face(Vec t,Vec inv) {
    // Equal crossings choose the Y axis, then X, then Z.
    int k=Exit?(t.x<t.y?0:1):(t.x>t.y?0:1);
    if(Exit?t.z<axis(t,k):t.z>axis(t,k)) k=2;
    const float sign=axis(inv,k)>0?1.f:-1.f;
    return basis_axis(k,Exit?sign:-sign);
}
ACG_HD inline bool box_span(Box b,Ray r,Vec inv,float t0,float t1,Span &s) {
    const BoxCrossings c=box_crossings(b,r,inv);
    if(span_rejected(c,t0,t1)) return false;
    s.a=c.entry; s.b=c.exit;
    s.na=box_face<false>(c.near,inv);
    s.nb=box_face<true>(c.far,inv);
    return true;
}
// Clip the ray interval to dot(n,p-anchor) <= offset (n need not be unit).
ACG_HD inline bool clip(Span &s,Ray r,Vec n,Vec anchor,float offset) {
    float den=dot(n,r.d),num=offset-dot(n,r.o-anchor);
    if(fabsf(den)<1.e-12f) return num>=0;
#ifdef ACG_PACKED_ROOM
    // A strict comparison against the rounded product proves that num/den
    // cannot tighten this endpoint. Divide on ties to preserve float rounding.
    if(num>(den<0?s.a:s.b)*den) return s.a<=s.b;
#endif
    float t=num/den;
    if(den<0 && t>s.a) { s.a=t; s.na=n; }
    if(den>0 && t<s.b) { s.b=t; s.nb=n; }
    return s.a<=s.b;
}
ACG_HD constexpr bool is_cushion(Shape shape) { return shape==CushionX || shape==CushionZ; }
ACG_HD constexpr bool is_rail(Shape shape) { return shape==RailX || shape==RailZ; }

template<bool NeedNormal=true>
ACG_HD ACG_ALWAYS_INLINE bool clip_plane(Span &s,Vec ro,Vec rd,Vec n,float offset) {
    const float den=dot(n,rd), num=offset-dot(n,ro);
    if(fabsf(den)<1.e-12f) return num>=0;
#ifdef ACG_PACKED_ROOM
    // A strict comparison against the rounded product proves that num/den
    // cannot tighten this endpoint. Divide on ties to preserve float rounding.
    if(num>(den<0?s.a:s.b)*den) return s.a<=s.b;
#endif
    const float t=num/den;
    if(den<0 && t>s.a) { s.a=t; if constexpr(NeedNormal) s.na=n; }
    if(den>0 && t<s.b) { s.b=t; if constexpr(NeedNormal) s.nb=n; }
    return s.a<=s.b;
}

template<bool NeedNormal=true>
ACG_HD inline bool clip_table_part(Span& s,ACG_RAY_REF ray,const Prim& part,float margin=0) {
    const bool along_x=part.shape==CushionX || part.shape==RailX;
    const Vec along=along_x?Vec{1,0,0}:Vec{0,0,1};
    const Vec out=along_x?Vec{0,0,float(part.side)}:Vec{float(part.side),0,0};
    const Vec up={0,1,0};
    if(is_rail(part.shape)) {
        const Vec anchor=along_x?Vec{0,rail_top,part.side*rail_z}:Vec{part.side*rail_x,rail_top,0};
        const Vec ro=ray.o-anchor;
        const float miter_end=(along_x?rail_x:rail_z)+margin;
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        if(s.a<=s.b) {
            const float sd=float(part.side);
            const float ao=along_x?ro.x:ro.z, ad=along_x?ray.d.x:ray.d.z;
            const float oo=along_x?(sd*ro.z):(sd*ro.x), od=along_x?(sd*ray.d.z):(sd*ray.d.x);
            const float32x4_t den={ad-od,-ad-od,od+ray.d.y,-od+ray.d.y};
            const float32x4_t off={miter_end,miter_end,rail_half_width-rail_outer_bevel+margin,rail_half_width-.0017f+margin};
            const float32x4_t dot_o={ao-oo,-ao-oo,oo+ro.y,-oo+ro.y};
            const float32x4_t num=vsubq_f32(off,dot_o);
            const float32x4_t eps12=vdupq_n_f32(1.e-12f);
            const float32x4_t zero=vdupq_n_f32(0.f);
            const uint32x4_t par=vcltq_f32(vabsq_f32(den),eps12);
            const uint32x4_t par_ok=vandq_u32(par,vcgeq_f32(num,zero));
            if(vmaxvq_u32(vandq_u32(par,vcltq_f32(num,zero)))!=0u) return false;
            const float32x4_t end=vbslq_f32(vcltzq_f32(den),vdupq_n_f32(s.a),vdupq_n_f32(s.b));
            const uint32x4_t no_tighten=vorrq_u32(par_ok,vandq_u32(vmvnq_u32(par),vcgtq_f32(num,vmulq_f32(end,den))));
            if(vminvq_u32(no_tighten)!=0u) return true;
        }
#endif
        return clip_plane<NeedNormal>(s,ro,ray.d,along-out,miter_end) &&
               clip_plane<NeedNormal>(s,ro,ray.d,-along-out,miter_end) &&
               clip_plane<NeedNormal>(s,ro,ray.d,out+up,rail_half_width-rail_outer_bevel+margin) &&
               clip_plane<NeedNormal>(s,ro,ray.d,-out+up,rail_half_width-.0017f+margin);
    }
    Vec anchor=(part.box.a+part.box.b)*.5f;
    anchor=anchor-out*(cushion_width*.5f); anchor.y=cushion_nose_y;
    const Vec ro=ray.o-anchor;
    // Tangents to the nose radius and the cloth ramp to the featherstrip.
    if(!clip_plane<NeedNormal>(s,ro,ray.d,-out+up*.38f,cushion_nose_round*.06977f+margin) ||
       !clip_plane<NeedNormal>(s,ro,ray.d,-out+up*1.18f,cushion_nose_round*.54674f+margin) ||
       !clip_plane<NeedNormal>(s,ro,ray.d,-out-up*.94f,cushion_nose_round*.37244f+margin) ||
       !clip_plane<NeedNormal>(s,ro,ray.d,up-out*cushion_rise,cushion_shoulder+margin)) return false;
    const bool plus_corner=!along_x || anchor.x>0;
    const bool minus_corner=!along_x || anchor.x<0;
    const float tip=(along_x?table_nose_x:table_nose_z)-corner_jaw_setback;
    const float plus_tip=plus_corner?tip:-side_mouth_half;
    const float minus_tip=minus_corner?-tip:side_mouth_half;
    const float center=dot(anchor,along);
    return clip_plane<NeedNormal>(s,ro,ray.d,along-out*(plus_corner?1.28f:.25f),plus_tip-center+margin) &&
           clip_plane<NeedNormal>(s,ro,ray.d,-along-out*(minus_corner?1.28f:.25f),center-minus_tip+margin);
}

// Above the bed the cavity is a cut in the real rail assembly, not a free
// sheet. Reuse the extrusion half-planes for point containment; preserve
// cloth on the cut cushion, and use the inserted liner on the wood backing.
#if !defined(ACG_NO_FAST_HOTPATH)
ACG_HD ACG_NOINLINE inline bool backed_liner(Vec point,Surface& mat,int& shape) {
    const StaticScene& scene=room();
    constexpr float margin=.25f*eps;
#if defined(ACG_PACKED_ROOM)
    if constexpr(host_packed_table4.valid) {
        const PackedTable4& pt=host_packed_table4;
        const float32x4_t m=vdupq_n_f32(margin);
        const float32x4_t px=vdupq_n_f32(point.x), pz=vdupq_n_f32(point.z);
        auto pt_mask4=[&](const float* ax,const float* az,const float* bx,const float* bz) -> uint32x4_t {
            return vandq_u32(
                vandq_u32(vcgeq_f32(px,vsubq_f32(vld1q_f32(ax),m)),vcleq_f32(px,vaddq_f32(vld1q_f32(bx),m))),
                vandq_u32(vcgeq_f32(pz,vsubq_f32(vld1q_f32(az),m)),vcleq_f32(pz,vaddq_f32(vld1q_f32(bz),m))));
        };
        const uint32x4_t b0={1u,2u,4u,8u}, b1={16u,32u,64u,128u};
        uint32_t cm=vaddvq_u32(vorrq_u32(
            vandq_u32(pt_mask4(pt.cush_ax,pt.cush_az,pt.cush_bx,pt.cush_bz),b0),
            vandq_u32(pt_mask4(pt.cush_ax+4,pt.cush_az+4,pt.cush_bx+4,pt.cush_bz+4),b1))) & pt.cushion_mask;
        for(; cm; cm&=cm-1) {
            const Prim& part=scene.p[pt.cushion_idx[__builtin_ctz(cm)]];
            Span unused{};
            if(clip_table_part<false>(unused,{point,{}},part,margin)) {
                mat=CushionCloth;
                shape=part.shape;
                return true;
            }
        }
        uint32_t rm=vaddvq_u32(vandq_u32(pt_mask4(pt.rail_ax,pt.rail_az,pt.rail_bx,pt.rail_bz),b0)) & pt.rail_mask;
        for(; rm; rm&=rm-1) {
            const Prim& part=scene.p[pt.rail_idx[__builtin_ctz(rm)]];
            Span unused{};
            if(clip_table_part<false>(unused,{point,{}},part,margin)) return true;
        }
        return false;
    }
#endif
    bool timber=false;
    for(int i=0;i<scene.size;++i) {
        const Prim& part=scene.p[i];
        const bool cloth=is_cushion(part.shape);
        if(!cloth && !is_rail(part.shape)) continue;
        const Box b=part.box;
        if(point.x<b.a.x-margin || point.x>b.b.x+margin ||
           point.z<b.a.z-margin || point.z>b.b.z+margin) continue;
        Span unused{};
        if(!clip_table_part<false>(unused,{point,{}},part,margin)) continue;
        if(cloth) {
            mat=CushionCloth;
            shape=part.shape;
            return true;
        }
        timber=true;
    }
    return timber;
}
#else
ACG_HD inline bool backed_liner(Vec point,Surface& mat,int& shape) {
    const StaticScene& scene=room();
    constexpr float margin=.25f*eps;
    bool timber=false;
    for(int i=0;i<scene.size;++i) {
        const Prim& part=scene.p[i];
        const bool cloth=is_cushion(part.shape);
        if(!cloth && !is_rail(part.shape)) continue;
        const Box b=part.box;
        if(point.x<b.a.x-margin || point.x>b.b.x+margin ||
           point.z<b.a.z-margin || point.z>b.b.z+margin) continue;
        Span unused{};
        if(!clip_table_part<false>(unused,{point,{}},part,margin)) continue;
        if(cloth) {
            mat=CushionCloth;
            shape=part.shape;
            return true;
        }
        timber=true;
    }
    return timber;
}
#endif

template<bool NeedNormal,bool TieRank=false>
ACG_HD inline
void intersect_well(Box b,ACG_RAY_REF r,Vec inv,float t0,Hit& h,int prim_rank=0,int* best_rank=nullptr) {
    auto beats=[&](float t) -> bool {
        if constexpr(TieRank) return t<h.t || (t==h.t && prim_rank<*best_rank);
        else return t<h.t;
    };
    auto commit=[&](float t,Vec n,Surface mat,int id=-1) {
        record(h,t,n,mat,id);
        if constexpr(TieRank) *best_rank=prim_rank;
    };
#if !defined(ACG_NO_FAST_HOTPATH)
    const BoxCrossings bc=box_crossings(b,r,inv);
    if(bc.exit<bc.entry || bc.exit<=t0 || (TieRank?(bc.entry>h.t):(bc.entry>=h.t))) return;
    const PocketFrame frame=pocket_at((b.a+b.b)*.5f);
    const Vec v=r.o-frame.center;
    float ymin=-1.e9f, ymax=1.e9f;
    if(!ACG_UNLIKELY(!(t0>=0.f && fabsf(r.o.x)<=16.f && fabsf(r.o.y)<=16.f && fabsf(r.o.z)<=16.f &&
                       bc.exit<=32.f && fabsf(r.d.x)<=2.f && fabsf(r.d.z)<=2.f))) {
        const float te=hi(t0,bc.entry), tx=lo(h.t,bc.exit);
        const float out_o=dot(r.o,frame.out), out_d=dot(r.d,frame.out);
        const float oa=out_o+out_d*te, ob=out_o+out_d*tx;
        if((oa<=ob || ob<oa) && hi(oa,ob)<frame.mouth-1.e-4f) return;
        const float ac_o=dot(v,frame.across), ac_d=dot(r.d,frame.across);
        const float aa=ac_o+ac_d*te, ab=ac_o+ac_d*tx;
        constexpr float max_across=bore+1.e-4f;
        if((aa<=ab || ab<aa) && (hi(aa,ab)<-max_across || lo(aa,ab)>max_across)) return;
        const float ya=r.o.y+r.d.y*te, yb=r.o.y+r.d.y*tx;
        if(ya<=yb || yb<ya) {
            ymin=lo(ya,yb)-1.e-4f;
            ymax=hi(ya,yb)+1.e-4f;
        }
    }
    const bool test_below=(ymin<=0.f);
    const bool test_above=(ymax>=0.f);
#else
    const PocketFrame frame=pocket_at((b.a+b.b)*.5f);
    const Vec v=r.o-frame.center;
    constexpr float ymin=-1.e9f, ymax=1.e9f;
    constexpr bool test_below=true, test_above=true;
#endif
    // Only the slate shelf closes the playing-side face. Above the bed
    // the mouth opens between the two cloth-covered cushion facings.
    if(test_below) {
        const float den=dot(r.d,frame.out);
        if(fabsf(den)>1.e-12f) {
            const float t=(frame.mouth+frame.shelf-dot(r.o,frame.out))/den;
            if(t>t0 && beats(t)) {
                const Vec point=r.o+r.d*t;
                if(point.y>=pocket_floor_y && point.y<=0) {
                    const float opening=pocket_opening(point.y);
                    if(pocket_distance2(point,frame)<opening*opening)
                        commit(t,NeedNormal?frame.out:Vec{},Leather);
                }
            }
        }
        const float bottom=(b.a.y-r.o.y)*inv.y;
        if(bottom>t0 && beats(bottom)) {
            const Vec p=v+r.d*bottom;
            if(p.x*p.x+p.z*p.z<=pocket_floor_radius*pocket_floor_radius &&
               dot(r.o+r.d*bottom,frame.out)>=frame.mouth+frame.shelf)
                commit(bottom,NeedNormal?Vec{0,1,0}:Vec{},Ebony);
        }
    }
    // Close the cut at the flared sides where the jaw is narrower than the slot.
    if(test_above) {
        for(int side=-1;side<=1;side+=2) {
            const Vec normal=frame.across*float(side)-frame.out*frame.flare;
            const float d=dot(normal,r.d);
            if(fabsf(d)<1.e-12f) continue;
            const float boundary=frame.half_mouth+dot(frame.center,frame.across)*side-frame.flare*frame.mouth;
            const float t=(boundary-dot(normal,r.o))/d;
            if(t<=t0 || !beats(t)) continue;
            const Vec point=r.o+r.d*t;
            if(point.y<=0 || point.y>rail_top || dot(point,frame.out)<frame.mouth) continue;
            const float opening=pocket_opening(point.y);
            Surface mat=Leather;
            int shape=-1;
            if(pocket_distance_to_slot2(point,frame)<=opening*opening && backed_liner(point,mat,shape))
                commit(t,NeedNormal?unit(-normal):Vec{},mat,shape);
        }
    }
    // The two upper stages extend the straight slot into the curved back.
    // Below the bed only the closed, stepped taper remains.
    const int part_start=test_below?0:2;
    const int part_end=test_above?4:2;
    for(int part=part_start;part<part_end;++part) {
        const float y0=part==3?pocket_seam:(part==2?0.f:(part==1?pocket_neck_y:pocket_floor_y));
        const float y1=part==3?pocket_mouth_y:(part==2?pocket_seam:(part==1?0.f:pocket_neck_y));
        if(ymax<y0 || ymin>y1) continue;
        const float k=part==3?pocket_slope:(part?pocket_upper_slope:pocket_lower_slope);
        const float section_radius=pocket_opening(y0),r0=section_radius+k*(r.o.y-y0),rd=k*r.d.y;
        const Vec shear=part>=2?frame.out*pocket_tilt:Vec{};
        const Vec o=v+shear*r.o.y,d=r.d+shear*r.d.y;
        if(part>=2) for(int side=-1;side<=1;side+=2) {
            const Vec n=frame.across*float(side);
            const float den=dot(n,r.d)-rd;
            if(fabsf(den)<1.e-12f) continue;
            const float t=(r0-dot(n,v))/den;
            if(t<=t0 || !beats(t)) continue;
            const Vec point=r.o+r.d*t,local=o+d*t;
            const float depth=dot(point,frame.out)-frame.mouth;
            if(point.y<=0 || point.y<y0 || point.y>y1 || depth<0 || dot(local,frame.out)>0 ||
               fabsf(dot(local,frame.across))>frame.half_mouth+frame.flare*depth) continue;
            Surface mat=Leather;
            int shape=-1;
            if(backed_liner(point,mat,shape)) commit(t,NeedNormal?unit(Vec{-n.x,k,-n.z}):Vec{},mat,shape);
        }
        const float a=d.x*d.x+d.z*d.z-rd*rd;
        const float beta=o.x*d.x+o.z*d.z-r0*rd;
        const float cc=o.x*o.x+o.z*o.z-r0*r0;
        const float det=beta*beta-a*cc;
        if(det<0) continue;
        const float q=-beta-copysignf(sqrtf(det),beta);
        const bool linear=fabsf(a)<1.e-9f;
        for(int j=0;j<2;++j) {
            if((linear && (j || fabsf(beta)<1.e-9f)) || (j && q==0)) continue;
            const float t=linear?-cc/(2*beta):(j?cc/q:q/a);
            if(t<=t0 || !beats(t)) continue;
            const float y=r.o.y+r.d.y*t;
            if(y<y0 || y>y1) continue;
            const Vec point=r.o+r.d*t;
            const float depth=dot(point,frame.out)-frame.mouth;
            if(depth<(y<=0?frame.shelf:0.f)) continue;
            const Vec local=o+d*t;
            Surface mat=Leather;
            int shape=-1;
            if(y>0 && (dot(local,frame.out)<0 || fabsf(dot(local,frame.across))>frame.half_mouth+frame.flare*depth ||
                       !backed_liner(point,mat,shape))) continue;
            if constexpr(NeedNormal) {
                const Vec inward={-local.x,k*(section_radius+k*(y-y0))-dot(local,shear),-local.z};
                commit(t,unit(inward),mat,shape);
            } else {
                commit(t,{},mat,shape);
            }
        }
    }
}

template<bool NeedNormal=true,bool TieRank=false>
ACG_HD inline void intersect_rail_or_cushion(const Prim &p,ACG_RAY_REF r,Vec inv,float t0,Hit &h,
                                             int rank=0,int* best_rank=nullptr) {
    const BoxCrossings crossings=box_crossings(p.box,r,inv);
    if constexpr(TieRank) {
        if(crossings.exit<crossings.entry || crossings.exit<=t0 || crossings.entry>h.t) return;
    } else {
        if(span_rejected(crossings,t0,h.t)) return;
    }
    Span s={crossings.entry,crossings.exit,{},{}};
    if constexpr(NeedNormal) {
        s.na=box_face<false>(crossings.near,inv);
        s.nb=box_face<true>(crossings.far,inv);
    }
    if(!clip_table_part<NeedNormal>(s,r,p)) return;
    for(int k=0;k<2;++k) {
        const float t=k?s.b:s.a;
        if constexpr(TieRank) {
            if(t<=t0 || t>h.t || (t==h.t && rank>=*best_rank)) continue;
        } else {
            if(t<=t0 || t>=h.t) continue;
        }
        if(pocket_cutout(r.o+r.d*t)) continue;
        record(h,t,NeedNormal?unit(k?s.nb:s.na):Vec{},p.mat,p.shape);
        if constexpr(TieRank) *best_rank=rank;
        break;
    }
}

#if !defined(ACG_NO_FAST_HOTPATH)
template<bool NeedNormal>
ACG_HD ACG_NOINLINE void intersect_bored_block_pocket(const Prim& p,const Ray& r,Vec inv,float t0,Hit& h) {
    const Box b=p.box;
    const BoxCrossings crossings=box_crossings(b,r,inv);
    for(int k=0;k<2;++k) {
        const float t=k?crossings.exit:crossings.entry; if(t<=t0 || t>=h.t) continue;
        Vec point=r.o+r.d*t;
        point.y=lo(point.y,b.b.y);
        if(pocket_cutout(point)) continue;
        const Vec n=NeedNormal?(k?box_face<true>(crossings.far,inv):box_face<false>(crossings.near,inv)):Vec{};
        record(h,t,n,p.mat,p.shape);
        break;
    }
}
#endif

template<bool NeedNormal=true>
ACG_HD inline void intersect_bored_block(const Prim &p,ACG_RAY_REF r,Vec inv,float t0,Hit &h) {
    const Box b=p.box;
    const BoxCrossings crossings=box_crossings(b,r,inv);
    if(span_rejected(crossings,t0,h.t)) return;
#if !defined(ACG_NO_FAST_HOTPATH)
    auto far_from_pocket=[](Vec point) -> bool {
        const float x=fabsf(point.x), z=fabsf(point.z);
        const bool corner=x>pocket_x*.5f;
        return fabsf(x-(corner?pocket_x:0.f))>pocket_bound ||
               fabsf(z-(corner?pocket_z:side_pocket_z))>pocket_bound;
    };
    const float t_in=crossings.entry;
    if(t_in>t0 && t_in<h.t) {
        Vec point=r.o+r.d*t_in;
        point.y=lo(point.y,b.b.y);
        if(ACG_UNLIKELY(!far_from_pocket(point))) {
            intersect_bored_block_pocket<NeedNormal>(p,r,inv,t0,h);
            return;
        }
        record(h,t_in,NeedNormal?box_face<false>(crossings.near,inv):Vec{},p.mat,p.shape);
        return;
    }
    const float t_out=crossings.exit;
    if(t_out>t0 && t_out<h.t) {
        Vec point=r.o+r.d*t_out;
        point.y=lo(point.y,b.b.y);
        if(ACG_UNLIKELY(!far_from_pocket(point))) {
            intersect_bored_block_pocket<NeedNormal>(p,r,inv,t0,h);
            return;
        }
        record(h,t_out,NeedNormal?box_face<true>(crossings.far,inv):Vec{},p.mat,p.shape);
    }
#else
    for(int k=0;k<2;++k) {
        const float t=k?crossings.exit:crossings.entry; if(t<=t0 || t>=h.t) continue;
        Vec point=r.o+r.d*t;
        point.y=lo(point.y,b.b.y);
        if(pocket_cutout(point)) continue;
        const Vec n=NeedNormal?(k?box_face<true>(crossings.far,inv):box_face<false>(crossings.near,inv)):Vec{};
        record(h,t,n,p.mat,p.shape);
        break;
    }
#endif
}

template<bool NeedNormal=true>
ACG_HD inline void primitive(const Prim &p,Ray r,Vec inv,float t0,Hit &h) {
    const Box b=p.box;
    if(p.shape==Screen) {
        if(fabsf(r.d.z)<1.e-12f) return;
        float t=(b.b.z-r.o.z)*inv.z;
        if(t>t0 && t<h.t) {
            Vec v=r.o+r.d*t;
            if(v.x>=b.a.x && v.x<=b.b.x && v.y>=b.a.y && v.y<=b.b.y)
                record(h,t,NeedNormal?Vec{0,0,1}:Vec{},Grille);
        }
        return;
    }
#ifdef ACG_PACKED_ROOM
    const BoxCrossings crossings=box_crossings(b,r,inv);
    if(span_rejected(crossings,t0,h.t)) return;
#else
    Span s;
    if(!box_span(b,r,inv,t0,h.t,s)) return;
#endif
    if(p.shape==Well) {
        intersect_well<NeedNormal>(b,r,inv,t0,h);
        return;
    }
#ifdef ACG_PACKED_ROOM
    Span s={crossings.entry,crossings.exit,{},{}};
#endif
    const bool cushion=is_cushion(p.shape),rail=is_rail(p.shape);
    if(cushion || rail) {
#ifdef ACG_PACKED_ROOM
        if constexpr(NeedNormal) {
            s.na=box_face<false>(crossings.near,inv);
            s.nb=box_face<true>(crossings.far,inv);
        }
#endif
        if(!clip_table_part<NeedNormal>(s,r,p)) return;
    }
    for(int k=0;k<2;++k) {
        float t=k?s.b:s.a; if(t<=t0 || t>=h.t) continue;
        if(p.shape==BoredBlock || cushion || rail) {
            Vec point=r.o+r.d*t;
            // Reconstructing a top hit may round into the upper mouth.
            if(p.shape==BoredBlock) point.y=lo(point.y,b.b.y);
            if(pocket_cutout(point)) continue;
        }
#ifdef ACG_PACKED_ROOM
        const Vec n=NeedNormal?((cushion||rail)?unit(k?s.nb:s.na):
            (k?box_face<true>(crossings.far,inv):box_face<false>(crossings.near,inv))):Vec{};
        record(h,t,n,p.mat,p.shape);
        break;
#else
        const Vec n=k?s.nb:s.na;
        record(h,t,NeedNormal?((cushion||rail)?unit(n):n):Vec{},p.mat,p.shape);
        break;
#endif
    }
}

#ifndef ACG_LIGHT_HALF_WIDTH
#define ACG_LIGHT_HALF_WIDTH .30f
#endif
constexpr float light_y=1.37f,light_z=-.52f,light_hx=.79f,light_hz=ACG_LIGHT_HALF_WIDTH;
constexpr float camera_height=light_y-.12f;
constexpr Vec point_light_position={-.73f,1.54f,-.46f};

// The central column between y=0 and the given height contains just the slate.
// Its Z margin from either pocket row exceeds the largest pocket opening.
constexpr bool clear_slate_column(float height) {
    if(!(table_clear_z+pocket_bound+eps<lo(pocket_z,side_pocket_z))) return false;
    bool have_slate=false;
    for(int i=0;i<host_room.size;++i) {
        const Prim& p=host_room.p[i];
        const Box b=p.box;
        if(b.b.y< -eps || b.a.y>height ||
           b.b.x< -table_clear_x || b.a.x>table_clear_x ||
           b.b.z< -table_clear_z || b.a.z>table_clear_z) continue;
        if(have_slate || p.shape!=BoredBlock || p.mat!=Felt || p.side==2 ||
           b.a.y>=0 || b.b.y!=0 || b.a.x>=-table_clear_x || b.b.x<=table_clear_x ||
           b.a.z>=-table_clear_z || b.b.z<=table_clear_z) return false;
        have_slate=true;
    }
    return have_slate;
}
static constexpr bool overhead_slate_clear=clear_slate_column(camera_height);
static constexpr bool downward_table_center_clear=table_center_clear && clear_slate_column(pocket_top);
constexpr float primary_slate_height=camera_height+.01f;
constexpr bool primary_slate_clear=primary_slate_height<light_y && clear_slate_column(primary_slate_height);
static_assert(light_hz>0,"Emitter half width must be positive");

// Compile-time certification for the extended clear-slate cross (Rect 0 + Rect 1 + Rect 2)
// under downward stage-2 camera rays staying strictly in front of the floating screen.
constexpr float primary_slate_screen_clear_z=
    host_room_decomp.has_screen ? (host_room_decomp.screen.box.b.z+.001f) : room_min_z;
constexpr bool certify_primary_slate_cross() {
    if(!room_decomp_valid || !table_cross_clear || !(primary_slate_height<light_y)) return false;
    if(!(clear_cross_z0+pocket_bound+eps<lo(pocket_z,side_pocket_z))) return false;
    if(!(clear_cross_side_x>pocket_bound+eps && clear_cross_corner_x+pocket_bound+eps<pocket_x)) return false;
    if(host_room_decomp.has_screen && !(primary_slate_screen_clear_z < -clear_cross_z1)) return false;
    bool have_slate=false;
    for(int i=0;i<host_room.size;++i) {
        const Prim& p=host_room.p[i];
        const Box b=p.box;
        if(p.shape==Block && outside_room(b)) continue;
        if(p.shape==Screen) continue;
        if(b.b.y>pocket_top) return false;
        if(p.shape==BoredBlock) {
            if(have_slate || p.mat!=Felt || p.side==2 || !(b.a.y<0.f) || b.b.y!=0.f) return false;
            const float cross_max_x=hi(clear_cross_x0,clear_cross_corner_x);
            if(!(b.a.x<-cross_max_x && b.b.x>cross_max_x &&
                 b.a.z<-clear_cross_z1 && b.b.z>clear_cross_z1)) return false;
            have_slate=true;
        }
    }
    return have_slate;
}
static constexpr bool primary_slate_cross_clear=certify_primary_slate_cross();

// Compile-time certification for analytic downward hits on the 4 flat Timber rail top strips (y == rail_top).
// All bounds are inset by >= 1 mm from rail bevels, corner miters, cushions, and pocket bounds.
constexpr float timber_top_margin=.001f;
constexpr float timber_rx_z0=hi(table_nose_z+cushion_width,rail_z-(rail_half_width-.0017f))+timber_top_margin;
constexpr float timber_rx_z1=rail_z+(rail_half_width-rail_outer_bevel)-timber_top_margin;
constexpr float timber_rz_x0=hi(table_nose_x+cushion_width,rail_x-(rail_half_width-.0017f))+timber_top_margin;
constexpr float timber_rz_x1=rail_x+(rail_half_width-rail_outer_bevel)-timber_top_margin;
constexpr float timber_side_px=pocket_bound+timber_top_margin;
constexpr float timber_side_pz=side_pocket_z+pocket_bound+timber_top_margin;
constexpr float timber_corner_px0=pocket_x-pocket_bound-timber_top_margin;
constexpr float timber_corner_px1=pocket_x+pocket_bound+timber_top_margin;
constexpr float timber_corner_pz0=pocket_z-pocket_bound-timber_top_margin;
constexpr float timber_corner_pz1=pocket_z+pocket_bound+timber_top_margin;
constexpr float timber_miter_rx_max=(rail_x-rail_z)-timber_top_margin;
constexpr float timber_miter_rz_min=(rail_x-rail_z)+timber_top_margin;

constexpr bool certify_timber_top() {
    if(!room_decomp_valid) return false;
    if(!(timber_rx_z0<timber_rx_z1 && timber_rz_x0<timber_rz_x1)) return false;
    if(!(timber_side_px<timber_corner_px0 && timber_corner_pz1<timber_rx_z1 && timber_side_pz<timber_rx_z1))
        return false;
    if(!(timber_corner_px1<timber_rz_x1 && timber_miter_rx_max+timber_rx_z1<rail_x+rail_half_width-timber_top_margin))
        return false;
    if(!(timber_rz_x1-timber_miter_rz_min<rail_z+rail_half_width-timber_top_margin)) return false;
    // Prove RailX main/side regions stay strictly on the RailX side of the 45-degree corner miter
    // and RailZ main region stays strictly on the RailZ side of the corner miter.
    if(!(timber_corner_px0-timber_rx_z0<timber_miter_rx_max &&
         timber_rz_x0-timber_corner_pz0>timber_miter_rz_min)) return false;
    int rx_mask=0, rz_mask=0;
    constexpr float pad=.0005f;
    // Check that box b in quadrant-reflected coordinates does not overlap any certified Timber strip.
    auto box_overlaps_rect=[](Box b,float x0,float x1,float z0,float z1) -> bool {
        return (b.a.x<x1+pad && b.b.x>x0-pad && b.a.z<z1+pad && b.b.z>z0-pad) ||
               (b.a.x<-x0+pad && b.b.x>-x1-pad && b.a.z<z1+pad && b.b.z>z0-pad) ||
               (b.a.x<x1+pad && b.b.x>x0-pad && b.a.z<-z0+pad && b.b.z>-z1-pad) ||
               (b.a.x<-x0+pad && b.b.x>-x1-pad && b.a.z<-z0+pad && b.b.z>-z1-pad);
    };
    for(int i=0;i<host_room.size;++i) {
        const Prim& p=host_room.p[i];
        const Box b=p.box;
        if(p.shape==Block && outside_room(b)) continue;
        if(p.shape==Screen) continue;
        if(b.b.y>rail_top) return false;
        if(p.shape==RailX) {
            if(p.mat!=Timber || b.b.y!=rail_top || !(b.a.y<rail_top)) return false;
            if(p.side==1) {
                if(!(b.a.x<=-(rail_x+rail_half_width) && b.b.x>=rail_x+rail_half_width &&
                     b.a.z<timber_rx_z0 && b.b.z>timber_rx_z1)) return false;
                rx_mask|=2;
            } else if(p.side==-1) {
                if(!(b.a.x<=-(rail_x+rail_half_width) && b.b.x>=rail_x+rail_half_width &&
                     b.a.z<-timber_rx_z1 && b.b.z>-timber_rx_z0)) return false;
                rx_mask|=1;
            } else return false;
        } else if(p.shape==RailZ) {
            if(p.mat!=Timber || b.b.y!=rail_top || !(b.a.y<rail_top)) return false;
            if(p.side==1) {
                if(!(b.a.z<=-(rail_z+rail_half_width) && b.b.z>=rail_z+rail_half_width &&
                     b.a.x<timber_rz_x0 && b.b.x>timber_rz_x1)) return false;
                rz_mask|=2;
            } else if(p.side==-1) {
                if(!(b.a.z<=-(rail_z+rail_half_width) && b.b.z>=rail_z+rail_half_width &&
                     b.a.x<-timber_rz_x1 && b.b.x>-timber_rz_x0)) return false;
                rz_mask|=1;
            } else return false;
        } else {
            // Non-rail table primitive must not overlap any certified flat-top strip at y == rail_top.
            if(b.b.y<rail_top-pad) continue;
            if(box_overlaps_rect(b,timber_side_px,timber_corner_px0,timber_rx_z0,timber_rx_z1) ||
               box_overlaps_rect(b,0.f,timber_side_px,timber_side_pz,timber_rx_z1) ||
               box_overlaps_rect(b,timber_corner_px0,timber_miter_rx_max+timber_rx_z1,timber_corner_pz1,timber_rx_z1) ||
               box_overlaps_rect(b,timber_rz_x0,timber_rz_x1,0.f,timber_corner_pz0) ||
               box_overlaps_rect(b,timber_corner_px1,timber_rz_x1,timber_corner_pz0,timber_rz_x1-timber_miter_rz_min))
                return false;
        }
    }
    return rx_mask==3 && rz_mask==3;
}
static constexpr bool timber_top_cert_valid=certify_timber_top();
static_assert(pocket_top==rail_top &&
              (!room_decomp_valid || !room_has_table || host_room_decomp.table_box.b.y<=pocket_top),
              "All static table geometry must stay at or below pocket_top == rail_top");

// Analytic downward hit on the 4 flat Timber rail tops (y == rail_top) with bit-for-bit identical
// t = (rail_top - origin.y) * inverse.y, normal {0,1,0}, mat=Timber, and id=RailX|RailZ.
ACG_HD ACG_ALWAYS_INLINE bool downward_hits_clear_timber_top(Vec origin,Vec dir,Vec inverse,float t0,float limit,
                                                             float& t_rail,int& rail_shape) {
    if constexpr(!timber_top_cert_valid) return false;
    if(!(origin.y>rail_top && dir.y<-1.e-4f)) return false;
    const float tr=(rail_top-origin.y)*inverse.y;
    if(!(tr>t0 && tr<limit && tr<1.e4f)) return false;
    const float ax=fabsf(origin.x+dir.x*tr);
    const float az=fabsf(origin.z+dir.z*tr);
    if(az>timber_rx_z0 && az<timber_rx_z1) {
        if((ax>timber_side_px && ax<timber_corner_px0) ||
           (az>timber_side_pz && ax<=timber_side_px) ||
           (az>timber_corner_pz1 && ax>=timber_corner_px0 && ax-az<timber_miter_rx_max)) {
            t_rail=tr;
            rail_shape=RailX;
            return true;
        }
        return false;
    }
    if(ax>timber_rz_x0 && ax<timber_rz_x1) {
        if(az<timber_corner_pz0 ||
           (ax>timber_corner_px1 && az>=timber_corner_pz0 && ax-az>timber_miter_rz_min)) {
            t_rail=tr;
            rail_shape=RailZ;
            return true;
        }
    }
    return false;
}

// Compile-time check that the entire area emitter stays strictly inside the room shell.
static constexpr bool timber_lamp_inside_room=
    (-light_hx>room_min_x+.001f) && (light_hx<room_max_x-.001f) &&
    (light_y>room_min_y+.001f) && (light_y<room_max_y-.001f) &&
    (light_z-light_hz>room_min_z+.001f) && (light_z+light_hz<room_max_z-.001f);

// Conservative NaN-safe pyramid-vs-AABB overlap test from org to the overhead rectangular lamp
// [-light_hx, light_hx] x {light_y} x [light_z - light_hz, light_z + light_hz].
// Returns true if ANY segment from org to the lamp may intersect `box` (padded by `pad`).
ACG_HD inline bool timber_beam_may_overlap_box(Vec org,float h,float inv_h,Box box,float pad) {
    if(!(box.a.x<=box.b.x && box.a.y<=box.b.y && box.a.z<=box.b.z)) return true;
    const float y0=hi(0.f,(box.a.y-pad)-org.y);
    const float y1=lo(h,(box.b.y+pad)-org.y);
    if(y0>y1) return false;
    const float t0=lo(y0*inv_h,1.f), t1=lo(y1*inv_h,1.f);
    constexpr float lx0=-light_hx, lx1=light_hx;
    constexpr float lz0=light_z-light_hz, lz1=light_z+light_hz;
    const float xlo=lo((1.f-t0)*org.x+t0*lx0,(1.f-t1)*org.x+t1*lx0);
    const float xhi=hi((1.f-t0)*org.x+t0*lx1,(1.f-t1)*org.x+t1*lx1);
    if(xlo>box.b.x+pad || xhi<box.a.x-pad) return false;
    const float zlo=lo((1.f-t0)*org.z+t0*lz0,(1.f-t1)*org.z+t1*lz0);
    const float zhi=hi((1.f-t0)*org.z+t0*lz1,(1.f-t1)*org.z+t1*lz1);
    if(zlo>box.b.z+pad || zhi<box.a.z-pad) return false;
    return true;
}

// Exact conservative lamp-visibility classification for upward area-lamp shadow rays starting from
// a flat Timber rail top (y == rail_top). Compile-time certify_timber_top() + analyze_room()
// prove every non-Screen interior table primitive satisfies box.b.y <= hi(rail_top, pocket_top),
// so only the floating Screen (stage != 0) and balls extending above org.y can occlude the lamp.
struct TimberScreenAvoid { float x_lo, x_hi, z_lo, z_hi; bool valid; };
constexpr TimberScreenAvoid make_timber_screen_avoid() {
    if constexpr(!timber_top_cert_valid || !room_decomp_valid || !timber_lamp_inside_room || !room_has_screen)
        return {0.f, 0.f, 0.f, 0.f, false};
    constexpr float org_y = rail_top + eps;
    constexpr float h = light_y - org_y;
    constexpr float inv_h = 1.f / h;
    constexpr float pad = 8.f * eps;
    constexpr Box sb = host_room_decomp.screen.box;
    if(!(sb.a.x<=sb.b.x && sb.a.y<=sb.b.y && sb.a.z<=sb.b.z))
        return {0.f, 0.f, 0.f, 0.f, false};
    constexpr float y0 = hi(0.f, (sb.a.y - pad) - org_y);
    constexpr float y1 = lo(h, (sb.b.y + pad) - org_y);
    if(y0 > y1) return {1.f, -1.f, 1.f, -1.f, true};
    constexpr float t0 = lo(y0 * inv_h, 1.f), t1 = lo(y1 * inv_h, 1.f);
    if(t1 >= 0.95f) return {0.f, 0.f, 0.f, 0.f, false};
    constexpr float lx0 = -light_hx, lx1 = light_hx;
    constexpr float lz0 = light_z - light_hz, lz1 = light_z + light_hz;
    constexpr float margin = 2.e-3f;
    constexpr float x_lo = lo((sb.a.x - pad - t0 * lx1) / (1.f - t0),
                              (sb.a.x - pad - t1 * lx1) / (1.f - t1)) - margin;
    constexpr float x_hi = hi((sb.b.x + pad - t0 * lx0) / (1.f - t0),
                              (sb.b.x + pad - t1 * lx0) / (1.f - t1)) + margin;
    constexpr float z_lo = lo((sb.a.z - pad - t0 * lz1) / (1.f - t0),
                              (sb.a.z - pad - t1 * lz1) / (1.f - t1)) - margin;
    constexpr float z_hi = hi((sb.b.z + pad - t0 * lz0) / (1.f - t0),
                              (sb.b.z + pad - t1 * lz0) / (1.f - t1)) + margin;
    return {x_lo, x_hi, z_lo, z_hi, true};
}
static constexpr TimberScreenAvoid k_timber_screen_avoid = make_timber_screen_avoid();
static constexpr bool  k_timber_screen_valid = k_timber_screen_avoid.valid;
static constexpr float k_timber_screen_x_lo  = k_timber_screen_avoid.x_lo;
static constexpr float k_timber_screen_x_hi  = k_timber_screen_avoid.x_hi;
static constexpr float k_timber_screen_z_lo  = k_timber_screen_avoid.z_lo;
static constexpr float k_timber_screen_z_hi  = k_timber_screen_avoid.z_hi;

// Axis-aligned bounding box of physical cylindrical edge lamp i in {0..3}.
ACG_HD constexpr Box edge_lamp_box(int i) {
    const bool along_z = (i < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    const float ca = along_z ? ((i == 0) ? rail_x : -rail_x)
                             : ((i == 2) ? rail_z : -rail_z);
    if (along_z) {
        return {{ca - edge_lamp_r, edge_light_y - edge_lamp_r, -hl},
                {ca + edge_lamp_r, edge_light_y + edge_lamp_r,  hl}};
    }
    return {{-hl, edge_light_y - edge_lamp_r, ca - edge_lamp_r},
            { hl, edge_light_y + edge_lamp_r, ca + edge_lamp_r}};
}

// Returns:
//   0 = general/blocked (outside certified flat bounds or a ball may overlap the lamp frustum),
//   1 = fully unoccluded (vis == 1.f guaranteed for every point on the area lamp),
//   2 = ScreenOnly (clears all balls and all non-Screen static geometry; only the floating Screen
//       at stage != 0 overlaps the lamp frustum, so vis == visibility_screen_only(...) exactly).
ACG_HD ACG_NOINLINE inline int timber_top_lamp_status_slow(Vec p,Vec org,const Balls& balls,int stage) {
    if constexpr(!timber_top_cert_valid || !room_decomp_valid || !timber_lamp_inside_room)
        return 0;
    constexpr float static_max_y=hi(rail_top,pocket_top);
    const float h=light_y-org.y;
    if(!(p.y<light_y && org.y>static_max_y && h>4.f*eps && inside_room_point_inset(org,.001f)))
        return 0;
    const float inv_h=1.f/h;
    constexpr float pad=8.f*eps;
    if constexpr(phys_edge_lights_enabled) {
        if(stage==2) {
            for(int e=0;e<4;++e) {
                if(timber_beam_may_overlap_box(org,h,inv_h,edge_lamp_box(e),pad)) return 0;
            }
        }
    }
    bool screen_overlap=false;
    if constexpr(room_has_screen) {
        if(stage!=0) {
            const Box sb=room_decomposition().screen.box;
            screen_overlap=timber_beam_may_overlap_box(org,h,inv_h,sb,pad);
        }
    }
    if(!(balls.box.b.y<=org.y-pad)) {
        if(timber_beam_may_overlap_box(org,h,inv_h,balls.box,pad)) {
            for(int i=0;i<16;++i) {
                const float r_i=ball_surface_radius(i,stage);
                const Vec c=balls.c[i];
                if(!(c.y+r_i<=org.y-pad)) {
                    const Box bb={{c.x-r_i,c.y-r_i,c.z-r_i},{c.x+r_i,c.y+r_i,c.z+r_i}};
                    if(timber_beam_may_overlap_box(org,h,inv_h,bb,pad))
                        return 0;
                }
            }
        }
    }
    return screen_overlap?2:1;
}

ACG_HD inline int timber_top_lamp_status(Vec p,Vec org,const Balls& balls,int stage) {
    if constexpr(!timber_top_cert_valid || !room_decomp_valid || !timber_lamp_inside_room)
        return 0;
    constexpr float kOrgY=rail_top+eps;
    constexpr float static_max_y=hi(rail_top,pocket_top);
    if constexpr(kOrgY>static_max_y && (light_y-kOrgY)>4.f*eps) {
        if(org.y>static_max_y && fabsf(org.y-kOrgY)<=1.e-4f && p.y<light_y && inside_room_point_inset(org,.001f)) {
            const bool scr_clear=(!room_has_screen) || (stage==0) ||
                (k_timber_screen_valid &&
                 (org.x<k_timber_screen_x_lo || org.x>k_timber_screen_x_hi ||
                  org.z<k_timber_screen_z_lo || org.z>k_timber_screen_z_hi));
            if(scr_clear &&
               balls.box.a.x<=balls.box.b.x && balls.box.a.y<=balls.box.b.y && balls.box.a.z<=balls.box.b.z &&
               balls.box.b.y<=2.f*radius+.001f && fabsf(org.x)<=1.7f && fabsf(org.z)<=1.0f) {
                if constexpr(phys_edge_lights_enabled) {
                    if(stage==2) {
                        // Near rail midpoints, defer to exact frustum check against the 4 physical edge lamps.
                        if((fabsf(org.x)>rail_x-rail_half_width-.05f && fabsf(org.z)<edge_line_half_z+.25f) ||
                           (fabsf(org.z)>rail_z-rail_half_width-.05f && fabsf(org.x)<edge_line_half_x+.25f))
                            return timber_top_lamp_status_slow(p,org,balls,stage);
                    }
                }
                constexpr float kMaxBallShiftY = (2.f*radius+.001f+8.f*eps)-rail_top;
                constexpr float kMaxT1 = kMaxBallShiftY>0.f ? (kMaxBallShiftY/(light_y-rail_top-1.e-4f)) : 0.f;
                constexpr float kAbsLightZ = light_z<0.f ? -light_z : light_z;
                constexpr float kMaxSpan = hi(1.7f+light_hx, 1.0f+kAbsLightZ+light_hz);
                constexpr float kBallClearPad = hi(.032f, kMaxT1*kMaxSpan+16.f*eps+.002f);
                if(org.x>balls.box.b.x+kBallClearPad || org.x<balls.box.a.x-kBallClearPad ||
                   org.z>balls.box.b.z+kBallClearPad || org.z<balls.box.a.z-kBallClearPad)
                    return 1;
            }
        }
    }
    return timber_top_lamp_status_slow(p,org,balls,stage);
}

ACG_HD inline bool timber_top_lamp_unoccluded(Vec p,Vec org,const Balls& balls,int stage) {
    return timber_top_lamp_status(p,org,balls,stage)==1;
}

// Compile-time certification for unoccluded overhead area-lamp visibility on CushionCloth faces.
// Proves every non-Screen interior table primitive lies at or below rail_top == pocket_top,
// BoredBlock (slate) lies at or below y == 0, all 4 Rails stay outside |x|<rail_inner_x / |z|<rail_inner_z,
// all 6 Wells stay inside |x|<=pocket_bound (side) or outside |x|<pocket_x-pocket_bound (corner) and
// |z|>=pocket_z-pocket_bound, and each CushionX/CushionZ quadrant holds at most one convex Cushion prim.
constexpr float cush_rail_inner_x=rail_x-rail_half_width;
constexpr float cush_rail_inner_z=rail_z-rail_half_width;
constexpr float cush_x_x0=pocket_bound;
constexpr float cush_x_x1=pocket_x-pocket_bound;
constexpr float cush_z_z1=pocket_z-pocket_bound;

constexpr bool certify_cushion_lamp() {
    if(!room_decomp_valid || !timber_lamp_inside_room || pocket_top!=rail_top) return false;
    if(!(cush_x_x0>0.f && cush_x_x0<cush_x_x1 && cush_x_x1<table_nose_x && table_nose_x<cush_rail_inner_x))
        return false;
    if(!(cush_z_z1>0.f && cush_z_z1<table_nose_z && table_nose_z<cush_rail_inner_z))
        return false;
    int cx_mask=0, cz_mask=0;
    for(int i=0;i<host_room.size;++i) {
        const Prim& p=host_room.p[i];
        const Box b=p.box;
        if(p.shape==Block && outside_room(b)) continue;
        if(p.shape==Screen) continue;
        if(b.b.y>rail_top) return false;
        if(p.shape==BoredBlock) {
            if(p.mat==CushionCloth || b.b.y>0.f) return false;
        } else if(p.shape==RailX) {
            if(p.mat==CushionCloth || !(b.b.z<=-cush_rail_inner_z || b.a.z>=cush_rail_inner_z)) return false;
        } else if(p.shape==RailZ) {
            if(p.mat==CushionCloth || !(b.b.x<=-cush_rail_inner_x || b.a.x>=cush_rail_inner_x)) return false;
        } else if(p.shape==Well) {
            if(p.mat==CushionCloth) return false;
            const bool side_ok=(b.a.x>=-cush_x_x0 && b.b.x<=cush_x_x0) &&
                               (b.b.z<=-cush_z_z1 || b.a.z>=cush_z_z1);
            const bool corner_ok=(b.b.x<=-cush_x_x1 || b.a.x>=cush_x_x1) &&
                                 (b.b.z<=-cush_z_z1 || b.a.z>=cush_z_z1);
            if(!side_ok && !corner_ok) return false;
        } else if(p.shape==CushionX) {
            if(p.mat!=CushionCloth || b.b.y!=rail_top || !(b.a.y>=0.f)) return false;
            const int sbit=(p.side==1)?2:(p.side==-1?0:-1);
            if(sbit<0) return false;
            if(p.side==1?!(b.a.z>=table_nose_z):!(b.b.z<=-table_nose_z)) return false;
            int hbit=-1;
            if(b.b.x<cush_x_x0 && b.a.x<=-cush_x_x1) hbit=0;
            else if(b.a.x>-cush_x_x0 && b.b.x>=cush_x_x1) hbit=1;
            else return false;
            const int bit=1<<(sbit|hbit);
            if(cx_mask&bit) return false;
            cx_mask|=bit;
        } else if(p.shape==CushionZ) {
            if(p.mat!=CushionCloth || b.b.y!=rail_top || !(b.a.y>=0.f)) return false;
            const int bit=(p.side==1)?2:(p.side==-1?1:0);
            if(bit==0) return false;
            if(p.side==1?!(b.a.x>=table_nose_x):!(b.b.x<=-table_nose_x)) return false;
            if(cz_mask&bit) return false;
            cz_mask|=bit;
        } else {
            return false;
        }
    }
    return cx_mask==15 && cz_mask==3;
}
static constexpr bool cushion_lamp_cert_valid=certify_cushion_lamp();

// Exact conservative NaN-safe oracle certifying vis == 1.f to every point on the overhead area lamp
// from a front-facing CushionCloth hit point `p` with `org = p + geometric * eps`.
ACG_HD inline bool cushion_lamp_unoccluded(Vec p,Vec org,Vec geometric,const Hit& hit,const Balls& balls,int stage) {
    if constexpr(!cushion_lamp_cert_valid) return false;
    if(hit.mat!=CushionCloth || (hit.id!=CushionX && hit.id!=CushionZ)) return false;
    if(!(dot(hit.normal,geometric)>0.999f)) return false;
    const float h=light_y-org.y;
    if(!(p.y<light_y && org.y>0.001f && h>4.f*eps && inside_room_point_inset(org,.001f)))
        return false;
    constexpr float lx0=-light_hx, lx1=light_hx;
    constexpr float lz0=light_z-light_hz, lz1=light_z+light_hz;
    // Convexity self-occlusion guard: every lamp corner must lie strictly on the +geometric exterior side.
    const float min_dot=(geometric.x>=0.f?lx0:lx1)*geometric.x
                       +light_y*geometric.y
                       +(geometric.z>=0.f?lz0:lz1)*geometric.z
                       -dot(org,geometric);
    if(!(min_dot>0.02f)) return false;
    const float inv_h=1.f/h;
    constexpr float pad=8.f*eps;
    constexpr float static_max_y=hi(rail_top,pocket_top);
    if(org.y<=static_max_y) {
        const float y1=lo(h,(static_max_y+pad)-org.y);
        const float t1=lo(hi(0.f,y1)*inv_h,1.f);
        const float xlo=lo(org.x,(1.f-t1)*org.x+t1*lx0)-pad;
        const float xhi=hi(org.x,(1.f-t1)*org.x+t1*lx1)+pad;
        const float zlo=lo(org.z,(1.f-t1)*org.z+t1*lz0)-pad;
        const float zhi=hi(org.z,(1.f-t1)*org.z+t1*lz1)+pad;
        if(hit.id==CushionX) {
            const bool x_ok=(xlo>-cush_x_x1 && xhi<cush_x_x1) &&
                            ((xlo>cush_x_x0 && p.x>cush_x_x0) || (xhi<-cush_x_x0 && p.x<-cush_x_x0));
            const bool z_ok=(zlo>0.f && zhi<cush_rail_inner_z && p.z>0.f) ||
                            (zhi<0.f && zlo>-cush_rail_inner_z && p.z<0.f);
            if(!(x_ok && z_ok)) return false;
        } else {
            const bool z_ok=(zlo>-cush_z_z1 && zhi<cush_z_z1);
            const bool x_ok=(xlo>0.f && xhi<cush_rail_inner_x && p.x>0.f) ||
                            (xhi<0.f && xlo>-cush_rail_inner_x && p.x<0.f);
            if(!(x_ok && z_ok)) return false;
        }
    }
    if constexpr(room_has_screen) {
        if(stage!=0) {
            const Box sb=room_decomposition().screen.box;
            if(timber_beam_may_overlap_box(org,h,inv_h,sb,pad)) return false;
        }
    }
    if(!(balls.box.b.y<=org.y-pad)) {
        if(timber_beam_may_overlap_box(org,h,inv_h,balls.box,pad)) {
            for(int i=0;i<16;++i) {
                const float r_i=ball_surface_radius(i,stage);
                const Vec c=balls.c[i];
                if(!(c.y+r_i<=org.y-pad)) {
                    const Box bb={{c.x-r_i,c.y-r_i,c.z-r_i},{c.x+r_i,c.y+r_i,c.z+r_i}};
                    if(timber_beam_may_overlap_box(org,h,inv_h,bb,pad)) return false;
                }
            }
        }
    }
    return true;
}

// Compile-time certification for Floor visibility shortcuts (stage-2 overhead lamp & point light).
// Proves the table forms a closed opaque solid across the 5 upward-ray entry faces of
// `floor_solid_table_box`: BoredBlock slate + 4 mitered RailX/RailZ outer walls + 6 closed Well
// buckets with zero pocket cutouts within 2 mm of the outer rail walls.
constexpr float floor_extent_x=rail_x+rail_half_width;
constexpr float floor_extent_z=rail_z+rail_half_width;
constexpr float floor_slate_bot=-.110f;
constexpr float floor_rail_outer_top=rail_top-rail_outer_bevel;
constexpr float floor_solid_margin=5.e-4f;
constexpr Box floor_solid_table_box={
    {-floor_extent_x+floor_solid_margin,floor_slate_bot+floor_solid_margin,-floor_extent_z+floor_solid_margin},
    { floor_extent_x-floor_solid_margin,floor_rail_outer_top-floor_solid_margin,floor_extent_z-floor_solid_margin}
};

constexpr bool certify_floor_table_slab() {
    if(!room_decomp_valid || !timber_lamp_inside_room || !room_has_table || pocket_top!=rail_top) return false;
    if(!(room_min_y<pocket_floor_y-.01f && pocket_floor_y<floor_slate_bot-.01f &&
         rail_bottom<=floor_slate_bot && floor_rail_outer_top>0.f)) return false;
    if(!(side_pocket_z+pocket_bound<floor_extent_z-.002f &&
         pocket_z+pocket_bound<floor_extent_z-.002f &&
         pocket_x+pocket_bound<floor_extent_x-.002f)) return false;
    int rx_mask=0, rz_mask=0, well_cnt=0;
    bool have_slate=false;
    for(int i=0;i<host_room.size;++i) {
        const Prim& p=host_room.p[i];
        const Box b=p.box;
        if(p.shape==Block && outside_room(b)) continue;
        if(p.shape==Screen) continue;
        // Every non-Screen interior table primitive must stay inside the table envelope and below rail_top.
        if(!(b.a.x>=-floor_extent_x-1.e-5f && b.b.x<=floor_extent_x+1.e-5f &&
             b.a.z>=-floor_extent_z-1.e-5f && b.b.z<=floor_extent_z+1.e-5f &&
             b.b.y<=rail_top+1.e-5f)) return false;
        if(p.shape==BoredBlock) {
            if(have_slate || p.mat!=Felt || b.a.y>floor_slate_bot || b.b.y!=0.f) return false;
            if(!(b.a.x<=-(rail_x-rail_half_width)-.002f && b.b.x>=(rail_x-rail_half_width)+.002f &&
                 b.a.z<=-(rail_z-rail_half_width)-.002f && b.b.z>=(rail_z-rail_half_width)+.002f)) return false;
            have_slate=true;
        } else if(p.shape==RailX) {
            if(b.a.y>floor_slate_bot || b.b.y!=rail_top || b.a.x>-floor_extent_x || b.b.x<floor_extent_x) return false;
            if(p.side==1 && b.a.z<=rail_z-rail_half_width && b.b.z>=floor_extent_z) rx_mask|=2;
            else if(p.side==-1 && b.a.z<=-floor_extent_z && b.b.z>=-(rail_z-rail_half_width)) rx_mask|=1;
            else return false;
        } else if(p.shape==RailZ) {
            if(b.a.y>floor_slate_bot || b.b.y!=rail_top || b.a.z>-floor_extent_z || b.b.z<floor_extent_z) return false;
            if(p.side==1 && b.a.x<=rail_x-rail_half_width && b.b.x>=floor_extent_x) rz_mask|=2;
            else if(p.side==-1 && b.a.x<=-floor_extent_x && b.b.x>=-(rail_x-rail_half_width)) rz_mask|=1;
            else return false;
        } else if(p.shape==Well) {
            if(b.a.y!=pocket_floor_y || b.b.y!=pocket_top) return false;
            ++well_cnt;
        } else if(p.shape==CushionX || p.shape==CushionZ) {
            if(b.a.y<0.f) return false;
        } else {
            return false;
        }
    }
    return have_slate && rx_mask==3 && rz_mask==3 && well_cnt==6;
}
static constexpr bool floor_table_slab_cert_valid=certify_floor_table_slab();
static constexpr bool floor_point_light_valid=
    floor_table_slab_cert_valid &&
    (point_light_position.x>room_min_x+.001f) && (point_light_position.x<room_max_x-.001f) &&
    (point_light_position.y>floor_rail_outer_top+.01f) && (point_light_position.y<room_max_y-.001f) &&
    (point_light_position.z>room_min_z+.001f) && (point_light_position.z<room_max_z-.001f);

ACG_HD constexpr bool floor_org_inside_room(Vec org) {
    return org.y>room_min_y && org.y<pocket_floor_y-1.e-3f &&
           org.x>room_min_x+.001f && org.x<room_max_x-.001f &&
           org.z>room_min_z+.001f && org.z<room_max_z-.001f;
}

// Zero-sqrt NaN-safe upward segment-vs-AABB test against `floor_solid_table_box`.
ACG_HD constexpr bool floor_seg_hits_solid_table(Vec org,Vec target) {
    constexpr Box b=floor_solid_table_box;
    const float dy=target.y-org.y;
    if(!(org.y<pocket_floor_y-1.e-3f && target.y>b.b.y+1.e-3f && dy>1.e-3f)) return false;
    const float inv_dy=1.f/dy;
    float enter=(b.a.y-org.y)*inv_dy;
    float exit =(b.b.y-org.y)*inv_dy;
    if(!(enter>0.f && exit<1.f && enter<=exit)) return false;
    const float dx=target.x-org.x;
    if(dx>1.e-12f || dx<-1.e-12f) {
        const float inv_dx=1.f/dx;
        const float t0=(b.a.x-org.x)*inv_dx, t1=(b.b.x-org.x)*inv_dx;
        const float tx0=t0<t1?t0:t1, tx1=t0<t1?t1:t0;
        enter=enter>tx0?enter:tx0;
        exit =exit <tx1?exit :tx1;
    } else if(!(org.x>=b.a.x && org.x<=b.b.x)) {
        return false;
    }
    const float dz=target.z-org.z;
    if(dz>1.e-12f || dz<-1.e-12f) {
        const float inv_dz=1.f/dz;
        const float t0=(b.a.z-org.z)*inv_dz, t1=(b.b.z-org.z)*inv_dz;
        const float tz0=t0<t1?t0:t1, tz1=t0<t1?t1:t0;
        enter=enter>tz0?enter:tz0;
        exit =exit <tz1?exit :tz1;
    } else if(!(org.z>=b.a.z && org.z<=b.b.z)) {
        return false;
    }
    return (enter<=exit) && (enter>0.f) && (exit<1.f);
}

// Conservative 0-leak point-light umbra oracle for flat Floor hits.
ACG_HD inline bool floor_point_light_umbra(Vec org) {
    if constexpr(!floor_point_light_valid) return false;
    return floor_org_inside_room(org) && floor_seg_hits_solid_table(org,point_light_position);
}

// Compile-time certified inner Floor LED umbra rectangle (0 runtime stack/ALU overhead).
// Proves every upward segment from [-ux, +ux] x [room_min_y + eps, -0.5] x [-uz, +uz]
// to every point in all 4 physical EdgeLamp bounding boxes pierces the horizontal top
// slice of `floor_solid_table_box` (projective convexity guarantees 0 leaks everywhere inside).
constexpr float kFloorLedUmbraX = 1.60f;
constexpr float kFloorLedUmbraZ = 1.10f;

constexpr bool certify_floor_led_umbra_rect(float ux, float uz) {
    if (!floor_table_slab_cert_valid) return false;
    if (!(ux > 0.f && uz > 0.f)) return false;
    if (!(ux < room_max_x - .001f && -ux > room_min_x + .001f &&
          uz < room_max_z - .001f && -uz > room_min_z + .001f)) return false;
    constexpr float y_lo = room_min_y;
    constexpr float y_hi = -0.5f;
    constexpr Box sb = floor_solid_table_box;
    constexpr float fp_margin = 1.e-4f;
    if (!(y_lo < y_hi && y_hi + 1.e-3f < sb.b.y && y_hi < pocket_floor_y - 1.e-3f)) return false;
    const float ys[2] = {y_lo, y_hi};
    for (int iy = 0; iy < 2; ++iy) {
        for (int sx = -1; sx <= 1; sx += 2) {
            for (int sz = -1; sz <= 1; sz += 2) {
                const Vec org{float(sx) * ux, ys[iy], float(sz) * uz};
                const Vec org_in{org.x, iy == 0 ? (room_min_y + eps) : org.y, org.z};
                if (!floor_org_inside_room(org_in)) return false;
                for (int e = 0; e < 4; ++e) {
                    const Box b = edge_lamp_box(e);
                    if (!strictly_inside_room(b)) return false;
                    if (!(b.a.y > sb.b.y + 1.e-3f)) return false;
                    for (int cx = 0; cx < 2; ++cx) {
                        for (int cy = 0; cy < 2; ++cy) {
                            for (int cz = 0; cz < 2; ++cz) {
                                const Vec corner{cx ? b.b.x : b.a.x, cy ? b.b.y : b.a.y, cz ? b.b.z : b.a.z};
                                if (!floor_seg_hits_solid_table(org, corner)) return false;
                                const float dy = corner.y - org.y;
                                if (!(dy > 1.e-3f)) return false;
                                const float t = (sb.b.y - org.y) / dy;
                                if (!(t > 0.f && t < 1.f)) return false;
                                const float px = org.x + t * (corner.x - org.x);
                                const float pz = org.z + t * (corner.z - org.z);
                                if (!(px >= sb.a.x + fp_margin && px <= sb.b.x - fp_margin &&
                                      pz >= sb.a.z + fp_margin && pz <= sb.b.z - fp_margin))
                                    return false;
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}
static constexpr bool floor_led_umbra_rect_valid =
    certify_floor_led_umbra_rect(kFloorLedUmbraX, kFloorLedUmbraZ);
static_assert(!phys_edge_lights_enabled || !floor_table_slab_cert_valid || floor_led_umbra_rect_valid,
              "Inner Floor LED umbra rectangle must certify under phys_edge_lights_enabled");

// Conservative 0-leak overhead area-lamp classifier for flat Floor hits:
//   0 = general/uncertified (use standard shadow rays),
//   1 = certified Full Umbra (V_area == 0 for every point on the lamp),
//   2 = certified Fully Unoccluded (V_area == 1 for every point on the lamp),
//   3 = certified -Z Rail Analytic Clip (V_area == 1 on q.z < out_qz_edge, V_area == 0 on q.z > out_qz_edge).
ACG_HD inline int floor_lamp_classify(Vec org,const Balls& balls,int stage,float& out_qz_edge) {
    if constexpr(!floor_table_slab_cert_valid) return 0;
    if(stage!=2 || !floor_org_inside_room(org)) return 0;
    const float h=light_y-org.y;
    if(!(h>4.f*eps)) return 0;
    constexpr float lx0=-light_hx, lx1=light_hx;
    constexpr float lz0=light_z-light_hz, lz1=light_z+light_hz;
    if(floor_seg_hits_solid_table(org,{lx0,light_y,lz0}) &&
       floor_seg_hits_solid_table(org,{lx1,light_y,lz0}) &&
       floor_seg_hits_solid_table(org,{lx0,light_y,lz1}) &&
       floor_seg_hits_solid_table(org,{lx1,light_y,lz1})) {
        return 1;
    }
    const float inv_h=1.f/h;
    constexpr float pad=8.f*eps;
    const RoomDecomposition& d=room_decomposition();
    if(!timber_beam_may_overlap_box(org,h,inv_h,d.table_box,pad)) {
        bool blocked=false;
        if constexpr(room_has_screen) {
            if(stage!=0 && timber_beam_may_overlap_box(org,h,inv_h,d.screen.box,pad))
                blocked=true;
        }
        if(!blocked && timber_beam_may_overlap_box(org,h,inv_h,balls.box,pad))
            blocked=true;
        if constexpr(phys_edge_lights_enabled) {
            if(!blocked) {
                for(int e=0;e<4;++e) {
                    if(timber_beam_may_overlap_box(org,h,inv_h,edge_lamp_box(e),pad)) {
                        blocked=true;
                        break;
                    }
                }
            }
        }
        if(!blocked) return 2;
    }
    if(stage==2 && org.z<-floor_extent_z-1.e-3f) {
        const float t_edge=(floor_rail_outer_top-org.y)*inv_h;
        if(t_edge>1.e-4f && t_edge<0.99f) {
            const float qz_edge=org.z+(-floor_extent_z-org.z)/t_edge;
            if(qz_edge>lz0+1.e-3f && qz_edge<lz1-1.e-4f && (qz_edge-org.z)<0.99f*h) {
                const float qz_occ=lo(lz1,qz_edge+2.e-3f);
                if(floor_seg_hits_solid_table(org,{lx0,light_y,qz_occ}) &&
                   floor_seg_hits_solid_table(org,{lx1,light_y,qz_occ}) &&
                   floor_seg_hits_solid_table(org,{lx0,light_y,lz1}) &&
                   floor_seg_hits_solid_table(org,{lx1,light_y,lz1})) {
                    const float t_top=(rail_top-org.y)*inv_h;
                    const float x_top_lo=(1.f-t_top)*org.x+t_top*lx0;
                    const float x_top_hi=(1.f-t_top)*org.x+t_top*lx1;
                    constexpr float miter_lim=floor_extent_x-.012f;
                    if(x_top_lo>-miter_lim && x_top_hi<miter_lim) {
                        auto sub_beam_overlaps=[&](Box box) -> bool {
                            if(!(box.a.x<=box.b.x && box.a.y<=box.b.y && box.a.z<=box.b.z)) return true;
                            const float y0=hi(0.f,(box.a.y-pad)-org.y);
                            const float y1=lo(h,(box.b.y+pad)-org.y);
                            if(y0>y1) return false;
                            const float t0=lo(y0*inv_h,1.f), t1=lo(y1*inv_h,1.f);
                            const float xlo=lo((1.f-t0)*org.x+t0*lx0,(1.f-t1)*org.x+t1*lx0);
                            const float xhi=hi((1.f-t0)*org.x+t0*lx1,(1.f-t1)*org.x+t1*lx1);
                            if(xlo>box.b.x+pad || xhi<box.a.x-pad) return false;
                            const float zlo=lo((1.f-t0)*org.z+t0*lz0,(1.f-t1)*org.z+t1*lz0);
                            const float zhi=hi((1.f-t0)*org.z+t0*qz_edge,(1.f-t1)*org.z+t1*qz_edge);
                            if(zlo>box.b.z+pad || zhi<box.a.z-pad) return false;
                            return true;
                        };
                        bool clear=true;
                        if constexpr(room_has_screen) {
                            if(sub_beam_overlaps(d.screen.box)) clear=false;
                        }
                        if(clear && sub_beam_overlaps(balls.box)) clear=false;
                        if constexpr(phys_edge_lights_enabled) {
                            if(clear) {
                                for(int e=0;e<4;++e) {
                                    if(sub_beam_overlaps(edge_lamp_box(e))) {
                                        clear=false;
                                        break;
                                    }
                                }
                            }
                        }
                        if(clear) {
                            out_qz_edge=qz_edge;
                            return 3;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

// For a downward ray (r.o.y > 0, inv.y < 0) after all above-table geometry (shell, screen, emitter)
// has been tested, certify via monotonic slab bounds that the segment from y=min(r.o.y, pocket_top)
// to y=0 stays strictly inside (-table_clear_x, table_clear_x) x (-table_clear_z, table_clear_z).
// When true, no rail/cushion/well can be hit before t_slate = (0.f - origin.y) * inverse.y, and the
// slate BoredBlock produces an exact Felt hit at t_slate with normal {0,1,0} if t_slate < h.t.
ACG_HD ACG_ALWAYS_INLINE bool downward_hits_clear_slate(Vec origin,Vec inverse,float t0,float limit,float& t_slate) {
    if constexpr(!downward_table_center_clear) return false;
    if(!(origin.y>0.f && inverse.y<0.f)) return false;
    const float ts=(0.f-origin.y)*inverse.y;
    if(!(ts>t0 && ts<limit && ts<1.e12f)) return false;
    const float t_top=origin.y>pocket_top?(pocket_top-origin.y)*inverse.y:0.f;
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t bnd={-table_clear_x,table_clear_x,-table_clear_z,table_clear_z};
    const float32x4_t org={origin.x,origin.x,origin.z,origin.z};
    const float32x4_t iv={inverse.x,inverse.x,inverse.z,inverse.z};
    const float32x4_t tv=vmulq_f32(vsubq_f32(bnd,org),iv);
    const float tx0=vgetq_lane_f32(tv,0), tx1=vgetq_lane_f32(tv,1);
    const float tz0=vgetq_lane_f32(tv,2), tz1=vgetq_lane_f32(tv,3);
#else
    const float tx0=(-table_clear_x-origin.x)*inverse.x;
    const float tx1=( table_clear_x-origin.x)*inverse.x;
    const float tz0=(-table_clear_z-origin.z)*inverse.z;
    const float tz1=( table_clear_z-origin.z)*inverse.z;
#endif
    if(!(lo(tx0,tx1)<t_top && ts<hi(tx0,tx1) &&
         lo(tz0,tz1)<t_top && ts<hi(tz0,tz1))) return false;
    t_slate=ts;
    return true;
}

#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
inline void certify_glass_exits(Balls& balls) {
    balls.glass_exit_mask=0;
    if constexpr (!clear_slate_column(2*radius) || 2*radius>=light_y) return;
    for(Vec c:balls.c)
        if(!(c.y==radius && fabsf(c.x)<=4 && fabsf(c.z)<=4)) return;
    constexpr float room_clearance=radius+.001f;
    for(int k=0;k<kGlassSlotCount;++k) {
        const int slot=glass_slot_at(k);
        const float gr=ball_surface_radius(slot,2);
        if(!(gr>eps && gr<=radius+1.e-6f)) continue;
        const Vec c=balls.c[slot];
        if(!(fabsf(c.x)<table_clear_x-room_clearance &&
             fabsf(c.z)<table_clear_z-room_clearance)) continue;
        // Keep at least two ray epsilons between the two analytic surfaces.
        const float separation=gr+radius+2*eps;
        bool isolated=true;
        for(int other=0;other<16;++other) {
            if(other==slot) continue;
            const Vec d=balls.c[other]-c;
            if(dot(d,d)<=separation*separation) {
                isolated=false;
                break;
            }
        }
        if(isolated) balls.glass_exit_mask|=1u<<slot;
    }
}

ACG_HD inline bool intersect_glass_exit(Ray ray,const Balls& balls,int slot,Hit& hit) {
    if(!(balls.glass_exit_mask&(1u<<slot))) return false;
    const Vec offset=ray.o-balls.c[slot];
    const float gr=ball_surface_radius(slot,2);
    const float interior=gr-.25f*eps;
    if(!(dot(offset,offset)<interior*interior)) return false;
    const float max_chord=2.f*gr;
    hit.t=max_chord;
    intersect_ball_slot(balls,ray,slot,2,eps,hit);
    return hit.t<max_chord;
}
#endif
constexpr float light_area=4*light_hx*light_hz;
ACG_HD constexpr Vec emission() {
    return main_light_gain==1.f ? Vec{6.7f,6.1f,5.3f} : Vec{6.7f,6.1f,5.3f}*main_light_gain;
}
#include "soft_intervals.h"
struct ScalarSlabs {
    Ray ray;
    Vec inverse;
    float t0;

    ACG_HD inline bool operator()(const Node& node,float t1) const {
        return overlaps(node.box,ray,inverse,t0,t1);
    }
};

struct NodeIndices { int first,count,escape; };

template<class TreeNode>
ACG_HD inline NodeIndices node_indices(const TreeNode& node) {
    return {node.first,node.count,node.escape};
}

#ifdef ACG_PACKED_ROOM
inline NodeIndices node_indices(const PackedNode& node) {
    uint32_t bits;
    std::memcpy(&bits,&node.lower[3],sizeof(bits));
    return {int(bits&packed_index_mask),int((bits>>packed_index_bits)&packed_index_mask),
            int((bits>>(2*packed_index_bits))&packed_index_mask)};
}
#endif

template<bool NeedNormal=true,class TreeNode,class Slabs>
ACG_HD inline void intersect_static(const Prim* primitives,const TreeNode* nodes,int count,
                                    Ray ray,Vec inv,int stage,float t0,Hit &h,const Slabs& slabs) {
    for(int i=0;i<count;) {
        const TreeNode& node=nodes[i];
        const NodeIndices indices=node_indices(node);
        if(!slabs(node,h.t)) { i=indices.escape; continue; }
        for(int j=indices.first;j<indices.first+indices.count;++j) {
            const Prim& p=primitives[j];
            if(stage!=0 || p.side!=2) primitive<NeedNormal>(p,ray,inv,t0,h);
        }
        ++i;
    }
}

template<bool NeedNormal=true,bool Overhead=false>
ACG_HD inline void intersect_balls(Ray r,Vec inv,const Balls &balls,int stage,float t0,Hit &h
#ifdef ACG_PACKED_ROOM
                                  ,const PackedSlabs* shared=nullptr
#endif
                                  ) {
#ifdef ACG_COUNT_TRAVERSAL
    ++ball_counters.rays;
    if(!balls.tree) ++ball_counters.boxes;
#endif
    if(balls.tree) {
        intersect_ball_bvh<NeedNormal>(*balls.tree,balls,r,inv,stage,t0,h
#ifdef ACG_PACKED_ROOM
                                       ,shared
#endif
                                       );
    } else if(overlaps(balls.box,r,inv,t0,h.t)) {
#ifdef ACG_PACKED_ROOM
        if(balls.packed && (Overhead || (packed_ball_ray(r) && !isnan(t0) && !isnan(h.t)))) {
            const uint32_t candidates=Overhead?packed_overhead_candidates(*balls.packed,r,inv.y):
                                               packed_ball_candidates(*balls.packed,r,t0,h.t);
            for(uint32_t slots=candidates;slots;slots&=slots-1)
                intersect_ball_slot<NeedNormal>(balls,r,__builtin_ctz(slots),stage,t0,h);
        } else
#endif
        for(int i=0;i<16;++i) intersect_ball_slot<NeedNormal>(balls,r,i,stage,t0,h);
    }
}

ACG_HD inline bool any_hit_balls(Ray r,Vec inv,const Balls &balls,int stage,float t0,float limit
#ifdef ACG_PACKED_ROOM
                                ,const PackedSlabs* shared=nullptr
#endif
                                ) {
#ifdef ACG_COUNT_TRAVERSAL
    ++ball_counters.rays;
    if(!balls.tree) ++ball_counters.boxes;
#endif
    if(balls.tree) {
        return any_hit_ball_bvh(*balls.tree,balls,r,inv,stage,t0,limit
#ifdef ACG_PACKED_ROOM
                                ,shared
#endif
                                );
    }
    if(!overlaps(balls.box,r,inv,t0,limit)) return false;
#ifdef ACG_PACKED_ROOM
    if(balls.packed && packed_ball_ray(r) && !isnan(t0) && !isnan(limit)) {
        for(uint32_t slots=packed_ball_candidates(*balls.packed,r,t0,limit);slots;slots&=slots-1) {
            const int i=__builtin_ctz(slots);
#ifdef ACG_COUNT_TRAVERSAL
            ++ball_counters.spheres;
#endif
            float t;
            if(sphere_t(r,balls.c[i],ball_surface_radius(i,stage),t0,limit,t)) return true;
        }
        return false;
    }
#endif
    for(int i=0;i<16;++i) {
#ifdef ACG_COUNT_TRAVERSAL
        ++ball_counters.spheres;
#endif
        float t;
        if(sphere_t(r,balls.c[i],ball_surface_radius(i,stage),t0,limit,t)) return true;
    }
    return false;
}

ACG_HD inline float emitter_hit(Ray r,float inverse_y,float t0,float t1) {
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float t=(light_y-r.o.y)*inverse_y;
    float32x2_t pxz;
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        pxz=vadd_f32(float32x2_t{r.o.x,r.o.z},vmul_f32(float32x2_t{r.d.x,r.d.z},vdup_n_f32(t)));
    }
    const float32x2_t rel=vsub_f32(pxz,float32x2_t{0.f,light_z});
    const uint32x2_t ok=vclt_f32(vabs_f32(rel),float32x2_t{light_hx,light_hz});
    if(ACG_UNLIKELY(vget_lane_u64(vreinterpret_u64_u32(ok),0)==~0ull)) {
        if(t>t0 && t<t1 && !(fabsf(r.d.y)<=1.e-12f)) return t;
    }
    return t1;
#elif defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float t=(light_y-r.o.y)*inverse_y;
    const Vec p=r.o+r.d*t;
    const float32x4_t lhs={t0,t,fabsf(p.x),fabsf(p.z-light_z)};
    const float32x4_t rhs={t,t1,light_hx,light_hz};
    if(ACG_UNLIKELY(vminvq_u32(vcltq_f32(lhs,rhs))!=0u)) {
        if(!(fabsf(r.d.y)<=1.e-12f)) return t;
    }
    return t1;
#else
    if(fabsf(r.d.y)<=1.e-12f) return t1;
    const float t=(light_y-r.o.y)*inverse_y;
    if(!(t>t0 && t<t1)) return t1;
    const Vec p=r.o+r.d*t;
    return fabsf(p.x)<light_hx && fabsf(p.z-light_z)<light_hz?t:t1;
#endif
}

// Analytical intersection against the 4 physical rail-midpoint linear LED cylinders
// (emissive open cylinder barrel Surface::EdgeLamp id=0..3 + brushed Brass end-cap disks).
// Compiles to 0 instructions when phys_edge_lights_enabled == false (Canonical S1 / legacy LHF).
template<bool NeedNormal=true>
ACG_HD ACG_NOINLINE inline void intersect_edge_lamps_cold(Ray r,float t0,Hit& h) {
    if constexpr (!phys_edge_lights_enabled) {
        (void)r; (void)t0; (void)h;
        return;
    } else {
        constexpr float ey_min = edge_light_y - edge_lamp_r - eps;
        constexpr float ey_max = edge_light_y + edge_lamp_r + eps;
        const float t_hi = h.t;
        if (t_hi < far_t && isfinite(t_hi)) {
            const float y_end = r.o.y + r.d.y * t_hi;
            if ((r.o.y > ey_max && y_end > ey_max) || (r.o.y < ey_min && y_end < ey_min)) return;
            if (fabsf(r.d.y) > 1e-6f) {
                const float inv_dy = 1.f / r.d.y;
                const float ta = (ey_min - r.o.y) * inv_dy;
                const float tb = (ey_max - r.o.y) * inv_dy;
                const float ty0 = hi(t0, lo(ta, tb));
                const float ty1 = lo(t_hi, hi(ta, tb));
                if (ty0 > ty1) return;
                constexpr float cav_x = rail_x - edge_lamp_r - 2.f * eps;
                constexpr float cav_z = rail_z - edge_lamp_r - 2.f * eps;
                const float x0 = r.o.x + r.d.x * ty0;
                const float x1 = r.o.x + r.d.x * ty1;
                const float z0 = r.o.z + r.d.z * ty0;
                const float z1 = r.o.z + r.d.z * ty1;
                if (fabsf(x0) < cav_x && fabsf(x1) < cav_x &&
                    fabsf(z0) < cav_z && fabsf(z1) < cav_z) return;
            }
        }
        constexpr float r2 = edge_lamp_r * edge_lamp_r;
        constexpr float inv_r = 1.f / edge_lamp_r;
        const float oy = r.o.y - edge_light_y;
        const float dy = r.d.y;
        for (int i = 0; i < 4; ++i) {
            const bool along_z = (i < 2);
            const float hl = along_z ? edge_line_half_z : edge_line_half_x;
            const float ca = along_z ? ((i == 0) ? rail_x : -rail_x)
                                     : ((i == 2) ? rail_z : -rail_z);
            const float oa = (along_z ? r.o.x : r.o.z) - ca;
            const float da = along_z ? r.d.x : r.d.z;
            const float os = along_z ? r.o.z : r.o.x;
            const float ds = along_z ? r.d.z : r.d.x;
            // Quick perpendicular-slab reject before quadratic.
            if ((oa > edge_lamp_r + eps && da >= 0.f) || (oa < -(edge_lamp_r + eps) && da <= 0.f)) continue;
            if ((os > hl + eps && ds >= 0.f) || (os < -(hl + eps) && ds <= 0.f)) continue;
            const float A = da * da + dy * dy;
            if (A > 1e-12f) {
                const float B = oa * da + oy * dy;
                const float C = oa * oa + oy * oy - r2;
                const float disc = B * B - A * C;
                if (disc >= 0.f) {
                    const float sq = sqrtf(disc);
                    const float inv_A = 1.f / A;
                    const float t_near = (-B - sq) * inv_A;
                    if (t_near > t0 && t_near < h.t) {
                        const float s_hit = os + ds * t_near;
                        if (fabsf(s_hit) <= hl) {
                            Vec n{};
                            if constexpr (NeedNormal) {
                                const float na = (oa + da * t_near) * inv_r;
                                const float ny = (oy + dy * t_near) * inv_r;
                                n = along_z ? Vec{na, ny, 0.f} : Vec{0.f, ny, na};
                            }
                            record(h, t_near, n, EdgeLamp, i);
                        }
                    }
                    const float t_far = (-B + sq) * inv_A;
                    if (t_far > t0 && t_far < h.t) {
                        const float s_hit = os + ds * t_far;
                        if (fabsf(s_hit) <= hl) {
                            Vec n{};
                            if constexpr (NeedNormal) {
                                const float na = (oa + da * t_far) * inv_r;
                                const float ny = (oy + dy * t_far) * inv_r;
                                n = along_z ? Vec{na, ny, 0.f} : Vec{0.f, ny, na};
                            }
                            record(h, t_far, n, EdgeLamp, i);
                        }
                    }
                }
            }
            // Brushed Brass end-caps closing s = -hl and s = +hl.
            if (fabsf(ds) > 1e-8f) {
                const float inv_ds = 1.f / ds;
                for (int end_k = 0; end_k < 2; ++end_k) {
                    const float sgn = end_k ? 1.f : -1.f;
                    const float tc = (sgn * hl - os) * inv_ds;
                    if (tc > t0 && tc < h.t) {
                        const float ha = oa + da * tc;
                        const float hy = oy + dy * tc;
                        if (ha * ha + hy * hy <= r2) {
                            const Vec n = NeedNormal ? (along_z ? Vec{0.f, 0.f, sgn} : Vec{sgn, 0.f, 0.f}) : Vec{};
                            record(h, tc, n, Brass, i);
                        }
                    }
                }
            }
        }
    }
}

template<bool NeedNormal=true>
ACG_HD inline void intersect_edge_lamps(Ray r,float t0,Hit& h) {
    if constexpr (!phys_edge_lights_enabled) {
        (void)r; (void)t0; (void)h;
        return;
    } else {
        constexpr float ey_min = edge_light_y - edge_lamp_r - eps;
        constexpr float ey_max = edge_light_y + edge_lamp_r + eps;
        if ((r.o.y > ey_max && r.d.y >= 0.f) || (r.o.y < ey_min && r.d.y <= 0.f)) return;
        const float t_hi = h.t;
        if (t_hi < far_t && isfinite(t_hi)) {
            const float y_end = r.o.y + r.d.y * t_hi;
            if ((r.o.y > ey_max && y_end > ey_max) || (r.o.y < ey_min && y_end < ey_min)) return;
            if (fabsf(r.d.y) > 1e-6f) {
                const float inv_dy = 1.f / r.d.y;
                const float ta = (ey_min - r.o.y) * inv_dy;
                const float tb = (ey_max - r.o.y) * inv_dy;
                const float ty0 = hi(t0, lo(ta, tb));
                const float ty1 = lo(t_hi, hi(ta, tb));
                if (ty0 > ty1) return;
                constexpr float cav_x = rail_x - edge_lamp_r - 2.f * eps;
                constexpr float cav_z = rail_z - edge_lamp_r - 2.f * eps;
                const float x0 = r.o.x + r.d.x * ty0;
                const float x1 = r.o.x + r.d.x * ty1;
                const float z0 = r.o.z + r.d.z * ty0;
                const float z1 = r.o.z + r.d.z * ty1;
                if (fabsf(x0) < cav_x && fabsf(x1) < cav_x &&
                    fabsf(z0) < cav_z && fabsf(z1) < cav_z) return;
            }
        }
        intersect_edge_lamps_cold<NeedNormal>(r, t0, h);
    }
}

ACG_HD ACG_NOINLINE inline bool any_hit_edge_lamps_cold(Ray r,float t0,float limit,int skip_lamp=-1) {
    if constexpr (!phys_edge_lights_enabled) {
        (void)r; (void)t0; (void)limit; (void)skip_lamp;
        return false;
    } else {
        constexpr float ey_min = edge_light_y - edge_lamp_r - eps;
        constexpr float ey_max = edge_light_y + edge_lamp_r + eps;
        if (isfinite(limit)) {
            const float y_end = r.o.y + r.d.y * limit;
            if ((r.o.y > ey_max && y_end > ey_max) || (r.o.y < ey_min && y_end < ey_min)) return false;
            if (fabsf(r.d.y) > 1e-6f) {
                const float inv_dy = 1.f / r.d.y;
                const float ta = (ey_min - r.o.y) * inv_dy;
                const float tb = (ey_max - r.o.y) * inv_dy;
                const float ty0 = hi(t0, lo(ta, tb));
                const float ty1 = lo(limit, hi(ta, tb));
                if (ty0 > ty1) return false;
                constexpr float cav_x = rail_x - edge_lamp_r - 2.f * eps;
                constexpr float cav_z = rail_z - edge_lamp_r - 2.f * eps;
                const float x0 = r.o.x + r.d.x * ty0;
                const float x1 = r.o.x + r.d.x * ty1;
                const float z0 = r.o.z + r.d.z * ty0;
                const float z1 = r.o.z + r.d.z * ty1;
                if (fabsf(x0) < cav_x && fabsf(x1) < cav_x &&
                    fabsf(z0) < cav_z && fabsf(z1) < cav_z) return false;
            }
        }
        constexpr float r2 = edge_lamp_r * edge_lamp_r;
        const float oy = r.o.y - edge_light_y;
        const float dy = r.d.y;
        for (int i = 0; i < 4; ++i) {
            if (i == skip_lamp) continue;
            const bool along_z = (i < 2);
            const float hl = along_z ? edge_line_half_z : edge_line_half_x;
            const float ca = along_z ? ((i == 0) ? rail_x : -rail_x)
                                     : ((i == 2) ? rail_z : -rail_z);
            const float oa = (along_z ? r.o.x : r.o.z) - ca;
            const float da = along_z ? r.d.x : r.d.z;
            const float os = along_z ? r.o.z : r.o.x;
            const float ds = along_z ? r.d.z : r.d.x;
            if ((oa > edge_lamp_r + eps && da >= 0.f) || (oa < -(edge_lamp_r + eps) && da <= 0.f)) continue;
            if ((os > hl + eps && ds >= 0.f) || (os < -(hl + eps) && ds <= 0.f)) continue;
            const float A = da * da + dy * dy;
            if (A > 1e-12f) {
                const float B = oa * da + oy * dy;
                const float C = oa * oa + oy * oy - r2;
                const float disc = B * B - A * C;
                if (disc >= 0.f) {
                    const float sq = sqrtf(disc);
                    const float inv_A = 1.f / A;
                    const float t_near = (-B - sq) * inv_A;
                    if (t_near > t0 && t_near < limit && fabsf(os + ds * t_near) <= hl) return true;
                    const float t_far = (-B + sq) * inv_A;
                    if (t_far > t0 && t_far < limit && fabsf(os + ds * t_far) <= hl) return true;
                }
            }
            if (fabsf(ds) > 1e-8f) {
                const float inv_ds = 1.f / ds;
                for (int end_k = 0; end_k < 2; ++end_k) {
                    const float sgn = end_k ? 1.f : -1.f;
                    const float tc = (sgn * hl - os) * inv_ds;
                    if (tc > t0 && tc < limit) {
                        const float ha = oa + da * tc;
                        const float hy = oy + dy * tc;
                        if (ha * ha + hy * hy <= r2) return true;
                    }
                }
            }
        }
        return false;
    }
}

ACG_HD inline bool any_hit_edge_lamps(Ray r,float t0,float limit,int skip_lamp=-1) {
    if constexpr (!phys_edge_lights_enabled) {
        (void)r; (void)t0; (void)limit; (void)skip_lamp;
        return false;
    } else {
        constexpr float ey_min = edge_light_y - edge_lamp_r - eps;
        constexpr float ey_max = edge_light_y + edge_lamp_r + eps;
        if ((r.o.y > ey_max && r.d.y >= 0.f) || (r.o.y < ey_min && r.d.y <= 0.f)) return false;
        if (isfinite(limit)) {
            const float y_end = r.o.y + r.d.y * limit;
            if ((r.o.y > ey_max && y_end > ey_max) || (r.o.y < ey_min && y_end < ey_min)) return false;
            if (fabsf(r.d.y) > 1e-6f) {
                const float inv_dy = 1.f / r.d.y;
                const float ta = (ey_min - r.o.y) * inv_dy;
                const float tb = (ey_max - r.o.y) * inv_dy;
                const float ty0 = hi(t0, lo(ta, tb));
                const float ty1 = lo(limit, hi(ta, tb));
                if (ty0 > ty1) return false;
                constexpr float cav_x = rail_x - edge_lamp_r - 2.f * eps;
                constexpr float cav_z = rail_z - edge_lamp_r - 2.f * eps;
                const float x0 = r.o.x + r.d.x * ty0;
                const float x1 = r.o.x + r.d.x * ty1;
                const float z0 = r.o.z + r.d.z * ty0;
                const float z1 = r.o.z + r.d.z * ty1;
                if (fabsf(x0) < cav_x && fabsf(x1) < cav_x &&
                    fabsf(z0) < cav_z && fabsf(z1) < cav_z) return false;
            }
        }
        return any_hit_edge_lamps_cold(r, t0, limit, skip_lamp);
    }
}

#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
struct alignas(16) ShellFace { float nx, ny, nz; uint32_t mat; };
static constexpr ShellFace k_shell_faces[6]={
    { 1.f, 0.f, 0.f, static_cast<uint32_t>(Wall)},
    {-1.f, 0.f, 0.f, static_cast<uint32_t>(Wall)},
    { 0.f, 1.f, 0.f, static_cast<uint32_t>(Floor)},
    { 0.f,-1.f, 0.f, static_cast<uint32_t>(Ceiling)},
    { 0.f, 0.f, 1.f, static_cast<uint32_t>(Wall)},
    { 0.f, 0.f,-1.f, static_cast<uint32_t>(Wall)},
};
#endif

template<bool NeedNormal>
ACG_HD inline bool intersect_room_shell(Ray r,Vec inv,float t0,Hit &h) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t iv={inv.x,inv.y,inv.z,0.f};
    const float32x4_t ro={r.o.x,r.o.y,r.o.z,0.f};
    const float32x4_t bmin={room_min_x,room_min_y,room_min_z,0.f};
    const float32x4_t bmax={room_max_x,room_max_y,room_max_z,0.f};
    const float32x4_t bnd=vbslq_f32(vcgtq_f32(iv,vdupq_n_f32(0.f)),bmax,bmin);
    const float32x4_t tv=vmulq_f32(vsubq_f32(bnd,ro),iv);
    const float tx=vgetq_lane_f32(tv,0), ty=vgetq_lane_f32(tv,1), tz=vgetq_lane_f32(tv,2);
    const bool y_lt=ty<tx;
    const float txy=y_lt?ty:tx;
    const float inv_xy=y_lt?inv.y:inv.x;
    const int ax_xy=y_lt?1:0;
    const bool z_lt=tz<txy;
    const float best_t=z_lt?tz:txy;
    const float best_inv=z_lt?inv.z:inv_xy;
    const int best_axis=z_lt?2:ax_xy;
    int best_face=(best_axis<<1)|(best_inv>0.f?1:0);
    if(ACG_UNLIKELY((ty==tx) | (tz==txy))) {
        const RoomDecomposition& d=room_decomposition();
        const int fx=inv.x>0?1:0;
        const int fy=inv.y>0?3:2;
        const int fz=inv.z>0?5:4;
        best_face=fx;
        float bt=tx;
        if(ty<bt || (ty==bt && d.face_rank[fy]<d.face_rank[best_face])) { bt=ty; best_face=fy; }
        if(tz<bt || (tz==bt && d.face_rank[fz]<d.face_rank[best_face])) { best_face=fz; }
    }
    if(!(best_t>t0)) return false;
    if(best_t<h.t) {
        const ShellFace& f=k_shell_faces[best_face];
        record(h,best_t,NeedNormal?Vec{f.nx,f.ny,f.nz}:Vec{},static_cast<Surface>(f.mat),Block);
    }
    return true;
#else
    const RoomDecomposition& d=room_decomposition();
    const int fx=inv.x>0?1:0;
    const int fy=inv.y>0?3:2;
    const int fz=inv.z>0?5:4;
    const float tx=((fx?room_max_x:room_min_x)-r.o.x)*inv.x;
    const float ty=((fy==3?room_max_y:room_min_y)-r.o.y)*inv.y;
    const float tz=((fz==5?room_max_z:room_min_z)-r.o.z)*inv.z;
    const int rx=d.face_rank[fx];
    const int ry=d.face_rank[fy];
    const int rz=d.face_rank[fz];
    float best_t=tx;
    int best_face=fx;
    int best_rank=rx;
    if(ty<best_t || (ty==best_t && ry<best_rank)) {
        best_t=ty; best_face=fy; best_rank=ry;
    }
    if(tz<best_t || (tz==best_t && rz<best_rank)) {
        best_t=tz; best_face=fz; best_rank=rz;
    }
    if(!(best_t>t0)) return false;
    if(best_t<h.t) {
        Surface mat=Wall;
        Vec n{};
        if(best_face==2) { mat=Floor; if constexpr(NeedNormal) n={0,1,0}; }
        else if(best_face==3) { mat=Ceiling; if constexpr(NeedNormal) n={0,-1,0}; }
        else if constexpr(NeedNormal) {
            if(best_face==0) n={1,0,0};
            else if(best_face==1) n={-1,0,0};
            else if(best_face==4) n={0,0,1};
            else n={0,0,-1};
        }
        record(h,best_t,n,mat,Block);
    }
    return true;
#endif
}

template<bool NeedNormal>
ACG_HD ACG_ALWAYS_INLINE void intersect_room_screen(Box b,Ray r,Vec inv,float t0,Hit &h) {
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float t=(b.b.z-r.o.z)*inv.z;
    float32x2_t vxy;
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        vxy=vadd_f32(float32x2_t{r.o.x,r.o.y},vmul_f32(float32x2_t{r.d.x,r.d.y},vdup_n_f32(t)));
    }
    const uint32x2_t ok=vand_u32(vcge_f32(vxy,float32x2_t{b.a.x,b.a.y}),
                                 vcle_f32(vxy,float32x2_t{b.b.x,b.b.y}));
    if(ACG_UNLIKELY(vget_lane_u64(vreinterpret_u64_u32(ok),0)==~0ull)) {
        if(t>t0 && t<h.t && !(fabsf(r.d.z)<1.e-12f))
            record(h,t,NeedNormal?Vec{0,0,1}:Vec{},Grille);
    }
#elif defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float t=(b.b.z-r.o.z)*inv.z;
    const Vec v=r.o+r.d*t;
    const float32x4_t lhs={v.x,v.y,b.b.x,b.b.y};
    const float32x4_t rhs={b.a.x,b.a.y,v.x,v.y};
    const float32x4_t tl={t,h.t,t,h.t};
    const float32x4_t tr={t0,t,t0,t};
    const uint32x4_t ok=vandq_u32(vcgeq_f32(lhs,rhs),vcgtq_f32(tl,tr));
    if(ACG_UNLIKELY(vminvq_u32(ok)!=0u)) {
        if(!(fabsf(r.d.z)<1.e-12f))
            record(h,t,NeedNormal?Vec{0,0,1}:Vec{},Grille);
    }
#else
    if(fabsf(r.d.z)<1.e-12f) return;
    const float t=(b.b.z-r.o.z)*inv.z;
    if(t>t0 && t<h.t) {
        const Vec v=r.o+r.d*t;
        if(v.x>=b.a.x && v.x<=b.b.x && v.y>=b.a.y && v.y<=b.b.y)
            record(h,t,NeedNormal?Vec{0,0,1}:Vec{},Grille);
    }
#endif
}

template<bool NeedNormal>
ACG_HD ACG_NOINLINE void intersect_static_fallback(const StaticScene& s,Ray r,Vec inv,int stage,float t0,
                                                   Hit &h,bool interior,bool ordered_interval,bool packed_ray) {
#if defined(ACG_PACKED_ROOM)
    if(ordered_interval && (interior || packed_ray)) {
        const PackedSlabs slabs{r.o,inv,t0};
        if(interior && inv.y>0 && t0>0 &&
           (r.o.y>=pocket_top || clears_table_center(r.o,inv,h.t))) {
            intersect_static<NeedNormal>(s.p,packed_above_rails.data(),static_cast<int>(packed_above_rails.size()),
                             r,inv,stage,t0,h,slabs);
        } else {
            const PackedNode* nodes=interior?packed_interior.data():packed_room.data();
            const int count=interior?static_cast<int>(packed_interior.size()):static_cast<int>(packed_room.size());
            intersect_static<NeedNormal>(s.p,nodes,count,r,inv,stage,t0,h,slabs);
        }
    } else {
        const Node* nodes=interior?interior_tree.n:s.n;
        const int count=interior?interior_tree.size:s.nodes;
        intersect_static<NeedNormal>(s.p,nodes,count,r,inv,stage,t0,h,ScalarSlabs{r,inv,t0});
    }
#elif !defined(__CUDA_ARCH__)
    (void)ordered_interval; (void)packed_ray;
    const Node* nodes=interior?interior_tree.n:s.n;
    const int count=interior?interior_tree.size:s.nodes;
    intersect_static<NeedNormal>(s.p,nodes,count,r,inv,stage,t0,h,ScalarSlabs{r,inv,t0});
#else
    (void)interior; (void)ordered_interval; (void)packed_ray;
    intersect_static<NeedNormal>(s.p,s.n,s.nodes,r,inv,stage,t0,h,ScalarSlabs{r,inv,t0});
#endif
}

template<bool NeedNormal>
ACG_HD ACG_NOINLINE bool intersect_table_static(const StaticScene& s,ACG_RAY_REF r,Vec inv,int stage,float t0,
                                                Hit &h,bool packed_ray,float t1=far_t,bool check_timber_top=false) {
    if(check_timber_top) {
        float timber_t=0.f;
        int rail_shape=0;
        if(downward_hits_clear_timber_top(r.o,r.d,inv,t0,h.t,timber_t,rail_shape)) {
            record(h,timber_t,NeedNormal?Vec{0,1,0}:Vec{},Timber,rail_shape);
            return timber_t<t1;
        }
    }
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    if constexpr(host_packed_table4.valid) {
        if(packed_ray) {
            const PackedTable4& pt=host_packed_table4;
            int best_rank=-1;
            const float incoming_t=h.t;
            if(!(r.o.y>=pt.slate_by && inv.y>0.f && t0>0.f)) {
                intersect_bored_block<NeedNormal>(s.p[pt.slate_idx],r,inv,t0,h);
                if(h.t<incoming_t) best_rank=pt.slate_idx;
            }
            const float32x4_t ox=vdupq_n_f32(r.o.x), oz=vdupq_n_f32(r.o.z);
            const float32x4_t ix=vdupq_n_f32(inv.x), iz=vdupq_n_f32(inv.z);
            const float ty_top=(pt.rail_by-r.o.y)*inv.y;
            {
                const float ty0=(pt.rail_ay-r.o.y)*inv.y;
                const float ya=hi(t0,lo(ty0,ty_top)), yb=lo(h.t,hi(ty0,ty_top));
                if(ya<=yb) {
                    uint32_t rm=slab_mask4_xz(pt.rail_ax,pt.rail_az,pt.rail_bx,pt.rail_bz,
                                              ox,oz,ix,iz,vdupq_n_f32(ya),vdupq_n_f32(yb)) & pt.rail_mask;
                    for(; rm; rm&=rm-1) {
                        const int pidx=pt.rail_idx[__builtin_ctz(rm)];
                        intersect_rail_or_cushion<NeedNormal,true>(s.p[pidx],r,inv,t0,h,pidx,&best_rank);
                    }
                }
            }
            {
                const float ty0=(pt.cush_ay-r.o.y)*inv.y;
                const float ya=hi(t0,lo(ty0,ty_top)), yb=lo(h.t,hi(ty0,ty_top));
                if(ya<=yb) {
                    const float32x4_t yav=vdupq_n_f32(ya), ybv=vdupq_n_f32(yb);
                    uint32_t cm=slab_mask8_xz(pt.cush_ax,pt.cush_az,pt.cush_bx,pt.cush_bz,ox,oz,ix,iz,yav,ybv) & pt.cushion_mask;
                    for(; cm; cm&=cm-1) {
                        const int pidx=pt.cushion_idx[__builtin_ctz(cm)];
                        intersect_rail_or_cushion<NeedNormal,true>(s.p[pidx],r,inv,t0,h,pidx,&best_rank);
                    }
                }
            }
            {
                const float ty0=(pt.well_ay-r.o.y)*inv.y;
                const float ya=hi(t0,lo(ty0,ty_top)), yb=lo(h.t,hi(ty0,ty_top));
                if(ya<=yb) {
                    const float32x4_t yav=vdupq_n_f32(ya), ybv=vdupq_n_f32(yb);
                    uint32_t wm=slab_mask8_xz(pt.well_ax,pt.well_az,pt.well_bx,pt.well_bz,ox,oz,ix,iz,yav,ybv) & pt.well_mask;
                    for(; wm; wm&=wm-1) {
                        const int pidx=pt.well_idx[__builtin_ctz(wm)];
                        intersect_well<NeedNormal,true>(s.p[pidx].box,r,inv,t0,h,pidx,&best_rank);
                    }
                }
            }
            return h.t<t1;
        }
    } else
#endif
#ifdef ACG_PACKED_ROOM
    if(packed_ray) {
        const PackedSlabs slabs{r.o,inv,t0};
        intersect_static<NeedNormal>(s.p,packed_table.data(),static_cast<int>(packed_table.size()),
                                     r,inv,stage,t0,h,slabs);
        return h.t<t1;
    }
#else
    (void)packed_ray;
#endif
    const OrderedTree& tt=table_bvh();
    intersect_static<NeedNormal>(s.p,tt.n,tt.size,r,inv,stage,t0,h,ScalarSlabs{r,inv,t0});
    return h.t<t1;
}

#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
template<bool NeedNormal>
ACG_HD ACG_NOINLINE bool intersect_with_inverse_general(const Ray& r,Vec inv,const Balls &balls,int stage,float t0,float t1,
                                                      Hit &h,bool interior,bool skip_static,bool test_emitter) {
    h.t=t1;
    const bool ordered_interval=!isnan(t0) && !isnan(t1);
    const bool miss_balls=ordered_interval && t0>=0.f && (
        (r.o.y>balls.box.b.y && r.d.y>=0.f) || (r.o.y<balls.box.a.y && r.d.y<=0.f));
#if defined(ACG_PACKED_ROOM)
    if(!miss_balls) {
        if(balls.tree && ordered_interval && packed_full_ray(r.o,inv)) {
            const PackedSlabs slabs{r.o,inv,t0};
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h,&slabs);
        } else {
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
        }
    }
#else
    if(!miss_balls) intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
#endif
    if(!skip_static) {
        const StaticScene &s=room();
        if constexpr(room_decomp_valid) {
            if(!interior && ordered_interval && t0>0 && inside_room_point(r.o)) {
                const RoomDecomposition& d=room_decomposition();
                const bool balls_below_screen=!room_has_screen || balls.box.b.y<d.screen.box.a.y;
                if(balls_below_screen && intersect_room_shell<NeedNormal>(r,inv,t0,h)) {
                    if constexpr(room_has_screen) {
                        if(stage!=0) intersect_room_screen<NeedNormal>(d.screen.box,r,inv,t0,h);
                    }
                    if constexpr(room_has_table) {
#if defined(ACG_PACKED_ROOM)
                        if(!(inv.y>0 && (r.o.y>=pocket_top || (r.o.y>=0 && clears_table_center(r.o,inv,h.t))))) {
                            const bool pr=packed_full_ray(r.o,inv);
                            if(pr ? overlaps_finite(d.table_box,r.o,inv,t0,h.t)
                                  : overlaps(d.table_box,r,inv,t0,h.t))
                                intersect_table_static<NeedNormal>(s,r,inv,stage,t0,h,pr);
                        }
#else
                        const bool skip_table=(inv.y>0 && (r.o.y>=pocket_top ||
                                              (r.o.y>=0 && clears_table_center(r.o,inv,h.t)))) ||
                                              !overlaps(d.table_box,r,inv,t0,h.t);
                        if(!skip_table) intersect_table_static<NeedNormal>(s,r,inv,stage,t0,h,false);
#endif
                    }
                    if(stage==2 && test_emitter) {
                        const float t=emitter_hit(r,inv.y,t0,h.t);
                        if(t<h.t) record(h,t,NeedNormal?Vec{0,-1,0}:Vec{},Lamp);
                        if constexpr(phys_edge_lights_enabled) intersect_edge_lamps<NeedNormal>(r,t0,h);
                    }
                    return h.t<t1;
                }
            }
        }
#if defined(ACG_PACKED_ROOM)
        intersect_static_fallback<NeedNormal>(s,r,inv,stage,t0,h,interior,ordered_interval,
                                              ordered_interval && packed_full_ray(r.o,inv));
#else
        intersect_static_fallback<NeedNormal>(s,r,inv,stage,t0,h,interior,ordered_interval,false);
#endif
    }
    if(stage==2 && test_emitter) {
        const float t=emitter_hit(r,inv.y,t0,h.t);
        if(t<h.t) record(h,t,NeedNormal?Vec{0,-1,0}:Vec{},Lamp);
        if constexpr(phys_edge_lights_enabled) {
            if(!skip_static) intersect_edge_lamps<NeedNormal>(r,t0,h);
        }
    }
    return h.t<t1;
}

template<bool NeedNormal>
ACG_HD ACG_NOINLINE bool intersect_balls_only_fallback(const Ray& r,Vec inv,const Balls& balls,
                                                       int stage,float t0,float t1,Hit& h) {
    intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
    return h.t<t1;
}

template<bool NeedNormal>
ACG_HD ACG_CPU_NOINLINE bool intersect_balls_only(const Ray& r,Vec inv,const Balls& balls,
                                              int stage,float t0,float t1,Hit& h,bool packed_ray) {
#ifdef ACG_PACKED_ROOM
    if(balls.tree && packed_ray && balls.tree->packed_safe) {
        ball_bvh_detail::intersect<NeedNormal>(*balls.tree,balls,r,stage,t0,h,PackedSlabs{r.o,inv,t0});
        return h.t<t1;
    }
#else
    (void)packed_ray;
#endif
    return intersect_balls_only_fallback<NeedNormal>(r,inv,balls,stage,t0,t1,h);
}

template<bool NeedNormal>
ACG_HD ACG_NOINLINE bool intersect_interior_objects(const Ray& r,Vec inv,const Balls& balls,
                                                    int stage,float t0,float t1,Hit& h,
                                                    bool test_balls,bool test_table,bool packed_ray,
                                                    float analytic_slate_t=0.f) {
    if(test_balls) {
#ifdef ACG_PACKED_ROOM
        if(balls.tree && packed_ray) {
            const PackedSlabs slabs{r.o,inv,t0};
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h,&slabs);
        } else {
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
        }
#else
        (void)packed_ray;
        intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
#endif
    }
    if(test_table) {
#ifdef ACG_PACKED_ROOM
        return intersect_table_static<NeedNormal>(room(),r,inv,stage,t0,h,packed_ray,t1,true);
#else
        return intersect_table_static<NeedNormal>(room(),r,inv,stage,t0,h,false,t1,true);
#endif
    } else if(analytic_slate_t>0.f && analytic_slate_t<h.t) {
        record(h,analytic_slate_t,NeedNormal?Vec{0,1,0}:Vec{},Felt,BoredBlock);
    }
    return h.t<t1;
}
#endif

// Visibility needs the same nearest hit and material, but never reads its normal.
template<bool NeedNormal=true>
ACG_HD inline bool intersect_with_inverse(Ray r,Vec inv,const Balls &balls,int stage,float t0,float t1,
                                          Hit &h,bool interior=false,bool skip_static=false,bool test_emitter=true) {
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
    if constexpr(room_decomp_valid) {
        const bool ordered_interval=!isnan(t0) && !isnan(t1);
        const RoomDecomposition& d=room_decomposition();
        const bool objects_below_upper=balls.inside_room &&
                                       (!room_has_screen || balls.box.b.y<d.screen.box.a.y) &&
                                       (stage!=2 || !test_emitter ||
                                        (balls.box.b.y<light_y && (!room_has_table || d.table_box.b.y<light_y)));
        if(ACG_UNLIKELY(skip_static || interior || !ordered_interval || !(t0>0) || !inside_room_point(r.o) || !objects_below_upper))
            return intersect_with_inverse_general<NeedNormal>(r,inv,balls,stage,t0,t1,h,interior,skip_static,test_emitter);
        h.t=t1;
        if(ACG_UNLIKELY(!intersect_room_shell<NeedNormal>(r,inv,t0,h)))
            return intersect_with_inverse_general<NeedNormal>(r,inv,balls,stage,t0,t1,h,interior,skip_static,test_emitter);
        if constexpr(room_has_screen) {
            if(stage!=0) intersect_room_screen<NeedNormal>(d.screen.box,r,inv,t0,h);
        }
        if(stage==2 && test_emitter) {
            const float t=emitter_hit(r,inv.y,t0,h.t);
            if(t<h.t) record(h,t,NeedNormal?Vec{0,-1,0}:Vec{},Lamp);
            if constexpr(phys_edge_lights_enabled) intersect_edge_lamps<NeedNormal>(r,t0,h);
        }
        bool test_balls=!((r.o.y>balls.box.b.y && r.d.y>=0.f) || (r.o.y<balls.box.a.y && r.d.y<=0.f));
        bool test_table=false;
        bool packed_ray=false;
#ifdef ACG_PACKED_ROOM
        bool checked_packed=false;
#endif
        float analytic_slate_t=0.f;
        if(test_balls) {
#ifdef ACG_PACKED_ROOM
            packed_ray=packed_inv_ray(inv);
            checked_packed=true;
            test_balls=packed_ray ? overlaps_finite(balls.box,r.o,inv,t0,h.t)
                                  : overlaps(balls.box,r,inv,t0,h.t);
#else
            test_balls=overlaps(balls.box,r,inv,t0,h.t);
#endif
        }
        if constexpr(room_has_table) {
            if(!(inv.y>0 && (r.o.y>=pocket_top || (r.o.y>=0 && clears_table_cross(r.o,inv,h.t))))) {
#ifdef ACG_PACKED_ROOM
                if(!checked_packed) packed_ray=packed_inv_ray(inv);
                test_table=packed_ray ? overlaps_finite(d.table_box,r.o,inv,t0,h.t)
                                      : overlaps(d.table_box,r,inv,t0,h.t);
#else
                test_table=overlaps(d.table_box,r,inv,t0,h.t);
#endif
                if(test_table && downward_hits_clear_slate(r.o,inv,t0,h.t,analytic_slate_t))
                    test_table=false;
            }
        }
        if(!test_balls && !test_table) {
            if(analytic_slate_t>0.f) {
                record(h,analytic_slate_t,NeedNormal?Vec{0,1,0}:Vec{},Felt,BoredBlock);
                return true;
            }
            return h.t<t1;
        }
        if(test_balls && !test_table && analytic_slate_t==0.f)
            return intersect_balls_only<NeedNormal>(r,inv,balls,stage,t0,t1,h,packed_ray);
        if(!test_balls && test_table) {
#ifdef ACG_PACKED_ROOM
            return intersect_table_static<NeedNormal>(room(),r,inv,stage,t0,h,packed_ray,t1,true);
#else
            return intersect_table_static<NeedNormal>(room(),r,inv,stage,t0,h,false,t1,true);
#endif
        }
        return intersect_interior_objects<NeedNormal>(r,inv,balls,stage,t0,t1,h,test_balls,test_table,packed_ray,analytic_slate_t);
    }
#endif
    h.t=t1;
    const bool ordered_interval=!isnan(t0) && !isnan(t1);
#if !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
    const bool miss_balls=ordered_interval && t0>=0.f && (
        (r.o.y>balls.box.b.y && r.d.y>=0.f) || (r.o.y<balls.box.a.y && r.d.y<=0.f));
#else
    constexpr bool miss_balls=false;
#endif
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    if(!miss_balls) {
        if(balls.tree && ordered_interval && packed_full_ray(r.o,inv)) {
            const PackedSlabs slabs{r.o,inv,t0};
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h,&slabs);
        } else {
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
        }
    }
#elif defined(ACG_PACKED_ROOM)
    const bool packed_ray=ordered_interval && packed_full_ray(r.o,inv);
    if(!miss_balls) {
        if(balls.tree && packed_ray) {
            const PackedSlabs slabs{r.o,inv,t0};
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h,&slabs);
        } else {
            intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
        }
    }
#else
    constexpr bool packed_ray=false;
    if(!miss_balls) intersect_balls<NeedNormal>(r,inv,balls,stage,t0,h);
#endif
    if(skip_static) return h.t<t1;
    const StaticScene &s=room();
    bool handled_static=false;
#ifndef ACG_NO_FAST_ROOM
    if constexpr(room_decomp_valid) {
        if(ordered_interval && t0>0 && inside_room_point(r.o)) {
            if(interior || intersect_room_shell<NeedNormal>(r,inv,t0,h)) {
                const RoomDecomposition& d=room_decomposition();
                if constexpr(room_has_screen) {
                    if(stage!=0) {
#ifndef ACG_NO_FAST_HOTPATH
                        intersect_room_screen<NeedNormal>(d.screen.box,r,inv,t0,h);
#else
                        primitive<NeedNormal>(d.screen,r,inv,t0,h);
#endif
                    }
                }
                if constexpr(room_has_table) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
                    if(!(inv.y>0 && (r.o.y>=pocket_top || (r.o.y>=0 && clears_table_center(r.o,inv,h.t))))) {
                        const bool pr=packed_full_ray(r.o,inv);
                        if(pr ? overlaps_finite(d.table_box,r.o,inv,t0,h.t)
                              : overlaps(d.table_box,r,inv,t0,h.t))
                            intersect_table_static<NeedNormal>(s,r,inv,stage,t0,h,pr);
                    }
#else
                    const bool skip_table=(inv.y>0 && (r.o.y>=pocket_top ||
                                          (r.o.y>=0 && clears_table_center(r.o,inv,h.t)))) ||
                                          !overlaps(d.table_box,r,inv,t0,h.t);
                    if(!skip_table) intersect_table_static<NeedNormal>(s,r,inv,stage,t0,h,packed_ray);
#endif
                }
                handled_static=true;
            }
        }
    }
#endif
    if(!handled_static) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        intersect_static_fallback<NeedNormal>(s,r,inv,stage,t0,h,interior,ordered_interval,
                                              ordered_interval && packed_full_ray(r.o,inv));
#else
        intersect_static_fallback<NeedNormal>(s,r,inv,stage,t0,h,interior,ordered_interval,packed_ray);
#endif
    }
    if(stage==2 && test_emitter) {
        const float t=emitter_hit(r,inv.y,t0,h.t);
        if(t<h.t) record(h,t,NeedNormal?Vec{0,-1,0}:Vec{},Lamp);
        if constexpr(phys_edge_lights_enabled) intersect_edge_lamps<NeedNormal>(r,t0,h);
    }
    return h.t<t1;
}

#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
static constexpr float room_stage2_upper_y=room_has_screen
    ? (host_room_decomp.screen.box.a.y<light_y?host_room_decomp.screen.box.a.y:light_y)
    : light_y;
static constexpr bool room_table_below_lamp=!room_has_table || host_room_decomp.table_box.b.y<light_y;

// Ultra-compact 0-stack-frame stage-2 bounce ray intersector (t1=far_t, interior=false,
// skip_static=false, test_emitter=true, inv=invdir(r.d) -> |inv| <= 1e20 < 2^67).
ACG_HD ACG_NOINLINE inline bool intersect_bounce_stage2(const Ray& r,const Balls& balls,float t0,Hit& h) {
    const Vec ro=r.o, rd=r.d;
    const Vec inv=invdir(rd);
    if constexpr(room_decomp_valid) {
        const RoomDecomposition& d=room_decomposition();
        const bool fast_ok=room_table_below_lamp && balls.inside_room && balls.box.b.y<room_stage2_upper_y &&
                           (t0>0.f) && inside_room_point(ro);
        if(ACG_UNLIKELY(!fast_ok))
            return intersect_with_inverse_general<true>(r,inv,balls,2,t0,far_t,h,false,false,true);
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        // Register-resident room/screen/lamp hit tracking eliminates mid-function stores to Hit& h
        // and pointer-alias reloads of Ray& r while remaining 100% bit-identical to intersect_room_shell.
        const float32x4_t iv={inv.x,inv.y,inv.z,0.f};
        const float32x4_t rov={ro.x,ro.y,ro.z,0.f};
        const float32x4_t bmin={room_min_x,room_min_y,room_min_z,0.f};
        const float32x4_t bmax={room_max_x,room_max_y,room_max_z,0.f};
        const float32x4_t bnd=vbslq_f32(vcgtq_f32(iv,vdupq_n_f32(0.f)),bmax,bmin);
        const float32x4_t tv=vmulq_f32(vsubq_f32(bnd,rov),iv);
        const float tx=vgetq_lane_f32(tv,0), ty=vgetq_lane_f32(tv,1), tz=vgetq_lane_f32(tv,2);
        const bool y_lt=ty<tx;
        const float txy=y_lt?ty:tx;
        const float inv_xy=y_lt?inv.y:inv.x;
        const int ax_xy=y_lt?1:0;
        const bool z_lt=tz<txy;
        const float best_t=z_lt?tz:txy;
        const float best_inv=z_lt?inv.z:inv_xy;
        const int best_axis=z_lt?2:ax_xy;
        int best_face=(best_axis<<1)|(best_inv>0.f?1:0);
        if(ACG_UNLIKELY((ty==tx) | (tz==txy))) {
            const int fx=inv.x>0?1:0, fy=inv.y>0?3:2, fz=inv.z>0?5:4;
            best_face=fx;
            float bt=tx;
            if(ty<bt || (ty==bt && d.face_rank[fy]<d.face_rank[best_face])) { bt=ty; best_face=fy; }
            if(tz<bt || (tz==bt && d.face_rank[fz]<d.face_rank[best_face])) { best_face=fz; }
        }
        if(ACG_UNLIKELY(!(best_t>t0))) {
            h.t=far_t;
            return intersect_with_inverse_general<true>(r,inv,balls,2,t0,far_t,h,false,false,true);
        }
        float ht=far_t;
        int hit_tag=-1;
        if(ACG_LIKELY(best_t<far_t)) {
            ht=best_t;
            hit_tag=best_face;
        }
        if constexpr(room_has_screen) {
            const Box sb=d.screen.box;
            const float st=(sb.b.z-ro.z)*inv.z;
            float32x2_t vxy;
            {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                vxy=vadd_f32(float32x2_t{ro.x,ro.y},vmul_f32(float32x2_t{rd.x,rd.y},vdup_n_f32(st)));
            }
            const uint32x2_t ok=vand_u32(vcge_f32(vxy,float32x2_t{sb.a.x,sb.a.y}),
                                         vcle_f32(vxy,float32x2_t{sb.b.x,sb.b.y}));
            if(ACG_UNLIKELY(vget_lane_u64(vreinterpret_u64_u32(ok),0)==~0ull)) {
                if(st>t0 && st<ht && !(fabsf(rd.z)<1.e-12f)) {
                    ht=st;
                    hit_tag=6;
                }
            }
        }
        {
            const float lt=emitter_hit(Ray{ro,rd},inv.y,t0,ht);
            if(lt<ht) {
                ht=lt;
                hit_tag=7;
            }
        }
        bool test_balls=!((ro.y>balls.box.b.y && rd.y>=0.f) || (ro.y<balls.box.a.y && rd.y<=0.f));
        if(test_balls)
            test_balls=overlaps_finite(balls.box,ro,inv,t0,ht);
        bool test_table=false;
        float analytic_slate_t=0.f;
        if constexpr(room_has_table) {
            if(!(inv.y>0 && (ro.y>=pocket_top || (ro.y>=0 && clears_table_cross(ro,inv,ht))))) {
                test_table=overlaps_finite(d.table_box,ro,inv,t0,ht);
                if(test_table && downward_hits_clear_slate(ro,inv,t0,ht,analytic_slate_t))
                    test_table=false;
            }
        }
        auto flush_hit=[&]() {
            if(hit_tag<6) {
                if(ACG_LIKELY(hit_tag>=0)) {
                    const ShellFace& f=k_shell_faces[hit_tag];
                    record(h,ht,{f.nx,f.ny,f.nz},static_cast<Surface>(f.mat),Block);
                } else {
                    h.t=far_t;
                }
            } else if(hit_tag==6) {
                record(h,ht,{0,0,1},Grille);
            } else {
                record(h,ht,{0,-1,0},Lamp);
            }
        };
        if(!test_balls && !test_table) {
            if constexpr(phys_edge_lights_enabled) {
                flush_hit();
                intersect_edge_lamps<true>(r,t0,h);
                if(analytic_slate_t>0.f && analytic_slate_t<h.t)
                    record(h,analytic_slate_t,{0,1,0},Felt,BoredBlock);
                return h.t<far_t;
            }
            if(analytic_slate_t>0.f) {
                record(h,analytic_slate_t,{0,1,0},Felt,BoredBlock);
                return true;
            }
            flush_hit();
            return ht<far_t;
        }
        flush_hit();
        if constexpr(phys_edge_lights_enabled) intersect_edge_lamps<true>(r,t0,h);
        if(test_balls && !test_table && analytic_slate_t==0.f)
            return intersect_balls_only<true>(r,inv,balls,2,t0,far_t,h,true);
        if(!test_balls && test_table)
            return intersect_table_static<true>(room(),r,inv,2,t0,h,true,far_t,true);
        return intersect_interior_objects<true>(r,inv,balls,2,t0,far_t,h,test_balls,test_table,true,analytic_slate_t);
#else
        h.t=far_t;
        if(ACG_UNLIKELY(!intersect_room_shell<true>(r,inv,t0,h)))
            return intersect_with_inverse_general<true>(r,inv,balls,2,t0,far_t,h,false,false,true);
        if constexpr(room_has_screen)
            intersect_room_screen<true>(d.screen.box,r,inv,t0,h);
        {
            const float t=emitter_hit(r,inv.y,t0,h.t);
            if(t<h.t) record(h,t,{0,-1,0},Lamp);
            if constexpr(phys_edge_lights_enabled) intersect_edge_lamps<true>(r,t0,h);
        }
        bool test_balls=!((ro.y>balls.box.b.y && rd.y>=0.f) || (ro.y<balls.box.a.y && rd.y<=0.f));
        if(test_balls)
            test_balls=overlaps(balls.box,r,inv,t0,h.t);
        bool test_table=false;
        float analytic_slate_t=0.f;
        if constexpr(room_has_table) {
            if(!(inv.y>0 && (ro.y>=pocket_top || (ro.y>=0 && clears_table_cross(ro,inv,h.t))))) {
                test_table=overlaps(d.table_box,r,inv,t0,h.t);
                if(test_table && downward_hits_clear_slate(ro,inv,t0,h.t,analytic_slate_t))
                    test_table=false;
            }
        }
        if(!test_balls && !test_table) {
            if(analytic_slate_t>0.f) {
                record(h,analytic_slate_t,{0,1,0},Felt,BoredBlock);
                return true;
            }
            return h.t<far_t;
        }
        if(test_balls && !test_table && analytic_slate_t==0.f)
            return intersect_balls_only<true>(r,inv,balls,2,t0,far_t,h,false);
        if(!test_balls && test_table)
            return intersect_table_static<true>(room(),r,inv,2,t0,h,false,far_t,true);
        return intersect_interior_objects<true>(r,inv,balls,2,t0,far_t,h,test_balls,test_table,false,analytic_slate_t);
#endif
    }
    return intersect_with_inverse<true>(r,inv,balls,2,t0,far_t,h);
}
#endif

ACG_HD inline bool intersect(Ray r,const Balls &balls,int stage,float t0,float t1,Hit &h) {
    const Vec inv=invdir(r.d);
#if !defined(__CUDACC__) && !defined(__CUDA__)
    if constexpr(overhead_slate_clear) {
        constexpr float inset=.02f;
        static_assert(camera_height*max_overhead_lateral_speed/min_overhead_downward_speed < inset);
        if(r.d.y< -min_overhead_downward_speed && r.d.y>=-1.01f &&
           r.o.y>0 && r.o.y<=camera_height && t0>0) {
            const float depth=(0.f-r.o.y)*inv.y;
            // At this height and slope the ray travels less than 2 cm in X/Z.
            const bool clear=fabsf(r.d.x)<=max_overhead_lateral_speed &&
                fabsf(r.d.z)<=max_overhead_lateral_speed &&
                fabsf(r.o.x)<table_clear_x-inset && fabsf(r.o.z)<table_clear_z-inset;
            if(clear && depth>t0 && depth<t1) {
                h.t=t1;
                intersect_balls<true,true>(r,inv,balls,stage,t0,h);
                // Balls keep priority when their hit is exactly at slate depth.
                if(depth<h.t) record(h,depth,{0,1,0},Felt);
                return true;
            }
        }
    }
#endif
    return intersect_with_inverse(r,inv,balls,stage,t0,t1,h);
}

// The certified volume is convex. If the origin and slate hit lie inside
// it, there is no room geometry to test before the slate. The inset covers
// floating-point error when reconstructing the endpoint.
ACG_HD inline float primary_slate_depth(Ray r,float inverse_y,float t0,float t1) {
    constexpr float x=table_clear_x-.001f,z=table_clear_z-.001f;
    if(!primary_slate_clear || !(r.d.y<-.9f && r.d.y>=-1.01f &&
         r.o.y>0 && r.o.y<=primary_slate_height && t0>0 &&
         fabsf(r.o.x)<x && fabsf(r.o.z)<z)) return t1;
    const float t=(0.f-r.o.y)*inverse_y;
    if(!(t>t0 && t<t1 && fabsf(r.o.x+r.d.x*t)<x && fabsf(r.o.z+r.d.z*t)<z))
        return t1;
    return t;
}

ACG_HD inline float primary_slate_depth_lazy(Ray r,float t0,float t1) {
    constexpr float x=table_clear_x-.001f,z=table_clear_z-.001f;
    if(!primary_slate_clear || !(r.d.y<-.9f && r.d.y>=-1.01f &&
         r.o.y>0 && r.o.y<=primary_slate_height && t0>0 &&
         fabsf(r.o.x)<x && fabsf(r.o.z)<z)) return t1;
    // r.d.y in [-1.01, -0.9) guarantees |r.d.y| >> 1e-20, so 1.f/r.d.y matches recip(r.d.y) bit-for-bit.
    const float t=(0.f-r.o.y)*(1.f/r.d.y);
    if(!(t>t0 && t<t1 && fabsf(r.o.x+r.d.x*t)<x && fabsf(r.o.z+r.d.z*t)<z))
        return t1;
    return t;
}

ACG_HD inline float primary_slate_cross_depth_lazy(Ray r,float t0,float t1) {
    if constexpr(!primary_slate_cross_clear) return primary_slate_depth_lazy(r,t0,t1);
    if(!(r.d.y<-.9f && r.d.y>=-1.01f &&
         r.o.y>pocket_top && r.o.y<=primary_slate_height && t0>0.f &&
         r.o.z>primary_slate_screen_clear_z && inside_room_point(r.o)))
        return t1;
    // r.d.y in [-1.01, -0.9) guarantees |r.d.y| >> 1e-20, so 1.f/r.d.y matches recip(r.d.y) bit-for-bit.
    const float inv_y=1.f/r.d.y;
    const float t=(0.f-r.o.y)*inv_y;
    if(!(t>t0 && t<t1)) return t1;
    const float x0=r.o.x+r.d.x*t;
    const float z0=r.o.z+r.d.z*t;
    if(!(fabsf(z0)<clear_cross_z1)) return t1;
    const float t_top=(pocket_top-r.o.y)*inv_y;
    const float x1=r.o.x+r.d.x*t_top;
    const float z1=r.o.z+r.d.z*t_top;
    const float minx=lo(x0,x1), maxx=hi(x0,x1);
    const float minz=lo(z0,z1), maxz=hi(z0,z1);
    if(minx>-clear_cross_x0 && maxx<clear_cross_x0 && minz>-clear_cross_z0 && maxz<clear_cross_z0)
        return t;
    if(minz>-clear_cross_z1 && maxz<clear_cross_z1 &&
       ((minx>clear_cross_side_x && maxx<clear_cross_corner_x) ||
        (minx>-clear_cross_corner_x && maxx<-clear_cross_side_x)))
        return t;
    return t1;
}

ACG_HD inline int acg_ctz32(uint32_t m) {
#if defined(__CUDA_ARCH__)
    return __ffs(static_cast<int>(m)) - 1;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(m);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, m);
    return static_cast<int>(idx);
#else
    int i = 0;
    while ((m & 1u) == 0u) { m >>= 1; ++i; }
    return i;
#endif
}

ACG_HD inline int acg_popcount32(uint32_t m) {
#if defined(__CUDA_ARCH__)
    return __popc(m);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(m);
#else
    int n = 0;
    for (; m; m &= m - 1u) ++n;
    return n;
#endif
}

#ifdef ACG_PRIMARY_ROOT_REJECT
// For a camera ray with a certified slate hit, project the ball root's
// height interval onto the slate. The inset covers binary32 slab rounding.
ACG_HD inline bool misses_primary_ball_root(Ray ray,float depth,float inverse_y,const Balls& balls) {
    const Box box=balls.tree?ball_bvh_detail::load_box(balls.tree->box[0]):balls.box;
    constexpr float height=.060f;
    if(!(box.a.y>=-height && box.b.y<=height &&
         fabsf(ray.d.x)<=1.f && fabsf(ray.d.z)<=1.f)) return false;
    const float reach=height*(-inverse_y);
    const float x=ray.o.x+depth*ray.d.x;
    const float margin_x=reach*fabsf(ray.d.x)+.001f;
    if(x<box.a.x-margin_x || x>box.b.x+margin_x) return true;
    const float z=ray.o.z+depth*ray.d.z;
    const float margin_z=reach*fabsf(ray.d.z)+.001f;
    return z<box.a.z-margin_z || z>box.b.z+margin_z;
}
#endif

ACG_HD inline bool intersect_primary_static(Ray r,int stage,float t0,float t1,Hit &h) {
    const Vec inv=invdir(r.d);
#ifndef ACG_NO_PRIMARY_SLATE
    if(stage==2) {
        const float depth=primary_slate_depth(r,inv.y,t0,t1);
        if(depth<t1) {
            record(h,depth,{0,1,0},Felt,BoredBlock);
            return true;
        }
    }
#endif
    h.t=t1;
    const StaticScene &s=room();
    bool handled_static=false;
    const bool ordered_interval=!isnan(t0) && !isnan(t1);
#ifdef ACG_PACKED_ROOM
    const bool packed_ray=ordered_interval && packed_full_ray(r.o,inv);
#else
    constexpr bool packed_ray=false;
#endif
#ifndef ACG_NO_FAST_ROOM
    if constexpr(room_decomp_valid) {
        if(ordered_interval && t0>0 && inside_room_point(r.o)) {
            if(intersect_room_shell<true>(r,inv,t0,h)) {
                const RoomDecomposition& d=room_decomposition();
                if constexpr(room_has_screen) {
                    if(stage!=0) intersect_room_screen<true>(d.screen.box,r,inv,t0,h);
                }
                if constexpr(room_has_table) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
                    const bool skip_table=(inv.y>0 && (r.o.y>=pocket_top ||
                                          (r.o.y>=0 && clears_table_center(r.o,inv,h.t)))) ||
                                          !overlaps_finite(d.table_box,r.o,inv,t0,h.t);
#else
                    const bool skip_table=(inv.y>0 && (r.o.y>=pocket_top ||
                                          (r.o.y>=0 && clears_table_center(r.o,inv,h.t)))) ||
                                          !overlaps(d.table_box,r,inv,t0,h.t);
#endif
                    if(!skip_table) {
                        float analytic_t=0.f;
                        int rail_shape=0;
                        if(downward_hits_clear_timber_top(r.o,r.d,inv,t0,h.t,analytic_t,rail_shape))
                            record(h,analytic_t,{0,1,0},Timber,rail_shape);
                        else if(downward_hits_clear_slate(r.o,inv,t0,h.t,analytic_t))
                            record(h,analytic_t,{0,1,0},Felt,BoredBlock);
                        else
                            intersect_table_static<true>(s,r,inv,stage,t0,h,packed_ray);
                    }
                }
                handled_static=true;
            }
        }
    }
#endif
    if(!handled_static)
        intersect_static_fallback<true>(s,r,inv,stage,t0,h,false,ordered_interval,packed_ray);
    if(stage==2) {
        const float t=emitter_hit(r,inv.y,t0,h.t);
        if(t<h.t) record(h,t,{0,-1,0},Lamp);
        if constexpr(phys_edge_lights_enabled) intersect_edge_lamps<true>(r,t0,h);
    }
    return h.t<t1;
}

#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
ACG_HD ACG_NOINLINE inline bool intersect_primary_table_tail(const Ray& r,Vec inv,int stage,float t0,float t1,
                                                             Hit &h,bool packed_ray) {
    intersect_table_static<true>(room(),r,inv,stage,t0,h,packed_ray);
    return h.t<t1;
}

ACG_HD ACG_NOINLINE inline bool intersect_primary_static_fallback(const Ray& r,int stage,float t0,float t1,Hit &h) {
    return intersect_primary_static(r,stage,t0,t1,h);
}

// Ball-free primary static intersection for tiles certified empty by PrimaryBallTileGrid.
// Structured as a 0-stack-frame leaf via tail calls, matching intersect_with_inverse<true>.
ACG_HD ACG_NOINLINE inline bool intersect_primary_static_fast(Ray r,Vec inv,int stage,float t0,float t1,Hit &h) {
    if constexpr(room_decomp_valid) {
        const bool ordered_interval=!isnan(t0) && !isnan(t1);
        if(!ACG_UNLIKELY(!ordered_interval || !(t0>0) || !inside_room_point(r.o))) {
            h.t=t1;
            if(!ACG_UNLIKELY(!intersect_room_shell<true>(r,inv,t0,h))) {
                const RoomDecomposition& d=room_decomposition();
                if constexpr(room_has_screen) {
                    if(stage!=0) intersect_room_screen<true>(d.screen.box,r,inv,t0,h);
                }
                if(ACG_UNLIKELY(stage==2 && !(r.o.y<light_y && r.d.y<=0.f))) {
                    const float t=emitter_hit(r,inv.y,t0,h.t);
                    if(t<h.t) record(h,t,{0,-1,0},Lamp);
                }
                if constexpr(phys_edge_lights_enabled) {
                    if(stage==2) intersect_edge_lamps<true>(r,t0,h);
                }
                if constexpr(room_has_table) {
                    if(!(inv.y>0 && (r.o.y>=pocket_top || (r.o.y>=0 && clears_table_cross(r.o,inv,h.t))))) {
#ifdef ACG_PACKED_ROOM
                        const bool pr=packed_inv_ray(inv);
                        const bool hit_table=pr ? overlaps_finite(d.table_box,r.o,inv,t0,h.t)
                                                : overlaps(d.table_box,r,inv,t0,h.t);
#else
                        const bool pr=false;
                        const bool hit_table=overlaps(d.table_box,r,inv,t0,h.t);
#endif
                        if(hit_table) {
                            float analytic_t=0.f;
                            int rail_shape=0;
                            if(downward_hits_clear_timber_top(r.o,r.d,inv,t0,h.t,analytic_t,rail_shape)) {
                                record(h,analytic_t,{0,1,0},Timber,rail_shape);
                                return true;
                            }
                            if(downward_hits_clear_slate(r.o,inv,t0,h.t,analytic_t)) {
                                record(h,analytic_t,{0,1,0},Felt,BoredBlock);
                                return true;
                            }
                            return intersect_primary_table_tail(r,inv,stage,t0,t1,h,pr);
                        }
                    }
                }
                return h.t<t1;
            }
        }
    }
    return intersect_primary_static_fallback(r,stage,t0,t1,h);
}
#endif

ACG_HD inline bool intersect_primary_masked(Ray r,const Balls &balls,int stage,float t0,float t1,Hit &h,
                                            [[maybe_unused]] uint32_t primary_ball_mask) {
#if !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
    if(primary_ball_mask==0u) {
#ifndef ACG_NO_PRIMARY_SLATE
        if(stage==2) {
            const float depth=primary_slate_cross_depth_lazy(r,t0,t1);
            if(depth<t1) {
                record(h,depth,{0,1,0},Felt,BoredBlock);
                return true;
            }
            const Vec inv=invdir(r.d);
#ifndef ACG_NO_FAST_ROOM
            return intersect_primary_static_fast(r,inv,stage,t0,t1,h);
#else
            (void)inv;
            return intersect_primary_static(r,stage,t0,t1,h);
#endif
        }
#endif
        const Vec inv=invdir(r.d);
#if !defined(__CUDACC__) && !defined(__CUDA__)
        if constexpr(overhead_slate_clear) {
            constexpr float inset=.02f;
            if(r.d.y<-min_overhead_downward_speed && r.d.y>=-1.01f &&
               r.o.y>0 && r.o.y<=camera_height && t0>0) {
                const float depth=(0.f-r.o.y)*inv.y;
                const bool clear=fabsf(r.d.x)<=max_overhead_lateral_speed &&
                    fabsf(r.d.z)<=max_overhead_lateral_speed &&
                    fabsf(r.o.x)<table_clear_x-inset && fabsf(r.o.z)<table_clear_z-inset;
                if(clear && depth>t0 && depth<t1) {
                    record(h,depth,{0,1,0},Felt);
                    return true;
                }
            }
        }
#endif
#ifndef ACG_NO_FAST_ROOM
        return intersect_primary_static_fast(r,inv,stage,t0,t1,h);
#else
        return intersect_primary_static(r,stage,t0,t1,h);
#endif
    }
#endif
#ifndef ACG_NO_PRIMARY_SLATE
    if(stage==2) {
#if !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
        if(primary_ball_mask!=0xffffu) {
            const float depth=primary_slate_cross_depth_lazy(r,t0,t1);
            if(depth<t1) {
                h.t=t1;
                if(acg_popcount32(primary_ball_mask)<=4) {
                    for(uint32_t m=primary_ball_mask;m;m&=m-1u)
                        intersect_ball_slot<true>(balls,r,acg_ctz32(m),stage,t0,h);
                } else {
                    const Vec inv=invdir(r.d);
                    intersect_balls(r,inv,balls,stage,t0,h);
                }
                if(depth<h.t) record(h,depth,{0,1,0},Felt,BoredBlock);
                return true;
            }
            const Vec inv=invdir(r.d);
            return intersect_with_inverse(r,inv,balls,stage,t0,t1,h);
        }
#endif
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        const Vec inv=invdir(r.d);
        const float inverse_y=inv.y;
        const float depth=primary_slate_depth(r,inverse_y,t0,t1);
#ifdef ACG_PRIMARY_ROOT_REJECT
        if(depth<t1 && misses_primary_ball_root(r,depth,inverse_y,balls)) {
            record(h,depth,{0,1,0},Felt,BoredBlock);
            return true;
        }
#endif
#else
        const float inverse_y=recip(r.d.y);
        const float depth=primary_slate_depth(r,inverse_y,t0,t1);
#ifdef ACG_PRIMARY_ROOT_REJECT
        if(depth<t1 && misses_primary_ball_root(r,depth,inverse_y,balls)) {
            record(h,depth,{0,1,0},Felt,BoredBlock);
            return true;
        }
#endif
        const Vec inv={recip(r.d.x),inverse_y,recip(r.d.z)};
#endif
        if(depth<t1) {
            h.t=t1;
            intersect_balls(r,inv,balls,stage,t0,h);
            if(depth<h.t) record(h,depth,{0,1,0},Felt,BoredBlock);
            return true;
        }
        return intersect_with_inverse(r,inv,balls,stage,t0,t1,h);
    }
#endif
    return intersect(r,balls,stage,t0,t1,h);
}

ACG_HD inline bool intersect_primary(Ray r,const Balls &balls,int stage,float t0,float t1,Hit &h) {
    return intersect_primary_masked(r,balls,stage,t0,t1,h,0xffffu);
}

// Original openwork motif, evaluated identically on camera, bounce and shadow
// rays. A partially covered inner tracery illustrates non-binary alpha as well.
ACG_HD ACG_ALWAYS_INLINE float coverage(Vec p) {
#ifdef ACG_OPAQUE_MASK
    return 1;
#endif
    float x=p.x-.635f,y=p.y-.118f;
    if(x<.008f || y<.008f || x>.314f || y>.140f) return 1;
    float u=fabsf(fract(x/.046f)-.5f),v=fabsf(fract(y/.046f)-.5f);
    if(u+v>.69f || fabsf(u+v-.52f)<.051f) return 1;
    return u*u+v*v<.019f?.65f:0.f;
}
ACG_HD inline int number_for(int i) {
    // Eight in the middle; stripes and solids on opposite rear corners.
    switch(i) { case 2:return 11; case 11:return 2; case 5:return 8; case 8:return 5;
                case 4:return 13; case 13:return 4; default:return i; }
}
ACG_HD inline Vec pigment(int n) {
    if(n==0) return {.93f,.858f,.707f}; if(n==8) return {.011f,.014f,.019f};
    switch((n-1)%8) {
        case 0:return {.94f,.56f,.034f}; case 1:return {.025f,.105f,.55f};
        case 2:return {.68f,.034f,.036f}; case 3:return {.231f,.055f,.37f};
        case 4:return {.89f,.196f,.021f}; case 5:return {.025f,.305f,.133f};
        default:return {.37f,.040f,.054f};
    }
}
// Roll off periodic detail before its phase spans a full pixel cycle.
ACG_HD constexpr float texture_band(float phase_halfwidth) {
    const float t=clamp((pi-phase_halfwidth)*(1.5f/pi),0,1);
    return t*t*(3-2*t);
}
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
inline float32x4_t texture_band4(float32x4_t phw) {
    const float32x4_t t0=vmulq_n_f32(vsubq_f32(vdupq_n_f32(pi),phw),1.5f/pi);
    const float32x4_t t=vminnmq_f32(vmaxnmq_f32(t0,vdupq_n_f32(0.f)),vdupq_n_f32(1.f));
    return vmulq_f32(vmulq_f32(t,t),vfmaq_f32(vdupq_n_f32(3.f),vdupq_n_f32(-2.f),t));
}
#endif

ACG_HD inline float grain(Vec p,float footprint=0) {
    const float b_rings=texture_band(150*footprint);
    if(b_rings==0.f) return .53f;
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH)
    if(fabsf(p.x)<=25.f && fabsf(p.y)<=60.f && fabsf(p.z)<=25.f) {
        const float32x4_t bend_s=fast_sincos_rad_bounded4(float32x4_t{7.1f*p.x+2.9f*p.z,17.3f*p.x+7.f*p.y,0.f,0.f}).s;
        const float bend=2.8f*vgetq_lane_f32(bend_s,0)+1.5f*vgetq_lane_f32(bend_s,1);
        const float b_lines=texture_band(330*footprint);
        const float b_pores=texture_band(660*footprint);
        const float32x4_t det_s=fast_sincos_rad_bounded4(
            float32x4_t{96.f*p.z+59.f*p.y+bend,239.f*p.z+123.f*p.y+2.3f*bend,611.f*p.z+2.f*bend,0.f}).s;
        const float sum=.53f+.27f*b_rings*vgetq_lane_f32(det_s,0)+
                        .12f*b_lines*vgetq_lane_f32(det_s,1)+
                        .06f*b_pores*vgetq_lane_f32(det_s,2);
        return clamp(sum,0,1);
    }
#endif
    const float bend=2.8f*fast_sin_rad(7.1f*p.x+2.9f*p.z)+1.5f*fast_sin_rad(17.3f*p.x+7*p.y);
    float sum=.53f+.27f*b_rings*fast_sin_rad(96*p.z+59*p.y+bend);
    const float b_lines=texture_band(330*footprint);
    if(b_lines>0.f) sum+=.12f*b_lines*fast_sin_rad(239*p.z+123*p.y+2.3f*bend);
    const float b_pores=texture_band(660*footprint);
    if(b_pores>0.f) sum+=.06f*b_pores*fast_sin_rad(611*p.z+2*bend);
    return clamp(sum,0,1);
}

// The signal modulates the finish. Its slope is scaled by the height in metres.
struct Relief { float height; Vec gradient; };

ACG_HD inline Relief relief_wave(Vec p,Vec frequency,float footprint,float depth,Vec normal={}) {
    const Vec tangent=frequency-normal*dot(frequency,normal);
    const float band=texture_band((fabsf(tangent.x)+fabsf(tangent.y)+fabsf(tangent.z))*footprint);
    if(band==0) return {};
    const float phase=dot(p,frequency);
    const SinCos sc=fast_sincos_rad(phase);
    return {band*sc.s,frequency*(band*depth*sc.c)};
}

ACG_HD inline Relief relief_wave_bounded(Vec p,Vec frequency,float footprint,float depth,Vec normal={}) {
    const Vec tangent=frequency-normal*dot(frequency,normal);
    const float band=texture_band((fabsf(tangent.x)+fabsf(tangent.y)+fabsf(tangent.z))*footprint);
    if(band==0) return {};
    const float phase=dot(p,frequency);
#if !defined(__CUDA_ARCH__) && !defined(ACG_NO_INLINE_TRIG)
    const SinCos sc=fast_sincos_rad_bounded(phase);
#else
    const SinCos sc=fast_sincos_rad(phase);
#endif
    return {band*sc.s,frequency*(band*depth*sc.c)};
}

ACG_HD inline Relief cloth_weave(Vec p,bool end,float footprint,Vec normal={0,1,0}) {
    const Vec yarn=end?Vec{p.z,p.y,p.x}:p;
    const Vec yarn_normal=end?Vec{normal.z,normal.y,normal.x}:normal;
    if constexpr(felt_micro_weave_enabled) {
        // Stricter anti-aliasing + subtle 0.15x worsted-wool relief eliminates corduroy moire while preserving close-up nap.
        const float fp = 1.6f * footprint;
        const Relief warp=relief_wave_bounded(yarn,{495,240,188},fp,.000048f,yarn_normal);
        const Relief weft=relief_wave_bounded(yarn,{171,260,-540},fp,.000036f,yarn_normal);
        const Vec slope=warp.gradient+weft.gradient;
        return {.62f*warp.height+.38f*weft.height,end?Vec{slope.z,slope.y,slope.x}:slope};
    } else {
        const Relief warp=relief_wave_bounded(yarn,{495,240,188},footprint,.00032f,yarn_normal);
        const Relief weft=relief_wave_bounded(yarn,{171,260,-540},footprint,.00024f,yarn_normal);
        const Vec slope=warp.gradient+weft.gradient;
        return {.62f*warp.height+.38f*weft.height,end?Vec{slope.z,slope.y,slope.x}:slope};
    }
}

ACG_HD inline float wood_lattice(int along,int across) {
    const uint32_t key=uint32_t(along)*0x9e3779b9u^uint32_t(across)*0x85ebca6bu;
    return float(hash32(key)>>8)*0x1p-23f-1;
}

template<bool NeedGrad=true>
ACG_HD inline Relief wood_band(float along,float across) {
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x2_t aa={along,across};
    const int32x2_t ij=vcvt_s32_f32(vrndm_f32(aa));
    const float32x2_t uv=vsub_f32(aa,vcvt_f32_s32(ij));
    const uint32x2_t mul_c={0x9e3779b9u,0x85ebca6bu};
    const uint32x2_t kl0=vmul_u32(vreinterpret_u32_s32(ij),mul_c);
    const uint32x2_t kl1=vadd_u32(kl0,mul_c);
    const uint32x2_t k01=vzip1_u32(kl0,kl1);
    const uint32x4_t kv=vcombine_u32(k01,k01);
    const uint32x4_t lv=vcombine_u32(vdup_lane_u32(kl0,1),vdup_lane_u32(kl1,1));
    const uint32x4_t keys=veorq_u32(kv,lv);
    const float32x4_t vals=vsubq_f32(
        vcvtq_n_f32_u32(vshrq_n_u32(hash32x4(keys),8),23),
        vdupq_n_f32(1.f));
    const float a=vgetq_lane_f32(vals,0),b=vgetq_lane_f32(vals,1);
    const float c=vgetq_lane_f32(vals,2),d=vgetq_lane_f32(vals,3);
    const float u=vget_lane_f32(uv,0),v=vget_lane_f32(uv,1);
    const float x=u*u*(3-2*u),z=v*v*(3-2*v);
    const float lower=a+(b-a)*x,upper=c+(d-c)*x;
    if constexpr(!NeedGrad) return {lower+(upper-lower)*z,{}};
    return {lower+(upper-lower)*z,
            {6*u*(1-u)*((b-a)*(1-z)+(d-c)*z),0,6*v*(1-v)*(upper-lower)}};
#else
    const int i=int(floorf(along)),j=int(floorf(across));
    const float u=along-i,v=across-j;
    const float a=wood_lattice(i,j),b=wood_lattice(i+1,j);
    const float c=wood_lattice(i,j+1),d=wood_lattice(i+1,j+1);
    const float x=u*u*(3-2*u),z=v*v*(3-2*v);
    const float lower=a+(b-a)*x,upper=c+(d-c)*x;
    if constexpr(!NeedGrad) return {lower+(upper-lower)*z,{}};
    return {lower+(upper-lower)*z,
            {6*u*(1-u)*((b-a)*(1-z)+(d-c)*z),0,6*v*(1-v)*(upper-lower)}};
#endif
}

ACG_HD inline Relief rail_grain(Vec p,float footprint,Vec normal) {
    // Thin, irregular latewood streaks follow a slower warp along the board.
    const Relief warp=wood_band(3*p.x,14*p.z);
    const float cross=p.z+.42f*p.y+.019f*warp.height;
    const Vec cross_gradient={.057f*warp.gradient.x,.42f,1+.266f*warp.gradient.z};
    float along_extent, cross_extent;
    if(normal.x==0.f && normal.y==1.f && normal.z==0.f) {
        along_extent=2*pi*footprint;
        cross_extent=2*pi*footprint*(fabsf(cross_gradient.x)+fabsf(cross_gradient.z));
    } else {
        const auto tangent_extent=[normal](Vec gradient) {
            const Vec tangent=gradient-normal*dot(gradient,normal);
            return fabsf(tangent.x)+fabsf(tangent.y)+fabsf(tangent.z);
        };
        along_extent=2*pi*footprint*tangent_extent({1,0,0});
        cross_extent=2*pi*footprint*tangent_extent(cross_gradient);
    }
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t filters=texture_band4(float32x4_t{
        6*along_extent+47*cross_extent,
        16*along_extent+232*cross_extent,
        73*along_extent+660*cross_extent,
        0.f});
    const float figure_filter=vgetq_lane_f32(filters,0);
    const float growth_filter=vgetq_lane_f32(filters,1);
    const float pore_filter=vgetq_lane_f32(filters,2);
    Relief figure{}, growth{};
    if(figure_filter>0.f && growth_filter>0.f) {
        const float32x4_t aa4={6*p.x,47*cross,16*p.x,232*cross};
        const int32x4_t ij4=vcvtq_s32_f32(vrndmq_f32(aa4));
        const float32x4_t uv4=vsubq_f32(aa4,vcvtq_f32_s32(ij4));
        const uint32x4_t mul4={0x9e3779b9u,0x85ebca6bu,0x9e3779b9u,0x85ebca6bu};
        const uint32x4_t kl0=vmulq_u32(vreinterpretq_u32_s32(ij4),mul4);
        const uint32x4_t kl1=vaddq_u32(kl0,mul4);
        const uint32x2_t kl0_lo=vget_low_u32(kl0), kl1_lo=vget_low_u32(kl1);
        const uint32x2_t kl0_hi=vget_high_u32(kl0), kl1_hi=vget_high_u32(kl1);
        const uint32x2_t k01_f=vzip1_u32(kl0_lo,kl1_lo);
        const uint32x2_t k01_g=vzip1_u32(kl0_hi,kl1_hi);
        uint32x4_t kf=veorq_u32(vcombine_u32(k01_f,k01_f),
                                vcombine_u32(vdup_lane_u32(kl0_lo,1),vdup_lane_u32(kl1_lo,1)));
        uint32x4_t kg=veorq_u32(vcombine_u32(k01_g,k01_g),
                                vcombine_u32(vdup_lane_u32(kl0_hi,1),vdup_lane_u32(kl1_hi,1)));
        // Interleaved dual hash32x4 for 2x NEON ILP (exact bit-for-bit match with hash32x4).
        const uint32x4_t c1=vdupq_n_u32(0x7feb352du), c2=vdupq_n_u32(0x846ca68bu);
        kf=veorq_u32(kf,vshrq_n_u32(kf,16)); kg=veorq_u32(kg,vshrq_n_u32(kg,16));
        kf=vmulq_u32(kf,c1);                 kg=vmulq_u32(kg,c1);
        kf=veorq_u32(kf,vshrq_n_u32(kf,15)); kg=veorq_u32(kg,vshrq_n_u32(kg,15));
        kf=vmulq_u32(kf,c2);                 kg=vmulq_u32(kg,c2);
        kf=veorq_u32(kf,vshrq_n_u32(kf,16)); kg=veorq_u32(kg,vshrq_n_u32(kg,16));
        const float32x4_t one=vdupq_n_f32(1.f);
        const float32x4_t vf=vsubq_f32(vcvtq_n_f32_u32(vshrq_n_u32(kf,8),23),one);
        const float32x4_t vg=vsubq_f32(vcvtq_n_f32_u32(vshrq_n_u32(kg,8),23),one);
        const float32x4_t xz4=vmulq_f32(vmulq_f32(uv4,uv4),vfmaq_f32(vdupq_n_f32(3.f),vdupq_n_f32(-2.f),uv4));
        const float fa=vgetq_lane_f32(vf,0),fb=vgetq_lane_f32(vf,1),fc=vgetq_lane_f32(vf,2),fd=vgetq_lane_f32(vf,3);
        const float fx=vgetq_lane_f32(xz4,0),fz=vgetq_lane_f32(xz4,1);
        const float flower=fa+(fb-fa)*fx, fupper=fc+(fd-fc)*fx;
        figure={flower+(fupper-flower)*fz,{}};
        const float ga=vgetq_lane_f32(vg,0),gb=vgetq_lane_f32(vg,1),gc=vgetq_lane_f32(vg,2),gd=vgetq_lane_f32(vg,3);
        const float gu=vgetq_lane_f32(uv4,2),gv=vgetq_lane_f32(uv4,3);
        const float gx=vgetq_lane_f32(xz4,2),gz=vgetq_lane_f32(xz4,3);
        const float glower=ga+(gb-ga)*gx, gupper=gc+(gd-gc)*gx;
        growth={glower+(gupper-glower)*gz,
                {6*gu*(1-gu)*((gb-ga)*(1-gz)+(gd-gc)*gz),0,6*gv*(1-gv)*(gupper-glower)}};
    } else {
        if(figure_filter>0.f) figure=wood_band<false>(6*p.x,47*cross);
        if(growth_filter>0.f) growth=wood_band(16*p.x,232*cross);
    }
    const Relief pores=pore_filter>0?wood_band(73*p.x,660*cross):Relief{};
#else
    const float figure_filter=texture_band(6*along_extent+47*cross_extent);
    const float growth_filter=texture_band(16*along_extent+232*cross_extent);
    const float pore_filter=texture_band(73*along_extent+660*cross_extent);
    const Relief figure=figure_filter>0?wood_band<false>(6*p.x,47*cross):Relief{};
    const Relief growth=growth_filter>0?wood_band(16*p.x,232*cross):Relief{};
    const Relief pores=pore_filter>0?wood_band(73*p.x,660*cross):Relief{};
#endif
    const float across_slope=.00022f*232*growth_filter*growth.gradient.z+
                             .000047f*660*pore_filter*pores.gradient.z;
    const float along_slope=.00022f*16*growth_filter*growth.gradient.x+
                            .000047f*73*pore_filter*pores.gradient.x;
    const float tone=.52f+.16f*figure_filter*figure.height+
                     .27f*growth_filter*growth.height+.09f*pore_filter*pores.height;
    return {clamp(tone,0,1),cross_gradient*across_slope+Vec{along_slope,0,0}};
}
// Original bitmap digits, three columns by five rows, top row in high bits.
ACG_HD inline unsigned glyph(int n) {
    switch(n) {
        case 0:return 075557; case 1:return 026227; case 2:return 071747;
        case 3:return 071717; case 4:return 055711; case 5:return 074717;
        case 6:return 074757; case 7:return 071122; case 8:return 075757; default:return 075717;
    }
}
ACG_HD inline bool digit(int n,float u,float v) {
    int x=int(floorf(u)),y=int(floorf(v));
    return x>=0 && x<3 && y>=0 && y<5 && ((glyph(n)>>(14-3*y-x))&1u);
}
template<bool Inverse=false>
ACG_HD inline Vec unroll(Vec v,Vec delta) {
    const float dist=sqrtf(delta.x*delta.x+delta.z*delta.z);
    return dist<eps?v:rotate(v,{delta.z/dist,0,-delta.x/dist},(Inverse?dist:-dist)/radius);
}
template<bool Inverse=false>
ACG_HD inline Vec ball_local(Vec n,int slot,Vec center,float t) {
    int row,col;
    const Vec start=resting(slot,row,col);
    Vec first{},second=center-start;
    if(slot==0 && t>contact_t) {
        first=center-cue_at_contact();
        second=cue_at_contact()-start;
    } else if(t>3.97f && (slot==1 || slot==7 || slot==12)) {
        first=Vec{slot==1?-.108f:.093f,0,.032f}*ease_out((t-3.97f)/1.45f);
        second=second-first;
    }
    const float yaw=-.38f+.41f*sinf(3.7f*slot);
    const float pitch=.61f+.13f*sinf(1.91f*slot);
    if constexpr(Inverse) {
        n=rotate(rotate(n,{1,0,0},-pitch),{0,1,0},-yaw);
        return unroll<true>(unroll<true>(n,second),first);
    } else {
        n=unroll(unroll(n,first),second);
        return rotate(rotate(n,{0,1,0},yaw),{1,0,0},pitch);
    }
}

template<bool Inverse=false>
ACG_HD inline Vec ball_local(Vec n,int slot,const Balls& balls,float t) {
    if(balls.has_quats) {
        const float yaw=-.38f+.41f*sinf(3.7f*slot);
        const float pitch=.61f+.13f*sinf(1.91f*slot);
        if constexpr(Inverse) {
            n=rotate(rotate(n,{1,0,0},-pitch),{0,1,0},-yaw);
            return quat_rot(balls.q[slot],n);
        } else {
            n=quat_rot_inv(balls.q[slot],n);
            return rotate(rotate(n,{0,1,0},yaw),{1,0,0},pitch);
        }
    }
    return ball_local<Inverse>(n,slot,balls.c[slot],t);
}

template<bool Inverse=false>
ACG_HD inline Vec finish_local(Vec normal,int slot,const Balls& balls,float t) {
    if(balls.has_quats) {
        if constexpr(Inverse) return quat_rot(balls.q[slot],normal);
        return quat_rot_inv(balls.q[slot],normal);
    }
    if(balls.from_snapshot) {
        // Slot-indexed row and column matching physics.py's rack().
        constexpr int row[]={0,0,4,2,1,3,4,3,2,3,4,1,4,3,2,4};
        constexpr int column[]={0,0,0,0,1,1,2,3,1,0,3,0,4,2,2,1};
        const Vec origin={table_nose_x*.5f+1.732051f*radius*row[slot],radius,radius*(2*column[slot]-row[slot])};
        return unroll<Inverse>(normal,balls.c[slot]-origin);
    }
    int row,column;
    const Vec delta=balls.c[slot]-resting(slot,row,column);
    Vec late{};
    if(t>3.97f && (slot==1 || slot==7 || slot==12))
        late=Vec{slot==1?-.108f:.093f,0,.032f}*ease_out((t-3.97f)/1.45f);
    if constexpr(Inverse) return unroll<true>(unroll<true>(normal,delta-late),late);
    return unroll(unroll(normal,late),delta-late);
}
ACG_HD inline Vec enamel(int num,Vec n,Vec body) {
    if(num==0)
        return hi(fabsf(n.x),hi(fabsf(n.y),fabsf(n.z)))>.994f?Vec{.48f,.046f,.041f}:body;
    // Longitude/latitude charts give two antipodal number badges and the belt.
    float lon=atan2f(n.x,n.z),lat=asinf(clamp(n.y,-1,1));
    if(lon>pi*.5f) lon-=pi; if(lon<-pi*.5f) lon+=pi;
    Vec ivory={.90f,.835f,.686f};
    Vec c=num>8 && fabsf(lat)>.49f?ivory:body;
    const float rr=lon*lon+lat*lat;
    if(rr<.45f*.45f) {
        c=rr>.412f*.412f?mix(body,grey(.025f),.48f):ivory;
        const float u=lon/.092f,v=2.5f-lat/.095f;
        const bool ink=num<10?digit(num,u+1.5f,v):(digit(1,u+3.35f,v)||digit(num%10,u-.35f,v));
        if(ink) c={.013f,.017f,.022f};
    }
    return c;
}

ACG_HD inline float marble_vein(float phase,float footprint) {
    float vein=1-fabsf(fast_sin_rad(phase));
    vein*=vein; vein*=vein; vein*=vein;
    constexpr float mean=.0714212f; // Integral of (1 - |sin(x)|)^8 over one period.
    return mean+(vein-mean)*texture_band(68*footprint);
}

struct Material { Vec diffuse,f0; float rough; Vec gradient={}; };
ACG_HD inline Material varnish(Vec c,float rough,Vec gradient={}) { return {c,grey(.044f),rough,gradient}; }
#include "ball_finishes.h"
ACG_HD ACG_NOINLINE inline Material material_ball(const Hit& h,const Balls &balls,float t,int stage,float ball_footprint) {
    const int num=balls.from_snapshot?h.id:number_for(h.id);
    if(stage==2 && num!=0 && num!=8 && !is_glass_ball(h.id)) {
        Material finish=optical_finish(num,finish_local(h.normal,h.id,balls,t),ball_footprint);
        if(surface_relief_enabled && dot(finish.gradient,finish.gradient)>0)
            finish.gradient=finish_local<true>(finish.gradient,h.id,balls,t);
        return finish;
    }
    const Vec n=ball_local(h.normal,h.id,balls,t);
    const float polish=relief_wave(n,{31,46,13},ball_footprint,0,n).height;
    if(num==2) {
        return {grey(0),Vec{.954f,.612f,.359f}*(.97f+.025f*polish),.14f+.025f*polish};
    }
    Vec base=pigment(num);
    float rough=.145f+.045f*polish;
    Vec slope{};
    if(num==5) { // Marquetry, with a clear dielectric finish (not a metal).
        base=mix({.088f,.023f,.009f},{.64f,.301f,.088f},grain(n*.53f,ball_footprint*.53f));
        rough=.20f+.03f*polish;
        slope=relief_wave(n,{16,94,34},ball_footprint,.000035f/radius,n).gradient;
    }
    if(num==4) { // Veined marble, evaluated in ball-local coordinates.
        float bend=.21f*fast_sin_rad(8*n.z)+.09f*fast_sin_rad(19*n.x+11*n.z);
        const float vein=marble_vein(13*(n.y+bend),ball_footprint);
        base=mix({.76f,.73f,.66f},{.14f,.18f,.23f},vein);
        rough=.18f+.15f*vein;
    } else if(num==6) { // Layered ceramic glaze with mottled pigment.
        const float mottling=.5f+.5f*texture_band(62*ball_footprint)*
            fast_sin_rad(17*n.x+3*fast_sin_rad(13*n.z))*fast_sin_rad(19*n.y);
        base=mix({.016f,.085f,.19f},{.16f,.58f,.66f},mottling);
        rough=.135f+.12f*mottling;
    } else if(num==7) {
        constexpr Vec average={.27675f,.1465f,.0745f};
        const float band=texture_band(48*ball_footprint/hi(.18f,sqrtf(hi(0,1-n.y*n.y))));
        base=average;
        if(band>0) {
            const float a=atan2f(n.x,n.z)*(12/pi),b=asinf(clamp(n.y,-1,1))*(12/pi);
            const float warp=1-fabsf(2*fract(a)-1),weft=1-fabsf(2*fract(b)-1);
            const bool over=fract((floorf(a)+floorf(b))*.5f)<.25f;
            const Vec woven=over?mix({.083f,.029f,.017f},{.58f,.28f,.15f},warp)
                                :mix({.064f,.037f,.021f},{.38f,.24f,.11f},weft);
            base=mix(average,woven,band);
        }
        const Relief threads=relief_wave(n,{20,41,76},ball_footprint,.000065f/radius,n);
        rough=.45f+.075f*threads.height;
        slope=threads.gradient;
    }
    // Camera samples already integrate these sharp graphic marks.
    if(surface_relief_enabled && dot(slope,slope)>0)
        slope=ball_local<true>(slope,h.id,balls,t);
    return varnish(enamel(num,n,base),rough,slope);
}

ACG_HD ACG_NOINLINE inline Material material_timber(const Hit& h,Vec p,float footprint) {
    const float joint=(fabsf(p.x)-rail_x)-(fabsf(p.z)-rail_z);
    const bool end=h.id==RailZ;
    const Vec wood=end?Vec{p.z+.27f,p.y,p.x}:p;
    const Vec normal=end?Vec{h.normal.z,h.normal.y,h.normal.x}:h.normal;
    const Relief figure=rail_grain(wood,footprint,normal);
    const Vec slope=end?Vec{figure.gradient.z,figure.gradient.y,figure.gradient.x}:figure.gradient;
    Vec c=mix({.046f,.016f,.006f},{.318f,.133f,.050f},figure.height);
    const float across=end?fabsf(p.x)-rail_x:fabsf(p.z)-rail_z;
    // A narrow dark inlay follows the grain along the outer edge.
    c=c*(1-.36f*hi(0,1-fabsf(across-.031f)/.0028f));
    if(fabsf(p.x)>=rail_x-rail_half_width && fabsf(p.z)>=rail_z-rail_half_width)
        c=c*(1-.28f*hi(0,1-fabsf(joint)/.0018f));
    if(h.normal.y>.95f && fabsf(p.y-rail_top)<.001f) {
        const float along=end?p.z:p.x,mark=across+featherstrip+rail_half_width-.0936625f;
        const float index=floorf(along/.3175f+.5f);
        const float d=fabsf(along-index*.3175f);
        const float diamond=d/.010f+fabsf(mark)/.0065f;
        const bool has_sight=end?fabsf(index)<=1:(index!=0 && fabsf(index)<=3);
        if(has_sight && diamond<1 && pocket_distance2(p,pocket_at(p))>pocket_bound*pocket_bound)
            c=mix(c,{.71f,.66f,.53f},clamp((1-diamond)*9,0,1));
    }
    return varnish(c,.24f+.14f*figure.height,slope);
}

ACG_HD ACG_NOINLINE inline Material material_floor(Vec p,float footprint) {
    const float rz=p.z/.155f;
    const float row=floorf(rz);
    const float rx=p.x/1.07f+row*.38197f;
    const float fx=floorf(rx);
    const float u=rx-fx, v=rz-row;
    const Vec plank={p.x,p.y+row,p.z};
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH)
    if(fabsf(p.x)<=25.f && fabsf(plank.y)<=60.f && fabsf(p.z)<=25.f) {
        constexpr Vec gfreq={32,0,415};
        const float32x4_t bands=texture_band4(vmulq_n_f32(float32x4_t{32.f+415.f,150.f,330.f,660.f},footprint));
        const float gband=vgetq_lane_f32(bands,0);
        const float b_rings=vgetq_lane_f32(bands,1);
        const float joint_phase=row+fx;
        const SinCos4 sc0=fast_sincos_rad_bounded4(
            float32x4_t{7.1f*plank.x+2.9f*plank.z,17.3f*plank.x+7.f*plank.y,dot(p,gfreq),joint_phase});
        const float gs=vgetq_lane_f32(sc0.s,2), gc=vgetq_lane_f32(sc0.c,2);
        const Relief grooves={gband*gs,gfreq*(gband*.00014f*gc)};
        float gv=.53f;
        if(b_rings>0.f) {
            const float bend=2.8f*vgetq_lane_f32(sc0.s,0)+1.5f*vgetq_lane_f32(sc0.s,1);
            const float b_lines=vgetq_lane_f32(bands,2);
            const float b_pores=vgetq_lane_f32(bands,3);
            const float32x4_t det_s=fast_sincos_rad_bounded4(
                float32x4_t{96.f*plank.z+59.f*plank.y+bend,239.f*plank.z+123.f*plank.y+2.3f*bend,611.f*plank.z+2.f*bend,0.f}).s;
            gv=clamp(.53f+.27f*b_rings*vgetq_lane_f32(det_s,0)+
                     .12f*b_lines*vgetq_lane_f32(det_s,1)+
                     .06f*b_pores*vgetq_lane_f32(det_s,2),0,1);
        }
        const Vec c=mix({.074f,.043f,.024f},{.312f,.183f,.100f},gv);
        const float joints=(v<.008f || u<.0014f)?.48f:.93f+.07f*vgetq_lane_f32(sc0.s,3);
        return varnish(c*(joints*(1+.07f*grooves.height)),.45f+.08f*grooves.height,grooves.gradient);
    }
#elif defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH)
    if(fabsf(p.x)<=25.f && fabsf(plank.y)<=60.f && fabsf(p.z)<=25.f) {
        constexpr Vec gfreq={32,0,415};
        const float gband=texture_band((32.f+415.f)*footprint);
        const float b_rings=texture_band(150.f*footprint);
        const float joint_phase=row+fx;
        const SinCos4 sc0=fast_sincos_rad_bounded4(
            float32x4_t{7.1f*plank.x+2.9f*plank.z,17.3f*plank.x+7.f*plank.y,dot(p,gfreq),joint_phase});
        const float gs=vgetq_lane_f32(sc0.s,2), gc=vgetq_lane_f32(sc0.c,2);
        const Relief grooves={gband*gs,gfreq*(gband*.00014f*gc)};
        float gv=.53f;
        if(b_rings>0.f) {
            const float bend=2.8f*vgetq_lane_f32(sc0.s,0)+1.5f*vgetq_lane_f32(sc0.s,1);
            const float b_lines=texture_band(330.f*footprint);
            const float b_pores=texture_band(660.f*footprint);
            const float32x4_t det_s=fast_sincos_rad_bounded4(
                float32x4_t{96.f*plank.z+59.f*plank.y+bend,239.f*plank.z+123.f*plank.y+2.3f*bend,611.f*plank.z+2.f*bend,0.f}).s;
            gv=clamp(.53f+.27f*b_rings*vgetq_lane_f32(det_s,0)+
                     .12f*b_lines*vgetq_lane_f32(det_s,1)+
                     .06f*b_pores*vgetq_lane_f32(det_s,2),0,1);
        }
        const Vec c=mix({.074f,.043f,.024f},{.312f,.183f,.100f},gv);
        const float joints=(v<.008f || u<.0014f)?.48f:.93f+.07f*vgetq_lane_f32(sc0.s,3);
        return varnish(c*(joints*(1+.07f*grooves.height)),.45f+.08f*grooves.height,grooves.gradient);
    }
#endif
    const Relief grooves=relief_wave(p,{32,0,415},footprint,.00014f);
    const Vec c=mix({.074f,.043f,.024f},{.312f,.183f,.100f},grain(plank,footprint));
    const float joints=(v<.008f || u<.0014f)?.48f:.93f+.07f*fast_sin_rad(row+fx);
    return varnish(c*(joints*(1+.07f*grooves.height)),.45f+.08f*grooves.height,grooves.gradient);
}

ACG_HD ACG_NOINLINE inline Material material_detail(const Hit& h,Vec p,float footprint) {
    if(h.mat==Brass || h.mat==Grille) {
        const Relief brushing=relief_wave(p,{77,480,515},footprint,.00008f);
        const float tone=.94f+.06f*brushing.height;
        const float rough=h.mat==Grille?.35f:.245f;
        return {grey(0),Vec{.83f,.592f,.283f}*tone,rough+.06f*brushing.height,brushing.gradient};
    }
    if(h.mat==Ebony) {
        const Relief grain_r=relief_wave(p,{665,110,575},footprint,.00014f);
        return varnish(Vec{.036f,.029f,.023f}*(.84f+.17f*grain_r.height),.83f,grain_r.gradient);
    }
    const Relief pebble=relief_wave(p,{495,410,-670},footprint,.00015f);
    const Relief stipple=relief_wave(p,{770,-560,280},footprint,.00009f);
    const float seam=hi(0,1-fabsf(p.y-pocket_neck_y)/.002f);
    const Vec leather=p.y>=pocket_neck_y?Vec{.065f,.050f,.040f}:Vec{.037f,.029f,.023f};
    const float tone=.87f+.09f*pebble.height+.06f*stipple.height;
    return varnish(leather*(tone*(1-.25f*seam)),.76f+.07f*pebble.height,pebble.gradient+stipple.gradient);
}

ACG_HD constexpr Vec felt_slate_diffuse(float tone) {
    return felt_background_gain==1.f
        ? Vec{.026f,.236f,.139f}*tone
        : Vec{.026f,.236f,.139f}*(tone*felt_background_gain);
}
ACG_HD constexpr Vec felt_slate_f0() {
    return felt_background_gain==1.f ? grey(.022f) : grey(.022f*felt_background_gain);
}

ACG_HD ACG_NOINLINE inline Material material_cloth_far(Vec p,Vec normal,bool cushion,bool end,float footprint) {
    const Vec yarn=end?Vec{p.z,p.y,p.x}:p;
    const Vec yn=end?Vec{normal.z,normal.y,normal.x}:normal;
    if constexpr(felt_micro_weave_enabled) {
        const float fp = 1.6f * footprint;
        const Relief warp=relief_wave(yarn,{495,240,188},fp,.000048f,yn);
        const Relief weft=relief_wave(yarn,{171,260,-540},fp,.000036f,yn);
        const Vec slope=warp.gradient+weft.gradient;
        const Relief weave={.62f*warp.height+.38f*weft.height,end?Vec{slope.z,slope.y,slope.x}:slope};
        const float nap=.022f*fast_sin_rad(39.f*p.x+17.f*p.z+.8f*fast_sin_rad(12.f*p.z));
        const float tone=.96f+nap+(cushion?.038f:.040f)*weave.height;
        const float across=end?fabsf(p.x)-table_nose_x:fabsf(p.z)-table_nose_z;
        const float binding=cushion?1-.16f*hi(0,1-fabsf(across-featherstrip)/.002f):1;
        const Vec base=cushion?Vec{.029f,.205f,.112f}:(felt_background_gain==1.f?Vec{.026f,.236f,.139f}:Vec{.026f,.236f,.139f}*felt_background_gain);
        const float bw=texture_band(683.f*fp), bf=texture_band(711.f*fp);
        const float rough=clamp(.78f+.045f*(1.f-.5f*(bw+bf))+.025f*weave.height,.50f,.96f);
        return {base*(tone*binding),cushion?grey(.022f):felt_slate_f0(),rough,weave.gradient};
    } else {
        const Relief warp=relief_wave(yarn,{495,240,188},footprint,.00032f,yn);
        const Relief weft=relief_wave(yarn,{171,260,-540},footprint,.00024f,yn);
        const Vec slope=warp.gradient+weft.gradient;
        const Relief weave={.62f*warp.height+.38f*weft.height,end?Vec{slope.z,slope.y,slope.x}:slope};
        const float nap=.035f*fast_sin_rad(39.f*p.x+17.f*p.z+.8f*fast_sin_rad(12.f*p.z));
        const float tone=.94f+nap+(cushion?.15f:.16f)*weave.height;
        const float across=end?fabsf(p.x)-table_nose_x:fabsf(p.z)-table_nose_z;
        const float binding=cushion?1-.16f*hi(0,1-fabsf(across-featherstrip)/.002f):1;
        const Vec base=cushion?Vec{.029f,.205f,.112f}:(felt_background_gain==1.f?Vec{.026f,.236f,.139f}:Vec{.026f,.236f,.139f}*felt_background_gain);
        return {base*(tone*binding),cushion?grey(.022f):felt_slate_f0(),.78f+.10f*weave.height,weave.gradient};
    }
}

#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH) && !defined(__CUDA_ARCH__)
// 4-float HFA leaf for top-slate Felt (normal == {0,1,0}, |p| <= 16 m).
// Returns (tone, rough, gx, gz) with 0-ULP parity with material(Felt).
struct FeltSlateEval { float tone, rough, gx, gz; };
ACG_NOINLINE inline FeltSlateEval eval_felt_slate(Vec p,float footprint) {
    constexpr Vec fw={495,240,188}, ff={171,260,-540};
    const float fp = felt_micro_weave_enabled ? (1.6f * footprint) : footprint;
    const float bw=texture_band(683.f*fp);
    const float bf=texture_band(711.f*fp);
    const SinCos4 sc=fast_sincos_rad_bounded4(float32x4_t{dot(p,fw),dot(p,ff),12.f*p.z,0.f});
    const float wh=bw*vgetq_lane_f32(sc.s,0), fh=bf*vgetq_lane_f32(sc.s,1);
    const float weave_h=.62f*wh+.38f*fh;
    constexpr float dw = felt_micro_weave_enabled ? .000048f : .00032f;
    constexpr float df = felt_micro_weave_enabled ? .000036f : .00024f;
    const float cw=bw*dw*vgetq_lane_f32(sc.c,0);
    const float cf=bf*df*vgetq_lane_f32(sc.c,1);
    const float gwx=495.f*cw, gfx=171.f*cf;
    const float gwz=188.f*cw, gfz=(-540.f)*cf;
#if defined(__clang__)
    float gx, gz;
    {
#pragma clang fp contract(off)
        gx=gwx+gfx;
        gz=gwz+gfz;
    }
#else
    const float gx=gwx+gfx;
    const float gz=gwz+gfz;
#endif
    if constexpr(felt_micro_weave_enabled) {
        const float nap=.022f*fast_sin_rad_bounded(39.f*p.x+17.f*p.z+.8f*vgetq_lane_f32(sc.s,2));
        const float rough=clamp(.78f+.045f*(1.f-.5f*(bw+bf))+.025f*weave_h,.50f,.96f);
        return {.96f+nap+.040f*weave_h, rough, gx, gz};
    }
    const float nap=.035f*fast_sin_rad_bounded(39.f*p.x+17.f*p.z+.8f*vgetq_lane_f32(sc.s,2));
    return {.94f+nap+.16f*weave_h, .78f+.10f*weave_h, gx, gz};
}

inline float32x4_t fast_sin_rad_bounded4_cw(float32x4_t phase) {
    const float32x4_t y=vmulq_n_f32(phase,0.63661977236758134f);
    const float32x4_t kf=vrndaq_f32(y);
    const int32x4_t q=vcvtq_s32_f32(kf);
    float32x4_t x=vfmsq_n_f32(phase,kf,1.5703125f);
    x=vfmsq_n_f32(x,kf,4.837512969970703e-4f);
    x=vfmsq_n_f32(x,kf,7.549789948768648e-8f);
    const float32x4_t x2=vmulq_f32(x,x);
    float32x4_t ps=vfmaq_f32(vdupq_n_f32(-1.98412698e-4f),x2,vdupq_n_f32(2.75573192e-6f));
    ps=vfmaq_f32(vdupq_n_f32(8.33333333e-3f),x2,ps);
    ps=vfmaq_f32(vdupq_n_f32(-1.66666667e-1f),x2,ps);
    const float32x4_t s=vfmaq_f32(x,vmulq_f32(x,x2),ps);
    float32x4_t pc=vfmaq_f32(vdupq_n_f32(-1.38888889e-3f),x2,vdupq_n_f32(2.48015873e-5f));
    pc=vfmaq_f32(vdupq_n_f32(4.16666667e-2f),x2,pc);
    pc=vfmaq_f32(vdupq_n_f32(-0.5f),x2,pc);
    const float32x4_t c=vfmaq_f32(vdupq_n_f32(1.f),x2,pc);
    const uint32x4_t q_u=vreinterpretq_u32_s32(q);
    const uint32x4_t odd=vtstq_u32(q_u,vdupq_n_u32(1u));
    const float32x4_t sv=vbslq_f32(odd,c,s);
    const uint32x4_t sign_flip=vshlq_n_u32(vandq_u32(q_u,vdupq_n_u32(2u)),30);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sv),sign_flip));
}

inline float32x4_t fast_sin_rad_bounded4_scalar_exact(float32x4_t phase) {
    const float32x4_t y=vmulq_n_f32(phase,0.63661977236758134f);
    const float32x4_t adj=vbslq_f32(vcgeq_f32(y,vdupq_n_f32(0.f)),vdupq_n_f32(0.5f),vdupq_n_f32(-0.5f));
    const int32x4_t q=vcvtq_s32_f32(vaddq_f32(y,adj));
    const float32x4_t kf=vcvtq_f32_s32(q);
    float32x4_t x=vfmsq_n_f32(phase,kf,1.5703125f);
    x=vfmsq_n_f32(x,kf,4.837512969970703e-4f);
    x=vfmsq_n_f32(x,kf,7.549789948768648e-8f);
    const float32x4_t x2=vmulq_f32(x,x);
    float32x4_t ps=vfmaq_f32(vdupq_n_f32(-1.98412698e-4f),x2,vdupq_n_f32(2.75573192e-6f));
    ps=vfmaq_f32(vdupq_n_f32(8.33333333e-3f),x2,ps);
    ps=vfmaq_f32(vdupq_n_f32(-1.66666667e-1f),x2,ps);
    ps=vfmaq_f32(vdupq_n_f32(1.f),x2,ps);
    const float32x4_t s=vmulq_f32(x,ps);
    float32x4_t pc=vfmaq_f32(vdupq_n_f32(-1.38888889e-3f),x2,vdupq_n_f32(2.48015873e-5f));
    pc=vfmaq_f32(vdupq_n_f32(4.16666667e-2f),x2,pc);
    pc=vfmaq_f32(vdupq_n_f32(-0.5f),x2,pc);
    const float32x4_t c=vfmaq_f32(vdupq_n_f32(1.f),x2,pc);
    const uint32x4_t q_u=vreinterpretq_u32_s32(q);
    const uint32x4_t odd=vtstq_u32(q_u,vdupq_n_u32(1u));
    const float32x4_t sv=vbslq_f32(odd,c,s);
    const uint32x4_t sign_flip=vshlq_n_u32(vandq_u32(q_u,vdupq_n_u32(2u)),30);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sv),sign_flip));
}

// 4-lane ARM64 NEON evaluator for four top-slate Felt hits (0-ULP parity with eval_felt_slate).
ACG_NOINLINE inline void eval_felt_slate4(float32x4_t px,float32x4_t py,float32x4_t pz,float32x4_t fp,
                                          FeltSlateEval out[4]) {
    const float32x4_t fp_eff = felt_micro_weave_enabled ? vmulq_n_f32(fp, 1.6f) : fp;
    const float32x4_t bw=texture_band4(vmulq_n_f32(fp_eff,683.f));
    const float32x4_t bf=texture_band4(vmulq_n_f32(fp_eff,711.f));
    const float32x4_t phw=vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(py,240.f),px,495.f),pz,188.f);
    const float32x4_t phf=vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(py,260.f),px,171.f),pz,-540.f);
    const SinCos4 scw=fast_sincos_rad_bounded4(phw);
    const SinCos4 scf=fast_sincos_rad_bounded4(phf);
    const float32x4_t sz=fast_sin_rad_bounded4_cw(vmulq_n_f32(pz,12.f));
    const float32x4_t phn=vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(pz,17.f),px,39.f),sz,.8f);
    const float32x4_t sn=fast_sin_rad_bounded4_scalar_exact(phn);
    const float32x4_t wh=vmulq_f32(bw,scw.s), fh=vmulq_f32(bf,scf.s);
    const float32x4_t weave_h=vfmaq_n_f32(vmulq_n_f32(fh,.38f),wh,.62f);
    constexpr float dw = felt_micro_weave_enabled ? .000048f : .00032f;
    constexpr float df = felt_micro_weave_enabled ? .000036f : .00024f;
    const float32x4_t cw=vmulq_f32(vmulq_n_f32(bw,dw),scw.c);
    const float32x4_t cf=vmulq_f32(vmulq_n_f32(bf,df),scf.c);
    const float32x4_t gwx=vmulq_n_f32(cw,495.f), gfx=vmulq_n_f32(cf,171.f);
    const float32x4_t gwz=vmulq_n_f32(cw,188.f), gfz=vmulq_n_f32(cf,-540.f);
    float32x4_t gx, gz;
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        gx=vaddq_f32(gwx,gfx);
        gz=vaddq_f32(gwz,gfz);
    }
    float32x4_t tone, rough;
    if constexpr(felt_micro_weave_enabled) {
        const float32x4_t nap=vmulq_n_f32(sn,.022f);
        tone=vfmaq_n_f32(vaddq_f32(vdupq_n_f32(.96f),nap),weave_h,.040f);
        const float32x4_t one_m_b=vsubq_f32(vdupq_n_f32(1.f),vmulq_n_f32(vaddq_f32(bw,bf),.5f));
        const float32x4_t r_raw=vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(.78f),one_m_b,.045f),weave_h,.025f);
        rough=vminnmq_f32(vmaxnmq_f32(r_raw,vdupq_n_f32(.50f)),vdupq_n_f32(.96f));
    } else {
        const float32x4_t nap=vmulq_n_f32(sn,.035f);
        tone=vfmaq_n_f32(vaddq_f32(vdupq_n_f32(.94f),nap),weave_h,.16f);
        rough=vfmaq_n_f32(vdupq_n_f32(.78f),weave_h,.10f);
    }
    float32x4x4_t inter={tone,rough,gx,gz};
    vst4q_f32(&out[0].tone,inter);
}
#endif

// Specialized zero-switch flat-Felt material (exact 0-ULP match to material() for hit.mat==Felt, n={0,1,0}, |p|<=16).
ACG_HD inline Material material_flat_felt(Vec p, float footprint) {
    const Relief weave = cloth_weave(p, false, footprint, {0.f, 1.f, 0.f});
    const float nap_s = felt_micro_weave_enabled ? .022f : .035f;
#if !defined(__CUDA_ARCH__) && !defined(ACG_NO_INLINE_TRIG)
    const float nap = nap_s * fast_sin_rad_bounded(39.f * p.x + 17.f * p.z + .8f * fast_sin_rad_bounded(12.f * p.z));
#else
    const float nap = nap_s * fast_sin_rad(39.f * p.x + 17.f * p.z + .8f * fast_sin_rad(12.f * p.z));
#endif
    const Vec base = (felt_background_gain == 1.f)
        ? Vec{.026f, .236f, .139f}
        : (Vec{.026f, .236f, .139f} * felt_background_gain);
    if constexpr (felt_micro_weave_enabled) {
        // For n={0,1,0}: tw={495,0,188} (L1=683), tf={171,0,-540} (L1=711) -> constant L1 norms!
        const float fp_w = 1.6f * footprint;
        const float avg_band = .5f * (texture_band(683.f * fp_w) + texture_band(711.f * fp_w));
        const float tone = .96f + nap + .040f * weave.height;
        const float rough = clamp(.78f + .045f * (1.f - avg_band) + .025f * weave.height, .50f, .96f);
        return {base * tone, felt_slate_f0(), rough, weave.gradient};
    } else {
        const float tone = .94f + nap + .16f * weave.height;
        return {base * tone, felt_slate_f0(), .78f + .10f * weave.height, weave.gradient};
    }
}

ACG_HD inline Material material(const Hit& h,Vec p,const Balls &balls,float t,int stage,float footprint=0,
                                float ball_footprint=0) {
    if(stage==0) {
        Vec c;
        switch(h.mat) {
            case Felt:c={.035f,.30f,.175f};break;
            case Ball:c=pigment(balls.from_snapshot?h.id:number_for(h.id));break;
            case CushionCloth:c={.027f,.21f,.13f};break; case Leather:c={.052f,.043f,.036f};break;
            case Brass:c={.55f,.33f,.109f};break; case Timber:c={.245f,.091f,.036f};break;
            case Floor:c={.17f,.136f,.106f};break; case Ceiling:case Wall:c=grey(.48f);break;
            default:c=grey(.035f);break;
        }
        return {c,grey(0),1};
    }
    switch(h.mat) {
        case Felt:
        case CushionCloth: {
            const bool cushion=h.mat==CushionCloth;
            const bool end=cushion && h.id==CushionZ;
            // Bounded Cody-Waite phase range check (|dot(yarn, fw/ff)| <= 15536 <= 16384 for |p| <= 16 m).
            if(ACG_UNLIKELY(!(fabsf(p.x)<=16.f && fabsf(p.y)<=16.f && fabsf(p.z)<=16.f)))
                return material_cloth_far(p,h.normal,cushion,end,footprint);
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH)
            const Vec yarn=end?Vec{p.z,p.y,p.x}:p;
            const Vec yn=end?Vec{h.normal.z,h.normal.y,h.normal.x}:h.normal;
            constexpr Vec fw={495,240,188}, ff={171,260,-540};
            const Vec tw=fw-yn*dot(fw,yn), tf=ff-yn*dot(ff,yn);
            const float fp_w = felt_micro_weave_enabled ? (1.6f * footprint) : footprint;
            const float bw=texture_band((fabsf(tw.x)+fabsf(tw.y)+fabsf(tw.z))*fp_w);
            const float bf=texture_band((fabsf(tf.x)+fabsf(tf.y)+fabsf(tf.z))*fp_w);
            const SinCos4 sc=fast_sincos_rad_bounded4(float32x4_t{dot(yarn,fw),dot(yarn,ff),12.f*p.z,0.f});
            const float wh=bw*vgetq_lane_f32(sc.s,0), fh=bf*vgetq_lane_f32(sc.s,1);
            constexpr float dw = felt_micro_weave_enabled ? .000048f : .00032f;
            constexpr float df = felt_micro_weave_enabled ? .000036f : .00024f;
            const Vec wslope=fw*(bw*dw*vgetq_lane_f32(sc.c,0))+ff*(bf*df*vgetq_lane_f32(sc.c,1));
            const Relief weave={.62f*wh+.38f*fh,end?Vec{wslope.z,wslope.y,wslope.x}:wslope};
            const float nap_s=felt_micro_weave_enabled?.022f:.035f;
            const float nap=nap_s*fast_sin_rad_bounded(39.f*p.x+17.f*p.z+.8f*vgetq_lane_f32(sc.s,2));
            const float avg_band = .5f * (bw + bf);
#else
            const Relief weave=cloth_weave(p,end,footprint,h.normal);
            const float nap_s=felt_micro_weave_enabled?.022f:.035f;
#if !defined(__CUDA_ARCH__) && !defined(ACG_NO_INLINE_TRIG)
            const float nap=nap_s*fast_sin_rad_bounded(39*p.x+17*p.z+.8f*fast_sin_rad_bounded(12*p.z));
#else
            const float nap=nap_s*fast_sin_rad(39*p.x+17*p.z+.8f*fast_sin_rad(12*p.z));
#endif
            float avg_band = 1.f;
            if constexpr(felt_micro_weave_enabled) {
                const Vec yn = end ? Vec{h.normal.z, h.normal.y, h.normal.x} : h.normal;
                constexpr Vec fw = {495.f, 240.f, 188.f}, ff = {171.f, 260.f, -540.f};
                const Vec tw = fw - yn * dot(fw, yn), tf = ff - yn * dot(ff, yn);
                const float fp_w = 1.6f * footprint;
                avg_band = .5f * (texture_band((fabsf(tw.x)+fabsf(tw.y)+fabsf(tw.z)) * fp_w) +
                                  texture_band((fabsf(tf.x)+fabsf(tf.y)+fabsf(tf.z)) * fp_w));
            }
#endif
            const float across=end?fabsf(p.x)-table_nose_x:fabsf(p.z)-table_nose_z;
            const float binding=cushion?1-.16f*hi(0,1-fabsf(across-featherstrip)/.002f):1;
            const Vec base=cushion?Vec{.029f,.205f,.112f}:(felt_background_gain==1.f?Vec{.026f,.236f,.139f}:Vec{.026f,.236f,.139f}*felt_background_gain);
            if constexpr(felt_micro_weave_enabled) {
                const float tone=.96f+nap+(cushion?.038f:.040f)*weave.height;
                const float rough=clamp(.78f+.045f*(1.f-avg_band)+.025f*weave.height,.50f,.96f);
                return {base*(tone*binding),cushion?grey(.022f):felt_slate_f0(),rough,weave.gradient};
            } else {
                const float tone=.94f+nap+(cushion?.15f:.16f)*weave.height;
                return {base*(tone*binding),cushion?grey(.022f):felt_slate_f0(),.78f+.10f*weave.height,weave.gradient};
            }
        }
        case Wall: {
            Vec c;
            if(p.y>.142f) {
                c={.32f,.364f,.351f};
            } else {
                const float z=fabsf(h.normal.x)>.5f?p.z:p.x;
                const bool molding=fabsf(p.y-.12f)<.022f || (p.y<.12f && fract(z/.46f)<.048f);
                c=molding?Vec{.081f,.105f,.094f}:Vec{.124f,.151f,.137f};
            }
            const Relief paint=relief_wave_bounded(p,{485,450,310},footprint,.00010f);
            return varnish(c*(.99f+.05f*paint.height),.74f+.075f*paint.height,paint.gradient);
        }
        case Ceiling: {
            const Relief plaster=relief_wave_bounded(p,{390,0,575},footprint,.00007f);
            return varnish(Vec{.67f,.65f,.594f}*(.99f+.025f*plaster.height),.83f,plaster.gradient);
        }
        case Ball:
            return material_ball(h,balls,t,stage,ball_footprint);
        case Timber:
            return material_timber(h,p,footprint);
        case Floor:
            return material_floor(p,footprint);
        case Brass:
        case Grille:
        case Ebony:
        case Leather:
            return material_detail(h,p,footprint);
        default:return varnish({.67f,.65f,.594f},.82f);
    }
}

ACG_HD inline Vec relief_normal(Vec geometric,Vec outgoing,Vec gradient,bool front) {
    const Vec tangent=gradient-geometric*dot(gradient,geometric);
    if(dot(tangent,tangent)==0) return geometric;
    const Vec shifted=geometric-tangent*(front?1.f:-1.f);
    return dot(shifted,outgoing)>0?unit(shifted):geometric;
}

struct Frame { Vec x,y,z; };
ACG_HD inline Frame frame(Vec z) {
    // Expand both cross products using the zero component of the tangent.
    if(fabsf(z.y)<.92f) {
        if(z.y==0.f) {
            const Vec x={z.z,0,-z.x};
            return {x,{0,z.z*x.x-z.x*x.z,0},z};
        }
        const Vec x=unit({z.z,0,-z.x});
        return {x,{z.y*x.z,z.z*x.x-z.x*x.z,-z.y*x.x},z};
    }
    if(z.z==0.f) {
        const Vec x={-z.y,z.x,0};
        return {x,{0,0,z.x*x.y-z.y*x.x},z};
    }
    const Vec x=unit({-z.y,z.x,0});
    return {x,{-z.z*x.y,z.z*x.x,z.x*x.y-z.y*x.x},z};
}
ACG_HD inline Vec world(Frame f,Vec a) { return f.x*a.x+f.y*a.y+f.z*a.z; }
ACG_HD inline Vec local(Frame f,Vec a) { return {dot(a,f.x),dot(a,f.y),dot(a,f.z)}; }
ACG_HD inline Vec fresnel(Vec f0,float c) {
    float x=clamp(1-c,0,1),x2=x*x; return f0+(grey(1)-f0)*(x2*x2*x);
}
ACG_HD inline float spec_prob(const Material& m) {
    const float d=peak(m.diffuse),s=peak(m.f0);
    if(s==0) return 0;
    if(d==0) return 1;
    constexpr float min_probability=.16f;
    // If d >= 8*s > 0, the ratio is at most 1/8, below the clamp floor.
    if(s>0 && 8.f*s<=d) return min_probability;
    return clamp(s/(s+d),min_probability,.8f);
}
ACG_HD inline float smith_denominator(float c,float a2) {
    return c+sqrtf(a2+(1-a2)*c*c);
}
// GGX terms shared by all direct-light samples and the continuation at a hit.
struct BrdfView {
    float cosine, specular_probability, alpha_squared, pdf_view_factor;
    float one_minus_a2, diffuse_pdf_factor, d_view_factor;
    Vec diffuse_over_pi;
};
ACG_HD inline BrdfView prepare_brdf_view(const Material& m,Vec n,Vec wo) {
    const float cosine=dot(n,wo);
    const float specular_probability=spec_prob(m);
    const float alpha=m.rough*m.rough,alpha_squared=alpha*alpha;
    // G1(wo) / (4 n.wo) with the common cosine cancelled.
    const float pdf_view_factor=cosine<=0 || specular_probability==0
        ?0.f:.5f/smith_denominator(cosine,alpha_squared);
    constexpr float inv_pi=1.f/pi;
    return {cosine,specular_probability,alpha_squared,pdf_view_factor,
            1.f-alpha_squared,(1.f-specular_probability)*inv_pi,
            (alpha_squared*inv_pi)*pdf_view_factor,m.diffuse*inv_pi};
}
#ifndef ACG_NO_FAST_HOTPATH
struct BrdfEval { Vec f; float pdf; };
ACG_HD ACG_NOINLINE inline BrdfEval brdf_grazing_fallback_eval(const Material& m,Vec n,Vec wo,const Vec& wi,
                                                               const BrdfView& view,float denom_b,float base_pdf) {
    const Vec h_raw=wo+wi;
    const float inv_h=1.f/sqrtf(dot(h_raw,h_raw));
    const float nh=clamp(dot(n,h_raw)*inv_h,0.f,1.f);
    const float d=1.f-(nh*nh)*view.one_minus_a2;
    const float visible_density=view.d_view_factor/(d*d);
    const float pdf=base_pdf+view.specular_probability*visible_density;
    const Vec F=fresnel(m.f0,dot(wi,h_raw)*inv_h);
    return {(grey(1)-F)*view.diffuse_over_pi+F*(visible_density*(2.f/denom_b)),pdf};
}

// Register-packed leaf BRDF evaluator (7 float args, zero stack frame, tail-called grazing fallback).
// When NeedPdf is false (point lights), omits PDF accumulation completely.
template<bool NeedPdf=true>
ACG_HD inline BrdfEval brdf_eval(const Material& m,Vec n,Vec wo,const Vec& wi,float b,const BrdfView& view) {
    const float a=view.cosine;
    if(a<=0 || b<=0) return {grey(0),0.f};
    const float ps=view.specular_probability;
    const float base_pdf=NeedPdf?(view.diffuse_pdf_factor*b):0.f;
    if(ps==0) return {view.diffuse_over_pi,base_pdf};
    const Vec h_raw=wo+wi;
    const float h2=dot(h_raw,h_raw);
    const float smith_arg=view.alpha_squared+(view.one_minus_a2*b)*b;
#ifdef ACG_PACKED_ROOM
    const float32x2_t sr=vsqrt_f32(float32x2_t{smith_arg,h2});
    const float denom_b=b+vget_lane_f32(sr,0);
    if(ACG_UNLIKELY(!(h2>1.e-6f))) return brdf_grazing_fallback_eval(m,n,wo,wi,view,denom_b,base_pdf);
    const float h_len=vget_lane_f32(sr,1);
#else
    const float denom_b=b+sqrtf(smith_arg);
    if(ACG_UNLIKELY(!(h2>1.e-6f))) return brdf_grazing_fallback_eval(m,n,wo,wi,view,denom_b,base_pdf);
    const float h_len=sqrtf(h2);
#endif
    const float nh_raw=hi(dot(n,h_raw),0.f);
    const float nh_sq=lo(nh_raw*nh_raw,h2);
    const float t=h2-nh_sq*view.one_minus_a2;
    const float inv_prod=1.f/(t*t*denom_b);
    const float scale=(view.d_view_factor*(h2*h2))*inv_prod;
    const float pdf=NeedPdf?(base_pdf+ps*(scale*denom_b)):0.f;
#ifdef ACG_PACKED_ROOM
    const float om=clamp(1.f-.5f*h_len,0.f,1.f);
    const float om2=om*om;
    const float om5=om2*om2*om;
    const float32x4_t one=vdupq_n_f32(1.f);
    const float32x4_t f0v={m.f0.x,m.f0.y,m.f0.z,0.f};
    const float32x4_t diffv={view.diffuse_over_pi.x,view.diffuse_over_pi.y,view.diffuse_over_pi.z,0.f};
    const float32x4_t fv=vaddq_f32(f0v,vmulq_n_f32(vsubq_f32(one,f0v),om5));
    const float32x4_t res=vaddq_f32(vmulq_f32(vsubq_f32(one,fv),diffv),vmulq_n_f32(fv,2.f*scale));
    return {{vgetq_lane_f32(res,0),vgetq_lane_f32(res,1),vgetq_lane_f32(res,2)},pdf};
#else
    const Vec F=fresnel(m.f0,.5f*h_len);
    return {(grey(1)-F)*view.diffuse_over_pi+F*(2.f*scale),pdf};
#endif
}
#endif

// The GGX sampler draws visible half-normals, so the specular reflection
// density in solid angle is D(h) G1(wo) / (4 n.wo).
// Reuse the incoming cosine from the hemisphere test when available.
ACG_HD inline Vec brdf(const Material& m,Vec n,Vec wo,Vec wi,float b,const BrdfView& view,float &pdf) {
#ifndef ACG_NO_FAST_HOTPATH
    const BrdfEval ev=brdf_eval<true>(m,n,wo,wi,b,view);
    pdf=ev.pdf;
    return ev.f;
#else
    const float a=view.cosine;
    pdf=0; if(a<=0 || b<=0) return grey(0);
    const float ps=view.specular_probability;
    pdf=(1-ps)*b/pi;
    if(ps==0) return m.diffuse*(1/pi);
    const Vec h=unit(wo+wi); const float nh=clamp(dot(n,h),0,1);
    const float a2=view.alpha_squared;
    const float d=(1-nh*nh)+nh*nh*a2,D=a2/(pi*d*d);
    const float visible_density=D*view.pdf_view_factor;
    pdf+=ps*visible_density;
    const Vec F=fresnel(m.f0,dot(wi,h));
    return (grey(1)-F)*m.diffuse*(1/pi)+F*(visible_density*(2.f/smith_denominator(b,a2)));
#endif
}

// Exact non-negative diffuse / specular BRDF decomposition sharing identical Fresnel and PDF
// (guarantees f_diff >= 0, f_spec >= 0, and f_diff + f_spec == brdf_eval().f).
struct BrdfSplitEval { Vec f_diff, f_spec; float pdf; };
template<bool NeedPdf=true>
ACG_HD inline BrdfSplitEval brdf_eval_split(
    const Material& m,Vec n,Vec wo,const Vec& wi,float b,const BrdfView& view) {
    const float a=view.cosine;
    if(a<=0.f || b<=0.f) return {grey(0),grey(0),0.f};
    const float ps=view.specular_probability;
    const float base_pdf=NeedPdf?(view.diffuse_pdf_factor*b):0.f;
    if(ps==0.f) return {view.diffuse_over_pi,grey(0),base_pdf};
    const Vec h_raw=wo+wi;
    const float h2=dot(h_raw,h_raw);
    const float smith_arg=view.alpha_squared+(view.one_minus_a2*b)*b;
    const float denom_b=b+sqrtf(smith_arg);
    if(!(h2>1.e-6f)) {
        const float inv_h=(h2>1.e-24f)?(1.f/sqrtf(h2)):0.f;
        const float nh=clamp(dot(n,h_raw)*inv_h,0.f,1.f);
        const float d=1.f-(nh*nh)*view.one_minus_a2;
        const float visible_density=view.d_view_factor/(d*d);
        const float pdf=NeedPdf?(base_pdf+ps*visible_density):0.f;
        const Vec F=fresnel(m.f0,dot(wi,h_raw)*inv_h);
        return {(grey(1)-F)*view.diffuse_over_pi,F*(visible_density*(2.f/denom_b)),pdf};
    }
    const float h_len=sqrtf(h2);
    const float nh_raw=hi(dot(n,h_raw),0.f);
    const float nh_sq=lo(nh_raw*nh_raw,h2);
    const float t=h2-nh_sq*view.one_minus_a2;
    const float inv_prod=1.f/(t*t*denom_b);
    const float scale=(view.d_view_factor*(h2*h2))*inv_prod;
    const float pdf=NeedPdf?(base_pdf+ps*(scale*denom_b)):0.f;
    const Vec F=fresnel(m.f0,.5f*h_len);
    return {(grey(1)-F)*view.diffuse_over_pi,F*(2.f*scale),pdf};
}

#if defined(ACG_BSDF_LUT) || (defined(ACG_LENS_LUT) && !defined(ACG_PINHOLE))
struct AzimuthTable {
    static constexpr unsigned steps=256;
    struct Direction { float x,z; };
    Direction values[steps+1];
};

constexpr AzimuthTable make_azimuth_table() {
    AzimuthTable table{};
    // sin and cos of 2 pi / 256. Use double precision for table generation.
    constexpr double cosine=.99969881869620422012,sine=.024541228522912288032;
    double x=1,z=0;
    for(unsigned i=0;i<AzimuthTable::steps;++i) {
        table.values[i]={float(x),float(z)};
        const double next_x=x*cosine-z*sine;
        z=z*cosine+x*sine;
        x=next_x;
    }
    table.values[AzimuthTable::steps]=table.values[0];
    return table;
}

static constexpr AzimuthTable azimuth_host=make_azimuth_table();
#if defined(__CUDACC__) || defined(__CUDA__)
static __device__ __constant__ AzimuthTable azimuth_device=make_azimuth_table();
#endif

ACG_HD inline AzimuthTable::Direction azimuth_direction(float phase) {
    // The input is in [0,1). The extra entry closes the seam.
#if defined(__CUDA_ARCH__)
    const auto* circle=azimuth_device.values;
#else
    const auto* circle=azimuth_host.values;
#endif
    const float position=phase*AzimuthTable::steps;
    const unsigned step=static_cast<unsigned>(position);
    const float weight=position-step;
    const auto a=circle[step],b=circle[step+1];
    return {a.x+(b.x-a.x)*weight,a.z+(b.z-a.z)*weight};
}
#endif

ACG_HD ACG_ALWAYS_INLINE Vec sample_direction_uv_impl(Vec n,Vec wo,float rough,float specular_probability,float choice,float u,float v) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    // Pair frame normalization sqrt with diffuse disk radii in a single 4-lane IEEE vsqrtq_f32.
    const bool horiz=fabsf(n.y)<.92f;
    const float flen2=horiz?fmaf(n.x,n.x,n.z*n.z):fmaf(n.y,n.y,n.x*n.x);
    const float32x4_t sq=vsqrtq_f32(float32x4_t{flen2,u,1.f-u,0.f});
    const float flen=vgetq_lane_f32(sq,0);
    const float rad=vgetq_lane_f32(sq,1);
    const float cos_z=vgetq_lane_f32(sq,2);
    Frame f;
    if(horiz) {
        if(n.y==0.f) {
            const Vec x={n.z,0,-n.x};
            f={x,{0,n.z*x.x-n.x*x.z,0},n};
        } else {
            const float inv_l=1.f/flen;
            const Vec x={n.z*inv_l,0,-n.x*inv_l};
            f={x,{n.y*x.z,n.z*x.x-n.x*x.z,-n.y*x.x},n};
        }
    } else {
        if(n.z==0.f) {
            const Vec x={-n.y,n.x,0};
            f={x,{0,0,n.x*x.y-n.y*x.x},n};
        } else {
            const float inv_l=1.f/flen;
            const Vec x={-n.y*inv_l,n.x*inv_l,0};
            f={x,{-n.z*x.y,n.z*x.x,n.x*x.y-n.y*x.x},n};
        }
    }
#ifdef ACG_BSDF_LUT
    const auto circle=azimuth_direction(v);
    // Chord interpolation shortens the vector. One Newton step restores
    // its unit length to binary32 precision for the ray and BSDF PDFs.
    const float scale=rad*(1.5f-.5f*(circle.x*circle.x+circle.z*circle.z));
    const float dx=scale*circle.x,dy=scale*circle.z;
#else
    const SinCos sc=fast_sincos_turn(v);
    const float dx=rad*sc.c,dy=rad*sc.s;
#endif
    if(choice>=specular_probability) return world(f,{dx,dy,cos_z});
    const float a=rough*rough;
    const Vec view=local(f,wo);
    const Vec vh_raw={a*view.x,a*view.y,view.z};
    const float32x2_t sp_sq=vsqrt_f32(float32x2_t{dot(vh_raw,vh_raw),hi(0.f,1.f-dx*dx)});
    const Vec vh=vh_raw*(1.f/vget_lane_f32(sp_sq,0));
    const float l=vh.x*vh.x+vh.y*vh.y;
    const float s=.5f*(1.f+vh.z);
    const float visible_y=(1.f-s)*vget_lane_f32(sp_sq,1)+s*dy;
    const float32x2_t sp_sq2=vsqrt_f32(float32x2_t{l,hi(0.f,1.f-dx*dx-visible_y*visible_y)});
    const Vec t1=l>1.e-15f?Vec{-vh.y,vh.x,0}*(1.f/vget_lane_f32(sp_sq2,0)):Vec{1,0,0};
    const Vec h=t1*dx+cross(vh,t1)*visible_y+vh*vget_lane_f32(sp_sq2,1);
    const Vec wh=world(f,unit({a*h.x,a*h.y,hi(0.f,h.z)}));
    return unit(wh*(2.f*dot(wo,wh))-wo);
#else
    const Frame f=frame(n);
    const float rad=sqrtf(u);
#ifdef ACG_BSDF_LUT
    const auto circle=azimuth_direction(v);
    // Chord interpolation shortens the vector. One Newton step restores
    // its unit length to binary32 precision for the ray and BSDF PDFs.
    const float scale=rad*(1.5f-.5f*(circle.x*circle.x+circle.z*circle.z));
    const float dx=scale*circle.x,dy=scale*circle.z;
#else
    const SinCos sc=fast_sincos_turn(v);
    const float dx=rad*sc.c,dy=rad*sc.s;
#endif
    if(choice>=specular_probability) return world(f,{dx,dy,sqrtf(1-u)});
    float a=rough*rough; Vec view=local(f,wo),vh=unit({a*view.x,a*view.y,view.z});
    float l=vh.x*vh.x+vh.y*vh.y;
    Vec t1=l>1.e-15f?Vec{-vh.y,vh.x,0}*(1/sqrtf(l)):Vec{1,0,0};
    const float s=.5f*(1+vh.z);
    const float visible_y=(1-s)*sqrtf(hi(0,1-dx*dx))+s*dy;
    Vec h=t1*dx+cross(vh,t1)*visible_y+vh*sqrtf(hi(0,1-dx*dx-visible_y*visible_y));
    Vec wh=world(f,unit({a*h.x,a*h.y,hi(0,h.z)})); return unit(wh*(2*dot(wo,wh))-wo);
#endif
}

ACG_HD inline Vec sample_direction_uv(Vec n,Vec wo,float rough,float specular_probability,float choice,float u,float v) {
    return sample_direction_uv_impl(n,wo,rough,specular_probability,choice,u,v);
}

ACG_HD inline Vec sample_direction(Vec n,Vec wo,float rough,float specular_probability,Rng &rng,FirstSample first={}) {
    float choice,u,v;
    if(first.sobol || (first.stbn && first.sample!=~0u)) {
        rng.advance_triple();
        choice=primary_sobol(first,Lobe);
        u=primary_sobol(first,DirectionU);
        v=primary_sobol(first,DirectionV);
    } else {
        choice=rng.next();
        u=rng.next();
        v=rng.next();
    }
    return sample_direction_uv(n,wo,rough,specular_probability,choice,u,v);
}
ACG_HD inline float power_weight(float a,float b) { return a*a/(a*a+b*b); }
template<class TreeNode,class Slabs>
ACG_HD inline float visibility_static_any_hit(const Prim* primitives,const TreeNode* nodes,int count,
                                              Ray ray,Vec inv,int stage,float t0,float limit,const Slabs& slabs) {
    float through=1.f;
    for(int i=0;i<count;) {
        const TreeNode& node=nodes[i];
        const NodeIndices indices=node_indices(node);
        if(!slabs(node,limit)) { i=indices.escape; continue; }
        for(int j=indices.first;j<indices.first+indices.count;++j) {
            const Prim& p=primitives[j];
            if(stage==0 && p.side==2) continue;
            Hit h;
            h.t=limit;
            primitive<false>(p,ray,inv,t0,h);
            if(h.t<limit) {
                if(p.shape!=Screen) return 0.f;
                through*=1.f-coverage(ray.o+ray.d*h.t);
                if(through==0.f) return 0.f;
            }
        }
        ++i;
    }
    return through;
}

template<class TreeNode,class Slabs>
ACG_HD inline bool any_hit_table_static(const Prim* primitives,const TreeNode* nodes,int count,
                                        Ray ray,Vec inv,float t0,float limit,const Slabs& slabs) {
    for(int i=0;i<count;) {
        const TreeNode& node=nodes[i];
        const NodeIndices indices=node_indices(node);
        if(!slabs(node,limit)) { i=indices.escape; continue; }
        for(int j=indices.first;j<indices.first+indices.count;++j) {
            Hit h;
            h.t=limit;
            primitive<false>(primitives[j],ray,inv,t0,h);
            if(h.t<limit) return true;
        }
        ++i;
    }
    return false;
}

ACG_HD ACG_ALWAYS_INLINE float visibility_room_screen(Ray r,Vec inv,float t0,float limit) {
    const Box b=room_decomposition().screen.box;
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float t=(b.b.z-r.o.z)*inv.z;
    float32x2_t vxy;
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        vxy=vadd_f32(float32x2_t{r.o.x,r.o.y},vmul_f32(float32x2_t{r.d.x,r.d.y},vdup_n_f32(t)));
    }
    const uint32x2_t ok=vand_u32(vcge_f32(vxy,float32x2_t{b.a.x,b.a.y}),
                                 vcle_f32(vxy,float32x2_t{b.b.x,b.b.y}));
    if(ACG_UNLIKELY(vget_lane_u64(vreinterpret_u64_u32(ok),0)==~0ull)) {
        if(t>t0 && t<limit && !(fabsf(r.d.z)<1.e-12f))
            return 1.f-coverage({vget_lane_f32(vxy,0),vget_lane_f32(vxy,1),r.o.z+r.d.z*t});
    }
    return 1.f;
#elif defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float t=(b.b.z-r.o.z)*inv.z;
    const Vec v=r.o+r.d*t;
    const float32x4_t lhs={v.x,v.y,b.b.x,b.b.y};
    const float32x4_t rhs={b.a.x,b.a.y,v.x,v.y};
    const float32x4_t tl={t,limit,t,limit};
    const float32x4_t tr={t0,t,t0,t};
    const uint32x4_t ok=vandq_u32(vcgeq_f32(lhs,rhs),vcgtq_f32(tl,tr));
    if(vminvq_u32(ok)!=0u) {
        if(!(fabsf(r.d.z)<1.e-12f))
            return 1.f-coverage(v);
    }
    return 1.f;
#else
    if(fabsf(r.d.z)<1.e-12f) return 1.f;
    const float t=(b.b.z-r.o.z)*inv.z;
    if(t>t0 && t<limit) {
        const Vec v=r.o+r.d*t;
        if(v.x>=b.a.x && v.x<=b.b.x && v.y>=b.a.y && v.y<=b.b.y)
            return 1.f-coverage(v);
    }
    return 1.f;
#endif
}

// Exact Screen-only shadow transmittance matching visibility_to_area_light / visibility_to_light
// bit-for-bit on timber_top_lamp_status == 2 (ScreenOnly) points where no ball or other static
// primitive can intersect any segment from origin to the overhead area lamp.
ACG_HD ACG_ALWAYS_INLINE float visibility_screen_only(Ray ray,float dist,int stage=2) {
    if constexpr(!room_has_screen) {
        (void)ray; (void)dist; (void)stage;
        return 1.f;
    } else {
        if(stage==0) return 1.f;
        const float limit=dist-3.f*eps;
        return visibility_room_screen(ray,invdir(ray.d),eps,limit);
    }
}

ACG_HD ACG_NOINLINE inline float visibility_table_dispatch(const StaticScene& s,ACG_RAY_REF r,Vec inv,
                                                           float limit,float through,bool packed_ray) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    if constexpr(host_packed_table4.valid) {
        if(packed_ray) {
            const PackedTable4& pt=host_packed_table4;
            Hit h; h.t=limit;
            if(!(r.o.y>=pt.slate_by && inv.y>0.f)) {
                intersect_bored_block<false>(s.p[pt.slate_idx],r,inv,eps,h);
                if(h.t<limit) return 0.f;
            }
            const float32x4_t ox=vdupq_n_f32(r.o.x), oz=vdupq_n_f32(r.o.z);
            const float32x4_t ix=vdupq_n_f32(inv.x), iz=vdupq_n_f32(inv.z);
            const float ty_top=(pt.rail_by-r.o.y)*inv.y;
            {
                const float ty0=(pt.rail_ay-r.o.y)*inv.y;
                const float ya=hi(eps,lo(ty0,ty_top)), yb=lo(limit,hi(ty0,ty_top));
                if(ya<=yb) {
                    uint32_t rm=slab_mask4_xz(pt.rail_ax,pt.rail_az,pt.rail_bx,pt.rail_bz,
                                              ox,oz,ix,iz,vdupq_n_f32(ya),vdupq_n_f32(yb)) & pt.rail_mask;
                    for(; rm; rm&=rm-1) {
                        intersect_rail_or_cushion<false>(s.p[pt.rail_idx[__builtin_ctz(rm)]],r,inv,eps,h);
                        if(h.t<limit) return 0.f;
                    }
                }
            }
            {
                const float ty0=(pt.cush_ay-r.o.y)*inv.y;
                const float ya=hi(eps,lo(ty0,ty_top)), yb=lo(limit,hi(ty0,ty_top));
                if(ya<=yb) {
                    const float32x4_t yav=vdupq_n_f32(ya), ybv=vdupq_n_f32(yb);
                    uint32_t cm=slab_mask8_xz(pt.cush_ax,pt.cush_az,pt.cush_bx,pt.cush_bz,ox,oz,ix,iz,yav,ybv) & pt.cushion_mask;
                    for(; cm; cm&=cm-1) {
                        intersect_rail_or_cushion<false>(s.p[pt.cushion_idx[__builtin_ctz(cm)]],r,inv,eps,h);
                        if(h.t<limit) return 0.f;
                    }
                }
            }
            {
                const float ty0=(pt.well_ay-r.o.y)*inv.y;
                const float ya=hi(eps,lo(ty0,ty_top)), yb=lo(limit,hi(ty0,ty_top));
                if(ya<=yb) {
                    const float32x4_t yav=vdupq_n_f32(ya), ybv=vdupq_n_f32(yb);
                    uint32_t wm=slab_mask8_xz(pt.well_ax,pt.well_az,pt.well_bx,pt.well_bz,ox,oz,ix,iz,yav,ybv) & pt.well_mask;
                    for(; wm; wm&=wm-1) {
                        intersect_well<false>(s.p[pt.well_idx[__builtin_ctz(wm)]].box,r,inv,eps,h);
                        if(h.t<limit) return 0.f;
                    }
                }
            }
            return through;
        }
    } else
#endif
#ifdef ACG_PACKED_ROOM
    if(packed_ray) {
        const PackedSlabs slabs{r.o,inv,eps};
        return any_hit_table_static(s.p,packed_table.data(),static_cast<int>(packed_table.size()),
                                    r,inv,eps,limit,slabs) ? 0.f : through;
    }
#else
    (void)packed_ray;
#endif
    const OrderedTree& tt=table_bvh();
    return any_hit_table_static(s.p,tt.n,tt.size,r,inv,eps,limit,ScalarSlabs{r,inv,eps}) ? 0.f : through;
}

ACG_HD inline bool any_hit_table_dispatch(const StaticScene& s,ACG_RAY_REF r,Vec inv,float limit,bool packed_ray) {
    return visibility_table_dispatch(s,r,inv,limit,1.f,packed_ray)==0.f;
}

ACG_HD ACG_NOINLINE inline float visibility_static_fallback(const StaticScene& s,Ray r,Vec inv,int stage,float limit,
                                                     bool interior,bool ordered_interval,bool packed_ray) {
#if defined(ACG_PACKED_ROOM)
    if(ordered_interval && (interior || packed_ray)) {
        const PackedSlabs slabs{r.o,inv,eps};
        if(interior && inv.y>0 && (r.o.y>=pocket_top || clears_table_center(r.o,inv,limit))) {
            return visibility_static_any_hit(s.p,packed_above_rails.data(),
                                             static_cast<int>(packed_above_rails.size()),
                                             r,inv,stage,eps,limit,slabs);
        }
        const PackedNode* nodes=interior?packed_interior.data():packed_room.data();
        const int count=interior?static_cast<int>(packed_interior.size()):static_cast<int>(packed_room.size());
        return visibility_static_any_hit(s.p,nodes,count,r,inv,stage,eps,limit,slabs);
    }
    const Node* nodes=interior?interior_tree.n:s.n;
    const int count=interior?interior_tree.size:s.nodes;
    return visibility_static_any_hit(s.p,nodes,count,r,inv,stage,eps,limit,ScalarSlabs{r,inv,eps});
#elif !defined(__CUDA_ARCH__)
    (void)ordered_interval; (void)packed_ray;
    const Node* nodes=interior?interior_tree.n:s.n;
    const int count=interior?interior_tree.size:s.nodes;
    return visibility_static_any_hit(s.p,nodes,count,r,inv,stage,eps,limit,ScalarSlabs{r,inv,eps});
#else
    (void)interior; (void)ordered_interval; (void)packed_ray;
    return visibility_static_any_hit(s.p,s.n,s.nodes,r,inv,stage,eps,limit,ScalarSlabs{r,inv,eps});
#endif
}

#if !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
ACG_HD ACG_NOINLINE inline float visibility_balls_only_fallback(const Ray& r,Vec inv,float limit,
                                                                const Balls& balls,int stage,float through) {
    return any_hit_balls(r,inv,balls,stage,eps,limit) ? 0.f : through;
}

ACG_HD ACG_CPU_NOINLINE inline float visibility_balls_only(const Ray& r,Vec inv,float limit,
                                                       const Balls& balls,int stage,float through,bool packed_ray) {
#ifdef ACG_PACKED_ROOM
    if(balls.tree && packed_ray && balls.tree->packed_safe) {
        return ball_bvh_detail::any_hit(*balls.tree,balls,r,stage,eps,limit,PackedSlabs{r.o,inv,eps}) ? 0.f : through;
    }
#else
    (void)packed_ray;
#endif
    return visibility_balls_only_fallback(r,inv,limit,balls,stage,through);
}

ACG_HD ACG_NOINLINE inline float visibility_interior_objects(const Ray& r,Vec inv,float limit,const Balls& balls,
                                                             int stage,float through,bool test_balls,bool test_table,
                                                             bool packed_ray) {
    if(test_balls) {
#ifdef ACG_PACKED_ROOM
        if(balls.tree && packed_ray) {
            const PackedSlabs slabs{r.o,inv,eps};
            if(any_hit_balls(r,inv,balls,stage,eps,limit,&slabs)) return 0.f;
        } else
#endif
        if(any_hit_balls(r,inv,balls,stage,eps,limit)) return 0.f;
    }
    if(test_table) return visibility_table_dispatch(room(),r,inv,limit,through,packed_ray);
    return through;
}

ACG_HD ACG_NOINLINE inline float visibility_with_inverse_general(const Ray& r,Vec inv,float limit,const Balls& balls,
                                                                 int stage,bool skip_static,
                                                                 bool known_interior,bool skip_balls) {
    const bool ordered_interval=!isnan(limit);
    const bool miss_balls=skip_balls || (ordered_interval && (
        (r.o.y>balls.box.b.y && r.d.y>=0.f) || (r.o.y<balls.box.a.y && r.d.y<=0.f)));
    if(!miss_balls) {
#ifdef ACG_PACKED_ROOM
        if(balls.tree && ordered_interval && packed_full_ray(r.o,inv)) {
            const PackedSlabs slabs{r.o,inv,eps};
            if(any_hit_balls(r,inv,balls,stage,eps,limit,&slabs)) return 0.f;
        } else
#endif
        if(any_hit_balls(r,inv,balls,stage,eps,limit)) return 0.f;
    }
    if(skip_static) return 1.f;
    const StaticScene &s=room();
    const bool interior=known_interior || inside_room(r.o,inv,limit);
#ifdef ACG_PACKED_ROOM
    return visibility_static_fallback(s,r,inv,stage,limit,interior,ordered_interval,
                                      ordered_interval && packed_full_ray(r.o,inv));
#else
    return visibility_static_fallback(s,r,inv,stage,limit,interior,ordered_interval,false);
#endif
}
#endif

ACG_HD inline float visibility_with_inverse(Ray r,Vec inv,float limit,const Balls &balls,int stage,
                                            bool skip_static=false,bool test_emitter=true,
                                            bool known_interior=false,bool skip_balls=false,
                                            int skip_edge_lamp=-1) {
#ifdef ACG_NO_ANY_HIT_SHADOW
    (void)skip_balls;
    if(stage==2 && test_emitter && !skip_static && emitter_hit(r,inv.y,eps,limit)<limit) return 0.f;
    if constexpr(phys_edge_lights_enabled) {
        if(stage==2 && !skip_static && any_hit_edge_lamps(r,eps,limit,skip_edge_lamp)) return 0.f;
    }
    Hit h;
    const bool interior=!skip_static && (known_interior || inside_room(r.o,inv,limit));
    // Overhead Lamp and physical EdgeLamps (honoring skip_edge_lamp) are already tested above,
    // so pass test_emitter=false to avoid double-testing or self-hitting the skipped edge lamp.
    if(!intersect_with_inverse<false>(r,inv,balls,stage,eps,limit,h,interior,skip_static,false)) return 1;
    if(h.mat!=Grille) return 0; // A thick refractor is not a straight shadow path.
    float through=1-coverage(r.o+r.d*h.t);
    while(through!=0 && intersect_with_inverse<false>(r,inv,balls,stage,h.t+eps,limit,h,interior,false,false)) {
        if(h.mat!=Grille) return 0;
        through*=1-coverage(r.o+r.d*h.t);
    }
    return through;
#else
    if(stage==2 && test_emitter && !skip_static && emitter_hit(r,inv.y,eps,limit)<limit) return 0.f;
    if constexpr(phys_edge_lights_enabled) {
        if(stage==2 && !skip_static && any_hit_edge_lamps(r,eps,limit,skip_edge_lamp)) return 0.f;
    }
    const bool ordered_interval=!isnan(limit);
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
    if constexpr(room_decomp_valid) {
        if(ACG_UNLIKELY(!ordered_interval))
            return visibility_with_inverse_general(r,inv,limit,balls,stage,skip_static,known_interior,skip_balls);
        const bool interior=skip_static || known_interior || inside_room(r.o,inv,limit);
        if(ACG_UNLIKELY(!interior))
            return visibility_with_inverse_general(r,inv,limit,balls,stage,skip_static,known_interior,skip_balls);
        bool test_balls=!skip_balls && !((r.o.y>balls.box.b.y && r.d.y>=0.f) || (r.o.y<balls.box.a.y && r.d.y<=0.f));
        bool packed_ray=false;
#ifdef ACG_PACKED_ROOM
        bool checked_packed=false;
#endif
        if(test_balls) {
#ifdef ACG_PACKED_ROOM
            packed_ray=packed_full_ray(r.o,inv);
            checked_packed=true;
            test_balls=(packed_ray && balls.inside_room)
                ? overlaps_finite(balls.box,r.o,inv,eps,limit)
                : overlaps(balls.box,r,inv,eps,limit);
#else
            test_balls=overlaps(balls.box,r,inv,eps,limit);
#endif
        }
        float through=1.f;
        bool test_table=false;
        if(!skip_static) {
            if constexpr(room_has_screen) {
                if(stage!=0) {
                    through=visibility_room_screen(r,inv,eps,limit);
                    if(through==0.f) return 0.f;
                }
            }
            if constexpr(room_has_table) {
                const RoomDecomposition& d=room_decomposition();
                if(!(inv.y>0 && (r.o.y>=pocket_top || (r.o.y>=0 && clears_table_cross(r.o,inv,limit))))) {
#ifdef ACG_PACKED_ROOM
                    if(!checked_packed) packed_ray=packed_full_ray(r.o,inv);
                    test_table=packed_ray ? overlaps_finite(d.table_box,r.o,inv,eps,limit)
                                          : overlaps(d.table_box,r,inv,eps,limit);
#else
                    test_table=overlaps(d.table_box,r,inv,eps,limit);
#endif
                }
            }
        }
        if(!test_balls && !test_table) return through;
        if(test_balls && !test_table)
            return visibility_balls_only(r,inv,limit,balls,stage,through,packed_ray);
        if(!test_balls && test_table)
            return visibility_table_dispatch(room(),r,inv,limit,through,packed_ray);
        return visibility_interior_objects(r,inv,limit,balls,stage,through,test_balls,test_table,packed_ray);
    }
#endif
#if !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
    const bool miss_balls=skip_balls || (ordered_interval && (
        (r.o.y>balls.box.b.y && r.d.y>=0.f) || (r.o.y<balls.box.a.y && r.d.y<=0.f)));
#else
    const bool miss_balls=skip_balls;
#endif
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    if(!miss_balls) {
        if(balls.tree && ordered_interval && packed_full_ray(r.o,inv)) {
            const PackedSlabs slabs{r.o,inv,eps};
            if(any_hit_balls(r,inv,balls,stage,eps,limit,&slabs)) return 0.f;
        } else {
            if(any_hit_balls(r,inv,balls,stage,eps,limit)) return 0.f;
        }
    }
#elif defined(ACG_PACKED_ROOM)
    const bool packed_ray=ordered_interval && packed_full_ray(r.o,inv);
    if(!miss_balls) {
        if(balls.tree && packed_ray) {
            const PackedSlabs slabs{r.o,inv,eps};
            if(any_hit_balls(r,inv,balls,stage,eps,limit,&slabs)) return 0.f;
        } else {
            if(any_hit_balls(r,inv,balls,stage,eps,limit)) return 0.f;
        }
    }
#else
    constexpr bool packed_ray=false;
    if(!miss_balls && any_hit_balls(r,inv,balls,stage,eps,limit)) return 0.f;
#endif
    if(skip_static) return 1.f;
    const StaticScene &s=room();
    const bool interior=known_interior || inside_room(r.o,inv,limit);
#ifndef ACG_NO_FAST_ROOM
    if constexpr(room_decomp_valid) {
        if(interior && ordered_interval) {
            float through=1.f;
            if constexpr(room_has_screen) {
                if(stage!=0) {
                    through=visibility_room_screen(r,inv,eps,limit);
                    if(through==0.f) return 0.f;
                }
            }
            if constexpr(room_has_table) {
                const RoomDecomposition& d=room_decomposition();
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
                if(!(inv.y>0 && (r.o.y>=pocket_top || (r.o.y>=0 && clears_table_center(r.o,inv,limit))))) {
                    const bool pr=packed_full_ray(r.o,inv);
                    if((pr ? overlaps_finite(d.table_box,r.o,inv,eps,limit)
                           : overlaps(d.table_box,r,inv,eps,limit)) &&
                       any_hit_table_dispatch(s,r,inv,limit,pr)) return 0.f;
                }
#else
                const bool skip_table=(inv.y>0 && (r.o.y>=pocket_top ||
                                      (r.o.y>=0 && clears_table_center(r.o,inv,limit)))) ||
                                      !overlaps(d.table_box,r,inv,eps,limit);
                if(!skip_table && any_hit_table_dispatch(s,r,inv,limit,packed_ray)) return 0.f;
#endif
            }
            return through;
        }
    }
#endif
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    return visibility_static_fallback(s,r,inv,stage,limit,interior,ordered_interval,
                                      ordered_interval && packed_full_ray(r.o,inv));
#else
    return visibility_static_fallback(s,r,inv,stage,limit,interior,ordered_interval,packed_ray);
#endif
#endif
}

ACG_HD inline float visibility(Ray r,float limit,const Balls &balls,int stage,bool skip_static=false,
                               bool test_emitter=true,bool known_interior=false,bool skip_balls=false) {
    return visibility_with_inverse(r,invdir(r.d),limit,balls,stage,skip_static,test_emitter,known_interior,skip_balls);
}

#if !defined(__CUDACC__) && !defined(__CUDA__)
constexpr float shadow_column_margin=.001f;
constexpr bool shadow_column_clear=clear_slate_column(point_light_position.y+shadow_column_margin);
#endif

// Fast zero-sqrt conservative check for stage-2 fill-light occlusion by the overhead area lamp.
// Assumes room-scale coordinates (|org|, |source| <= 16 m); inset of 1 mm covers float32 rounding.
ACG_HD inline bool occluded_by_lamp_fast(Vec org,Vec source) {
    if(!(source.y>light_y+4.f*eps && org.y<light_y-2.f*eps)) return false;
    const float dy=source.y-org.y;
    const float t_lamp=light_y-org.y;
    constexpr float hx=light_hx-.001f, hz=light_hz-.001f;
    return fabsf(org.x*dy+t_lamp*(source.x-org.x))<hx*dy &&
           fabsf((org.z-light_z)*dy+t_lamp*(source.z-org.z))<hz*dy;
}

ACG_HD inline float visibility_to_light(Vec origin,Vec source,const Balls &balls,int stage,
                                        int skip_edge_lamp=-1) {
    bool known_interior=false;
    bool skip_balls=false;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW)
    if constexpr(room_decomp_valid) {
        constexpr float room_margin=.001f;
        known_interior=inside_room_point(origin) && inside_room_point_inset(source,room_margin);
        if(known_interior) {
            constexpr float static_top_y=phys_edge_lights_enabled
                ? hi(room_interior_max_y,edge_light_y+edge_lamp_r) : room_interior_max_y;
            const float above_all_y=hi(balls.box.b.y,static_top_y)+room_margin;
            if(origin.y>above_all_y && source.y>above_all_y) {
                const bool straddles_lamp=stage==2 &&
                    ((source.y>light_y && origin.y<light_y) || (origin.y>light_y && source.y<light_y));
                if(!straddles_lamp) return 1.f;
                const Vec delta=source-origin;
                const float distance=sqrtf(dot(delta,delta));
                const Ray ray={origin,delta*(1/distance)};
                const float limit=distance-3*eps;
                return emitter_hit(ray,recip(ray.d.y),eps,limit)<limit?0.f:1.f;
            }
            skip_balls=origin.y>balls.box.b.y+room_margin && source.y>balls.box.b.y+room_margin;
        }
    }
#endif
    const Vec delta=source-origin;
    const float distance=sqrtf(dot(delta,delta));
    const Ray ray={origin,delta*(1/distance)};
    const float limit=distance-3*eps;
    const Vec inv=invdir(ray.d);
    // When the opaque fixture is between a receiver and the room fill,
    // it settles visibility without traversing the ball or room BVH.
    bool test_emitter=true;
    if(stage==2 && source.y>light_y && origin.y<light_y) {
        if(emitter_hit(ray,inv.y,eps,limit)<limit) return 0;
        test_emitter=false;
    } else if(stage==2 && ((source.y<light_y && origin.y<light_y) || (source.y>light_y && origin.y>light_y))) {
        test_emitter=false;
    }
    // At 16 m, binary32 rounding in the normalized plane depth and shadow
    // limit costs under 5 micrometres, within the 3*eps endpoint inset.
    if(source.y==light_y && distance>=eps && distance<=16.f)
        test_emitter=false;
    bool skip_static=false;
#if !defined(__CUDACC__) && !defined(__CUDA__)
    if constexpr(shadow_column_clear) {
        // Both ends lie inside the clear column. The inset covers rounding in
        // the normalized direction and slab comparisons.
        constexpr float x=table_clear_x-shadow_column_margin,z=table_clear_z-shadow_column_margin;
        // A segment ending exactly in the emitter plane uses normal traversal.
        // The other upward segments either cannot reach it or were tested above.
        skip_static=(stage!=2 || source.y!=light_y) && fabsf(source.z)<z && fabsf(origin.z)<z &&
            fabsf(source.x)<x && fabsf(origin.x)<x &&
            origin.y>0 && source.y>origin.y && source.y<=point_light_position.y && limit>=eps;
    }
#endif
    return visibility_with_inverse(ray,inv,limit,balls,stage,skip_static,test_emitter,known_interior,skip_balls,skip_edge_lamp);
}

// Inline fast visibility helper specialized for physical cylindrical EdgeLamp shadow rays.
// Used both by outlined visibility_to_edge_lamp_cold (megakernels) and inline by Wavefront shadow kernel.
ACG_HD inline float visibility_to_edge_lamp_inline(
    Vec origin, Vec source, const Balls& balls, int stage, int skip_edge_lamp) {
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
    if constexpr (room_decomp_valid && phys_edge_lights_enabled) {
        constexpr float room_margin = .001f;
        if (stage == 2 && skip_edge_lamp >= 0 &&
            inside_room_point(origin) && inside_room_point_inset(source, room_margin)) {
            // Fast-path A: High bounce origin -> EdgeLamp strictly above balls & table.
            const float above_bt = hi(balls.box.b.y, pocket_top) + room_margin;
            if (origin.y > above_bt && source.y > above_bt) {
                const Vec delta = source - origin;
                const float distance = sqrtf(dot(delta, delta));
                const float limit = distance - 3.f * eps;
                if (isfinite(distance) && distance > 0.f && isfinite(limit)) {
                    const Ray ray = {origin, delta * (1.f / distance)};
                    const Vec inv = invdir(ray.d);
                    const bool test_lamp =
                        !((source.y < light_y && origin.y < light_y) || (source.y > light_y && origin.y > light_y)) &&
                        !(source.y == light_y && distance >= eps && distance <= 16.f);
                    if (test_lamp && emitter_hit(ray, inv.y, eps, limit) < limit) return 0.f;
                    if (any_hit_edge_lamps(ray, eps, limit, skip_edge_lamp)) return 0.f;
                    if constexpr (room_has_screen)
                        return visibility_room_screen(ray, inv, eps, limit);
                    return 1.f;
                }
            }
            // Fast-path B: Upper ball hemisphere -> EdgeLamp strictly above table and below Screen & Lamp.
            constexpr float edge_band_hi = edge_light_y + edge_lamp_r + 1.e-4f;
            constexpr bool edge_band_clear =
                (edge_band_hi + 1.e-3f < light_y) &&
                (!room_has_screen || (edge_band_hi + 1.e-3f < room_screen_min_y));
            if constexpr (edge_band_clear) {
                if (origin.y > pocket_top + room_margin && origin.y <= edge_band_hi &&
                    source.y > pocket_top + room_margin && source.y <= edge_band_hi) {
                    const Vec delta = source - origin;
                    const float distance = sqrtf(dot(delta, delta));
                    const float limit = distance - 3.f * eps;
                    if (isfinite(distance) && distance > 0.f && isfinite(limit)) {
                        const Ray ray = {origin, delta * (1.f / distance)};
                        if (any_hit_edge_lamps(ray, eps, limit, skip_edge_lamp)) return 0.f;
                        if ((origin.y > balls.box.b.y && ray.d.y >= 0.f) ||
                            (origin.y < balls.box.a.y && ray.d.y <= 0.f))
                            return 1.f;
                        const Vec inv = invdir(ray.d);
#ifdef ACG_PACKED_ROOM
                        const bool packed_ray = packed_full_ray(origin, inv);
                        const bool hit_b = (packed_ray && balls.inside_room)
                            ? overlaps_finite(balls.box, origin, inv, eps, limit)
                            : overlaps(balls.box, ray, inv, eps, limit);
                        return hit_b ? visibility_balls_only(ray, inv, limit, balls, 2, 1.f, packed_ray) : 1.f;
#else
                        return overlaps(balls.box, ray, inv, eps, limit)
                            ? visibility_balls_only(ray, inv, limit, balls, 2, 1.f, false) : 1.f;
#endif
                    }
                }
                // Fast-path C: Table/Felt/Lower-Ball -> EdgeLamp strictly below Screen & Lamp (skips emitter_hit,
                // visibility_room_screen, and outer room walls; tests only edge lamps + balls + table).
                if (origin.y <= edge_band_hi && source.y <= edge_band_hi) {
                    const Vec delta = source - origin;
                    const float distance = sqrtf(dot(delta, delta));
                    const float limit = distance - 3.f * eps;
                    if (isfinite(distance) && distance > 0.f && isfinite(limit) && limit >= eps) {
                        const Ray ray = {origin, delta * (1.f / distance)};
                        if (any_hit_edge_lamps(ray, eps, limit, skip_edge_lamp)) return 0.f;
                        const Vec inv = invdir(ray.d);
                        bool test_balls = !((origin.y > balls.box.b.y && ray.d.y >= 0.f) ||
                                            (origin.y < balls.box.a.y && ray.d.y <= 0.f));
                        bool packed_ray = false;
#ifdef ACG_PACKED_ROOM
                        bool checked_packed = false;
#endif
                        if (test_balls) {
#ifdef ACG_PACKED_ROOM
                            packed_ray = packed_full_ray(origin, inv);
                            checked_packed = true;
                            test_balls = (packed_ray && balls.inside_room)
                                ? overlaps_finite(balls.box, origin, inv, eps, limit)
                                : overlaps(balls.box, ray, inv, eps, limit);
#else
                            test_balls = overlaps(balls.box, ray, inv, eps, limit);
#endif
                        }
                        bool test_table = false;
                        if constexpr (room_has_table) {
                            const RoomDecomposition& d = room_decomposition();
                            if (!(inv.y > 0.f && (origin.y >= pocket_top || (origin.y >= 0.f && clears_table_cross(origin, inv, limit))))) {
#ifdef ACG_PACKED_ROOM
                                if (!checked_packed) packed_ray = packed_full_ray(origin, inv);
                                test_table = packed_ray ? overlaps_finite(d.table_box, origin, inv, eps, limit)
                                                        : overlaps(d.table_box, ray, inv, eps, limit);
#else
                                test_table = overlaps(d.table_box, ray, inv, eps, limit);
#endif
                            }
                        }
                        if (!test_balls && !test_table) return 1.f;
                        if (test_balls && !test_table)
                            return visibility_balls_only(ray, inv, limit, balls, 2, 1.f, packed_ray);
                        if (!test_balls && test_table)
                            return visibility_table_dispatch(room(), ray, inv, limit, 1.f, packed_ray);
                        return visibility_interior_objects(ray, inv, limit, balls, 2, 1.f, true, true, packed_ray);
                    }
                }
            }
        }
    }
#endif
    return visibility_to_light(origin, source, balls, stage, skip_edge_lamp);
}

// Outlined visibility helper specialized for physical cylindrical EdgeLamp shadow rays (0 stack bloat in main kernels).
ACG_HD ACG_NOINLINE inline float visibility_to_edge_lamp_cold(
    Vec origin, Vec source, const Balls& balls, int stage, int skip_edge_lamp) {
    return visibility_to_edge_lamp_inline(origin, source, balls, stage, skip_edge_lamp);
}

#if !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
static constexpr bool area_lamp_inside_room=
    (-light_hx>room_min_x+.001f) && (light_hx<room_max_x-.001f) &&
    (light_y>room_min_y+.001f) && (light_y<room_max_y-.001f) &&
    (light_z-light_hz>room_min_z+.001f) && (light_z+light_hz<room_max_z-.001f);

ACG_HD ACG_NOINLINE inline float visibility_to_area_light(Vec origin,Vec source,const Balls &balls) {
    if constexpr(room_decomp_valid && area_lamp_inside_room) {
        constexpr float room_margin=.001f;
        if(ACG_UNLIKELY(!inside_room_point(origin) || source.y!=light_y ||
                        !(fabsf(source.x)<=light_hx) || !(fabsf(source.z-light_z)<=light_hz)))
            return visibility_to_light(origin,source,balls,2);
        constexpr float static_top_y=phys_edge_lights_enabled
            ? hi(room_interior_max_y,edge_light_y+edge_lamp_r) : room_interior_max_y;
        const float above_all_y=hi(balls.box.b.y,static_top_y)+room_margin;
        if(origin.y>above_all_y && light_y>above_all_y) return 1.f;
        const bool skip_balls=origin.y>balls.box.b.y+room_margin && light_y>balls.box.b.y+room_margin;
        const Vec delta=source-origin;
        const float distance=sqrtf(dot(delta,delta));
        const Vec dir=delta*(1/distance);
        const float limit=distance-3*eps;
        const Vec inv=invdir(dir);
        if(ACG_UNLIKELY(!(distance>=eps && distance<=16.f))) {
            const Ray ray{origin,dir};
            return visibility_with_inverse(ray,inv,limit,balls,2,false,true,true,skip_balls);
        }
        if constexpr(phys_edge_lights_enabled) {
            // Convex inner cavity strictly disjoint from all 4 EdgeLamp AABBs (including endcaps).
            constexpr float edge_cavity_x=rail_x-edge_lamp_r-8.f*eps;
            constexpr float edge_cavity_z=rail_z-edge_lamp_r-8.f*eps;
            constexpr auto cavity_disjoint = [&]() {
                if (!(edge_cavity_x > 0.f && edge_cavity_z > 0.f)) return false;
                for (int e = 0; e < 4; ++e) {
                    const Box eb = edge_lamp_box(e);
                    const bool sep_x = (eb.a.x >= edge_cavity_x) || (eb.b.x <= -edge_cavity_x);
                    const bool sep_z = (eb.a.z >= edge_cavity_z) || (eb.b.z <= -edge_cavity_z);
                    if (!(sep_x || sep_z)) return false;
                }
                return true;
            };
            static_assert(cavity_disjoint(),
                          "EdgeLamp inner cavity must be strictly disjoint from all 4 EdgeLamp AABBs");
            if(!(fabsf(origin.x)<edge_cavity_x && fabsf(source.x)<edge_cavity_x &&
                 fabsf(origin.z)<edge_cavity_z && fabsf(source.z)<edge_cavity_z)) {
                if(any_hit_edge_lamps({origin,dir},eps,limit,-1)) return 0.f;
            }
        }
        bool test_balls=!skip_balls && !((origin.y>balls.box.b.y && dir.y>=0.f) || (origin.y<balls.box.a.y && dir.y<=0.f));
#ifdef ACG_PACKED_ROOM
        constexpr bool packed_ray=true;
#else
        constexpr bool packed_ray=false;
#endif
        if(test_balls) {
#ifdef ACG_PACKED_ROOM
            test_balls=balls.inside_room
                ? overlaps_finite(balls.box,origin,inv,eps,limit)
                : overlaps(balls.box,{origin,dir},inv,eps,limit);
#else
            test_balls=overlaps(balls.box,{origin,dir},inv,eps,limit);
#endif
        }
        float through=1.f;
        if constexpr(room_has_screen) {
            through=visibility_room_screen({origin,dir},inv,eps,limit);
            if(through==0.f) return 0.f;
        }
        bool test_table=false;
        if constexpr(room_has_table) {
            const RoomDecomposition& d=room_decomposition();
            if(!(inv.y>0 && (origin.y>=pocket_top || (origin.y>=0 && clears_table_cross(origin,inv,limit))))) {
#ifdef ACG_PACKED_ROOM
                test_table=overlaps_finite(d.table_box,origin,inv,eps,limit);
#else
                test_table=overlaps(d.table_box,{origin,dir},inv,eps,limit);
#endif
            }
        }
        if(!test_balls && !test_table) return through;
        const Ray ray{origin,dir};
        if(test_balls && !test_table)
            return visibility_balls_only(ray,inv,limit,balls,2,through,packed_ray);
        if(!test_balls && test_table)
            return visibility_table_dispatch(room(),ray,inv,limit,through,packed_ray);
        return visibility_interior_objects(ray,inv,limit,balls,2,through,test_balls,test_table,packed_ray);
    }
    return visibility_to_light(origin,source,balls,2);
}
#endif
#ifndef ACG_AREA_SAMPLES
#define ACG_AREA_SAMPLES 2
#endif
static_assert((ACG_AREA_SAMPLES)==1 || (ACG_AREA_SAMPLES)==2,
              "Expected one or two area-light samples");
constexpr int area_samples=ACG_AREA_SAMPLES;
#include "temporal_shadow.h"

enum class FeltPass { Full, Basis, Residual };

// View-independent first-hit diffuse basis. Keep Schlick's directional
// remainder, including any negative values, in the local estimator.
ACG_HD constexpr Vec felt_diffuse_basis(const Material& m) {
    return m.diffuse*(grey(1)-m.f0);
}

template<FeltPass Pass>
ACG_HD inline Vec area_brdf(Vec f,const Material& m) {
    if constexpr (Pass==FeltPass::Basis) return grey(1/pi);
    if constexpr (Pass==FeltPass::Residual) return f-felt_diffuse_basis(m)*(1/pi);
    return f;
}

ACG_HD ACG_NOINLINE inline float temporal_light_visibility(Vec p,Vec org,Vec source,bool area,const Balls& balls,
                                                    int stage,const TemporalShadowAccess& temporal,int light_idx) {
    if(temporal.state->store_frame) {
        const float vis=visibility_to_light(org,source,balls,stage);
        temporal_vis_store(*temporal.packed_sample,light_idx,vis);
        if(temporal.stores) ++(*temporal.stores);
        return vis;
    }
    float saved=0.f;
    if(temporal_vis_decode(*temporal.packed_sample,light_idx,saved) &&
       temporal_shadow_ray_clear_fast(p,org,source,area,*temporal.state,temporal.cell)) {
        if(temporal.hits) ++(*temporal.hits);
        return saved;
    }
    const float vis=visibility_to_light(org,source,balls,stage);
    if(temporal.misses) ++(*temporal.misses);
    return vis;
}

struct PathControl {
    int8_t rr_start=3;           // Depth where non-delta RR activates (0..3; default 3 = baseline).
    int8_t indirect_nee=0;       // 0=full, 1=1-area+1-pt on depth>=1, 2=stochastic 1-light MIS on depth>=1.
    int8_t primary_nee=0;        // 0=full (2 area + 1 pt), 1=1-area+1-pt on depth==0, 2=1-area + RR fill light (p=0.25).
    int8_t glass_split=0;        // 0=stochastic Fresnel, 1=depth==0 split, 2=+depth==1 exit split, 3=+skip depth>=3 RR on delta glass (Wavefront also splits depth==2 single-ball internal exit for unbiased variance reduction; omitted in legacy 255r megakernel to preserve sm_90 spill caps), 4=depth==0 split only + delta RR at depth>=4 (q>=0.25).
    uint8_t unocc_area_spp:4;    // 0=baseline, 2=2x1 antithetic / 4=2x2 multi-jittered zero-shadow-ray area samples on certified unoccluded Felt.
    uint8_t caustic_suppress:1;  // 1=suppress Felt->Glass(refract)->Lamp/EdgeLamp direct emission when caustic photon map is active.
    uint8_t floor_led_umbra:1;   // 1=compile-time certified inner Floor LED umbra culling (0 bias, 0 stack).
    uint8_t skip_d0_edge_led:1;  // 1=decoupled LED-direct pass owns depth-0 physical edge LED NEE + depth-1 EdgeLamp hit.
    uint8_t edge_bounce_pn:1;    // 1=normal-weighted 1-of-4 physical edge-lamp NEE on all depth>=1 bounces.
    uint8_t area_stratify:1;     // 0=baseline, 1=unbiased symmetry-adaptive antithetic 2x1 area-light pairing.
    uint8_t flux_nee:1;          // 0=fixed p_area/p_pt, 1=unbiased flux-proportional light selection on inee=2/pnee=2.
    uint8_t analytic_stratify:1; // 0=baseline, 1=2 strictly unbiased stratified/antithetic z-slices on analytic penumbra.
    uint8_t bounce_stbn:1;       // 0=baseline, 1=unbiased bounce-1 STBN + temporal QMC on NEE/RR/direction.
    uint8_t unocc_cushion:2;     // 0=baseline, 1=certified unoccluded CushionCloth (2/4x), 2=always 2x2 (4x) on CushionCloth.
    uint8_t unocc_floor:2;       // 0=off (0-byte exact), 1=certified Floor umbra/unocc + 1x clipped analytic, 2=+2x1/2x2 stratified clipped & penumbra Floor NEE.
    uint8_t rr_mode:3;           // 0=legacy linear RR, 1..5=selective RR modes, 6=+skip depth-0 Floor RR & safe dark-surface floor.
    uint8_t unocc_timber:3;      // 0=Tier-1 vis=1 only, 1=eval_unocc_area_sp on flat Timber tops, 2=2x2 far + 2x1 other3, 3=+4x ScreenOnly, 4=4/4/4, 5=4/8/8, 6=4/16/16.
    uint8_t analytic_area_cv:2;  // 0=off (0-byte exact), 1=Analytic Stokes area-light CV, 2=+deterministic unocc table fill point light.
    uint8_t indirect_cv:2;       // 0=off, 1=strictly unbiased static-room indirect CV, 2=CV + lowered residual RR.
    uint8_t edge_wake_strat:2;   // 0=1 sample/edge, 1=2, 2=4, 3=8 shifted-grid stratified equiangular edge samples.
    uint8_t edge_wake_mask:4;    // per-light 4-bit wake mask (bits 0..3): stratify ONLY shadowed edge lamps!
    ACG_HD constexpr PathControl(int rr=3,int inee=0,int pnee=0,int gs=0,int astr=0,int fnee=0,int uas=0,int utim=0,int anstr=0,int bstbn=0,int rrm=0,int ucush=0,int icv=0,int aacv=0,int uflr=0,int ews=0,int ewm=0,int csup=0,int flu=1,int ebpn=0)
        : rr_start(static_cast<int8_t>(rr)), indirect_nee(static_cast<int8_t>(inee)),
          primary_nee(static_cast<int8_t>(pnee)), glass_split(static_cast<int8_t>(gs)),
          unocc_area_spp(static_cast<uint8_t>(uas & 15)),
          caustic_suppress(static_cast<uint8_t>(csup & 1)),
          floor_led_umbra(static_cast<uint8_t>(flu & 1)),
          skip_d0_edge_led(0u),
          edge_bounce_pn(static_cast<uint8_t>(ebpn & 1)),
          area_stratify(static_cast<uint8_t>(astr & 1)),
          flux_nee(static_cast<uint8_t>(fnee & 1)),
          analytic_stratify(static_cast<uint8_t>(anstr & 1)),
          bounce_stbn(static_cast<uint8_t>(bstbn & 1)),
          unocc_cushion(static_cast<uint8_t>(ucush & 3)),
          unocc_floor(static_cast<uint8_t>(uflr & 3)),
          rr_mode(static_cast<uint8_t>(rrm & 7)),
          unocc_timber(static_cast<uint8_t>(utim & 7)),
          analytic_area_cv(static_cast<uint8_t>(aacv & 3)),
          indirect_cv(static_cast<uint8_t>(icv & 3)),
          edge_wake_strat(static_cast<uint8_t>(ews & 3)),
          edge_wake_mask(static_cast<uint8_t>(ewm & 15)) {}
};
static_assert(sizeof(PathControl)==8,"PathControl must stay exactly 8 bytes (single 64-bit register)");

// Packed shading geometry passed by const& across trace -> lighting -> direct_sample
// to avoid spilling 15+ Vec floats across the AArch64 8-FP-register ABI boundary.
struct ShadePoint { Vec p, n, wo, geometric, origin; };

#if !defined(ACG_NO_FAST_HOTPATH)
ACG_HD ACG_CPU_NOINLINE inline Vec sample_direction_uv_sp(
    const ShadePoint& sp,float rough,float specular_probability,float choice,float u,float v) {
    return sample_direction_uv_impl(sp.n,sp.wo,rough,specular_probability,choice,u,v);
}

ACG_HD ACG_CPU_NOINLINE inline Vec sample_direction_sp(
    const ShadePoint& sp,float rough,float specular_probability,Rng& rng,const FirstSample& first) {
    float choice,u,v;
    if(first.stbn && first.sample<16u) {
        rng.advance_triple();
#if defined(__CUDA_ARCH__)
        const auto& p16=primary_prefix16_device.values;
#else
        const auto& p16=primary_prefix16_host.values;
#endif
        const uint32_t s=first.sample;
        choice=float(((uint32_t(p16[Lobe][s])<<24)+stbn_shift_u32(first,int(Lobe)))>>8)*0x1p-24f;
        u=float(((uint32_t(p16[DirectionU][s])<<24)+stbn_shift_u32(first,int(DirectionU)))>>8)*0x1p-24f;
        v=float(((uint32_t(p16[DirectionV][s])<<24)+stbn_shift_u32(first,int(DirectionV)))>>8)*0x1p-24f;
    } else if(first.sobol || (first.stbn && first.sample!=~0u)) {
        rng.advance_triple();
        choice=primary_sobol(first,Lobe);
        u=primary_sobol(first,DirectionU);
        v=primary_sobol(first,DirectionV);
    } else {
        choice=rng.next();
        u=rng.next();
        v=rng.next();
    }
    return sample_direction_uv_sp(sp,rough,specular_probability,choice,u,v);
}
// Register-packed 0-stack-frame BRDF evaluator taking wi in s0..s2 and b in s3 with sp/m/view by const&,
// eliminating caller-side wi stack spills and store-to-load forwarding stalls.
ACG_HD ACG_NOINLINE inline BrdfEval brdf_grazing_fallback_eval_sp(const Material& m,const ShadePoint& sp,Vec wi,
                                                                  const BrdfView& view,float denom_b,float base_pdf) {
    return brdf_grazing_fallback_eval(m,sp.n,sp.wo,wi,view,denom_b,base_pdf);
}

template<bool NeedPdf=true>
ACG_HD inline BrdfEval brdf_eval_sp(const Material& m,const ShadePoint& sp,Vec wi,float b,const BrdfView& view) {
    const float a=view.cosine;
    if(a<=0 || b<=0) return {grey(0),0.f};
    const float ps=view.specular_probability;
    const float base_pdf=NeedPdf?(view.diffuse_pdf_factor*b):0.f;
    if(ps==0) return {view.diffuse_over_pi,base_pdf};
    const Vec wo=sp.wo;
    const Vec h_raw=wo+wi;
    const float h2=dot(h_raw,h_raw);
    const float smith_arg=view.alpha_squared+(view.one_minus_a2*b)*b;
#ifdef ACG_PACKED_ROOM
    const float32x2_t sr=vsqrt_f32(float32x2_t{smith_arg,h2});
    const float denom_b=b+vget_lane_f32(sr,0);
    if(ACG_UNLIKELY(!(h2>1.e-6f))) return brdf_grazing_fallback_eval_sp(m,sp,wi,view,denom_b,base_pdf);
    const float h_len=vget_lane_f32(sr,1);
#else
    const float denom_b=b+sqrtf(smith_arg);
    if(ACG_UNLIKELY(!(h2>1.e-6f))) return brdf_grazing_fallback_eval_sp(m,sp,wi,view,denom_b,base_pdf);
    const float h_len=sqrtf(h2);
#endif
    const float nh_raw=hi(dot(sp.n,h_raw),0.f);
    const float nh_sq=lo(nh_raw*nh_raw,h2);
    const float t=h2-nh_sq*view.one_minus_a2;
    const float inv_prod=1.f/(t*t*denom_b);
    const float scale=(view.d_view_factor*(h2*h2))*inv_prod;
    const float pdf=NeedPdf?(base_pdf+ps*(scale*denom_b)):0.f;
#ifdef ACG_PACKED_ROOM
    const float om=clamp(1.f-.5f*h_len,0.f,1.f);
    const float om2=om*om;
    const float om5=om2*om2*om;
    const float32x4_t one=vdupq_n_f32(1.f);
    const float32x4_t f0v={m.f0.x,m.f0.y,m.f0.z,0.f};
    const float32x4_t diffv={view.diffuse_over_pi.x,view.diffuse_over_pi.y,view.diffuse_over_pi.z,0.f};
    const float32x4_t fv=vaddq_f32(f0v,vmulq_n_f32(vsubq_f32(one,f0v),om5));
    const float32x4_t res=vaddq_f32(vmulq_f32(vsubq_f32(one,fv),diffv),vmulq_n_f32(fv,2.f*scale));
    return {{vgetq_lane_f32(res,0),vgetq_lane_f32(res,1),vgetq_lane_f32(res,2)},pdf};
#else
    const Vec F=fresnel(m.f0,.5f*h_len);
    return {(grey(1)-F)*view.diffuse_over_pi+F*(2.f*scale),pdf};
#endif
}

template<FeltPass Pass=FeltPass::Full>
ACG_HD ACG_NOINLINE inline Vec direct_sample_sp_pt_ready_cold(
    const ShadePoint& sp,Vec source,Vec delta,float nd,float inv_dist,Vec intensity,
    const Material& m,const BrdfView& view,const Balls& balls,int stage,float cached) {
    const Vec wi=delta*inv_dist;
    const float c=nd*inv_dist;
    float vis=cached;
    if(vis<0.f) vis=visibility_to_light(sp.origin,source,balls,stage);
    if(vis==0) return grey(0);
    const BrdfEval ev=brdf_eval_sp<false>(m,sp,wi,c,view);
    return ev.f*intensity*(vis*c*(inv_dist*inv_dist));
}

template<FeltPass Pass=FeltPass::Full>
ACG_HD ACG_ALWAYS_INLINE Vec direct_sample_sp_pt(const ShadePoint& sp,Vec source,Vec intensity,
                                                 const Material& m,const BrdfView& view,const Balls &balls,int stage,
                                                 float cached,
                                                 const TemporalShadowAccess* temporal=nullptr,int temporal_light_idx=0) {
    const Vec delta=source-sp.p;
    const float nd=dot(sp.n,delta);
    if(nd<=0.f || dot(sp.geometric,delta)<0.f) return grey(0);
    const float d2=dot(delta,delta);
    const float inv_dist=1.f/sqrtf(d2);
    const Vec wi=delta*inv_dist;
    const float c=nd*inv_dist;
    float vis=cached;
    if(vis<0.f) {
        if(temporal)
            vis=temporal_light_visibility(sp.p,sp.origin,source,false,balls,stage,*temporal,temporal_light_idx);
        else
            vis=visibility_to_light(sp.origin,source,balls,stage);
    }
    if(vis==0) return grey(0);
    const BrdfEval ev=brdf_eval_sp<false>(m,sp,wi,c,view);
    return ev.f*intensity*(vis*c*(inv_dist*inv_dist));
}

template<FeltPass Pass=FeltPass::Full>
ACG_HD inline Vec direct_sample_sp_area_vis1(const ShadePoint& sp,Vec source,
                                             const Material& m,const BrdfView& view,bool compete,
                                             float nee_pdf_scale=float(area_samples)) {
    constexpr Vec intensity=emission();
    const Vec delta=source-sp.p;
    const float nd=dot(sp.n,delta);
    if(nd<=0.f || dot(sp.geometric,delta)<0.f || delta.y<=0.f) return grey(0);
    const float d2=dot(delta,delta);
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x2_t dpair=vdiv_f32(float32x2_t{1.f,light_area},float32x2_t{sqrtf(d2),nee_pdf_scale});
    const float inv_dist=vget_lane_f32(dpair,0);
    const float area_over_nee=vget_lane_f32(dpair,1);
#else
    const float inv_dist=1.f/sqrtf(d2);
    const float area_over_nee=light_area/nee_pdf_scale;
#endif
    const Vec wi=delta*inv_dist;
    const float c=nd*inv_dist;
    const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
    const float inv_lp_scaled=wi.y*(inv_dist*inv_dist)*area_over_nee;
    float weight=1.f;
    if(compete) {
        const float u=ev.pdf*inv_lp_scaled;
        weight=1.f/(1.f+u*u);
    }
    return area_brdf<Pass>(ev.f,m)*intensity*(c*weight*inv_lp_scaled);
}

template<FeltPass Pass=FeltPass::Full>
ACG_HD inline Vec direct_sample_sp_area(const ShadePoint& sp,Vec source,
                                        const Material& m,const BrdfView& view,const Balls &balls,int stage,
                                        float cached,bool compete,
                                        const TemporalShadowAccess* temporal=nullptr,int temporal_light_idx=0,
                                        float nee_pdf_scale=float(area_samples)) {
    constexpr Vec intensity=emission();
    const Vec delta=source-sp.p;
    const float nd=dot(sp.n,delta);
    if(nd<=0.f || dot(sp.geometric,delta)<0.f || delta.y<=0.f) return grey(0);
    float vis=cached;
    if(vis<0.f) {
        if(temporal)
            vis=temporal_light_visibility(sp.p,sp.origin,source,true,balls,stage,*temporal,temporal_light_idx);
        else {
#if !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
            vis=(stage==2)?visibility_to_area_light(sp.origin,source,balls)
                          :visibility_to_light(sp.origin,source,balls,stage);
#else
            vis=visibility_to_light(sp.origin,source,balls,stage);
#endif
        }
    }
    if(vis==0) return grey(0);
    const float d2=dot(delta,delta);
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x2_t dpair=vdiv_f32(float32x2_t{1.f,light_area},float32x2_t{sqrtf(d2),nee_pdf_scale});
    const float inv_dist=vget_lane_f32(dpair,0);
    const float area_over_nee=vget_lane_f32(dpair,1);
#else
    const float inv_dist=1.f/sqrtf(d2);
    const float area_over_nee=light_area/nee_pdf_scale;
#endif
    const Vec wi=delta*inv_dist;
    const float c=nd*inv_dist;
    const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
    const float inv_lp_scaled=wi.y*(inv_dist*inv_dist)*area_over_nee;
    float weight=1.f;
    if(compete) {
        const float u=ev.pdf*inv_lp_scaled;
        weight=1.f/(1.f+u*u);
    }
    return area_brdf<Pass>(ev.f,m)*intensity*(vis*c*weight*inv_lp_scaled);
}
#endif

template<FeltPass Pass=FeltPass::Full,bool Area=false>
ACG_HD inline Vec direct_sample_typed(Vec p,Vec n,Vec wo,Vec org,Vec source,Vec intensity,
                                      const Material& m,const BrdfView& view,const Balls &balls,int stage,
                                      float cached,bool compete,Vec geometric={},
                                      const TemporalShadowAccess* temporal=nullptr,int temporal_light_idx=0,
                                      float nee_pdf_scale=float(area_samples)) {
#ifndef ACG_NO_FAST_HOTPATH
    const Vec delta=source-p;
    const float nd=dot(n,delta);
    if(nd<=0.f || dot(geometric,delta)<0.f || (Area && delta.y<=0.f)) return grey(0);
    const float d2=dot(delta,delta);
    const float inv_dist=1.f/sqrtf(d2);
    const Vec wi=delta*inv_dist;
    const float c=nd*inv_dist;
#else
    Vec delta=source-p; float d2=dot(delta,delta),dist=sqrtf(d2); Vec wi=delta*(1/dist);
    float c=dot(n,wi); if(c<=0 || dot(geometric,wi)<0 || (Area && wi.y<=0)) return grey(0);
#endif
    // Aim from the offset origin to the actual sample (including near grazing).
    float vis=cached;
    if(vis<0.f) {
        if(temporal)
            vis=temporal_light_visibility(p,org,source,Area,balls,stage,*temporal,temporal_light_idx);
        else
            vis=visibility_to_light(org,source,balls,stage);
    }
    if(vis==0) return grey(0);
#ifndef ACG_NO_FAST_HOTPATH
    const BrdfEval ev=brdf_eval<Area>(m,n,wo,wi,c,view);
    const Vec f=ev.f; const float pdf=ev.pdf;
#else
    float pdf; const Vec f=brdf(m,n,wo,wi,c,view,pdf);
#endif
#ifndef ACG_NO_FAST_HOTPATH
    const float inv_d2=inv_dist*inv_dist;
    if constexpr (!Area) return f*intensity*(vis*c*inv_d2); // radiant intensity, inverse square
    const float inv_lp_scaled=wi.y*inv_d2*(light_area/nee_pdf_scale);
    float weight=1.f;
    if(compete) {
        const float u=pdf*inv_lp_scaled;
        weight=1.f/(1.f+u*u);
    }
    return area_brdf<Pass>(f,m)*intensity*(vis*c*weight*inv_lp_scaled);
#else
    if constexpr (!Area) return f*intensity*(vis*c/d2); // radiant intensity, inverse square
    float lp=d2/(wi.y*light_area);
    return area_brdf<Pass>(f,m)*intensity*(vis*c*(compete?power_weight(nee_pdf_scale*lp,pdf):1.f)/(lp*nee_pdf_scale));
#endif
}

template<FeltPass Pass=FeltPass::Full>
ACG_HD inline Vec direct_sample(Vec p,Vec n,Vec wo,Vec org,Vec source,Vec intensity,bool area,
                                const Material& m,const BrdfView& view,const Balls &balls,int stage,float cached,bool compete,
                                Vec geometric={},uint8_t* temporal_packed=nullptr,int temporal_light_idx=0,
                                const TemporalShadowState* temporal_state=nullptr,
                                const TemporalCellMask* temporal_cell=nullptr,
                                uint64_t* temporal_hits=nullptr,uint64_t* temporal_misses=nullptr,
                                uint64_t* temporal_stores=nullptr) {
    TemporalShadowAccess access{temporal_packed,temporal_state,temporal_cell,
                                temporal_hits,temporal_misses,temporal_stores};
    const TemporalShadowAccess* tptr=(temporal_packed && temporal_state && temporal_state->active)?&access:nullptr;
    if(area)
        return direct_sample_typed<Pass,true>(p,n,wo,org,source,intensity,m,view,balls,stage,
                                              cached,compete,geometric,tptr,temporal_light_idx);
    return direct_sample_typed<Pass,false>(p,n,wo,org,source,intensity,m,view,balls,stage,
                                           cached,compete,geometric,tptr,temporal_light_idx);
}
// Optional rail-midpoint short line lights (0.24 m, active only when ACG_EDGE_LIGHT_GAIN > 0).
ACG_HD inline Vec edge_line_sample(int i, float u) {
    const float s = 2.f * u - 1.f;
    return i==0?Vec{rail_x, edge_light_y, s*edge_line_half_z}:
           i==1?Vec{-rail_x, edge_light_y, s*edge_line_half_z}:
           i==2?Vec{s*edge_line_half_x, edge_light_y, rail_z}:
                Vec{s*edge_line_half_x, edge_light_y, -rail_z};
}
// Exact unbiased equiangular line-segment sampler (Kulla & Fajardo 2012):
// cancels the 1/d^2 singularity near rail edge lights with zero extra rays.
// Hoists segment-level invariants (h2, h, t0, dt) so stratified loops pay sqrtf+2*atan2f once.
struct EdgeLineEqui {
    float line_a, s_p, half_len, h2, h, t0, dt;
    bool along_z, valid;
};

ACG_HD inline EdgeLineEqui prep_edge_line_equiangular(int i, Vec p) {
    constexpr float ly = edge_light_y;
    const bool along_z = (i < 2);
    const float half_len = along_z ? edge_line_half_z : edge_line_half_x;
    const float line_a = along_z ? ((i == 0) ? rail_x : -rail_x)
                                 : ((i == 2) ? rail_z : -rail_z);
    const float p_a = along_z ? p.x : p.z;
    const float s_p = along_z ? p.z : p.x;
    const float da = line_a - p_a;
    const float dy = ly - p.y;
    const float h2 = da * da + dy * dy;
    EdgeLineEqui eq{line_a, s_p, half_len, h2, 0.f, 0.f, 0.f, along_z, false};
    if (!(h2 > 1e-8f)) return eq;
    const float h = sqrtf(h2);
    const float t0 = atan2f(-half_len - s_p, h);
    const float t1 = atan2f( half_len - s_p, h);
    const float dt = t1 - t0;
    if (!(dt > 1e-6f)) return eq;
    eq.h = h; eq.t0 = t0; eq.dt = dt; eq.valid = true;
    return eq;
}

ACG_HD inline Vec sample_edge_line_equiangular(int i, const EdgeLineEqui& eq, float u, float& out_weight) {
    constexpr float ly = edge_light_y;
    if (!eq.valid) {
        out_weight = 1.f;
        return edge_line_sample(i, u);
    }
    const float theta = eq.t0 + u * eq.dt;
    const float s_raw = eq.s_p + eq.h * tanf(theta);
    const float s = clamp(s_raw, -eq.half_len, eq.half_len);
    const float ds = s - eq.s_p;
    out_weight = (eq.dt * (eq.h2 + ds * ds)) / (2.f * eq.half_len * eq.h);
    return eq.along_z ? Vec{eq.line_a, ly, s} : Vec{s, ly, eq.line_a};
}

ACG_HD inline Vec edge_line_sample_equiangular(int i, Vec p, float u, float& out_weight) {
    return sample_edge_line_equiangular(i, prep_edge_line_equiangular(i, p), u, out_weight);
}

// Per-light sample count on depth==0 for physical or legacy edge lights:
// when edge_wake_mask != 0, ONLY shadowed light bits get stratified (cutting wake rays 16 -> 5!).
ACG_HD constexpr int edge_lamp_d0_samples(const PathControl& control, int i) {
    if (control.edge_wake_mask != 0u) {
        if (((control.edge_wake_mask >> i) & 1u) != 0u)
            return (control.edge_wake_strat > 0) ? (1 << control.edge_wake_strat) : 2;
        return 1;
    }
    return (control.edge_wake_strat > 0) ? (1 << control.edge_wake_strat) : 1;
}

// Deterministic shading-point-only algebraic importance weight for physical cylinder i in {0..3}
// (0 atan2f, 1 reciprocal sqrt [fast-math rsqrtf]; exact 1/(h*hl) near-field and 1/r^2 far-field scaling;
//  strictly positive everywhere with h2 > min_h^2 -> 100% unbiased MIS parity with eval_edge_lamp_pmf).
ACG_HD inline float eval_edge_lamp_weight_p(Vec p, int i) {
    const bool along_z = (i < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    const float ca = along_z ? ((i == 0) ? rail_x : -rail_x)
                             : ((i == 2) ? rail_z : -rail_z);
    const float va = (along_z ? p.x : p.z) - ca;
    const float vy = p.y - edge_light_y;
    const float h2 = va * va + vy * vy;
    constexpr float min_h = edge_lamp_r + 1e-4f;
    if (!(h2 > min_h * min_h)) return 0.f;
    const float ps = along_z ? p.z : p.x;
    const float abs_ps = fabsf(ps);
    const float ex = (abs_ps > hl) ? (abs_ps - hl) : 0.f;
    const float d_near2 = h2 + ex * ex;
    const float d_far2 = h2 + ps * ps + hl * hl;
    const float prod = d_near2 * d_far2;
    const float w = (prod > 1e-24f) ? (1.f / sqrtf(prod)) : 0.f;
    return (isfinite(w) && w > 0.f) ? w : 0.f;
}

// Normal-facing factor for physical cylinder i in {0..3} (0.05 floor preserves full support for exact MIS).
ACG_HD inline float eval_edge_lamp_normal_factor(Vec p, Vec n, int i) {
    const Vec mid = (i == 0) ? Vec{rail_x, edge_light_y, 0.f}
                  : (i == 1) ? Vec{-rail_x, edge_light_y, 0.f}
                  : (i == 2) ? Vec{0.f, edge_light_y, rail_z}
                             : Vec{0.f, edge_light_y, -rail_z};
    const Vec dm = mid - p;
    const float d2 = dot(dm, dm);
    const float cos_m = (d2 > 1e-12f) ? (dot(n, dm) / sqrtf(d2)) : 1.f;
    return hi(0.05f, cos_m);
}

// Normal-weighted importance weight for physical cylinder i in {0..3} (suppresses back-facing rails
// while retaining a 0.05 floor so full support is preserved for strictly unbiased MIS).
ACG_HD inline float eval_edge_lamp_weight_pn(Vec p, Vec n, int i) {
    const float wp = eval_edge_lamp_weight_p(p, i);
    if (!(wp > 0.f)) return 0.f;
    return eval_edge_lamp_normal_factor(p, n, i) * wp;
}

ACG_HD inline float eval_edge_lamp_pmf(Vec p, int i) {
    const float w0 = eval_edge_lamp_weight_p(p, 0);
    const float w1 = eval_edge_lamp_weight_p(p, 1);
    const float w2 = eval_edge_lamp_weight_p(p, 2);
    const float w3 = eval_edge_lamp_weight_p(p, 3);
    const float sum = w0 + w1 + w2 + w3;
    if (!(sum > 0.f)) return 0.f;
    const float wi = (i == 0) ? w0 : ((i == 1) ? w1 : ((i == 2) ? w2 : w3));
    return wi / sum;
}

// Exact surface-area PDF p_A(p_hit | prev, i) of the equiangular-axial + facing-cosine-azimuth
// cylindrical NEE sampler. Returns 0 if outside valid domain.
ACG_HD inline float eval_edge_lamp_area_pdf(Vec prev, Vec p_hit, Vec n_l, int i) {
    const bool along_z = (i < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    const float ca = along_z ? ((i == 0) ? rail_x : -rail_x)
                             : ((i == 2) ? rail_z : -rail_z);
    const float va = (along_z ? prev.x : prev.z) - ca;
    const float vy = prev.y - edge_light_y;
    const float h2 = va * va + vy * vy;
    constexpr float min_h = edge_lamp_r + 1e-4f;
    if (!(h2 > min_h * min_h)) return 0.f;
    const float h = sqrtf(h2);
    const float inv_h = 1.f / h;
    const float e1_a = va * inv_h, e1_y = vy * inv_h;
    const float cos_phi = (along_z ? n_l.x : n_l.z) * e1_a + n_l.y * e1_y;
    if (!(cos_phi > 0.f)) return 0.f;
    const float ps = along_z ? prev.z : prev.x;
    const float s_hit = along_z ? p_hit.z : p_hit.x;
    const float ds = s_hit - ps;
    const float dt = atan2f(hl - ps, h) - atan2f(-hl - ps, h);
    if (!(dt > 1e-6f)) return 0.f;
    const float p_s = h / (dt * (h2 + ds * ds));
    return p_s * (0.5f * cos_phi / edge_lamp_r);
}

// Overflow-free Power-Heuristic BSDF MIS weight for hitting EdgeLamp i from non-delta vertex prev.
ACG_HD inline float edge_lamp_bsdf_mis_weight(
    Vec prev, Vec p_hit, Vec n_l, float cos_l, int i, float prev_pdf, int depth, const PathControl& control) {
    const float eff_scale = (depth == 1 && control.edge_wake_strat != 3u)
        ? float(edge_lamp_d0_samples(control, i))
        : eval_edge_lamp_pmf(prev, i);
    if (!(eff_scale > 0.f)) return 1.f;
    const float p_A = eval_edge_lamp_area_pdf(prev, p_hit, n_l, i);
    if (!(p_A > 0.f)) return 1.f;
    const Vec d = p_hit - prev;
    const float d2 = dot(d, d);
    if (!(d2 > 1e-12f && cos_l > 0.f)) return 0.f;
    const float inv_lp = cos_l / (d2 * eff_scale * p_A);
    const float r = prev_pdf * inv_lp;
    if (!(r < 1e15f)) return 1.f;
    const float r2 = r * r;
    return r2 / (1.f + r2);
}

// Single physical cylinder NEE evaluation with exact Power-Heuristic MIS (eff_scale = N_i or pmf_i).
// Optional mis_scale (> 0) decouples MIS weight PMF from sampling PMF so normal-weighted sampling stays
// 100% strictly unbiased against position-only edge_lamp_bsdf_mis_weight (w_nee + w_bsdf === 1).
ACG_HD inline Vec eval_edge_lamp_one_mis(
    int i, Vec p, Vec n, Vec wo, Vec geometric, Vec origin,
    const Material& m, const BrdfView& view, const Balls& balls, int stage,
    float u_s, float u_phi, float eff_scale, bool compete,
    float mis_scale = -1.f) {
    const bool along_z = (i < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    const float ca = along_z ? ((i == 0) ? rail_x : -rail_x)
                             : ((i == 2) ? rail_z : -rail_z);
    const float va = (along_z ? p.x : p.z) - ca;
    const float vy = p.y - edge_light_y;
    const float h2 = va * va + vy * vy;
    constexpr float min_h = edge_lamp_r + 1e-4f;
    if (!(h2 > min_h * min_h)) return {};
    const float h = sqrtf(h2);
    const float inv_h = 1.f / h;
    const float e1_a = va * inv_h, e1_y = vy * inv_h;
    const float e2_a = -e1_y, e2_y = e1_a;
    const float ps = along_z ? p.z : p.x;
    const float t0 = atan2f(-hl - ps, h);
    const float t1 = atan2f( hl - ps, h);
    const float dt = t1 - t0;
    if (!(dt > 1e-6f)) return {};
    const float theta = t0 + u_s * dt;
    const float s = clamp(ps + h * tanf(theta), -hl, hl);
    const float ds = s - ps;
    const float p_s = h / (dt * (h2 + ds * ds));
    const float sin_phi = 2.f * u_phi - 1.f;
    const float cos_phi = sqrtf(hi(0.f, 1.f - sin_phi * sin_phi));
    if (!(cos_phi > 0.f)) return {};
    const float n_a = e1_a * cos_phi + e2_a * sin_phi;
    const float n_y = e1_y * cos_phi + e2_y * sin_phi;
    const Vec n_l = along_z ? Vec{n_a, n_y, 0.f} : Vec{0.f, n_y, n_a};
    const Vec q = along_z
        ? Vec{ca + edge_lamp_r * n_a, edge_light_y + edge_lamp_r * n_y, s}
        : Vec{s, edge_light_y + edge_lamp_r * n_y, ca + edge_lamp_r * n_a};
    const Vec delta = q - p;
    const float nd = dot(n, delta);
    if (nd <= 0.f || dot(geometric, delta) < 0.f) return {};
    const float nl_neg = -dot(n_l, delta);
    if (!(nl_neg > 0.f)) return {};
    const float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f)) return {};
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
    if constexpr (phys_edge_lights_enabled && floor_table_slab_cert_valid) {
        if (stage == 2 && origin.y < -0.5f && floor_org_inside_room(origin) &&
            floor_seg_hits_solid_table(origin, q))
            return {};
    }
#endif
    const float vis = visibility_to_edge_lamp_cold(origin, q, balls, stage, i);
    if (vis == 0.f) return {};
    const float inv_dist = 1.f / sqrtf(d2);
    const Vec wi = delta * inv_dist;
    const float cos_p = nd * inv_dist;
    const float cos_l = nl_neg * inv_dist;
#ifndef ACG_NO_FAST_HOTPATH
    const BrdfEval ev = brdf_eval<true>(m, n, wo, wi, cos_p, view);
    const Vec f = ev.f;
    const float bsdf_pdf = ev.pdf;
#else
    float bsdf_pdf = 0.f;
    const Vec f = brdf(m, n, wo, wi, cos_p, view, bsdf_pdf);
#endif
    const float p_A = p_s * (0.5f * cos_phi / edge_lamp_r);
    const float inv_lp = cos_l / (d2 * eff_scale * p_A);
    float w_mis = 1.f;
    if (compete) {
        const float inv_lp_mis = (mis_scale > 0.f) ? (cos_l / (d2 * mis_scale * p_A)) : inv_lp;
        const float u_m = bsdf_pdf * inv_lp_mis;
        w_mis = 1.f / (1.f + u_m * u_m);
    }
    return f * edge_lamp_radiance() * (vis * cos_p * w_mis * inv_lp);
}

// Exact diffuse/specular split counterpart of eval_edge_lamp_one_mis (used on opaque dielectric balls).
ACG_HD inline void eval_edge_lamp_one_mis_split(
    int i, Vec p, Vec n, Vec wo, Vec geometric, Vec origin,
    const Material& m, const BrdfView& view, const Balls& balls, int stage,
    float u_s, float u_phi, float eff_scale, bool compete,
    Vec& out_diff, Vec& out_spec) {
    const bool along_z = (i < 2);
    const float hl = along_z ? edge_line_half_z : edge_line_half_x;
    const float ca = along_z ? ((i == 0) ? rail_x : -rail_x)
                             : ((i == 2) ? rail_z : -rail_z);
    const float va = (along_z ? p.x : p.z) - ca;
    const float vy = p.y - edge_light_y;
    const float h2 = va * va + vy * vy;
    constexpr float min_h = edge_lamp_r + 1e-4f;
    if (!(h2 > min_h * min_h)) return;
    const float h = sqrtf(h2);
    const float inv_h = 1.f / h;
    const float e1_a = va * inv_h, e1_y = vy * inv_h;
    const float e2_a = -e1_y, e2_y = e1_a;
    const float ps = along_z ? p.z : p.x;
    const float t0 = atan2f(-hl - ps, h);
    const float t1 = atan2f( hl - ps, h);
    const float dt = t1 - t0;
    if (!(dt > 1e-6f)) return;
    const float theta = t0 + u_s * dt;
    const float s = clamp(ps + h * tanf(theta), -hl, hl);
    const float ds = s - ps;
    const float p_s = h / (dt * (h2 + ds * ds));
    const float sin_phi = 2.f * u_phi - 1.f;
    const float cos_phi = sqrtf(hi(0.f, 1.f - sin_phi * sin_phi));
    if (!(cos_phi > 0.f)) return;
    const float n_a = e1_a * cos_phi + e2_a * sin_phi;
    const float n_y = e1_y * cos_phi + e2_y * sin_phi;
    const Vec n_l = along_z ? Vec{n_a, n_y, 0.f} : Vec{0.f, n_y, n_a};
    const Vec q = along_z
        ? Vec{ca + edge_lamp_r * n_a, edge_light_y + edge_lamp_r * n_y, s}
        : Vec{s, edge_light_y + edge_lamp_r * n_y, ca + edge_lamp_r * n_a};
    const Vec delta = q - p;
    const float nd = dot(n, delta);
    if (nd <= 0.f || dot(geometric, delta) < 0.f) return;
    const float nl_neg = -dot(n_l, delta);
    if (!(nl_neg > 0.f)) return;
    const float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f)) return;
    const float vis = visibility_to_edge_lamp_cold(origin, q, balls, stage, i);
    if (vis == 0.f) return;
    const float inv_dist = 1.f / sqrtf(d2);
    const Vec wi = delta * inv_dist;
    const float cos_p = nd * inv_dist;
    const float cos_l = nl_neg * inv_dist;
    const BrdfSplitEval ev = brdf_eval_split<true>(m, n, wo, wi, cos_p, view);
    const float p_A = p_s * (0.5f * cos_phi / edge_lamp_r);
    const float inv_lp = cos_l / (d2 * eff_scale * p_A);
    float w_mis = 1.f;
    if (compete) {
        const float u_m = ev.pdf * inv_lp;
        w_mis = 1.f / (1.f + u_m * u_m);
    }
    const Vec w_rad = edge_lamp_radiance() * (vis * cos_p * w_mis * inv_lp);
    out_diff = out_diff + ev.f_diff * w_rad;
    out_spec = out_spec + ev.f_spec * w_rad;
}

// Depth>=1 full-BRDF 1-of-4 irradiance-weighted NEE + exact Power-Heuristic MIS (replaces diffuse-only hack).
// Also reused at depth-0 when control.edge_wake_strat == 3u (non-wake SVGF fast 1-of-4 MIS).
ACG_HD inline Vec edge_lamp_direct_bounce(
    Vec p, Vec n, Vec wo, Vec geometric, const Material& m, const BrdfView& view,
    const Balls& balls, int stage, Rng& rng, bool compete, bool floor_led_umbra = true,
    bool normal_weight = false);

// Zero-ABI-overhead secondary caustic map + Owen-Sobol view (lives in __constant__ on CUDA).
struct SecondaryCausticView {
    const float* map_rgb; // 1024x512x3 FP32 Felt planar caustic irradiance (W/m^2), or nullptr when off
    int secondary_mode;   // 0=off (0-byte exact), 1=depth>=1 Felt caustic lookup + 3-state suppress, 2=+metallic reflective caustics, 3=+outer-Fresnel glass reflective caustics
    int owen_sobol;       // 0=off (0-byte exact), 1=Burley Owen-Sobol on depth==2 glass bounce & depth-0 LED NEE
};
static inline SecondaryCausticView host_sec_caustic = {nullptr, 0, 0};
#if defined(__CUDACC__) || defined(__CUDA__)
static __device__ __constant__ SecondaryCausticView device_sec_caustic = {nullptr, 0, 0};
#endif

ACG_HD ACG_ALWAYS_INLINE SecondaryCausticView active_sec_caustic() {
#if defined(__CUDA_ARCH__)
    return device_sec_caustic;
#else
    return host_sec_caustic;
#endif
}

ACG_HD ACG_NOINLINE inline Vec sample_felt_caustic_map_irrad(const float* map_rgb, Vec p) {
    if (!map_rgb || fabsf(p.x) >= table_nose_x || fabsf(p.z) >= table_nose_z) return {};
    constexpr int kCW = 1024;
    constexpr int kCH = 512;
    const float u = (p.x + table_nose_x) / (2.f * table_nose_x) * float(kCW) - 0.5f;
    const float v = (p.z + table_nose_z) / (2.f * table_nose_z) * float(kCH) - 0.5f;
    const int x0 = static_cast<int>(floorf(u));
    const int y0 = static_cast<int>(floorf(v));
    const float fx = u - float(x0);
    const float fy = v - float(y0);
    auto tap = [&](int sx, int sy) -> Vec {
        const int cx = (sx < 0) ? 0 : ((sx >= kCW) ? (kCW - 1) : sx);
        const int cy = (sy < 0) ? 0 : ((sy >= kCH) ? (kCH - 1) : sy);
        const size_t o = (static_cast<size_t>(cy) * static_cast<size_t>(kCW) + static_cast<size_t>(cx)) * 3u;
        return {map_rgb[o + 0], map_rgb[o + 1], map_rgb[o + 2]};
    };
    const Vec c00 = tap(x0, y0);
    const Vec c10 = tap(x0 + 1, y0);
    const Vec c01 = tap(x0, y0 + 1);
    const Vec c11 = tap(x0 + 1, y0 + 1);
    return (c00 * (1.f - fx) + c10 * fx) * (1.f - fy) +
           (c01 * (1.f - fx) + c11 * fx) * fy;
}

// Depth-0 NEE across physical cylindrical edge lamps with exact per-light wake stratification & MIS.
ACG_HD inline Vec edge_lamp_direct_d0(
    Vec p, Vec n, Vec wo, Vec geometric, const Material& m, const BrdfView& view,
    const Balls& balls, int stage, Rng& rng, const PathControl& control, bool compete,
    FirstSample first = {}) {
    if (control.edge_wake_strat == 3u)
        return edge_lamp_direct_bounce(p, n, wo, geometric, m, view, balls, stage, rng, compete,
                                       control.floor_led_umbra != 0, control.edge_bounce_pn != 0);
    const Vec origin = p + geometric * eps;
    if constexpr (phys_edge_lights_enabled && floor_led_umbra_rect_valid) {
        if (control.floor_led_umbra && stage == 2 &&
            origin.y >= room_min_y && origin.y < -0.5f &&
            fabsf(origin.x) <= kFloorLedUmbraX && fabsf(origin.z) <= kFloorLedUmbraZ)
            return {};
    }
    const SecondaryCausticView sec = active_sec_caustic();
    const bool use_owen = (sec.owen_sobol != 0) && (first.sample != ~0u);
    const uint32_t owen_base = use_owen
        ? hash32(first.key ^ (uint32_t(first.px) * 0x27d4eb2du) ^
                 (uint32_t(first.py) * 0x165667b1u) ^ (uint32_t(first.frame) * 0x9e3779b9u))
        : 0u;
    Vec out{};
    for (int i = 0; i < 4; ++i) {
        float u_s, u_phi;
        if (use_owen) {
            rng.advance_pair();
            const uint32_t s_i = owen_base ^ (0x85ebca6bu * uint32_t(i + 1));
            u_s = primary_sobol_owen(first.sample, EmitterX, s_i);
            u_phi = primary_sobol_owen(first.sample, EmitterZ, s_i ^ 0xc2b2ae35u);
        } else {
            u_s = rng.next();
            u_phi = rng.next();
        }
        const Vec e0 = (i==0)?Vec{rail_x,edge_light_y,-edge_line_half_z}:
                       (i==1)?Vec{-rail_x,edge_light_y,-edge_line_half_z}:
                       (i==2)?Vec{-edge_line_half_x,edge_light_y,rail_z}:
                              Vec{-edge_line_half_x,edge_light_y,-rail_z};
        const Vec e1 = (i==0)?Vec{rail_x,edge_light_y,edge_line_half_z}:
                       (i==1)?Vec{-rail_x,edge_light_y,edge_line_half_z}:
                       (i==2)?Vec{edge_line_half_x,edge_light_y,rail_z}:
                              Vec{edge_line_half_x,edge_light_y,-rail_z};
        // Conservative cylinder horizon cull (+ edge_lamp_r prevents clipping grazing cylinder surfaces).
        if (hi(dot(n, e0 - p), dot(n, e1 - p)) + edge_lamp_r <= 0.f ||
            hi(dot(geometric, e0 - p), dot(geometric, e1 - p)) + edge_lamp_r < 0.f)
            continue;
        const int n_s = edge_lamp_d0_samples(control, i);
        if (n_s <= 1) {
            out = out + eval_edge_lamp_one_mis(i, p, n, wo, geometric, origin, m, view, balls, stage,
                                               u_s, u_phi, 1.f, compete);
        } else {
            const float inv_n = 1.f / float(n_s);
            for (int k = 0; k < n_s; ++k) {
                const float uk = (float(k) + u_s) * inv_n;
                const float vk = (k & 1) ? (1.f - u_phi) : u_phi;
                out = out + eval_edge_lamp_one_mis(i, p, n, wo, geometric, origin, m, view, balls, stage,
                                                   uk, vk, float(n_s), compete);
            }
        }
    }
    return out;
}

// Outlined Depth>=1 full-BRDF 1-of-4 irradiance-weighted NEE + exact Power-Heuristic MIS.
// Takes const ShadePoint& sp (reusing the caller's already-live ShadePoint stack slot -> 0 extra stack B!),
// computes eval_edge_lamp_weight_p(sp.p, 0..3) ONCE (cutting 8 redundant atan2f + 4 sqrtf when normal_weight=true),
// and keeps Pass1/P2_Glass/P2_Hot/PcaFb/Pilot spills and stack frames strictly below Wave-20 caps.
ACG_HD ACG_NOINLINE inline Vec edge_lamp_direct_bounce_sp_cold(
    const ShadePoint& sp, const Material& m, const BrdfView& view,
    const Balls& balls, int stage, Rng& rng, bool compete, bool floor_led_umbra,
    bool normal_weight) {
    const Vec& p = sp.p;
    const Vec& n = sp.n;
    const Vec& wo = sp.wo;
    const Vec& geometric = sp.geometric;
    const Vec& origin = sp.origin;
    if constexpr (phys_edge_lights_enabled && floor_led_umbra_rect_valid) {
        if (floor_led_umbra && stage == 2 &&
            origin.y >= room_min_y && origin.y < -0.5f &&
            fabsf(origin.x) <= kFloorLedUmbraX && fabsf(origin.z) <= kFloorLedUmbraZ)
            return {};
    } else {
        (void)floor_led_umbra;
    }
    const float u_sel = rng.next();
    const float u_s = rng.next();
    const float u_phi = rng.next();
    const float wp0 = eval_edge_lamp_weight_p(p, 0);
    const float wp1 = eval_edge_lamp_weight_p(p, 1);
    const float wp2 = eval_edge_lamp_weight_p(p, 2);
    const float wp3 = eval_edge_lamp_weight_p(p, 3);
    const float sum_p = wp0 + wp1 + wp2 + wp3;
    if (!(sum_p > 0.f)) return {};
    float w0 = wp0, w1 = wp1, w2 = wp2, w3 = wp3, sum_w = sum_p;
    if (normal_weight) {
        w0 = (wp0 > 0.f) ? (wp0 * eval_edge_lamp_normal_factor(p, n, 0)) : 0.f;
        w1 = (wp1 > 0.f) ? (wp1 * eval_edge_lamp_normal_factor(p, n, 1)) : 0.f;
        w2 = (wp2 > 0.f) ? (wp2 * eval_edge_lamp_normal_factor(p, n, 2)) : 0.f;
        w3 = (wp3 > 0.f) ? (wp3 * eval_edge_lamp_normal_factor(p, n, 3)) : 0.f;
        sum_w = w0 + w1 + w2 + w3;
        if (!(sum_w > 0.f)) return {};
    }
    const float target = u_sel * sum_w;
    int chosen = -1;
    float w_chosen = 0.f, wp_chosen = 0.f, acc = 0.f;
    if (w0 > 0.f) { chosen = 0; w_chosen = w0; wp_chosen = wp0; acc += w0; }
    if (w1 > 0.f && !(chosen >= 0 && target < acc)) { chosen = 1; w_chosen = w1; wp_chosen = wp1; acc += w1; }
    if (w2 > 0.f && !(chosen >= 0 && target < acc)) { chosen = 2; w_chosen = w2; wp_chosen = wp2; acc += w2; }
    if (w3 > 0.f && !(chosen >= 0 && target < acc)) { chosen = 3; w_chosen = w3; wp_chosen = wp3; acc += w3; }
    if (chosen < 0) return {};
    const float pmf_samp = w_chosen / sum_w;
    if (!(pmf_samp > 0.f)) return {};
    const float mis_scale = normal_weight ? (wp_chosen / sum_p) : -1.f;
    return eval_edge_lamp_one_mis(chosen, p, n, wo, geometric, origin, m, view, balls, stage,
                                  u_s, u_phi, pmf_samp, compete, mis_scale);
}

// Depth>=1 full-BRDF 1-of-4 irradiance-weighted NEE + exact Power-Heuristic MIS (replaces diffuse-only hack).
ACG_HD inline Vec edge_lamp_direct_bounce(
    Vec p, Vec n, Vec wo, Vec geometric, const Material& m, const BrdfView& view,
    const Balls& balls, int stage, Rng& rng, bool compete, bool floor_led_umbra,
    bool normal_weight) {
    const ShadePoint sp{p, n, wo, geometric, p + geometric * eps};
    return edge_lamp_direct_bounce_sp_cold(
        sp, m, view, balls, stage, rng, compete, floor_led_umbra, normal_weight);
}

ACG_HD inline Vec edge_light_direct(Vec p,Vec n,Vec wo,Vec geometric,const Material& m,
                                    const BrdfView& view,const Balls& balls,int stage,Rng& rng,
                                    int strat_shift = 0, uint8_t wake_mask = 0u) {
    Vec out{};
    const Vec origin=p+geometric*eps;
    const Vec base_intensity=edge_light_color()*edge_light_gain;
    constexpr float ly = edge_light_y;
    for(int i=0;i<4;++i) {
        // Draw all 4 RNG samples before facing cull so downstream path RNG stays deterministic.
        const float u = rng.next();
        const int n_strat = (wake_mask != 0u)
            ? ((((wake_mask >> i) & 1u) != 0u) ? ((strat_shift > 0) ? (1 << strat_shift) : 2) : 1)
            : ((strat_shift > 0) ? (1 << strat_shift) : 1);
        const float inv_n = (n_strat > 1) ? (1.f / float(n_strat)) : 1.f;
        const Vec e0 = (i==0)?Vec{rail_x,ly,-edge_line_half_z}:
                       (i==1)?Vec{-rail_x,ly,-edge_line_half_z}:
                       (i==2)?Vec{-edge_line_half_x,ly,rail_z}:
                              Vec{-edge_line_half_x,ly,-rail_z};
        const Vec e1 = (i==0)?Vec{rail_x,ly,edge_line_half_z}:
                       (i==1)?Vec{-rail_x,ly,edge_line_half_z}:
                       (i==2)?Vec{edge_line_half_x,ly,rail_z}:
                              Vec{edge_line_half_x,ly,-rail_z};
        // Exact conservative endpoint cull skips sqrtf + 2*atan2f + tanf for back-facing rails.
        if(hi(dot(n, e0 - p), dot(n, e1 - p)) <= 0.f || hi(dot(geometric, e0 - p), dot(geometric, e1 - p)) < 0.f)
            continue;
        const EdgeLineEqui eq = prep_edge_line_equiangular(i, p);
        if (n_strat <= 1) {
            float w_eq = 1.f;
            const Vec lp = sample_edge_line_equiangular(i, eq, u, w_eq);
            const Vec delta=lp-p;
            if(dot(n,delta)<=0.f || dot(geometric,delta)<0.f) continue;
            if(!(dot(delta,delta)>1e-8f)) continue;
            out=out+direct_sample_typed<FeltPass::Full,false>(
                p,n,wo,origin,lp,base_intensity*w_eq,m,view,balls,stage,-1.f,false,geometric);
        } else {
            // Exact unbiased shifted-grid stratification U_k = (k + u) / N (0 extra RNG draws, O(1/N^2) shadow variance).
            Vec edge_acc{};
            for(int k=0;k<n_strat;++k) {
                const float uk = (float(k) + u) * inv_n;
                float w_eq = 1.f;
                const Vec lp = sample_edge_line_equiangular(i, eq, uk, w_eq);
                const Vec delta = lp - p;
                if(dot(n,delta)<=0.f || dot(geometric,delta)<0.f) continue;
                if(!(dot(delta,delta)>1e-8f)) continue;
                edge_acc = edge_acc + direct_sample_typed<FeltPass::Full,false>(
                    p,n,wo,origin,lp,base_intensity*w_eq,m,view,balls,stage,-1.f,false,geometric);
            }
            out = out + edge_acc * inv_n;
        }
    }
    return out;
}
// Secondary-bounce diffuse-only edge NEE prevents low-roughness metal ball fireflies on felt.
// Uses unbiased irradiance-weighted 1-of-4 edge-light importance sampling paired with exact
// equiangular segment sampling (register-scalar weights + cached t0/dt, zero .local array).
ACG_HD inline Vec edge_light_direct_diffuse(Vec p,Vec n,Vec wo,Vec geometric,const Material& m,
                                            const Balls& balls,int stage,Rng& rng) {
    if(peak(m.diffuse)<=0.f) return {};
    constexpr float ly = rail_top + .05f;
    const float dy = ly - p.y;
    auto eval_w = [&](int i, float& out_t0, float& out_dt) -> float {
        const Vec e0 = (i==0)?Vec{rail_x,ly,-edge_line_half_z}:
                       (i==1)?Vec{-rail_x,ly,-edge_line_half_z}:
                       (i==2)?Vec{-edge_line_half_x,ly,rail_z}:
                              Vec{-edge_line_half_x,ly,-rail_z};
        const Vec e1 = (i==0)?Vec{rail_x,ly,edge_line_half_z}:
                       (i==1)?Vec{-rail_x,ly,edge_line_half_z}:
                       (i==2)?Vec{edge_line_half_x,ly,rail_z}:
                              Vec{edge_line_half_x,ly,-rail_z};
        const float gmax = hi(dot(geometric, e0 - p), dot(geometric, e1 - p));
        const float nmax = hi(dot(n, e0 - p), dot(n, e1 - p));
        out_t0 = 0.f; out_dt = 0.f;
        if(!(gmax >= 0.f && nmax > 0.f)) return 0.f;
        const bool along_z = (i < 2);
        const float half_len = along_z ? edge_line_half_z : edge_line_half_x;
        const float da = (along_z ? e0.x - p.x : e0.z - p.z);
        const float h2 = hi(da * da + dy * dy, 1e-6f);
        const float h = sqrtf(h2);
        const float s_p = along_z ? p.z : p.x;
        const float t0 = atan2f(-half_len - s_p, h);
        const float t1 = atan2f( half_len - s_p, h);
        const float dt = t1 - t0;
        out_t0 = t0; out_dt = dt;
        const Vec pn = along_z
            ? Vec{e0.x, ly, clamp(p.z, -edge_line_half_z, edge_line_half_z)}
            : Vec{clamp(p.x, -edge_line_half_x, edge_line_half_x), ly, e0.z};
        const Vec dn = pn - p;
        const float inv_dn = 1.f / sqrtf(hi(dot(dn, dn), 1e-6f));
        const float cos_est = hi(dot(n, dn) * inv_dn, 0.1f * nmax * inv_dn);
        const float wi = (cos_est * hi(dt, 1e-6f)) / (2.f * half_len * h);
        return (isfinite(wi) && wi > 0.f) ? wi : 0.f;
    };
    float t0_0, dt_0, t0_1, dt_1, t0_2, dt_2, t0_3, dt_3;
    const float w0 = eval_w(0, t0_0, dt_0);
    const float w1 = eval_w(1, t0_1, dt_1);
    const float w2 = eval_w(2, t0_2, dt_2);
    const float w3 = eval_w(3, t0_3, dt_3);
    const float sum_w = w0 + w1 + w2 + w3;
    // Always consume 2 RNG samples (selector + segment u) for deterministic stream hygiene.
    const float u_sel = rng.next();
    const float u_seg = rng.next();
    if(!(sum_w > 0.f)) return {};
    const float target = u_sel * sum_w;
    int chosen = -1;
    float w_chosen = 0.f, t0_c = 0.f, dt_c = 0.f;
    float acc = 0.f;
    if (w0 > 0.f) { chosen = 0; w_chosen = w0; t0_c = t0_0; dt_c = dt_0; acc += w0; }
    if (w1 > 0.f && !(chosen >= 0 && target < acc)) { chosen = 1; w_chosen = w1; t0_c = t0_1; dt_c = dt_1; acc += w1; }
    if (w2 > 0.f && !(chosen >= 0 && target < acc)) { chosen = 2; w_chosen = w2; t0_c = t0_2; dt_c = dt_2; acc += w2; }
    if (w3 > 0.f && !(chosen >= 0 && target < acc)) { chosen = 3; w_chosen = w3; t0_c = t0_3; dt_c = dt_3; }
    if(chosen < 0) return {};
    const float pmf = w_chosen / sum_w;
    if(!(pmf > 0.f)) return {};
    const bool along_z = (chosen < 2);
    const float half_len = along_z ? edge_line_half_z : edge_line_half_x;
    const float line_a = along_z ? ((chosen == 0) ? rail_x : -rail_x)
                                 : ((chosen == 2) ? rail_z : -rail_z);
    const float p_a = along_z ? p.x : p.z;
    const float s_p = along_z ? p.z : p.x;
    const float da = line_a - p_a;
    const float raw_h2 = da * da + dy * dy;
    float w_eq = 1.f;
    Vec lp;
    if (raw_h2 > 1e-6f && dt_c > 1e-6f) {
        const EdgeLineEqui eq{line_a, s_p, half_len, raw_h2, sqrtf(raw_h2), t0_c, dt_c, along_z, true};
        lp = sample_edge_line_equiangular(chosen, eq, u_seg, w_eq);
    } else {
        lp = edge_line_sample_equiangular(chosen, p, u_seg, w_eq);
    }
    if (dot(n, wo) <= 0.f) return {};
    const Vec delta = lp - p;
    const float nd = dot(n, delta);
    if (nd <= 0.f || dot(geometric, delta) < 0.f) return {};
    const float d2 = dot(delta, delta);
    if (!(d2 > 1e-8f)) return {};
    const Vec origin = p + geometric * eps;
    const float vis = visibility_to_light(origin, lp, balls, stage);
    if (vis == 0.f) return {};
    const float inv_dist = 1.f / sqrtf(d2);
    const float scale = (vis * (nd * inv_dist) * (inv_dist * inv_dist)) * ((edge_light_gain * w_eq / pmf) * (1.f / pi));
    return m.diffuse * (edge_light_color() * scale);
}

// Opt-in v17 artistic glowing glass-ball core light (adapted from Haifeng Liu's a0fd7ef).
// Note on physical scope: shadow rays ignore the emitting glass shell (artistic NEE
// approximation, not physical refractive caustics); ACG_GLASS_CORE_GAIN scales NEE power
// while 24.f independently sets visible luminous bulb radiance (r=0.22*R) inside the glass.
ACG_HD constexpr Vec glass_core_light_color() {
    return {1.0f, 0.92f, 0.72f};
}
ACG_HD inline bool glass_core_ball_active(const Balls& balls) {
    if constexpr (!glass_core_light_enabled) return false;
    return balls.c[glass_core_light_slot].y > -0.5f;
}
ACG_HD inline bool glass_core_luminous_hit(Ray ray,const Balls& balls,int stage,int medium,
                                           float hit_t,Vec beta,Vec& core_rad) {
    if constexpr (!glass_core_light_enabled) {
        (void)ray; (void)balls; (void)stage; (void)medium; (void)hit_t; (void)beta; (void)core_rad;
        return false;
    } else {
        if(ACG_UNLIKELY(stage==2 && medium==glass_core_light_slot &&
                        is_glass_ball(glass_core_light_slot) &&
                        balls.c[glass_core_light_slot].y>-0.5f)) {
            float t_core;
            if(sphere_t(ray,balls.c[glass_core_light_slot],0.22f*radius,eps,hit_t,t_core)) {
                core_rad=beta*glass_attenuation(medium,t_core)*(glass_core_light_color()*24.f);
                return true;
            }
        }
        return false;
    }
}
ACG_HD inline float glass_core_point_visibility(Vec origin,const Balls& balls,int stage,Vec center,int receiver_slot) {
    if constexpr (!glass_core_light_enabled) {
        (void)origin; (void)balls; (void)stage; (void)center; (void)receiver_slot;
        return 0.f;
    } else {
        static_assert(glass_core_light_slot >= 0 && glass_core_light_slot < 16,
                      "ACG_GLASS_CORE_SLOT must be in [0, 15]");
        const Vec delta=center-origin;
        const float d2=dot(delta,delta);
        if(!(d2>4.f*eps*eps)) return 0.f;
        const float distance=sqrtf(d2);
        const float inv_dist=1.f/distance;
        const Ray ray{origin,delta*inv_dist};
        const float limit=distance-2.f*eps;
        if(!(limit>eps)) return 0.f;
        const Vec inv=invdir(ray.d);
        const uint32_t skip_mask=(1u<<glass_core_light_slot) |
            ((receiver_slot>=0 && receiver_slot<16)?(1u<<receiver_slot):0u);
        if(balls.tree) {
            const BallBVH& tree=*balls.tree;
            if(overlaps(ball_bvh_detail::load_box(tree.box[0]),ray,inv,eps,limit)) {
                for(int i=1;i<BallBVH::node_count;) {
                    const int tag=tree.tag[i];
                    if(!overlaps(ball_bvh_detail::load_box(tree.box[i]),ray,inv,eps,limit)) { i=tag<0?-tag:i+1; continue; }
                    if(tag>=0 && ((skip_mask>>tag)&1u)==0u && balls.c[tag].y>-0.5f) {
                        float t;
                        if(sphere_t(ray,balls.c[tag],ball_surface_radius(tag,stage),eps,limit,t)) return 0.f;
                    }
                    ++i;
                }
            }
        } else {
            for(int slot=0;slot<16;++slot) {
                if(((skip_mask>>slot)&1u)!=0u || !(balls.c[slot].y>-0.5f)) continue;
                float t;
                if(sphere_t(ray,balls.c[slot],ball_surface_radius(slot,stage),eps,limit,t)) return 0.f;
            }
        }
        if(segment_in_open_play_cavity(origin,center)) return 1.f;
        return visibility_with_inverse(ray,inv,limit,balls,stage,false,false,false,true);
    }
}
// Single shared predicate matching render.cu's direct-split static surface set
// (Felt + CushionCloth + flat-top Timber [or +45-deg Timber bevel when direct_timber_bevel,
//  or all Timber + Leather + Ebony when direct_pockets_and_vert] when direct_all_static,
//  + Floor when include_floor; Felt-only otherwise).
ACG_HD inline bool is_direct_split_static_hit(Surface mat, bool front, Vec geometric, Vec p,
                                              bool direct_all_static, bool include_floor = false,
                                              bool direct_timber_bevel = false,
                                              bool direct_pockets_and_vert = false) {
    if (!direct_all_static)
        return (mat == Felt && front && geometric.y == 1.f && fabsf(p.y) < eps) || (include_floor && mat == Floor);
    const float timber_ny = direct_pockets_and_vert ? -2.f : (direct_timber_bevel ? 0.5f : 0.99f);
    return (mat == Felt) || (mat == CushionCloth) ||
           (mat == Timber && geometric.y > timber_ny) ||
           (direct_pockets_and_vert && (mat == Leather || mat == Ebony)) ||
           (include_floor && mat == Floor);
}
ACG_HD constexpr bool is_direct_split_static_mesh_id(int16_t mesh_id, float ny,
                                                     bool direct_all_static, bool include_floor = false,
                                                     bool direct_timber_bevel = false,
                                                     bool direct_pockets_and_vert = false) {
    if (!direct_all_static)
        return (mesh_id == 0) || (include_floor && mesh_id == static_cast<int16_t>(1 + static_cast<int>(Floor)));
    const float timber_ny = direct_pockets_and_vert ? -2.f : (direct_timber_bevel ? 0.5f : 0.99f);
    return (mesh_id == 0) ||
           (mesh_id == static_cast<int16_t>(1 + static_cast<int>(CushionCloth))) ||
           (mesh_id == static_cast<int16_t>(1 + static_cast<int>(Timber)) && ny > timber_ny) ||
           (direct_pockets_and_vert &&
            (mesh_id == static_cast<int16_t>(1 + static_cast<int>(Leather)) ||
             mesh_id == static_cast<int16_t>(1 + static_cast<int>(Ebony)))) ||
           (include_floor && mesh_id == static_cast<int16_t>(1 + static_cast<int>(Floor)));
}

ACG_HD ACG_NOINLINE inline Vec glass_core_point_direct(Vec p,Vec n,Vec wo,Vec geometric,const Material& m,
                                          const BrdfView& view,const Balls& balls,int stage,int receiver_slot) {
    if constexpr (!glass_core_light_enabled) {
        (void)p; (void)n; (void)wo; (void)geometric; (void)m; (void)view; (void)balls; (void)stage; (void)receiver_slot;
        return {};
    } else {
        if(receiver_slot==glass_core_light_slot || !glass_core_ball_active(balls)) return {};
        const Vec origin=p+geometric*eps;
        const Vec center=balls.c[glass_core_light_slot];
        const Vec dc=center-p;
        if(dot(geometric,dc)<=0.f || dot(n,dc)<=0.f) return {};
        if(!(dot(dc,dc)>radius*radius*0.25f)) return {};
        const float vis=glass_core_point_visibility(origin,balls,stage,center,receiver_slot);
        if(vis==0.f) return {};
        return direct_sample(p,n,wo,origin,center,glass_core_light_color()*glass_core_light_gain,
                             false,m,view,balls,stage,vis,false,geometric);
    }
}
ACG_HD ACG_NOINLINE inline Vec glass_core_point_direct_diffuse(Vec p,Vec n,Vec wo,Vec geometric,const Material& m,
                                                  const Balls& balls,int stage,int receiver_slot) {
    if constexpr (!glass_core_light_enabled) {
        (void)p; (void)n; (void)wo; (void)geometric; (void)m; (void)balls; (void)stage; (void)receiver_slot;
        return {};
    } else {
        if(receiver_slot==glass_core_light_slot || peak(m.diffuse)<=0.f || !glass_core_ball_active(balls)) return {};
        if(dot(n,wo)<=0.f) return {};
        const Vec center=balls.c[glass_core_light_slot];
        const Vec dc=center-p;
        const float nd=dot(n,dc);
        if(nd<=0.f || dot(geometric,dc)<=0.f) return {};
        const float d2=dot(dc,dc);
        if(!(d2>radius*radius*0.25f)) return {};
        const Vec origin=p+geometric*eps;
        const float vis=glass_core_point_visibility(origin,balls,stage,center,receiver_slot);
        if(vis==0.f) return {};
        const float inv_dist=1.f/sqrtf(d2);
        const float scale=(vis*(nd*inv_dist)*(inv_dist*inv_dist))*((1.f/pi)*glass_core_light_gain);
        return m.diffuse*(glass_core_light_color()*scale);
    }
}
#if defined(__CUDACC__) || !defined(ACG_NO_FAST_HOTPATH)
ACG_HD ACG_NOINLINE inline
#else
inline
#endif
bool analytic_area_sample(Vec p,Vec n,Vec wo,Vec q,const Material& m,const BrdfView& view,const Balls& balls,Vec& result,bool compete,
                          uint32_t blocker_mask=0xffffu,float nee_pdf_scale=float(area_samples)) {
    const uint32_t bmask=blocker_mask&0xffffu;
    double geometry=0.0;
    bool q_vis=false;
    if((bmask&(bmask-1u))==0u) {
        if(!soft_slice_eval_01<true>(p,balls.c,q.z,q.x,geometry,q_vis,soft_lamp,radius,eps,bmask)) return false;
    } else {
        if(!soft_slice_eval_multi_cold<true>(p,balls.c,q.z,q.x,geometry,q_vis,soft_lamp,radius,eps,bmask)) return false;
    }
    const Vec c=m.diffuse*(n.y/pi);
    Vec sum=c*float(geometry);
    if(q_vis) {
        Vec d=q-p; float d2=dot(d,d); Vec wi=d*(1/sqrtf(d2));
        const float cos_n=dot(n,wi);
#if !defined(ACG_NO_FAST_HOTPATH)
        float pdf=0.f;
        Vec weighted_f=grey(0);
        if(cos_n>0.f) {
            const BrdfEval ev=brdf_eval<true>(m,n,wo,wi,cos_n,view);
            weighted_f=ev.f; pdf=ev.pdf;
        }
#else
        float pdf=0.f;
        Vec weighted_f=cos_n>0.f?brdf(m,n,wo,wi,cos_n,view,pdf):grey(0);
#endif
        if(cos_n>0.f && compete) {
            const float lp=d2/(wi.y*light_area);
            weighted_f=weighted_f*power_weight(nee_pdf_scale*lp,pdf);
        }
        // Control variate cancels exactly because E[V * c * wi.y^2 / d2 * 2*hx] = c * slice.geometry.
        const Vec residual=weighted_f*(cos_n*wi.y/d2)-c*(wi.y*wi.y/d2);
        sum=sum+residual*(2*light_hx);
    }
    result=emission()*sum*(2*light_hz/nee_pdf_scale);
    return true;
}

ACG_HD inline Vec first_light_r2(FirstSample first) {
    if(first.stbn) {
        const uint32_t u=stbn_shift_u32(first,EmitterX)+0xc13fa9a9u*first.sample;
        const uint32_t v=stbn_shift_u32(first,EmitterZ)+0x91e10da5u*first.sample;
        return {float(u>>8)*0x1p-24f,0,float(v>>8)*0x1p-24f};
    }
    // Shift the R2 sequence independently per pixel in integer coordinates.
    // Unlike s/spp strata, prefixes remain nested when the budget changes.
    const uint32_t u=hash32(first.key^0xa4aba1c3u)+0xc13fa9a9u*first.sample;
    const uint32_t v=hash32(first.key^0x392fe91bu)+0x91e10da5u*first.sample;
    return {float(u>>8)*0x1p-24f,0,float(v>>8)*0x1p-24f};
}

// Unoccluded analytic luminance-irradiance proxy for the downward-facing overhead lamp
// at p.y < light_y. Sets area_valid=false iff all 4 lamp corners lie behind sp.n or sp.geometric.
ACG_HD inline float area_light_irradiance_proxy(const ShadePoint& sp,bool& area_valid) {
    const Vec dc={-sp.p.x,light_y-sp.p.y,light_z-sp.p.z};
    if(dc.y<=0.f) { area_valid=false; return 0.f; }
    const float nd_c=dot(sp.n,dc);
    const float r_n=fabsf(sp.n.x)*light_hx+fabsf(sp.n.z)*light_hz;
    const float max_nd=nd_c+r_n;
    const float gd_c=dot(sp.geometric,dc);
    const float r_g=fabsf(sp.geometric.x)*light_hx+fabsf(sp.geometric.z)*light_hz;
    if(max_nd<=0.f || gd_c+r_g<0.f) { area_valid=false; return 0.f; }
    area_valid=true;
    const float min_nd=nd_c-r_n;
    const float avg_nd=(min_nd>=0.f)?nd_c:(.5f*max_nd*(max_nd/(max_nd-min_nd)));
    const float d2_a=hi(dot(dc,dc),1.e-6f);
    constexpr Vec E_area=emission();
    constexpr float L_area_luma=(0.2126f*E_area.x+0.7152f*E_area.y+0.0722f*E_area.z)*light_area;
    return L_area_luma*avg_nd*dc.y/(d2_a*d2_a);
}

#if !defined(ACG_NO_FAST_HOTPATH)
ACG_HD ACG_CPU_NOINLINE inline Vec direct_sample_sp_pt_vis1_leaf(
    const ShadePoint& sp,const Material& m,const BrdfView& view) {
    constexpr Vec intensity={.36f,.326f,.304f};
    const Vec delta=point_light_position-sp.p;
    const float nd=dot(sp.n,delta);
    if(nd<=0.f || dot(sp.geometric,delta)<0.f) return grey(0);
    const float d2=dot(delta,delta);
    const float inv_dist=1.f/sqrtf(d2);
    const Vec wi=delta*inv_dist;
    const float c=nd*inv_dist;
    const BrdfEval ev=brdf_eval_sp<false>(m,sp,wi,c,view);
    return ev.f*intensity*(c*(inv_dist*inv_dist));
}

ACG_HD ACG_NOINLINE inline Vec direct_sample_sp_pt_cold(
    const ShadePoint& sp,Vec source,Vec intensity,const Material& m,const BrdfView& view,
    const Balls& balls,int stage,float cached) {
    return direct_sample_sp_pt<FeltPass::Full>(sp,source,intensity,m,view,balls,stage,cached,nullptr,0);
}

ACG_HD ACG_CPU_NOINLINE inline Vec direct_sample_sp_area_indirect(
    const ShadePoint& sp,Vec source,const Material& m,const BrdfView& view,
    const Balls& balls,bool compete,float nee_pdf_scale) {
    constexpr Vec intensity=emission();
    const Vec delta=source-sp.p;
    const float nd=dot(sp.n,delta);
    if(nd<=0.f || dot(sp.geometric,delta)<0.f || delta.y<=0.f) return grey(0);
#if !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_NO_FAST_ROOM) && !defined(ACG_COUNT_TRAVERSAL)
    const float vis=visibility_to_area_light(sp.origin,source,balls);
#else
    const float vis=visibility_to_light(sp.origin,source,balls,2);
#endif
    if(vis==0) return grey(0);
    const float d2=dot(delta,delta);
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM)
    const float32x2_t dpair=vdiv_f32(float32x2_t{1.f,light_area},float32x2_t{sqrtf(d2),nee_pdf_scale});
    const float inv_dist=vget_lane_f32(dpair,0);
    const float area_over_nee=vget_lane_f32(dpair,1);
#else
    const float inv_dist=1.f/sqrtf(d2);
    const float area_over_nee=light_area/nee_pdf_scale;
#endif
    const Vec wi=delta*inv_dist;
    const float c=nd*inv_dist;
    const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
    const float inv_lp_scaled=wi.y*(inv_dist*inv_dist)*area_over_nee;
    float weight=1.f;
    if(compete) {
        const float u=ev.pdf*inv_lp_scaled;
        weight=1.f/(1.f+u*u);
    }
    return ev.f*intensity*(vis*c*weight*inv_lp_scaled);
}

ACG_HD ACG_NOINLINE inline Vec lighting_indirect_nee_1_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    Rng& rng,float cached,bool compete,float* out_nee_scale,const FirstSample* bounce_first) {
    constexpr Vec I={.36f,.326f,.304f};
    const bool use_stbn=(bounce_first!=nullptr && bounce_first->stbn!=0 && bounce_first->sample!=~0u);
    Vec out_ind{};
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
    if(!(cached<0.f && occluded_by_lamp_fast(sp.origin,point_light_position)))
#endif
        out_ind=direct_sample_sp_pt<FeltPass::Full>(sp,point_light_position,I,m,view,balls,stage,
                                                    cached,nullptr,0);
    if(sp.p.y<light_y) {
        if(out_nee_scale) *out_nee_scale=1.f;
        float u, v;
        if(use_stbn) {
            rng.advance_pair();
            const Vec q2=bounce_light_r2(*bounce_first);
            u=q2.x; v=q2.z;
        } else {
            u=rng.next(); v=rng.next();
        }
        const Vec q={(2*u-1)*light_hx,light_y,light_z+(2*v-1)*light_hz};
        out_ind=out_ind+direct_sample_sp_area<FeltPass::Full>(sp,q,m,view,balls,stage,
                                                              -1.f,compete,nullptr,1,1.f);
    }
    return out_ind;
}
#endif

ACG_HD ACG_NOINLINE inline Vec lighting_indirect_nee_sp(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls &balls,int stage,
    Rng &rng,float cached,bool compete,int indirect_nee,float* out_nee_scale,bool flux_nee=false,
    const FirstSample* bounce_first=nullptr) {
    constexpr Vec I={.36f,.326f,.304f};
    const bool use_stbn=(bounce_first!=nullptr && bounce_first->stbn!=0 && bounce_first->sample!=~0u);
    auto sample_area_uv=[&](float& u,float& v) {
        if(use_stbn) {
            rng.advance_pair();
            const Vec q2=bounce_light_r2(*bounce_first);
            u=q2.x; v=q2.z;
        } else {
            u=rng.next(); v=rng.next();
        }
    };
    if(indirect_nee>=2) {
        if(sp.p.y>=light_y) {
            // Above the downward-facing area lamp, only the point fill light is reachable.
            float pt_cached=cached;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
            if constexpr(room_decomp_valid &&
                         point_light_position.x>room_min_x+.001f && point_light_position.x<room_max_x-.001f &&
                         point_light_position.y>room_min_y+.001f && point_light_position.y<room_max_y-.001f &&
                         point_light_position.z>room_min_z+.001f && point_light_position.z<room_max_z-.001f &&
                         point_light_position.y>light_y) {
                if(pt_cached<0.f && sp.origin.y>=light_y && inside_room_point(sp.origin)) {
                    const float above_all_y=hi(balls.box.b.y,room_interior_max_y)+.001f;
                    if(sp.origin.y>above_all_y && point_light_position.y>above_all_y) pt_cached=1.f;
                }
            }
#endif
#if !defined(ACG_NO_FAST_HOTPATH)
            if(pt_cached==1.f)
                return direct_sample_sp_pt_vis1_leaf(sp,m,view);
            return direct_sample_sp_pt_cold(sp,point_light_position,I,m,view,balls,stage,pt_cached);
#else
            return direct_sample_typed<FeltPass::Full,false>(sp.p,sp.n,sp.wo,sp.origin,point_light_position,I,m,view,balls,stage,
                                                             pt_cached,false,sp.geometric,nullptr,0);
#endif
        }
        float p_area=.80f;
#if !defined(ACG_NO_FAST_HOTPATH)
        Vec d_pt_saved{};
        float nd_pt_saved=0.f, raw_d2_pt_saved=0.f, dist_pt_saved=0.f;
        bool pt_precomp=false;
#endif
        bool force_area=false;
        if(flux_nee) {
            const Vec d_pt=point_light_position-sp.p;
            const float nd_pt=dot(sp.n,d_pt);
            bool pt_valid=(nd_pt>0.f && dot(sp.geometric,d_pt)>=0.f);
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
            if(pt_valid && cached<0.f && occluded_by_lamp_fast(sp.origin,point_light_position))
                pt_valid=false;
#endif
            bool area_valid=false;
            const float e_area=area_light_irradiance_proxy(sp,area_valid);
            if(!pt_valid) {
                if(!area_valid) {
                    if(out_nee_scale) *out_nee_scale=0.f;
                    return grey(0);
                }
                p_area=1.f;
                force_area=true;
            } else if(!area_valid) {
                if(out_nee_scale) *out_nee_scale=0.f;
#if !defined(ACG_NO_FAST_HOTPATH)
                return direct_sample_sp_pt_ready_cold<FeltPass::Full>(sp,point_light_position,d_pt,nd_pt,
                                                                      1.f/sqrtf(dot(d_pt,d_pt)),I,
                                                                      m,view,balls,stage,cached);
#else
                return direct_sample_typed<FeltPass::Full,false>(sp.p,sp.n,sp.wo,sp.origin,point_light_position,I,
                                                                 m,view,balls,stage,cached,false,sp.geometric,nullptr,0);
#endif
            } else {
                constexpr float I_luma=0.2126f*.36f+0.7152f*.326f+0.0722f*.304f;
                const float raw_d2_pt=dot(d_pt,d_pt);
                const float d2_pt=hi(raw_d2_pt,1.e-6f);
                const float dist_pt=sqrtf(d2_pt);
                const float e_pt=I_luma*nd_pt/(d2_pt*dist_pt);
                p_area=clamp(e_area/hi(e_area+e_pt,1.e-30f),.15f,.90f);
#if !defined(ACG_NO_FAST_HOTPATH)
                d_pt_saved=d_pt; nd_pt_saved=nd_pt; raw_d2_pt_saved=raw_d2_pt; dist_pt_saved=dist_pt;
                pt_precomp=true;
#endif
            }
        }
        if(out_nee_scale) *out_nee_scale=p_area;
        bool choose_area=force_area;
        if(!force_area) {
            float u_sel;
            if(use_stbn) {
                rng.advance();
                u_sel=bounce_stbn_sample(*bounce_first,StbnIndLightSel);
            } else {
                u_sel=rng.next();
            }
            choose_area=(u_sel<p_area);
        }
        if(choose_area) {
            float u, v;
            sample_area_uv(u,v);
            const Vec q={(2*u-1)*light_hx,light_y,light_z+(2*v-1)*light_hz};
#if !defined(ACG_NO_FAST_HOTPATH)
            if(stage==2)
                return direct_sample_sp_area_indirect(sp,q,m,view,balls,compete,p_area);
            return direct_sample_sp_area<FeltPass::Full>(sp,q,m,view,balls,stage,
                                                         -1.f,compete,nullptr,1,p_area);
#else
            return direct_sample_typed<FeltPass::Full,true>(sp.p,sp.n,sp.wo,sp.origin,q,emission(),m,view,balls,stage,
                                                            -1.f,compete,sp.geometric,nullptr,1,p_area);
#endif
        }
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
        if(!flux_nee && cached<0.f && occluded_by_lamp_fast(sp.origin,point_light_position)) return grey(0);
#endif
#if !defined(ACG_NO_FAST_HOTPATH)
        if(pt_precomp) {
            const float inv_dist_pt=1.f/(raw_d2_pt_saved>=1.e-6f?dist_pt_saved:sqrtf(raw_d2_pt_saved));
            return direct_sample_sp_pt_ready_cold<FeltPass::Full>(sp,point_light_position,d_pt_saved,nd_pt_saved,
                                                                  inv_dist_pt,I*(1.f/(1.f-p_area)),
                                                                  m,view,balls,stage,cached);
        }
        return direct_sample_sp_pt_cold(sp,point_light_position,I*(1.f/(1.f-p_area)),
                                        m,view,balls,stage,cached);
#else
        return direct_sample_typed<FeltPass::Full,false>(sp.p,sp.n,sp.wo,sp.origin,point_light_position,I*(1.f/(1.f-p_area)),
                                                         m,view,balls,stage,cached,false,sp.geometric,nullptr,0);
#endif
    }
#if !defined(ACG_NO_FAST_HOTPATH)
    return lighting_indirect_nee_1_cold(sp,m,view,balls,stage,rng,cached,compete,out_nee_scale,bounce_first);
#else
    // indirect_nee == 1: point light + single unbiased area-light sample.
    Vec out_ind{};
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
    if(!(cached<0.f && occluded_by_lamp_fast(sp.origin,point_light_position)))
#endif
        out_ind=direct_sample_typed<FeltPass::Full,false>(sp.p,sp.n,sp.wo,sp.origin,point_light_position,I,m,view,balls,stage,
                                                          cached,false,sp.geometric,nullptr,0);
    if(sp.p.y<light_y) {
        if(out_nee_scale) *out_nee_scale=1.f;
        float u, v;
        sample_area_uv(u,v);
        const Vec q={(2*u-1)*light_hx,light_y,light_z+(2*v-1)*light_hz};
        out_ind=out_ind+direct_sample_typed<FeltPass::Full,true>(sp.p,sp.n,sp.wo,sp.origin,q,emission(),m,view,balls,stage,
                                                                 -1.f,compete,sp.geometric,nullptr,1,1.f);
    }
    return out_ind;
#endif
}

// Fast inline atan2(y, x) for y >= 0 accurate to <= 1.5e-7 rad (<= 1 ULP of binary32).
ACG_HD ACG_ALWAYS_INLINE float indirect_cv_atan2_pos_f(float y, float x) {
    constexpr float kTanPi8 = 0.41421356237309505f;
    constexpr float kPi4    = 0.78539816339744831f;
    constexpr float kPi2    = 1.57079632679489662f;
    constexpr float kPi     = 3.14159265358979324f;
    const float ax = fabsf(x);
    const bool swap = (y > ax);
    const float a = swap ? ax : y;
    const float b = swap ? y : ax;
    if (!(b > 0.f)) return 0.f;
    const float t = a / b;
    const bool big = (t > kTanPi8);
    const float u = big ? ((t - 1.f) / (t + 1.f)) : t;
    const float off = big ? kPi4 : 0.f;
    const float u2 = u * u;
    float p = fmaf(u2, 1.f / 13.f, -1.f / 11.f);
    p = fmaf(u2, p,  1.f / 9.f);
    p = fmaf(u2, p, -1.f / 7.f);
    p = fmaf(u2, p,  1.f / 5.f);
    p = fmaf(u2, p, -1.f / 3.f);
    const float at = off + fmaf(u * u2, p, u);
    const float r1 = swap ? (kPi2 - at) : at;
    return (x < 0.f) ? (kPi - r1) : r1;
}

// Exact Stokes / Arvo (1995) cosine-weighted form factor of convex 3D horizontal quad
// [x0,x1]x[z0,z1] on y = y_plane lying strictly in Omega_+(n).
// Returns < 0 if any corner lies on or below the shading horizon dot(P_i - p, n) <= 0.
// Vectorized 4-lane ARM64 NEON path computes all 4 corners + 4 edge angles in ~40 instructions!
ACG_HD inline float indirect_cv_quad_ff_stokes(
    Vec p, Vec n, float x0, float x1, float z0, float z1, float y_plane) {
    if (!(x0 < x1 && z0 < z1)) return 0.f;
    const float dy_s = y_plane - p.y;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__CUDACC__) && !defined(__CUDA__) && !defined(ACG_NO_FAST_HOTPATH)
    const float32x4_t cx = {x0 - p.x, x1 - p.x, x1 - p.x, x0 - p.x};
    const float32x4_t cz = {z0 - p.z, z0 - p.z, z1 - p.z, z1 - p.z};
    const float32x4_t dy = vdupq_n_f32(dy_s);
    const float32x4_t one = vdupq_n_f32(1.f);
    const float32x4_t r2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dy, dy), cx, cx), cz, cz);
    const float32x4_t inv = vdivq_f32(one, vsqrtq_f32(r2));
    const float32x4_t vx = vmulq_f32(cx, inv);
    const float32x4_t vy = vmulq_f32(dy, inv);
    const float32x4_t vz = vmulq_f32(cz, inv);
    const float32x4_t nd = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(vx, n.x), vy, n.y), vz, n.z);
    if (!(vminvq_f32(nd) > 1.e-5f)) return -1.f;

    const float32x4_t vx1 = vextq_f32(vx, vx, 1);
    const float32x4_t vy1 = vextq_f32(vy, vy, 1);
    const float32x4_t vz1 = vextq_f32(vz, vz, 1);
    const float32x4_t ex = vfmsq_f32(vmulq_f32(vy, vz1), vz, vy1);
    const float32x4_t ey = vfmsq_f32(vmulq_f32(vz, vx1), vx, vz1);
    const float32x4_t ez = vfmsq_f32(vmulq_f32(vx, vy1), vy, vx1);
    const float32x4_t len2 = vfmaq_f32(vfmaq_f32(vmulq_f32(ex, ex), ey, ey), ez, ez);
    const float32x4_t len = vsqrtq_f32(len2);
    const float32x4_t d = vfmaq_f32(vfmaq_f32(vmulq_f32(vx, vx1), vy, vy1), vz, vz1);

    // Branchless 4-lane atan2_pos(len, d) via degree-13 minimax Estrin on [0, 1] (<= 3.2e-7 rad)
    const float32x4_t ax = vabsq_f32(d);
    const uint32x4_t sw = vcgtq_f32(len, ax);
    const float32x4_t a = vbslq_f32(sw, ax, len);
    const float32x4_t b = vmaxnmq_f32(vbslq_f32(sw, len, ax), vdupq_n_f32(0.5f));
    const float32x4_t t = vdivq_f32(a, b);
    const float32x4_t u = vmulq_f32(t, t);
    const float32x4_t u2 = vmulq_f32(u, u);
    const float32x4_t u4 = vmulq_f32(u2, u2);
    const float32x4_t p01 = vfmaq_f32(vdupq_n_f32( 0.999996126f), u, vdupq_n_f32(-0.333174139f));
    const float32x4_t p23 = vfmaq_f32(vdupq_n_f32( 0.198082238f), u, vdupq_n_f32(-0.132348970f));
    const float32x4_t p45 = vfmaq_f32(vdupq_n_f32( 0.0796518996f), u, vdupq_n_f32(-0.0336284898f));
    const float32x4_t p03 = vfmaq_f32(p01, u2, p23);
    const float32x4_t p46 = vfmaq_f32(p45, u2, vdupq_n_f32(0.00681973621f));
    const float32x4_t at = vmulq_f32(t, vfmaq_f32(p03, u4, p46));
    const float32x4_t r1 = vbslq_f32(sw, vsubq_f32(vdupq_n_f32(1.57079632679489662f), at), at);
    const float32x4_t gamma = vbslq_f32(vcltzq_f32(d), vsubq_f32(vdupq_n_f32(3.14159265358979324f), r1), r1);

    const uint32x4_t valid_len = vcgtq_f32(len, vdupq_n_f32(1.e-12f));
    const float32x4_t safe_len = vbslq_f32(valid_len, len, one);
    const float32x4_t scale = vbslq_f32(valid_len, vdivq_f32(gamma, safe_len), vdupq_n_f32(0.f));
    const float32x4_t en = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(ex, n.x), ey, n.y), ez, n.z);
    const float f = fabsf(vaddvq_f32(vmulq_f32(en, scale))) * (0.5f / pi);
    return f > 0.f ? f : 0.f;
#else
    const float cx[4] = {x0 - p.x, x1 - p.x, x1 - p.x, x0 - p.x};
    const float cz[4] = {z0 - p.z, z0 - p.z, z1 - p.z, z1 - p.z};
    float vx[4], vy[4], vz[4];
    for (int i = 0; i < 4; ++i) {
        const float inv = 1.f / sqrtf(cx[i] * cx[i] + dy_s * dy_s + cz[i] * cz[i]);
        vx[i] = cx[i] * inv;
        vy[i] = dy_s * inv;
        vz[i] = cz[i] * inv;
        if (!(vx[i] * n.x + vy[i] * n.y + vz[i] * n.z > 1.e-5f)) return -1.f;
    }
    float sum = 0.f;
    for (int e = 0; e < 4; ++e) {
        const int ne = (e + 1) & 3;
        const float ex = vy[e] * vz[ne] - vz[e] * vy[ne];
        const float ey = vz[e] * vx[ne] - vx[e] * vz[ne];
        const float ez = vx[e] * vy[ne] - vy[e] * vx[ne];
        const float len = sqrtf(ex * ex + ey * ey + ez * ez);
        if (len > 1.e-12f) {
            const float d = vx[e] * vx[ne] + vy[e] * vy[ne] + vz[e] * vz[ne];
            const float gamma = indirect_cv_atan2_pos_f(len, d);
            sum += (ex * n.x + ey * n.y + ez * n.z) * (gamma / len);
        }
    }
    const float f = fabsf(sum) * (0.5f / pi);
    return f > 0.f ? f : 0.f;
#endif
}

// Deterministic, wi-independent Analytic Stokes Area-Light Control Variate coefficient.
// Strictly unbiased for any wi-independent c_d whenever all 4 lamp corners lie strictly above both
// the shading horizon (dot(Q_i - p, n) > 0, checked inside indirect_cv_quad_ff_stokes) and the
// geometric horizon (dot(Q_i - p, geometric) > 0).
// Returns cd_e = c_d * emission() and exact cosine-weighted lamp form factor F.
// For rough surfaces (Felt/CushionCloth, rough >= 0.55), includes the closed-form normal-incidence
// broad GGX specular term fv * (pdf_view_factor / alpha_squared) (1 division, zero extra BRDF evals,
// ~450x area-light variance reduction); for glossy surfaces (Timber_Top), uses diffuse-only c_d to
// avoid overshooting sharp GGX specular peaks.
ACG_HD inline bool eval_unocc_area_cv_coeff(
    const ShadePoint& sp,const Material& m,const BrdfView& view,Vec& out_cd_e,float& out_F) {
    const float dy=light_y-sp.p.y;
    if(!(dy>0.f && view.cosine>0.f)) return false;
    constexpr float lx0=-light_hx, lx1=light_hx;
    constexpr float lz0=light_z-light_hz, lz1=light_z+light_hz;
    const float min_gd=
        (sp.geometric.x>=0.f?lx0:lx1)*sp.geometric.x+
        light_y*sp.geometric.y+
        (sp.geometric.z>=0.f?lz0:lz1)*sp.geometric.z-
        dot(sp.p,sp.geometric);
    if(!(min_gd>1.e-5f)) return false;
    const float F=indirect_cv_quad_ff_stokes(sp.p,sp.n,lx0,lx1,lz0,lz1,light_y);
    if(!(F>=0.f)) return false;
    const Vec fv=fresnel(m.f0,view.cosine);
    Vec c_d=(grey(1.f)-fv)*m.diffuse;
    if(m.rough>=0.55f && view.specular_probability>0.f && view.alpha_squared>1.e-6f)
        c_d=c_d+fv*(view.pdf_view_factor/view.alpha_squared);
    const Vec cd_e=c_d*emission();
    if(!(fabsf(cd_e.x)<=3.4e38f && fabsf(cd_e.y)<=3.4e38f && fabsf(cd_e.z)<=3.4e38f)) return false;
    out_cd_e=cd_e;
    out_F=F;
    return true;
}

ACG_HD inline float eval_unocc_area_c_inv_lp(const ShadePoint& sp,Vec q,float area_over_nee) {
    const Vec delta=q-sp.p;
    const float d2=dot(delta,delta);
    const float inv_dist=1.f/sqrtf(d2);
    const float c=dot(sp.n,delta)*inv_dist;
    const float wiy=delta.y*inv_dist;
    return c*(wiy*(inv_dist*inv_dist)*area_over_nee);
}

ACG_HD inline float eval_unocc_area_c_inv_lp_uv(const ShadePoint& sp,uint32_t ui,uint32_t vi,float area_over_nee) {
    const float uu=float(ui)*0x1p-24f;
    const float vv=float(vi)*0x1p-24f;
    const Vec q={(2.f*uu-1.f)*light_hx,light_y,light_z+(2.f*vv-1.f)*light_hz};
    return eval_unocc_area_c_inv_lp(sp,q,area_over_nee);
}

ACG_HD inline int timber_unocc_area_samples(int unocc_timber,int unocc_area_spp,float pz) {
    if(unocc_timber>=6) return (pz<-table_nose_z)?16:4;
    if(unocc_timber==5) return (pz<-table_nose_z)?8:4;
    if(unocc_timber==4) return 4;
    if(unocc_timber>=2) return (pz<-table_nose_z)?4:2;
    return (unocc_area_spp>=4)?4:2;
}

ACG_HD inline int timber_screen_area_samples(int unocc_timber) {
    if(unocc_timber>=6) return 16;
    if(unocc_timber==5) return 8;
    return 4;
}

// Unbiased stratified area-light evaluation on certified unoccluded Felt/Timber tops (TestScreen=false,
// vis=1.f guaranteed) or ScreenOnly Timber tops (TestScreen=true, exact visibility_screen_only()).
// Supports n_area in {2, 4, 8, 16} with exact uniform cell marginals and Latin-hypercube + antithetic pairing.
// Updates *out_nee_scale = float(n_area) so BSDF->Lamp MIS weights sum identically to 1.
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
// 2-lane IEEE-exact NEON evaluator for two vis==1 area-light samples on FeltPass::Full.
// Returns individual per-sample contributions (c0, c1) so callers preserve exact FP addition order.
template<bool ReturnSumCInvLp=false>
ACG_ALWAYS_INLINE bool direct_sample_sp_area_vis1_pair2(
    const ShadePoint& sp,float32x2_t qx,float32x2_t qz,
    const Material& m,const BrdfView& view,bool compete,float area_over_nee,
    Vec& out0,Vec& out1,float* out_sum_c_inv_lp=nullptr) {
    const float dy=light_y-sp.p.y;
    if(!(dy>0.f && view.cosine>0.f && view.specular_probability!=0.f)) return false;
    const float32x2_t one=vdup_n_f32(1.f);
    const float32x2_t zero=vdup_n_f32(0.f);
    const float32x2_t dx=vsub_f32(qx,vdup_n_f32(sp.p.x));
    const float32x2_t dz=vsub_f32(qz,vdup_n_f32(sp.p.z));
    const float32x2_t nd=vfma_n_f32(vfma_n_f32(vdup_n_f32(dy*sp.n.y),dx,sp.n.x),dz,sp.n.z);
    const float32x2_t gd=vfma_n_f32(vfma_n_f32(vdup_n_f32(dy*sp.geometric.y),dx,sp.geometric.x),dz,sp.geometric.z);
    const float32x2_t d2=vfma_f32(vfma_f32(vdup_n_f32(dy*dy),dx,dx),dz,dz);
    const float32x2_t inv_dist=vdiv_f32(one,vsqrt_f32(d2));
    const float32x2_t c=vmul_f32(nd,inv_dist);
    const float32x2_t wix=vmul_f32(dx,inv_dist);
    const float32x2_t wiy=vmul_n_f32(inv_dist,dy);
    const float32x2_t wiz=vmul_f32(dz,inv_dist);
    const float32x2_t hx=vadd_f32(wix,vdup_n_f32(sp.wo.x));
    const float32x2_t hy=vadd_f32(wiy,vdup_n_f32(sp.wo.y));
    const float32x2_t hz=vadd_f32(wiz,vdup_n_f32(sp.wo.z));
    const float32x2_t h2=vfma_f32(vfma_f32(vmul_f32(hy,hy),hx,hx),hz,hz);
    const uint32x2_t ok=vand_u32(
        vand_u32(vcgt_f32(nd,zero),vcge_f32(gd,zero)),
        vand_u32(vcgt_f32(c,zero),vcgt_f32(h2,vdup_n_f32(1.e-6f))));
    if(vget_lane_u32(ok,0)==0u || vget_lane_u32(ok,1)==0u) return false;
    const float32x2_t one_m_a2=vdup_n_f32(view.one_minus_a2);
    const float32x2_t smith_arg=vfma_f32(vdup_n_f32(view.alpha_squared),vmul_f32(c,one_m_a2),c);
    const float32x4_t sr4=vsqrtq_f32(vcombine_f32(smith_arg,h2));
    const float32x2_t denom_b=vadd_f32(c,vget_low_f32(sr4));
    const float32x2_t h_len=vget_high_f32(sr4);
    const float32x2_t nh_raw=vmaxnm_f32(
        vfma_n_f32(vfma_n_f32(vmul_n_f32(hy,sp.n.y),hx,sp.n.x),hz,sp.n.z),zero);
    const float32x2_t nh2=vmul_f32(nh_raw,nh_raw);
    const float32x2_t nh_sq=vbsl_f32(vclt_f32(nh2,h2),nh2,h2);
    const float32x2_t t=vfms_f32(h2,nh_sq,one_m_a2);
    const float32x2_t inv_prod=vdiv_f32(one,vmul_f32(denom_b,vmul_f32(t,t)));
    const float32x2_t scale=vmul_f32(inv_prod,vmul_n_f32(vmul_f32(h2,h2),view.d_view_factor));
    const float32x2_t base_pdf=vmul_n_f32(c,view.diffuse_pdf_factor);
    const float32x2_t pdf=vfma_n_f32(base_pdf,vmul_f32(denom_b,scale),view.specular_probability);
    const float32x2_t om=vminnm_f32(vmaxnm_f32(vfma_n_f32(one,h_len,-0.5f),zero),one);
    const float32x2_t om2=vmul_f32(om,om);
    const float32x2_t om5=vmul_f32(om,vmul_f32(om2,om2));
    const float32x2_t inv_d2=vmul_f32(inv_dist,inv_dist);
    const float32x2_t inv_lp=vmul_n_f32(vmul_f32(wiy,inv_d2),area_over_nee);
    float32x2_t weight=one;
    if(compete) {
        const float32x2_t u=vmul_f32(inv_lp,pdf);
        weight=vdiv_f32(one,vfma_f32(one,u,u));
    }
    const float32x2_t gain=vmul_f32(inv_lp,vmul_f32(c,weight));
    if constexpr(ReturnSumCInvLp) {
        const float32x2_t cil=vmul_f32(c,inv_lp);
        *out_sum_c_inv_lp=vget_lane_f32(cil,0)+vget_lane_f32(cil,1);
    }
    const float32x2_t two_scale=vadd_f32(scale,scale);
    constexpr Vec intensity=emission();
    float32x2_t cr, cg, cb;
    if(m.f0.x==m.f0.y && m.f0.y==m.f0.z) {
        const float32x2_t f0v=vdup_n_f32(m.f0.x);
        const float32x2_t fv=vadd_f32(f0v,vmul_f32(vsub_f32(one,f0v),om5));
        const float32x2_t omf=vsub_f32(one,fv);
        const float32x2_t spec=vmul_f32(fv,two_scale);
        cr=vmul_f32(vmul_n_f32(vadd_f32(vmul_n_f32(omf,view.diffuse_over_pi.x),spec),intensity.x),gain);
        cg=vmul_f32(vmul_n_f32(vadd_f32(vmul_n_f32(omf,view.diffuse_over_pi.y),spec),intensity.y),gain);
        cb=vmul_f32(vmul_n_f32(vadd_f32(vmul_n_f32(omf,view.diffuse_over_pi.z),spec),intensity.z),gain);
    } else {
        auto eval_ch=[&](float f0c,float diffc,float ic) -> float32x2_t {
            const float32x2_t f0v=vdup_n_f32(f0c);
            const float32x2_t fv=vadd_f32(f0v,vmul_f32(vsub_f32(one,f0v),om5));
            const float32x2_t bc=vadd_f32(vmul_n_f32(vsub_f32(one,fv),diffc),vmul_f32(fv,two_scale));
            return vmul_f32(vmul_n_f32(bc,ic),gain);
        };
        cr=eval_ch(m.f0.x,view.diffuse_over_pi.x,intensity.x);
        cg=eval_ch(m.f0.y,view.diffuse_over_pi.y,intensity.y);
        cb=eval_ch(m.f0.z,view.diffuse_over_pi.z,intensity.z);
    }
    out0={vget_lane_f32(cr,0),vget_lane_f32(cg,0),vget_lane_f32(cb,0)};
    out1={vget_lane_f32(cr,1),vget_lane_f32(cg,1),vget_lane_f32(cb,1)};
    return true;
}

template<bool TestScreen,bool ReturnSumCInvLp=false>
ACG_ALWAYS_INLINE bool eval_unocc_area_batch4_neon(
    const ShadePoint& sp,const Material& m,const BrdfView& view,int stage,
    bool compete,float area_over_n,uint32x4_t uu_i,uint32x4_t vv_i,
    Vec& out_rgb,float* out_sum_c_inv_lp=nullptr) {
    static_assert(!(TestScreen && ReturnSumCInvLp),
                  "Screen-occluded batch4 must not request unoccluded CV cil");
    const float dy=light_y-sp.p.y;
    if(!(dy>0.f && view.cosine>0.f && view.specular_probability!=0.f)) return false;
    const float32x4_t one=vdupq_n_f32(1.f);
    const float32x4_t zero=vdupq_n_f32(0.f);
    const float32x4_t uu=vcvtq_n_f32_u32(uu_i,24);
    const float32x4_t vv=vcvtq_n_f32_u32(vv_i,24);
    const float32x4_t qx=vmulq_n_f32(vfmaq_f32(vdupq_n_f32(-1.f),uu,vdupq_n_f32(2.f)),light_hx);
    const float32x4_t qz=vfmaq_n_f32(vdupq_n_f32(light_z),vfmaq_f32(vdupq_n_f32(-1.f),vv,vdupq_n_f32(2.f)),light_hz);
    float32x4_t vis4=one;
    if constexpr(TestScreen && room_has_screen) {
        if(stage!=0) {
            const float sdy=light_y-sp.origin.y;
            const float32x4_t sdx=vsubq_f32(qx,vdupq_n_f32(sp.origin.x));
            const float32x4_t sdz=vsubq_f32(qz,vdupq_n_f32(sp.origin.z));
            const float32x4_t sd2=vfmaq_f32(vfmaq_f32(vdupq_n_f32(sdy*sdy),sdx,sdx),sdz,sdz);
            const float32x4_t sdist=vsqrtq_f32(sd2);
            const float32x4_t inv_sdist=vdivq_f32(one,sdist);
            const float32x4_t dir_x=vmulq_f32(sdx,inv_sdist);
            const float32x4_t dir_y=vmulq_n_f32(inv_sdist,sdy);
            const float32x4_t dir_z=vmulq_f32(sdz,inv_sdist);
            const float32x4_t abs_dz=vabsq_f32(dir_z);
            const float32x4_t den_z=vmaxnmq_f32(abs_dz,vdupq_n_f32(1.e-20f));
            const float32x4_t qz_inv=vdivq_f32(one,den_z);
            const float32x4_t inv_z=vreinterpretq_f32_u32(
                vbslq_u32(vdupq_n_u32(0x80000000u),vreinterpretq_u32_f32(dir_z),vreinterpretq_u32_f32(qz_inv)));
            const Box sb=room_decomposition().screen.box;
            const float32x4_t t_scr=vmulq_n_f32(inv_z,sb.b.z-sp.origin.z);
            const float32x4_t vx=vfmaq_f32(vdupq_n_f32(sp.origin.x),dir_x,t_scr);
            const float32x4_t vy=vfmaq_f32(vdupq_n_f32(sp.origin.y),dir_y,t_scr);
            const float32x4_t lim=vsubq_f32(sdist,vdupq_n_f32(3.f*eps));
            const uint32x4_t in_xy=vandq_u32(
                vandq_u32(vcgeq_f32(vx,vdupq_n_f32(sb.a.x)),vcleq_f32(vx,vdupq_n_f32(sb.b.x))),
                vandq_u32(vcgeq_f32(vy,vdupq_n_f32(sb.a.y)),vcleq_f32(vy,vdupq_n_f32(sb.b.y))));
            const uint32x4_t in_t=vandq_u32(
                vandq_u32(vcgtq_f32(t_scr,vdupq_n_f32(eps)),vcltq_f32(t_scr,lim)),
                vcgeq_f32(abs_dz,vdupq_n_f32(1.e-12f)));
            const uint32x4_t hit_scr=vandq_u32(in_xy,in_t);
            if(vmaxvq_u32(hit_scr)!=0u) {
                alignas(16) uint32_t hm[4];
                alignas(16) float vxa[4], vya[4];
                vst1q_u32(hm,hit_scr);
                vst1q_f32(vxa,vx);
                vst1q_f32(vya,vy);
                alignas(16) float va[4]={1.f,1.f,1.f,1.f};
                for(int k=0;k<4;++k) {
                    if(hm[k]) va[k]=1.f-coverage({vxa[k],vya[k],0.f});
                }
                vis4=vld1q_f32(va);
                if(vmaxvq_f32(vis4)==0.f) { out_rgb=grey(0); return true; }
            }
        }
    }
    const float32x4_t dx=vsubq_f32(qx,vdupq_n_f32(sp.p.x));
    const float32x4_t dz=vsubq_f32(qz,vdupq_n_f32(sp.p.z));
    const float32x4_t nd=vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(dy*sp.n.y),dx,sp.n.x),dz,sp.n.z);
    const float32x4_t gd=vfmaq_n_f32(vfmaq_n_f32(vdupq_n_f32(dy*sp.geometric.y),dx,sp.geometric.x),dz,sp.geometric.z);
    const float32x4_t d2=vfmaq_f32(vfmaq_f32(vdupq_n_f32(dy*dy),dx,dx),dz,dz);
    const float32x4_t inv_dist=vdivq_f32(one,vsqrtq_f32(d2));
    const float32x4_t c=vmulq_f32(nd,inv_dist);
    const float32x4_t wix=vmulq_f32(dx,inv_dist);
    const float32x4_t wiy=vmulq_n_f32(inv_dist,dy);
    const float32x4_t wiz=vmulq_f32(dz,inv_dist);
    const float32x4_t hx=vaddq_f32(wix,vdupq_n_f32(sp.wo.x));
    const float32x4_t hy=vaddq_f32(wiy,vdupq_n_f32(sp.wo.y));
    const float32x4_t hz=vaddq_f32(wiz,vdupq_n_f32(sp.wo.z));
    const float32x4_t h2=vfmaq_f32(vfmaq_f32(vmulq_f32(hy,hy),hx,hx),hz,hz);
    const uint32x4_t ok=vandq_u32(
        vandq_u32(vcgtq_f32(nd,zero),vcgeq_f32(gd,zero)),
        vandq_u32(vcgtq_f32(c,zero),vcgtq_f32(h2,vdupq_n_f32(1.e-6f))));
    if(vminvq_u32(ok)==0u) return false;
    const float32x4_t one_m_a2=vdupq_n_f32(view.one_minus_a2);
    const float32x4_t smith_arg=vfmaq_f32(vdupq_n_f32(view.alpha_squared),vmulq_f32(c,one_m_a2),c);
    const float32x4_t denom_b=vaddq_f32(c,vsqrtq_f32(smith_arg));
    const float32x4_t h_len=vsqrtq_f32(h2);
    const float32x4_t nh_raw=vmaxnmq_f32(
        vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(hy,sp.n.y),hx,sp.n.x),hz,sp.n.z),zero);
    const float32x4_t nh2=vmulq_f32(nh_raw,nh_raw);
    const float32x4_t nh_sq=vbslq_f32(vcltq_f32(nh2,h2),nh2,h2);
    const float32x4_t t=vfmsq_f32(h2,nh_sq,one_m_a2);
    const float32x4_t inv_prod=vdivq_f32(one,vmulq_f32(denom_b,vmulq_f32(t,t)));
    const float32x4_t scale=vmulq_f32(inv_prod,vmulq_n_f32(vmulq_f32(h2,h2),view.d_view_factor));
    const float32x4_t base_pdf=vmulq_n_f32(c,view.diffuse_pdf_factor);
    const float32x4_t pdf=vfmaq_n_f32(base_pdf,vmulq_f32(denom_b,scale),view.specular_probability);
    const float32x4_t om=vminnmq_f32(vmaxnmq_f32(vfmaq_n_f32(one,h_len,-0.5f),zero),one);
    const float32x4_t om2=vmulq_f32(om,om);
    const float32x4_t om5=vmulq_f32(om,vmulq_f32(om2,om2));
    const float32x4_t inv_d2=vmulq_f32(inv_dist,inv_dist);
    const float32x4_t inv_lp=vmulq_n_f32(vmulq_f32(wiy,inv_d2),area_over_n);
    float32x4_t weight=one;
    if(compete) {
        const float32x4_t u=vmulq_f32(inv_lp,pdf);
        weight=vdivq_f32(one,vfmaq_f32(one,u,u));
    }
    const float32x4_t gain=vmulq_f32(inv_lp,vmulq_f32(c,weight));
    if constexpr(ReturnSumCInvLp) {
        const float32x4_t cil=vmulq_f32(c,inv_lp);
        *out_sum_c_inv_lp=(vgetq_lane_f32(cil,0)+vgetq_lane_f32(cil,1))+
                          (vgetq_lane_f32(cil,2)+vgetq_lane_f32(cil,3));
    }
    const float32x4_t two_scale=vaddq_f32(scale,scale);
    constexpr Vec intensity=emission();
    if(m.f0.x==m.f0.y && m.f0.y==m.f0.z) {
        const float32x4_t f0v=vdupq_n_f32(m.f0.x);
        const float32x4_t fv=vaddq_f32(f0v,vmulq_f32(vsubq_f32(one,f0v),om5));
        const float32x4_t omf=vsubq_f32(one,fv);
        const float32x4_t spec=vmulq_f32(fv,two_scale);
        float32x4_t cr=vmulq_f32(vmulq_n_f32(vaddq_f32(vmulq_n_f32(omf,view.diffuse_over_pi.x),spec),intensity.x),gain);
        float32x4_t cg=vmulq_f32(vmulq_n_f32(vaddq_f32(vmulq_n_f32(omf,view.diffuse_over_pi.y),spec),intensity.y),gain);
        float32x4_t cb=vmulq_f32(vmulq_n_f32(vaddq_f32(vmulq_n_f32(omf,view.diffuse_over_pi.z),spec),intensity.z),gain);
        if constexpr(TestScreen) {
            cr=vmulq_f32(cr,vis4);
            cg=vmulq_f32(cg,vis4);
            cb=vmulq_f32(cb,vis4);
        }
        out_rgb={(vgetq_lane_f32(cr,0)+vgetq_lane_f32(cr,1))+(vgetq_lane_f32(cr,2)+vgetq_lane_f32(cr,3)),
                 (vgetq_lane_f32(cg,0)+vgetq_lane_f32(cg,1))+(vgetq_lane_f32(cg,2)+vgetq_lane_f32(cg,3)),
                 (vgetq_lane_f32(cb,0)+vgetq_lane_f32(cb,1))+(vgetq_lane_f32(cb,2)+vgetq_lane_f32(cb,3))};
        return true;
    }
    auto eval_ch4=[&](float f0c,float diffc,float ic) -> float {
        const float32x4_t f0v=vdupq_n_f32(f0c);
        const float32x4_t fv=vaddq_f32(f0v,vmulq_f32(vsubq_f32(one,f0v),om5));
        const float32x4_t bc=vaddq_f32(vmulq_n_f32(vsubq_f32(one,fv),diffc),vmulq_f32(fv,two_scale));
        float32x4_t ct=vmulq_f32(vmulq_n_f32(bc,ic),gain);
        if constexpr(TestScreen) ct=vmulq_f32(ct,vis4);
        return (vgetq_lane_f32(ct,0)+vgetq_lane_f32(ct,1))+(vgetq_lane_f32(ct,2)+vgetq_lane_f32(ct,3));
    };
    out_rgb={eval_ch4(m.f0.x,view.diffuse_over_pi.x,intensity.x),
             eval_ch4(m.f0.y,view.diffuse_over_pi.y,intensity.y),
             eval_ch4(m.f0.z,view.diffuse_over_pi.z,intensity.z)};
    return true;
}
#endif

template<FeltPass Pass=FeltPass::Full,bool TestScreen=false>
ACG_HD inline Vec eval_unocc_area_one(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    bool compete,float nee_scale,uint32_t ui,uint32_t vi) {
#if !defined(ACG_NO_FAST_HOTPATH)
    (void)balls;
    if constexpr(!TestScreen) (void)stage;
#endif
    const float uu=float(ui)*0x1p-24f;
    const float vv=float(vi)*0x1p-24f;
    const Vec q={(2.f*uu-1.f)*light_hx,light_y,light_z+(2.f*vv-1.f)*light_hz};
    if constexpr(TestScreen) {
        const Vec sdelta=q-sp.origin;
        const float sdist=sqrtf(dot(sdelta,sdelta));
        const float vis=visibility_screen_only({sp.origin,sdelta*(1.f/sdist)},sdist,stage);
        if(vis==0.f) return grey(0);
#if !defined(ACG_NO_FAST_HOTPATH)
        return direct_sample_sp_area_vis1<Pass>(sp,q,m,view,compete,nee_scale)*vis;
#else
        return direct_sample_typed<Pass,true>(sp.p,sp.n,sp.wo,sp.origin,q,emission(),m,view,balls,stage,
                                              vis,compete,sp.geometric,nullptr,1,nee_scale);
#endif
    } else {
#if !defined(ACG_NO_FAST_HOTPATH)
        return direct_sample_sp_area_vis1<Pass>(sp,q,m,view,compete,nee_scale);
#else
        return direct_sample_typed<Pass,true>(sp.p,sp.n,sp.wo,sp.origin,q,emission(),m,view,balls,stage,
                                              1.f,compete,sp.geometric,nullptr,1,nee_scale);
#endif
    }
}

template<FeltPass Pass=FeltPass::Full,bool TestScreen=false>
ACG_HD ACG_NOINLINE inline Vec eval_unocc_area_sp_fallback2(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    bool compete,float nee_scale,uint32_t u0,uint32_t v0,uint32_t u1,uint32_t v1) {
    return eval_unocc_area_one<Pass,TestScreen>(sp,m,view,balls,stage,compete,nee_scale,u0,v0)+
           eval_unocc_area_one<Pass,TestScreen>(sp,m,view,balls,stage,compete,nee_scale,u1,v1);
}

template<FeltPass Pass=FeltPass::Full,bool TestScreen=false>
ACG_HD ACG_NOINLINE inline Vec eval_unocc_area_sp_fallback4(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    bool compete,float nee_scale,
    uint32_t u0,uint32_t v0,uint32_t u1,uint32_t v1,
    uint32_t u2,uint32_t v2,uint32_t u3,uint32_t v3) {
    return (eval_unocc_area_one<Pass,TestScreen>(sp,m,view,balls,stage,compete,nee_scale,u0,v0)+
            eval_unocc_area_one<Pass,TestScreen>(sp,m,view,balls,stage,compete,nee_scale,u1,v1))+
           (eval_unocc_area_one<Pass,TestScreen>(sp,m,view,balls,stage,compete,nee_scale,u2,v2)+
            eval_unocc_area_one<Pass,TestScreen>(sp,m,view,balls,stage,compete,nee_scale,u3,v3));
}

template<FeltPass Pass=FeltPass::Full,bool TestScreen=false>
ACG_HD ACG_NOINLINE inline Vec eval_unocc_area_sp(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    Rng& rng,bool compete,FirstSample first,float* out_nee_scale,int unocc_area_spp,
    int analytic_area_cv=0) {
#if !defined(ACG_NO_FAST_HOTPATH)
    (void)balls;
    if constexpr(!TestScreen) (void)stage;
#endif
    const int n_area=(unocc_area_spp>=16)?16:((unocc_area_spp>=8)?8:((unocc_area_spp>=4)?4:2));
    const float nee_scale=float(n_area);
    if(out_nee_scale) *out_nee_scale=nee_scale;
    const bool r2=first.sample!=~0u;
    uint32_t u24, v24;
    if(r2) {
        rng.advance_pair();
        if(first.sobol) {
            u24=static_cast<uint32_t>(primary_sobol(first,EmitterX)*0x1p24f)&0xffffffu;
            v24=static_cast<uint32_t>(primary_sobol(first,EmitterZ)*0x1p24f)&0xffffffu;
        } else {
            const uint32_t bu=first.stbn?stbn_shift_u32(first,EmitterX):hash32(first.key^0xa4aba1c3u);
            const uint32_t bv=first.stbn?stbn_shift_u32(first,EmitterZ):hash32(first.key^0x392fe91bu);
            u24=(bu+0xc13fa9a9u*first.sample)>>8;
            v24=(bv+0x91e10da5u*first.sample)>>8;
        }
    } else {
        u24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
        v24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
    }
    bool use_cv=false;
    Vec cv_cd_e{};
    float cv_F=0.f;
    if constexpr(Pass==FeltPass::Full && !TestScreen) {
        if(ACG_UNLIKELY(analytic_area_cv!=0))
            use_cv=eval_unocc_area_cv_coeff(sp,m,view,cv_cd_e,cv_F);
    }
    if(n_area==2) {
        const uint32_t j23=u24>>1;
        const float h_scale=.30f*(light_y-sp.p.y);
        const bool anti_x=fabsf(sp.p.x+h_scale*sp.n.x)>.58f*light_hx;
        const bool anti_z=fabsf((sp.p.z-light_z)+h_scale*sp.n.z)>.53f*light_hz;
        const uint32_t u0=j23;
        const uint32_t u1=(1u<<23)|(anti_x?(0x7fffffu-j23):j23);
        const uint32_t v0=v24;
        const uint32_t v1=anti_z?(0xffffffu-v24):(v24^0x800000u);
        constexpr float area_over_2=light_area*.5f;
        static_assert(light_area/2.f==area_over_2);
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        if constexpr(Pass==FeltPass::Full && !TestScreen) {
            const uint32x2_t uu_i={u0,u1}, vv_i={v0,v1};
            const float32x2_t uu=vcvt_n_f32_u32(uu_i,24);
            const float32x2_t vv=vcvt_n_f32_u32(vv_i,24);
            const float32x2_t qx=vmul_n_f32(vfma_f32(vdup_n_f32(-1.f),uu,vdup_n_f32(2.f)),light_hx);
            const float32x2_t qz=vfma_n_f32(vdup_n_f32(light_z),vfma_f32(vdup_n_f32(-1.f),vv,vdup_n_f32(2.f)),light_hz);
            Vec c0, c1;
            if(ACG_UNLIKELY(use_cv)) {
                float sum_cil=0.f;
                if(direct_sample_sp_area_vis1_pair2<true>(sp,qx,qz,m,view,compete,area_over_2,c0,c1,&sum_cil))
                    return (c0+c1)+cv_cd_e*fmaf(-(1.f/pi),sum_cil,cv_F);
            } else {
                if(direct_sample_sp_area_vis1_pair2<false>(sp,qx,qz,m,view,compete,area_over_2,c0,c1))
                    return c0+c1;
            }
        }
#endif
        const Vec s_sum=eval_unocc_area_sp_fallback2<Pass,TestScreen>(sp,m,view,balls,stage,compete,nee_scale,u0,v0,u1,v1);
        if constexpr(Pass==FeltPass::Full && !TestScreen) {
            if(ACG_UNLIKELY(use_cv)) {
                const float sum_cil=eval_unocc_area_c_inv_lp_uv(sp,u0,v0,area_over_2)+
                                    eval_unocc_area_c_inv_lp_uv(sp,u1,v1,area_over_2);
                return s_sum+cv_cd_e*fmaf(-(1.f/pi),sum_cil,cv_F);
            }
        }
        return s_sum;
    }
    auto eval_batch4=[&](uint32_t u0,uint32_t v0,uint32_t u1,uint32_t v1,
                         uint32_t u2,uint32_t v2,uint32_t u3,uint32_t v3,
                         float area_over_n,float& sum_cil) -> Vec {
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        if constexpr(Pass==FeltPass::Full) {
            const uint32x4_t uu_i={u0,u1,u2,u3};
            const uint32x4_t vv_i={v0,v1,v2,v3};
            Vec res{};
            if constexpr(!TestScreen) {
                if(ACG_UNLIKELY(use_cv)) {
                    float bcil=0.f;
                    if(eval_unocc_area_batch4_neon<false,true>(sp,m,view,stage,compete,area_over_n,uu_i,vv_i,res,&bcil)) {
                        sum_cil+=bcil;
                        return res;
                    }
                } else {
                    if(eval_unocc_area_batch4_neon<false,false>(sp,m,view,stage,compete,area_over_n,uu_i,vv_i,res))
                        return res;
                }
            } else {
                if(eval_unocc_area_batch4_neon<true,false>(sp,m,view,stage,compete,area_over_n,uu_i,vv_i,res))
                    return res;
            }
        }
#endif
        const Vec res=eval_unocc_area_sp_fallback4<Pass,TestScreen>(
            sp,m,view,balls,stage,compete,nee_scale,u0,v0,u1,v1,u2,v2,u3,v3);
        if constexpr(Pass==FeltPass::Full && !TestScreen) {
            if(ACG_UNLIKELY(use_cv)) {
                sum_cil+=(eval_unocc_area_c_inv_lp_uv(sp,u0,v0,area_over_n)+
                          eval_unocc_area_c_inv_lp_uv(sp,u1,v1,area_over_n))+
                         (eval_unocc_area_c_inv_lp_uv(sp,u2,v2,area_over_n)+
                          eval_unocc_area_c_inv_lp_uv(sp,u3,v3,area_over_n));
            }
        }
        return res;
    };
    if(n_area==4) {
        // n_area == 4: 2x2 quadrants + 4x1 X + 1x4 Z antithetic multi-jittered stratification.
        const uint32_t fx0=(u24>>23)&1u, fx1=(u24>>22)&1u, jx_a=u24&0x3fffffu, jx_b=0x3fffffu-jx_a;
        const uint32_t fz0=(v24>>23)&1u, fz1=(v24>>22)&1u, jz_a=v24&0x3fffffu, jz_b=0x3fffffu-jz_a;
        const uint32_t ux_l0=(fx0<<22)|(fx0?jx_b:jx_a);
        const uint32_t ux_l1=((fx0^1u)<<22)|(fx0?jx_a:jx_b);
        const uint32_t ux_r0=(1u<<23)|(fx1<<22)|(fx1?jx_b:jx_a);
        const uint32_t ux_r1=(1u<<23)|((fx1^1u)<<22)|(fx1?jx_a:jx_b);
        const uint32_t vz_b0=(fz0<<22)|(fz0?jz_b:jz_a);
        const uint32_t vz_b1=((fz0^1u)<<22)|(fz0?jz_a:jz_b);
        const uint32_t vz_t0=(1u<<23)|(fz1<<22)|(fz1?jz_b:jz_a);
        const uint32_t vz_t1=(1u<<23)|((fz1^1u)<<22)|(fz1?jz_a:jz_b);
        constexpr float area_over_4=light_area*.25f;
        static_assert(light_area/4.f==area_over_4);
        float sum_cil=0.f;
        const Vec s_sum=eval_batch4(ux_l0,vz_b0,ux_r0,vz_b1,ux_l1,vz_t0,ux_r1,vz_t1,area_over_4,sum_cil);
        if constexpr(Pass==FeltPass::Full && !TestScreen) {
            if(ACG_UNLIKELY(use_cv)) return s_sum+cv_cd_e*fmaf(-(1.f/pi),sum_cil,cv_F);
        }
        return s_sum;
    }
    if(n_area==8) {
        // 4x2 cells + 8x1 X + 1x8 Z Latin hypercube + checkerboard antithetic (exact uniform cell marginals).
        const uint32_t px=(u24>>21)&1u, jx_a=u24&0x1fffffu, jx_b=0x1fffffu-jx_a;
        const uint32_t pz=(v24>>21)&3u, jz_a=v24&0x1fffffu, jz_b=0x1fffffu-jz_a;
        constexpr float area_over_8=light_area*.125f;
        static_assert(light_area/8.f==area_over_8);
        float sum_cil=0.f;
        Vec s_sum{};
        for(uint32_t iz=0u;iz<2u;++iz) {
            uint32_t us[4], vs[4];
            for(uint32_t ix=0u;ix<4u;++ix) {
                const uint32_t flip=(ix^iz)&1u;
                us[ix]=((ix*2u+(iz^px))<<21)|(flip?jx_b:jx_a);
                vs[ix]=((iz*4u+(ix^pz))<<21)|(flip?jz_b:jz_a);
            }
            s_sum=s_sum+eval_batch4(us[0],vs[0],us[1],vs[1],us[2],vs[2],us[3],vs[3],area_over_8,sum_cil);
        }
        if constexpr(Pass==FeltPass::Full && !TestScreen) {
            if(ACG_UNLIKELY(use_cv)) return s_sum+cv_cd_e*fmaf(-(1.f/pi),sum_cil,cv_F);
        }
        return s_sum;
    }
    // n_area == 16: 4x4 cells + 16x1 X + 1x16 Z Latin hypercube + checkerboard antithetic (exact uniform marginals).
    const uint32_t px=(u24>>20)&3u, jx_a=u24&0xfffffu, jx_b=0xfffffu-jx_a;
    const uint32_t pz=(v24>>20)&3u, jz_a=v24&0xfffffu, jz_b=0xfffffu-jz_a;
    constexpr float area_over_16=light_area*.0625f;
    static_assert(light_area/16.f==area_over_16);
    float sum_cil=0.f;
    Vec s_sum{};
    for(uint32_t iz=0u;iz<4u;++iz) {
        uint32_t us[4], vs[4];
        for(uint32_t ix=0u;ix<4u;++ix) {
            const uint32_t flip=(ix^iz)&1u;
            us[ix]=((ix*4u+(iz^px))<<20)|(flip?jx_b:jx_a);
            vs[ix]=((iz*4u+(ix^pz))<<20)|(flip?jz_b:jz_a);
        }
        s_sum=s_sum+eval_batch4(us[0],vs[0],us[1],vs[1],us[2],vs[2],us[3],vs[3],area_over_16,sum_cil);
    }
    if constexpr(Pass==FeltPass::Full && !TestScreen) {
        if(ACG_UNLIKELY(use_cv)) return s_sum+cv_cd_e*fmaf(-(1.f/pi),sum_cil,cv_F);
    }
    return s_sum;
}

// Strictly unbiased zero-shadow-ray area-light evaluator on the certified visible sub-rectangle
// [-light_hx, light_hx] x [light_z - light_hz, qz_edge] of the overhead lamp (V == 1 inside, V == 0 outside).
// Sets *out_nee_scale = n_area / frac so BSDF->Lamp MIS weights sum identically to 1 on the visible sub-rect.
template<FeltPass Pass=FeltPass::Full>
ACG_HD ACG_NOINLINE inline Vec eval_floor_clipped_area_sp(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    Rng& rng,bool compete,FirstSample first,float* out_nee_scale,float qz_edge,int n_req) {
#if !defined(ACG_NO_FAST_HOTPATH)
    (void)balls; (void)stage;
#endif
    constexpr float lz0=light_z-light_hz;
    constexpr float full_dz=2.f*light_hz;
    const float vis_dz=qz_edge-lz0;
    const float frac=vis_dz/full_dz;
    const int n_area=(n_req>=4)?4:((n_req>=2)?2:1);
    const float nee_scale=float(n_area)/frac;
    if(out_nee_scale) *out_nee_scale=nee_scale;
    const bool r2=first.sample!=~0u;
    uint32_t u24, v24;
    if(r2) {
        rng.advance_pair();
        if(first.sobol) {
            u24=static_cast<uint32_t>(primary_sobol(first,EmitterX)*0x1p24f)&0xffffffu;
            v24=static_cast<uint32_t>(primary_sobol(first,EmitterZ)*0x1p24f)&0xffffffu;
        } else {
            const uint32_t bu=first.stbn?stbn_shift_u32(first,EmitterX):hash32(first.key^0xa4aba1c3u);
            const uint32_t bv=first.stbn?stbn_shift_u32(first,EmitterZ):hash32(first.key^0x392fe91bu);
            if(n_area==1) {
                const uint32_t k=first.sample>>1;
                uint32_t half=bu>>31;
                uint32_t j23=((bu<<1)+0xc13fa9a9u*k)>>9;
                v24=(bv+0x91e10da5u*k)>>8;
                if(first.sample&1u) {
                    half^=1u;
                    const float h_scale=.30f*(light_y-sp.p.y);
                    if(fabsf(sp.p.x+h_scale*sp.n.x)>.58f*light_hx) j23=0x7fffffu-j23;
                    v24=0xffffffu-v24;
                }
                u24=(half<<23)|j23;
            } else {
                u24=(bu+0xc13fa9a9u*first.sample)>>8;
                v24=(bv+0x91e10da5u*first.sample)>>8;
            }
        }
    } else {
        u24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
        v24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
    }
    auto eval_one=[&](uint32_t ui,uint32_t vi) -> Vec {
        const float uu=float(ui)*0x1p-24f;
        const float vv=float(vi)*0x1p-24f;
        const Vec q={(2.f*uu-1.f)*light_hx,light_y,lz0+vv*vis_dz};
#if !defined(ACG_NO_FAST_HOTPATH)
        return direct_sample_sp_area_vis1<Pass>(sp,q,m,view,compete,nee_scale);
#else
        return direct_sample_typed<Pass,true>(sp.p,sp.n,sp.wo,sp.origin,q,emission(),m,view,balls,stage,
                                              1.f,compete,sp.geometric,nullptr,1,nee_scale);
#endif
    };
    if(n_area==1) return eval_one(u24,v24);
    if(n_area==2) {
        const uint32_t j23=u24>>1;
        const float h_scale=.30f*(light_y-sp.p.y);
        const bool anti_x=fabsf(sp.p.x+h_scale*sp.n.x)>.58f*light_hx;
        const uint32_t u0=j23;
        const uint32_t u1=(1u<<23)|(anti_x?(0x7fffffu-j23):j23);
        const uint32_t v0=v24;
        const uint32_t v1=0xffffffu-v24;
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        if constexpr(Pass==FeltPass::Full) {
            const uint32x2_t uu_i={u0,u1}, vv_i={v0,v1};
            const float32x2_t uu=vcvt_n_f32_u32(uu_i,24);
            const float32x2_t vv=vcvt_n_f32_u32(vv_i,24);
            const float32x2_t qx=vmul_n_f32(vfma_f32(vdup_n_f32(-1.f),uu,vdup_n_f32(2.f)),light_hx);
            const float32x2_t qz=vfma_n_f32(vdup_n_f32(lz0),vv,vis_dz);
            Vec c0, c1;
            const float area_over_nee=light_area/nee_scale;
            if(direct_sample_sp_area_vis1_pair2(sp,qx,qz,m,view,compete,area_over_nee,c0,c1))
                return c0+c1;
        }
#endif
        return eval_one(u0,v0)+eval_one(u1,v1);
    }
    const uint32_t fx0=(u24>>23)&1u, fx1=(u24>>22)&1u, jx_a=u24&0x3fffffu, jx_b=0x3fffffu-jx_a;
    const uint32_t fz0=(v24>>23)&1u, fz1=(v24>>22)&1u, jz_a=v24&0x3fffffu, jz_b=0x3fffffu-jz_a;
    const uint32_t ux_l0=(fx0<<22)|(fx0?jx_b:jx_a);
    const uint32_t ux_l1=((fx0^1u)<<22)|(fx0?jx_a:jx_b);
    const uint32_t ux_r0=(1u<<23)|(fx1<<22)|(fx1?jx_b:jx_a);
    const uint32_t ux_r1=(1u<<23)|((fx1^1u)<<22)|(fx1?jx_a:jx_b);
    const uint32_t vz_b0=(fz0<<22)|(fz0?jz_b:jz_a);
    const uint32_t vz_b1=((fz0^1u)<<22)|(fz0?jz_a:jz_b);
    const uint32_t vz_t0=(1u<<23)|(fz1<<22)|(fz1?jz_b:jz_a);
    const uint32_t vz_t1=(1u<<23)|((fz1^1u)<<22)|(fz1?jz_a:jz_b);
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    if constexpr(Pass==FeltPass::Full) {
        const float area_over_nee=light_area/nee_scale;
        const uint32x2_t uu0={ux_l0,ux_r0}, vv0={vz_b0,vz_b1};
        const uint32x2_t uu1={ux_l1,ux_r1}, vv1={vz_t0,vz_t1};
        const float32x2_t qx0=vmul_n_f32(vfma_f32(vdup_n_f32(-1.f),vcvt_n_f32_u32(uu0,24),vdup_n_f32(2.f)),light_hx);
        const float32x2_t qz0=vfma_n_f32(vdup_n_f32(lz0),vcvt_n_f32_u32(vv0,24),vis_dz);
        const float32x2_t qx1=vmul_n_f32(vfma_f32(vdup_n_f32(-1.f),vcvt_n_f32_u32(uu1,24),vdup_n_f32(2.f)),light_hx);
        const float32x2_t qz1=vfma_n_f32(vdup_n_f32(lz0),vcvt_n_f32_u32(vv1,24),vis_dz);
        Vec c0, c1, c2, c3;
        if(direct_sample_sp_area_vis1_pair2(sp,qx0,qz0,m,view,compete,area_over_nee,c0,c1) &&
           direct_sample_sp_area_vis1_pair2(sp,qx1,qz1,m,view,compete,area_over_nee,c2,c3))
            return (c0+c1)+(c2+c3);
    }
#endif
    return (eval_one(ux_l0,vz_b0)+eval_one(ux_r0,vz_b1))+(eval_one(ux_l1,vz_t0)+eval_one(ux_r1,vz_t1));
}

// 2x1 antithetic stratified shadow-ray fallback for uncertified Floor penumbra under unocc_floor>=2.
ACG_HD ACG_NOINLINE inline Vec eval_floor_penumbra_pair_sp(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    Rng& rng,bool compete,FirstSample first,float* out_nee_scale) {
    if(out_nee_scale) *out_nee_scale=2.f;
    const bool r2=first.sample!=~0u;
    uint32_t u24, v24;
    if(r2) {
        rng.advance_pair();
        if(first.sobol) {
            u24=static_cast<uint32_t>(primary_sobol(first,EmitterX)*0x1p24f)&0xffffffu;
            v24=static_cast<uint32_t>(primary_sobol(first,EmitterZ)*0x1p24f)&0xffffffu;
        } else {
            const uint32_t bu=first.stbn?stbn_shift_u32(first,EmitterX):hash32(first.key^0xa4aba1c3u);
            const uint32_t bv=first.stbn?stbn_shift_u32(first,EmitterZ):hash32(first.key^0x392fe91bu);
            u24=(bu+0xc13fa9a9u*first.sample)>>8;
            v24=(bv+0x91e10da5u*first.sample)>>8;
        }
    } else {
        u24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
        v24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
    }
    const uint32_t j23=u24>>1;
    const uint32_t u0=j23;
    const uint32_t u1=(1u<<23)|(0x7fffffu-j23);
    const uint32_t v0=v24;
    const uint32_t v1=0xffffffu-v24;
    const Vec q0={(2.f*(float(u0)*0x1p-24f)-1.f)*light_hx,light_y,light_z+(2.f*(float(v0)*0x1p-24f)-1.f)*light_hz};
    const Vec q1={(2.f*(float(u1)*0x1p-24f)-1.f)*light_hx,light_y,light_z+(2.f*(float(v1)*0x1p-24f)-1.f)*light_hz};
#if !defined(ACG_NO_FAST_HOTPATH)
    return direct_sample_sp_area<FeltPass::Full>(sp,q0,m,view,balls,stage,-1.f,compete,nullptr,1,2.f)+
           direct_sample_sp_area<FeltPass::Full>(sp,q1,m,view,balls,stage,-1.f,compete,nullptr,1,2.f);
#else
    return direct_sample_typed<FeltPass::Full,true>(sp.p,sp.n,sp.wo,sp.origin,q0,emission(),m,view,balls,stage,
                                                    -1.f,compete,sp.geometric,nullptr,1,2.f)+
           direct_sample_typed<FeltPass::Full,true>(sp.p,sp.n,sp.wo,sp.origin,q1,emission(),m,view,balls,stage,
                                                    -1.f,compete,sp.geometric,nullptr,1,2.f);
#endif
}

#if !defined(ACG_NO_FAST_HOTPATH)
ACG_HD ACG_NOINLINE inline Vec eval_primary_pt_nee_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    Rng& rng,const FirstSample& first,bool flux_nee) {
    constexpr Vec I={.36f,.326f,.304f};
    Vec pt_I=I;
    float p_pt=.25f;
    Vec d_pt_saved{};
    float nd_pt_saved=0.f, raw_d2_pt_saved=0.f, dist_pt_saved=0.f;
    int pt_precomp=0;
    if(flux_nee) {
        const Vec d_pt=point_light_position-sp.p;
        const float nd_pt=dot(sp.n,d_pt);
        if(nd_pt<=0.f || dot(sp.geometric,d_pt)<0.f) return grey(0);
        d_pt_saved=d_pt; nd_pt_saved=nd_pt; pt_precomp=1;
        bool area_valid=false;
        const float e_area=area_light_irradiance_proxy(sp,area_valid);
        if(!area_valid) {
            p_pt=1.f;
        } else {
            constexpr float I_luma=0.2126f*.36f+0.7152f*.326f+0.0722f*.304f;
            const float raw_d2_pt=dot(d_pt,d_pt);
            const float d2_pt=hi(raw_d2_pt,1.e-6f);
            const float dist_pt=sqrtf(d2_pt);
            const float e_pt=I_luma*nd_pt/(d2_pt*dist_pt);
            p_pt=clamp(2.5f*e_pt/hi(e_area+e_pt,1.e-30f),.10f,1.f);
            raw_d2_pt_saved=raw_d2_pt; dist_pt_saved=dist_pt; pt_precomp=2;
        }
    }
    if(p_pt<1.f) {
        float u_pt;
        if(first.stbn && first.sample!=~0u) {
            rng.advance();
            u_pt=primary_stbn_sample(first,StbnPtRR);
        } else {
            u_pt=rng.next();
        }
        if(u_pt<p_pt) pt_I=I*(1.f/p_pt);
        else return grey(0);
    }
    if(pt_precomp==2) {
        const float inv_dist_pt=1.f/(raw_d2_pt_saved>=1.e-6f?dist_pt_saved:sqrtf(raw_d2_pt_saved));
        return direct_sample_sp_pt_ready_cold<FeltPass::Full>(
            sp,point_light_position,d_pt_saved,nd_pt_saved,inv_dist_pt,pt_I,m,view,balls,stage,-1.f);
    }
    if(pt_precomp==1) {
        return direct_sample_sp_pt_ready_cold<FeltPass::Full>(
            sp,point_light_position,d_pt_saved,nd_pt_saved,1.f/sqrtf(dot(d_pt_saved,d_pt_saved)),
            pt_I,m,view,balls,stage,-1.f);
    }
    return direct_sample_sp_pt<FeltPass::Full>(sp,point_light_position,pt_I,m,view,balls,stage,-1.f,nullptr,0);
}
#endif

ACG_HD ACG_NOINLINE inline Vec lighting_primary_nee_sp(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls &balls,int stage,
    Rng &rng,const Hit& hit,bool analytic,float cached,bool compete,
    FirstSample first,const PenumbraHint& penumbra,const TemporalShadowAccess& temporal,
    float* out_nee_scale,int primary_nee,int area_stratify=0,int flux_nee=0,int unocc_area_spp=0,
    int unocc_timber=0,int analytic_stratify=0,int unocc_cushion=0,int analytic_area_cv=0,int unocc_floor=0) {
    const Vec p=sp.p, n=sp.n, geometric=sp.geometric, origin=sp.origin;
    constexpr Vec I={.36f,.326f,.304f};
    if(out_nee_scale) *out_nee_scale=1.f;
    const AnalyticMode mode=penumbra.mode!=AnalyticMode::Off?penumbra.mode:
        (analytic?AnalyticMode::All:AnalyticMode::Off);
    const TemporalShadowAccess* const tptr=(temporal.packed_sample && temporal.state &&
        temporal.state->active && hit.mat==Felt && hit.normal.y==1 &&
        geometric.x==0 && geometric.y==1 && geometric.z==0 && fabsf(p.y)<=.25f*eps) ? &temporal : nullptr;
    Vec out{};
    {
        bool eval_pt=true;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
        if(cached<0.f && !tptr && occluded_by_lamp_fast(origin,point_light_position))
            eval_pt=false;
#endif
        if(eval_pt && ACG_UNLIKELY(unocc_floor>0) && floor_point_light_valid &&
           hit.mat==Floor && hit.normal.y>0.999f && geometric.y>0.999f &&
           cached<0.f && !tptr && floor_point_light_umbra(origin))
            eval_pt=false;
        if(ACG_UNLIKELY(eval_pt)) {
            const bool det_pt=ACG_UNLIKELY(analytic_area_cv>=2) &&
                (hit.mat==Felt || hit.mat==Timber || hit.mat==CushionCloth);
#if !defined(ACG_NO_FAST_HOTPATH)
            if(primary_nee>=2 && !det_pt && p.y<light_y && cached<0.f && !tptr) {
                out=eval_primary_pt_nee_cold(sp,m,view,balls,stage,rng,first,flux_nee!=0);
            } else {
                out=direct_sample_sp_pt<FeltPass::Full>(sp,point_light_position,I,m,view,balls,stage,cached,tptr,0);
            }
#else
            Vec pt_I=I;
            if(primary_nee>=2 && !det_pt && p.y<light_y && cached<0.f && !tptr) {
                float p_pt=.25f;
                if(flux_nee) {
                    const Vec d_pt=point_light_position-p;
                    const float nd_pt=dot(n,d_pt);
                    if(nd_pt<=0.f || dot(geometric,d_pt)<0.f) {
                        eval_pt=false;
                    } else {
                        bool area_valid=false;
                        const float e_area=area_light_irradiance_proxy(sp,area_valid);
                        if(!area_valid) {
                            p_pt=1.f;
                        } else {
                            constexpr float I_luma=0.2126f*.36f+0.7152f*.326f+0.0722f*.304f;
                            const float d2_pt=hi(dot(d_pt,d_pt),1.e-6f);
                            const float e_pt=I_luma*nd_pt/(d2_pt*sqrtf(d2_pt));
                            p_pt=clamp(2.5f*e_pt/hi(e_area+e_pt,1.e-30f),.10f,1.f);
                        }
                    }
                }
                if(eval_pt && p_pt<1.f) {
                    float u_pt;
                    if(first.stbn && first.sample!=~0u) {
                        rng.advance();
                        u_pt=primary_stbn_sample(first,StbnPtRR);
                    } else {
                        u_pt=rng.next();
                    }
                    if(u_pt<p_pt) pt_I=I*(1.f/p_pt);
                    else eval_pt=false;
                }
            }
            if(eval_pt)
                out=direct_sample_typed<FeltPass::Full,false>(p,n,sp.wo,origin,point_light_position,pt_I,m,view,balls,stage,
                                                              cached,false,geometric,tptr,0);
#endif
        }
    }
    if(p.y<light_y) {
        bool eligible=false;
        bool certified_unoccluded=false;
        bool cushion_unocc=false;
        int timber_status=0;
        int floor_status=0;
        float floor_qz_edge=0.f;
        uint32_t blocker_mask=0xffffu;
        if(hit.mat==Felt && hit.normal.y==1 &&
           geometric.x==0 && geometric.y==1 && geometric.z==0 &&
           fabsf(p.y)<=.25f*eps) {
            const bool in_cell=penumbra.certified_cell &&
                p.x>=penumbra.rx0 && p.x<=penumbra.rx1 &&
                p.z>=penumbra.rz0 && p.z<=penumbra.rz1;
            if(in_cell) {
                if(penumbra.blocker_mask==0 && penumbra.contact_mask==0) {
                    if(mode==AnalyticMode::All && n.y>=0.7f) {
                        eligible=true;
                        blocker_mask=0u;
                    } else if(mode!=AnalyticMode::Penumbra && !tptr) {
                        certified_unoccluded=true;
                    }
                } else if(mode!=AnalyticMode::Off && n.y>=0.7f) {
                    const bool contact_ok=penumbra.contact_mask==0 ||
                        soft_contact_clear(origin,balls.c,penumbra.contact_mask);
                    if(contact_ok) {
                        eligible=true;
                        blocker_mask=penumbra.blocker_mask;
                    }
                }
            } else if(mode==AnalyticMode::All && n.y>=0.7f) {
                eligible=soft_eligible_relief(stage,hit,p,geometric,n,balls.c);
            }
        }
#if !defined(ACG_COUNT_TRAVERSAL)
        else if(timber_top_cert_valid && hit.mat==Timber &&
                hit.normal.y>0.999f && geometric.y>0.999f &&
                fabsf(p.y-rail_top)<1.e-4f && !tptr) {
            timber_status=timber_top_lamp_status(p,origin,balls,stage);
        }
#else
        else if(unocc_timber>0 && timber_top_cert_valid && hit.mat==Timber &&
                hit.normal.y>0.999f && geometric.y>0.999f &&
                fabsf(p.y-rail_top)<1.e-4f && !tptr) {
            timber_status=timber_top_lamp_status(p,origin,balls,stage);
        }
#endif
        else if(ACG_UNLIKELY(unocc_cushion>0) && cushion_lamp_cert_valid && hit.mat==CushionCloth && !tptr) {
            cushion_unocc=cushion_lamp_unoccluded(p,origin,geometric,hit,balls,stage);
        }
        else if(ACG_UNLIKELY(unocc_floor>0) && floor_table_slab_cert_valid &&
                hit.mat==Floor && hit.normal.y>0.999f && geometric.y>0.999f && !tptr) {
            floor_status=floor_lamp_classify(origin,balls,stage,floor_qz_edge);
        }
        if(certified_unoccluded && unocc_area_spp>=2)
            return out+eval_unocc_area_sp(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,unocc_area_spp,analytic_area_cv);
        if(timber_status==1 && unocc_timber>0) {
            const int tim_n=timber_unocc_area_samples(unocc_timber,unocc_area_spp,p.z);
            return out+eval_unocc_area_sp(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,tim_n,analytic_area_cv);
        }
        if(ACG_UNLIKELY(timber_status==2 && unocc_timber>=3)) {
            const int scr_n=timber_screen_area_samples(unocc_timber);
            return out+eval_unocc_area_sp<FeltPass::Full,true>(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,scr_n,0);
        }
        if(ACG_UNLIKELY(cushion_unocc)) {
            const int cush_n=(unocc_cushion>=2 || unocc_area_spp>=4)?4:2;
            return out+eval_unocc_area_sp(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,cush_n,analytic_area_cv);
        }
        if(ACG_UNLIKELY(floor_status!=0)) {
            if(floor_status==1) {
                if(out_nee_scale) *out_nee_scale=0.f;
                return out;
            }
            if(floor_status==2) {
                const int flr_n=(unocc_area_spp>=4)?4:2;
                return out+eval_unocc_area_sp(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,flr_n,analytic_area_cv);
            }
            const int flr_n=(unocc_floor>=2)?((unocc_area_spp>=4)?4:2):1;
            return out+eval_floor_clipped_area_sp(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,floor_qz_edge,flr_n);
        }
        if(ACG_UNLIKELY(unocc_floor>=2 && hit.mat==Floor && hit.normal.y>0.999f && geometric.y>0.999f && !tptr))
            return out+eval_floor_penumbra_pair_sp(sp,m,view,balls,stage,rng,compete,first,out_nee_scale);
        const bool r2=first.sample!=~0u;
        float u,v;
        if(r2) {
            rng.advance_pair();
            if(area_stratify && !first.sobol && !eligible) {
                // Split base_u into 1-bit X-half + 24-bit intra-half coordinate advanced by R2 per pair k=s>>1.
                // At s=0 (1 spp) this matches baseline R2/STBN bit-for-bit; each (2k,2k+1) pair covers
                // opposite X-halves with symmetry-adaptive shift/reflection and zero 4-spp clumping.
                const uint32_t base_u=first.stbn?stbn_shift_u32(first,EmitterX):hash32(first.key^0xa4aba1c3u);
                const uint32_t base_v=first.stbn?stbn_shift_u32(first,EmitterZ):hash32(first.key^0x392fe91bu);
                const uint32_t k=first.sample>>1;
                uint32_t half=base_u>>31;
                uint32_t j23=((base_u<<1)+0xc13fa9a9u*k)>>9;
                v=float((base_v+0x91e10da5u*k)>>8)*0x1p-24f;
                if(first.sample&1u) {
                    half^=1u;
                    constexpr float kMaxU=1.f-0x1p-24f;
                    const float h_scale=.30f*(light_y-p.y);
                    const bool anti_x=fabsf(p.x+h_scale*n.x)>.58f*light_hx;
                    const bool anti_z=fabsf((p.z-light_z)+h_scale*n.z)>.53f*light_hz;
                    if(anti_x) j23=0x7fffffu-j23;
                    v=anti_z?(kMaxU-v):(v>=.5f?v-.5f:v+.5f);
                }
                u=float((half<<23)|j23)*0x1p-24f;
            } else {
                const Vec stratum=first.sobol?Vec{primary_sobol(first,EmitterX),0,primary_sobol(first,EmitterZ)}
                                             :first_light_r2(first);
                u=stratum.x; v=stratum.z;
            }
        } else {
            u=rng.next(); v=rng.next();
        }
        const Vec q={(2*u-1)*light_hx,light_y,light_z+(2*v-1)*light_hz};
        if(eligible) {
            if(analytic_stratify!=0) {
                // Two strictly unbiased antithetic z-slices (exact bijection on the 24-bit uniform grid)
                // with stratified x-residual pairing and nee_pdf_scale=2.f for exact BSDF<->Lamp MIS.
                // Note: soft_slice<true> failure depends only on (p.y, lamp, radius), independent of q.z,
                // so both calls succeed or fail identically (preserving exact MIS weight conservation).
                constexpr float kMaxU=1.f-0x1p-24f;
                const float u1=(u>=.5f)?(u-.5f):(u+.5f);
                const float v1=kMaxU-v;
                const Vec q1={(2*u1-1)*light_hx,light_y,light_z+(2*v1-1)*light_hz};
                Vec c0, c1;
                if(analytic_area_sample(p,n,sp.wo,q,m,view,balls,c0,compete,blocker_mask,2.f) &&
                   analytic_area_sample(p,n,sp.wo,q1,m,view,balls,c1,compete,blocker_mask,2.f)) {
                    if(out_nee_scale) *out_nee_scale=2.f;
                    return out+c0+c1;
                }
            } else {
                Vec contribution;
                if(analytic_area_sample(p,n,sp.wo,q,m,view,balls,contribution,compete,blocker_mask,1.f))
                    return out+contribution;
            }
        }
        const bool skip_shadow=certified_unoccluded || (timber_status==1);
#if !defined(ACG_NO_FAST_HOTPATH)
        if(skip_shadow) {
            Vec s_one=direct_sample_sp_area_vis1<FeltPass::Full>(sp,q,m,view,compete,1.f);
            if(ACG_UNLIKELY(analytic_area_cv!=0)) {
                Vec cv_cd_e{};
                float cv_F=0.f;
                if(eval_unocc_area_cv_coeff(sp,m,view,cv_cd_e,cv_F)) {
                    const float cil=eval_unocc_area_c_inv_lp(sp,q,light_area);
                    s_one=s_one+cv_cd_e*fmaf(-(1.f/pi),cil,cv_F);
                }
            }
            out=out+s_one;
        } else
            out=out+direct_sample_sp_area<FeltPass::Full>(sp,q,m,view,balls,stage,-1.f,compete,tptr,1,1.f);
#else
        const float vis=skip_shadow?1.f:-1.f;
        Vec s_one=direct_sample_typed<FeltPass::Full,true>(p,n,sp.wo,origin,q,emission(),m,view,balls,stage,
                                                           vis,compete,geometric,tptr,1,1.f);
        if(ACG_UNLIKELY(skip_shadow && analytic_area_cv!=0)) {
            Vec cv_cd_e{};
            float cv_F=0.f;
            if(eval_unocc_area_cv_coeff(sp,m,view,cv_cd_e,cv_F)) {
                const float cil=eval_unocc_area_c_inv_lp(sp,q,light_area);
                s_one=s_one+cv_cd_e*fmaf(-(1.f/pi),cil,cv_F);
            }
        }
        out=out+s_one;
#endif
    }
    return out;
}

template<FeltPass Pass=FeltPass::Full>
ACG_HD inline Vec lighting_sp(const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls &balls,int stage,
                              Rng &rng,const Hit& hit,bool analytic,float cached,bool compete,
                              FirstSample first={},const PenumbraHint& penumbra={},const TemporalShadowAccess& temporal={},
                              int indirect_nee=0,float* out_nee_scale=nullptr,int area_stratify=0,int flux_nee=0,
                              int unocc_area_spp=0,int unocc_timber=0,const FirstSample* bounce_first=nullptr,
                              int unocc_cushion=0,int analytic_area_cv=0,int unocc_floor=0) {
    // Stage 2 uses a large key over the table and a weak fill. Stage 0/1
    // retain the unmodified point-light diagnostic.
    const Vec p=sp.p, n=sp.n, wo=sp.wo, geometric=sp.geometric, origin=sp.origin;
    Vec I=stage==2?Vec{.36f,.326f,.304f}:Vec{8.05f,7.35f,6.37f};
    if(out_nee_scale) *out_nee_scale=float(area_samples);
    const AnalyticMode mode=penumbra.mode!=AnalyticMode::Off?penumbra.mode:
        (analytic?AnalyticMode::All:AnalyticMode::Off);
    if constexpr (Pass==FeltPass::Full) {
        if(indirect_nee>0 && stage==2 && first.sample==~0u &&
           mode!=AnalyticMode::All && !penumbra.certified_cell && !temporal.packed_sample) {
            return lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,cached,compete,indirect_nee,out_nee_scale,
                                            flux_nee!=0,bounce_first);
        }
    }
    const TemporalShadowAccess* const tptr=(Pass==FeltPass::Full && temporal.packed_sample && temporal.state &&
        temporal.state->active && stage==2 && hit.mat==Felt && hit.normal.y==1 &&
        geometric.x==0 && geometric.y==1 && geometric.z==0 && fabsf(p.y)<=.25f*eps) ? &temporal : nullptr;
    Vec out{};
    if constexpr (Pass!=FeltPass::Basis) {
        bool eval_pt=true;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
        if(stage==2 && cached<0.f && !tptr && occluded_by_lamp_fast(origin,point_light_position))
            eval_pt=false;
#endif
        if constexpr(Pass==FeltPass::Full) {
            if(eval_pt && ACG_UNLIKELY(unocc_floor>0) && stage==2 && floor_point_light_valid &&
               hit.mat==Floor && hit.normal.y>0.999f && geometric.y>0.999f &&
               cached<0.f && !tptr && floor_point_light_umbra(origin))
                eval_pt=false;
        }
        if(eval_pt)
#if !defined(ACG_NO_FAST_HOTPATH)
            out=direct_sample_sp_pt<Pass>(sp,point_light_position,I,m,view,balls,stage,cached,tptr,0);
#else
            out=direct_sample_typed<Pass,false>(p,n,wo,origin,point_light_position,I,m,view,balls,stage,
                                                cached,false,geometric,tptr,0);
#endif
    }
    if(stage==2 && p.y<light_y) {
        bool eligible=false;
        bool certified_unoccluded=false;
        int timber_status=0;
        uint32_t blocker_mask=0xffffu;
        if constexpr (Pass==FeltPass::Full) {
            if(hit.mat==Felt && hit.normal.y==1 &&
               geometric.x==0 && geometric.y==1 && geometric.z==0 &&
               fabsf(p.y)<=.25f*eps) {
                const bool in_cell=penumbra.certified_cell &&
                    p.x>=penumbra.rx0 && p.x<=penumbra.rx1 &&
                    p.z>=penumbra.rz0 && p.z<=penumbra.rz1;
                if(in_cell) {
                    if(penumbra.blocker_mask==0 && penumbra.contact_mask==0) {
                        if(mode==AnalyticMode::All && n.y>=0.7f) {
                            eligible=true;
                            blocker_mask=0u;
                        } else if(mode!=AnalyticMode::Penumbra && !tptr) {
                            // Certified unoccluded felt cell: exact vis=1.f for both default Off and Hybrid modes.
                            certified_unoccluded=true;
                        }
                        // AnalyticMode::Penumbra leaves unoccluded cells on standard shadow rays.
                    } else if(mode!=AnalyticMode::Off && n.y>=0.7f) {
                        const bool contact_ok=penumbra.contact_mask==0 ||
                            soft_contact_clear(origin,balls.c,penumbra.contact_mask);
                        if(contact_ok) {
                            eligible=true;
                            blocker_mask=penumbra.blocker_mask;
                        }
                    }
                } else if(mode==AnalyticMode::All && n.y>=0.7f) {
                    eligible=soft_eligible_relief(stage,hit,p,geometric,n,balls.c);
                }
            }
            else if(ACG_UNLIKELY(unocc_timber>0) && timber_top_cert_valid && hit.mat==Timber &&
                    hit.normal.y>0.999f && geometric.y>0.999f &&
                    fabsf(p.y-rail_top)<1.e-4f && !tptr) {
                timber_status=timber_top_lamp_status(p,origin,balls,stage);
            }
            else if(ACG_UNLIKELY(unocc_cushion>0) && cushion_lamp_cert_valid && hit.mat==CushionCloth && !tptr) {
                if(cushion_lamp_unoccluded(p,origin,geometric,hit,balls,stage)) {
                    const int cush_n=(unocc_cushion>=2 || unocc_area_spp>=4)?4:2;
                    return out+eval_unocc_area_sp<Pass>(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,cush_n,analytic_area_cv);
                }
            }
            else if(ACG_UNLIKELY(unocc_floor>0) && floor_table_slab_cert_valid &&
                    hit.mat==Floor && hit.normal.y>0.999f && geometric.y>0.999f && !tptr) {
                float flr_qz=0.f;
                const int flr_st=floor_lamp_classify(origin,balls,stage,flr_qz);
                if(flr_st==1) {
                    if(out_nee_scale) *out_nee_scale=0.f;
                    return out;
                }
                if(flr_st==2) {
                    const int flr_n=(unocc_area_spp>=4)?4:2;
                    return out+eval_unocc_area_sp<Pass>(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,flr_n,analytic_area_cv);
                }
                if(flr_st==3) {
                    const int flr_n=(unocc_floor>=2 && unocc_area_spp>=4)?4:2;
                    return out+eval_floor_clipped_area_sp<Pass>(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,flr_qz,flr_n);
                }
            }
            if(ACG_UNLIKELY(certified_unoccluded && (unocc_area_spp>=4 || (analytic_area_cv!=0 && unocc_area_spp>=2))))
                return out+eval_unocc_area_sp<Pass>(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,unocc_area_spp,analytic_area_cv);
            if(ACG_UNLIKELY(timber_status==1 && unocc_timber>0)) {
                const int tim_n=timber_unocc_area_samples(unocc_timber,unocc_area_spp,p.z);
                return out+eval_unocc_area_sp<Pass>(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,tim_n,analytic_area_cv);
            }
            if(ACG_UNLIKELY(timber_status==2 && unocc_timber>=3)) {
                const int scr_n=timber_screen_area_samples(unocc_timber);
                return out+eval_unocc_area_sp<Pass,true>(sp,m,view,balls,stage,rng,compete,first,out_nee_scale,scr_n,0);
            }
        }
        const bool r2=first.sample!=~0u;
        const bool use_bounce_r2=!r2 && ACG_UNLIKELY(bounce_first!=nullptr && bounce_first->stbn!=0 && bounce_first->sample!=~0u);
        const Vec stratum=first.sobol?Vec{primary_sobol(first,EmitterX),0,primary_sobol(first,EmitterZ)}:
            (r2?first_light_r2(first):(use_bounce_r2?bounce_light_r2(*bounce_first):Vec{}));
#ifdef ACG_STRATIFY_LIGHT_2D
        // Randomly pair the X and Z strata; a fixed diagonal would leave half
        // of the emitter unsampled. The marginal light PDF is unchanged.
        static_assert(area_samples==2,"two strata per axis");
        const int flip=int(hash32(rng.s ^ 0x640f32d1u)>>31);
#endif
        const bool strat_pair=(area_samples==2 && ACG_UNLIKELY(area_stratify!=0) && !eligible);
        bool anti_x=false, anti_z=false;
        float pair_jx=0.f, pair_v=0.f;
        if(ACG_UNLIKELY(strat_pair)) {
            const float h_scale=.30f*(light_y-p.y);
            anti_x=fabsf(p.x+h_scale*n.x)>.58f*light_hx;
            anti_z=fabsf((p.z-light_z)+h_scale*n.z)>.53f*light_hz;
        }
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
        if constexpr(Pass==FeltPass::Full && area_samples==2) {
            if(!eligible && (certified_unoccluded || timber_status==1)) {
                float qx[2], qz[2];
                for(int i=0;i<2;++i) {
                    float jx,v;
                    if(r2 || use_bounce_r2) {
                        rng.advance_pair();
                        jx=stratum.x;
                        v=stratum.z;
                        if(i!=0) {
                            if(ACG_UNLIKELY(strat_pair)) {
                                constexpr float kMaxU=1.f-0x1p-24f;
                                if(anti_x) jx=kMaxU-jx;
                                v=anti_z?(kMaxU-v):(v>=.5f?v-.5f:v+.5f);
                            } else {
                                v+=.5f;
                                if(v>=1.f) v-=1.f;
                            }
                        }
                    } else if(ACG_UNLIKELY(strat_pair)) {
                        if(i==0) {
                            pair_jx=rng.next();
                            pair_v=rng.next();
                            jx=pair_jx;
                            v=pair_v;
                        } else {
                            rng.advance_pair();
                            constexpr float kMaxU=1.f-0x1p-24f;
                            jx=anti_x?(kMaxU-pair_jx):pair_jx;
                            v=anti_z?(kMaxU-pair_v):(pair_v>=.5f?pair_v-.5f:pair_v+.5f);
                        }
                    } else {
                        jx=rng.next();
                        v=rng.next();
                    }
#ifdef ACG_STRATIFY_LIGHT_2D
                    if(!r2 && !use_bounce_r2 && !strat_pair) v=((i^flip)+v)*.5f;
#endif
                    const float u=ACG_UNLIKELY(strat_pair)?lo((i+jx)/area_samples,1.f-0x1p-24f):(i+jx)/area_samples;
                    qx[i]=(2*u-1)*light_hx;
                    qz[i]=light_z+(2*v-1)*light_hz;
                }
                Vec c0, c1;
                constexpr float area_over_samples=light_area/float(area_samples);
                if(ACG_UNLIKELY(analytic_area_cv!=0)) {
                    Vec cv_cd_e{};
                    float cv_F=0.f;
                    const bool use_cv=eval_unocc_area_cv_coeff(sp,m,view,cv_cd_e,cv_F);
                    if(use_cv) {
                        float sum_cil=0.f;
                        Vec s_sum{};
                        if(direct_sample_sp_area_vis1_pair2<true>(sp,vld1_f32(qx),vld1_f32(qz),m,view,compete,area_over_samples,c0,c1,&sum_cil)) {
                            s_sum=c0+c1;
                        } else {
                            const Vec q0={qx[0],light_y,qz[0]}, q1={qx[1],light_y,qz[1]};
                            s_sum=direct_sample_sp_area_vis1<Pass>(sp,q0,m,view,compete)+
                                  direct_sample_sp_area_vis1<Pass>(sp,q1,m,view,compete);
                            sum_cil=eval_unocc_area_c_inv_lp(sp,q0,area_over_samples)+
                                    eval_unocc_area_c_inv_lp(sp,q1,area_over_samples);
                        }
                        return out+(s_sum+cv_cd_e*fmaf(-(1.f/pi),sum_cil,cv_F));
                    }
                }
                if(direct_sample_sp_area_vis1_pair2<false>(sp,vld1_f32(qx),vld1_f32(qz),m,view,compete,area_over_samples,c0,c1))
                    return (out+c0)+c1;
                out=out+direct_sample_sp_area_vis1<Pass>(sp,{qx[0],light_y,qz[0]},m,view,compete);
                return out+direct_sample_sp_area_vis1<Pass>(sp,{qx[1],light_y,qz[1]},m,view,compete);
            }
        }
#endif
        bool loop_cv=false;
        Vec loop_cv_cd_e{};
        float loop_cv_F=0.f, loop_cv_cil=0.f;
        if constexpr(Pass==FeltPass::Full) {
            if(ACG_UNLIKELY(analytic_area_cv!=0) && !eligible && (certified_unoccluded || timber_status==1))
                loop_cv=eval_unocc_area_cv_coeff(sp,m,view,loop_cv_cd_e,loop_cv_F);
        }
        for(int i=0;i<area_samples;++i) {
            float jx,v;
            if(r2 || use_bounce_r2) {
                rng.advance_pair();
                // The stratum is in [0, 1). Only the second sample can wrap.
                jx=stratum.x;
                v=stratum.z;
                if(i!=0) {
                    if(ACG_UNLIKELY(strat_pair)) {
                        constexpr float kMaxU=1.f-0x1p-24f;
                        if(anti_x) jx=kMaxU-jx;
                        v=anti_z?(kMaxU-v):(v>=.5f?v-.5f:v+.5f);
                    } else {
                        if(eligible) {
                            jx+=.5f;
                            if(jx>=1.f) jx-=1.f;
                        }
                        v+=.5f;
                        if(v>=1.f) v-=1.f;
                    }
                }
            } else if(ACG_UNLIKELY(strat_pair)) {
                if(i==0) {
                    pair_jx=rng.next();
                    pair_v=rng.next();
                    jx=pair_jx;
                    v=pair_v;
                } else {
                    rng.advance_pair();
                    constexpr float kMaxU=1.f-0x1p-24f;
                    jx=anti_x?(kMaxU-pair_jx):pair_jx;
                    v=anti_z?(kMaxU-pair_v):(pair_v>=.5f?pair_v-.5f:pair_v+.5f);
                }
            } else {
                jx=rng.next();
                v=rng.next();
            }
#ifdef ACG_STRATIFY_LIGHT_2D
            if(!eligible && !r2 && !use_bounce_r2 && !strat_pair) v=((i^flip)+v)*.5f;
#endif
            const float u=eligible?jx:(ACG_UNLIKELY(strat_pair)?lo((i+jx)/area_samples,1.f-0x1p-24f):(i+jx)/area_samples);
            Vec q={(2*u-1)*light_hx,light_y,light_z+(2*v-1)*light_hz};
            Vec contribution;
            if(eligible && analytic_area_sample(p,n,wo,q,m,view,balls,contribution,compete,blocker_mask)) {
                out=out+contribution;
                continue;
            }
            // Only the certified felt passes, certified unoccluded cells, or certified flat Timber tops may reuse full lamp visibility.
            const float vis=(Pass!=FeltPass::Full || certified_unoccluded || (timber_status==1))?1.f:-1.f;
#if !defined(ACG_NO_FAST_HOTPATH)
            if(vis==1.f)
                out=out+direct_sample_sp_area_vis1<Pass>(sp,q,m,view,compete);
            else
                out=out+direct_sample_sp_area<Pass>(sp,q,m,view,balls,stage,vis,compete,tptr,1+i);
#else
            out=out+direct_sample_typed<Pass,true>(p,n,wo,origin,q,emission(),m,view,balls,stage,
                                                   vis,compete,geometric,tptr,1+i);
#endif
            if constexpr(Pass==FeltPass::Full) {
                if(ACG_UNLIKELY(loop_cv))
                    loop_cv_cil+=eval_unocc_area_c_inv_lp(sp,q,light_area/float(area_samples));
            }
        }
        if constexpr(Pass==FeltPass::Full) {
            if(ACG_UNLIKELY(loop_cv))
                out=out+loop_cv_cd_e*fmaf(-(1.f/pi),loop_cv_cil,loop_cv_F);
        }
    }
    return out;
}

template<FeltPass Pass=FeltPass::Full>
ACG_HD inline Vec lighting(Vec p,Vec n,Vec wo,const Material& m,const BrdfView& view,const Balls &balls,int stage,
                           Rng &rng,const Hit& hit,Vec geometric,Vec origin,bool analytic,float cached,bool compete,
                           FirstSample first={},const PenumbraHint& penumbra={},const TemporalShadowAccess& temporal={},
                           int indirect_nee=0,float* out_nee_scale=nullptr,int primary_nee=0,
                           int area_stratify=0,int flux_nee=0,int unocc_area_spp=0,int unocc_timber=0,
                           int analytic_stratify=0,int unocc_cushion=0,int analytic_area_cv=0,int unocc_floor=0) {
    const ShadePoint sp{p,n,wo,geometric,origin};
    if constexpr (Pass==FeltPass::Full) {
        if(primary_nee>0 && stage==2)
            return lighting_primary_nee_sp(sp,m,view,balls,stage,rng,hit,analytic,cached,compete,
                                           first,penumbra,temporal,out_nee_scale,primary_nee,area_stratify,flux_nee,
                                           unocc_area_spp,unocc_timber,analytic_stratify,unocc_cushion,analytic_area_cv,unocc_floor);
    }
    return lighting_sp<Pass>(sp,m,view,balls,stage,rng,hit,analytic,cached,compete,
                             first,penumbra,temporal,indirect_nee,out_nee_scale,area_stratify,flux_nee,
                             unocc_area_spp,unocc_timber,nullptr,unocc_cushion,analytic_area_cv,unocc_floor);
}

// Deterministic surface/cell classification used by rr_mode=5 to skip depth-0 RR on non-unoccluded Felt.
ACG_HD ACG_ALWAYS_INLINE bool felt_is_unocc_d0(const Hit& hit,Vec p,Vec geometric,const PenumbraHint& penumbra) {
    return hit.mat==Felt && hit.normal.y==1.f &&
           geometric.x==0.f && geometric.y==1.f && geometric.z==0.f &&
           fabsf(p.y)<=.25f*eps &&
           penumbra.certified_cell &&
           penumbra.blocker_mask==0u && penumbra.contact_mask==0u &&
           p.x>=penumbra.rx0 && p.x<=penumbra.rx1 &&
           p.z>=penumbra.rz0 && p.z<=penumbra.rz1;
}

// Strictly unbiased depth-0 pre-sample RR survival probability (0-ULP identical to legacy for rr_mode <= 5 & edge_wake_mask == 0).
ACG_HD ACG_ALWAYS_INLINE bool rr_should_skip_d0(uint8_t rr_mode,bool primary_ball,Surface mat,bool unocc_felt,uint8_t edge_wake_mask=0u) {
    if(rr_mode>=1 && primary_ball) return true;
    if(ACG_UNLIKELY(rr_mode>=4 && mat==Felt && !unocc_felt)) return true;
    if(ACG_UNLIKELY(mat==Felt && edge_wake_mask!=0u)) return true;
    if(ACG_UNLIKELY(rr_mode>=6 && mat==Floor)) return true;
    return false;
}

ACG_HD ACG_ALWAYS_INLINE float rr_survival_d0(uint8_t rr_mode,float refl,Surface mat,bool unocc_felt) {
    if(ACG_UNLIKELY(rr_mode>=3)) {
        if(rr_mode==3) return clamp(sqrtf(hi(refl,0.f)),.35f,.95f);
        const float sr=sqrtf(hi(refl,0.f));
        if(rr_mode==4) {
            if(mat==Felt || mat==CushionCloth) return clamp(sr,.45f,.95f);
            if(mat==Timber) return clamp(.85f*sr,.30f,.95f);
            return clamp(refl,.12f,.95f);
        }
        if(rr_mode>=6) {
            if(mat==Felt || mat==CushionCloth) return clamp(sr,.45f,.95f);
            if(mat==Timber) return clamp(.85f*sr,.30f,.95f);
            return clamp(sr,.35f,.95f);
        }
        // rr_mode == 5: HQ selective d0-Felt/penumbra
        if(mat==Felt && unocc_felt) return clamp(sr,.55f,.95f);
        return clamp(sr,.35f,.95f);
    }
    return clamp(refl,.08f,.95f);
}

// Strictly unbiased depth-1/2 pre-sample RR survival probability (0-ULP identical to legacy for rr_mode <= 5).
ACG_HD ACG_ALWAYS_INLINE float rr_survival_bounce(uint8_t rr_mode,int depth,float raw_q,bool primary_ball=false) {
    if(ACG_UNLIKELY(rr_mode>=3)) {
        if(rr_mode==3) return (depth<=1)?clamp(sqrtf(hi(raw_q,0.f)),.35f,.95f):clamp(raw_q,.08f,.95f);
        const float sq=sqrtf(hi(raw_q,0.f));
        if(rr_mode==4 || rr_mode>=6) {
            if(depth<=1) return clamp(sq,.28f,.95f);
            return primary_ball ? clamp(sq,.25f,.95f) : clamp(raw_q,(rr_mode>=6)?.15f:.08f,.95f);
        }
        // rr_mode == 5
        if(depth<=1) return clamp(sq,.40f,.95f);
        return primary_ball ? clamp(sq,.30f,.95f) : clamp(.75f*sq,.18f,.95f);
    }
    return clamp(raw_q,.08f,.95f);
}

// Depth>=3 tail RR policy: mode 3 skips delta RR indefinitely; mode 4 skips delta RR at depth==3
// then enables unbiased RR at depth>=4 with floor 0.25; mode 5 defers delta RR to depth>=5 with floor 0.30.
ACG_HD ACG_ALWAYS_INLINE bool rr_depth3_eval(int8_t glass_split,int depth,bool delta,
                                             float beta_eta,float& out_q) {
    if(depth<3) return false;
    if(delta) {
        if(glass_split==3) return false;
        if(glass_split==4) {
            if(depth<4) return false;
            out_q=clamp(beta_eta,.25f,.95f);
            return true;
        }
        if(glass_split>=5) {
            if(depth<5) return false;
            out_q=clamp(beta_eta,.30f,.95f);
            return true;
        }
    }
    out_q=clamp(beta_eta,.08f,.95f);
    return true;
}
#include "indirect_cv.h"
struct GlassInterface {
    float eta, incident_cosine, transmitted_cosine, reflectance;
};

ACG_HD inline GlassInterface glass_interface(Vec d,Vec n,bool entering,float ior) {
    const float eta=entering?1/ior:ior,ci=clamp(-dot(d,n),0,1);
    float ct2=1-eta*eta*(1-ci*ci),ct=sqrtf(hi(0,ct2)),R=1;
    if(ct2>0) {
        float rs=(eta*ci-ct)/(eta*ci+ct),rp=(ci-eta*ct)/(ci+eta*ct); R=.5f*(rs*rs+rp*rp);
    }
    return {eta,ci,ct,R};
}

ACG_HD inline Vec glass_transmission_direction(Vec d,Vec n,GlassInterface optics) {
    return unit(d*optics.eta+n*(optics.eta*optics.incident_cosine-optics.transmitted_cosine));
}

ACG_HD ACG_CPU_NOINLINE inline bool glass_bounce(Vec d,Vec n,bool entering,float ior,float choice,Vec &dir,float &weight) {
    const GlassInterface optics=glass_interface(d,n,entering,ior);
    if(choice<optics.reflectance) {
        dir=unit(d+n*(2*optics.incident_cosine));
        weight=1;
        return false;
    }
    dir=glass_transmission_direction(d,n,optics);
    weight=optics.eta*optics.eta;
    return true;
}
#if !defined(ACG_NO_FAST_HOTPATH)
#if !defined(__CUDACC__) && !defined(__CUDA__)
static constexpr PenumbraHint k_secondary_penumbra[4]={
    {AnalyticMode::Off},{AnalyticMode::All},{AnalyticMode::Penumbra},{AnalyticMode::Hybrid}
};
static constexpr TemporalShadowAccess k_empty_temporal{};
#endif

ACG_HD ACG_NOINLINE inline Vec lighting_sp_bounce_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,
    int stage,Rng& rng,const Hit& hit,bool analytic,bool continue_path,
    const FirstSample* emitter_first,AnalyticMode penumbra_mode,
    const PathControl& control,float* out_nee_scale,const FirstSample* bounce_fs) {
#if !defined(__CUDACC__) && !defined(__CUDA__)
    const PenumbraHint& secondary_penumbra=k_secondary_penumbra[static_cast<int>(penumbra_mode)&3];
    const TemporalShadowAccess& empty_temporal=k_empty_temporal;
#else
    const PenumbraHint secondary_penumbra{penumbra_mode};
    const TemporalShadowAccess empty_temporal{};
#endif
    return lighting_sp(sp,m,view,balls,stage,rng,hit,
                       analytic,-1.f,continue_path,
                       emitter_first?*emitter_first:FirstSample{},
                       secondary_penumbra,empty_temporal,
                       control.indirect_nee,out_nee_scale,
                       control.area_stratify,control.flux_nee,
                       0,0,bounce_fs);
}

// Single-source secondary-bounce lighting dispatch: split realtime kernels (FixedStage == 2)
// outline fallback lighting to keep P2_Hot at 0/0 spills on sm_90, while monolithic kernels
// (FixedStage == -1) inline lighting_sp directly to avoid per-bounce ABI call overhead.
template<int FixedStage>
ACG_HD ACG_ALWAYS_INLINE Vec lighting_sp_bounce_dispatch(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,
    int stage,Rng& rng,const Hit& hit,bool analytic,bool continue_path,
    const FirstSample* emitter_first,AnalyticMode penumbra_mode,
    const PathControl& control,float* out_nee_scale,const FirstSample* bounce_fs) {
    if constexpr (FixedStage == 2) {
        return lighting_sp_bounce_cold(sp,m,view,balls,stage,rng,hit,
                                       analytic,continue_path,
                                       emitter_first,penumbra_mode,control,out_nee_scale,bounce_fs);
    } else {
        const PenumbraHint secondary_penumbra{penumbra_mode};
        const TemporalShadowAccess empty_temporal{};
        return lighting_sp(sp,m,view,balls,stage,rng,hit,
                           analytic,-1.f,continue_path,
                           emitter_first?*emitter_first:FirstSample{},
                           secondary_penumbra,empty_temporal,
                           control.indirect_nee,out_nee_scale,
                           control.area_stratify,control.flux_nee,
                           0,0,bounce_fs);
    }
}
#endif

#ifndef ACG_NO_REFRACTION
// Cold continuation for deterministic Fresnel reflection split on stage-2 glass balls
// (depth==0 air->glass entry and optionally depth==1 glass->air exit).
// Kept out-of-line so non-glass pixels in trace_felt_pass pay zero register spill.
ACG_HD ACG_NOINLINE inline Vec trace_glass_reflection_branch(
    Ray ray,Vec beta,float eta_scale,int start_depth,int max_hits,int init_medium,
    const Balls &balls,float t,Rng rng,
    bool analytic,float half_pixel,AnalyticMode penumbra_mode,
    const PathControl& control) {
    constexpr int stage=2;
    Vec out={},prev={};
    float prev_pdf=0,prev_area_scale=float(area_samples);
    bool delta=true;
    int medium=init_medium;
    const SecondaryCausticView sec=active_sec_caustic();
    uint8_t caustic_state=0u; // 0=idle, 1=left flat Felt, 2=single-glass refract from Felt, 3=conductor bounce from Felt
#if defined(ACG_NO_FAST_HOTPATH)
    const PenumbraHint secondary_penumbra{penumbra_mode};
    const TemporalShadowAccess empty_temporal{};
#else
    const bool direct_indirect_nee_ok=(control.indirect_nee>0 &&
        penumbra_mode!=AnalyticMode::All && !(penumbra_mode==AnalyticMode::Off && analytic));
#endif
    for(int depth=start_depth;depth<max_hits;++depth) {
        Hit hit; float t0=eps;
        for(;;) {
#if defined(ACG_GLASS_EXIT)
            if(medium>=0 && intersect_glass_exit(ray,balls,medium,hit)) break;
#endif
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
            if(stage==2) {
                if(!intersect_bounce_stage2(ray,balls,t0,hit)) return out;
            } else
#endif
            if(!intersect_with_inverse<true>(ray,invdir(ray.d),balls,stage,t0,far_t,hit)) return out;
            if(hit.mat!=Grille || rng.next()<coverage(ray.o+ray.d*hit.t)) break;
            t0=hit.t+eps;
        }
        const Vec p=ray.o+ray.d*hit.t,wo=-ray.d;
        const float normal_cosine=dot(wo,hit.normal);
        const bool front=normal_cosine>0;
        const Vec geometric=front?hit.normal:-hit.normal;
        if constexpr (glass_core_light_enabled) {
            Vec core_rad;
            if(glass_core_luminous_hit(ray,balls,stage,medium,hit.t,beta,core_rad))
                return out+core_rad;
        }
        if(medium>=0) beta=beta*glass_attenuation(medium,hit.t);
        if(hit.mat==Lamp) {
            const bool suppress_c=(control.caustic_suppress!=0) &&
                ((delta && caustic_state==2u) || (caustic_state==3u));
            if(front && !suppress_c) {
                float w=1;
                if(!delta) {
                    Vec d=p-prev; float d2=dot(d,d),lp=d2*sqrtf(d2)/(light_area*d.y);
                    w=power_weight(prev_pdf,prev_area_scale*lp);
                }
                out=out+beta*emission()*w;
            }
            break;
        }
        if constexpr (phys_edge_lights_enabled) {
            if(hit.mat==EdgeLamp) {
                const bool suppress_c=(control.caustic_suppress!=0) &&
                    ((delta && caustic_state==2u) || (caustic_state==3u));
                if(front && !suppress_c) {
                    const float w=delta?1.f:edge_lamp_bsdf_mis_weight(prev,p,hit.normal,normal_cosine,hit.id,prev_pdf,depth,control);
                    out=out+beta*edge_lamp_radiance()*w;
                }
                break;
            }
        }
        Vec wi,next_origin;
        if(hit.mat==Ball && is_glass_ball(hit.id)) {
#ifdef ACG_SKIP_TERMINAL_GLASS
            if(depth+1==max_hits) break;
#endif
            float w;
            const float ior=glass_ior(hit.id);
            const bool transmit=glass_bounce(ray.d,geometric,front,ior,rng.next(),wi,w);
            if(transmit) {
                medium=front?hit.id:-1;
                beta=beta*w;
                eta_scale/=w;
            }
            if(caustic_state==1u) caustic_state=(front && (medium>=0 || (sec.secondary_mode>=3 && sec.map_rgb!=nullptr)))?2u:0u;
            else if(caustic_state==2u && front) caustic_state=0u;
            else if(caustic_state==3u) caustic_state=0u;
            delta=true;
            next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
        } else {
            const float footprint=half_pixel/hi(.20f,fabsf(normal_cosine));
            const float ball_footprint=hit.mat==Ball?lo(.30f,footprint/radius):0.f;
            Material m;
            Vec n;
#if !defined(ACG_NO_FAST_HOTPATH)
            if(hit.mat==Ceiling && 965.f*footprint>=pi) {
                m=varnish(Vec{.67f,.65f,.594f}*.99f,.83f);
                n=geometric;
            } else if(hit.mat==Wall && p.y>.142f && 1245.f*footprint>=pi) {
                m=varnish(Vec{.32f,.364f,.351f}*.99f,.74f);
                n=geometric;
            }
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(__CUDA_ARCH__)
            else if(hit.mat==Felt && hit.normal.x==0.f && hit.normal.y==1.f && hit.normal.z==0.f &&
                    fabsf(p.x)<=16.f && fabsf(p.y)<=16.f && fabsf(p.z)<=16.f) {
                const FeltSlateEval fe=eval_felt_slate(p,footprint);
                m={felt_slate_diffuse(fe.tone),felt_slate_f0(),fe.rough,{fe.gx,0.f,fe.gz}};
                n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
            }
#endif
            else {
                m=material(hit,p,balls,t,stage,footprint,ball_footprint);
                n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
            }
#else
            m=material(hit,p,balls,t,stage,footprint,ball_footprint);
            n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
#endif
            const bool is_flat_felt=(hit.mat==Felt && front && hit.normal.y==1.f && fabsf(p.y)<4.f*eps);
            if(ACG_UNLIKELY(sec.secondary_mode>=1 && sec.map_rgb!=nullptr && is_flat_felt)) {
                const Vec E_c=sample_felt_caustic_map_irrad(sec.map_rgb,p);
                out=out+beta*(E_c*m.diffuse*(grey(1.f)-m.f0)*(1.f/pi));
            }
            const bool suppress_cond=(sec.secondary_mode>=2 && sec.map_rgb!=nullptr && control.caustic_suppress!=0 &&
                caustic_state==1u && hit.mat==Ball && peak(m.diffuse)==0.f);
            const bool continue_path=depth+1<max_hits;
            next_origin=p+geometric*eps;
            const BrdfView view=prepare_brdf_view(m,n,wo);
            float next_area_scale=float(area_samples);
            const ShadePoint sp{p,n,wo,geometric,next_origin};
            if(ACG_UNLIKELY(suppress_cond)) {
                constexpr Vec I_pt={.36f,.326f,.304f};
#if !defined(ACG_NO_FAST_HOTPATH)
                out=out+beta*direct_sample_sp_pt_cold(sp,point_light_position,I_pt,m,view,balls,stage,-1.f);
#else
                out=out+beta*direct_sample_typed<FeltPass::Full,false>(p,n,wo,next_origin,point_light_position,I_pt,m,view,balls,stage,-1.f,false,geometric);
#endif
            } else {
#if !defined(ACG_NO_FAST_HOTPATH)
                if(direct_indirect_nee_ok) {
                    out=out+beta*lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,-1.f,continue_path,
                                                          control.indirect_nee,&next_area_scale,
                                                          control.flux_nee!=0,nullptr);
                } else {
                    out=out+beta*lighting_sp_bounce_cold(sp,m,view,balls,stage,rng,hit,
                                                         analytic,continue_path,
                                                         nullptr,penumbra_mode,control,&next_area_scale,nullptr);
                }
#else
                out=out+beta*lighting_sp(sp,m,view,balls,stage,rng,hit,
                                         analytic,-1.f,continue_path,FirstSample{},
                                         secondary_penumbra,empty_temporal,
                                         control.indirect_nee,&next_area_scale,
                                         control.area_stratify,control.flux_nee);
#endif
                if constexpr (phys_edge_lights_enabled) {
                    if(stage==2)
                        out=out+beta*edge_lamp_direct_bounce_sp_cold(sp,m,view,balls,stage,rng,continue_path,
                                                                     control.floor_led_umbra!=0,control.edge_bounce_pn!=0u);
                } else if constexpr (edge_light_gain > 0.f) {
                    if(stage==2)
                        out=out+beta*edge_light_direct_diffuse(p,n,wo,geometric,m,balls,stage,rng);
                }
            }
            if constexpr (glass_core_light_enabled) {
                if(stage==2)
                    out=out+beta*glass_core_point_direct_diffuse(p,n,wo,geometric,m,balls,stage,hit.mat==Ball?hit.id:-1);
            }
            caustic_state=suppress_cond?3u:((sec.secondary_mode>=1 && is_flat_felt)?1u:0u);
            if(!continue_path) break;
            if(control.rr_start<3 && depth>=control.rr_start && depth<3 && medium<0) {
                if(!(depth==1 && control.rr_mode>=1)) {
                    const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
                    const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
                    const float raw_q=peak(beta)*refl*eta_scale;
                    const float q=rr_survival_bounce(control.rr_mode,depth,raw_q,true);
                    if(rng.next()>=q) break;
                    beta=beta*(1.f/q);
                }
            }
            wi=sample_direction(n,wo,m.rough,view.specular_probability,rng,FirstSample{});
            const float c=dot(n,wi);
            if(c<=0 || dot(wi,geometric)<=0) break;
#ifndef ACG_NO_FAST_HOTPATH
            const BrdfEval ev=brdf_eval<true>(m,n,wo,wi,c,view);
            Vec f=ev.f; prev_pdf=ev.pdf; if(prev_pdf<=0) break;
#else
            Vec f=brdf(m,n,wo,wi,c,view,prev_pdf); if(prev_pdf<=0) break;
#endif
            beta=beta*f*(c/prev_pdf); prev=p; prev_area_scale=next_area_scale; delta=false;
        }
        {
            float q=0.f;
            if(rr_depth3_eval(control.glass_split,depth,delta,peak(beta)*eta_scale,q)) {
                if(rng.next()>=q) break;
                beta=beta*(1.f/q);
            }
        }
        ray={next_origin,wi};
    }
    return out;
}
#endif
#ifndef ACG_MAX_HITS
#define ACG_MAX_HITS 14
#endif

#if !defined(ACG_NO_FAST_HOTPATH)

ACG_HD ACG_CPU_NOINLINE inline bool trace_bounce_glass_step(
    Ray ray,Vec p,Vec geometric,bool front,int hit_id,int depth,int& max_hits,
    bool primary_felt,FirstSample first,Rng& rng,
    Vec& beta,float& eta_scale,int& medium,Vec& wi,Vec& next_origin) {
    (void)primary_felt; (void)max_hits; (void)first; (void)beta; (void)eta_scale;
#if defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION)
    const bool extend_from_felt=depth==1 && primary_felt && front;
#endif
#ifdef ACG_SKIP_TERMINAL_GLASS
    if(depth+1==max_hits
#if defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION)
       && !extend_from_felt
#endif
    ) {
#ifdef ACG_NO_REFRACTION
        if(depth>=3) rng.advance();
#else
        if(depth>=3) rng.advance_pair();
        else rng.advance();
#endif
        return false;
    }
#endif
#ifdef ACG_NO_REFRACTION
    (void)hit_id; (void)front; (void)depth; (void)rng; (void)medium;
    wi=ray.d-geometric*(2*dot(ray.d,geometric));
#else
    float w;
    const float ior=glass_ior(hit_id);
    bool transmit;
#if defined(ACG_FELT_GLASS_HITS) && defined(ACG_FELT_GLASS_TRANSMISSION)
    if(extend_from_felt) {
        rng.advance();
        const GlassInterface optics=glass_interface(ray.d,geometric,true,ior);
        const float probability=1.f-optics.reflectance;
        if(probability<=0.f) return false;
        wi=glass_transmission_direction(ray.d,geometric,optics);
        w=optics.eta*optics.eta;
        beta=beta*probability;
        transmit=true;
    } else
#endif
    {
        float choice;
        if((first.sobol || (first.stbn && first.sample!=~0u)) && depth==1 && medium==hit_id) {
            rng.advance();
            choice=primary_sobol(first,DirectionU);
        } else choice=rng.next();
        transmit=glass_bounce(ray.d,geometric,front,ior,choice,wi,w);
    }
    if(transmit) {
#ifdef ACG_FELT_GLASS_HITS
        if(extend_from_felt) max_hits=ACG_FELT_GLASS_HITS;
#endif
        medium=front?hit_id:-1;
        beta=beta*w;
        eta_scale/=w;
    }
#endif
    next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
    return true;
}

template<int FixedStage=-1,bool HasGlassFirst=false>
ACG_HD ACG_ALWAYS_INLINE Vec trace_bounce_loop(
    Ray ray,Vec out,Vec beta,Vec prev,float prev_pdf,float prev_area_scale,float eta_scale,
    int medium,int max_hits,bool delta,bool primary_felt,const FirstSample& first,
    const Balls &balls,int requested_stage,float t,Rng &rng,bool analytic,float half_pixel,
    AnalyticMode penumbra_mode,const PathControl& control,bool primary_ball=false,int start_depth=1,
    Vec* out_direct=nullptr) {
    const int stage=FixedStage<0?requested_stage:FixedStage;
    const bool direct_indirect_nee_ok=(control.indirect_nee>0 && stage==2 &&
        penumbra_mode!=AnalyticMode::All && !(penumbra_mode==AnalyticMode::Off && analytic));
    const SecondaryCausticView sec=active_sec_caustic();
    uint8_t caustic_state=primary_felt?(delta?2u:1u):0u;
    for(int depth=start_depth;depth<max_hits;++depth) {
        Hit hit; float t0=eps;
        for(;;) {
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
            if(medium>=0 && intersect_glass_exit(ray,balls,medium,hit)) break;
#endif
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
            if(stage==2) {
                if(!intersect_bounce_stage2(ray,balls,t0,hit)) return out;
            } else
#endif
            if(!intersect_with_inverse<true>(ray,invdir(ray.d),balls,stage,t0,far_t,hit)) return out;
            if(hit.mat!=Grille || rng.next()<coverage(ray.o+ray.d*hit.t)) break;
            t0=hit.t+eps;
        }
        const Vec p=ray.o+ray.d*hit.t, wo=-ray.d;
        const float normal_cosine=dot(wo,hit.normal);
        const bool front=normal_cosine>0;
        const Vec geometric=front?hit.normal:-hit.normal;
        if constexpr (glass_core_light_enabled) {
            Vec core_rad;
            if(glass_core_luminous_hit(ray,balls,stage,medium,hit.t,beta,core_rad))
                return out+core_rad;
        }
        if(ACG_UNLIKELY(medium>=0)) beta=beta*glass_attenuation(medium,hit.t);
        if(hit.mat==Lamp) {
            const bool suppress_c=(control.caustic_suppress!=0) &&
                ((delta && caustic_state==2u) || (caustic_state==3u));
            if(front && !suppress_c) {
                float w=1;
                if(!delta) {
                    const Vec d=p-prev; const float d2=dot(d,d), lp=d2*sqrtf(d2)/(light_area*d.y);
                    w=power_weight(prev_pdf,prev_area_scale*lp);
                }
                const Vec contrib=beta*emission()*w;
                out=out+contrib;
                if(depth==1 && out_direct) *out_direct=*out_direct+contrib;
            }
            break;
        }
        if constexpr (phys_edge_lights_enabled) {
            if(hit.mat==EdgeLamp) {
                const bool suppress_c=(control.caustic_suppress!=0) &&
                    ((delta && caustic_state==2u) || (caustic_state==3u));
                const bool skip_led=(depth==1 && !delta && control.skip_d0_edge_led!=0);
                if(front && !suppress_c && !skip_led) {
                    const float w=delta?1.f:edge_lamp_bsdf_mis_weight(prev,p,hit.normal,normal_cosine,hit.id,prev_pdf,depth,control);
                    const Vec contrib=beta*edge_lamp_radiance()*w;
                    out=out+contrib;
                    if(depth==1 && out_direct) *out_direct=*out_direct+contrib;
                }
                break;
            }
        }
        Vec wi,next_origin;
        if(ACG_UNLIKELY(stage==2 && hit.mat==Ball && is_glass_ball(hit.id))) {
#ifndef ACG_NO_REFRACTION
            if constexpr(HasGlassFirst) {
                if(ACG_UNLIKELY((control.glass_split==2 || control.glass_split==3 || control.glass_split>=5) && depth==1 && medium==hit.id)) {
#ifdef ACG_SKIP_TERMINAL_GLASS
                    if(depth+1==max_hits) {
                        rng.advance();
                        break;
                    }
#endif
                    const float ior=glass_ior(hit.id);
                    const GlassInterface optics=glass_interface(ray.d,geometric,front,ior);
                    float w=1.f;
                    if(optics.reflectance>0.f && optics.reflectance<1.f && depth+1<max_hits) {
                        const Vec wi_r=unit(ray.d+geometric*(2.f*optics.incident_cosine));
                        const Vec orig_r=p+geometric*(dot(wi_r,geometric)>0.f?eps:-eps);
                        const Rng rng_r={hash32(rng.s^0x85ebca6bu)};
                        bool trace_refl=true;
                        float refl_scale=optics.reflectance;
                        if(control.glass_split>=5 && optics.reflectance<0.25f) {
                            const float q_r=clamp(2.5f*optics.reflectance,0.20f,1.f);
                            if(rng.next()<q_r) refl_scale=optics.reflectance/q_r;
                            else trace_refl=false;
                        }
                        const Vec refl_beta=beta*refl_scale;
                        const float refl_eta=eta_scale;
                        const int refl_med=medium;
                        // Precompute transmitted state before the noinline call so ray/p/geometric/optics die early.
                        wi=glass_transmission_direction(ray.d,geometric,optics);
                        next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
                        w=optics.eta*optics.eta;
                        beta=beta*(1.f-optics.reflectance)*w;
                        eta_scale/=w;
                        medium=front?hit.id:-1;
                        if(trace_refl) {
                            out=out+trace_glass_reflection_branch(
                                {orig_r,wi_r},refl_beta,refl_eta,depth+1,max_hits,refl_med,
                                balls,t,rng_r,analytic,half_pixel,penumbra_mode,control);
                        }
                    } else if(optics.reflectance>=1.f) {
                        wi=unit(ray.d+geometric*(2.f*optics.incident_cosine));
                        next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
                    } else {
                        wi=glass_transmission_direction(ray.d,geometric,optics);
                        next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
                        w=optics.eta*optics.eta;
                        medium=front?hit.id:-1;
                        beta=beta*w;
                        eta_scale/=w;
                    }
                    delta=true;
                    ray={next_origin,wi};
                    continue;
                }
            }
#endif
            if(!trace_bounce_glass_step(ray,p,geometric,front,hit.id,depth,max_hits,
                                        caustic_state==1u,HasGlassFirst?first:FirstSample{},
                                        rng,beta,eta_scale,medium,wi,next_origin))
                break;
            if(caustic_state==1u) caustic_state=(front && (medium>=0 || (sec.secondary_mode>=3 && sec.map_rgb!=nullptr)))?2u:0u;
            else if(caustic_state==2u && front) caustic_state=0u;
            else if(caustic_state==3u) caustic_state=0u;
            delta=true;
        } else {
            const float footprint=half_pixel/hi(.20f,fabsf(normal_cosine));
            const float ball_footprint=hit.mat==Ball?lo(.30f,footprint/radius):0.f;
            Material m;
            Vec n;
#if !defined(ACG_NO_FAST_HOTPATH)
            if(stage!=0 && hit.mat==Ceiling && 965.f*footprint>=pi) {
                m=varnish(Vec{.67f,.65f,.594f}*.99f,.83f);
                n=geometric;
            } else if(stage!=0 && hit.mat==Wall && p.y>.142f && 1245.f*footprint>=pi) {
                m=varnish(Vec{.32f,.364f,.351f}*.99f,.74f);
                n=geometric;
            }
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(__CUDA_ARCH__)
            else if(stage!=0 && hit.mat==Felt && hit.normal.x==0.f && hit.normal.y==1.f && hit.normal.z==0.f &&
                    fabsf(p.x)<=16.f && fabsf(p.y)<=16.f && fabsf(p.z)<=16.f) {
                const FeltSlateEval fe=eval_felt_slate(p,footprint);
                m={felt_slate_diffuse(fe.tone),felt_slate_f0(),fe.rough,{fe.gx,0.f,fe.gz}};
                n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
            }
#endif
            else {
                m=material(hit,p,balls,t,stage,footprint,ball_footprint);
                n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
            }
#else
            m=material(hit,p,balls,t,stage,footprint,ball_footprint);
            n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
#endif
            const bool is_flat_felt=(stage==2 && hit.mat==Felt && front && hit.normal.y==1.f && fabsf(p.y)<4.f*eps);
            if(ACG_UNLIKELY(sec.secondary_mode>=1 && sec.map_rgb!=nullptr && is_flat_felt)) {
                const Vec E_c=sample_felt_caustic_map_irrad(sec.map_rgb,p);
                out=out+beta*(E_c*m.diffuse*(grey(1.f)-m.f0)*(1.f/pi));
            }
            const bool suppress_cond=(sec.secondary_mode>=2 && sec.map_rgb!=nullptr && control.caustic_suppress!=0 &&
                caustic_state==1u && stage==2 && hit.mat==Ball && peak(m.diffuse)==0.f);
            const bool continue_path=stage!=0 && depth+1<max_hits;
            next_origin=p+geometric*eps;
            const BrdfView view=prepare_brdf_view(m,n,wo);
#if defined(ACG_GLASS_LIGHT_SOBOL) && !defined(ACG_NO_REFRACTION)
            const bool use_emitter_sample=HasGlassFirst && first.sobol && prev_pdf==0.f;
#else
            constexpr bool use_emitter_sample=false;
#endif
            const bool use_bounce_stbn=(control.bounce_stbn!=0) &&
                (depth==1 || (HasGlassFirst && depth==2 && delta)) && first.stbn!=0 && first.sample!=~0u;
            const FirstSample* const bounce_fs=(use_bounce_stbn && !use_emitter_sample)?&first:nullptr;
            float next_area_scale=float(area_samples);
            const ShadePoint sp{p,n,wo,geometric,next_origin};
            if(ACG_UNLIKELY(suppress_cond)) {
                constexpr Vec I_pt={.36f,.326f,.304f};
                out=out+beta*direct_sample_sp_pt_cold(sp,point_light_position,I_pt,m,view,balls,stage,-1.f);
            } else {
                if(!use_emitter_sample && direct_indirect_nee_ok) {
#if !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
                    if constexpr(room_decomp_valid &&
                                 point_light_position.x>room_min_x+.001f && point_light_position.x<room_max_x-.001f &&
                                 point_light_position.y>room_min_y+.001f && point_light_position.y<room_max_y-.001f &&
                                 point_light_position.z>room_min_z+.001f && point_light_position.z<room_max_z-.001f &&
                                 point_light_position.y>light_y) {
                        if(control.indirect_nee>=2 && p.y>=light_y && next_origin.y>=light_y &&
                           next_origin.y>hi(balls.box.b.y,room_interior_max_y)+.001f &&
                           point_light_position.y>hi(balls.box.b.y,room_interior_max_y)+.001f &&
                           inside_room_point(next_origin)) {
                            out=out+beta*direct_sample_sp_pt_vis1_leaf(sp,m,view);
                        } else {
                            out=out+beta*lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,-1.f,continue_path,
                                                                  control.indirect_nee,&next_area_scale,
                                                                  control.flux_nee!=0,bounce_fs);
                        }
                    } else
#endif
                    out=out+beta*lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,-1.f,continue_path,
                                                          control.indirect_nee,&next_area_scale,
                                                          control.flux_nee!=0,bounce_fs);
                } else {
                    out=out+beta*lighting_sp_bounce_dispatch<FixedStage>(
                        sp,m,view,balls,stage,rng,hit,analytic,continue_path,
                        use_emitter_sample?&first:nullptr,penumbra_mode,control,&next_area_scale,bounce_fs);
                }
                if constexpr (phys_edge_lights_enabled) {
                    if(stage==2)
                        out=out+beta*edge_lamp_direct_bounce_sp_cold(sp,m,view,balls,stage,rng,continue_path,
                                                                     control.floor_led_umbra!=0,
                                                                     (control.edge_bounce_pn!=0u)||(HasGlassFirst && depth==2));
                } else if constexpr (edge_light_gain > 0.f) {
                    if(stage==2)
                        out=out+beta*edge_light_direct_diffuse(p,n,wo,geometric,m,balls,stage,rng);
                }
            }
            if constexpr (glass_core_light_enabled) {
                if(stage==2)
                    out=out+beta*glass_core_point_direct_diffuse(p,n,wo,geometric,m,balls,stage,hit.mat==Ball?hit.id:-1);
            }
            caustic_state=suppress_cond?3u:((sec.secondary_mode>=1 && is_flat_felt)?1u:0u);
            if(!continue_path) break;
#if !defined(__CUDA_ARCH__)
            int d1_cid=-1;
            const RoomAnalyticCell* room_cell=nullptr;
            const IndirectCvTable* cv_tbl=nullptr;
            if(ACG_UNLIKELY(ACG_INDIRECT_CV_D1_ENABLE && depth>=1 && depth<=ACG_INDIRECT_CV_MAX_DEPTH &&
                            stage==2 && control.indirect_cv!=0 &&
                            medium<0 && view.cosine>0.f && view.specular_probability<0.99f && peak(m.diffuse)>0.f)) {
                cv_tbl=indirect_cv_table_slot();
                if(cv_tbl && cv_tbl->valid) {
                    if(hit.mat==Ceiling || hit.mat==Wall) {
                        room_cell=indirect_cv_room_lookup(*cv_tbl,hit.mat,p,geometric,n);
                        if(room_cell) {
                            out=out+beta*(indirect_cv_weight(m,hit.mat)*indirect_cv_room_mean(*room_cell,n));
                        } else {
                            d1_cid=cv_tbl->lookup_index_d1(hit.mat,hit.id,p,geometric);
                            if(d1_cid>=0) {
                                out=out+beta*(indirect_cv_weight(m,hit.mat)*cv_tbl->cells[d1_cid].mean);
                            }
                        }
                    } else if(!ACG_INDIRECT_CV_D1_ROOM_ONLY) {
                        d1_cid=cv_tbl->lookup_index_d1(hit.mat,hit.id,p,geometric);
                        if(d1_cid>=0) {
                            out=out+beta*(indirect_cv_weight(m,hit.mat)*cv_tbl->cells[d1_cid].mean);
                        }
                    }
                }
            }
            const bool have_bounce_cv=(room_cell!=nullptr || d1_cid>=0);
#else
            constexpr bool have_bounce_cv=false;
#endif
            if(ACG_UNLIKELY(have_bounce_cv && depth==1 && control.indirect_cv>=2 && medium<0)) {
                const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
                const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
                const float raw_q=peak(beta)*refl*eta_scale;
                const float q=indirect_cv_rr_survival_d1(control.rr_mode,raw_q,hit.mat,primary_ball,control.rr_start);
                if(q<1.f) {
                    float u_rr;
                    if(use_bounce_stbn) {
                        rng.advance();
                        u_rr=bounce_stbn_sample(first,StbnIndRR);
                    } else {
                        u_rr=rng.next();
                    }
                    if(u_rr>=q) break;
                    beta=beta*(1.f/q);
                }
            } else if(control.rr_start<3 && depth>=control.rr_start && depth<3 && medium<0) {
                const bool skip_rr=(depth==1) && (control.rr_mode==2 || (control.rr_mode>=1 && primary_ball));
                if(!skip_rr) {
                    const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
                    const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
                    const float raw_q=peak(beta)*refl*eta_scale;
                    const float q=rr_survival_bounce(control.rr_mode,depth,raw_q,primary_ball);
                    float u_rr;
                    if(use_bounce_stbn) {
                        rng.advance();
                        u_rr=bounce_stbn_sample(first,StbnIndRR);
                    } else {
                        u_rr=rng.next();
                    }
                    if(u_rr>=q) break;
                    beta=beta*(1.f/q);
                }
            }
            float dir_c, dir_u, dir_v;
            if(use_bounce_stbn) {
                rng.advance_triple();
                dir_c=bounce_stbn_sample(first,StbnIndLobe);
                const Vec uv=bounce_dir_r2(first);
                dir_u=uv.x; dir_v=uv.z;
            } else if(HasGlassFirst && depth==2 && sec.owen_sobol!=0 && first.sample!=~0u) {
                rng.advance_triple();
                const uint32_t oseed=hash32(first.key^(uint32_t(first.px)*0x27d4eb2du)^
                    (uint32_t(first.py)*0x165667b1u)^(uint32_t(first.frame)*0x9e3779b9u)^0x7f4a7c15u);
                dir_c=primary_sobol_owen(first.sample,Lobe,oseed);
                dir_u=primary_sobol_owen(first.sample,DirectionU,oseed);
                dir_v=primary_sobol_owen(first.sample,DirectionV,oseed);
            } else {
                dir_c=rng.next(); dir_u=rng.next(); dir_v=rng.next();
            }
            wi=sample_direction_uv_sp(sp,m.rough,view.specular_probability,dir_c,dir_u,dir_v);
            const float c=dot(n,wi);
#if !defined(__CUDA_ARCH__)
            if(ACG_UNLIKELY(have_bounce_cv)) {
                if(!(c>0.f)) break;
                const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
                prev_pdf=ev.pdf;
                if(!(prev_pdf>0.f)) break;
                const Vec cv_w=indirect_cv_weight(m,hit.mat);
                Vec H_val{};
                if(room_cell) {
                    H_val=indirect_cv_room_eval_cell(*cv_tbl,*room_cell,wi);
                } else if(cv_tbl && cv_tbl->valid) {
                    const int bin=indirect_cv_bin(n,wi,c);
                    H_val=cv_tbl->cells[d1_cid].bins[bin];
                }
                out=out-(beta*(cv_w*H_val))*((c*(1.f/pi))/prev_pdf);
                if(dot(wi,geometric)<=0.f) break;
                beta=beta*ev.f*(c/prev_pdf); prev=p; prev_area_scale=next_area_scale; delta=false;
            } else
#endif
            {
                if(c<=0 || dot(wi,geometric)<=0) break;
                const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
                const Vec f=ev.f; prev_pdf=ev.pdf; if(prev_pdf<=0) break;
                beta=beta*f*(c/prev_pdf); prev=p; prev_area_scale=next_area_scale; delta=false;
            }
        }
        {
            float q=0.f;
            if(rr_depth3_eval(control.glass_split,depth,delta,peak(beta)*eta_scale,q)) {
                if(rng.next()>=q) break;
                beta=beta*(1.f/q);
            }
        }
        ray={next_origin,wi};
    }
    return out;
}

#if !defined(ACG_NO_FAST_HOTPATH)
ACG_HD ACG_NOINLINE inline bool intersect_bounce_grille_continue(
    const Ray& ray,const Balls& balls,int stage,Rng& rng,Hit& hit) {
    while(hit.mat==Grille && !(rng.next()<coverage(ray.o+ray.d*hit.t))) {
        const float t0=hit.t+eps;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_COUNT_TRAVERSAL)
        if(stage==2) {
            if(!intersect_bounce_stage2(ray,balls,t0,hit)) return false;
        } else
#endif
        if(!intersect_with_inverse<true>(ray,invdir(ray.d),balls,stage,t0,far_t,hit)) return false;
    }
    return true;
}

template<int FixedStage=-1>
ACG_HD ACG_NOINLINE inline Vec trace_bounce_glass_entry_cold(
    Ray ray,Vec p,Vec geometric,bool front,int hit_id,Vec out,Vec beta,Vec prev,
    float prev_pdf,float prev_area_scale,int depth,int max_hits,bool primary_felt,
    const FirstSample& first,const Balls& balls,int requested_stage,float t,Rng& rng,
    bool analytic,float half_pixel,AnalyticMode penumbra_mode,const PathControl& control,
    bool primary_ball) {
    float eta_scale=1.f;
    int medium=-1;
    Vec wi, next_origin;
    if(!trace_bounce_glass_step(ray,p,geometric,front,hit_id,depth,max_hits,
                                primary_felt,FirstSample{},rng,beta,eta_scale,medium,wi,next_origin))
        return out;
    // Suppress pure refractive Felt->Glass(enter,transmit)->...->Lamp/EdgeLamp caustics,
    // and under secondary_mode>=3 (+ valid map) also outer-Fresnel glass reflections (medium < 0).
    const SecondaryCausticView sec=active_sec_caustic();
    const bool caustic_refract=primary_felt && ((depth==1) || (sec.secondary_mode>=1 && sec.map_rgb!=nullptr)) &&
        front && (medium>=0 || (sec.secondary_mode>=3 && sec.map_rgb!=nullptr));
    {
        float q=0.f;
        if(rr_depth3_eval(control.glass_split,depth,true,peak(beta)*eta_scale,q)) {
            if(rng.next()>=q) return out;
            beta=beta*(1.f/q);
        }
    }
    if(depth+1>=max_hits) return out;
    return trace_bounce_loop<FixedStage,false>(
        {next_origin,wi},out,beta,prev,prev_pdf,prev_area_scale,eta_scale,
        medium,max_hits,true,caustic_refract,first,balls,requested_stage,t,rng,
        analytic,half_pixel,penumbra_mode,control,primary_ball,depth+1);
}

// Non-glass dry bounce loop (medium==-1, eta_scale==1, delta==false, HasGlassFirst==false).
// Eliminates address-taken beta/wi/next_origin, glass_attenuation, and duplicate Grille loop from
// trace_primary_continue's hot frame; tail-calls trace_bounce_glass_entry_cold on rare glass bounce hits.
template<int FixedStage=-1>
ACG_HD ACG_ALWAYS_INLINE Vec trace_bounce_loop_dry(
    Ray ray,Vec out,Vec beta,Vec prev,float prev_pdf,float prev_area_scale,
    int max_hits,bool primary_felt,const FirstSample& first,
    const Balls &balls,int requested_stage,float t,Rng &rng,bool analytic,float half_pixel,
    AnalyticMode penumbra_mode,const PathControl& control,bool primary_ball=false,
    Vec* out_direct=nullptr) {
    const int stage=FixedStage<0?requested_stage:FixedStage;
    const bool direct_indirect_nee_ok=(control.indirect_nee>0 && stage==2 &&
        penumbra_mode!=AnalyticMode::All && !(penumbra_mode==AnalyticMode::Off && analytic));
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
    const float pt_vis1_min_y=hi(balls.box.b.y,room_interior_max_y)+.001f;
    const bool pt_vis1_ready=(control.indirect_nee>=2 && point_light_position.y>pt_vis1_min_y);
#endif
    const SecondaryCausticView sec=active_sec_caustic();
    uint8_t caustic_state=primary_felt?1u:0u; // 0=idle, 1=left flat Felt, 3=conductor bounce from Felt
    for(int depth=1;depth<max_hits;++depth) {
        Hit hit;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_COUNT_TRAVERSAL)
        if(stage==2) {
            if(!intersect_bounce_stage2(ray,balls,eps,hit)) return out;
        } else
#endif
        if(!intersect_with_inverse<true>(ray,invdir(ray.d),balls,stage,eps,far_t,hit)) return out;
        if(ACG_UNLIKELY(hit.mat==Grille)) {
            if(!intersect_bounce_grille_continue(ray,balls,stage,rng,hit)) return out;
        }
        const Vec p=ray.o+ray.d*hit.t, wo=-ray.d;
        const float normal_cosine=dot(wo,hit.normal);
        const bool front=normal_cosine>0;
        const Vec geometric=front?hit.normal:-hit.normal;
        if(hit.mat==Lamp) {
            if(front && !(caustic_state==3u && control.caustic_suppress!=0)) {
                const Vec d=p-prev; const float d2=dot(d,d), lp=d2*sqrtf(d2)/(light_area*d.y);
                const float w=power_weight(prev_pdf,prev_area_scale*lp);
                const Vec contrib=beta*emission()*w;
                out=out+contrib;
                if(depth==1 && out_direct) *out_direct=*out_direct+contrib;
            }
            break;
        }
        if constexpr (phys_edge_lights_enabled) {
            if(hit.mat==EdgeLamp) {
                const bool skip_led=(depth==1 && control.skip_d0_edge_led!=0);
                if(front && !skip_led && !(caustic_state==3u && control.caustic_suppress!=0)) {
                    const float w=edge_lamp_bsdf_mis_weight(prev,p,hit.normal,normal_cosine,hit.id,prev_pdf,depth,control);
                    const Vec contrib=beta*edge_lamp_radiance()*w;
                    out=out+contrib;
                    if(depth==1 && out_direct) *out_direct=*out_direct+contrib;
                }
                break;
            }
        }
        if(ACG_UNLIKELY(stage==2 && hit.mat==Ball && is_glass_ball(hit.id))) {
            return trace_bounce_glass_entry_cold<FixedStage>(
                ray,p,geometric,front,hit.id,out,beta,prev,prev_pdf,prev_area_scale,
                depth,max_hits,caustic_state==1u,first,balls,requested_stage,t,rng,
                analytic,half_pixel,penumbra_mode,control,primary_ball);
        }
        const float footprint=half_pixel/hi(.20f,fabsf(normal_cosine));
        const float ball_footprint=hit.mat==Ball?lo(.30f,footprint/radius):0.f;
        Material m;
        Vec n;
        if(stage!=0 && hit.mat==Ceiling && 965.f*footprint>=pi) {
            m=varnish(Vec{.67f,.65f,.594f}*.99f,.83f);
            n=geometric;
        } else if(stage!=0 && hit.mat==Wall && p.y>.142f && 1245.f*footprint>=pi) {
            m=varnish(Vec{.32f,.364f,.351f}*.99f,.74f);
            n=geometric;
        }
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(__CUDA_ARCH__)
        else if(stage!=0 && hit.mat==Felt && hit.normal.x==0.f && hit.normal.y==1.f && hit.normal.z==0.f &&
                fabsf(p.x)<=16.f && fabsf(p.y)<=16.f && fabsf(p.z)<=16.f) {
            const FeltSlateEval fe=eval_felt_slate(p,footprint);
            m={felt_slate_diffuse(fe.tone),felt_slate_f0(),fe.rough,{fe.gx,0.f,fe.gz}};
            n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
        }
#endif
        else {
            m=material(hit,p,balls,t,stage,footprint,ball_footprint);
            n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
        }
        const bool is_flat_felt=(stage==2 && hit.mat==Felt && front && hit.normal.y==1.f && fabsf(p.y)<4.f*eps);
        if(ACG_UNLIKELY(sec.secondary_mode>=1 && sec.map_rgb!=nullptr && is_flat_felt)) {
            const Vec E_c=sample_felt_caustic_map_irrad(sec.map_rgb,p);
            out=out+beta*(E_c*m.diffuse*(grey(1.f)-m.f0)*(1.f/pi));
        }
        const bool suppress_cond=(sec.secondary_mode>=2 && sec.map_rgb!=nullptr && control.caustic_suppress!=0 &&
            caustic_state==1u && stage==2 && hit.mat==Ball && peak(m.diffuse)==0.f);
        const bool continue_path=stage!=0 && depth+1<max_hits;
        const Vec next_origin=p+geometric*eps;
        const BrdfView view=prepare_brdf_view(m,n,wo);
        const bool use_bounce_stbn=(control.bounce_stbn!=0) &&
            depth==1 && first.stbn!=0 && first.sample!=~0u;
        const FirstSample* const bounce_fs=use_bounce_stbn?&first:nullptr;
        float next_area_scale=float(area_samples);
        const ShadePoint sp{p,n,wo,geometric,next_origin};
        if(ACG_UNLIKELY(suppress_cond)) {
            constexpr Vec I_pt={.36f,.326f,.304f};
            out=out+beta*direct_sample_sp_pt_cold(sp,point_light_position,I_pt,m,view,balls,stage,-1.f);
        } else {
            if(direct_indirect_nee_ok) {
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
                if constexpr(room_decomp_valid &&
                             point_light_position.x>room_min_x+.001f && point_light_position.x<room_max_x-.001f &&
                             point_light_position.y>room_min_y+.001f && point_light_position.y<room_max_y-.001f &&
                             point_light_position.z>room_min_z+.001f && point_light_position.z<room_max_z-.001f &&
                             point_light_position.y>light_y) {
                    if(pt_vis1_ready && p.y>=light_y && next_origin.y>=light_y &&
                       next_origin.y>pt_vis1_min_y &&
                       inside_room_point(next_origin)) {
                        out=out+beta*direct_sample_sp_pt_vis1_leaf(sp,m,view);
                    } else {
                        out=out+beta*lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,-1.f,continue_path,
                                                              control.indirect_nee,&next_area_scale,
                                                              control.flux_nee!=0,bounce_fs);
                    }
                } else
#endif
                out=out+beta*lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,-1.f,continue_path,
                                                      control.indirect_nee,&next_area_scale,
                                                      control.flux_nee!=0,bounce_fs);
            } else {
                out=out+beta*lighting_sp_bounce_dispatch<FixedStage>(
                    sp,m,view,balls,stage,rng,hit,analytic,continue_path,
                    nullptr,penumbra_mode,control,&next_area_scale,bounce_fs);
            }
            if constexpr (phys_edge_lights_enabled) {
                if(stage==2)
                    out=out+beta*edge_lamp_direct_bounce_sp_cold(sp,m,view,balls,stage,rng,continue_path,
                                                                 control.floor_led_umbra!=0,control.edge_bounce_pn!=0u);
            } else if constexpr (edge_light_gain > 0.f) {
                if(stage==2)
                    out=out+beta*edge_light_direct_diffuse(p,n,wo,geometric,m,balls,stage,rng);
            }
        }
        if constexpr (glass_core_light_enabled) {
            if(stage==2)
                out=out+beta*glass_core_point_direct_diffuse(p,n,wo,geometric,m,balls,stage,hit.mat==Ball?hit.id:-1);
        }
        caustic_state=suppress_cond?3u:((sec.secondary_mode>=1 && is_flat_felt)?1u:0u);
        if(!continue_path) break;
        if(control.rr_start<3 && depth>=control.rr_start && depth<3) {
            const bool skip_rr=(depth==1) && (control.rr_mode==2 || (control.rr_mode>=1 && primary_ball));
            if(!skip_rr) {
                const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
                const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
                const float raw_q=peak(beta)*refl;
                const float q=rr_survival_bounce(control.rr_mode,depth,raw_q,primary_ball);
                float u_rr;
                if(use_bounce_stbn) {
                    rng.advance();
                    u_rr=bounce_stbn_sample(first,StbnIndRR);
                } else {
                    u_rr=rng.next();
                }
                if(u_rr>=q) break;
                beta=beta*(1.f/q);
            }
        }
        float dir_c, dir_u, dir_v;
        if(use_bounce_stbn) {
            rng.advance_triple();
            dir_c=bounce_stbn_sample(first,StbnIndLobe);
            const Vec uv=bounce_dir_r2(first);
            dir_u=uv.x; dir_v=uv.z;
        } else {
            dir_c=rng.next(); dir_u=rng.next(); dir_v=rng.next();
        }
        const Vec wi=sample_direction_uv_sp(sp,m.rough,view.specular_probability,dir_c,dir_u,dir_v);
        const float c=dot(n,wi);
        if(c<=0 || dot(wi,geometric)<=0) break;
        const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
        const Vec f=ev.f; prev_pdf=ev.pdf; if(prev_pdf<=0) break;
        beta=beta*f*(c/prev_pdf); prev=p; prev_area_scale=next_area_scale;
        if(depth>=3) {
            const float q=clamp(peak(beta),.08f,.95f);
            if(rng.next()>=q) break;
            beta=beta*(1.f/q);
        }
        ray={next_origin,wi};
    }
    return out;
}
#endif

#if !defined(__CUDA_ARCH__)
#if !defined(ACG_NO_FAST_HOTPATH)
// Outlined depth>=1 binned fallback lookup & eval so trace_bounce_loop_dry_cv keeps minimal register pressure.
ACG_NOINLINE inline int indirect_cv_d1_lookup_cold(
    const IndirectCvTable& tbl,Surface mat,int hit_id,Vec p,Vec geometric) {
    return tbl.lookup_index_d1(mat,hit_id,p,geometric);
}

ACG_NOINLINE inline Vec indirect_cv_d1_eval_bin_cold(
    const IndirectCvTable& tbl,int d1_cid,Vec n,Vec wi,float c) {
    return tbl.cells[d1_cid].bins[indirect_cv_bin(n,wi,c)];
}

ACG_NOINLINE inline float indirect_cv_d1_rr_scale_cold(
    const Material& m,const BrdfView& view,Vec beta,Surface mat,bool primary_ball,
    const PathControl& control,bool use_bounce_stbn,const FirstSample& first,Rng& rng) {
    const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
    const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
    const float raw_q=peak(beta)*refl;
    const float q=indirect_cv_rr_survival_d1(control.rr_mode,raw_q,mat,primary_ball,control.rr_start);
    if(!(q<1.f)) return 1.f;
    float u_rr;
    if(use_bounce_stbn) {
        rng.advance();
        u_rr=bounce_stbn_sample(first,StbnIndRR);
    } else {
        u_rr=rng.next();
    }
    return (u_rr>=q) ? 0.f : (1.f/q);
}

// Slim unified non-glass bounce loop with precomputed O(1) cell-center RoomAnalyticCell CV
// (runs CV on depths 1..ACG_INDIRECT_CV_MAX_DEPTH, skips straight to zero-CV on deeper bounces
// with zero extra function call overhead — strictly 0.00000000 unbiased by Tower Property!).
template<int FixedStage=-1,bool AllowCv2=true>
ACG_ALWAYS_INLINE Vec trace_bounce_loop_dry_cv(
    Ray ray,Vec out,Vec beta,Vec prev,float prev_pdf,float prev_area_scale,
    int max_hits,bool primary_felt,const FirstSample& first,
    const Balls &balls,int requested_stage,float t,Rng &rng,bool analytic,float half_pixel,
    AnalyticMode penumbra_mode,const PathControl& control,bool primary_ball,
    const IndirectCvTable* cv_tbl,Vec* out_direct=nullptr) {
    const int stage=FixedStage<0?requested_stage:FixedStage;
    const bool direct_indirect_nee_ok=(control.indirect_nee>0 && stage==2 &&
        penumbra_mode!=AnalyticMode::All && !(penumbra_mode==AnalyticMode::Off && analytic));
    const bool cv_d1_ready=(ACG_INDIRECT_CV_D1_ENABLE && ACG_INDIRECT_CV_MAX_DEPTH>0 &&
        cv_tbl!=nullptr && cv_tbl->valid && stage==2);
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
    const float pt_vis1_min_y=hi(balls.box.b.y,room_interior_max_y)+.001f;
    const bool pt_vis1_ready=(control.indirect_nee>=2 && point_light_position.y>pt_vis1_min_y);
#endif
    for(int depth=1;depth<max_hits;++depth) {
        Hit hit;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_COUNT_TRAVERSAL)
        if(stage==2) {
            if(!intersect_bounce_stage2(ray,balls,eps,hit)) return out;
        } else
#endif
        if(!intersect_with_inverse<true>(ray,invdir(ray.d),balls,stage,eps,far_t,hit)) return out;
        if(ACG_UNLIKELY(hit.mat==Grille)) {
            if(!intersect_bounce_grille_continue(ray,balls,stage,rng,hit)) return out;
        }
        const Vec p=ray.o+ray.d*hit.t, wo=-ray.d;
        const float normal_cosine=dot(wo,hit.normal);
        const bool front=normal_cosine>0;
        const Vec geometric=front?hit.normal:-hit.normal;
        if(hit.mat==Lamp) {
            if(front) {
                const Vec d=p-prev; const float d2=dot(d,d), lp=d2*sqrtf(d2)/(light_area*d.y);
                const float w=power_weight(prev_pdf,prev_area_scale*lp);
                const Vec contrib=beta*emission()*w;
                out=out+contrib;
                if(depth==1 && out_direct) *out_direct=*out_direct+contrib;
            }
            return out;
        }
        if constexpr (phys_edge_lights_enabled) {
            if(hit.mat==EdgeLamp) {
                if(front && !(depth==1 && control.skip_d0_edge_led!=0)) {
                    const float w=edge_lamp_bsdf_mis_weight(prev,p,hit.normal,normal_cosine,hit.id,prev_pdf,depth,control);
                    const Vec contrib=beta*edge_lamp_radiance()*w;
                    out=out+contrib;
                    if(depth==1 && out_direct) *out_direct=*out_direct+contrib;
                }
                return out;
            }
        }
        if(ACG_UNLIKELY(stage==2 && hit.mat==Ball && is_glass_ball(hit.id))) {
            return trace_bounce_glass_entry_cold<FixedStage>(
                ray,p,geometric,front,hit.id,out,beta,prev,prev_pdf,prev_area_scale,
                depth,max_hits,primary_felt,first,balls,requested_stage,t,rng,
                analytic,half_pixel,penumbra_mode,control,primary_ball);
        }
        const float footprint=half_pixel/hi(.20f,fabsf(normal_cosine));
        const float ball_footprint=hit.mat==Ball?lo(.30f,footprint/radius):0.f;
        Material m;
        Vec n;
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(__CUDA_ARCH__)
        if(stage!=0 && hit.mat==Ceiling && 965.f*footprint>=pi) {
            m=varnish(Vec{.67f,.65f,.594f}*.99f,.83f);
            n=geometric;
        } else if(stage!=0 && hit.mat==Wall && p.y>.142f && 1245.f*footprint>=pi) {
            m=varnish(Vec{.32f,.364f,.351f}*.99f,.74f);
            n=geometric;
        } else if(stage!=0 && hit.mat==Felt && hit.normal.x==0.f && hit.normal.y==1.f && hit.normal.z==0.f &&
                  fabsf(p.x)<=16.f && fabsf(p.y)<=16.f && fabsf(p.z)<=16.f) {
            const FeltSlateEval fe=eval_felt_slate(p,footprint);
            m={felt_slate_diffuse(fe.tone),felt_slate_f0(),fe.rough,{fe.gx,0.f,fe.gz}};
            n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
        } else {
            m=material(hit,p,balls,t,stage,footprint,ball_footprint);
            n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
        }
#else
        m=material(hit,p,balls,t,stage,footprint,ball_footprint);
        n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
#endif
        const bool continue_path=stage!=0 && depth+1<max_hits;
        const Vec next_origin=p+geometric*eps;
        const BrdfView view=prepare_brdf_view(m,n,wo);
        const bool use_bounce_stbn=(control.bounce_stbn!=0) &&
            depth==1 && first.stbn!=0 && first.sample!=~0u;
        const FirstSample* const bounce_fs=use_bounce_stbn?&first:nullptr;
        float next_area_scale=float(area_samples);
        const ShadePoint sp{p,n,wo,geometric,next_origin};
        if(direct_indirect_nee_ok) {
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
            if constexpr(room_decomp_valid &&
                         point_light_position.x>room_min_x+.001f && point_light_position.x<room_max_x-.001f &&
                         point_light_position.y>room_min_y+.001f && point_light_position.y<room_max_y-.001f &&
                         point_light_position.z>room_min_z+.001f && point_light_position.z<room_max_z-.001f &&
                         point_light_position.y>light_y) {
                if(pt_vis1_ready && p.y>=light_y && next_origin.y>=light_y &&
                   next_origin.y>pt_vis1_min_y &&
                   inside_room_point(next_origin)) {
                    out=out+beta*direct_sample_sp_pt_vis1_leaf(sp,m,view);
                } else {
                    out=out+beta*lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,-1.f,continue_path,
                                                          control.indirect_nee,&next_area_scale,
                                                          control.flux_nee!=0,bounce_fs);
                }
            } else
#endif
            out=out+beta*lighting_indirect_nee_sp(sp,m,view,balls,stage,rng,-1.f,continue_path,
                                                  control.indirect_nee,&next_area_scale,
                                                  control.flux_nee!=0,bounce_fs);
        } else {
            out=out+beta*lighting_sp_bounce_dispatch<FixedStage>(
                sp,m,view,balls,stage,rng,hit,analytic,continue_path,
                nullptr,penumbra_mode,control,&next_area_scale,bounce_fs);
        }
        if constexpr (phys_edge_lights_enabled) {
            if(stage==2)
                out=out+beta*edge_lamp_direct_bounce_sp_cold(sp,m,view,balls,stage,rng,continue_path,
                                                             control.floor_led_umbra!=0,control.edge_bounce_pn!=0u);
        } else if constexpr (edge_light_gain > 0.f) {
            if(stage==2)
                out=out+beta*edge_light_direct_diffuse(p,n,wo,geometric,m,balls,stage,rng);
        }
        if constexpr (glass_core_light_enabled) {
            if(stage==2)
                out=out+beta*glass_core_point_direct_diffuse(p,n,wo,geometric,m,balls,stage,hit.mat==Ball?hit.id:-1);
        }
        if(!continue_path) return out;
        constexpr bool kRoomOnlyFast = (!AllowCv2 && (ACG_INDIRECT_CV_D1_ROOM_ONLY != 0));
        int d1_cid=-1;
        const RoomAnalyticCell* room_cell=nullptr;
        const bool do_cv=cv_d1_ready && (depth<=ACG_INDIRECT_CV_MAX_DEPTH);
        if constexpr(kRoomOnlyFast) {
            if(do_cv && (hit.mat==Ceiling || hit.mat==Wall) &&
               view.cosine>0.f && view.specular_probability<0.99f && peak(m.diffuse)>0.f) {
                room_cell=indirect_cv_room_lookup(*cv_tbl,hit.mat,p,geometric,n);
                if(room_cell) {
                    out=out+beta*(indirect_cv_weight(m,hit.mat)*indirect_cv_room_mean(*room_cell,n));
                }
            }
        } else if(do_cv && view.cosine>0.f && view.specular_probability<0.99f && peak(m.diffuse)>0.f) {
            if(hit.mat==Ceiling || hit.mat==Wall) {
                room_cell=indirect_cv_room_lookup(*cv_tbl,hit.mat,p,geometric,n);
                if(room_cell) {
                    out=out+beta*(indirect_cv_weight(m,hit.mat)*indirect_cv_room_mean(*room_cell,n));
                } else {
                    // Under AllowCv2, narrow Wall bands outside RoomAnalyticCell intentionally fall back to binned D1 CV.
                    d1_cid=indirect_cv_d1_lookup_cold(*cv_tbl,hit.mat,hit.id,p,geometric);
                    if(d1_cid>=0) {
                        out=out+beta*(indirect_cv_weight(m,hit.mat)*cv_tbl->cells[d1_cid].mean);
                    }
                }
            } else if constexpr(!ACG_INDIRECT_CV_D1_ROOM_ONLY) {
                d1_cid=indirect_cv_d1_lookup_cold(*cv_tbl,hit.mat,hit.id,p,geometric);
                if(d1_cid>=0) {
                    out=out+beta*(indirect_cv_weight(m,hit.mat)*cv_tbl->cells[d1_cid].mean);
                }
            }
        }
        const bool have_bounce_cv=kRoomOnlyFast ? (room_cell!=nullptr) : (room_cell!=nullptr || d1_cid>=0);
        bool cv2_rr_done=false;
        if constexpr(AllowCv2) {
            if(ACG_UNLIKELY(have_bounce_cv && depth==1 && control.indirect_cv>=2)) {
                cv2_rr_done=true;
                const float inv_q=indirect_cv_d1_rr_scale_cold(
                    m,view,beta,hit.mat,primary_ball,control,use_bounce_stbn,first,rng);
                if(!(inv_q>0.f)) return out;
                beta=beta*inv_q;
            }
        }
        if(!cv2_rr_done && control.rr_start<3 && depth>=control.rr_start && depth<3) {
            const bool skip_rr=(depth==1) && (control.rr_mode==2 || (control.rr_mode>=1 && primary_ball));
            if(!skip_rr) {
                const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
                const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
                const float raw_q=peak(beta)*refl;
                const float q=rr_survival_bounce(control.rr_mode,depth,raw_q,primary_ball);
                float u_rr;
                if(use_bounce_stbn) {
                    rng.advance();
                    u_rr=bounce_stbn_sample(first,StbnIndRR);
                } else {
                    u_rr=rng.next();
                }
                if(u_rr>=q) return out;
                beta=beta*(1.f/q);
            }
        }
        float dir_c, dir_u, dir_v;
        if(use_bounce_stbn) {
            rng.advance_triple();
            dir_c=bounce_stbn_sample(first,StbnIndLobe);
            const Vec uv=bounce_dir_r2(first);
            dir_u=uv.x; dir_v=uv.z;
        } else {
            dir_c=rng.next(); dir_u=rng.next(); dir_v=rng.next();
        }
        const Vec wi=sample_direction_uv_sp(sp,m.rough,view.specular_probability,dir_c,dir_u,dir_v);
        const float c=dot(n,wi);
        if(!(c>0.f)) return out;
        if(!have_bounce_cv && dot(wi,geometric)<=0.f) return out;
        const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
        prev_pdf=ev.pdf;
        if(!(prev_pdf>0.f)) return out;
        float c_over_pdf;
        if(have_bounce_cv) {
            const Vec cv_w=indirect_cv_weight(m,hit.mat);
            Vec H_val;
            if(kRoomOnlyFast || room_cell) {
#if defined(__ARM_NEON) && defined(ACG_PACKED_ROOM)
                const float denom_y=(wi.y<0.f)?wi.y:-1.f;
                const float32x2_t dv=vdiv_f32(float32x2_t{c,-room_cell->p_c.y},float32x2_t{prev_pdf,denom_y});
                c_over_pdf=vget_lane_f32(dv,0);
                H_val=indirect_cv_room_eval_cell_t0(*cv_tbl,*room_cell,wi,vget_lane_f32(dv,1));
#else
                c_over_pdf=c/prev_pdf;
                H_val=indirect_cv_room_eval_cell(*cv_tbl,*room_cell,wi);
#endif
            } else {
                c_over_pdf=c/prev_pdf;
                H_val=indirect_cv_d1_eval_bin_cold(*cv_tbl,d1_cid,n,wi,c);
            }
            out=out-(beta*(cv_w*H_val))*(c_over_pdf*(1.f/pi));
            if(dot(wi,geometric)<=0.f) return out;
        } else {
            c_over_pdf=c/prev_pdf;
        }
        beta=beta*ev.f*c_over_pdf; prev=p; prev_area_scale=next_area_scale;
        if(depth>=3) {
            const float q=clamp(peak(beta),.08f,.95f);
            if(rng.next()>=q) return out;
            beta=beta*(1.f/q);
        }
        ray={next_origin,wi};
    }
    return out;
}

// Ultra-slim register-only continuation for ACG_INDIRECT_CV==1 (runs AFTER depth-0 RR so
// D0-killed paths pay zero CV prologue; zero D0 CV / zero Cv2 / zero non-room D1 bloat!).
template<int FixedStage=-1>
ACG_NOINLINE inline Vec trace_primary_continue_cv1_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,Vec out,
    float beta_scale,float next_area_scale,const FirstSample& first,
    const Balls& balls,Rng& rng,const PathControl& control,
    float t,float half_pixel,uint32_t flags,Vec* out_direct=nullptr) {
    const int stage=FixedStage<0?static_cast<int>(flags&3u):FixedStage;
    const bool analytic=((flags>>2)&1u)!=0u;
    const AnalyticMode penumbra_mode=static_cast<AnalyticMode>((flags>>3)&3u);
    const bool primary_felt=((flags>>5)&1u)!=0u;
    const bool primary_ball=((flags>>6)&1u)!=0u;
    const Vec wi=sample_direction_sp(sp,m.rough,view.specular_probability,rng,first);
    const float c=dot(sp.n,wi);
    if(c<=0 || dot(wi,sp.geometric)<=0) return out;
    const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
    const float prev_pdf=ev.pdf;
    if(prev_pdf<=0) return out;
    const Vec beta=(grey(beta_scale)*ev.f)*(c/prev_pdf);
    const IndirectCvTable* const cv_tbl=indirect_cv_table_slot();
    return trace_bounce_loop_dry_cv<FixedStage,false>(
        {sp.origin,wi},out,beta,sp.p,prev_pdf,next_area_scale,
        ACG_MAX_HITS,primary_felt,first,
        balls,stage,t,rng,analytic,half_pixel,penumbra_mode,control,primary_ball,cv_tbl,out_direct);
}

// Single unified zero-stack-arg tail call for ACG_INDIRECT_CV!=0 (fuses D0 CV lookup + D0 RR +
// depth-0 sampling/residual + unified dry CV bounce loop in 1 call, leaving cv=0 completely untouched!).
// flags layout: [0..1]=stage, [2]=analytic, [3..4]=penumbra_mode, [5]=primary_felt,
//               [6]=primary_ball, [7]=unocc_felt, [8..15]=mat, [16..31]=int16(shape_id).
template<int FixedStage=-1>
ACG_NOINLINE inline Vec trace_primary_cv_tail_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,Vec out,
    float next_area_scale,const FirstSample& first,
    const Balls& balls,Rng& rng,const PathControl& control,
    float t,float half_pixel,uint32_t flags,Vec* out_direct=nullptr) {
    const int stage=FixedStage<0?static_cast<int>(flags&3u):FixedStage;
    const bool analytic=((flags>>2)&1u)!=0u;
    const AnalyticMode penumbra_mode=static_cast<AnalyticMode>((flags>>3)&3u);
    const bool primary_felt=((flags>>5)&1u)!=0u;
    const bool primary_ball=((flags>>6)&1u)!=0u;
    const bool unocc_felt=((flags>>7)&1u)!=0u;
    const Surface mat=static_cast<Surface>((flags>>8)&0xffu);
    const int shape_id=static_cast<int>(static_cast<int16_t>(flags>>16));

    const IndirectCvTable* const cv_tbl=indirect_cv_table_slot();
    const IndirectCvCell* cv_cell=nullptr;
    Vec cv_w{};
    if(ACG_INDIRECT_CV_D0_ENABLE && cv_tbl && cv_tbl->valid &&
       view.cosine>0.f && view.specular_probability<0.99f && peak(m.diffuse)>0.f) {
        const int cv_cid=cv_tbl->lookup_index_d0(mat,shape_id,sp.p,sp.geometric);
        if(cv_cid>=0) {
            cv_cell=&cv_tbl->cells[cv_cid];
            cv_w=indirect_cv_weight(m,mat);
            out=out+cv_w*cv_cell->mean;
        }
    }

    float beta_scale=1.f;
    if(ACG_UNLIKELY(control.indirect_cv>=2 && cv_cell!=nullptr)) {
        const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
        const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
        const float q=indirect_cv_rr_survival_d0(control.rr_mode,refl,mat,unocc_felt,cv_cell->flags,control.rr_start);
        if(q<1.f) {
            float u_rr;
            if(first.stbn && first.sample!=~0u) {
                rng.advance();
                u_rr=primary_stbn_sample(first,StbnRR);
            } else {
                u_rr=rng.next();
            }
            if(u_rr>=q) return out;
            beta_scale=1.f/q;
        }
    } else if(control.rr_start<=0 && !rr_should_skip_d0(control.rr_mode,primary_ball,mat,unocc_felt,control.edge_wake_mask)) {
        const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
        const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
        const float q=rr_survival_d0(control.rr_mode,refl,mat,unocc_felt);
        float u_rr;
        if(first.stbn && first.sample!=~0u) {
            rng.advance();
            u_rr=primary_stbn_sample(first,StbnRR);
        } else {
            u_rr=rng.next();
        }
        if(u_rr>=q) return out;
        beta_scale=1.f/q;
    }

    const Vec wi=sample_direction_sp(sp,m.rough,view.specular_probability,rng,first);
    const float c=dot(sp.n,wi);
    if(!(c>0.f)) return out;
    if(!cv_cell && dot(wi,sp.geometric)<=0.f) return out;
    const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
    const float prev_pdf=ev.pdf;
    if(!(prev_pdf>0.f)) return out;
    const float c_over_pdf=c/prev_pdf;
    if(cv_cell) {
        const int bin=indirect_cv_bin(sp.n,wi,c);
        out=out-(cv_w*cv_cell->bins[bin])*(beta_scale*(1.f/pi)*c_over_pdf);
        if(dot(wi,sp.geometric)<=0.f) return out;
    }
    const Vec beta=(grey(beta_scale)*ev.f)*c_over_pdf;
    return trace_bounce_loop_dry_cv<FixedStage>(
        {sp.origin,wi},out,beta,sp.p,prev_pdf,next_area_scale,
        ACG_MAX_HITS,primary_felt,first,
        balls,stage,t,rng,analytic,half_pixel,penumbra_mode,control,primary_ball,cv_tbl,out_direct);
}
#endif
#endif

template<FeltPass Pass,int FixedStage=-1>
ACG_HD ACG_NOINLINE inline Vec trace_primary_continue(
    const ShadePoint& sp,const Material& m,const BrdfView& view,Vec out,
    float beta_scale,float next_area_scale,const FirstSample& first,
    const Balls& balls,Rng& rng,const PathControl& control,
    float t,float half_pixel,uint32_t flags,Vec* out_direct=nullptr) {
    const int stage=FixedStage<0?static_cast<int>(flags&3u):FixedStage;
    const bool analytic=((flags>>2)&1u)!=0u;
    const AnalyticMode penumbra_mode=static_cast<AnalyticMode>((flags>>3)&3u);
    const bool primary_felt=((flags>>5)&1u)!=0u;
    const bool primary_ball=((flags>>6)&1u)!=0u;
    const bool ball_spec_split=((flags>>7)&1u)!=0u;
    const Vec wi=sample_direction_sp(sp,m.rough,view.specular_probability,rng,first);
    const float c=dot(sp.n,wi);
    if(c<=0 || dot(wi,sp.geometric)<=0) {
        if(ACG_UNLIKELY(ball_spec_split && out_direct!=nullptr)) *out_direct={};
        return out;
    }
    Vec f;
    float prev_pdf;
    if(ACG_UNLIKELY(ball_spec_split && out_direct!=nullptr)) {
        const BrdfSplitEval sev=brdf_eval_split<true>(m,sp.n,sp.wo,wi,c,view);
        f=sev.f_diff+sev.f_spec;
        prev_pdf=sev.pdf;
        if(prev_pdf<=0.f) {
            *out_direct={};
            return out;
        }
        *out_direct={
            f.x>0.f?clamp(sev.f_spec.x/f.x,0.f,1.f):0.f,
            f.y>0.f?clamp(sev.f_spec.y/f.y,0.f,1.f):0.f,
            f.z>0.f?clamp(sev.f_spec.z/f.z,0.f,1.f):0.f
        };
    } else {
        const BrdfEval ev=brdf_eval_sp<true>(m,sp,wi,c,view);
        f=ev.f; prev_pdf=ev.pdf;
        if(prev_pdf<=0) return out;
    }
    if constexpr(Pass!=FeltPass::Full) f=area_brdf<Pass>(f,m);
    const Vec beta=(grey(beta_scale)*f)*(c/prev_pdf);
    Vec* const bnc_dir=ball_spec_split?nullptr:out_direct;
#if !defined(ACG_NO_FAST_HOTPATH)
    return trace_bounce_loop_dry<FixedStage>(
        {sp.origin,wi},out,beta,sp.p,prev_pdf,next_area_scale,
        ACG_MAX_HITS,primary_felt,first,
        balls,stage,t,rng,analytic,half_pixel,penumbra_mode,control,primary_ball,bnc_dir);
#else
    return trace_bounce_loop<FixedStage,false>(
        {sp.origin,wi},out,beta,sp.p,prev_pdf,next_area_scale,1.f,
        -1,ACG_MAX_HITS,false,primary_felt,first,
        balls,stage,t,rng,analytic,half_pixel,penumbra_mode,control,primary_ball,1,bnc_dir);
#endif
}

template<int FixedStage=-1>
ACG_HD ACG_NOINLINE inline Vec trace_primary_glass(Ray ray,Vec p,Vec geometric,bool front,int hit_id,
                                                   const Balls &balls,int stage,float t,Rng &rng,
                                                   bool analytic,float pixel_width,FirstSample first,
                                                   AnalyticMode penumbra_mode,const PathControl& control) {
    constexpr int ordinary_max_hits=ACG_MAX_HITS;
#ifdef ACG_PRIMARY_GLASS_HITS
    constexpr int max_hits=ACG_PRIMARY_GLASS_HITS;
#else
    constexpr int max_hits=ordinary_max_hits;
#endif
#ifdef ACG_SKIP_TERMINAL_GLASS
    if(1==max_hits) {
#ifndef ACG_NO_REFRACTION
        rng.advance();
#endif
        return {};
    }
#endif
    Vec init_out={}, wi, next_origin, beta=grey(1);
    float eta_scale=1.f;
    int medium=-1;
    const float half_pixel=hi(.5f*pixel_width,.0015f);
#ifdef ACG_NO_REFRACTION
    wi=ray.d-geometric*(2*dot(ray.d,geometric));
    next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
#else
    float w=1.f;
    const float ior=glass_ior(hit_id);
    if(ACG_UNLIKELY(control.glass_split>0)) {
        const GlassInterface optics=glass_interface(ray.d,geometric,front,ior);
        if(optics.reflectance>0.f && optics.reflectance<1.f && 1<max_hits) {
            const Vec wi_r=unit(ray.d+geometric*(2.f*optics.incident_cosine));
            const Vec orig_r=p+geometric*(dot(wi_r,geometric)>0.f?eps:-eps);
            const Rng rng_r={hash32(rng.s^0x9e3779b9u)};
            bool trace_refl=true;
            float refl_scale=optics.reflectance;
            if(control.glass_split>=5 && optics.reflectance<0.25f) {
                const float q_r=clamp(2.5f*optics.reflectance,0.20f,1.f);
                if(rng.next()<q_r) refl_scale=optics.reflectance/q_r;
                else trace_refl=false;
            }
            const Vec refl_beta=beta*refl_scale;
            // Precompute transmitted state before the noinline call so ray/p/geometric/optics/front/hit_id die early.
            wi=glass_transmission_direction(ray.d,geometric,optics);
            next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
            w=optics.eta*optics.eta;
            beta=beta*(1.f-optics.reflectance)*w;
            eta_scale/=w;
            medium=front?hit_id:-1;
            if(trace_refl) {
                init_out=trace_glass_reflection_branch(
                    {orig_r,wi_r},refl_beta,1.f,1,max_hits,-1,
                    balls,t,rng_r,analytic,half_pixel,penumbra_mode,control);
            }
        } else if(optics.reflectance>=1.f) {
            wi=unit(ray.d+geometric*(2.f*optics.incident_cosine));
            next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
        } else {
            wi=glass_transmission_direction(ray.d,geometric,optics);
            next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
            w=optics.eta*optics.eta;
            medium=front?hit_id:-1;
            beta=beta*w;
            eta_scale/=w;
        }
    } else {
        float choice;
        if(first.sobol || (first.stbn && first.sample!=~0u)) {
            rng.advance();
            choice=primary_sobol(first,Lobe);
        } else choice=rng.next();
        const bool transmit=glass_bounce(ray.d,geometric,front,ior,choice,wi,w);
        if(transmit) {
            medium=front?hit_id:-1;
            beta=beta*w;
            eta_scale/=w;
        }
        next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
    }
#endif
    return trace_bounce_loop<FixedStage,true>(
        {next_origin,wi},init_out,beta,{},0.f,float(area_samples),eta_scale,
        medium,max_hits,true,false,first,
        balls,stage,t,rng,analytic,half_pixel,penumbra_mode,control,true);
}
#endif

#if !defined(ACG_NO_FAST_HOTPATH)
ACG_HD ACG_NOINLINE inline Vec lighting_primary_sp_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    Rng& rng,const Hit& hit,bool analytic,float vis,bool continue_path,
    const FirstSample& first,const PenumbraHint& penumbra,const TemporalShadowAccess& temporal,
    float* out_nee_scale,const PathControl& control) {
    return lighting_sp(sp,m,view,balls,stage,rng,hit,
                       analytic,vis,continue_path,first,
                       penumbra,temporal,0,out_nee_scale,
                       control.area_stratify,0,control.unocc_area_spp,
                       control.unocc_timber,nullptr,control.unocc_cushion,control.analytic_area_cv,control.unocc_floor);
}
#endif

// Outlined depth-0 exact diffuse/specular direct lighting split for opaque dielectric balls (P2_Hot).
// Evaluates point fill + overhead area + edge lamps + optional glass-core point light in a single pass
// using brdf_eval_split (identical visibility/MIS/RNG), writing exact L_spec_d0 into out_spec and
// returning L_diff_d0 + L_spec_d0 (both strictly >= 0, zero extra live registers on static paths).
ACG_HD ACG_NOINLINE inline Vec lighting_ball_split_d0_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,int stage,
    Rng& rng,int ball_id,float cached,bool continue_path,
    const FirstSample& first,const PathControl& control,
    float* out_nee_scale,Vec& out_spec) {
    const Vec p=sp.p, n=sp.n, wo=sp.wo, geometric=sp.geometric, origin=sp.origin;
    Vec diff_acc{}, spec_acc{};
    // 1. Point fill light
    {
        const Vec I=stage==2?Vec{.36f,.326f,.304f}:Vec{8.05f,7.35f,6.37f};
        bool eval_pt=true;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
        if(stage==2 && cached<0.f && occluded_by_lamp_fast(origin,point_light_position))
            eval_pt=false;
#endif
        Vec pt_I=I;
        if(eval_pt && control.primary_nee>=2 && stage==2 && p.y<light_y && cached<0.f) {
            float p_pt=.25f;
            if(control.flux_nee) {
                const Vec d_pt=point_light_position-p;
                const float nd_pt=dot(n,d_pt);
                if(nd_pt<=0.f || dot(geometric,d_pt)<0.f) {
                    eval_pt=false;
                } else {
                    bool area_valid=false;
                    const float e_area=area_light_irradiance_proxy(sp,area_valid);
                    if(!area_valid) {
                        p_pt=1.f;
                    } else {
                        constexpr float I_luma=0.2126f*.36f+0.7152f*.326f+0.0722f*.304f;
                        const float d2_pt=hi(dot(d_pt,d_pt),1.e-6f);
                        const float e_pt=I_luma*nd_pt/(d2_pt*sqrtf(d2_pt));
                        p_pt=clamp(2.5f*e_pt/hi(e_area+e_pt,1.e-30f),.10f,1.f);
                    }
                }
            }
            if(eval_pt && p_pt<1.f) {
                float u_pt;
                if(first.stbn && first.sample!=~0u) {
                    rng.advance();
                    u_pt=primary_stbn_sample(first,StbnPtRR);
                } else {
                    u_pt=rng.next();
                }
                if(u_pt<p_pt) pt_I=I*(1.f/p_pt);
                else eval_pt=false;
            }
        }
        if(eval_pt) {
            const Vec delta=point_light_position-p;
            const float nd=dot(n,delta);
            if(nd>0.f && dot(geometric,delta)>=0.f) {
                float vis=cached;
                if(vis<0.f) vis=visibility_to_light(origin,point_light_position,balls,stage);
                if(vis!=0.f) {
                    const float d2=dot(delta,delta);
                    const float inv_dist=1.f/sqrtf(d2);
                    const Vec wi=delta*inv_dist;
                    const float c=nd*inv_dist;
                    const BrdfSplitEval ev=brdf_eval_split<false>(m,n,wo,wi,c,view);
                    const Vec w_rad=pt_I*(vis*c*(inv_dist*inv_dist));
                    diff_acc=diff_acc+ev.f_diff*w_rad;
                    spec_acc=spec_acc+ev.f_spec*w_rad;
                }
            }
        }
    }
    // 2. Overhead rectangular area light
    const bool pnee_one=(control.primary_nee>0 && stage==2);
    if(out_nee_scale) *out_nee_scale=pnee_one?1.f:float(area_samples);
    if(stage==2 && p.y<light_y) {
        auto eval_area_one=[&](Vec q,float nee_scale) {
            const Vec delta=q-p;
            const float nd=dot(n,delta);
            if(nd<=0.f || dot(geometric,delta)<0.f || delta.y<=0.f) return;
#if !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
            const float vis=visibility_to_area_light(origin,q,balls);
#else
            const float vis=visibility_to_light(origin,q,balls,stage);
#endif
            if(vis==0.f) return;
            const float d2=dot(delta,delta);
            const float inv_dist=1.f/sqrtf(d2);
            const Vec wi=delta*inv_dist;
            const float c=nd*inv_dist;
            const BrdfSplitEval ev=brdf_eval_split<true>(m,n,wo,wi,c,view);
            const float inv_lp_scaled=wi.y*(inv_dist*inv_dist)*(light_area/nee_scale);
            float weight=1.f;
            if(continue_path) {
                const float u_m=ev.pdf*inv_lp_scaled;
                weight=1.f/(1.f+u_m*u_m);
            }
            const Vec w_rad=emission()*(vis*c*weight*inv_lp_scaled);
            diff_acc=diff_acc+ev.f_diff*w_rad;
            spec_acc=spec_acc+ev.f_spec*w_rad;
        };
        const bool r2=first.sample!=~0u;
        if(pnee_one) {
            float u,v;
            if(r2) {
                rng.advance_pair();
                if(control.area_stratify && !first.sobol) {
                    const uint32_t base_u=first.stbn?stbn_shift_u32(first,EmitterX):hash32(first.key^0xa4aba1c3u);
                    const uint32_t base_v=first.stbn?stbn_shift_u32(first,EmitterZ):hash32(first.key^0x392fe91bu);
                    const uint32_t k=first.sample>>1;
                    uint32_t half=base_u>>31;
                    uint32_t j23=((base_u<<1)+0xc13fa9a9u*k)>>9;
                    v=float((base_v+0x91e10da5u*k)>>8)*0x1p-24f;
                    if(first.sample&1u) {
                        half^=1u;
                        constexpr float kMaxU=1.f-0x1p-24f;
                        const float h_scale=.30f*(light_y-p.y);
                        const bool anti_x=fabsf(p.x+h_scale*n.x)>.58f*light_hx;
                        const bool anti_z=fabsf((p.z-light_z)+h_scale*n.z)>.53f*light_hz;
                        if(anti_x) j23=0x7fffffu-j23;
                        v=anti_z?(kMaxU-v):(v>=.5f?v-.5f:v+.5f);
                    }
                    u=float((half<<23)|j23)*0x1p-24f;
                } else {
                    const Vec stratum=first.sobol?Vec{primary_sobol(first,EmitterX),0,primary_sobol(first,EmitterZ)}
                                                 :first_light_r2(first);
                    u=stratum.x; v=stratum.z;
                }
            } else {
                u=rng.next(); v=rng.next();
            }
            eval_area_one({(2.f*u-1.f)*light_hx,light_y,light_z+(2.f*v-1.f)*light_hz},1.f);
        } else {
            const Vec stratum=first.sobol?Vec{primary_sobol(first,EmitterX),0,primary_sobol(first,EmitterZ)}:
                (r2?first_light_r2(first):Vec{});
#ifdef ACG_STRATIFY_LIGHT_2D
            const int flip=int(hash32(rng.s^0x640f32d1u)>>31);
#endif
            const bool strat_pair=(area_samples==2 && ACG_UNLIKELY(control.area_stratify!=0));
            bool anti_x=false, anti_z=false;
            float pair_jx=0.f, pair_v=0.f;
            if(ACG_UNLIKELY(strat_pair)) {
                const float h_scale=.30f*(light_y-p.y);
                anti_x=fabsf(p.x+h_scale*n.x)>.58f*light_hx;
                anti_z=fabsf((p.z-light_z)+h_scale*n.z)>.53f*light_hz;
            }
            for(int i=0;i<area_samples;++i) {
                float jx,v;
                if(r2) {
                    rng.advance_pair();
                    jx=stratum.x; v=stratum.z;
                    if(i!=0) {
                        if(ACG_UNLIKELY(strat_pair)) {
                            constexpr float kMaxU=1.f-0x1p-24f;
                            if(anti_x) jx=kMaxU-jx;
                            v=anti_z?(kMaxU-v):(v>=.5f?v-.5f:v+.5f);
                        } else {
                            v+=.5f;
                            if(v>=1.f) v-=1.f;
                        }
                    }
                } else if(ACG_UNLIKELY(strat_pair)) {
                    if(i==0) {
                        pair_jx=rng.next(); pair_v=rng.next();
                        jx=pair_jx; v=pair_v;
                    } else {
                        rng.advance_pair();
                        constexpr float kMaxU=1.f-0x1p-24f;
                        jx=anti_x?(kMaxU-pair_jx):pair_jx;
                        v=anti_z?(kMaxU-pair_v):(pair_v>=.5f?pair_v-.5f:pair_v+.5f);
                    }
                } else {
                    jx=rng.next(); v=rng.next();
                }
#ifdef ACG_STRATIFY_LIGHT_2D
                if(!r2 && !strat_pair) v=((i^flip)+v)*.5f;
#endif
                const float u=ACG_UNLIKELY(strat_pair)?lo((i+jx)/area_samples,1.f-0x1p-24f):(i+jx)/area_samples;
                eval_area_one({(2.f*u-1.f)*light_hx,light_y,light_z+(2.f*v-1.f)*light_hz},float(area_samples));
            }
        }
    }
    // 3. Edge lamps (physical cylinder LEDs or legacy line edge lights)
    if constexpr (phys_edge_lights_enabled) {
        if(stage==2 && !control.skip_d0_edge_led) {
            if(control.edge_wake_strat==3u) {
                const float u_sel=rng.next(), u_s=rng.next(), u_phi=rng.next();
                const float w0=eval_edge_lamp_weight_p(p,0), w1=eval_edge_lamp_weight_p(p,1);
                const float w2=eval_edge_lamp_weight_p(p,2), w3=eval_edge_lamp_weight_p(p,3);
                const float sum_w=w0+w1+w2+w3;
                if(sum_w>0.f) {
                    const float target=u_sel*sum_w;
                    int chosen=-1; float w_c=0.f, acc=0.f;
                    if(w0>0.f) { chosen=0; w_c=w0; acc+=w0; }
                    if(w1>0.f && !(chosen>=0 && target<acc)) { chosen=1; w_c=w1; acc+=w1; }
                    if(w2>0.f && !(chosen>=0 && target<acc)) { chosen=2; w_c=w2; acc+=w2; }
                    if(w3>0.f && !(chosen>=0 && target<acc)) { chosen=3; w_c=w3; acc+=w3; }
                    if(chosen>=0 && w_c>0.f) {
                        eval_edge_lamp_one_mis_split(chosen,p,n,wo,geometric,origin,m,view,balls,stage,
                                                     u_s,u_phi,w_c/sum_w,continue_path,diff_acc,spec_acc);
                    }
                }
            } else {
                const SecondaryCausticView sec=active_sec_caustic();
                const bool use_owen=(sec.owen_sobol!=0) && (first.sample!=~0u);
                const uint32_t owen_base=use_owen
                    ? hash32(first.key^(uint32_t(first.px)*0x27d4eb2du)^
                             (uint32_t(first.py)*0x165667b1u)^(uint32_t(first.frame)*0x9e3779b9u))
                    : 0u;
                for(int i=0;i<4;++i) {
                    float u_s,u_phi;
                    if(use_owen) {
                        rng.advance_pair();
                        const uint32_t s_i=owen_base^(0x85ebca6bu*uint32_t(i+1));
                        u_s=primary_sobol_owen(first.sample,EmitterX,s_i);
                        u_phi=primary_sobol_owen(first.sample,EmitterZ,s_i^0xc2b2ae35u);
                    } else {
                        u_s=rng.next(); u_phi=rng.next();
                    }
                    const Vec e0=(i==0)?Vec{rail_x,edge_light_y,-edge_line_half_z}:
                                 (i==1)?Vec{-rail_x,edge_light_y,-edge_line_half_z}:
                                 (i==2)?Vec{-edge_line_half_x,edge_light_y,rail_z}:
                                        Vec{-edge_line_half_x,edge_light_y,-rail_z};
                    const Vec e1=(i==0)?Vec{rail_x,edge_light_y,edge_line_half_z}:
                                 (i==1)?Vec{-rail_x,edge_light_y,edge_line_half_z}:
                                 (i==2)?Vec{edge_line_half_x,edge_light_y,rail_z}:
                                        Vec{edge_line_half_x,edge_light_y,-rail_z};
                    if(hi(dot(n,e0-p),dot(n,e1-p))+edge_lamp_r<=0.f ||
                       hi(dot(geometric,e0-p),dot(geometric,e1-p))+edge_lamp_r<0.f)
                        continue;
                    const int n_s=edge_lamp_d0_samples(control,i);
                    if(n_s<=1) {
                        eval_edge_lamp_one_mis_split(i,p,n,wo,geometric,origin,m,view,balls,stage,
                                                     u_s,u_phi,1.f,continue_path,diff_acc,spec_acc);
                    } else {
                        const float inv_n=1.f/float(n_s);
                        for(int k=0;k<n_s;++k) {
                            const float uk=(float(k)+u_s)*inv_n;
                            const float vk=(k&1)?(1.f-u_phi):u_phi;
                            eval_edge_lamp_one_mis_split(i,p,n,wo,geometric,origin,m,view,balls,stage,
                                                         uk,vk,float(n_s),continue_path,diff_acc,spec_acc);
                        }
                    }
                }
            }
        }
    } else if constexpr (edge_light_gain > 0.f) {
        if(stage==2 && !control.skip_d0_edge_led) {
            const Vec base_intensity=edge_light_color()*edge_light_gain;
            constexpr float ly=edge_light_y;
            for(int i=0;i<4;++i) {
                const float u=rng.next();
                const Vec e0=(i==0)?Vec{rail_x,ly,-edge_line_half_z}:
                             (i==1)?Vec{-rail_x,ly,-edge_line_half_z}:
                             (i==2)?Vec{-edge_line_half_x,ly,rail_z}:
                                    Vec{-edge_line_half_x,ly,-rail_z};
                const Vec e1=(i==0)?Vec{rail_x,ly,edge_line_half_z}:
                             (i==1)?Vec{-rail_x,ly,edge_line_half_z}:
                             (i==2)?Vec{edge_line_half_x,ly,rail_z}:
                                    Vec{edge_line_half_x,ly,-rail_z};
                if(hi(dot(n,e0-p),dot(n,e1-p))<=0.f || hi(dot(geometric,e0-p),dot(geometric,e1-p))<0.f)
                    continue;
                const EdgeLineEqui eq=prep_edge_line_equiangular(i,p);
                float w_eq=1.f;
                const Vec lp=sample_edge_line_equiangular(i,eq,u,w_eq);
                const Vec delta=lp-p;
                const float nd=dot(n,delta);
                if(nd<=0.f || dot(geometric,delta)<0.f) continue;
                const float d2=dot(delta,delta);
                if(!(d2>1e-8f)) continue;
                const float vis=visibility_to_light(origin,lp,balls,stage);
                if(vis==0.f) continue;
                const float inv_dist=1.f/sqrtf(d2);
                const Vec wi=delta*inv_dist;
                const float c=nd*inv_dist;
                const BrdfSplitEval ev=brdf_eval_split<false>(m,n,wo,wi,c,view);
                const Vec w_rad=base_intensity*(w_eq*vis*c*(inv_dist*inv_dist));
                diff_acc=diff_acc+ev.f_diff*w_rad;
                spec_acc=spec_acc+ev.f_spec*w_rad;
            }
        }
    }
    // 4. Optional glass-core point light
    if constexpr (glass_core_light_enabled) {
        if(stage==2 && ball_id!=glass_core_light_slot && glass_core_ball_active(balls)) {
            const Vec center=balls.c[glass_core_light_slot];
            const Vec dc=center-p;
            const float nd=dot(n,dc);
            if(nd>0.f && dot(geometric,dc)>0.f && dot(dc,dc)>radius*radius*0.25f) {
                const float vis=glass_core_point_visibility(origin,balls,stage,center,ball_id);
                if(vis!=0.f) {
                    const float d2=dot(dc,dc);
                    const float inv_dist=1.f/sqrtf(d2);
                    const Vec wi=dc*inv_dist;
                    const float c=nd*inv_dist;
                    const BrdfSplitEval ev=brdf_eval_split<false>(m,n,wo,wi,c,view);
                    const Vec w_rad=(glass_core_light_color()*glass_core_light_gain)*(vis*c*(inv_dist*inv_dist));
                    diff_acc=diff_acc+ev.f_diff*w_rad;
                    spec_acc=spec_acc+ev.f_spec*w_rad;
                }
            }
        }
    } else {
        (void)ball_id;
    }
    out_spec=spec_acc;
    return diff_acc+spec_acc;
}

template<FeltPass Pass,int FixedStage=-1,bool AllowPrimaryGlass=true>
ACG_HD inline Vec trace_felt_pass(Ray ray,const Balls &balls,int requested_stage,float t,Rng &rng,
                                  bool analytic=false,float cached=-1,Vec irradiance={},float pixel_width=0,
                                  FirstSample first={},const PenumbraHint& penumbra={},
                                  const TemporalShadowAccess& temporal={},
                                  const PathControl& control={},
                                  Vec* out_direct=nullptr,
                                  bool direct_all_static=false,
                                  bool direct_include_floor=false,
                                  bool direct_timber_bevel=false,
                                  bool split_ball_spec=false,
                                  bool direct_pockets_and_vert=false) {
    if(out_direct) *out_direct={};
    const int stage=FixedStage<0?requested_stage:FixedStage;
    constexpr int ordinary_max_hits=ACG_MAX_HITS;
    static_assert(ordinary_max_hits>=1 && ordinary_max_hits<=14,"Invalid path depth");
#ifdef ACG_PRIMARY_GLASS_HITS
    constexpr int primary_glass_hits=ACG_PRIMARY_GLASS_HITS;
    static_assert(primary_glass_hits>=ordinary_max_hits && primary_glass_hits<=14,
                  "Primary glass depth must be between the ordinary path depth and 14");
#endif
#if defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION)
    constexpr int felt_glass_hits=ACG_FELT_GLASS_HITS;
    static_assert(ordinary_max_hits>=2 && felt_glass_hits>=ordinary_max_hits &&
                  felt_glass_hits>=4 && felt_glass_hits<=14,
                  "Felt-to-glass paths need at least two ordinary hits and a total limit of 4 to 14");
#if defined(ACG_FELT_GLASS_TRANSMISSION)
    static_assert(ordinary_max_hits==2,"Weighted felt-to-glass transmission requires a two-hit ordinary budget");
#endif
#endif
#if !defined(ACG_NO_FAST_HOTPATH)
    Hit hit;
    Vec p, wo, geometric, n;
    Material m;
    float vis;
    bool front;
    constexpr bool felt=Pass!=FeltPass::Full;
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_PRIMARY_SLATE) && !defined(ACG_COUNT_TRAVERSAL) && !defined(__CUDA_ARCH__)
    const bool use_direct_slate=(!felt && stage==2 && penumbra.primary_ball_mask==0u);
    const float direct_depth=use_direct_slate
        ? primary_slate_cross_depth_lazy(ray,eps,far_t) : far_t;
    if(direct_depth<far_t) {
        record(hit,direct_depth,{0,1,0},Felt,BoredBlock);
        p=ray.o+ray.d*direct_depth;
        wo=-ray.d;
        front=true;
        geometric={0,1,0};
        const float half_pixel=hi(.5f*pixel_width,0.f);
        const float footprint=half_pixel/wo.y;
        const FeltSlateEval fe=eval_felt_slate(p,footprint);
        m={felt_slate_diffuse(fe.tone),felt_slate_f0(),fe.rough,{fe.gx,0.f,fe.gz}};
        if constexpr(surface_relief_enabled) {
            if(fe.gx*fe.gx+fe.gz*fe.gz==0.f) n={0,1,0};
            else {
                const Vec shifted={0.f-fe.gx,1.f,0.f-fe.gz};
                n=dot(shifted,wo)>0.f?unit(shifted):Vec{0,1,0};
            }
        } else n={0,1,0};
        vis=fabsf(p.y)<eps?cached:-1.f;
    } else
#endif
    {
        float t0=eps;
        if constexpr(felt) record(hit,-ray.o.y/ray.d.y,{0,1,0},Felt);
        else for(;;) {
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_PRIMARY_SLATE) && !defined(ACG_NO_FAST_ROOM) && !defined(ACG_COUNT_TRAVERSAL) && !defined(__CUDA_ARCH__)
            const bool found=use_direct_slate
                ? intersect_primary_static_fast(ray,invdir(ray.d),stage,t0,far_t,hit)
                : intersect_primary_masked(ray,balls,stage,t0,far_t,hit,penumbra.primary_ball_mask);
#else
            const bool found=intersect_primary_masked(ray,balls,stage,t0,far_t,hit,penumbra.primary_ball_mask);
#endif
            if(!found) return {};
            if(hit.mat!=Grille || rng.next()<coverage(ray.o+ray.d*hit.t)) break;
            t0=hit.t+eps;
        }
        p=ray.o+ray.d*hit.t; wo=-ray.d;
        const float normal_cosine=dot(wo,hit.normal);
        front=normal_cosine>0;
        geometric=front?hit.normal:-hit.normal;
        if(hit.mat==Lamp) return front?emission():Vec{};
        if constexpr (phys_edge_lights_enabled) {
            if(hit.mat==EdgeLamp) return front?edge_lamp_radiance():Vec{};
        }
        if constexpr(AllowPrimaryGlass) {
            if(ACG_UNLIKELY(stage==2 && hit.mat==Ball && is_glass_ball(hit.id))) {
                return trace_primary_glass<FixedStage>(ray,p,geometric,front,hit.id,balls,stage,t,rng,
                                                       analytic,pixel_width,first,penumbra.mode,control);
            }
        }
        const float half_pixel=hi(.5f*pixel_width,0.f);
        const float footprint=half_pixel/hi(.20f,fabsf(normal_cosine));
        const float ball_footprint=hit.mat==Ball?lo(.30f,footprint/radius):0.f;
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH) && !defined(__CUDA_ARCH__)
        if(stage!=0 && hit.mat==Felt && hit.normal.x==0.f && hit.normal.y==1.f && hit.normal.z==0.f &&
           fabsf(p.x)<=16.f && fabsf(p.y)<=16.f && fabsf(p.z)<=16.f) {
            const FeltSlateEval fe=eval_felt_slate(p,footprint);
            m={felt_slate_diffuse(fe.tone),felt_slate_f0(),fe.rough,{fe.gx,0.f,fe.gz}};
        } else
#endif
            m=material(hit,p,balls,t,stage,footprint,ball_footprint);
        n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
        vis=hit.mat==Felt && geometric.y==1 && fabsf(p.y)<eps?cached:-1.f;
    }
    const bool continue_path=stage!=0 && 1<ordinary_max_hits;
    const Vec next_origin=p+geometric*eps;
    const BrdfView view=prepare_brdf_view(m,n,wo);
    float next_area_scale=float(area_samples);
    const ShadePoint sp{p,n,wo,geometric,next_origin};
    const bool is_ball_spec_split=split_ball_spec && (Pass==FeltPass::Full) && (out_direct!=nullptr) &&
        (hit.mat==Ball) && (peak(m.diffuse)>0.05f);
    Vec out;
    if constexpr(felt) {
        out=lighting_sp<Pass>(sp,m,view,balls,stage,rng,hit,false,-1.f,continue_path,first,
                              {},{},0,nullptr,control.area_stratify,0);
        if constexpr(Pass==FeltPass::Residual) out=out+irradiance*felt_diffuse_basis(m);
    } else if(ACG_UNLIKELY(is_ball_spec_split)) {
        out=lighting_ball_split_d0_cold(sp,m,view,balls,stage,rng,hit.id,vis,continue_path,
                                        first,control,&next_area_scale,*out_direct);
    } else if(control.primary_nee>0 && stage==2) {
        out=lighting_primary_nee_sp(sp,m,view,balls,stage,rng,hit,
                                    analytic,vis,continue_path,first,
                                    penumbra,temporal,&next_area_scale,control.primary_nee,
                                    control.area_stratify,control.flux_nee,control.unocc_area_spp,
                                    control.unocc_timber,control.analytic_stratify,control.unocc_cushion,
                                    control.analytic_area_cv,control.unocc_floor);
    } else {
        out=lighting_primary_sp_cold(sp,m,view,balls,stage,rng,hit,
                                     analytic,vis,continue_path,first,
                                     penumbra,temporal,&next_area_scale,control);
    }
    if(!is_ball_spec_split) {
        if constexpr (phys_edge_lights_enabled) {
            if(stage==2 && Pass!=FeltPass::Basis && !control.skip_d0_edge_led)
                out=out+edge_lamp_direct_d0(p,n,wo,geometric,m,view,balls,stage,rng,control,continue_path,first);
        } else if constexpr (edge_light_gain > 0.f) {
            if(stage==2 && Pass!=FeltPass::Basis && !control.skip_d0_edge_led)
                out=out+edge_light_direct(p,n,wo,geometric,m,view,balls,stage,rng,control.edge_wake_strat,control.edge_wake_mask);
        }
    }
    const bool is_ds_hit = !is_ball_spec_split && (out_direct != nullptr) && (Pass == FeltPass::Full) &&
        is_direct_split_static_hit(hit.mat, front, geometric, p, direct_all_static, direct_include_floor, direct_timber_bevel, direct_pockets_and_vert);
    if(is_ds_hit) *out_direct=out;
    // Route depth-1 BSDF->Lamp/EdgeLamp MIS into *out_direct strictly under direct_split_mode >= 5
    // (direct_include_floor == true) so direct_split_mode = 1..4 stays 0-LSB unchanged.
    Vec* const bnc_direct = (is_ds_hit && direct_include_floor) ? out_direct : nullptr;
    // Dynamic moving glass-core point light: when SVGF direct-split is active (out_direct != nullptr),
    // defer depth-0 static surfaces to the current-only post-SVGF additive pass so the moving point light
    // never accumulates 20-frame SVGF temporal lag, amortization staleness, or a-trous shadow smear.
    // Raw MC (out_direct == nullptr) and balls remain 0-LSB unchanged.
    if constexpr (glass_core_light_enabled) {
        if(stage==2 && Pass==FeltPass::Full && !is_ball_spec_split) {
            const bool core_deferred = (out_direct != nullptr) &&
                is_direct_split_static_hit(hit.mat, front, geometric, p, direct_all_static, direct_include_floor, direct_timber_bevel, direct_pockets_and_vert);
            if(!core_deferred)
                out=out+glass_core_point_direct(p,n,wo,geometric,m,view,balls,stage,hit.mat==Ball?hit.id:-1);
        }
    }
    if(!continue_path) return out;
    const bool primary_ball=(Pass==FeltPass::Full) && (hit.mat==Ball);
    const bool primary_felt=(Pass==FeltPass::Full) && hit.mat==Felt && front && hit.normal.y==1 && fabsf(p.y)<eps;
#if !defined(__CUDA_ARCH__)
    if constexpr(Pass==FeltPass::Full) {
        if(ACG_UNLIKELY(!is_ball_spec_split && stage==2 && (control.indirect_cv>=2 || (ACG_INDIRECT_CV_D0_CV1 && control.indirect_cv!=0)))) {
            const bool unocc_felt=(control.rr_mode>=4 || control.indirect_cv>=2) &&
                felt_is_unocc_d0(hit,p,geometric,penumbra);
            const uint32_t cv_tail_flags=static_cast<uint32_t>(stage&3) |
                (analytic?4u:0u) | (static_cast<uint32_t>(penumbra.mode)<<3) |
                (primary_felt?32u:0u) | (primary_ball?64u:0u) | (unocc_felt?128u:0u) |
                (static_cast<uint32_t>(hit.mat)<<8) |
                (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(hit.id)))<<16);
            return trace_primary_cv_tail_cold<FixedStage>(
                sp,m,view,out,next_area_scale,first,
                balls,rng,control,t,hi(.5f*pixel_width,.0015f),cv_tail_flags,
                bnc_direct);
        }
    }
#endif
    float beta_scale=1.f;
    if(control.rr_start<=0) {
        const bool unocc_felt=ACG_UNLIKELY(control.rr_mode>=4) && felt_is_unocc_d0(hit,p,geometric,penumbra);
        if(!rr_should_skip_d0(control.rr_mode,primary_ball,hit.mat,unocc_felt,control.edge_wake_mask)) {
            const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
            const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
            const float q=rr_survival_d0(control.rr_mode,refl,hit.mat,unocc_felt);
            float u_rr;
            if(first.stbn && first.sample!=~0u) {
                rng.advance();
                u_rr=primary_stbn_sample(first,StbnRR);
            } else {
                u_rr=rng.next();
            }
            if(u_rr>=q) return out;
            beta_scale=1.f/q;
        }
    }
    const uint32_t cont_flags=static_cast<uint32_t>(stage&3) |
        (analytic?4u:0u) | (static_cast<uint32_t>(penumbra.mode)<<3) | (primary_felt?32u:0u) | (primary_ball?64u:0u);
#if !defined(__CUDA_ARCH__)
    if constexpr(Pass==FeltPass::Full) {
        if(ACG_UNLIKELY(!is_ball_spec_split && stage==2 && control.indirect_cv!=0)) {
            return trace_primary_continue_cv1_cold<FixedStage>(
                sp,m,view,out,beta_scale,next_area_scale,first,
                balls,rng,control,t,hi(.5f*pixel_width,.0015f),cont_flags,
                bnc_direct);
        }
    }
#endif
    if(ACG_UNLIKELY(is_ball_spec_split)) {
        const Vec d0_spec=*out_direct;
        const Vec v_bounce=trace_primary_continue<Pass,FixedStage>(
            sp,m,view,grey(0),beta_scale,next_area_scale,first,
            balls,rng,control,t,hi(.5f*pixel_width,.0015f),cont_flags|128u,out_direct);
        const Vec spec_frac=*out_direct;
        *out_direct=d0_spec+v_bounce*spec_frac;
        return out+v_bounce;
    }
    return trace_primary_continue<Pass,FixedStage>(sp,m,view,out,beta_scale,next_area_scale,first,
                                                   balls,rng,control,t,hi(.5f*pixel_width,.0015f),cont_flags,
                                                   bnc_direct);
#else
    (void)split_ball_spec;
    Vec out={},beta=grey(1),prev={};
    float prev_pdf=0,eta_scale=1;
    float prev_area_scale=float(area_samples);
    bool delta=true;
    int medium=-1;
    bool primary_ball=false;
    bool primary_felt=false;
    bool caustic_refract=false;
    bool ds_active=false;
    const PenumbraHint secondary_penumbra{penumbra.mode};
    const TemporalShadowAccess empty_temporal{};
#if defined(ACG_PRIMARY_GLASS_HITS) || (defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION))
    int max_hits=ordinary_max_hits;
#else
    constexpr int max_hits=ordinary_max_hits;
#endif
    for(int depth=0;depth<max_hits;++depth) {
        Hit hit; float t0=eps;
        const bool felt=Pass!=FeltPass::Full && depth==0;
        // The caller certifies the entire camera footprint on the top slate.
        if(felt) record(hit,-ray.o.y/ray.d.y,{0,1,0},Felt);
        else for(;;) {
#if defined(ACG_GLASS_EXIT) && !defined(ACG_NO_REFRACTION)
            if(medium>=0 && intersect_glass_exit(ray,balls,medium,hit)) break;
#endif
            const bool found=depth==0?intersect_primary_masked(ray,balls,stage,t0,far_t,hit,penumbra.primary_ball_mask):
                                      intersect(ray,balls,stage,t0,far_t,hit);
            if(!found) return out;
            if(hit.mat!=Grille || rng.next()<coverage(ray.o+ray.d*hit.t)) break;
            t0=hit.t+eps;
        }
        Vec p=ray.o+ray.d*hit.t,wo=-ray.d;
        const float normal_cosine=dot(wo,hit.normal);
        const bool front=normal_cosine>0;
        const Vec geometric=front?hit.normal:-hit.normal;
        if(depth==0) {
            primary_ball=(Pass==FeltPass::Full) && (hit.mat==Ball);
            primary_felt=(Pass==FeltPass::Full) && hit.mat==Felt && front && hit.normal.y==1 && fabsf(p.y)<eps;
        }
        if(medium>=0) beta=beta*glass_attenuation(medium,hit.t);
        if(hit.mat==Lamp) {
            if(front && !(caustic_refract && delta && control.caustic_suppress!=0)) {
                float w=1;
                if(!delta) {
                    Vec d=p-prev; float d2=dot(d,d),lp=d2*sqrtf(d2)/(light_area*d.y);
                    w=power_weight(prev_pdf,prev_area_scale*lp);
                }
                const Vec contrib=beta*emission()*w;
                out=out+contrib;
                if(depth==1 && ds_active && direct_include_floor && out_direct) *out_direct=*out_direct+contrib;
            }
            break;
        }
        if constexpr (phys_edge_lights_enabled) {
            if(hit.mat==EdgeLamp) {
                if(front && !(caustic_refract && delta && control.caustic_suppress!=0)) {
                    const float w=(depth==0 || delta)?1.f
                        :edge_lamp_bsdf_mis_weight(prev,p,hit.normal,normal_cosine,hit.id,prev_pdf,depth,control);
                    const Vec contrib=beta*edge_lamp_radiance()*w;
                    out=out+contrib;
                    if(depth==1 && ds_active && direct_include_floor && out_direct) *out_direct=*out_direct+contrib;
                }
                break;
            }
        }
        Vec wi,next_origin;
        if(stage==2 && hit.mat==Ball && is_glass_ball(hit.id)) {
#ifdef ACG_PRIMARY_GLASS_HITS
            // A two-hit camera path through a sphere ends at the exit interface.
            // Budget extra intersections only when the camera first sees glass.
            if(depth==0) max_hits=primary_glass_hits;
#endif
#if defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION)
            const bool extend_from_felt=Pass==FeltPass::Full && depth==1 && primary_felt && front;
#endif
#ifdef ACG_SKIP_TERMINAL_GLASS
            if(depth+1==max_hits
#if defined(ACG_FELT_GLASS_HITS) && !defined(ACG_NO_REFRACTION)
               && !extend_from_felt
#endif
            ) {
                // Preserve the discarded Fresnel and roulette draws.
#ifdef ACG_NO_REFRACTION
                if(depth>=3) rng.advance();
#else
                if(depth>=3) rng.advance_pair();
                else rng.advance();
#endif
                break;
            }
#endif
#ifdef ACG_NO_REFRACTION
            wi=ray.d-geometric*(2*dot(ray.d,geometric));
#else
            float w;
            const float ior=glass_ior(hit.id);
            bool transmit;
#if defined(ACG_FELT_GLASS_HITS) && defined(ACG_FELT_GLASS_TRANSMISSION)
            if(extend_from_felt) {
                // The two-hit ordinary budget gives reflection zero future radiance.
                // Evaluate the transmitted branch with its Fresnel probability.
                rng.advance();
                const GlassInterface optics=glass_interface(ray.d,geometric,true,ior);
                const float probability=1.f-optics.reflectance;
                if(probability<=0.f) break;
                wi=glass_transmission_direction(ray.d,geometric,optics);
                w=optics.eta*optics.eta;
                beta=beta*probability;
                transmit=true;
            } else
#endif
            if(Pass==FeltPass::Full &&
               ACG_UNLIKELY(control.glass_split>0 &&
                            (depth==0 || ((control.glass_split==2 || control.glass_split==3) && depth==1 && medium==hit.id)))) {
                const GlassInterface optics=glass_interface(ray.d,geometric,front,ior);
                if(optics.reflectance>0.f && optics.reflectance<1.f && depth+1<max_hits) {
                    const Vec wi_r=unit(ray.d+geometric*(2.f*optics.incident_cosine));
                    const Vec orig_r=p+geometric*(dot(wi_r,geometric)>0.f?eps:-eps);
                    const Rng rng_r={hash32(rng.s^(depth==0?0x9e3779b9u:0x85ebca6bu))};
                    out=out+trace_glass_reflection_branch(
                        {orig_r,wi_r},beta*optics.reflectance,eta_scale,depth+1,max_hits,medium,
                        balls,t,rng_r,analytic,hi(.5f*pixel_width,.0015f),penumbra.mode,control);
                    wi=glass_transmission_direction(ray.d,geometric,optics);
                    w=optics.eta*optics.eta;
                    beta=beta*(1.f-optics.reflectance);
                    transmit=true;
                } else if(optics.reflectance>=1.f) {
                    wi=unit(ray.d+geometric*(2.f*optics.incident_cosine));
                    w=1.f;
                    transmit=false;
                } else {
                    wi=glass_transmission_direction(ray.d,geometric,optics);
                    w=optics.eta*optics.eta;
                    transmit=true;
                }
            } else {
                float choice;
                // These dimensions are unused before direct camera glass interfaces.
                if((first.sobol || (first.stbn && first.sample!=~0u)) && (depth==0 || (depth==1 && medium==hit.id))) {
                    rng.advance();
                    choice=primary_sobol(first,depth==0?Lobe:DirectionU);
                } else choice=rng.next();
                transmit=glass_bounce(ray.d,geometric,front,ior,choice,wi,w);
            }
            if(depth>1 && front) caustic_refract=false;
            if(transmit) {
#ifdef ACG_FELT_GLASS_HITS
                if(extend_from_felt) max_hits=felt_glass_hits;
#endif
                if(depth==1 && primary_felt && front) caustic_refract=true;
                medium=front?hit.id:-1;
                beta=beta*w;
                eta_scale/=w;
            } else if (depth == 1 && primary_felt && front && medium < 0) {
                const SecondaryCausticView& sec = active_sec_caustic();
                if (sec.secondary_mode >= 3 && sec.map_rgb != nullptr) caustic_refract = true;
            }
#endif
            delta=true;
            next_origin=p+geometric*(dot(wi,geometric)>0?eps:-eps);
        } else {
            const float half_pixel=hi(.5f*pixel_width,depth>0?.0015f:0.f);
            const float footprint=half_pixel/hi(.20f,fabsf(normal_cosine));
            const float ball_footprint=hit.mat==Ball?lo(.30f,footprint/radius):0.f;
            Material m=material(hit,p,balls,t,stage,footprint,ball_footprint);
            const Vec n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
            const float vis=depth==0 && hit.mat==Felt && geometric.y==1 && fabsf(p.y)<eps?cached:-1.f;
            const bool continue_path=stage!=0 && depth+1<max_hits;
            // Both shadow rays and an accepted non-delta bounce start here.
            next_origin=p+geometric*eps;
            const BrdfView view=prepare_brdf_view(m,n,wo);
            bool use_emitter_sample=depth==0;
#if defined(ACG_GLASS_LIGHT_SOBOL) && !defined(ACG_NO_REFRACTION)
            // Until the first non-delta bounce, the emitter dimensions are unused.
            use_emitter_sample=use_emitter_sample || (first.sobol && prev_pdf==0.f);
#endif
            const bool use_bounce_stbn=ACG_UNLIKELY(control.bounce_stbn!=0) &&
                depth==1 && first.stbn!=0 && first.sample!=~0u;
            const FirstSample* const bounce_fs=(use_bounce_stbn && !use_emitter_sample)?&first:nullptr;
            float next_area_scale=float(area_samples);
            const ShadePoint sp{p,n,wo,geometric,next_origin};
            if(felt)
                out=out+lighting_sp<Pass>(sp,m,view,balls,stage,rng,hit,false,-1.f,continue_path,first,
                                          {},{},0,nullptr,control.area_stratify,0);
            else if(ACG_UNLIKELY(depth==0 && control.primary_nee>0 && stage==2)) {
                out=out+beta*lighting_primary_nee_sp(sp,m,view,balls,stage,rng,hit,
                                                     analytic,vis,continue_path,use_emitter_sample?first:FirstSample{},
                                                     penumbra,temporal,&next_area_scale,control.primary_nee,
                                                     control.area_stratify,control.flux_nee,control.unocc_area_spp,
                                                     control.unocc_timber,control.analytic_stratify,control.unocc_cushion,
                                                     control.analytic_area_cv,control.unocc_floor);
            } else {
                out=out+beta*lighting_sp(sp,m,view,balls,stage,rng,hit,
                                         analytic,vis,continue_path,use_emitter_sample?first:FirstSample{},
                                         depth==0?penumbra:secondary_penumbra,
                                         depth==0?temporal:empty_temporal,
                                         depth>0?control.indirect_nee:0,&next_area_scale,
                                         control.area_stratify,depth>0?control.flux_nee:0,
                                         depth==0?control.unocc_area_spp:0,
                                         depth==0?control.unocc_timber:0,
                                         bounce_fs,
                                         depth==0?control.unocc_cushion:0,
                                         depth==0?control.analytic_area_cv:0,
                                         depth==0?control.unocc_floor:0);
            }
            if constexpr (phys_edge_lights_enabled) {
                if(stage==2) {
                    if(depth==0) {
                        if constexpr(Pass!=FeltPass::Basis)
                            out=out+beta*edge_lamp_direct_d0(p,n,wo,geometric,m,view,balls,stage,rng,control,continue_path);
                    } else {
                        out=out+beta*edge_lamp_direct_bounce_sp_cold(sp,m,view,balls,stage,rng,continue_path,
                                                                     control.floor_led_umbra!=0,control.edge_bounce_pn!=0u);
                    }
                }
            } else if constexpr (edge_light_gain > 0.f) {
                if(stage==2) {
                    if(depth==0) {
                        if constexpr(Pass!=FeltPass::Basis)
                            out=out+beta*edge_light_direct(p,n,wo,geometric,m,view,balls,stage,rng,control.edge_wake_strat,control.edge_wake_mask);
                    } else {
                        out=out+beta*edge_light_direct_diffuse(p,n,wo,geometric,m,balls,stage,rng);
                    }
                }
            }
            if(out_direct && depth==0 && Pass==FeltPass::Full &&
               is_direct_split_static_hit(hit.mat, front, geometric, p, direct_all_static, direct_include_floor, direct_timber_bevel, direct_pockets_and_vert)) {
                *out_direct=out;
                ds_active=true;
            }
            if constexpr (glass_core_light_enabled) {
                if(stage==2 && Pass==FeltPass::Full) {
                    if(depth==0) {
                        const bool core_deferred = (out_direct != nullptr) &&
                            is_direct_split_static_hit(hit.mat, front, geometric, p, direct_all_static, direct_include_floor, direct_timber_bevel, direct_pockets_and_vert);
                        if(!core_deferred)
                            out=out+beta*glass_core_point_direct(p,n,wo,geometric,m,view,balls,stage,hit.mat==Ball?hit.id:-1);
                    } else {
                        out=out+beta*glass_core_point_direct_diffuse(p,n,wo,geometric,m,balls,stage,hit.mat==Ball?hit.id:-1);
                    }
                }
            }
            if constexpr (Pass==FeltPass::Residual)
                if(felt) out=out+irradiance*felt_diffuse_basis(m);
            if(!continue_path) break;
            int cv_cid=-1;
            uint8_t cv_cell_flags=0u;
#if !defined(__CUDA_ARCH__)
            const RoomAnalyticCell* room_cell=nullptr;
            const IndirectCvTable* cv_tbl=nullptr;
            if(ACG_UNLIKELY(Pass==FeltPass::Full && stage==2 && control.indirect_cv!=0 && medium<0 &&
                            ((ACG_INDIRECT_CV_D0_ENABLE && depth==0 && (control.indirect_cv>=2 || ACG_INDIRECT_CV_D0_CV1)) ||
                             (ACG_INDIRECT_CV_D1_ENABLE && depth>=1 && depth<=ACG_INDIRECT_CV_MAX_DEPTH)) &&
                            view.cosine>0.f && view.specular_probability<0.99f && peak(m.diffuse)>0.f)) {
                cv_tbl=indirect_cv_table_slot();
                if(cv_tbl && cv_tbl->valid) {
                    if(depth>=1 && (hit.mat==Ceiling || hit.mat==Wall)) {
                        room_cell=indirect_cv_room_lookup(*cv_tbl,hit.mat,p,geometric,n);
                        if(room_cell) {
                            out=out+beta*(indirect_cv_weight(m,hit.mat)*indirect_cv_room_mean(*room_cell,n));
                        } else {
                            cv_cid=cv_tbl->lookup_index_d1(hit.mat,hit.id,p,geometric);
                            if(cv_cid>=0) {
                                const IndirectCvCell& cv_cell=cv_tbl->cells[cv_cid];
                                cv_cell_flags=cv_cell.flags;
                                out=out+beta*(indirect_cv_weight(m,hit.mat)*cv_cell.mean);
                            }
                        }
                    } else if(depth==0 || !ACG_INDIRECT_CV_D1_ROOM_ONLY) {
                        cv_cid=(depth==0)
                            ? cv_tbl->lookup_index_d0(hit.mat,hit.id,p,geometric)
                            : cv_tbl->lookup_index_d1(hit.mat,hit.id,p,geometric);
                        if(cv_cid>=0) {
                            const IndirectCvCell& cv_cell=cv_tbl->cells[cv_cid];
                            cv_cell_flags=cv_cell.flags;
                            out=out+beta*(indirect_cv_weight(m,hit.mat)*cv_cell.mean);
                        }
                    }
                }
            }
            const bool have_cv=(room_cell!=nullptr || cv_cid>=0);
#else
            constexpr bool have_cv=false;
#endif
            // Pre-sample directional-reflectance Russian roulette when early RR is active (rr_start < 3):
            // terminates low-throughput paths BEFORE calling sample_direction() + brdf(), strictly unbiased.
            if(ACG_UNLIKELY(control.indirect_cv>=2 && have_cv && depth<=1 && medium<0)) {
                const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
                const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
                float q=1.f;
                if(depth==0) {
                    const bool unocc_felt=felt_is_unocc_d0(hit,p,geometric,penumbra);
                    q=indirect_cv_rr_survival_d0(control.rr_mode,refl,hit.mat,unocc_felt,cv_cell_flags,control.rr_start);
                } else {
                    const float raw_q=peak(beta)*refl*eta_scale;
                    q=indirect_cv_rr_survival_d1(control.rr_mode,raw_q,hit.mat,primary_ball,control.rr_start);
                }
                if(q<1.f) {
                    float u_rr;
                    if(ACG_UNLIKELY(depth==0 && first.stbn && first.sample!=~0u)) {
                        rng.advance();
                        u_rr=primary_stbn_sample(first,StbnRR);
                    } else if(ACG_UNLIKELY(use_bounce_stbn)) {
                        rng.advance();
                        u_rr=bounce_stbn_sample(first,StbnIndRR);
                    } else {
                        u_rr=rng.next();
                    }
                    if(u_rr>=q) break;
                    beta=beta*(1.f/q);
                }
            } else if(control.rr_start<3 && depth>=control.rr_start && depth<3 && medium<0) {
                const bool unocc_felt=(depth==0) && ACG_UNLIKELY(control.rr_mode>=4) && felt_is_unocc_d0(hit,p,geometric,penumbra);
                const bool skip_rr=(depth==0)
                    ? rr_should_skip_d0(control.rr_mode,primary_ball,hit.mat,unocc_felt,control.edge_wake_mask)
                    : ((depth==1) && (control.rr_mode==2 || (control.rr_mode>=1 && primary_ball)));
                if(!skip_rr) {
                    const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
                    const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
                    const float raw_q=peak(beta)*refl*eta_scale;
                    const float q=(depth==0)
                        ? rr_survival_d0(control.rr_mode,raw_q,hit.mat,unocc_felt)
                        : rr_survival_bounce(control.rr_mode,depth,raw_q,primary_ball);
                    float u_rr;
                    if(ACG_UNLIKELY(depth==0 && first.stbn && first.sample!=~0u)) {
                        rng.advance();
                        u_rr=primary_stbn_sample(first,StbnRR);
                    } else if(ACG_UNLIKELY(use_bounce_stbn)) {
                        rng.advance();
                        u_rr=bounce_stbn_sample(first,StbnIndRR);
                    } else {
                        u_rr=rng.next();
                    }
                    if(u_rr>=q) break;
                    beta=beta*(1.f/q);
                }
            }
            if(ACG_UNLIKELY(use_bounce_stbn)) {
                rng.advance_triple();
                const float dir_c=bounce_stbn_sample(first,StbnIndLobe);
                const Vec uv=bounce_dir_r2(first);
                wi=sample_direction_uv(n,wo,m.rough,view.specular_probability,dir_c,uv.x,uv.z);
            } else {
                wi=sample_direction(n,wo,m.rough,view.specular_probability,rng,depth==0?first:FirstSample{});
            }
            const float c=dot(n,wi);
#if !defined(__CUDA_ARCH__)
            if(ACG_UNLIKELY(have_cv)) {
                if(!(c>0.f)) break;
                Vec f=brdf(m,n,wo,wi,c,view,prev_pdf);
                if(!(prev_pdf>0.f)) break;
                const Vec cv_w=indirect_cv_weight(m,hit.mat);
                Vec H_val{};
                if(room_cell) {
                    H_val=indirect_cv_room_eval_cell(*cv_tbl,*room_cell,wi);
                } else if(cv_tbl && cv_tbl->valid) {
                    const int bin=indirect_cv_bin(n,wi,c);
                    H_val=cv_tbl->cells[cv_cid].bins[bin];
                }
                out=out-(beta*(cv_w*H_val))*((c*(1.f/pi))/prev_pdf);
                if(dot(wi,geometric)<=0.f) break;
                if(felt) f=area_brdf<Pass>(f,m);
                beta=beta*f*(c/prev_pdf); prev=p; prev_area_scale=next_area_scale; delta=false;
            } else
#endif
            {
                if(c<=0 || dot(wi,geometric)<=0) break;
                Vec f=brdf(m,n,wo,wi,c,view,prev_pdf); if(prev_pdf<=0) break;
                // Keep the same sampling PDF and both sides of the emitter MIS
                // partition for the basis and signed residual.
                if(felt) f=area_brdf<Pass>(f,m);
                beta=beta*f*(c/prev_pdf); prev=p; prev_area_scale=next_area_scale; delta=false;
            }
        }
        {
            float q=0.f;
            if(rr_depth3_eval(control.glass_split,depth,delta,peak(beta)*eta_scale,q)) {
                if(rng.next()>=q) break;
                beta=beta*(1.f/q);
            }
        }
        ray={next_origin,wi};
    }
    return out;
#endif
}
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_PRIMARY_SLATE) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_COUNT_TRAVERSAL)
ACG_HD ACG_NOINLINE inline Vec lighting_primary_felt_cold(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,
    Rng& rng,float direct_depth,bool analytic,float vis,bool continue_path,
    const FirstSample& first,const PenumbraHint& penumbra,
    const TemporalShadowAccess& temporal,const PathControl& control,float* out_nee_scale) {
    Hit hit;
    record(hit,direct_depth,{0,1,0},Felt,BoredBlock);
    if(control.primary_nee>0) {
        return lighting_primary_nee_sp(sp,m,view,balls,2,rng,hit,
                                       analytic,vis,continue_path,first,
                                       penumbra,temporal,out_nee_scale,control.primary_nee,
                                       control.area_stratify,control.flux_nee,control.unocc_area_spp,
                                       0,control.analytic_stratify,0,control.analytic_area_cv);
    }
    return lighting_sp(sp,m,view,balls,2,rng,hit,
                       analytic,vis,continue_path,first,
                       penumbra,temporal,0,out_nee_scale,
                       control.area_stratify,0,control.unocc_area_spp,
                       0,nullptr,0,control.analytic_area_cv);
}

ACG_NOINLINE inline Vec eval_unocc_area_felt2_cv(
    const ShadePoint& sp,const Material& m,const BrdfView& view,const Balls& balls,
    bool continue_path,uint32_t u0,uint32_t v0,uint32_t u1,uint32_t v1) {
    constexpr float area_over_2=light_area*.5f;
    Vec cv_cd_e{};
    float cv_F=0.f;
    const bool use_cv=eval_unocc_area_cv_coeff(sp,m,view,cv_cd_e,cv_F);
    Vec s_sum{};
    float sum_cil=0.f;
    bool ok_neon=false;
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
    const uint32x2_t uu_i={u0,u1}, vv_i={v0,v1};
    const float32x2_t uu=vcvt_n_f32_u32(uu_i,24);
    const float32x2_t vv=vcvt_n_f32_u32(vv_i,24);
    const float32x2_t qx=vmul_n_f32(vfma_f32(vdup_n_f32(-1.f),uu,vdup_n_f32(2.f)),light_hx);
    const float32x2_t qz=vfma_n_f32(vdup_n_f32(light_z),vfma_f32(vdup_n_f32(-1.f),vv,vdup_n_f32(2.f)),light_hz);
    Vec c0, c1;
    if(use_cv) {
        if(direct_sample_sp_area_vis1_pair2<true>(sp,qx,qz,m,view,continue_path,area_over_2,c0,c1,&sum_cil)) {
            s_sum=c0+c1;
            ok_neon=true;
        }
    } else {
        if(direct_sample_sp_area_vis1_pair2<false>(sp,qx,qz,m,view,continue_path,area_over_2,c0,c1)) {
            s_sum=c0+c1;
            ok_neon=true;
        }
    }
#endif
    if(!ok_neon) {
        s_sum=eval_unocc_area_sp_fallback2<FeltPass::Full,false>(sp,m,view,balls,2,continue_path,2.f,u0,v0,u1,v1);
        if(use_cv) {
            sum_cil=eval_unocc_area_c_inv_lp_uv(sp,u0,v0,area_over_2)+
                    eval_unocc_area_c_inv_lp_uv(sp,u1,v1,area_over_2);
        }
    }
    return use_cv?(s_sum+cv_cd_e*fmaf(-(1.f/pi),sum_cil,cv_F)):s_sum;
}

// Specialized depth-0 slate path consuming pre-evaluated 4-lane FeltSlateEval (0-ULP parity with trace_felt_pass).
ACG_NOINLINE inline Vec trace_primary_felt_precomputed(
    const Ray& ray,float direct_depth,const FeltSlateEval& fe,
    const Balls &balls,float t,Rng &rng,
    bool analytic,float cached,float pixel_width,
    const FirstSample& first,const PenumbraHint& penumbra,
    const TemporalShadowAccess& temporal,const PathControl& control,
    Vec* out_direct=nullptr,bool direct_include_floor=false) {
    const Vec p=ray.o+ray.d*direct_depth, wo=-ray.d;
    const Vec geometric={0,1,0};
    const Material m={felt_slate_diffuse(fe.tone),felt_slate_f0(),fe.rough,{fe.gx,0.f,fe.gz}};
    Vec n;
    if constexpr(surface_relief_enabled) {
        if(fe.gx*fe.gx+fe.gz*fe.gz==0.f) n={0,1,0};
        else {
            const Vec shifted={0.f-fe.gx,1.f,0.f-fe.gz};
            n=dot(shifted,wo)>0.f?unit(shifted):Vec{0,1,0};
        }
    } else n={0,1,0};
    const float vis=fabsf(p.y)<eps?cached:-1.f;
    constexpr int ordinary_max_hits=ACG_MAX_HITS;
    constexpr bool continue_path=1<ordinary_max_hits;
    const Vec next_origin=p+geometric*eps;
    const BrdfView view=prepare_brdf_view(m,n,wo);
    float next_area_scale=float(area_samples);
    const ShadePoint sp{p,n,wo,geometric,next_origin};
    const AnalyticMode mode=penumbra.mode!=AnalyticMode::Off?penumbra.mode:
        (analytic?AnalyticMode::All:AnalyticMode::Off);
    static_assert(.25f*eps<light_y);
    const bool cell_unocc_felt=
        (fabsf(p.y)<=.25f*eps) && penumbra.certified_cell &&
        (penumbra.blocker_mask==0u) && (penumbra.contact_mask==0u) &&
        (p.x>=penumbra.rx0 && p.x<=penumbra.rx1 && p.z>=penumbra.rz0 && p.z<=penumbra.rz1);
    const bool fast_unocc_felt=
        (control.primary_nee>=2) && (control.unocc_area_spp==2 || control.unocc_area_spp==3) &&
        (vis<0.f) && (mode!=AnalyticMode::All) && (mode!=AnalyticMode::Penumbra) &&
        !(temporal.packed_sample && temporal.state && temporal.state->active) &&
        cell_unocc_felt;
    Vec out{};
    if(fast_unocc_felt) {
        bool eval_pt=true;
#if !defined(ACG_NO_FAST_ROOM) && !defined(ACG_NO_ANY_HIT_SHADOW) && !defined(ACG_COUNT_TRAVERSAL)
        if(occluded_by_lamp_fast(next_origin,point_light_position)) eval_pt=false;
#endif
        if(ACG_UNLIKELY(eval_pt)) {
            if(ACG_UNLIKELY(control.analytic_area_cv>=2)) {
                constexpr Vec I={.36f,.326f,.304f};
                out=direct_sample_sp_pt<FeltPass::Full>(sp,point_light_position,I,m,view,balls,2,-1.f,nullptr,0);
            } else {
                out=eval_primary_pt_nee_cold(sp,m,view,balls,2,rng,first,control.flux_nee!=0);
            }
        }
        next_area_scale=2.f;
        uint32_t u24, v24;
        if(first.sample!=~0u) {
            rng.advance_pair();
            if(ACG_UNLIKELY(first.sobol)) {
                u24=static_cast<uint32_t>(primary_sobol(first,EmitterX)*0x1p24f)&0xffffffu;
                v24=static_cast<uint32_t>(primary_sobol(first,EmitterZ)*0x1p24f)&0xffffffu;
            } else {
                const uint32_t bu=first.stbn?stbn_shift_u32(first,EmitterX):hash32(first.key^0xa4aba1c3u);
                const uint32_t bv=first.stbn?stbn_shift_u32(first,EmitterZ):hash32(first.key^0x392fe91bu);
                u24=(bu+0xc13fa9a9u*first.sample)>>8;
                v24=(bv+0x91e10da5u*first.sample)>>8;
            }
        } else {
            u24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
            v24=static_cast<uint32_t>(rng.next()*0x1p24f)&0xffffffu;
        }
        const uint32_t j23=u24>>1;
        const float h_scale=.30f*(light_y-p.y);
        const bool anti_x=fabsf(p.x+h_scale*n.x)>.58f*light_hx;
        const bool anti_z=fabsf((p.z-light_z)+h_scale*n.z)>.53f*light_hz;
        const uint32_t u0=j23;
        const uint32_t u1=(1u<<23)|(anti_x?(0x7fffffu-j23):j23);
        const uint32_t v0=v24;
        const uint32_t v1=anti_z?(0xffffffu-v24):(v24^0x800000u);
        if(ACG_UNLIKELY(control.analytic_area_cv!=0)) {
            out=out+eval_unocc_area_felt2_cv(sp,m,view,balls,continue_path,u0,v0,u1,v1);
        } else {
#if defined(__ARM_NEON) && !defined(__CUDA_ARCH__) && defined(ACG_PACKED_ROOM) && !defined(ACG_NO_FAST_HOTPATH)
            const uint32x2_t uu_i={u0,u1}, vv_i={v0,v1};
            const float32x2_t uu=vcvt_n_f32_u32(uu_i,24);
            const float32x2_t vv=vcvt_n_f32_u32(vv_i,24);
            const float32x2_t qx=vmul_n_f32(vfma_f32(vdup_n_f32(-1.f),uu,vdup_n_f32(2.f)),light_hx);
            const float32x2_t qz=vfma_n_f32(vdup_n_f32(light_z),vfma_f32(vdup_n_f32(-1.f),vv,vdup_n_f32(2.f)),light_hz);
            Vec c0, c1;
            constexpr float area_over_2=light_area*.5f;
            if(direct_sample_sp_area_vis1_pair2<false>(sp,qx,qz,m,view,continue_path,area_over_2,c0,c1))
                out=out+(c0+c1);
            else
                out=out+eval_unocc_area_sp_fallback2<FeltPass::Full,false>(sp,m,view,balls,2,continue_path,2.f,u0,v0,u1,v1);
#else
            out=out+eval_unocc_area_sp_fallback2<FeltPass::Full,false>(sp,m,view,balls,2,continue_path,2.f,u0,v0,u1,v1);
#endif
        }
    } else {
        out=lighting_primary_felt_cold(sp,m,view,balls,rng,direct_depth,analytic,vis,continue_path,
                                       first,penumbra,temporal,control,&next_area_scale);
    }
    if constexpr (phys_edge_lights_enabled) {
        out=out+edge_lamp_direct_d0(p,n,wo,geometric,m,view,balls,2,rng,control,continue_path);
    } else if constexpr (edge_light_gain > 0.f) {
        out=out+edge_light_direct(p,n,wo,geometric,m,view,balls,2,rng,control.edge_wake_strat,control.edge_wake_mask);
    }
    if(out_direct) *out_direct=out;
    Vec* const bnc_direct = direct_include_floor ? out_direct : nullptr;
    if constexpr (glass_core_light_enabled) {
        if(!out_direct)
            out=out+glass_core_point_direct(p,n,wo,geometric,m,view,balls,2,-1);
    }
    if(!continue_path) return out;
    const bool primary_felt=fabsf(p.y)<eps;
#if !defined(__CUDA_ARCH__)
    if(ACG_UNLIKELY(control.indirect_cv>=2 || (ACG_INDIRECT_CV_D0_CV1 && control.indirect_cv!=0))) {
        const uint32_t cv_tail_flags=2u | (analytic?4u:0u) |
            (static_cast<uint32_t>(penumbra.mode)<<3) | (primary_felt?32u:0u) |
            (cell_unocc_felt?128u:0u) |
            (static_cast<uint32_t>(Felt)<<8) |
            (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(BoredBlock)))<<16);
        return trace_primary_cv_tail_cold<2>(
            sp,m,view,out,next_area_scale,first,
            balls,rng,control,t,hi(.5f*pixel_width,.0015f),cv_tail_flags,bnc_direct);
    }
#endif
    float beta_scale=1.f;
    if(control.rr_start<=0) {
        const bool unocc_felt=ACG_UNLIKELY(control.rr_mode>=4) && cell_unocc_felt;
        if(!rr_should_skip_d0(control.rr_mode,false,Felt,unocc_felt,control.edge_wake_mask)) {
            const float fx=clamp(1.f-view.cosine,0.f,1.f), fx2=fx*fx, f5=fx2*fx2*fx;
            const float refl=lo(1.f,peak(m.diffuse)+peak(m.f0)*(1.f-f5)+f5);
            const float q=rr_survival_d0(control.rr_mode,refl,Felt,unocc_felt);
            float u_rr;
            if(first.stbn && first.sample!=~0u) {
                rng.advance();
                u_rr=primary_stbn_sample(first,StbnRR);
            } else {
                u_rr=rng.next();
            }
            if(u_rr>=q) return out;
            beta_scale=1.f/q;
        }
    }
    const uint32_t cont_flags=2u | (analytic?4u:0u) | (static_cast<uint32_t>(penumbra.mode)<<3) | (primary_felt?32u:0u);
#if !defined(__CUDA_ARCH__)
    if(ACG_UNLIKELY(control.indirect_cv!=0)) {
        return trace_primary_continue_cv1_cold<2>(sp,m,view,out,beta_scale,next_area_scale,first,
                                                  balls,rng,control,t,hi(.5f*pixel_width,.0015f),cont_flags,bnc_direct);
    }
#endif
    return trace_primary_continue<FeltPass::Full,2>(sp,m,view,out,beta_scale,next_area_scale,first,
                                                    balls,rng,control,t,hi(.5f*pixel_width,.0015f),cont_flags,bnc_direct);
}
#endif

#if !defined(__CUDA_ARCH__)
inline void build_indirect_cv_table(IndirectCvTable& tbl) {
    Balls empty_balls{};
    for(int i=0;i<16;++i) empty_balls.c[i]={0.f,-100.f,0.f};
    empty_balls.box={{-0.1f,-100.1f,-0.1f},{0.1f,-99.9f,0.1f}};
    empty_balls.inside_room=false;
    const PathControl build_pc{2,1,0,0,0,0,0,0,0,0,0,0,0};
    auto trace_p1=[&](Ray ray,Vec prev_p,float prev_pdf,Rng& rng) -> Vec {
        constexpr int max_hits=ACG_MAX_HITS;
        if constexpr(max_hits<=1) return {};
        constexpr int p1_hits=(max_hits<4)?max_hits:4;
#if !defined(ACG_NO_FAST_HOTPATH)
        return trace_bounce_loop<2,false>(
            ray,Vec{},grey(1.f),prev_p,prev_pdf,1.f,1.f,
            -1,p1_hits,false,false,FirstSample{},
            empty_balls,2,0.f,rng,false,0.004f,AnalyticMode::Off,build_pc,false);
#else
        Vec out{}, beta=grey(1.f), prev=prev_p;
        float cur_pdf=prev_pdf, cur_area_scale=1.f;
        bool delta=false;
        const PenumbraHint sec_pen{AnalyticMode::Off};
        const TemporalShadowAccess empty_tmp{};
        for(int depth=1;depth<p1_hits;++depth) {
            Hit hit; float t0=eps;
            for(;;) {
                if(!intersect(ray,empty_balls,2,t0,far_t,hit)) return out;
                if(hit.mat!=Grille || rng.next()<coverage(ray.o+ray.d*hit.t)) break;
                t0=hit.t+eps;
            }
            const Vec p=ray.o+ray.d*hit.t, wo=-ray.d;
            const float nc=dot(wo,hit.normal);
            const bool front=nc>0.f;
            const Vec geometric=front?hit.normal:-hit.normal;
            if(hit.mat==Lamp) {
                if(front) {
                    float w=1.f;
                    if(!delta) {
                        const Vec d=p-prev;
                        const float d2=dot(d,d), lp=d2*sqrtf(d2)/(light_area*d.y);
                        w=power_weight(cur_pdf,cur_area_scale*lp);
                    }
                    out=out+beta*emission()*w;
                }
                break;
            }
            if constexpr (phys_edge_lights_enabled) {
                if(hit.mat==EdgeLamp) {
                    if(front) {
                        const float w=delta?1.f:edge_lamp_bsdf_mis_weight(prev,p,hit.normal,nc,hit.id,cur_pdf,depth,build_pc);
                        out=out+beta*edge_lamp_radiance()*w;
                    }
                    break;
                }
            }
            const float footprint=0.004f/hi(.20f,fabsf(nc));
            const Material m=material(hit,p,empty_balls,0.f,2,footprint,0.f);
            const Vec n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
            const bool continue_path=depth+1<p1_hits;
            const Vec next_origin=p+geometric*eps;
            const BrdfView view=prepare_brdf_view(m,n,wo);
            float next_area_scale=float(area_samples);
            const ShadePoint sp{p,n,wo,geometric,next_origin};
            out=out+beta*lighting_sp(sp,m,view,empty_balls,2,rng,hit,
                                     false,-1.f,continue_path,FirstSample{},
                                     sec_pen,empty_tmp,build_pc.indirect_nee,&next_area_scale,
                                     0,build_pc.flux_nee);
            if constexpr (phys_edge_lights_enabled) {
                out=out+beta*edge_lamp_direct_bounce_sp_cold(sp,m,view,empty_balls,2,rng,continue_path,build_pc.floor_led_umbra!=0,false);
            }
            if(!continue_path) break;
            if(depth>=2) {
                const float q=clamp(peak(beta),.08f,.95f);
                if(rng.next()>=q) break;
                beta=beta*(1.f/q);
            }
            const Vec wi=sample_direction(n,wo,m.rough,view.specular_probability,rng);
            const float c=dot(n,wi);
            if(c<=0.f || dot(wi,geometric)<=0.f) break;
            const Vec f=brdf(m,n,wo,wi,c,view,cur_pdf);
            if(cur_pdf<=0.f) break;
            beta=beta*f*(c/cur_pdf);
            prev=p; cur_area_scale=next_area_scale; delta=false;
            ray={next_origin,wi};
        }
        return out;
#endif
    };
    // Pass 2: 1-bounce static trace using Pass-1 Ceiling/Wall mean closure for ultra-fast, low-noise depth-0 bins.
    auto trace_p2=[&](Ray ray,Vec prev_p,float prev_pdf,Rng& rng) -> Vec {
        constexpr int max_hits=ACG_MAX_HITS;
        if constexpr(max_hits<=1) return {};
        Hit hit; float t0=eps;
        for(;;) {
            if(!intersect(ray,empty_balls,2,t0,far_t,hit)) return {};
            if(hit.mat!=Grille || rng.next()<coverage(ray.o+ray.d*hit.t)) break;
            t0=hit.t+eps;
        }
        const Vec p=ray.o+ray.d*hit.t, wo=-ray.d;
        const float nc=dot(wo,hit.normal);
        const bool front=nc>0.f;
        const Vec geometric=front?hit.normal:-hit.normal;
        if(hit.mat==Lamp) {
            if(!front) return {};
            const Vec d=p-prev_p;
            const float d2=dot(d,d), lp=d2*sqrtf(d2)/(light_area*d.y);
            const float w=power_weight(prev_pdf,2.f*lp);
            return emission()*w;
        }
        if constexpr (phys_edge_lights_enabled) {
            if(hit.mat==EdgeLamp) {
                if(!front) return {};
                const float w=edge_lamp_bsdf_mis_weight(prev_p,p,hit.normal,nc,hit.id,prev_pdf,1,build_pc);
                return edge_lamp_radiance()*w;
            }
        }
        const float footprint=0.004f/hi(.20f,fabsf(nc));
        const Material m=material(hit,p,empty_balls,0.f,2,footprint,0.f);
        const Vec n=surface_relief_enabled?relief_normal(geometric,wo,m.gradient,front):geometric;
        const bool continue_path=2<max_hits;
        const Vec next_origin=p+geometric*eps;
        const BrdfView view=prepare_brdf_view(m,n,wo);
        const ShadePoint sp{p,n,wo,geometric,next_origin};
        float next_area_scale=1.f;
        Vec out=lighting_indirect_nee_sp(sp,m,view,empty_balls,2,rng,-1.f,continue_path,1,&next_area_scale,false,nullptr);
        if constexpr (phys_edge_lights_enabled) {
            out=out+edge_lamp_direct_bounce_sp_cold(sp,m,view,empty_balls,2,rng,continue_path,build_pc.floor_led_umbra!=0,false);
        }
        if constexpr(max_hits>2) {
            if((hit.mat==Ceiling || hit.mat==Wall) && view.cosine>0.f && peak(m.diffuse)>0.f) {
                const RoomAnalyticCell* const rc=indirect_cv_room_lookup(tbl,hit.mat,p,geometric,n);
                if(rc) out=out+indirect_cv_weight(m,hit.mat)*indirect_cv_room_mean(*rc,n);
                else {
                    const int d1_cid=tbl.lookup_index_d1(hit.mat,hit.id,p,geometric);
                    if(d1_cid>=0) out=out+indirect_cv_weight(m,hit.mat)*tbl.cells[d1_cid].mean;
                }
            }
        }
        return out;
    };
    auto lamp_lit=[&](Vec org) -> bool {
        float vis=0.f;
        for(int sx=-1;sx<=1;sx+=2) {
            for(int sz=-1;sz<=1;sz+=2) {
                const Vec src{0.85f*float(sx)*light_hx,light_y,light_z+0.85f*float(sz)*light_hz};
                vis+=visibility_to_light(org,src,empty_balls,2);
            }
        }
        return vis>=3.99f;
    };
    build_indirect_cv_table_impl(tbl,trace_p1,trace_p2,lamp_lit);
}
#endif

ACG_HD inline Vec trace(Ray ray,const Balls &balls,int stage,float t,Rng &rng,bool analytic=false,float cached=-1,
                       float pixel_width=0,FirstSample first={}) {
    return trace_felt_pass<FeltPass::Full>(ray,balls,stage,t,rng,analytic,cached,{},pixel_width,first);
}
ACG_HD constexpr float camera_half_height(float aspect) { return hi(.865f,1.54f/aspect); }

ACG_HD constexpr float camera_pixel_width(int w,int h) {
    return 2*camera_half_height(float(w)/h)/h;
}
// Static-safe invalidation ring (pixels) around a moving ball. When a glowing glass
// core point light is active (stage 2), widen its moving ring to ~0.35 m so 1-bounce
// cushion/felt indirect glow decays at alpha>=0.20 without 75%-skip rt_amortize lag
// (zero instructions / 0-LSB unchanged when glass_core_light_enabled == false).
ACG_HD inline int moving_ball_static_safe_dilate_px(int slot, int stage, int w, int h) {
    constexpr int kBaseDilatePx = 36;
    if constexpr (glass_core_light_enabled) {
        if (stage == 2 && slot == glass_core_light_slot && w > 0 && h > 0) {
            const float fp = camera_pixel_width(w, h);
            if (fp > 0.f) {
                const int r_px = static_cast<int>(ceilf(0.35f / fp));
                return (r_px > kBaseDilatePx) ? r_px : kBaseDilatePx;
            }
        }
    }
    (void)slot; (void)stage; (void)w; (void)h;
    return kBaseDilatePx;
}
ACG_HD constexpr Vec camera_plane(float x,float y,int w,int h,float pitch) {
    return {(x-.5f*w)*pitch,0,(y-.5f*h)*pitch};
}

constexpr float camera_aperture=.004f;
ACG_HD constexpr float glass_screen_support(int w,int h,float pitch,[[maybe_unused]] bool tight=true) {
    float aperture_margin=camera_aperture;
#ifdef ACG_TIGHT_GLASS_FOOTPRINT
    if(tight && w<=8192 && h<=8192) {
        // Ball centers lie on the focus plane y=radius. At the sphere's
        // highest or lowest point the aperture offset is reduced by this ratio.
        constexpr float lens_y_min=camera_height-radius-camera_aperture;
        aperture_margin=camera_aperture*radius/lens_y_min+.00010f;
    }
#endif
    const float rounding=(float(w)+float(h))*0x1p-22f;
    return radius+aperture_margin+(.7072f+rounding)*pitch;
}
ACG_HD constexpr float camera_screen_z(Vec p) {
    return camera_cos*p.z-camera_sin*(p.y-radius);
}
ACG_HD constexpr Ray camera_guide(Vec raster,int stage) {
    const float y=camera_height;
    if(stage!=2) return {{raster.x,y,raster.z},{0,-1,0}};
    return {{raster.x,y,(raster.z+camera_sin*(y-radius))/camera_cos},
            {0,-camera_cos,-camera_sin}};
}
ACG_HD inline Vec camera_receiver(Ray ray) {
    return ray.o+ray.d*(-ray.o.y*recip(ray.d.y));
}
ACG_HD inline Ray camera(int x,int y,int w,int h,int stage,float pitch,Rng &rng,FirstSample first={}) {
    float jx,jy;
#ifdef ACG_NO_AA
    rng.advance_pair();
    jx=jy=.5f;
#else
    if(first.sobol || (first.stbn && first.sample!=~0u)) {
        rng.advance_pair();
        jx=primary_sobol(first,RasterX);
        jy=primary_sobol(first,RasterY);
    } else {
        jx=rng.next();
        jy=rng.next();
    }
#endif
    const Ray guide=camera_guide(camera_plane(float(x)+jx,float(y)+jy,w,h,pitch),stage);
    if(stage==0) return guide;
    const float rad=camera_aperture*sqrtf(rng.next()),phase=rng.next();
#if defined(ACG_LENS_LUT) && !defined(ACG_PINHOLE)
    const auto direction=azimuth_direction(phase);
    const float u=rad*direction.x,v=rad*direction.z;
#else
    const SinCos sc=fast_sincos_turn(phase);
    const float u=rad*sc.c,v=rad*sc.s;
#endif
    Vec lens={u,stage==2?-camera_sin*v:0.f,stage==2?camera_cos*v:v};
#ifdef ACG_PINHOLE
    lens={0,0,0};
#endif
#if !defined(ACG_NO_FAST_HOTPATH)
    constexpr float focus_stage2=(camera_height-radius)/camera_cos;
    constexpr float focus_stage1=camera_height-radius;
    const float focus=stage==2?focus_stage2:focus_stage1;
#else
    const float focus=(camera_height-radius)/(-guide.d.y);
#endif
#if (defined(ACG_LENS_RADIAL) || !defined(ACG_NO_FAST_HOTPATH)) && !defined(ACG_PINHOLE)
    // The lens offset is perpendicular to the guide. Its maximum squared
    // relative length is about 1e-5, so the first-order inverse norm is enough.
    constexpr float inverse_focus=1.f/(camera_height-radius);
    const float inverse=stage==2?inverse_focus*camera_cos:inverse_focus;
    const float aperture_ratio=rad*inverse;
    const float correction=1.f-.5f*aperture_ratio*aperture_ratio;
    return {guide.o+lens,(guide.d*focus-lens)*(inverse*correction)};
#else
    return {guide.o+lens,unit(guide.d*focus-lens)};
#endif
}
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH) && !defined(ACG_NO_AA) && !defined(ACG_PINHOLE) && !defined(ACG_LENS_LUT)
inline SinCos4 fast_sincos_turn4(float32x4_t turn) {
    const float32x4_t t=vmulq_n_f32(turn,4.f);
    const int32x4_t q=vcvtq_s32_f32(vaddq_f32(t,vdupq_n_f32(0.5f)));
    const float32x4_t x=vmulq_n_f32(vsubq_f32(t,vcvtq_f32_s32(q)),1.5707963267948966f);
    const float32x4_t x2=vmulq_f32(x,x);
    float32x4_t ps=vfmaq_f32(vdupq_n_f32(-1.98412698e-4f),x2,vdupq_n_f32(2.75573192e-6f));
    ps=vfmaq_f32(vdupq_n_f32(8.33333333e-3f),x2,ps);
    ps=vfmaq_f32(vdupq_n_f32(-1.66666667e-1f),x2,ps);
    ps=vfmaq_f32(vdupq_n_f32(1.f),x2,ps);
    const float32x4_t s=vmulq_f32(x,ps);
    float32x4_t pc=vfmaq_f32(vdupq_n_f32(-1.38888889e-3f),x2,vdupq_n_f32(2.48015873e-5f));
    pc=vfmaq_f32(vdupq_n_f32(4.16666667e-2f),x2,pc);
    pc=vfmaq_f32(vdupq_n_f32(-0.5f),x2,pc);
    const float32x4_t c=vfmaq_f32(vdupq_n_f32(1.f),x2,pc);
    const uint32x4_t q_u=vreinterpretq_u32_s32(q);
    const uint32x4_t odd=vtstq_u32(q_u,vdupq_n_u32(1u));
    const float32x4_t sv=vbslq_f32(odd,c,s);
    const float32x4_t cv=vbslq_f32(odd,vnegq_f32(s),c);
    const uint32x4_t sign_flip=vshlq_n_u32(vandq_u32(q_u,vdupq_n_u32(2u)),30);
    return {vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sv),sign_flip)),
            vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cv),sign_flip))};
}

// 4-lane ARM64 NEON stage-2 thin-lens camera generator (0-ULP parity with camera(..., stage=2)).
ACG_NOINLINE inline void camera_stage2_batch4(
    float32x4_t fx_plus_jx,float32x4_t fy_plus_jy,
    float32x4_t u_rad,float32x4_t phase,
    int w,int h,float pitch,Ray out[4]) {
    const float32x4_t rx=vmulq_n_f32(vsubq_f32(fx_plus_jx,vdupq_n_f32(0.5f*float(w))),pitch);
    const float32x4_t rz=vmulq_n_f32(vsubq_f32(fy_plus_jy,vdupq_n_f32(0.5f*float(h))),pitch);
    constexpr float y_cam=camera_height;
    constexpr float sin_yr=camera_sin*(y_cam-radius);
    const float32x4_t gz=vdivq_f32(vaddq_f32(rz,vdupq_n_f32(sin_yr)),vdupq_n_f32(camera_cos));
    const float32x4_t rad=vmulq_n_f32(vsqrtq_f32(u_rad),camera_aperture);
    const SinCos4 sc=fast_sincos_turn4(phase);
    const float32x4_t u=vmulq_f32(rad,sc.c);
    const float32x4_t v=vmulq_f32(rad,sc.s);
    const float32x4_t ly=vmulq_n_f32(v,-camera_sin);
    const float32x4_t lz=vmulq_n_f32(v,camera_cos);
    const float32x4_t ox=vaddq_f32(rx,u);
    const float32x4_t oy=vaddq_f32(vdupq_n_f32(y_cam),ly);
    const float32x4_t oz=vaddq_f32(gz,lz);
    constexpr float focus_stage2=(camera_height-radius)/camera_cos;
    constexpr float inverse_stage2=(1.f/(camera_height-radius))*camera_cos;
    constexpr float gdy_f=-camera_cos*focus_stage2;
    constexpr float gdz_f=-camera_sin*focus_stage2;
    const float32x4_t ar=vmulq_n_f32(rad,inverse_stage2);
    const float32x4_t corr=vfmsq_f32(vdupq_n_f32(1.f),vmulq_n_f32(ar,0.5f),ar);
    const float32x4_t scale=vmulq_n_f32(corr,inverse_stage2);
    const float32x4_t dx=vmulq_f32(vsubq_f32(vdupq_n_f32(0.f),u),scale);
    const float32x4_t dy=vmulq_f32(vsubq_f32(vdupq_n_f32(gdy_f),ly),scale);
    const float32x4_t dz=vmulq_f32(vsubq_f32(vdupq_n_f32(gdz_f),lz),scale);
    out[0]={{vgetq_lane_f32(ox,0),vgetq_lane_f32(oy,0),vgetq_lane_f32(oz,0)},
            {vgetq_lane_f32(dx,0),vgetq_lane_f32(dy,0),vgetq_lane_f32(dz,0)}};
    out[1]={{vgetq_lane_f32(ox,1),vgetq_lane_f32(oy,1),vgetq_lane_f32(oz,1)},
            {vgetq_lane_f32(dx,1),vgetq_lane_f32(dy,1),vgetq_lane_f32(dz,1)}};
    out[2]={{vgetq_lane_f32(ox,2),vgetq_lane_f32(oy,2),vgetq_lane_f32(oz,2)},
            {vgetq_lane_f32(dx,2),vgetq_lane_f32(dy,2),vgetq_lane_f32(dz,2)}};
    out[3]={{vgetq_lane_f32(ox,3),vgetq_lane_f32(oy,3),vgetq_lane_f32(oz,3)},
            {vgetq_lane_f32(dx,3),vgetq_lane_f32(dy,3),vgetq_lane_f32(dz,3)}};
}

// Fused 4-lane camera ray + certified primary-slate cross test + eval_felt_slate4.
// Eliminates 8 scalar divisions and 4 scalar primary_slate_cross_depth_lazy checks per 4 Felt samples.
ACG_ALWAYS_INLINE bool camera_stage2_batch4_slate(
    float32x4_t fx_plus_jx,float32x4_t fy_plus_jy,
    float32x4_t u_rad,float32x4_t phase,
    int w,int h,float pitch,float half_px,bool check_slate,
    Ray out[4],float depths[4],FeltSlateEval fes[4]) {
    const float32x4_t rx=vmulq_n_f32(vsubq_f32(fx_plus_jx,vdupq_n_f32(0.5f*float(w))),pitch);
    const float32x4_t rz=vmulq_n_f32(vsubq_f32(fy_plus_jy,vdupq_n_f32(0.5f*float(h))),pitch);
    constexpr float y_cam=camera_height;
    constexpr float sin_yr=camera_sin*(y_cam-radius);
    const float32x4_t gz=vdivq_f32(vaddq_f32(rz,vdupq_n_f32(sin_yr)),vdupq_n_f32(camera_cos));
    const float32x4_t rad=vmulq_n_f32(vsqrtq_f32(u_rad),camera_aperture);
    const SinCos4 sc=fast_sincos_turn4(phase);
    const float32x4_t u=vmulq_f32(rad,sc.c);
    const float32x4_t v=vmulq_f32(rad,sc.s);
    const float32x4_t ly=vmulq_n_f32(v,-camera_sin);
    const float32x4_t lz=vmulq_n_f32(v,camera_cos);
    const float32x4_t ox=vaddq_f32(rx,u);
    const float32x4_t oy=vaddq_f32(vdupq_n_f32(y_cam),ly);
    const float32x4_t oz=vaddq_f32(gz,lz);
    constexpr float focus_stage2=(camera_height-radius)/camera_cos;
    constexpr float inverse_stage2=(1.f/(camera_height-radius))*camera_cos;
    constexpr float gdy_f=-camera_cos*focus_stage2;
    constexpr float gdz_f=-camera_sin*focus_stage2;
    const float32x4_t ar=vmulq_n_f32(rad,inverse_stage2);
    const float32x4_t corr=vfmsq_f32(vdupq_n_f32(1.f),vmulq_n_f32(ar,0.5f),ar);
    const float32x4_t scale=vmulq_n_f32(corr,inverse_stage2);
    const float32x4_t dx=vmulq_f32(vsubq_f32(vdupq_n_f32(0.f),u),scale);
    const float32x4_t dy=vmulq_f32(vsubq_f32(vdupq_n_f32(gdy_f),ly),scale);
    const float32x4_t dz=vmulq_f32(vsubq_f32(vdupq_n_f32(gdz_f),lz),scale);
    out[0]={{vgetq_lane_f32(ox,0),vgetq_lane_f32(oy,0),vgetq_lane_f32(oz,0)},
            {vgetq_lane_f32(dx,0),vgetq_lane_f32(dy,0),vgetq_lane_f32(dz,0)}};
    out[1]={{vgetq_lane_f32(ox,1),vgetq_lane_f32(oy,1),vgetq_lane_f32(oz,1)},
            {vgetq_lane_f32(dx,1),vgetq_lane_f32(dy,1),vgetq_lane_f32(dz,1)}};
    out[2]={{vgetq_lane_f32(ox,2),vgetq_lane_f32(oy,2),vgetq_lane_f32(oz,2)},
            {vgetq_lane_f32(dx,2),vgetq_lane_f32(dy,2),vgetq_lane_f32(dz,2)}};
    out[3]={{vgetq_lane_f32(ox,3),vgetq_lane_f32(oy,3),vgetq_lane_f32(oz,3)},
            {vgetq_lane_f32(dx,3),vgetq_lane_f32(dy,3),vgetq_lane_f32(dz,3)}};
    if(!check_slate) return false;
    if constexpr(!primary_slate_cross_clear) {
        for(int k=0;k<4;++k) {
            depths[k]=primary_slate_depth_lazy(out[k],eps,far_t);
            if(!(depths[k]<far_t)) return false;
        }
        const float32x4_t t=vld1q_f32(depths);
        float32x4_t bpx, bpy, bpz;
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            bpx=vaddq_f32(ox,vmulq_f32(dx,t));
            bpy=vaddq_f32(oy,vmulq_f32(dy,t));
            bpz=vaddq_f32(oz,vmulq_f32(dz,t));
        }
        const float32x4_t bfp=vdivq_f32(vdupq_n_f32(half_px),vnegq_f32(dy));
        eval_felt_slate4(bpx,bpy,bpz,bfp,fes);
        return true;
    }
    const uint32x4_t dy_ok=vandq_u32(vcltq_f32(dy,vdupq_n_f32(-.9f)),vcgeq_f32(dy,vdupq_n_f32(-1.01f)));
    const uint32x4_t oy_ok=vandq_u32(vcgtq_f32(oy,vdupq_n_f32(pocket_top)),vcleq_f32(oy,vdupq_n_f32(primary_slate_height)));
    const uint32x4_t oz_ok=vandq_u32(vcgtq_f32(oz,vdupq_n_f32(primary_slate_screen_clear_z)),
                                     vandq_u32(vcgtq_f32(oz,vdupq_n_f32(room_min_z)),vcltq_f32(oz,vdupq_n_f32(room_max_z))));
    const uint32x4_t ox_ok=vandq_u32(vcgtq_f32(ox,vdupq_n_f32(room_min_x)),vcltq_f32(ox,vdupq_n_f32(room_max_x)));
    const uint32x4_t ry_ok=vandq_u32(vcgtq_f32(oy,vdupq_n_f32(room_min_y)),vcltq_f32(oy,vdupq_n_f32(room_max_y)));
    if(ACG_UNLIKELY(vminvq_u32(vandq_u32(vandq_u32(dy_ok,oy_ok),vandq_u32(vandq_u32(oz_ok,ox_ok),ry_ok)))==0u))
        return false;
    const float32x4_t inv_y=vdivq_f32(vdupq_n_f32(1.f),dy);
    const float32x4_t t=vmulq_f32(vsubq_f32(vdupq_n_f32(0.f),oy),inv_y);
    const uint32x4_t t_ok=vandq_u32(vcgtq_f32(t,vdupq_n_f32(eps)),vcltq_f32(t,vdupq_n_f32(far_t)));
    if(ACG_UNLIKELY(vminvq_u32(t_ok)==0u)) return false;
    const float32x4_t x0=vfmaq_f32(ox,dx,t);
    const float32x4_t z0=vfmaq_f32(oz,dz,t);
    if(vminvq_u32(vcltq_f32(vabsq_f32(z0),vdupq_n_f32(clear_cross_z1)))==0u) return false;
    const float32x4_t t_top=vmulq_f32(vsubq_f32(vdupq_n_f32(pocket_top),oy),inv_y);
    const float32x4_t x1=vfmaq_f32(ox,dx,t_top);
    const float32x4_t z1=vfmaq_f32(oz,dz,t_top);
    const float32x4_t minx=vbslq_f32(vcltq_f32(x0,x1),x0,x1);
    const float32x4_t maxx=vbslq_f32(vcgtq_f32(x0,x1),x0,x1);
    const float32x4_t minz=vbslq_f32(vcltq_f32(z0,z1),z0,z1);
    const float32x4_t maxz=vbslq_f32(vcgtq_f32(z0,z1),z0,z1);
    const uint32x4_t in_center=vandq_u32(
        vandq_u32(vcgtq_f32(minx,vdupq_n_f32(-clear_cross_x0)),vcltq_f32(maxx,vdupq_n_f32(clear_cross_x0))),
        vandq_u32(vcgtq_f32(minz,vdupq_n_f32(-clear_cross_z0)),vcltq_f32(maxz,vdupq_n_f32(clear_cross_z0))));
    const uint32x4_t side_r=vandq_u32(vcgtq_f32(minx,vdupq_n_f32(clear_cross_side_x)),vcltq_f32(maxx,vdupq_n_f32(clear_cross_corner_x)));
    const uint32x4_t side_l=vandq_u32(vcgtq_f32(minx,vdupq_n_f32(-clear_cross_corner_x)),vcltq_f32(maxx,vdupq_n_f32(-clear_cross_side_x)));
    const uint32x4_t in_side=vandq_u32(
        vandq_u32(vcgtq_f32(minz,vdupq_n_f32(-clear_cross_z1)),vcltq_f32(maxz,vdupq_n_f32(clear_cross_z1))),
        vorrq_u32(side_r,side_l));
    if(vminvq_u32(vorrq_u32(in_center,in_side))==0u) return false;
    vst1q_f32(depths,t);
    float32x4_t bpx, bpy, bpz;
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        bpx=vaddq_f32(ox,vmulq_f32(dx,t));
        bpy=vaddq_f32(oy,vmulq_f32(dy,t));
        bpz=vaddq_f32(oz,vmulq_f32(dz,t));
    }
    const float32x4_t bfp=vdivq_f32(vdupq_n_f32(half_px),vnegq_f32(dy));
    eval_felt_slate4(bpx,bpy,bpz,bfp,fes);
    return true;
}
#endif

// Exact conservative 8x8 screen-space tile bitmask of balls reachable by primary camera() rays.
// Orthographic + thin-lens DoF projection guarantees:
//   hypot(raster.x - c.x, raster.z - screen_z(c)) <= r_i + max(|1 - u|) * camera_aperture + rounding.
struct PrimaryBallTileGrid {
    static constexpr int tile_px = 8;
    const uint16_t* masks = nullptr;
    int gx = 0, gy = 0;
};

ACG_HD inline uint16_t lookup_primary_ball_mask(const PrimaryBallTileGrid& grid, int x, int y) {
    if (!grid.masks) return 0xffffu;
    const int tx = x >> 3, ty = y >> 3;
    if (tx < 0 || tx >= grid.gx || ty < 0 || ty >= grid.gy) return 0xffffu;
    return grid.masks[static_cast<uint64_t>(ty) * static_cast<uint64_t>(grid.gx) + static_cast<uint64_t>(tx)];
}

inline void build_primary_ball_tile_mask(uint16_t* masks, int w, int h, float pitch, int stage,
                                         const Balls& balls) {
    static_assert(BallBVH::slot_count <= 16, "Primary ball tile mask fits in 16 bits");
    const int gx = (w + 7) >> 3;
    const int gy = (h + 7) >> 3;
    if (!masks || gx <= 0 || gy <= 0 || !(pitch > 0.f) || !isfinite(pitch)) return;
    const uint64_t total = static_cast<uint64_t>(gx) * static_cast<uint64_t>(gy);
    for (uint64_t k = 0; k < total; ++k) masks[k] = 0u;
    const float inv_pitch = 1.f / pitch;
    const float half_w = 0.5f * float(w);
    const float half_h = 0.5f * float(h);
    const float round_pad = (float(w) + float(h)) * 0x1p-21f * pitch;
    constexpr float denom_min = camera_height - radius - camera_aperture;
    static_assert(denom_min > 0.5f, "Camera must remain well above ball focus plane");
    for (int slot = 0; slot < 16; ++slot) {
        const uint16_t bit = static_cast<uint16_t>(1u << slot);
        const Vec c = balls.c[slot];
        if (!(isfinite(c.x) && isfinite(c.y) && isfinite(c.z))) {
            for (uint64_t k = 0; k < total; ++k) masks[k] |= bit;
            continue;
        }
        const float r_i = hi(radius, ball_surface_radius(slot, stage));
        const float sy = (stage == 2) ? camera_screen_z(c) : c.z;
        float aperture_pad = 0.f;
        if (stage != 0) {
            const float max_one_minus_u = (fabsf(c.y - radius) + r_i) / denom_min;
            aperture_pad = max_one_minus_u * camera_aperture;
        }
        const float dir_err = (fabsf(c.y - camera_height) + r_i) * 1.e-5f;
        const float support = r_i + aperture_pad + round_pad + dir_err + 0.0005f;
        const float cx_px = c.x * inv_pitch + half_w;
        const float cy_px = sy * inv_pitch + half_h;
        const float rad_px = support * inv_pitch;
        if (!(isfinite(sy) && isfinite(support) && isfinite(cx_px) && isfinite(cy_px) && isfinite(rad_px))) {
            for (uint64_t k = 0; k < total; ++k) masks[k] |= bit;
            continue;
        }
        const float ftx0 = floorf((cx_px - rad_px) * 0.125f) - 1.f;
        const float ftx1 = floorf((cx_px + rad_px) * 0.125f) + 1.f;
        const float fty0 = floorf((cy_px - rad_px) * 0.125f) - 1.f;
        const float fty1 = floorf((cy_px + rad_px) * 0.125f) + 1.f;
        if (ftx1 < 0.f || ftx0 >= float(gx) || fty1 < 0.f || fty0 >= float(gy)) continue;
        const int tx0 = ftx0 <= 0.f ? 0 : static_cast<int>(ftx0);
        const int tx1 = ftx1 >= float(gx - 1) ? (gx - 1) : static_cast<int>(ftx1);
        const int ty0 = fty0 <= 0.f ? 0 : static_cast<int>(fty0);
        const int ty1 = fty1 >= float(gy - 1) ? (gy - 1) : static_cast<int>(fty1);
        const double support2 = double(support) * double(support);
        for (int ty = ty0; ty <= ty1; ++ty) {
            const int py0 = ty << 3;
            const int py1 = (py0 + 8 < h) ? (py0 + 8) : h;
            const double rz0 = (double(py0) - double(half_h)) * double(pitch);
            const double rz1 = (double(py1) - double(half_h)) * double(pitch);
            const double dz = double(sy) < rz0 ? (rz0 - double(sy)) : (double(sy) > rz1 ? (double(sy) - rz1) : 0.0);
            const double dz2 = dz * dz;
            if (dz2 > support2) continue;
            uint16_t* const row = masks + static_cast<uint64_t>(ty) * static_cast<uint64_t>(gx);
            for (int tx = tx0; tx <= tx1; ++tx) {
                const int px0 = tx << 3;
                const int px1 = (px0 + 8 < w) ? (px0 + 8) : w;
                const double rx0 = (double(px0) - double(half_w)) * double(pitch);
                const double rx1 = (double(px1) - double(half_w)) * double(pitch);
                const double dx = double(c.x) < rx0 ? (rx0 - double(c.x)) : (double(c.x) > rx1 ? (double(c.x) - rx1) : 0.0);
                if (dx * dx + dz2 <= support2) row[tx] |= bit;
            }
        }
    }
}
// Current-only deterministic glowing-glass core point light evaluator for static direct-split pixels
// (compiled out completely when !glass_core_light_enabled). Evaluates exact current-frame NEE & shadows
// at full rate (even on amortized pixels) so the moving core light has zero SVGF temporal lag or smear.
ACG_HD inline Vec eval_glass_core_direct_static_pixel(
    int x, int y, int w, int h, float footprint, int stage,
    const Balls& balls, int16_t mesh_id, float gp_ny, float gp_depth,
    bool direct_all_static, bool direct_include_floor = false,
    bool direct_timber_bevel = false, bool direct_pockets_and_vert = false) {
    if constexpr (!glass_core_light_enabled) {
        (void)x; (void)y; (void)w; (void)h; (void)footprint; (void)stage;
        (void)balls; (void)mesh_id; (void)gp_ny; (void)gp_depth;
        (void)direct_all_static; (void)direct_include_floor; (void)direct_timber_bevel;
        (void)direct_pockets_and_vert;
        return {};
    } else {
        if (stage != 2 || !glass_core_ball_active(balls)) return {};
        if (!is_direct_split_static_mesh_id(mesh_id, gp_ny, direct_all_static, direct_include_floor, direct_timber_bevel, direct_pockets_and_vert)) return {};
        const Ray ray = camera_guide(camera_plane(float(x) + 0.5f, float(y) + 0.5f, w, h, footprint), stage);
        const Vec wo = -ray.d;
        if (mesh_id == 0) {
            const float qx = (float(x) + 0.5f - 0.5f * float(w)) * footprint;
            const float qz = ((float(y) + 0.5f - 0.5f * float(h)) * footprint - camera_sin * radius) / camera_cos;
            const Vec p{qx, 0.f, qz};
            const Vec geometric{0.f, 1.f, 0.f};
            const Hit hit{gp_depth, geometric, Felt, 0};
            const float fp = (0.5f * footprint) / hi(0.20f, camera_cos);
            Material m;
#if defined(ACG_PACKED_ROOM) && !defined(ACG_NO_INLINE_TRIG) && !defined(ACG_NO_FAST_HOTPATH) && !defined(__CUDA_ARCH__)
            if (fabsf(p.x) <= 16.f && fabsf(p.z) <= 16.f) {
                const FeltSlateEval fe = eval_felt_slate(p, fp);
                m = {felt_slate_diffuse(fe.tone), felt_slate_f0(), fe.rough, {fe.gx, 0.f, fe.gz}};
            } else
#endif
                m = material(hit, p, balls, 0.f, stage, fp, 0.f);
            const Vec n = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, true) : geometric;
            return glass_core_point_direct(p, n, wo, geometric, m, prepare_brdf_view(m, n, wo), balls, stage, -1);
        }
        Hit hit;
        if (!intersect_primary_static(ray, stage, eps, far_t, hit)) return {};
        const Vec p = ray.o + ray.d * hit.t;
        const float ncos = dot(wo, hit.normal);
        const bool front = ncos > 0.f;
        const Vec geometric = front ? hit.normal : -hit.normal;
        if (!is_direct_split_static_hit(hit.mat, front, geometric, p, direct_all_static, direct_include_floor, direct_timber_bevel, direct_pockets_and_vert)) return {};
        const float fp = (0.5f * footprint) / hi(0.20f, fabsf(ncos));
        const Material m = material(hit, p, balls, 0.f, stage, fp, 0.f);
        const Vec n = surface_relief_enabled ? relief_normal(geometric, wo, m.gradient, front) : geometric;
        return glass_core_point_direct(p, n, wo, geometric, m, prepare_brdf_view(m, n, wo), balls, stage, -1);
    }
}
#include "penumbra_grid.h"
} // namespace acg_scene_detail

// One independent, untonemapped radiance sample; pixel (0,0) is top-left.
// Change seed for each sample, then average in linear RGB before display.
// balls: optional 16 packed (x,z) centre pairs in metres about table centre.
// A supplied physics snapshot is frozen for the entire path; for motion blur
// the caller supplies snapshots at shutter times. Without one, time is seconds
// on the built-in demonstration and each path samples a centred 1/48 s shutter.
ACG_HD inline Vec sample_pixel(int x,int y,int w,int h,int stage,unsigned seed,float time,
                               const float *balls=nullptr,const acg_scene_detail::BallBVH* tree=nullptr,bool analytic=false,float cached=-1) {
    using namespace acg_scene_detail;
    Rng rng={hash32(seed^hash32(uint32_t(x)+0x9e3779b9u)^hash32(uint32_t(y)+0x243f6a88u))};
    stage=stage<0?0:(stage>2?2:stage);
    float t=balls?0.f:(stage==0?time:time+(rng.next()-.5f)*(1.f/48));
    Balls poses; place_balls(poses,t,balls);
    poses.tree=tree;
    const float pitch=camera_pixel_width(w,h);
    Ray r=camera(x,y,w,h,stage,pitch,rng);
    return trace(r,poses,stage,t,rng,analytic,cached,pitch);
}
#endif
